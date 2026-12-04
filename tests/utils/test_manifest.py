"""linc.utils.manifest 的单元测试(运行元数据 run_manifest.json)。"""
import hashlib
import json
import logging
import os
import subprocess

import linc.utils.manifest as manifest
from linc.utils.manifest import (
    MANIFEST_FILENAME,
    SCHEMA_VERSION,
    append_run_record,
    build_input_manifest,
    build_run_record,
    collect_tool_versions,
    file_sha256,
    get_tool_version,
    load_manifest,
)


def _completed(stdout: str = "", stderr: str = "", returncode: int = 0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def _make_record(mode: str = "run", **overrides) -> dict:
    kwargs = dict(
        mode=mode,
        started_at="2026-12-04T10:00:00+08:00",
        finished_at="2026-12-04T10:01:00+08:00",
        wall_seconds=60.12345,
        tools={"mmseqs": "18.8cc5c", "mcl": "22-282"},
        config={"family_mode": "collapsed"},
        runtime_options={"threads": 4},
        inputs={"files": []},
        stage_seconds={"load": 0.5, "intra": 1.0},
        results={"n_families": 3},
    )
    kwargs.update(overrides)
    return build_run_record(**kwargs)


# ---------------------------------------------------------------- sha256 / 输入清单


def test_file_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "a.faa"
    data = b">g1\nMKV\n" * 1000
    path.write_bytes(data)

    assert file_sha256(str(path)) == hashlib.sha256(data).hexdigest()


def test_file_sha256_handles_content_larger_than_one_chunk(tmp_path):
    path = tmp_path / "big.faa"
    data = b"A" * (manifest._SHA256_CHUNK_BYTES * 2 + 17)
    path.write_bytes(data)

    assert file_sha256(str(path)) == hashlib.sha256(data).hexdigest()


def test_build_input_manifest_is_sorted_by_name_with_size_and_sha(tmp_path):
    (tmp_path / "b.faa").write_bytes(b">x\nMK\n")
    (tmp_path / "a.faa").write_bytes(b">y\nMKVL\n")

    entries = build_input_manifest([str(tmp_path / "b.faa"), str(tmp_path / "a.faa")])

    assert [e["name"] for e in entries] == ["a.faa", "b.faa"]
    assert entries[0]["size"] == len(b">y\nMKVL\n")
    assert entries[0]["sha256"] == hashlib.sha256(b">y\nMKVL\n").hexdigest()
    assert set(entries[1]) == {"name", "size", "sha256"}


# ---------------------------------------------------------------- 工具版本


def test_get_tool_version_returns_first_non_empty_stdout_line(monkeypatch):
    monkeypatch.setattr(
        manifest.subprocess, "run", lambda *a, **kw: _completed(stdout="\n  18.8cc5c  \nsecond\n")
    )

    assert get_tool_version("mmseqs") == "18.8cc5c"


def test_get_tool_version_falls_back_to_stderr(monkeypatch):
    monkeypatch.setattr(
        manifest.subprocess, "run", lambda *a, **kw: _completed(stdout="", stderr="mcl 22-282\n")
    )

    assert get_tool_version("mcl") == "mcl 22-282"


def test_get_tool_version_returns_none_when_binary_missing(monkeypatch):
    def _raise(*a, **kw):
        raise FileNotFoundError("mmseqs")

    monkeypatch.setattr(manifest.subprocess, "run", _raise)

    assert get_tool_version("mmseqs") is None


def test_get_tool_version_returns_none_on_timeout(monkeypatch):
    def _raise(*a, **kw):
        raise subprocess.TimeoutExpired(cmd="diamond", timeout=10)

    monkeypatch.setattr(manifest.subprocess, "run", _raise)

    assert get_tool_version("diamond") is None


def test_get_tool_version_returns_none_for_empty_output_and_unknown_tool(monkeypatch):
    monkeypatch.setattr(manifest.subprocess, "run", lambda *a, **kw: _completed())

    assert get_tool_version("mmseqs") is None
    assert get_tool_version("no-such-tool") is None


def test_get_tool_version_passes_timeout(monkeypatch):
    seen = {}

    def _fake_run(command, **kwargs):
        seen["command"] = command
        seen["timeout"] = kwargs.get("timeout")
        return _completed(stdout="1.0")

    monkeypatch.setattr(manifest.subprocess, "run", _fake_run)

    get_tool_version("diamond")

    assert seen["command"] == ["diamond", "version"]
    assert seen["timeout"] == manifest._VERSION_TIMEOUT_SECONDS


def test_collect_tool_versions_contains_selected_backend_and_mcl(monkeypatch):
    monkeypatch.setattr(manifest, "get_tool_version", lambda tool: f"{tool}-v")

    assert collect_tool_versions("diamond") == {"diamond": "diamond-v", "mcl": "mcl-v"}
    assert collect_tool_versions("mmseqs") == {"mmseqs": "mmseqs-v", "mcl": "mcl-v"}


def test_collect_tool_versions_records_none_when_unavailable(monkeypatch):
    monkeypatch.setattr(manifest, "get_tool_version", lambda tool: None)

    assert collect_tool_versions("mmseqs") == {"mmseqs": None, "mcl": None}


# ---------------------------------------------------------------- 记录结构


def test_build_run_record_fills_missing_stages_with_none_and_rounds_wall_time():
    record = _make_record(mode="resume")

    assert record["mode"] == "resume"
    assert record["wall_seconds"] == 60.123
    assert record["stage_seconds"] == {
        "load": 0.5,
        "intra": 1.0,
        "join": None,
        "ssn": None,
        "family": None,
    }
    assert record["tools"] == {"mmseqs": "18.8cc5c", "mcl": "22-282"}
    assert record["config"] == {"family_mode": "collapsed"}
    assert record["results"] == {"n_families": 3}
    for key in ("linc_version", "python", "platform", "started_at", "finished_at"):
        assert record[key]


def test_build_run_record_is_json_serializable():
    json.dumps(_make_record())


# ---------------------------------------------------------------- 读取/追加/原子写入


def test_load_manifest_missing_file_returns_empty_structure(tmp_path):
    data = load_manifest(str(tmp_path / MANIFEST_FILENAME))

    assert data == {"schema_version": SCHEMA_VERSION, "runs": []}


def test_load_manifest_corrupt_json_warns_and_returns_empty(tmp_path, caplog):
    path = tmp_path / MANIFEST_FILENAME
    path.write_text("{not json", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="linc.utils.manifest"):
        data = load_manifest(str(path))

    assert data == {"schema_version": SCHEMA_VERSION, "runs": []}
    assert any("unreadable" in record.message for record in caplog.records)


def test_load_manifest_wrong_structure_warns_and_returns_empty(tmp_path, caplog):
    path = tmp_path / MANIFEST_FILENAME
    path.write_text(json.dumps({"runs": "oops"}), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="linc.utils.manifest"):
        data = load_manifest(str(path))

    assert data["runs"] == []
    assert any("unexpected structure" in record.message for record in caplog.records)


def test_append_run_record_creates_file_and_appends(tmp_path):
    first = _make_record("run")
    second = _make_record("append")

    path = append_run_record(str(tmp_path), first, fresh=True)
    append_run_record(str(tmp_path), second, fresh=False)

    assert path == str(tmp_path / MANIFEST_FILENAME)
    data = json.loads((tmp_path / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert data["schema_version"] == SCHEMA_VERSION
    assert [run["mode"] for run in data["runs"]] == ["run", "append"]


def test_append_run_record_fresh_discards_existing_runs(tmp_path):
    append_run_record(str(tmp_path), _make_record("run"), fresh=True)
    append_run_record(str(tmp_path), _make_record("resume"), fresh=False)

    append_run_record(str(tmp_path), _make_record("run"), fresh=True)

    data = json.loads((tmp_path / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert [run["mode"] for run in data["runs"]] == ["run"]


def test_append_run_record_recovers_from_corrupt_existing_file(tmp_path):
    (tmp_path / MANIFEST_FILENAME).write_text("garbage", encoding="utf-8")

    append_run_record(str(tmp_path), _make_record("resume"), fresh=False)

    data = json.loads((tmp_path / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert [run["mode"] for run in data["runs"]] == ["resume"]


def test_append_run_record_leaves_no_temporary_file(tmp_path):
    append_run_record(str(tmp_path), _make_record(), fresh=True)
    append_run_record(str(tmp_path), _make_record(), fresh=False)

    assert sorted(os.listdir(tmp_path)) == [MANIFEST_FILENAME]


def test_write_manifest_atomic_cleans_temporary_file_when_replace_fails(tmp_path, monkeypatch):
    path = str(tmp_path / MANIFEST_FILENAME)

    def _boom(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _boom)

    try:
        manifest.write_manifest_atomic(path, {"schema_version": SCHEMA_VERSION, "runs": []})
    except OSError as exc:
        assert "simulated replace failure" in str(exc)
    else:
        raise AssertionError("expected OSError to propagate")

    assert os.listdir(tmp_path) == []
