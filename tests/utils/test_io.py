"""tests for linc.utils.io: file_sha256, atomic_write_json, atomic_write_tsv."""

import hashlib
import json

import pytest

from linc.utils.io import atomic_write_json, atomic_write_tsv, file_sha256


def test_file_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "sample.bin"
    payload = b"LINC" * 512 + b"tail"
    path.write_bytes(payload)
    assert file_sha256(str(path), chunk_bytes=256) == hashlib.sha256(payload).hexdigest()


def test_atomic_write_json_writes_and_cleans_tmp_on_error(tmp_path):
    target = tmp_path / "data.json"
    atomic_write_json(str(target), {"a": 1, "b": ["x"]})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1, "b": ["x"]}
    assert not (tmp_path / "data.json.tmp").exists()

    bad_target = tmp_path / "bad.json"
    with pytest.raises(TypeError):
        atomic_write_json(str(bad_target), {"bad": object()})
    assert not bad_target.exists()
    assert not (tmp_path / "bad.json.tmp").exists()


def test_atomic_write_tsv_writes_rows_and_handles_none(tmp_path):
    target = tmp_path / "table.tsv"
    atomic_write_tsv(
        str(target),
        ["col1", "col2"],
        [{"col1": "a", "col2": None}, {"col1": "b", "col2": 42}],
    )
    assert target.read_text(encoding="utf-8") == "col1\tcol2\na\t\nb\t42\n"
    assert not (tmp_path / "table.tsv.tmp").exists()
