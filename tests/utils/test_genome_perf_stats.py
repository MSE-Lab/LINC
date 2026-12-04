"""linc.utils.genome_perf_stats 单元测试。"""
import logging
import os
from types import SimpleNamespace

import pytest

from linc.utils.genome_perf_stats import (
    COLUMNS,
    build_genome_perf_rows,
    merge_rows,
    read_genome_perf_stats,
    write_genome_perf_stats,
)


def _genome(name: str):
    return SimpleNamespace(source_file_name=name)


_INTRA_ROW = {
    "seconds": 1.23456,
    "n_genes": 5,
    "n_hits": 10,
    "n_hits_pass": 7,
    "n_local_clusters": 3,
    "n_representatives": 4,
}
_JOIN_ROW = {
    "seconds": 0.5,
    "n_query_genes": 8,
    "n_hits": 6,
    "n_hits_touching": 6,
    "n_hits_pass": 5,
    "n_new_clusters": 1,
    "n_merge_events": 0,
    "n_clusters_absorbed": 0,
}


# ---------------------------------------------------------------- build_genome_perf_rows


def test_build_rows_fills_intra_and_join_columns_and_rank():
    genomes = {"G1": _genome("a"), "G2": _genome("b")}
    stats = {"intra": {"G1": _INTRA_ROW}, "join": {"G2": _JOIN_ROW}}

    rows = build_genome_perf_rows(genomes, stats, ["G2", "G1"])

    assert rows["G1"] == {
        "genome_id": "G1",
        "genome_name": "a",
        "intra_seconds": "1.235",
        "intra_n_genes": "5",
        "intra_n_hits": "10",
        "intra_n_hits_pass": "7",
        "intra_n_local_clusters": "3",
        "intra_n_representatives": "4",
        "join_rank": "2",
    }
    assert rows["G2"] == {
        "genome_id": "G2",
        "genome_name": "b",
        "join_seconds": "0.500",
        "join_n_query_genes": "8",
        "join_n_hits": "6",
        "join_n_hits_touching": "6",
        "join_n_hits_pass": "5",
        "join_n_new_clusters": "1",
        "join_n_merge_events": "0",
        "join_n_clusters_absorbed": "0",
        "join_rank": "1",
    }


def test_build_rows_without_stats_or_order_only_has_identity_columns():
    rows = build_genome_perf_rows({"G1": _genome("a")}, None, None)

    assert rows == {"G1": {"genome_id": "G1", "genome_name": "a"}}


def test_build_rows_writes_blank_for_none_values_and_omits_rank_when_not_ordered():
    stats = {"intra": {"G1": {"seconds": None, "n_genes": 2}}, "join": {}}

    rows = build_genome_perf_rows({"G1": _genome("a")}, stats, [])

    assert rows["G1"]["intra_seconds"] == ""
    assert rows["G1"]["intra_n_genes"] == "2"
    assert rows["G1"]["intra_n_hits"] == ""
    assert "join_rank" not in rows["G1"]


def test_build_rows_sanitizes_tabs_and_newlines_in_genome_name():
    rows = build_genome_perf_rows({"G1": _genome("a\tb\nc")}, None, None)

    assert rows["G1"]["genome_name"] == "a b c"


# ---------------------------------------------------------------- merge_rows


def test_merge_rows_new_values_override_and_absent_columns_keep_old_values():
    old = {
        "G1": {"genome_id": "G1", "genome_name": "a", "intra_seconds": "1.000", "join_rank": "1"},
        "G9": {"genome_id": "G9", "genome_name": "z"},
    }
    new = {
        "G1": {"genome_id": "G1", "genome_name": "a2", "join_rank": "2", "join_seconds": "0.100"},
        "G3": {"genome_id": "G3", "genome_name": "c"},
    }
    old_copy = {k: dict(v) for k, v in old.items()}
    new_copy = {k: dict(v) for k, v in new.items()}

    merged = merge_rows(old, new)

    assert merged["G1"] == {
        "genome_id": "G1",
        "genome_name": "a2",
        "intra_seconds": "1.000",
        "join_rank": "2",
        "join_seconds": "0.100",
    }
    assert merged["G9"] == old["G9"]
    assert merged["G3"] == new["G3"]
    # 入参不被修改。
    assert old == old_copy
    assert new == new_copy


def test_merge_rows_with_empty_old_returns_copy_of_new():
    new = {"G1": {"genome_id": "G1", "genome_name": "a"}}

    merged = merge_rows({}, new)

    assert merged == new
    assert merged["G1"] is not new["G1"]


# ---------------------------------------------------------------- write / read


def test_write_then_read_roundtrip_sorted_with_blank_cells(tmp_path):
    path = str(tmp_path / "perf.tsv")
    rows = {
        "G2": {"genome_id": "G2", "genome_name": "b", "intra_n_genes": "3"},
        "G1": {"genome_id": "G1", "genome_name": "a"},
    }

    assert write_genome_perf_stats(path, rows) == path

    lines = open(path, encoding="utf-8").read().splitlines()
    assert lines[0].split("\t") == list(COLUMNS)
    assert [line.split("\t")[0] for line in lines[1:]] == ["G1", "G2"]
    assert all(len(line.split("\t")) == len(COLUMNS) for line in lines)
    assert read_genome_perf_stats(path) == rows
    assert not os.path.exists(path + ".tmp")


def test_write_failure_cleans_temporary_file_and_reraises(tmp_path, monkeypatch):
    path = str(tmp_path / "perf.tsv")

    def _boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", _boom)

    with pytest.raises(OSError):
        write_genome_perf_stats(path, {"G1": {"genome_id": "G1", "genome_name": "a"}})

    assert not os.path.exists(path)
    assert not os.path.exists(path + ".tmp")


def test_write_does_not_touch_existing_file_when_replace_fails(tmp_path, monkeypatch):
    path = str(tmp_path / "perf.tsv")
    write_genome_perf_stats(path, {"G1": {"genome_id": "G1", "genome_name": "old"}})

    def _boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError):
        write_genome_perf_stats(path, {"G1": {"genome_id": "G1", "genome_name": "new"}})
    monkeypatch.undo()

    assert read_genome_perf_stats(path)["G1"]["genome_name"] == "old"


def test_read_missing_file_returns_empty(tmp_path):
    assert read_genome_perf_stats(str(tmp_path / "missing.tsv")) == {}


def test_read_empty_file_returns_empty(tmp_path):
    path = tmp_path / "perf.tsv"
    path.write_text("", encoding="utf-8")

    assert read_genome_perf_stats(str(path)) == {}


def test_read_file_without_genome_id_column_warns_and_returns_empty(tmp_path, caplog):
    path = tmp_path / "perf.tsv"
    path.write_text("foo\tbar\n1\t2\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        assert read_genome_perf_stats(str(path)) == {}

    assert any("Cannot read" in record.getMessage() for record in caplog.records)


def test_read_binary_garbage_warns_and_returns_empty(tmp_path, caplog):
    path = tmp_path / "perf.tsv"
    path.write_bytes(b"\xff\xfe\x00\x80garbage")

    with caplog.at_level(logging.WARNING):
        assert read_genome_perf_stats(str(path)) == {}

    assert any("Cannot read" in record.getMessage() for record in caplog.records)


def test_read_row_with_blank_genome_id_is_treated_as_corrupt(tmp_path):
    path = tmp_path / "perf.tsv"
    path.write_text("\t".join(COLUMNS) + "\n" + "\tname\n", encoding="utf-8")

    assert read_genome_perf_stats(str(path)) == {}


def test_read_ignores_unknown_columns_and_blank_stat_cells(tmp_path):
    path = tmp_path / "perf.tsv"
    path.write_text(
        "genome_id\tgenome_name\tmystery\tintra_n_genes\tjoin_rank\n"
        "G1\ta\tx\t\t3\n",
        encoding="utf-8",
    )

    assert read_genome_perf_stats(str(path)) == {
        "G1": {"genome_id": "G1", "genome_name": "a", "join_rank": "3"}
    }


# ---------------------------------------------------------------- 端到端: 读旧文件 + 合并本次行


def test_resume_like_flow_keeps_intra_columns_and_updates_join_columns(tmp_path):
    path = str(tmp_path / "perf.tsv")
    genomes = {"G1": _genome("a")}
    first = build_genome_perf_rows(
        genomes, {"intra": {"G1": _INTRA_ROW}, "join": {"G1": _JOIN_ROW}}, ["G1"]
    )
    write_genome_perf_stats(path, first)

    rerun_join = dict(_JOIN_ROW, seconds=9.0, n_new_clusters=2)
    second = build_genome_perf_rows(
        genomes, {"intra": {}, "join": {"G1": rerun_join}}, ["G1"]
    )
    write_genome_perf_stats(path, merge_rows(read_genome_perf_stats(path), second))

    row = read_genome_perf_stats(path)["G1"]
    assert row["intra_seconds"] == "1.235"
    assert row["intra_n_genes"] == "5"
    assert row["join_seconds"] == "9.000"
    assert row["join_n_new_clusters"] == "2"
