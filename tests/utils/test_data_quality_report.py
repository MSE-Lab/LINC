"""linc.utils.data_quality_report 单元测试。"""
import logging
import os
from types import SimpleNamespace

import pytest

from linc.utils import data_quality_report as dqr
from linc.utils.data_quality_report import (
    COLUMNS,
    INFORMATIONAL_CATEGORIES,
    QualityEvent,
    QualityEventCollector,
    count_issues,
    events_to_rows,
    merge_rows,
    read_data_quality_report,
    write_data_quality_report,
)


def _event(item="x", genome_id="G1", category=dqr.SEQUENCE_NORMALIZED, stage=dqr.STAGE_LOAD, **kw):
    return QualityEvent(stage=stage, category=category, genome_id=genome_id, item=item, **kw)


def _row(stage="load", category="c", genome_id="G1", item="", count="1", detail="", genome_name=""):
    return {
        "stage": stage,
        "category": category,
        "genome_id": genome_id,
        "genome_name": genome_name,
        "item": item,
        "count": count,
        "detail": detail,
    }


# ---------------------------------------------------------------- QualityEventCollector


def test_collector_keeps_first_n_and_appends_overflow_summary():
    collector = QualityEventCollector(max_items=3)
    for i in range(5):
        collector.add(_event(item=f"s{i}", genome_name="gA"))

    events = collector.events()

    assert [e.item for e in events[:3]] == ["s0", "s1", "s2"]
    assert len(events) == 4
    summary = events[3]
    assert summary.item == ""
    assert summary.count == 2
    assert summary.category == dqr.SEQUENCE_NORMALIZED
    assert summary.genome_id == "G1"
    assert summary.genome_name == "gA"
    assert "2 more" in summary.detail


def test_collector_without_overflow_has_no_summary_row():
    collector = QualityEventCollector(max_items=3)
    for i in range(3):
        collector.add(_event(item=f"s{i}"))

    assert len(collector.events()) == 3


def test_collector_limits_each_genome_and_category_separately():
    collector = QualityEventCollector(max_items=2)
    for genome_id in ("G1", "G2"):
        for i in range(3):
            collector.add(_event(item=f"s{i}", genome_id=genome_id))
    for i in range(3):
        collector.add(_event(item=f"e{i}", category=dqr.RECORD_SKIPPED_EMPTY))

    events = collector.events()
    summaries = [e for e in events if e.item == ""]

    assert len(events) == 3 * 2 + 3
    assert sorted((e.genome_id, e.category, e.count) for e in summaries) == [
        ("G1", dqr.RECORD_SKIPPED_EMPTY, 1),
        ("G1", dqr.SEQUENCE_NORMALIZED, 1),
        ("G2", dqr.SEQUENCE_NORMALIZED, 1),
    ]


def test_collector_does_not_limit_events_without_item():
    collector = QualityEventCollector(max_items=1)
    for i in range(5):
        collector.add(QualityEvent(stage=dqr.STAGE_LOAD, category=dqr.GENOME_FAILED, genome_id=f"G{i}"))

    assert len(collector.events()) == 5


def test_collector_default_limit_is_fifty():
    collector = QualityEventCollector()
    for i in range(dqr.MAX_ITEMS_PER_GROUP + 7):
        collector.add(_event(item=f"s{i}"))

    events = collector.events()

    assert dqr.MAX_ITEMS_PER_GROUP == 50
    assert len(events) == 51
    assert events[-1].count == 7


def test_collector_events_can_be_called_repeatedly_without_growing():
    collector = QualityEventCollector(max_items=1)
    collector.add(_event(item="a"))
    collector.add(_event(item="b"))

    assert collector.events() == collector.events()
    assert len(collector.events()) == 2


# ---------------------------------------------------------------- events_to_rows


def _genome(name, genes=()):
    return SimpleNamespace(source_file_name=name, genes=list(genes))


def _gene(gene_id, original):
    return SimpleNamespace(gene_id=gene_id, original_header=original)


def test_events_to_rows_fills_genome_name_from_genomes_when_missing():
    rows = events_to_rows([_event(item="s1")], {"G1": _genome("alpha")})

    assert rows[0]["genome_name"] == "alpha"
    assert rows[0]["item"] == "s1"
    assert rows[0]["count"] == "1"


def test_events_to_rows_keeps_explicit_genome_name_and_unknown_genome_blank():
    rows = events_to_rows(
        [_event(item="s1", genome_name="explicit"), _event(item="s2", genome_id="G9")],
        {"G1": _genome("alpha")},
    )

    assert rows[0]["genome_name"] == "explicit"
    assert rows[1]["genome_name"] == ""


def test_events_to_rows_translates_family_items_to_original_ids():
    genomes = {"G1": _genome("alpha", [_gene("G1|1", "orfA"), _gene("G1|2", None)])}
    events = [
        _event(item="G1|1", stage=dqr.STAGE_FAMILY, category=dqr.MCL_MISSING_NODES_BACKFILLED),
        _event(item="G1|2", stage=dqr.STAGE_FAMILY, category=dqr.MCL_MISSING_NODES_BACKFILLED),
        _event(item="G7|5", stage=dqr.STAGE_FAMILY, category=dqr.COLLAPSE_ANCHOR_MISSING, genome_id="G7"),
    ]

    rows = events_to_rows(events, genomes)

    assert [r["item"] for r in rows] == ["orfA", "G1|2", "G7|5"]
    assert rows[0]["genome_name"] == "alpha"


def test_events_to_rows_does_not_translate_load_stage_items():
    genomes = {"G1": _genome("alpha", [_gene("G1|1", "orfA")])}

    rows = events_to_rows([_event(item="G1|1")], genomes)

    assert rows[0]["item"] == "G1|1"


def test_events_to_rows_does_not_touch_genes_when_no_family_item_present():
    # genome 没有 genes 属性: 只有 load 事件时不应构建 gene_id 映射。
    genomes = {"G1": SimpleNamespace(source_file_name="alpha")}

    rows = events_to_rows([_event(item="s1")], genomes)

    assert rows[0]["genome_name"] == "alpha"


def test_events_to_rows_sanitizes_tabs_and_newlines():
    rows = events_to_rows([_event(item="a\tb", detail="line1\nline2\r")], {})

    assert rows[0]["item"] == "a b"
    assert rows[0]["detail"] == "line1 line2 "


def test_events_to_rows_without_genomes_and_empty_events():
    assert events_to_rows([], None) == []
    assert events_to_rows([_event(item="s")], None)[0]["genome_name"] == ""


# ---------------------------------------------------------------- merge_rows


def test_merge_rows_drops_replaced_stage_rows_and_keeps_others():
    old = [
        _row(stage="load", item="old_load"),
        _row(stage="family", item="old_family"),
    ]
    new = [_row(stage="family", item="new_family")]

    merged = merge_rows(old, new, {"family"})

    assert [r["item"] for r in merged] == ["old_load", "new_family"]


def test_merge_rows_without_replace_stages_appends_new_rows():
    old = [_row(stage="load", item="a"), _row(stage="family", item="f")]
    new = [_row(stage="load", item="b")]

    merged = merge_rows(old, new, set())

    # load 行在前(历史在前、新增在后), family 行在后。
    assert [r["item"] for r in merged] == ["a", "b", "f"]


def test_merge_rows_replacing_load_keeps_old_family_rows():
    old = [_row(stage="load", item="a"), _row(stage="family", item="f")]
    new = [_row(stage="load", item="b")]

    merged = merge_rows(old, new, {"load"})

    assert [r["item"] for r in merged] == ["b", "f"]


def test_merge_rows_does_not_mutate_inputs():
    old = [_row(stage="load", item="a")]
    new = [_row(stage="family", item="f")]
    old_copy = [dict(r) for r in old]
    new_copy = [dict(r) for r in new]

    merged = merge_rows(old, new, {"family"})
    merged[0]["item"] = "changed"

    assert old == old_copy
    assert new == new_copy


def test_merge_rows_sorts_load_before_family_even_when_new_load_comes_last():
    old = [_row(stage="family", item="f")]
    new = [_row(stage="load", item="l")]

    merged = merge_rows(old, new, set())

    assert [r["stage"] for r in merged] == ["load", "family"]


# ---------------------------------------------------------------- count_issues


def test_count_issues_excludes_informational_categories():
    rows = [
        _row(category=dqr.MCL_SKIPPED_SMALL_COMPONENTS, stage="family", count="8146"),
        _row(category=dqr.GENOME_FAILED),
        _row(category=dqr.SEQUENCE_NORMALIZED),
    ]

    assert dqr.MCL_SKIPPED_SMALL_COMPONENTS in INFORMATIONAL_CATEGORIES
    assert count_issues(rows) == 2
    assert count_issues([]) == 0


# ---------------------------------------------------------------- read / write


def test_write_then_read_roundtrip(tmp_path):
    path = str(tmp_path / dqr.FILE_NAME)
    rows = [
        _row(stage="load", category="genome_failed", genome_id="G2", genome_name="b", detail="x"),
        _row(stage="family", category="mcl_missing_nodes_backfilled", item="orf1", count="3"),
    ]

    assert write_data_quality_report(path, rows) == path

    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    assert lines[0] == "\t".join(COLUMNS)
    assert read_data_quality_report(path) == rows


def test_write_with_no_rows_writes_header_only(tmp_path):
    path = str(tmp_path / dqr.FILE_NAME)

    write_data_quality_report(path, [])

    with open(path, encoding="utf-8") as fh:
        assert fh.read() == "\t".join(COLUMNS) + "\n"
    assert read_data_quality_report(path) == []


def test_write_leaves_no_tmp_file(tmp_path):
    path = str(tmp_path / dqr.FILE_NAME)

    write_data_quality_report(path, [_row()])

    assert os.listdir(tmp_path) == [dqr.FILE_NAME]


def test_write_cleans_tmp_file_and_reraises_when_replace_fails(tmp_path, monkeypatch):
    path = str(tmp_path / dqr.FILE_NAME)

    def boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(dqr.os, "replace", boom)

    with pytest.raises(OSError, match="replace failed"):
        write_data_quality_report(path, [_row()])

    assert os.listdir(tmp_path) == []


def test_write_sanitizes_cell_values(tmp_path):
    path = str(tmp_path / dqr.FILE_NAME)

    write_data_quality_report(path, [_row(detail="a\tb\nc")])

    assert read_data_quality_report(path)[0]["detail"] == "a b c"


def test_read_missing_file_returns_empty(tmp_path):
    assert read_data_quality_report(str(tmp_path / "nope.tsv")) == []


def test_read_empty_file_returns_empty(tmp_path):
    path = tmp_path / dqr.FILE_NAME
    path.write_text("", encoding="utf-8")

    assert read_data_quality_report(str(path)) == []


def test_read_unexpected_header_warns_and_returns_empty(tmp_path, caplog):
    path = tmp_path / dqr.FILE_NAME
    path.write_text("foo\tbar\n1\t2\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="linc.utils.data_quality_report"):
        rows = read_data_quality_report(str(path))

    assert rows == []
    assert any("Cannot read" in record.getMessage() for record in caplog.records)


def test_read_row_with_wrong_column_count_warns_and_returns_empty(tmp_path, caplog):
    path = tmp_path / dqr.FILE_NAME
    path.write_text("\t".join(COLUMNS) + "\nload\tgenome_failed\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="linc.utils.data_quality_report"):
        rows = read_data_quality_report(str(path))

    assert rows == []
    assert any("Cannot read" in record.getMessage() for record in caplog.records)


def test_read_non_utf8_file_warns_and_returns_empty(tmp_path, caplog):
    path = tmp_path / dqr.FILE_NAME
    path.write_bytes(b"\xff\xfe\xfa")

    with caplog.at_level(logging.WARNING, logger="linc.utils.data_quality_report"):
        rows = read_data_quality_report(str(path))

    assert rows == []
