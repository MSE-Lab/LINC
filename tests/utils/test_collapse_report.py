"""linc.utils.collapse_report 的单元测试(折叠映射报告 collapse_map.tsv)。"""
import os

from linc.core.entities import Gene, Genome, OrthologFamily
from linc.engine.collapse import KIND_GLOBAL_MEMBER, KIND_LOCAL_MEMBER, CollapseRecord
from linc.utils.collapse_report import (
    COLLAPSE_MAP_FILENAME,
    COLUMNS,
    build_collapse_rows,
    write_collapse_map,
)


def _genome(genome_id: str, n_genes: int, name: str = None, headers: bool = True) -> Genome:
    genes = [
        Gene(
            gene_id=f"{genome_id}|{i}",
            genome_id=genome_id,
            length=10,
            original_header=f"{genome_id}_g{i}" if headers else None,
        )
        for i in range(1, n_genes + 1)
    ]
    return Genome(
        genome_id=genome_id,
        file_path=f"/x/{genome_id}.faa",
        genes=genes,
        source_file_name=name if name is not None else f"name_{genome_id}",
    )


def _family(family_id: str, members) -> OrthologFamily:
    return OrthologFamily(family_id=family_id, component_id=0, member_genes=set(members))


def _fixture():
    genomes = {"G1": _genome("G1", 3), "G2": _genome("G2", 2)}
    details = {
        "G2|2": CollapseRecord(
            anchor="G1|1", kind=KIND_GLOBAL_MEMBER, identity=0.91234, coverage=0.8, via=None,
        ),
        "G1|3": CollapseRecord(
            anchor="G1|1", kind=KIND_LOCAL_MEMBER, identity=None, coverage=None, via="G1|2",
        ),
    }
    families = [
        _family("OG0000000", ["G1|1", "G2|2", "G1|3", "G1|2"]),
        _family("OG0000001", ["G2|1"]),
    ]
    return genomes, details, families


def test_rows_use_original_ids_genome_names_and_family_ids_sorted_by_gene():
    genomes, details, families = _fixture()

    rows = build_collapse_rows(details, genomes, families)

    assert [row["gene"] for row in rows] == ["G1_g3", "G2_g2"]
    local_row, global_row = rows
    assert local_row == {
        "gene": "G1_g3",
        "genome_name": "name_G1",
        "anchor": "G1_g1",
        "anchor_genome_name": "name_G1",
        "kind": KIND_LOCAL_MEMBER,
        "identity": None,
        "coverage": None,
        "via": "G1_g2",
        "family_id": "OG0000000",
    }
    assert global_row["gene"] == "G2_g2"
    assert global_row["genome_name"] == "name_G2"
    assert global_row["anchor"] == "G1_g1"
    assert global_row["anchor_genome_name"] == "name_G1"
    assert global_row["kind"] == KIND_GLOBAL_MEMBER
    assert global_row["identity"] == 0.91234
    assert global_row["coverage"] == 0.8
    assert global_row["via"] is None
    assert global_row["family_id"] == "OG0000000"


def test_row_keys_match_columns():
    genomes, details, families = _fixture()
    rows = build_collapse_rows(details, genomes, families)
    assert all(list(row.keys()) == COLUMNS for row in rows)


def test_gene_not_in_any_family_has_empty_family_id():
    genomes, details, _ = _fixture()
    rows = build_collapse_rows(details, genomes, [])
    assert all(row["family_id"] is None for row in rows)


def test_missing_original_header_falls_back_to_internal_gene_id():
    genomes = {"G1": _genome("G1", 2, headers=False)}
    details = {"G1|2": CollapseRecord(anchor="G1|1", kind=KIND_GLOBAL_MEMBER, identity=0.9, coverage=0.9)}

    rows = build_collapse_rows(details, genomes, [])

    assert rows[0]["gene"] == "G1|2"
    assert rows[0]["anchor"] == "G1|1"


def test_missing_source_file_name_falls_back_to_genome_id():
    genomes = {"G1": _genome("G1", 2, name="")}
    details = {"G1|2": CollapseRecord(anchor="G1|1", kind=KIND_GLOBAL_MEMBER, identity=0.9, coverage=0.9)}

    rows = build_collapse_rows(details, genomes, [])

    assert rows[0]["genome_name"] == "G1"
    assert rows[0]["anchor_genome_name"] == "G1"


def test_empty_details_gives_no_rows():
    genomes, _, families = _fixture()
    assert build_collapse_rows({}, genomes, families) == []


def test_write_produces_header_and_formatted_rows_without_tmp_residue(tmp_path):
    genomes, details, families = _fixture()
    rows = build_collapse_rows(details, genomes, families)
    path = str(tmp_path / COLLAPSE_MAP_FILENAME)

    returned = write_collapse_map(rows, path)

    assert returned == path
    assert not os.path.exists(path + ".tmp")
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    assert lines[0] == "\t".join(COLUMNS)
    assert len(lines) == 3
    # 局部成员: identity/coverage/空值留空, via 有值
    assert lines[1].split("\t") == [
        "G1_g3", "name_G1", "G1_g1", "name_G1", KIND_LOCAL_MEMBER, "", "", "G1_g2", "OG0000000",
    ]
    # 全局成员: 数值保留 4 位小数, via 留空
    assert lines[2].split("\t") == [
        "G2_g2", "name_G2", "G1_g1", "name_G1", KIND_GLOBAL_MEMBER, "0.9123", "0.8000", "", "OG0000000",
    ]


def test_write_overwrites_existing_file(tmp_path):
    genomes, details, families = _fixture()
    path = str(tmp_path / COLLAPSE_MAP_FILENAME)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("stale\n")

    write_collapse_map(build_collapse_rows(details, genomes, families), path)

    with open(path, encoding="utf-8") as fh:
        assert "stale" not in fh.read()


def test_write_collapse_map_cleans_temporary_file_when_replace_fails(tmp_path, monkeypatch):
    path = str(tmp_path / COLLAPSE_MAP_FILENAME)

    def _boom(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _boom)

    try:
        write_collapse_map([], path)
    except OSError as exc:
        assert "simulated replace failure" in str(exc)
    else:
        raise AssertionError("expected OSError to propagate")

    assert os.listdir(tmp_path) == []
