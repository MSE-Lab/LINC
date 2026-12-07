"""linc.utils.genome_report 的单元测试(每个基因组的质量与贡献报告 genome_report.tsv)。"""
import os

from linc.core.entities import (
    Gene,
    Genome,
    GenomeIntraResult,
    GenomeStatus,
    OrthologFamily,
)
from linc.utils.genome_report import (
    COLUMNS,
    build_genome_report,
    write_genome_report,
)


def _genome(genome_id: str, n_genes: int, status=GenomeStatus.LOADED) -> Genome:
    genes = [
        Gene(gene_id=f"{genome_id}|{i}", genome_id=genome_id, length=10, original_header=f"{genome_id}_g{i}")
        for i in range(1, n_genes + 1)
    ]
    return Genome(
        genome_id=genome_id,
        file_path=f"/x/{genome_id}.faa",
        genes=genes,
        status=status,
        source_file_name=f"name_{genome_id}",
    )


def _intra(genome_id: str, n_genes: int, n_reps: int = None, n_orphans: int = 0) -> GenomeIntraResult:
    n_reps = n_genes if n_reps is None else n_reps
    return GenomeIntraResult(
        genome_id=genome_id,
        orphan_genes=[f"{genome_id}|{i}" for i in range(1, n_orphans + 1)],
        n_genes=n_genes,
        n_clusters=n_genes,
        n_representatives=n_reps,
    )


def _family(family_id: str, members) -> OrthologFamily:
    return OrthologFamily(family_id=family_id, component_id=0, member_genes=set(members))


def _four_genome_fixture():
    genomes = {gid: _genome(gid, n) for gid, n in (("G1", 2), ("G2", 2), ("G3", 3), ("G4", 2))}
    intra = {gid: _intra(gid, len(g.genes)) for gid, g in genomes.items()}
    families = [
        _family("OG0000000", ["G1|1", "G2|1", "G3|1", "G4|1"]),  # 4/4 个基因组 -> core
        _family("OG0000001", ["G1|2", "G2|2"]),                  # 2/4 -> shell
        _family("OG0000002", ["G3|2", "G3|3"]),                  # 仅 G3, 2 个成员, 1/4 -> shell, 独有
        _family("OG0000003", ["G4|2"]),                          # 仅 1 个成员 -> singleton, 独有
    ]
    return genomes, intra, families


def _by_id(rows):
    return {row["genome_id"]: row for row in rows}


def test_counts_categories_unique_and_first_seen_follow_processing_order():
    genomes, intra, families = _four_genome_fixture()

    rows = _by_id(build_genome_report(genomes, intra, families, ["G3", "G1", "G4", "G2"]))

    assert [row for row in rows] == ["G1", "G2", "G3", "G4"]
    # 家族 OG..0 记给 G3(最先处理), OG..1 记给 G1, OG..2 记给 G3, OG..3 记给 G4
    assert {gid: row["families_first_seen"] for gid, row in rows.items()} == {
        "G1": 1, "G2": 0, "G3": 2, "G4": 1,
    }
    assert {gid: row["n_unique_families"] for gid, row in rows.items()} == {
        "G1": 0, "G2": 0, "G3": 1, "G4": 1,
    }
    assert {gid: row["n_families"] for gid, row in rows.items()} == {
        "G1": 2, "G2": 2, "G3": 2, "G4": 2,
    }
    assert {gid: row["n_genes_in_families"] for gid, row in rows.items()} == {
        "G1": 2, "G2": 2, "G3": 3, "G4": 2,
    }
    # 分类按基因数累加(与 linc pan 的 per_genome_breakdown 一致)
    assert {gid: row["genes_core"] for gid, row in rows.items()} == {"G1": 1, "G2": 1, "G3": 1, "G4": 1}
    assert {gid: row["genes_shell"] for gid, row in rows.items()} == {"G1": 1, "G2": 1, "G3": 2, "G4": 0}
    assert {gid: row["genes_singleton"] for gid, row in rows.items()} == {"G1": 0, "G2": 0, "G3": 0, "G4": 1}
    assert all(row["genes_soft_core"] == 0 and row["genes_cloud"] == 0 for row in rows.values())
    assert {gid: row["processing_rank"] for gid, row in rows.items()} == {
        "G3": 1, "G1": 2, "G4": 3, "G2": 4,
    }


def test_first_seen_changes_when_processing_order_changes():
    genomes, intra, families = _four_genome_fixture()

    rows = _by_id(build_genome_report(genomes, intra, families, ["G4", "G2", "G1", "G3"]))

    # OG..0 记给 G4, OG..1 记给 G2, OG..2 记给 G3, OG..3 记给 G4
    assert {gid: row["families_first_seen"] for gid, row in rows.items()} == {
        "G1": 0, "G2": 1, "G3": 1, "G4": 2,
    }
    assert sum(row["families_first_seen"] for row in rows.values()) == len(families)


def test_intra_columns_and_names_are_reported():
    genomes = {"G1": _genome("G1", 10), "G2": _genome("G2", 4)}
    intra = {"G1": _intra("G1", 10, n_reps=8, n_orphans=3), "G2": _intra("G2", 4)}

    rows = _by_id(build_genome_report(genomes, intra, [], ["G1", "G2"]))

    assert rows["G1"]["genome_name"] == "name_G1"
    assert rows["G1"]["status"] == "loaded"
    assert rows["G1"]["n_genes"] == 10
    assert rows["G1"]["n_local_clusters"] == 10
    assert rows["G1"]["n_local_representatives"] == 8
    assert rows["G1"]["n_orphans"] == 3
    assert rows["G1"]["compression_ratio"] == 0.8


def test_empty_families_yield_zero_family_columns():
    genomes = {"G1": _genome("G1", 2)}
    intra = {"G1": _intra("G1", 2)}

    row = build_genome_report(genomes, intra, [], ["G1"])[0]

    for column in (
        "n_genes_in_families", "n_families", "n_unique_families", "families_first_seen",
        "genes_core", "genes_soft_core", "genes_shell", "genes_cloud", "genes_singleton",
    ):
        assert row[column] == 0


def test_failed_genome_has_empty_intra_columns_and_failed_flag():
    genomes = {
        "G1": _genome("G1", 2),
        "G2": Genome(genome_id="G2", file_path="/x/bad.faa", genes=[], status=GenomeStatus.FAILED,
                     source_file_name="bad"),
    }
    intra = {"G1": _intra("G1", 2)}
    families = [_family("OG0000000", ["G1|1", "G1|2"])]

    rows = _by_id(build_genome_report(genomes, intra, families, ["G1"]))

    failed = rows["G2"]
    assert failed["status"] == "failed"
    assert failed["flags"] == "failed"
    for column in ("n_genes", "n_local_clusters", "n_local_representatives", "n_orphans", "compression_ratio"):
        assert failed[column] is None
    assert failed["n_families"] == 0
    assert failed["processing_rank"] is None
    # 回归测试(B3): 仅 G1 加载成功、G2 失败时, 覆盖 G1 的 2 成员家族仍是 core(1/1), 不被 G2 拉成 shell(1/2)
    assert rows["G1"]["genes_core"] == 2
    assert rows["G1"]["genes_shell"] == 0


def test_missing_processing_order_falls_back_to_id_order():
    genomes, intra, families = _four_genome_fixture()

    rows = _by_id(build_genome_report(genomes, intra, families, None))

    assert all(row["processing_rank"] is None for row in rows.values())
    # 按 id 顺序: OG..0 记给 G1, OG..1 记给 G1, OG..2 记给 G3, OG..3 记给 G4
    assert {gid: row["families_first_seen"] for gid, row in rows.items()} == {
        "G1": 2, "G2": 0, "G3": 1, "G4": 1,
    }


def test_unique_family_fraction_flag_in_fixture():
    genomes, intra, families = _four_genome_fixture()

    rows = _by_id(build_genome_report(genomes, intra, families, ["G3", "G1", "G4", "G2"]))

    # G3、G4 的 2 个家族里各有 1 个独有(50% > 20%); G1、G2 没有独有家族。
    assert rows["G1"]["flags"] == ""
    assert rows["G2"]["flags"] == ""
    assert rows["G3"]["flags"] == "high_unique_families"
    assert rows["G4"]["flags"] == "high_unique_families"


def test_gene_count_flags():
    genomes = {gid: _genome(gid, 0) for gid in ("G1", "G2", "G3", "G4", "G5")}
    intra = {
        "G1": _intra("G1", 100), "G2": _intra("G2", 100), "G3": _intra("G3", 100),
        "G4": _intra("G4", 40),    # < 100 * 0.5
        "G5": _intra("G5", 250),   # > 100 * 2.0
    }

    rows = _by_id(build_genome_report(genomes, intra, [], ["G1", "G2", "G3", "G4", "G5"]))

    assert rows["G1"]["flags"] == ""
    assert rows["G4"]["flags"] == "low_gene_count"
    assert rows["G5"]["flags"] == "high_gene_count"


def test_gene_count_flag_boundaries_are_exclusive():
    genomes = {gid: _genome(gid, 0) for gid in ("G1", "G2", "G3", "G4", "G5")}
    intra = {
        "G1": _intra("G1", 100), "G2": _intra("G2", 100), "G3": _intra("G3", 100),
        "G4": _intra("G4", 50),    # 恰好 = 中位数 * 0.5, 不标记
        "G5": _intra("G5", 200),   # 恰好 = 中位数 * 2.0, 不标记
    }

    rows = _by_id(build_genome_report(genomes, intra, [], []))

    assert all(row["flags"] == "" for row in rows.values())


def test_compression_outlier_flag():
    genomes = {gid: _genome(gid, 0) for gid in ("G1", "G2", "G3", "G4")}
    intra = {
        "G1": _intra("G1", 100, n_reps=90), "G2": _intra("G2", 100, n_reps=90),
        "G3": _intra("G3", 100, n_reps=90),
        "G4": _intra("G4", 100, n_reps=60),   # 0.6 与中位数 0.9 相差 0.3 > 0.1
    }

    rows = _by_id(build_genome_report(genomes, intra, [], []))

    assert rows["G1"]["flags"] == ""
    assert rows["G4"]["flags"] == "compression_outlier"


def test_no_outlier_flags_with_fewer_than_three_loaded_genomes():
    genomes = {"G1": _genome("G1", 0), "G2": _genome("G2", 0)}
    intra = {"G1": _intra("G1", 1000), "G2": _intra("G2", 10, n_reps=2)}

    rows = _by_id(build_genome_report(genomes, intra, [], []))

    assert rows["G1"]["flags"] == ""
    assert rows["G2"]["flags"] == ""


def test_write_genome_report_writes_header_rows_and_empty_cells(tmp_path):
    genomes = {
        "G1": _genome("G1", 2),
        "G2": Genome(genome_id="G2", file_path="/x/bad.faa", genes=[], status=GenomeStatus.FAILED,
                     source_file_name="bad"),
    }
    intra = {"G1": _intra("G1", 2)}
    families = [_family("OG0000000", ["G1|1", "G1|2"])]
    rows = build_genome_report(genomes, intra, families, ["G1"])
    path = str(tmp_path / "genome_report.tsv")

    returned = write_genome_report(rows, path)

    assert returned == path
    lines = (tmp_path / "genome_report.tsv").read_text(encoding="utf-8").splitlines()
    assert lines[0].split("\t") == COLUMNS
    assert len(lines) == 3
    first = dict(zip(COLUMNS, lines[1].split("\t")))
    assert first["genome_id"] == "G1"
    assert first["genome_name"] == "name_G1"
    assert first["n_genes"] == "2"
    assert first["processing_rank"] == "1"
    failed = dict(zip(COLUMNS, lines[2].split("\t")))
    assert failed["status"] == "failed"
    assert failed["n_genes"] == ""
    assert failed["processing_rank"] == ""
    assert failed["flags"] == "failed"
    assert all(len(line.split("\t")) == len(COLUMNS) for line in lines)


def test_write_genome_report_leaves_no_temporary_file(tmp_path):
    genomes, intra, families = _four_genome_fixture()
    rows = build_genome_report(genomes, intra, families, ["G1", "G2", "G3", "G4"])

    write_genome_report(rows, str(tmp_path / "genome_report.tsv"))
    write_genome_report(rows, str(tmp_path / "genome_report.tsv"))

    assert sorted(os.listdir(tmp_path)) == ["genome_report.tsv"]


def test_write_genome_report_cleans_temporary_file_when_replace_fails(tmp_path, monkeypatch):
    path = str(tmp_path / "genome_report.tsv")

    def _boom(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _boom)

    try:
        write_genome_report([], path)
    except OSError as exc:
        assert "simulated replace failure" in str(exc)
    else:
        raise AssertionError("expected OSError to propagate")

    assert os.listdir(tmp_path) == []
