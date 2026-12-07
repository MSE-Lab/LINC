"""每个基因组的质量与贡献报告(`<-o>/genome_report.tsv`)。

只放纯函数: 输入 `genomes`、`intra_results`、`families`、`processing_order`, 输出每个基因组一行的字典列表,
再原子写成 TSV。不产生任何比对或聚类副作用, 也不影响任何运行结果。

口径说明:
- 核心/壳层/云等分类复用 `linc.pan.analysis.classify_family`, 按基因数累加, 总基因组数仅计
  有效基因组(排除加载失败者), 与 `linc pan` 的分类口径一致; 失败基因组仍保留在表中供质量审计。
- `families_first_seen`: 按 Order-D 处理顺序, 把每个家族记在"最先出现它的基因组"名下。它表示该基因组在处理顺序里新带来了
  多少个家族, 并不等价于"全局簇由谁创建"(MCL 拆分与簇合并会改变家族边界), 且依赖处理顺序。
- `flags` 只做提示, 阈值见下方命名常量。
"""
import os
import statistics
from typing import Dict, Iterable, List, Optional, Sequence

from ..core.entities import GenomeStatus
from ..pan.analysis import PAN_CATEGORIES, build_gene_to_genome, classify_family

GENOME_REPORT_FILENAME = "genome_report.tsv"

# 离群提示阈值(只标记, 不判定)。
MIN_GENOMES_FOR_OUTLIER_FLAGS = 3        # 少于该数量的已加载基因组时不做离群判断
GENE_COUNT_LOW_FACTOR = 0.5              # n_genes < 中位数 * 0.5 -> low_gene_count
GENE_COUNT_HIGH_FACTOR = 2.0             # n_genes > 中位数 * 2.0 -> high_gene_count
COMPRESSION_DEVIATION = 0.1              # |压缩率 - 中位数| > 0.1 -> compression_outlier
UNIQUE_FAMILY_FRACTION = 0.2             # 独有家族数 / 出现的家族数 > 0.2 -> high_unique_families

_CATEGORY_COLUMNS = {
    "core": "genes_core",
    "soft-core": "genes_soft_core",
    "shell": "genes_shell",
    "cloud": "genes_cloud",
    "singleton": "genes_singleton",
}

COLUMNS = [
    "genome_id", "genome_name", "status",
    "n_genes", "n_local_clusters", "n_local_representatives", "n_orphans", "compression_ratio",
    "n_genes_in_families", "n_families",
    *[_CATEGORY_COLUMNS[c] for c in PAN_CATEGORIES],
    "n_unique_families", "families_first_seen", "processing_rank", "flags",
]


def _status_text(status) -> str:
    if isinstance(status, GenomeStatus):
        return status.value
    return str(status) if status is not None else ""


def build_genome_report(
    genomes: dict,
    intra_results: dict,
    families: Sequence,
    processing_order: Optional[Iterable[str]] = None,
) -> List[Dict[str, object]]:
    """返回按 genome_id 排序的行字典列表(列见 `COLUMNS`); 缺失的数值列为 None。"""
    genome_ids = sorted(genomes.keys())
    n_valid_genomes = sum(
        1 for g in genomes.values() if g.status != GenomeStatus.FAILED
    )
    gene_to_genome = build_gene_to_genome(genomes)

    # 顺序: Order-D 处理顺序在前, 不在其中的基因组(如加载失败)按 id 排在后面, 保证首次出现的归属完全确定。
    order = [gid for gid in (processing_order or []) if gid in genomes]
    in_order = set(order)
    full_order = order + [gid for gid in genome_ids if gid not in in_order]
    rank_of = {gid: index for index, gid in enumerate(full_order)}

    stats = {
        gid: {
            "n_genes_in_families": 0,
            "families": 0,
            "unique": 0,
            "first_seen": 0,
            "categories": {category: 0 for category in PAN_CATEGORIES},
        }
        for gid in genome_ids
    }

    for family in families:
        copy_counts: Dict[str, int] = {}
        for gene_id in family.member_genes:
            gid = gene_to_genome.get(gene_id)
            if gid is None:
                continue
            copy_counts[gid] = copy_counts.get(gid, 0) + 1
        if not copy_counts:
            continue
        category = classify_family(len(copy_counts), n_valid_genomes, sum(copy_counts.values()))
        for gid, count in copy_counts.items():
            entry = stats[gid]
            entry["n_genes_in_families"] += count
            entry["families"] += 1
            entry["categories"][category] += count
        if len(copy_counts) == 1:
            stats[next(iter(copy_counts))]["unique"] += 1
        first = min(copy_counts, key=lambda gid: rank_of[gid])
        stats[first]["first_seen"] += 1

    rows: List[Dict[str, object]] = []
    for gid in genome_ids:
        genome = genomes[gid]
        intra = intra_results.get(gid)
        entry = stats[gid]
        n_genes = intra.n_genes if intra is not None else None
        n_reps = intra.n_representatives if intra is not None else None
        compression = None
        if intra is not None and intra.n_genes > 0:
            compression = round(intra.n_representatives / intra.n_genes, 4)
        row: Dict[str, object] = {
            "genome_id": gid,
            "genome_name": genome.source_file_name or gid,
            "status": _status_text(genome.status),
            "n_genes": n_genes,
            "n_local_clusters": intra.n_clusters if intra is not None else None,
            "n_local_representatives": n_reps,
            "n_orphans": len(intra.orphan_genes) if intra is not None else None,
            "compression_ratio": compression,
            "n_genes_in_families": entry["n_genes_in_families"],
            "n_families": entry["families"],
            "n_unique_families": entry["unique"],
            "families_first_seen": entry["first_seen"],
            "processing_rank": (order.index(gid) + 1) if gid in in_order else None,
            "flags": "",
        }
        for category in PAN_CATEGORIES:
            row[_CATEGORY_COLUMNS[category]] = entry["categories"][category]
        rows.append(row)

    _apply_flags(rows)
    return rows


def _apply_flags(rows: List[Dict[str, object]]) -> None:
    """就地写入 `flags` 列(分号分隔); 无提示则为空串。"""
    loaded = [
        row for row in rows
        if row["status"] == GenomeStatus.LOADED.value and row["n_genes"] is not None
    ]
    loaded_ids = {id(row) for row in loaded}
    median_genes = median_compression = None
    if len(loaded) >= MIN_GENOMES_FOR_OUTLIER_FLAGS:
        median_genes = statistics.median(row["n_genes"] for row in loaded)
        ratios = [row["compression_ratio"] for row in loaded if row["compression_ratio"] is not None]
        if ratios:
            median_compression = statistics.median(ratios)

    for row in rows:
        flags: List[str] = []
        if row["status"] == GenomeStatus.FAILED.value:
            flags.append("failed")
        elif id(row) in loaded_ids:
            if median_genes:
                if row["n_genes"] < median_genes * GENE_COUNT_LOW_FACTOR:
                    flags.append("low_gene_count")
                elif row["n_genes"] > median_genes * GENE_COUNT_HIGH_FACTOR:
                    flags.append("high_gene_count")
            if (
                median_compression is not None
                and row["compression_ratio"] is not None
                and abs(row["compression_ratio"] - median_compression) > COMPRESSION_DEVIATION
            ):
                flags.append("compression_outlier")
            if (
                len(loaded) >= MIN_GENOMES_FOR_OUTLIER_FLAGS
                and row["n_families"]
                and row["n_unique_families"] / row["n_families"] > UNIQUE_FAMILY_FRACTION
            ):
                flags.append("high_unique_families")
        row["flags"] = ";".join(flags)


def _cell(value: object) -> str:
    return "" if value is None else str(value)


def write_genome_report(rows: List[Dict[str, object]], path: str) -> str:
    """原子写出 TSV(先写 `.tmp` 再 `os.replace`, 不加 fsync), 返回 `path`。"""
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write("\t".join(COLUMNS) + "\n")
            for row in rows:
                fh.write("\t".join(_cell(row.get(column)) for column in COLUMNS) + "\n")
        os.replace(tmp_path, path)
    except BaseException:
        # 写入或改名失败时清理残留的 .tmp, 异常原样抛出
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return path
