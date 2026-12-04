"""折叠映射报告(`<-o>/collapse_map.tsv`)。

只放纯函数: 输入折叠细节 `{被折叠基因: CollapseRecord}`、`genomes`、`families`, 输出每个被折叠基因一行的字典列表,
再原子写成 TSV。不产生任何比对或聚类副作用, 也不影响任何运行结果。

列说明:
- `gene` / `genome_name`: 被折叠基因(原始序列 ID)及其基因组文件名。
- `anchor` / `anchor_genome_name`: 锚点全局代表(原始序列 ID)及其基因组文件名。
- `kind`: `global_member`(凭 SSN 高置信边依附)或 `local_member`(随局部代表折叠)。
- `identity` / `coverage`: 依附证据; 局部成员没有 pairwise 记录时留空。
- `via`: 局部成员经由的局部代表(原始序列 ID); 全局成员留空。
- `family_id`: 该基因最终所在家族, 对应 `Orthogroups.txt`; 不在任何家族时留空。

只在 family_mode=collapsed 且本次实际计算了折叠映射时才有内容; 空映射不写文件。
"""
import os
from typing import Dict, List, Mapping, Optional, Sequence

from ..engine.collapse import CollapseRecord

COLLAPSE_MAP_FILENAME = "collapse_map.tsv"

COLUMNS = [
    "gene", "genome_name", "anchor", "anchor_genome_name",
    "kind", "identity", "coverage", "via", "family_id",
]


def build_collapse_rows(
    details: Mapping[str, CollapseRecord],
    genomes: dict,
    families: Sequence,
) -> List[Dict[str, object]]:
    """返回按原始序列 ID 排序的行字典列表(列见 `COLUMNS`); 缺失的值为 None。

    内部 gene_id 经 genomes 回填为 `original_header`(缺失时回退内部 gene_id), 基因组名取
    `Genome.source_file_name`(缺失时回退 genome_id), 与 `Orthogroups.txt`、`gene_genome.tsv` 口径一致。
    """
    gene_to_original: Dict[str, str] = {}
    gene_to_genome_name: Dict[str, str] = {}
    for genome in genomes.values():
        genome_name = genome.source_file_name or genome.genome_id
        for gene in genome.genes:
            gene_to_original[gene.gene_id] = gene.original_header or gene.gene_id
            gene_to_genome_name[gene.gene_id] = genome_name
    gene_to_family = {
        gene_id: family.family_id
        for family in families
        for gene_id in family.member_genes
    }

    def original(gene_id: Optional[str]) -> Optional[str]:
        return None if gene_id is None else gene_to_original.get(gene_id, gene_id)

    rows: List[Dict[str, object]] = []
    for gene_id, record in details.items():
        rows.append(
            {
                "gene": original(gene_id),
                "genome_name": gene_to_genome_name.get(gene_id),
                "anchor": original(record.anchor),
                "anchor_genome_name": gene_to_genome_name.get(record.anchor),
                "kind": record.kind,
                "identity": record.identity,
                "coverage": record.coverage,
                "via": original(record.via),
                "family_id": gene_to_family.get(gene_id),
            }
        )
    rows.sort(key=lambda row: str(row["gene"]))
    return rows


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_collapse_map(rows: List[Dict[str, object]], path: str) -> str:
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
