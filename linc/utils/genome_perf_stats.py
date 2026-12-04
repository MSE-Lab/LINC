"""逐基因组的耗时与比对统计表 `genome_perf_stats.tsv`。

只放纯函数: 由本次运行的统计构造"本次行", 与已有文件合并, 原子写出。统计不持久化到 state, 因此这个 TSV 本身就是累积记录:
- 全新 `run`: 调用方不读旧文件, 直接用本次行重新开始;
- `--resume`: 读旧文件, 只更新本次实际重跑阶段的列, 被复用阶段的列保留旧值;
- `-a`: 保留历史行, 新增本次处理的基因组; `--force` 重算历史基因组时, 这些行的对应列也会被更新。

不可用的值留空, 不写 0。
"""

import logging
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional

logger = logging.getLogger(__name__)

FILE_NAME = "genome_perf_stats.tsv"

INTRA_COLUMNS = (
    "intra_seconds",
    "intra_n_genes",
    "intra_n_hits",
    "intra_n_hits_pass",
    "intra_n_local_clusters",
    "intra_n_representatives",
)
JOIN_COLUMNS = (
    "join_rank",
    "join_seconds",
    "join_n_query_genes",
    "join_n_hits",
    "join_n_hits_touching",
    "join_n_hits_pass",
    "join_n_new_clusters",
    "join_n_merge_events",
    "join_n_clusters_absorbed",
)
COLUMNS = ("genome_id", "genome_name") + INTRA_COLUMNS + JOIN_COLUMNS

# 一行 = {列名: 字符串值}; 缺失的键表示"本次未更新/不可用"。
Row = Dict[str, str]


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _clean(text: str) -> str:
    return text.replace("\t", " ").replace("\n", " ").replace("\r", " ")


def build_genome_perf_rows(
    genomes: Mapping[str, Any],
    genome_stats: Optional[Mapping[str, Mapping[str, Mapping[str, Any]]]],
    processing_order: Optional[Iterable[str]],
) -> Dict[str, Row]:
    """由本次运行的统计构造"本次行"。

    genomes: `PipelineResult.genomes`(取 `source_file_name` 作 genome_name)。
    genome_stats: `{"intra": {genome_id: {...}}, "join": {genome_id: {...}}}`, 未重跑的阶段对应子字典为空。
    processing_order: Order-D 处理顺序(完整), `join_rank` = 序号 + 1; 不在其中的基因组不写 join_rank。
    只写本次实际有数据的列, 缺失的列由 `merge_rows` 保留旧值。
    """
    stats = genome_stats or {}
    intra_stats = stats.get("intra", {})
    join_stats = stats.get("join", {})
    rank = {gid: idx for idx, gid in enumerate(processing_order or [], start=1)}

    rows: Dict[str, Row] = {}
    for genome_id, genome in genomes.items():
        row: Row = {
            "genome_id": genome_id,
            "genome_name": _clean(getattr(genome, "source_file_name", "") or ""),
        }
        intra = intra_stats.get(genome_id)
        if intra is not None:
            for column in INTRA_COLUMNS:
                row[column] = _fmt(intra.get(column[len("intra_"):]))
        join = join_stats.get(genome_id)
        if join is not None:
            for column in JOIN_COLUMNS:
                if column == "join_rank":
                    continue
                row[column] = _fmt(join.get(column[len("join_"):]))
        if genome_id in rank:
            row["join_rank"] = str(rank[genome_id])
        rows[genome_id] = row
    return rows


def merge_rows(old: Mapping[str, Row], new: Mapping[str, Row]) -> Dict[str, Row]:
    """合并旧文件的行与本次行: 以旧行为底, 用本次行里出现的列覆盖; 两边独有的基因组都保留。"""
    merged: Dict[str, Row] = {gid: dict(row) for gid, row in old.items()}
    for genome_id, row in new.items():
        merged.setdefault(genome_id, {"genome_id": genome_id}).update(row)
    return merged


def read_genome_perf_stats(path: str) -> Dict[str, Row]:
    """读取已有的统计表; 文件缺失返回空; 文件损坏只打 warning 并返回空(不中断运行)。"""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        if not lines:
            return {}
        header = lines[0].split("\t")
        if "genome_id" not in header:
            raise ValueError("missing genome_id column")
        rows: Dict[str, Row] = {}
        for line in lines[1:]:
            if not line.strip():
                continue
            cells = line.split("\t")
            row = {
                name: cells[i] for i, name in enumerate(header) if i < len(cells) and name in COLUMNS
            }
            genome_id = row.get("genome_id", "")
            if not genome_id:
                raise ValueError("row without genome_id")
            # 空串表示"不可用", 不放进行里, 这样合并时不会把它当作有效旧值。
            rows[genome_id] = {k: v for k, v in row.items() if v != "" or k in ("genome_id", "genome_name")}
        return rows
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        logger.warning(
            "Cannot read %s (%s); starting the per-genome performance table from this run only",
            path, exc,
        )
        return {}


def write_genome_perf_stats(path: str, rows: Mapping[str, Row]) -> str:
    """按 genome_id 排序原子写出(先写 `.tmp` 再 `os.replace`), 缺失的列留空; 返回 path。"""
    tmp_path = path + ".tmp"
    lines: List[str] = ["\t".join(COLUMNS)]
    for genome_id in sorted(rows):
        row = rows[genome_id]
        lines.append("\t".join(_clean(row.get(column, "")) for column in COLUMNS))
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return path
