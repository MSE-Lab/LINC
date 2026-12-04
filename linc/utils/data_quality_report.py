"""数据质量报告 `data_quality_report.tsv`(长表, 一行一个事件)。

记录"被安全处理、但用户事后可能想核查"的情况, 这些情况原先只出现在 WARNING 日志里。只放纯函数和小数据结构, 不依赖流水线其它模块:
- `QualityEvent`: 一个事件(stage/category/genome/item/count/detail);
- `QualityEventCollector`: 供 Stage 收集事件。逐序列类别(item 非空)每个 (stage, category, genome_id) 最多保留前
  `MAX_ITEMS_PER_GROUP` 条明细, 超出的合并成一行汇总, 避免坏数据很多时文件膨胀;
- `events_to_rows` / `merge_rows` / `read_data_quality_report` / `write_data_quality_report`: 构造行、与旧文件合并、读取、原子写出。

事件不持久化到 state, 这个 TSV 本身就是累积记录:
- 全新 `run`: 调用方不读旧文件, 直接用本次事件重新开始;
- `--resume`: 读旧文件, 只替换本次实际重跑阶段(load/family)的行, 被复用阶段的行保留;
- `-a`: 保留历史 load 行并追加新基因组的 load 行, family 行整体替换。
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

logger = logging.getLogger(__name__)

FILE_NAME = "data_quality_report.tsv"

COLUMNS = ("stage", "category", "genome_id", "genome_name", "item", "count", "detail")

# 逐序列类别: 每个 (stage, category, genome_id) 最多写前这么多条明细, 其余合并成一行汇总。
MAX_ITEMS_PER_GROUP = 50

STAGE_LOAD = "load"
STAGE_FAMILY = "family"
_STAGE_ORDER = {STAGE_LOAD: 0, STAGE_FAMILY: 1}

# 类别名(report 的 category 列)。
GENOME_FAILED = "genome_failed"
RECORD_SKIPPED_EMPTY = "record_skipped_empty"
RECORD_SKIPPED_EMPTY_AFTER_NORMALIZATION = "record_skipped_empty_after_normalization"
STRAY_SEQUENCE_BEFORE_HEADER = "stray_sequence_before_header"
SEQUENCE_NORMALIZED = "sequence_normalized"
SUSPECTED_NUCLEOTIDE = "suspected_nucleotide"
MCL_SKIPPED_SMALL_COMPONENTS = "mcl_skipped_small_components"
MCL_MISSING_NODES_BACKFILLED = "mcl_missing_nodes_backfilled"
COLLAPSE_ANCHOR_MISSING = "collapse_anchor_missing"

# 纯信息类别(正常运行也会出现), 不计入末尾汇总块的 "issue" 数。
INFORMATIONAL_CATEGORIES = frozenset({MCL_SKIPPED_SMALL_COMPONENTS})

# 一行 = {列名: 字符串值}。
Row = Dict[str, str]


@dataclass(frozen=True)
class QualityEvent:
    """一个数据质量事件。

    item: 序列 ID 或基因 id; 汇总类事件为空串。
    count: 该事件涉及的条目数(明细行为 1, 汇总行为实际数量)。
    genome_id / genome_name: 事件所属基因组; 与基因组无关的事件留空(genome_name 可在构造行时由 genome_id 补全)。
    """

    stage: str
    category: str
    genome_id: str = ""
    genome_name: str = ""
    item: str = ""
    count: int = 1
    detail: str = ""


class QualityEventCollector:
    """收集事件并对逐序列明细做每组上限截断。

    `add()` 对 item 非空的事件按 (stage, category, genome_id) 计数: 前 `max_items` 条原样保留, 之后的只累加溢出数;
    `events()` 在保留事件之后为每个有溢出的分组追加一行汇总事件(item 为空, count 为溢出条数)。item 为空的事件不受上限限制。
    """

    def __init__(self, max_items: int = MAX_ITEMS_PER_GROUP) -> None:
        self._max_items = max_items
        self._events: List[QualityEvent] = []
        self._kept: Dict[Tuple[str, str, str], int] = {}
        self._overflow: Dict[Tuple[str, str, str], int] = {}
        self._overflow_name: Dict[Tuple[str, str, str], str] = {}

    def add(self, event: QualityEvent) -> None:
        if not event.item:
            self._events.append(event)
            return
        key = (event.stage, event.category, event.genome_id)
        kept = self._kept.get(key, 0)
        if kept < self._max_items:
            self._kept[key] = kept + 1
            self._events.append(event)
        else:
            self._overflow[key] = self._overflow.get(key, 0) + event.count
            self._overflow_name.setdefault(key, event.genome_name)

    def events(self) -> List[QualityEvent]:
        result = list(self._events)
        for key, extra in self._overflow.items():
            stage, category, genome_id = key
            result.append(
                QualityEvent(
                    stage=stage,
                    category=category,
                    genome_id=genome_id,
                    genome_name=self._overflow_name.get(key, ""),
                    item="",
                    count=extra,
                    detail=f"{extra} more not listed individually (limit {self._max_items} per genome and category)",
                )
            )
        return result


def _clean(text: Any) -> str:
    return str(text).replace("\t", " ").replace("\n", " ").replace("\r", " ")


def events_to_rows(
    events: Iterable[QualityEvent],
    genomes: Optional[Mapping[str, Any]] = None,
) -> List[Row]:
    """把事件转成行(列值均为字符串)。

    genomes: `{genome_id: Genome}`。用于两件事: ①事件没带 genome_name 时按 genome_id 补全 `source_file_name`;
    ②stage 为 family 的事件, item 是内部 gene_id(`G00001|5`), 在这里替换成用户可读的原始序列 ID(`Gene.original_header`,
    找不到则保留内部 id)。
    """
    genomes = genomes or {}
    events = list(events)
    gene_to_original: Optional[Dict[str, str]] = None
    if any(e.stage == STAGE_FAMILY and e.item for e in events):
        gene_to_original = {}
        for genome in genomes.values():
            for gene in genome.genes:
                if gene.original_header is not None:
                    gene_to_original[gene.gene_id] = gene.original_header

    rows: List[Row] = []
    for event in events:
        genome_name = event.genome_name
        if not genome_name and event.genome_id in genomes:
            genome_name = getattr(genomes[event.genome_id], "source_file_name", "") or ""
        item = event.item
        if gene_to_original is not None and event.stage == STAGE_FAMILY and item:
            item = gene_to_original.get(item, item)
        rows.append(
            {
                "stage": _clean(event.stage),
                "category": _clean(event.category),
                "genome_id": _clean(event.genome_id),
                "genome_name": _clean(genome_name),
                "item": _clean(item),
                "count": str(event.count),
                "detail": _clean(event.detail),
            }
        )
    return rows


def merge_rows(old: Iterable[Row], new: Iterable[Row], replace_stages: Set[str]) -> List[Row]:
    """合并旧文件的行与本次行: 丢弃旧行里 stage 属于 `replace_stages` 的, 其余旧行保留, 再接上本次行; 按 stage 稳定排序。"""
    kept = [dict(row) for row in old if row.get("stage") not in replace_stages]
    merged = kept + [dict(row) for row in new]
    merged.sort(key=lambda row: _STAGE_ORDER.get(row.get("stage", ""), len(_STAGE_ORDER)))
    return merged


def count_issues(rows: Iterable[Row]) -> int:
    """汇总块用的 issue 数: 行数, 不含纯信息类别。"""
    return sum(1 for row in rows if row.get("category") not in INFORMATIONAL_CATEGORIES)


def read_data_quality_report(path: str) -> List[Row]:
    """读取已有的报告; 文件缺失返回空; 文件损坏只打 warning 并返回空(不中断运行)。"""
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        if not lines:
            return []
        header = lines[0].split("\t")
        if header != list(COLUMNS):
            raise ValueError("unexpected header")
        rows: List[Row] = []
        for line in lines[1:]:
            if not line.strip():
                continue
            cells = line.split("\t")
            if len(cells) != len(COLUMNS):
                raise ValueError("unexpected number of columns")
            rows.append(dict(zip(COLUMNS, cells)))
        return rows
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        logger.warning(
            "Cannot read %s (%s); starting the data quality report from this run only",
            path, exc,
        )
        return []


def write_data_quality_report(path: str, rows: Iterable[Row]) -> str:
    """原子写出(先写 `.tmp` 再 `os.replace`), 按给定行序; 没有行时只写表头; 返回 path。"""
    tmp_path = path + ".tmp"
    lines: List[str] = ["\t".join(COLUMNS)]
    for row in rows:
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
