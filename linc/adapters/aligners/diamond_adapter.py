"""DiamondAligner: AlignerPort 的另一个真实实现,调用系统级 diamond 命令行工具。

接口/组织方式与 `mmseqs_adapter.py` 保持一致(统一的"建库-查询"两步原语 + 一次性便捷方法),
便于 cli.py 通过 `--aligner` 切换且不影响调用方代码。

与 mmseqs 实现的关键差异:
- `diamond blastp` 可直接以 FASTA 作为 query 输入, 不需要单独对 query 建库;
- `makedb` 产出 `<name>.dmnd`, 作为 `build_index` 的持久化复用对象;
- 显式传入 `--max-target-seqs`(默认 100000)与 `--max-hsps 1`, 与 mmseqs 口径对齐;
- `qcovhsp`/`scovhsp` 为百分数, 解析时除以 100 换算为 [0, 1] 小数。
"""

import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from ...core.entities import AlignmentResult, Gene
from ._common import (
    cleanup_search_dir,
    parse_alignment_tsv,
    prepare_index_dir,
    run_subprocess,
    write_fasta,
)

logger = logging.getLogger(__name__)

# diamond --outfmt 6 自定义列顺序, 与 AlignmentResult 字段逐一对应(pident/qcovhsp/scovhsp 均为百分数)。
_OUTFMT_COLUMNS = "qseqid sseqid pident qcovhsp scovhsp evalue bitscore length qlen slen"


@dataclass
class DiamondConfig:
    """diamond_adapter 的可配置参数。"""

    sensitivity: str = "sensitive"
    evalue: float = 1e-5
    threads: int = 0  # 0 = 不显式指定 --threads, 让 diamond 使用默认值
    work_dir: Optional[str] = None
    timeout_seconds: Optional[int] = 3600
    max_target_seqs: int = 100000


class DiamondAligner:
    """AlignerPort 的 diamond 实现。"""

    _write_fasta = staticmethod(write_fasta)

    def __init__(self, config: Optional["DiamondConfig"] = None) -> None:
        self._config = config or DiamondConfig()
        if shutil.which("diamond") is None:
            raise RuntimeError(
                "diamond executable not found: make sure diamond is installed and on PATH "
                "(recommended: conda install -c bioconda diamond), or that the right "
                "conda environment is activated."
            )

    def _sensitivity_flag(self) -> str:
        return f"--{self._config.sensitivity}"

    def _run_cmd(self, cmd: Sequence[str], tool_label: str = "diamond command") -> None:
        run_subprocess(
            cmd,
            tool_label=tool_label,
            timeout_seconds=self._config.timeout_seconds,
            config_hint="DiamondConfig.timeout_seconds",
            logger=logger,
        )

    def _run_diamond_search(
        self, query_genes: Sequence[Gene], subject_genes: Sequence[Gene]
    ) -> List[AlignmentResult]:
        """一次性建库+比对(临时目录, 用完即删), 风格对齐 `_run_mmseqs_search`。"""
        if not query_genes or not subject_genes:
            return []

        with tempfile.TemporaryDirectory(prefix="linc_diamond_") as tmp_dir:
            query_fasta = os.path.join(tmp_dir, "query.fasta")
            subject_fasta = os.path.join(tmp_dir, "subject.fasta")
            db_path = os.path.join(tmp_dir, "db")
            result_tsv = os.path.join(tmp_dir, "result.tsv")

            write_fasta(query_genes, query_fasta)
            write_fasta(subject_genes, subject_fasta)

            makedb_cmd = ["diamond", "makedb", "--in", subject_fasta, "-d", db_path]
            search_cmd = self._build_search_cmd(query_fasta, db_path, result_tsv)
            self._run_cmd(makedb_cmd)
            self._run_cmd(search_cmd)
            return self._parse_result_tsv(result_tsv)

    def _build_search_cmd(self, query_fasta: str, db_path: str, result_tsv: str) -> List[str]:
        """构造 `diamond blastp` 命令行; 一次性比对与持久化索引上的 `search` 共用。"""
        cmd = [
            "diamond", "blastp",
            "-q", query_fasta,
            "-d", db_path,
            "-o", result_tsv,
            "--outfmt", "6", *_OUTFMT_COLUMNS.split(),
            "-e", str(self._config.evalue),
            "--max-target-seqs", str(self._config.max_target_seqs),
            "--max-hsps", "1",
            self._sensitivity_flag(),
            "--quiet",
        ]
        if self._config.threads > 0:
            cmd += ["--threads", str(self._config.threads)]
        return cmd

    @staticmethod
    def _parse_result_tsv(path: str) -> List[AlignmentResult]:
        """解析 diamond 的 10 列 TSV 输出为按 `(query_id, subject_id)` 排序的结果列表。"""
        return parse_alignment_tsv(
            path, tool_name="diamond", coverage_divisor=100.0, logger=logger
        )

    def align_all_vs_all(self, genes: Sequence[Gene]) -> List[AlignmentResult]:
        """基因组内全对全比对(Step2 用途): query/subject 为同一份序列集合。"""
        return self._run_diamond_search(genes, genes)

    def align_query_vs_subject(
        self, query: Sequence[Gene], subject: Sequence[Gene]
    ) -> List[AlignmentResult]:
        """新代表 vs 全局代表库 / 补边批量比对(Step3/Step5 用途)。"""
        return self._run_diamond_search(query, subject)

    def build_index(
        self, genes: Sequence[Gene], index_id: Optional[str] = None
    ) -> Optional[str]:
        """为 genes 建立持久化的 diamond DB(makedb), 返回 `.dmnd` 路径(不含后缀)作为 handle。"""
        if not genes:
            return None
        fasta_path, db_path, reused = prepare_index_dir(
            genes,
            work_dir=self._config.work_dir,
            index_id=index_id,
            config_field="DiamondConfig.work_dir",
            default_subdir="diamond_db",
            index_exists_fn=self.index_exists,
            logger=logger,
        )
        if reused:
            return db_path
        cmd = ["diamond", "makedb", "--in", fasta_path, "-d", db_path]
        self._run_cmd(cmd, tool_label="diamond makedb")
        return db_path

    def index_exists(self, index: Any) -> bool:
        """检查 `build_index` 返回的路径对应的 diamond `.dmnd` 索引文件是否仍存在。"""
        if not index:
            return False
        return os.path.exists(f"{index}.dmnd")

    def search(
        self,
        query: Sequence[Gene],
        index: Any,
        tag: Optional[str] = None,
        self_search: bool = False,
    ) -> List[AlignmentResult]:
        """用 build_index 建好的持久化 DB(index, target/subject) 对 query 做比对。"""
        if not query or not index:
            return []

        index_dir = os.path.dirname(str(index))
        subdir_name = f"search_{tag}" if tag else "search"
        if index_dir:
            tmp_dir = os.path.join(index_dir, subdir_name)
        else:
            tmp_dir = tempfile.mkdtemp(prefix="linc_diamond_search_")
        result_tsv = os.path.join(tmp_dir, "result.tsv")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.makedirs(tmp_dir, exist_ok=True)

        if self_search and index_dir:
            query_fasta = os.path.join(index_dir, "genes.fasta")
        else:
            query_fasta = os.path.join(tmp_dir, "query.fasta")
            write_fasta(query, query_fasta)

        self._run_cmd(self._build_search_cmd(query_fasta, index, result_tsv))
        return self._parse_result_tsv(result_tsv)

    def cleanup_search(self, index: Any, tag: Optional[str] = None) -> None:
        """删除 `search(index, tag=...)` 落盘的 `<index_dir>/search_<tag>/` 中间文件子目录。"""
        cleanup_search_dir(index, tag=tag)
