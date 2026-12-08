"""MMseqsAligner: AlignerPort 的真实实现,调用系统级 mmseqs2 命令行工具。

一次性便捷方法(`align_all_vs_all` / `align_query_vs_subject`)走 `mmseqs easy-search`;
持久化索引方法(`build_index` / `search`)手动拆分 `createdb` → `search` → `convertalis`,
避免对已持久化的目标库重复建库。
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

# easy-search / convertalis 输出列顺序(pident 为百分数, qcov/tcov 已为 0-1 小数)。
_FORMAT_OUTPUT = "query,target,pident,qcov,tcov,evalue,bits,alnlen,qlen,tlen"


@dataclass
class MMseqsConfig:
    """mmseqs_adapter 的可配置参数。"""

    sensitivity: float = 4.5
    evalue: float = 1e-5
    threads: int = 0  # 0 = mmseqs 自动检测
    work_dir: Optional[str] = None
    max_seqs: int = 100000
    timeout_seconds: Optional[int] = 3600


class MMseqsAligner:
    """AlignerPort 的 mmseqs2 实现。"""

    _write_fasta = staticmethod(write_fasta)

    def __init__(self, config: Optional["MMseqsConfig"] = None) -> None:
        self._config = config or MMseqsConfig()
        if shutil.which("mmseqs") is None:
            raise RuntimeError(
                "mmseqs executable not found: make sure mmseqs2 is installed and on PATH "
                "(recommended: conda install -c bioconda mmseqs2), or that the right "
                "conda environment is activated."
            )

    def _run_cmd(self, cmd: Sequence[str], tool_label: str = "mmseqs command") -> None:
        run_subprocess(
            cmd,
            tool_label=tool_label,
            timeout_seconds=self._config.timeout_seconds,
            config_hint="MMseqsConfig.timeout_seconds",
            logger=logger,
        )

    def _run_mmseqs_search(
        self, query_genes: Sequence[Gene], subject_genes: Sequence[Gene]
    ) -> List[AlignmentResult]:
        """调用一次 `mmseqs easy-search`, 把结果解析为 AlignmentResult 列表。"""
        if not query_genes or not subject_genes:
            return []

        with tempfile.TemporaryDirectory(prefix="linc_mmseqs_") as tmp_dir:
            query_fasta = os.path.join(tmp_dir, "query.fasta")
            subject_fasta = os.path.join(tmp_dir, "subject.fasta")
            result_tsv = os.path.join(tmp_dir, "result.tsv")
            work_dir = os.path.join(tmp_dir, "tmp")
            os.makedirs(work_dir, exist_ok=True)

            write_fasta(query_genes, query_fasta)
            write_fasta(subject_genes, subject_fasta)

            cmd = [
                "mmseqs",
                "easy-search",
                query_fasta,
                subject_fasta,
                result_tsv,
                work_dir,
                "-s",
                str(self._config.sensitivity),
                "-e",
                str(self._config.evalue),
                "--max-seqs",
                str(self._config.max_seqs),
                "--format-output",
                _FORMAT_OUTPUT,
                "--split",
                "1",
                "-v",
                "1",
            ]
            if self._config.threads > 0:
                cmd += ["--threads", str(self._config.threads)]
            self._run_cmd(cmd, tool_label="mmseqs easy-search")
            return self._parse_result_tsv(result_tsv)

    @staticmethod
    def _parse_result_tsv(path: str) -> List[AlignmentResult]:
        """解析 mmseqs 的 10 列 TSV 输出为按 `(query_id, subject_id)` 排序的结果列表。"""
        return parse_alignment_tsv(
            path, tool_name="mmseqs", coverage_divisor=1.0, logger=logger
        )

    def align_all_vs_all(self, genes: Sequence[Gene]) -> List[AlignmentResult]:
        """基因组内全对全比对(Step2 用途): query/subject 为同一份序列集合。"""
        return self._run_mmseqs_search(genes, genes)

    def align_query_vs_subject(
        self, query: Sequence[Gene], subject: Sequence[Gene]
    ) -> List[AlignmentResult]:
        """新代表 vs 全局代表库 / 补边批量比对(Step3/Step5 用途)。"""
        return self._run_mmseqs_search(query, subject)

    def build_index(
        self, genes: Sequence[Gene], index_id: Optional[str] = None
    ) -> Optional[str]:
        """为 genes 建立持久化的 mmseqs DB(createdb), 返回 DB 路径作为 handle。"""
        if not genes:
            return None
        fasta_path, db_path, reused = prepare_index_dir(
            genes,
            work_dir=self._config.work_dir,
            index_id=index_id,
            config_field="MMseqsConfig.work_dir",
            default_subdir="mmseqs_db",
            index_exists_fn=self.index_exists,
            logger=logger,
        )
        if reused:
            return db_path
        cmd = ["mmseqs", "createdb", fasta_path, db_path, "-v", "1"]
        self._run_cmd(cmd, tool_label="mmseqs createdb")
        return db_path

    def index_exists(self, index: Any) -> bool:
        """检查 `build_index` 返回的 DB 路径对应的 mmseqs 数据库文件是否仍存在。"""
        if not index:
            return False
        return os.path.exists(str(index)) and os.path.exists(f"{index}.dbtype")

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
            tmp_dir = tempfile.mkdtemp(prefix="linc_mmseqs_search_")
        result_db = os.path.join(tmp_dir, "result_db")
        result_tsv = os.path.join(tmp_dir, "result.tsv")
        work_dir = os.path.join(tmp_dir, "tmp")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.makedirs(work_dir, exist_ok=True)

        cmds: List[List[str]] = []
        if self_search:
            query_db = index
        else:
            query_fasta = os.path.join(tmp_dir, "query.fasta")
            query_db = os.path.join(tmp_dir, "query_db")
            write_fasta(query, query_fasta)
            cmds.append(["mmseqs", "createdb", query_fasta, query_db, "-v", "1"])

        search_cmd = [
            "mmseqs", "search", query_db, index, result_db, work_dir,
            "-s", str(self._config.sensitivity),
            "-e", str(self._config.evalue),
            "--max-seqs", str(self._config.max_seqs),
            "--split", "1",
            "-v", "1",
        ]
        if self._config.threads > 0:
            search_cmd += ["--threads", str(self._config.threads)]
        convert_cmd = [
            "mmseqs", "convertalis", query_db, index, result_db, result_tsv,
            "--format-output", _FORMAT_OUTPUT,
            "-v", "1",
        ]
        if self._config.threads > 0:
            convert_cmd += ["--threads", str(self._config.threads)]
        cmds += [search_cmd, convert_cmd]

        for cmd in cmds:
            self._run_cmd(cmd)
        return self._parse_result_tsv(result_tsv)

    def cleanup_search(self, index: Any, tag: Optional[str] = None) -> None:
        """删除 `search(index, tag=...)` 落盘的 `<index_dir>/search_<tag>/` 中间文件子目录。"""
        cleanup_search_dir(index, tag=tag)
