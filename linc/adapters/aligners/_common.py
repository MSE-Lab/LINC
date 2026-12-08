"""MMseqs2 / DIAMOND 两个比对适配器共用的纯函数辅助模块。

集中 FASTA 写出、内容指纹校验、外部命令执行、10 列 TSV 解析与中间目录清理,
避免在两个适配器里维护两份几乎完全相同的实现。
"""

import hashlib
import logging
import os
import shutil
import subprocess
import uuid
from typing import Any, Callable, Iterator, List, Optional, Sequence, Tuple

from ...core.entities import AlignmentResult, Gene
from ...utils.io import file_sha256


def iter_fasta_records(genes: Sequence[Gene]) -> Iterator[str]:
    """按落盘格式逐条产出 FASTA 记录文本, 写盘与 sha256 指纹计算共用。"""
    for gene in genes:
        sequence = gene.sequence or ""
        yield f">{gene.gene_id}\n{sequence}\n"


def write_fasta(genes: Sequence[Gene], path: str) -> None:
    """将基因序列集合写为 FASTA 文件。"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(iter_fasta_records(genes))


def genes_fasta_sha256(genes: Sequence[Gene]) -> str:
    """流式计算 genes 按 FASTA 格式写盘后的 sha256(不实际写盘)。"""
    digest = hashlib.sha256()
    for record in iter_fasta_records(genes):
        digest.update(record.encode("utf-8"))
    return digest.hexdigest()


def run_subprocess(
    cmd: Sequence[str],
    *,
    tool_label: str,
    timeout_seconds: Optional[int],
    config_hint: str,
    logger: logging.Logger,
) -> None:
    """执行外部比对子进程, 统一封装非零退出码与超时错误。"""
    logger.debug("Running %s: %s", tool_label, " ".join(cmd))
    try:
        subprocess.run(
            list(cmd),
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"{tool_label} failed (returncode={exc.returncode}): {exc.stderr}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"{tool_label} timed out (limit {timeout_seconds} s); "
            "the input may be too large or the tool may be stuck; raise "
            f"--tool-timeout (CLI; 0 = no limit) or {config_hint} (Python API) to extend the limit."
        ) from exc


def prepare_index_dir(
    genes: Sequence[Gene],
    *,
    work_dir: Optional[str],
    index_id: Optional[str],
    config_field: str,
    default_subdir: str,
    index_exists_fn: Callable[[str], bool],
    logger: logging.Logger,
) -> Tuple[str, str, bool]:
    """准备持久化索引目录并检查内容指纹, 返回 `(fasta_path, db_path, reused)`。"""
    if not work_dir:
        raise ValueError(
            f"{config_field} is not set: build_index needs an explicit directory "
            f"for persistent indexes (the CLI sets it to <output_dir>/linc_work/{default_subdir})."
        )
    resolved_id = index_id or uuid.uuid4().hex
    index_dir = os.path.join(work_dir, resolved_id)
    os.makedirs(index_dir, exist_ok=True)
    fasta_path = os.path.join(index_dir, "genes.fasta")
    db_path = os.path.join(index_dir, "db")
    if index_exists_fn(db_path):
        if os.path.isfile(fasta_path) and file_sha256(fasta_path) == genes_fasta_sha256(genes):
            return fasta_path, db_path, True
        logger.warning(
            "index_id=%s: sequence content differs from the existing index (or genes.fasta "
            "is missing); cleared the old index directory and rebuilt: %s",
            resolved_id,
            index_dir,
        )
        shutil.rmtree(index_dir)
        os.makedirs(index_dir, exist_ok=True)
    write_fasta(genes, fasta_path)
    return fasta_path, db_path, False


def parse_alignment_tsv(
    path: str,
    *,
    tool_name: str,
    coverage_divisor: float,
    logger: logging.Logger,
) -> List[AlignmentResult]:
    """解析 10 列比对 TSV 为按 `(query_id, subject_id)` 排序的 `AlignmentResult` 列表。

    列顺序: query, subject, pident(百分数), qcov, tcov, evalue, bitscore, alnlen, qlen, slen。
    `coverage_divisor`: mmseqs 为 `1.0`(已是小数), diamond 为 `100.0`(百分数转小数)。
    """
    results: List[AlignmentResult] = []
    if not os.path.exists(path):
        return results
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 10:
                logger.warning("Ignoring malformed %s output line: %r", tool_name, line)
                continue
            query_id, subject_id, pident, qcov, tcov, evalue, bits, alnlen, qlen, slen = parts
            if query_id == subject_id:
                continue
            try:
                q_cov = float(qcov)
                t_cov = float(tcov)
                if coverage_divisor != 1.0:
                    q_cov /= coverage_divisor
                    t_cov /= coverage_divisor
                result = AlignmentResult(
                    query_id=query_id,
                    subject_id=subject_id,
                    identity=float(pident) / 100.0,
                    query_cover=q_cov,
                    subject_cover=t_cov,
                    evalue=float(evalue),
                    bitscore=float(bits),
                    alignment_length=int(alnlen),
                    query_length=int(qlen),
                    subject_length=int(slen),
                )
            except ValueError:
                logger.warning(
                    "Ignoring %s output line with non-numeric fields: %r", tool_name, line
                )
                continue
            results.append(result)
    results.sort(key=lambda r: (r.query_id, r.subject_id))
    return results


def cleanup_search_dir(index: Any, tag: Optional[str] = None) -> None:
    """删除 `search(index, tag=...)` 产生的 `<index_dir>/search_<tag>/` 中间目录。"""
    if not index:
        return
    index_dir = os.path.dirname(str(index))
    if not index_dir:
        return
    subdir_name = f"search_{tag}" if tag else "search"
    shutil.rmtree(os.path.join(index_dir, subdir_name), ignore_errors=True)
