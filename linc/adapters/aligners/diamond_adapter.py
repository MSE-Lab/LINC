"""DiamondAligner: AlignerPort 的另一个真实实现,调用系统级 diamond 命令行工具。

设计依据: docs/LINC_技术框架设计_v2.md 第 2.3 节(adapters 一览表)。
接口/组织方式与 `mmseqs_adapter.py` 保持一致(统一的"建库-查询"两步原语 +
一次性便捷方法),便于 cli.py 通过 `--backend` 切换且不影响调用方代码。

与 mmseqs 实现的差异说明:
- diamond 的 `blastp` 命令可以直接以 fasta 文件作为 query 输入, 不需要像
  mmseqs 那样先对 query 单独 createdb, 因此 `search()` 比 mmseqs 版本更简单
  (少了 query 侧建库这一步)。
- `makedb`(建库) 只需对 target/subject 执行一次, 产出 `<name>.dmnd` 文件,
  这正是 `build_index` 要持久化复用的对象。
- diamond 默认每条 query 只保留 25 个目标序列(`--max-target-seqs` 默认值), 大家族里会静默截断命中、与"必须全量比对"的设计目标冲突; 因此
  `search` 命令显式传入 `--max-target-seqs`, 默认 100000, 与 mmseqs 的 `MMseqsConfig.max_seqs` 口径对齐(不提供 CLI
  选项)。
- coverage 口径: 本适配器取 `qcovhsp`/`scovhsp` (单个 HSP 的比对区间长度 / 序列全长, 百分数, 解析时除以 100), mmseqs 取
  `qcov`/`tcov` (同样是单条比对区间 / 序列全长, 小数)。diamond 2.x 默认只报告每个 target 的最佳 HSP (`--max-hsps` 默认 1), 旧版(如
  0.9.x)默认会为同一对序列报告多个互不包含的 HSP, 此时每行的 `qcovhsp` 只是该 HSP 的覆盖度, 与 mmseqs 口径不一致。因此 `search` 命令显式传入
  `--max-hsps 1`, 保证新旧版本 diamond 下每对序列只有一条记录, 两个后端的 coverage 都是"单条最佳比对的区间覆盖度"。注意:
  两个工具选出的最佳局部比对区间本身可能略有差异, bitscore/evalue 也不可跨工具直接比较, 故跨后端结果只能近似可比。
"""
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, replace
from typing import Any, Iterator, List, Optional, Sequence

from ...core.entities import AlignmentResult, Gene

logger = logging.getLogger(__name__)


def _iter_fasta_records(genes: Sequence[Gene]) -> Iterator[str]:
    """按 `_write_fasta` 的落盘格式逐条产出 FASTA 记录文本。

    写盘与指纹计算共用本函数, 保证"比对的内容"与"实际写入的内容"逐字节一致(索引复用前的 sha256 指纹比对, 与 mmseqs_adapter 对称)。
    """
    for gene in genes:
        sequence = gene.sequence or ""
        yield f">{gene.gene_id}\n{sequence}\n"


def _genes_fasta_sha256(genes: Sequence[Gene]) -> str:
    """流式计算 genes 按 `_write_fasta` 格式写盘后的 sha256(不实际写盘)。"""
    digest = hashlib.sha256()
    for record in _iter_fasta_records(genes):
        digest.update(record.encode("utf-8"))
    return digest.hexdigest()


def _file_sha256(path: str) -> str:
    """分块流式计算文件的 sha256。"""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# diamond --outfmt 6 自定义列顺序, 与 AlignmentResult 字段逐一对应(pident 为百分数, qcovhsp/scovhsp 为百分数, 需与 mmseqs
# 侧保持同口径)。 qlen/slen(query/subject 全长)取自 diamond 自身输出, 为未来 MCL 权重归一化(如 OrthoFinder 式长度校正)预留, 而非回查
# Gene.length。
_OUTFMT_COLUMNS = "qseqid sseqid pident qcovhsp scovhsp evalue bitscore length qlen slen"


@dataclass
class DiamondConfig:
    """diamond_adapter 的可配置参数。"""

    # diamond 的敏感度档位: fast/sensitive/more-sensitive/very-sensitive/ultra-sensitive
    sensitivity: str = "sensitive"
    evalue: float = 1e-5
    threads: int = 0  # 0 = 不显式指定 --threads, 让 diamond 使用默认值
    # build_index 持久化索引的存放目录, 运行期间不自动清理, 贴合 LINC 断点续跑/增量添加数据的定位。无默认值(与 mmseqs_adapter保持一致):
    # 相对路径默认值会让直接使用 Python API 的调用在 cwd 下悄悄生成 `output/linc_work/`、与 `-o` 脱钩, 因此必须显式指定; 为 None 时调用
    # build_index会抛 ValueError。一次性比对(align_all_vs_all/align_query_vs_subject)走临时目录, 不受影响。
    work_dir: Optional[str] = None
    # subprocess.run 默认无 timeout, 外部工具卡死(极端输入/磁盘满等)会导致进程永久挂起。设为一个较大的默认值(秒), None 表示不限时,
    # 供极端大数据场景按需调大/关闭。
    timeout_seconds: Optional[int] = 3600
    # diamond 默认 --max-target-seqs=25, 会静默截断每条 query 的命中; 默认设为 100000 与 MMseqsConfig.max_seqs 对齐。仅通过
    # Python API 调整, 不提供 CLI 选项。
    max_target_seqs: int = 100000


class DiamondAligner:
    """AlignerPort 的 diamond 实现。"""

    def __init__(self, config: "DiamondConfig" = None) -> None:
        self._config = config or DiamondConfig()
        if shutil.which("diamond") is None:
            raise RuntimeError(
                "diamond executable not found: make sure diamond is installed and on PATH "
                "(recommended: conda install -c bioconda diamond), or that the right "
                "conda environment is activated."
            )

    def with_threads(self, threads: int) -> "DiamondAligner":
        """返回仅调整线程数的轻量副本(共享相同 work_dir/参数, 不重复校验可执行文件)。"""
        clone = DiamondAligner.__new__(DiamondAligner)
        clone._config = replace(self._config, threads=threads)
        return clone

    @staticmethod
    def _write_fasta(genes: Sequence[Gene], path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for record in _iter_fasta_records(genes):
                fh.write(record)

    def _sensitivity_flag(self) -> str:
        return f"--{self._config.sensitivity}"

    def _run_diamond_search(
        self, query_genes: Sequence[Gene], subject_genes: Sequence[Gene]
    ) -> List[AlignmentResult]:
        """一次性建库+比对(临时目录, 用完即删), 风格对齐 `_run_mmseqs_search`。

        未来若需要对"反复作为 subject 的全局代表库"做 DB 复用优化,
        只需改动此方法内部实现, 不影响外部调用方和 AlignerPort 接口。
        """
        if not query_genes or not subject_genes:
            return []

        with tempfile.TemporaryDirectory(prefix="linc_diamond_") as tmp_dir:
            query_fasta = os.path.join(tmp_dir, "query.fasta")
            subject_fasta = os.path.join(tmp_dir, "subject.fasta")
            db_path = os.path.join(tmp_dir, "db")
            result_tsv = os.path.join(tmp_dir, "result.tsv")

            self._write_fasta(query_genes, query_fasta)
            self._write_fasta(subject_genes, subject_fasta)

            makedb_cmd = ["diamond", "makedb", "--in", subject_fasta, "-d", db_path]
            search_cmd = self._build_search_cmd(query_fasta, db_path, result_tsv)

            for cmd in (makedb_cmd, search_cmd):
                logger.debug("Running diamond: %s", " ".join(cmd))
                try:
                    subprocess.run(
                        cmd, check=True, capture_output=True, text=True,
                        timeout=self._config.timeout_seconds,
                    )
                except subprocess.CalledProcessError as exc:
                    raise RuntimeError(
                        f"diamond command failed (returncode={exc.returncode}): "
                        f"{exc.stderr}"
                    ) from exc
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError(
                        f"diamond command timed out (limit {self._config.timeout_seconds} s); "
                        "the input may be too large or the tool may be stuck; raise "
                        "--tool-timeout (CLI; 0 = no limit) or DiamondConfig.timeout_seconds "
                        "(Python API) to extend the limit."
                    ) from exc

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
            # 每对 query/target 只保留一条最佳 HSP, 与 mmseqs 口径对齐(见模块 docstring)。
            "--max-hsps", "1",
            self._sensitivity_flag(),
            "--quiet",
        ]
        if self._config.threads > 0:
            cmd += ["--threads", str(self._config.threads)]
        return cmd

    @staticmethod
    def _parse_result_tsv(path: str) -> List[AlignmentResult]:
        """解析 diamond 的 TSV 输出为 `AlignmentResult` 列表(按 query_id, subject_id 排序)。

        列顺序(与 `_OUTFMT_COLUMNS` 一致, 共 10 列):
        qseqid, sseqid, pident, qcovhsp, scovhsp, evalue, bitscore, length, qlen, slen。
        单位换算: `pident`、`qcovhsp`、`scovhsp` 都是百分数, 各除以 100 得 0-1 小数。
        注意 coverage 取的是单个 HSP 的覆盖度(`qcovhsp`/`scovhsp`), 搜索命令已带
        `--max-hsps 1`, 每对序列只有一条记录, 口径与 mmseqs 的 `qcov`/`tcov` 对齐。
        过滤与容错: 文件不存在返回空列表; 列数不是 10 的行与含非数值字段的行只打
        warning 并跳过; query 与 subject 相同的自身比对被丢弃。
        排序是为了消除 diamond 输出行序跨运行不一致带来的非确定性。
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
                    logger.warning("Ignoring malformed diamond output line: %r", line)
                    continue
                query_id, subject_id, pident, qcov, tcov, evalue, bits, alnlen, qlen, slen = parts
                if query_id == subject_id:
                    # 过滤自身比对(全对全场景下 query/subject 来自同一份 fasta)。
                    continue
                try:
                    result = AlignmentResult(
                        query_id=query_id,
                        subject_id=subject_id,
                        identity=float(pident) / 100.0,
                        query_cover=float(qcov) / 100.0,
                        subject_cover=float(tcov) / 100.0,
                        evalue=float(evalue),
                        bitscore=float(bits),
                        alignment_length=int(alnlen),
                        query_length=int(qlen),
                        subject_length=int(slen),
                    )
                except ValueError:
                    # 列数正确但某个字段非数值(如 diamond 输出 nan/inf), 跳过该行而不中断整条流水线(健壮性)。
                    logger.warning("Ignoring diamond output line with non-numeric fields: %r", line)
                    continue
                results.append(result)
        # diamond 与 mmseqs 类似, 不保证跨进程/跨运行的输出行序一致, 而上层代码
        # 多处依赖"先遇到的hit"做平局判定(如 GlobalJoinStage 的 hit_by_cluster),
        # 此处按 (query_id, subject_id) 字典序排序, 消除这个非确定性来源。
        results.sort(key=lambda r: (r.query_id, r.subject_id))
        return results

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
        """为 genes 建立持久化的 diamond DB(makedb), 返回 `.dmnd` 路径(不含后缀)作为 handle。

        与 `_run_diamond_search`(一把梭, 每次都重建+清理)不同, 本方法把 DB 建在
        `DiamondConfig.work_dir` 下、以 index_id 命名的子目录, 调用结束后不清理,
        供后续 `search` 反复复用(不重新 makedb)。

        幂等性: 建库前先用 `index_exists()` 检查该 index_id 对应的索引是否已存在且有效, 若存在直接复用返回现有路径, 不重新执行 makedb——避免
        `--force` 全量重算等场景下对序列未变、仅算法参数变化的历史基因组做冗余建库, 同时减少一个本可避免的失败点(建库涉及文件写入与子进程调用)。

        内容指纹校验: 索引目录以 index_id(如 genome_id)命名, 不含序列内容信息; 同一 work_dir 下换一批输入重跑时, 新旧批次的同名 index_id
        对应的是不同序列, 若直接复用会静默基于旧序列比对。因此复用前先比较"本次序列"与索引目录里已落盘的 `genes.fasta` 的完整 sha256: 一致才复用; 不一致(或
        genes.fasta 缺失)则打 warning、清空整个索引目录(旧 DB 与旧 search_* 中间结果均已作废)后重新建库。首次建库路径不做任何指纹计算。
        """
        if not genes:
            return None
        if not self._config.work_dir:
            raise ValueError(
                "DiamondConfig.work_dir is not set: build_index needs an explicit directory "
                "for persistent indexes (the CLI sets it to <output_dir>/linc_work/diamond_db)."
            )
        index_id = index_id or uuid.uuid4().hex
        index_dir = os.path.join(self._config.work_dir, index_id)
        os.makedirs(index_dir, exist_ok=True)
        fasta_path = os.path.join(index_dir, "genes.fasta")
        db_path = os.path.join(index_dir, "db")
        if self.index_exists(db_path):
            if (
                os.path.isfile(fasta_path)
                and _file_sha256(fasta_path) == _genes_fasta_sha256(genes)
            ):
                return db_path
            logger.warning(
                "index_id=%s: sequence content differs from the existing index (or genes.fasta "
                "is missing); cleared the old index directory and rebuilt: %s",
                index_id, index_dir,
            )
            shutil.rmtree(index_dir)
            os.makedirs(index_dir, exist_ok=True)
        self._write_fasta(genes, fasta_path)
        cmd = ["diamond", "makedb", "--in", fasta_path, "-d", db_path]
        if self._config.threads > 0:
            cmd += ["--threads", str(self._config.threads)]
        logger.debug("Running diamond: %s", " ".join(cmd))
        try:
            subprocess.run(
                cmd, check=True, capture_output=True, text=True,
                timeout=self._config.timeout_seconds,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"diamond makedb failed (returncode={exc.returncode}): "
                f"{exc.stderr}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"diamond makedb timed out (limit {self._config.timeout_seconds} s); "
                "the input may be too large or the tool may be stuck; raise "
                "--tool-timeout (CLI; 0 = no limit) or DiamondConfig.timeout_seconds (Python API) to extend the limit."
            ) from exc
        return db_path

    def index_exists(self, index: Any) -> bool:
        """检查 `build_index` 返回的路径对应的 diamond `.dmnd` 索引文件是否仍存在。

        `makedb -d <db_path>` 会生成 `<db_path>.dmnd`, 这是建库成功的明确标志(与 mmseqs_adapter 的 `index_exists`
        保持一致的校验思路)。
        """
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
        """用 build_index 建好的持久化 DB(index, target/subject) 对 query 做比对。

        diamond 的 query 可直接是 fasta 文件, 不需要像 mmseqs 那样先对 query
        单独建库, 因此这里只需写 query.fasta + 调用一次 blastp。

        比对的中间文件(query.fasta/result.tsv)持久化保存在 index 所在的
        工作目录下(`<index_dir>/search_<tag>/`, tag 省略时回退为
        `<index_dir>/search/`), 不自动清理, 与 build_index 的索引一并保留,
        贴合断点续跑/增量添加数据的定位(与 mmseqs_adapter 保持一致)。

        tag 用于区分"同一个 index 被不同阶段/不同来源反复调用"的场景(intra 自比对/global join/full 模式补边三类调用若共用固定的 `search/`
        子目录, 会互相覆盖彼此的中间结果): 调用方应传入能唯一标识本次调用性质的 tag(如 "intra_self"/"join"/ "full_from_<genome_id>"),
        同一 index_dir 下不同 tag 各自独立保存, 同一 tag 重跑时直接覆盖旧结果(贴合"同一标识覆盖旧结果"的既有语义)。

        self_search: 当 query 与 index 对应同一份序列集合时(IntraGenomeStage基因组内自比对)置为 True: 跳过重新写 query.fasta,
        直接复用 build_index 时已经写在 index 同目录下的 `genes.fasta` 作为 blastp 的查询输入, 避免与 genes.fasta 内容 100%重复的
        query.fasta 再落盘一份。
        """
        if not query or not index:
            return []

        index_dir = os.path.dirname(str(index))
        subdir_name = f"search_{tag}" if tag else "search"
        if index_dir:
            tmp_dir = os.path.join(index_dir, subdir_name)
        else:
            tmp_dir = tempfile.mkdtemp(prefix="linc_diamond_search_")
        result_tsv = os.path.join(tmp_dir, "result.tsv")
        # 每次重跑先清空旧的 search_<tag>/ 子目录, 实现"同一标识(tag + index
        # 所在目录名, 通常是 genome_id)覆盖旧结果"的语义, 与 mmseqs_adapter
        # .search() 一致。
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.makedirs(tmp_dir, exist_ok=True)

        if self_search and index_dir:
            # query 与 index 是同一份序列集合: 直接复用 build_index 已写好的 genes.fasta, 不再重新写一份内容完全相同的 query.fasta
            # 。
            query_fasta = os.path.join(index_dir, "genes.fasta")
        else:
            query_fasta = os.path.join(tmp_dir, "query.fasta")
            self._write_fasta(query, query_fasta)

        search_cmd = self._build_search_cmd(query_fasta, index, result_tsv)
        logger.debug("Running diamond: %s", " ".join(search_cmd))
        try:
            subprocess.run(
                search_cmd, check=True, capture_output=True, text=True,
                timeout=self._config.timeout_seconds,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"diamond command failed (returncode={exc.returncode}): "
                f"{exc.stderr}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"diamond command timed out (limit {self._config.timeout_seconds} s); "
                "the input may be too large or the tool may be stuck; raise "
                "--tool-timeout (CLI; 0 = no limit) or DiamondConfig.timeout_seconds (Python API) to extend the limit."
            ) from exc

        return self._parse_result_tsv(result_tsv)

    def cleanup_search(self, index: Any, tag: Optional[str] = None) -> None:
        """删除 `search(index, tag=...)` 落盘的 `<index_dir>/search_<tag>/`中间文件子目录,
        索引本身(`<index_dir>/db.dmnd` 等 build_index 产物)不受影响。
        """
        if not index:
            return
        index_dir = os.path.dirname(str(index))
        if not index_dir:
            return
        subdir_name = f"search_{tag}" if tag else "search"
        shutil.rmtree(os.path.join(index_dir, subdir_name), ignore_errors=True)
