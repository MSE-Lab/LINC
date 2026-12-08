"""MMseqsAligner: AlignerPort 的真实实现,调用系统级 mmseqs2 命令行工具。

设计依据: docs/LINC_技术框架设计_v2.md 第 2.3 节(adapters 一览表) +
docs/归档/MMseqs2_Aligner.md(参数/输出字段映射)。

实现方式说明:
- 统一使用 `mmseqs easy-search`(内部已封装 createdb/prefilter/align/convertalis
  四步调用,单次调用成本与手动三步调用完全一致,只是少写代码)。
- `align_all_vs_all` / `align_query_vs_subject` 均委托给私有方法
  `_run_mmseqs_search(query_fasta, subject_fasta)`——这是未来做"全局代表库
  DB 复用/分库优化"时的唯一改造点,不影响 AlignerPort 接口和调用方代码。
  当前版本不做 DB 复用,每次调用都对 subject 重新建库,属于已知的、留待后续
  遇到真实性能瓶颈时再优化的事项(与设计文档第6节"全局代表库查找结构要注意
  复杂度"的既定节奏一致)。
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

    写盘与指纹计算共用本函数, 保证"比对的内容"与"实际写入的内容"逐字节一致(索引复用前的 sha256 指纹比对)。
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


# easy-search 输出列的顺序, 与 AlignmentResult 字段逐一对应(pident 为百分数, 需转为 0-1)。 qlen/tlen(query/target 全长)取自
# mmseqs 自身输出, 为未来 MCL 权重归一化(如 OrthoFinder 式长度校正)预留, 而非回查 Gene.length。
_FORMAT_OUTPUT = "query,target,pident,qcov,tcov,evalue,bits,alnlen,qlen,tlen"


@dataclass
class MMseqsConfig:
    """mmseqs_adapter 的可配置参数。"""

    sensitivity: float = 4.5
    evalue: float = 1e-5
    threads: int = 0  # 0 = mmseqs 自动检测
    # build_index 持久化索引的存放目录, 运行期间不自动清理, 贴合 LINC 断点续跑/增量添加数据的定位。无默认值: 相对路径默认值会让直接使用 Python API
    # 的调用在 cwd 下悄悄生成 `output/linc_work/`、与 `-o` 脱钩, 因此必须显式指定; 为 None 时调用 build_index 会抛
    # ValueError。一次性比对(align_all_vs_all/align_query_vs_subject)走临时目录, 不受影响。
    work_dir: Optional[str] = None
    # mmseqs search/easy-search 的 --max-seqs 默认值均为 300, 会静默截断单个 query 的命中数, 违背 STEP2/STEP5
    # 文档"必须全量比对"的要求。这里设为一个足够大的值作为"近似全量"(而非 0, mmseqs 不接受 0 表示不限), 兼顾大旁系家族场景与内存开销; 如遇极端规模数据集仍需用户按需调大。
    max_seqs: int = 100000
    # subprocess.run 默认无 timeout, 外部工具卡死(极端输入/磁盘满等)会导致进程永久挂起。设为一个较大的默认值(秒), None 表示不限时,
    # 供极端大数据场景按需调大/关闭。
    timeout_seconds: Optional[int] = 3600


class MMseqsAligner:
    """AlignerPort 的 mmseqs2 实现。"""

    def __init__(self, config: "MMseqsConfig" = None) -> None:
        self._config = config or MMseqsConfig()
        if shutil.which("mmseqs") is None:
            raise RuntimeError(
                "mmseqs executable not found: make sure mmseqs2 is installed and on PATH "
                "(recommended: conda install -c bioconda mmseqs2), or that the right "
                "conda environment is activated."
            )

    def with_threads(self, threads: int) -> "MMseqsAligner":
        """返回仅调整线程数的轻量副本(共享相同 work_dir/参数, 不重复校验可执行文件)。"""
        clone = MMseqsAligner.__new__(MMseqsAligner)
        clone._config = replace(self._config, threads=threads)
        return clone

    @staticmethod
    def _write_fasta(genes: Sequence[Gene], path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for record in _iter_fasta_records(genes):
                fh.write(record)

    def _run_mmseqs_search(
        self, query_genes: Sequence[Gene], subject_genes: Sequence[Gene]
    ) -> List[AlignmentResult]:
        """调用一次 `mmseqs easy-search`, 把结果解析为 AlignmentResult 列表。

        未来若需要对"反复作为 subject 的全局代表库"做 DB 复用/分库优化,
        只需要改动此方法内部实现, 不影响外部调用方和 AlignerPort 接口。
        """
        if not query_genes or not subject_genes:
            return []

        with tempfile.TemporaryDirectory(prefix="linc_mmseqs_") as tmp_dir:
            query_fasta = os.path.join(tmp_dir, "query.fasta")
            subject_fasta = os.path.join(tmp_dir, "subject.fasta")
            result_tsv = os.path.join(tmp_dir, "result.tsv")
            work_dir = os.path.join(tmp_dir, "tmp")
            os.makedirs(work_dir, exist_ok=True)

            self._write_fasta(query_genes, query_fasta)
            self._write_fasta(subject_genes, subject_fasta)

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
                # mmseqs 要求 --threads >= 1, 0 表示"不显式指定",
                # 让 mmseqs 使用其自身默认的全部核心数。
                cmd += ["--threads", str(self._config.threads)]
            logger.debug("Running mmseqs: %s", " ".join(cmd))
            try:
                subprocess.run(
                    cmd, check=True, capture_output=True, text=True,
                    timeout=self._config.timeout_seconds,
                )
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(
                    f"mmseqs easy-search failed (returncode={exc.returncode}): "
                    f"{exc.stderr}"
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"mmseqs easy-search timed out (limit {self._config.timeout_seconds} s); "
                    "the input may be too large or the tool may be stuck; raise "
                    "--tool-timeout (CLI; 0 = no limit) or MMseqsConfig.timeout_seconds "
                    "(Python API) to extend the limit."
                ) from exc

            return self._parse_result_tsv(result_tsv)

    @staticmethod
    def _parse_result_tsv(path: str) -> List[AlignmentResult]:
        """解析 mmseqs 的 TSV 输出为 `AlignmentResult` 列表(按 query_id, subject_id 排序)。

        列顺序(与 `_FORMAT_OUTPUT` 一致, 共 10 列):
        query, target, pident, qcov, tcov, evalue, bits, alnlen, qlen, tlen。
        单位换算: `pident` 是百分数, 除以 100 得 0-1 的 identity; `qcov`/`tcov`
        已是 0-1 小数, 直接作为 query_cover/subject_cover。
        过滤与容错: 文件不存在返回空列表; 列数不是 10 的行与含非数值字段(如
        nan/inf)的行只打 warning 并跳过; query 与 subject 相同的自身比对被丢弃。
        排序是为了消除 mmseqs 输出行序跨运行不一致带来的非确定性。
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
                    logger.warning("Ignoring malformed mmseqs output line: %r", line)
                    continue
                query_id, subject_id, pident, qcov, tcov, evalue, bits, alnlen, qlen, tlen = parts
                if query_id == subject_id:
                    # 过滤自身比对(全对全场景下 query/subject 来自同一份 fasta)。
                    continue
                try:
                    result = AlignmentResult(
                        query_id=query_id,
                        subject_id=subject_id,
                        identity=float(pident) / 100.0,
                        query_cover=float(qcov),
                        subject_cover=float(tcov),
                        evalue=float(evalue),
                        bitscore=float(bits),
                        alignment_length=int(alnlen),
                        query_length=int(qlen),
                        subject_length=int(tlen),
                    )
                except ValueError:
                    # 列数正确但某个字段非数值(如 mmseqs 输出 nan/inf), 跳过该行而不中断整条流水线(健壮性)。
                    logger.warning("Ignoring mmseqs output line with non-numeric fields: %r", line)
                    continue
                results.append(result)
        # mmseqs 输出的行序不保证跨进程/跨运行一致(已通过最小复现实验验证:
        # 相同输入两次运行的结果集合完全一致, 但行序不同), 而上层代码多处
        # 依赖"先遇到的hit"做平局判定(如 GlobalJoinStage 的 hit_by_cluster)。
        # 此处按 (query_id, subject_id) 字典序排序, 消除这个非确定性来源。
        results.sort(key=lambda r: (r.query_id, r.subject_id))
        return results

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
        """为 genes 建立持久化的 mmseqs DB(createdb), 返回 DB 路径作为 handle。

        与 `_run_mmseqs_search`(easy-search 一把梭, 每次都重建+清理)不同,
        本方法把 DB 建在 `MMseqsConfig.work_dir` 下、以 index_id 命名的子目录,
        调用结束后不清理, 供后续 `search` 反复复用(不重新 createdb)。

        幂等性: 建库前先用 `index_exists()` 检查该 index_id 对应的索引是否已存在且有效, 若存在直接复用返回现有路径, 不重新执行 createdb——避免
        `--force` 全量重算等场景下对序列未变、仅算法参数变化的历史基因组做冗余建库, 同时减少一个本可避免的失败点(建库涉及文件写入与子进程调用)。

        内容指纹校验: 索引目录以 index_id(如 genome_id)命名, 不含序列内容信息; 同一 work_dir 下换一批输入重跑时, 新旧批次的同名 index_id
        对应的是不同序列, 若直接复用会静默基于旧序列比对。因此复用前先比较"本次序列"与索引目录里已落盘的 `genes.fasta` 的完整 sha256: 一致才复用; 不一致(或
        genes.fasta 缺失)则打 warning、清空整个索引目录(旧 DB 与旧 search_* 中间结果均已作废)后重新建库。首次建库路径不做任何指纹计算。
        """
        if not genes:
            return None
        if not self._config.work_dir:
            raise ValueError(
                "MMseqsConfig.work_dir is not set: build_index needs an explicit directory "
                "for persistent indexes (the CLI sets it to <output_dir>/linc_work/mmseqs_db)."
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
        cmd = ["mmseqs", "createdb", fasta_path, db_path, "-v", "1"]
        logger.debug("Running mmseqs: %s", " ".join(cmd))
        try:
            subprocess.run(
                cmd, check=True, capture_output=True, text=True,
                timeout=self._config.timeout_seconds,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"mmseqs createdb failed (returncode={exc.returncode}): "
                f"{exc.stderr}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"mmseqs createdb timed out (limit {self._config.timeout_seconds} s); "
                "the input may be too large or the tool may be stuck; raise "
                "--tool-timeout (CLI; 0 = no limit) or MMseqsConfig.timeout_seconds (Python API) to extend the limit."
            ) from exc
        return db_path

    def index_exists(self, index: Any) -> bool:
        """检查 `build_index` 返回的 DB 路径对应的 mmseqs 数据库文件是否仍存在。

        mmseqs createdb 的产物以 `index` 为主文件名, 并附带 `.dbtype` 等元数据文件; 这里只检查 `.dbtype`(createdb
        成功的明确标志)和主文件本身, 不要求完整校验所有辅助文件。
        """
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
        """用 build_index 建好的持久化 DB(index, target/subject) 对 query 做比对。

        内部手动拆分 createdb(仅 query) → search → convertalis 三步,
        而非 easy-search 一把梭, 避免对已持久化的 index 重复建库。

        比对的中间文件(query.fasta/result.tsv 等)持久化保存在 index 所在的工作目录下(`<index_dir>/search_<tag>/`, tag
        省略时回退为 `<index_dir>/search/`), 不自动清理, 与 build_index 的索引一并保留, 贴合断点续跑/增量添加数据的定位。

        tag 用于区分"同一个 index 被不同阶段/不同来源反复调用"的场景(intra 自比对/global join/full 模式补边三类调用若共用固定的 `search/`
        子目录, 会互相覆盖彼此的中间结果): 调用方应传入能唯一标识本次调用性质的 tag(如 "intra_self"/"join"/ "full_from_<genome_id>"),
        同一 index_dir 下不同 tag 各自独立保存, 同一 tag 重跑时直接覆盖旧结果(贴合"同一标识覆盖旧结果"的既有语义)。

        self_search: 当 query 与 index 对应同一份序列集合时(IntraGenomeStage基因组内自比对)置为 True: 跳过为 query 重新写 fasta
        + createdb 这两步, 直接复用 index 本身同时作为 query_db 和 target db, 避免 genes.fasta 与 query.fasta 内容
        100%重复落盘, 并省去一次 createdb 子进程调用。
        """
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
        # 每次重跑先清空旧的 query_db/result_db/work 子目录(mmseqs createdb/
        # search 遇到已存在的同名 DB 文件会报错), 同时实现"同一标识(index
        # 所在目录名, 通常是 genome_id)覆盖旧结果"的语义。
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.makedirs(work_dir, exist_ok=True)

        cmds: List[List[str]] = []
        if self_search:
            # query 与 index 是同一份序列集合: 直接把 index 本身当作 query_db, 不再重新写 query.fasta / createdb。
            query_db = index
        else:
            query_fasta = os.path.join(tmp_dir, "query.fasta")
            query_db = os.path.join(tmp_dir, "query_db")
            self._write_fasta(query, query_fasta)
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
            logger.debug("Running mmseqs: %s", " ".join(cmd))
            try:
                subprocess.run(
                    cmd, check=True, capture_output=True, text=True,
                    timeout=self._config.timeout_seconds,
                )
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(
                    f"mmseqs command failed (returncode={exc.returncode}): "
                    f"{exc.stderr}"
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"mmseqs command timed out (limit {self._config.timeout_seconds} s); "
                    "the input may be too large or the tool may be stuck; raise "
                    "--tool-timeout (CLI; 0 = no limit) or MMseqsConfig.timeout_seconds "
                    "(Python API) to extend the limit."
                ) from exc

        return self._parse_result_tsv(result_tsv)

    def cleanup_search(self, index: Any, tag: Optional[str] = None) -> None:
        """删除 `search(index, tag=...)` 落盘的 `<index_dir>/search_<tag>/`中间文件子目录, 索引本身(`<index_dir>/db`
        等 build_index 产物)不受影响。
        """
        if not index:
            return
        index_dir = os.path.dirname(str(index))
        if not index_dir:
            return
        subdir_name = f"search_{tag}" if tag else "search"
        shutil.rmtree(os.path.join(index_dir, subdir_name), ignore_errors=True)
