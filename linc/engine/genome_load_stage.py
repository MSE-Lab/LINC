"""GenomeLoadStage: 多基因组输入阶段。

对应 v1 Step1(docs/归档/STEP1_多基因组输入.md)与设计文档 2.4 节的接口契约:
    输入: list[str](FASTA 文件路径)
    输出: dict[str, Genome]

本阶段职责:
    1. 逐个解析 FASTA 文件,提取基因序列,构造 Genome/Gene 实体。
    2. 单个文件解析失败(不存在/为空/格式异常)不中断整体流程,
       该基因组标记为 GenomeStatus.FAILED 并记录明确的日志提示,
       继续处理其余文件(增量场景下一个文件坏了不该拖垮全局)。
    3. 若多个文件解析出相同的 genome_id(文件名 stem 相同, 如 foo.fa 与
       foo.faa), 则视为无法自行消歧的歧义, 直接抛出 GenomeIdConflictError
       中断整个流程, 要求用户手动解决目录中的文件冲突后重新运行。
    4. 序列 ID(header 第一个空白前的 token)必须在基因组内、跨基因组(含 --append时与历史基因组)全局唯一, 且不允许空 header; 否则抛出
       DuplicateSequenceIdError 中断整个流程(取代原先基因组内重复仅 warning + 回填时加 #序号 消歧的做法)。
    5. 序列内容规范化与校验: 无损规范化(转大写、去序列行内部空白、去末尾一个 '*'), 并汇总 warning; 规范化后仍含字母表(20 种标准氨基酸 +
       BZJXUO)之外的字符(含序列中间的 '*')则抛出 InvalidSequenceError 中断; 某基因组超过 90% 的序列只由 ACGTUN 组成时仅 warning
       "疑似核酸序列"; 非 UTF-8 文件按单文件失败处理(标记 FAILED)。

不引入 biopython 等第三方依赖,使用标准库手写一个极简 FASTA 解析器。
"""
import glob
import logging
import os
from collections import defaultdict
from typing import Callable, Dict, Iterator, List, Optional, Set, Tuple

from ..core.entities import Gene, Genome, GenomeStatus
from ..utils.data_quality_report import (
    GENOME_FAILED,
    RECORD_SKIPPED_EMPTY,
    RECORD_SKIPPED_EMPTY_AFTER_NORMALIZATION,
    SEQUENCE_NORMALIZED,
    STAGE_LOAD,
    STRAY_SEQUENCE_BEFORE_HEADER,
    SUSPECTED_NUCLEOTIDE,
    QualityEvent,
    QualityEventCollector,
)

logger = logging.getLogger(__name__)

_FASTA_EXTENSIONS = ("*.fasta", "*.fa", "*.faa")

# 合法序列字母表: 20 种标准氨基酸 + 歧义/特殊码 B Z J X U O。
_VALID_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY" + "BZJXUO")
# 疑似核酸检测用字符集与阈值: 超过该比例的序列只由这些字符组成则 warning。
_NUCLEOTIDE_CHARS = frozenset("ACGTUN")
_NUCLEOTIDE_SUSPECT_RATIO = 0.9


class GenomeIdConflictError(ValueError):
    """多个 FASTA 文件解析出相同的 genome_id(文件名 stem 相同)。

    例如同目录下存在 foo.fa 与 foo.faa: 二者会被视为"同一个基因组", 这通常意味着目录里混入了不该共存的文件(同一基因组的不同格式拷贝、新旧版本等),
    程序无法自行判断该保留哪一个,因此直接中断整个流程, 要求用户先手动解决目录中的文件冲突后再重新运行。
    """

    def __init__(self, conflicts: Dict[str, List[str]]) -> None:
        self.conflicts = conflicts
        detail = "; ".join(
            f"{genome_id} -> {paths}" for genome_id, paths in conflicts.items()
        )
        super().__init__(f"Duplicate genome_id detected, loading aborted: {detail}")


_MAX_REPORTED_ID_ISSUES = 10


class DuplicateSequenceIdError(ValueError):
    """序列 ID(header 第一个空白前的 token)重复或为空。

    LINC 要求序列 ID 在基因组内、跨基因组(含 --append 时与历史基因组)全局唯一, 否则 Orthogroups.txt / gene_genome.tsv / linc pan
    无法无歧义地把序列 ID 对应回所属基因组。程序不自行消歧, 直接中断, 要求用户修正输入(例如给 header 加上基因组前缀)后重新运行。

    Attributes:
        duplicates: 重复 ID -> 出现位置列表(基因组文件名; 同一基因组内重复
            时该基因组名会出现多次; 来自历史基因组的位置带 "[历史]" 标记)。
        empty_headers: 空 header 记录的位置描述列表。
    """

    def __init__(
        self,
        duplicates: Dict[str, List[str]],
        empty_headers: List[str],
    ) -> None:
        self.duplicates = duplicates
        self.empty_headers = empty_headers
        parts: List[str] = []
        if duplicates:
            shown = list(duplicates.items())[:_MAX_REPORTED_ID_ISSUES]
            detail = "; ".join(f"{seq_id} -> {locs}" for seq_id, locs in shown)
            more = len(duplicates) - len(shown)
            suffix = f" ... ({more} more duplicate ID(s) not shown)" if more > 0 else ""
            parts.append(f"{len(duplicates)} duplicated sequence ID(s): {detail}{suffix}")
        if empty_headers:
            shown_empty = empty_headers[:_MAX_REPORTED_ID_ISSUES]
            more = len(empty_headers) - len(shown_empty)
            suffix = f" ... ({more} more not shown)" if more > 0 else ""
            parts.append(
                f"{len(empty_headers)} record(s) with an empty header: {shown_empty}{suffix}"
            )
        super().__init__(
            "Sequence ID check failed, loading aborted (sequence IDs must be unique and "
            "non-empty both within a genome and across genomes; consider prefixing headers "
            "with the genome name, e.g. '>genome_name|gene_id'): " + "; ".join(parts)
        )


class InvalidSequenceError(ValueError):
    """规范化后序列仍含字母表之外的字符(含序列中间的 '*')。

    字母表为 20 种标准氨基酸加 BZJXUO。程序不自行猜测如何修复, 直接中断, 要求用户清洗输入后重新运行。

    Attributes:
        issues: (基因组文件名, 序列 ID, 非法字符字符串) 列表, 按出现顺序。
    """

    def __init__(self, issues: List[Tuple[str, str, str]]) -> None:
        self.issues = issues
        shown = issues[:_MAX_REPORTED_ID_ISSUES]
        detail = "; ".join(
            f"{name}: {seq_id} contains invalid character(s) {chars!r}" for name, seq_id, chars in shown
        )
        more = len(issues) - len(shown)
        suffix = f" ... ({more} more not shown)" if more > 0 else ""
        super().__init__(
            f"Sequence content check failed, loading aborted ({len(issues)} sequence(s) "
            f"contain invalid characters; valid characters are the 20 standard amino acids "
            f"plus BZJXUO, a single trailing '*' is stripped automatically, and '*' is not "
            f"allowed inside a sequence; clean the input and run again): {detail}{suffix}"
        )


def _normalize_sequence(sequence: str) -> Tuple[str, bool, bool, bool]:
    """无损规范化一条序列。

    返回 (规范化序列, 是否去过空白, 是否转过大写, 是否去过末尾*)。

    大写只作用于 ASCII 字符: 全 ASCII 时整体 upper(); 含非 ASCII 字符时逐字符
    只大写 ASCII 字符、非 ASCII 原样保留(避免如 'ß'.upper() == 'SS' 把非法字符
    变合法), 交给后续字母表校验拦截。
    """
    compact = "".join(sequence.split())
    stripped_ws = len(compact) != len(sequence)
    if compact.isascii():
        upper = compact.upper()
    else:
        upper = "".join(ch.upper() if ch.isascii() else ch for ch in compact)
    uppercased = upper != compact
    compact = upper
    stripped_star = False
    if compact.endswith("*"):
        compact = compact[:-1]
        stripped_star = True
    return compact, stripped_ws, uppercased, stripped_star


def discover_fasta_files(directory: str) -> List[str]:
    """扫描目录下的 FASTA 文件(*.fasta/*.fa/*.faa),按路径排序后返回。

    供未来 cli.py 的 -i 目录参数调用:先用本函数把目录展开成文件列表,
    再传给 GenomeLoadStage.run()。GenomeLoadStage 本身的接口不因此改变。
    """
    paths: List[str] = []
    for pattern in _FASTA_EXTENSIONS:
        paths.extend(glob.glob(os.path.join(directory, pattern)))
    return sorted(set(paths))


def build_input_signature(file_paths: List[str]) -> List[Tuple[str, int, float]]:
    """构造 `-i` 输入文件集合的签名, 用于 `--resume`/`-a` 的一致性校验。

    签名内容为 `(basename, size, mtime)` 三元组列表(按 basename 排序), 而不是单纯的 basename 集合。
    选用 "文件大小+mtime" 而非完整内容 hash(如 MD5), 是权衡性能后的折中方案: `os.stat` 几乎零开销,
    能拦住"同名但内容已被替换"的绝大多数真实误用场景(文件大小或 mtime 通常会随内容变化而变),
    但不保证能拦住"刻意伪造相同大小+相同mtime"的极端场景——这类场景需要用户蓄意构造, 现实中概率极低,
    为此引入全文件 MD5 校验的运行时开销(resume/append 每次启动都要重新读一遍所有历史文件内容)并不划算。
    """
    signature: List[Tuple[str, int, float]] = []
    for file_path in file_paths:
        stat = os.stat(file_path)
        signature.append((os.path.basename(file_path), stat.st_size, stat.st_mtime))
    return sorted(signature, key=lambda item: item[0])


# 解析事件回调: (category, item, count)。category 取自 data_quality_report 的类别常量。
ParseEventCallback = Callable[[str, str, int], None]


def _parse_fasta(
    file_path: str,
    on_event: Optional[ParseEventCallback] = None,
) -> Iterator[Tuple[str, str]]:
    """极简 FASTA 解析器,逐条产出 (header, sequence)。

    header 为 ">" 之后到行尾的原始文本(本阶段不保留，仅解析时使用);
    sequence 为去除换行/空白后拼接的序列字符串。

    健壮性边界处理(与"不静默"原则保持一致):
    - 若文件开头在第一个 ">" 之前出现非空序列行(无合法 header 归属),
      记录 warning 后丢弃该片段, 不计入任何基因;
    - 若某条记录的序列为空(如连续两个 ">" 行, header 之间无序列),
      记录 warning 后跳过该记录, 不产出 length=0 的空序列。

    on_event: 可选回调 `(category, item, count)`, 用于把上述两类被丢弃的情况上报给数据质量报告; 空序列记录每条上报一次(item 为
    header 第一个空白前的 token), 首个 ">" 之前的游离序列行在文件解析完后汇总上报一次(count 为行数)。不传时行为与此前完全一致。
    """
    header: str = ""
    seen_header: bool = False
    seq_chunks: List[str] = []
    n_stray_lines = 0

    def report_empty_record() -> None:
        if on_event is not None:
            on_event(RECORD_SKIPPED_EMPTY, header.split()[0] if header else "(empty header)", 1)

    with open(file_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seen_header:
                    sequence = "".join(seq_chunks)
                    if sequence:
                        yield header, sequence
                    else:
                        logger.warning(
                            "FASTA record has an empty sequence; skipped: file_path=%s header=%r",
                            file_path, header,
                        )
                        report_empty_record()
                header = line[1:].strip()
                seen_header = True
                seq_chunks = []
            else:
                if not seen_header:
                    logger.warning(
                        "FASTA file has sequence lines before the first '>'; ignored: file_path=%s",
                        file_path,
                    )
                    n_stray_lines += 1
                    continue
                seq_chunks.append(line)
        if seen_header:
            sequence = "".join(seq_chunks)
            if sequence:
                yield header, sequence
            else:
                logger.warning(
                    "FASTA record has an empty sequence; skipped: file_path=%s header=%r",
                    file_path, header,
                )
                report_empty_record()
    if n_stray_lines and on_event is not None:
        on_event(STRAY_SEQUENCE_BEFORE_HEADER, "", n_stray_lines)


_GENOME_CODE_PREFIX = "G"
_GENOME_CODE_WIDTH = 5


class GenomeLoadStage:
    """对应 v1 Step1 的现代化实现。"""

    def __init__(self) -> None:
        # 数据质量事件(不持久化, 只在内存里供 Pipeline/CLI 汇总到 data_quality_report.tsv)。每次 `run` 开头清空, 成功返回前写入;
        # `run` 抛异常(序列校验失败等)时保持为空。调用 `run` 之后才有意义。
        self.quality_events: List[QualityEvent] = []

    def run(
        self,
        genome_files: List[str],
        existing_genomes: Optional[Dict[str, Genome]] = None,
    ) -> Dict[str, Genome]:
        """解析一批 FASTA 文件,返回 genome_id -> Genome 映射。

        genome_id 为 LINC 内部生成的短编号(如 "G00001"),与原始文件名完全解耦(原文件名可能包含任意字符, 不适合直接参与 gene_id 拼接,
        因此改为内部顺序编号); 原始文件名(去掉扩展名)保存在 `Genome.source_file_name`,仅用于展示、重名检测与 --resume/--append 一致性校验。

        gene_id 格式为 "{genome_id}|{local_id}",local_id 为基因在文件中的
        序号(从 1 开始); 原始 FASTA header 保存在 `Gene.original_header`,
        用于最终结果回填为用户可读的原始 ID。

        全部基因组解析完成后, 校验 original_header 在基因组内、跨基因组(含 `existing_genomes` 中的历史基因组)均唯一且非空, 否则抛出
        DuplicateSequenceIdError。

        `existing_genomes`(`--append` 设计, 为配合 genome_id 短编号化改为传入完整的历史 genomes 字典): 若传入,
        表示历史(此前已完整运行过)的 genome_id -> Genome 映射。本次用于: ①按历史 `source_file_name` 检测新文件是否与历史重名(无法自行消歧的歧义,
        直接中断,与本次新文件之间互相重名的处理方式一致); 状态为 FAILED 的历史基因组不参与该检测(它没有产出任何结果, 用户修好文件后应能用同名文件重新追加,
        新文件会被分配新的 genome_id); ②新 genome_id 的编号从历史最大编号(含 FAILED 的)之后接续分配, 保证不与历史 genome_id 冲突、且历史已分配的
        genome_id 保持不变。
        """
        self.quality_events = []
        collector = QualityEventCollector()
        existing_genomes = existing_genomes or {}
        existing_source_file_names = {
            genome.source_file_name
            for genome in existing_genomes.values()
            if genome.status != GenomeStatus.FAILED
        }
        self._check_filename_conflicts(genome_files, existing_source_file_names)

        next_code_num = self._next_code_number(existing_genomes)
        result: Dict[str, Genome] = {}
        invalid_issues: List[Tuple[str, str, str]] = []
        for file_path in sorted(genome_files, key=self._extract_source_file_name):
            source_file_name = self._extract_source_file_name(file_path)
            genome_id = self._format_genome_code(next_code_num)
            next_code_num += 1
            genome = self._load_single_genome(
                genome_id, source_file_name, file_path, invalid_issues, collector
            )
            result[genome_id] = genome
        if invalid_issues:
            logger.error(
                "Sequence content check failed: %d sequence(s) contain invalid characters; aborting",
                len(invalid_issues),
            )
            raise InvalidSequenceError(invalid_issues)
        self._check_sequence_id_uniqueness(result, existing_genomes)
        self._log_summary(result)
        self.quality_events = collector.events()
        return result

    @staticmethod
    def _check_sequence_id_uniqueness(
        new_genomes: Dict[str, Genome],
        existing_genomes: Dict[str, Genome],
    ) -> None:
        """校验序列 ID(original_header)唯一且非空, 违反即中断。

        覆盖三类冲突: 同一基因组内重复、跨基因组重复、与历史基因组重复
        (--append)。历史基因组自身不重新校验(只作为对照集合)。
        """
        first_seen: Dict[str, str] = {}
        for genome in existing_genomes.values():
            if genome.status != GenomeStatus.LOADED:
                continue
            label = f"{genome.source_file_name}[history]"
            for gene in genome.genes:
                if gene.original_header is not None:
                    first_seen.setdefault(gene.original_header, label)

        duplicates: Dict[str, List[str]] = {}
        empty_headers: List[str] = []
        for genome in new_genomes.values():
            if genome.status != GenomeStatus.LOADED:
                continue
            name = genome.source_file_name
            for gene in genome.genes:
                header = gene.original_header
                if header is None:
                    local_id = gene.gene_id.rsplit("|", 1)[-1]
                    empty_headers.append(f"{name}: record #{local_id}")
                elif header in first_seen:
                    duplicates.setdefault(header, [first_seen[header]]).append(name)
                else:
                    first_seen[header] = name

        if duplicates or empty_headers:
            logger.error(
                "Sequence ID check failed: %d duplicate ID(s), %d empty header(s); aborting",
                len(duplicates), len(empty_headers),
            )
            raise DuplicateSequenceIdError(duplicates, empty_headers)

    @staticmethod
    def _format_genome_code(num: int) -> str:
        return f"{_GENOME_CODE_PREFIX}{num:0{_GENOME_CODE_WIDTH}d}"

    @classmethod
    def _next_code_number(cls, existing_genomes: Dict[str, Genome]) -> int:
        """取历史 genome_id 编号中的最大值 + 1, 作为本次新编号的起点;
        历史为空则从 1 开始。
        """
        max_num = 0
        prefix_len = len(_GENOME_CODE_PREFIX)
        for genome_id in existing_genomes:
            suffix = genome_id[prefix_len:]
            if genome_id.startswith(_GENOME_CODE_PREFIX) and suffix.isdigit():
                max_num = max(max_num, int(suffix))
        return max_num + 1

    def _check_filename_conflicts(
        self,
        genome_files: List[str],
        existing_source_file_names: Optional[Set[str]] = None,
    ) -> None:
        """检测原始文件名(stem)重名, 一旦发现立即中断整个流程。

        与单文件解析失败(不存在/为空/格式异常)不同, 文件名冲突不是
        单个文件自身的问题, 而是程序无法自行消歧的歧义, 因此不适用
        "单文件失败不中断"的既有策略, 必须直接报错停止。
        """
        files_by_name: Dict[str, List[str]] = defaultdict(list)
        for file_path in genome_files:
            source_file_name = self._extract_source_file_name(file_path)
            files_by_name[source_file_name].append(file_path)
        conflicts = {
            name: paths
            for name, paths in files_by_name.items()
            if len(paths) > 1
        }
        if existing_source_file_names:
            for name, paths in files_by_name.items():
                if name in existing_source_file_names:
                    conflicts[name] = conflicts.get(name, []) + paths + ["<already in history>"]
        if conflicts:
            logger.error("Duplicate genome file names detected; aborting: %s", conflicts)
            raise GenomeIdConflictError(conflicts)

    @staticmethod
    def _extract_source_file_name(file_path: str) -> str:
        base_name = os.path.basename(file_path)
        source_file_name, _ = os.path.splitext(base_name)
        return source_file_name

    def _load_single_genome(
        self,
        genome_id: str,
        source_file_name: str,
        file_path: str,
        invalid_issues: Optional[List[Tuple[str, str, str]]] = None,
        collector: Optional[QualityEventCollector] = None,
    ) -> Genome:
        """解析单个基因组文件。含非法字符的序列不在此处中断, 而是追加到
        `invalid_issues`, 由 run() 在全部文件处理完后统一抛出 InvalidSequenceError。

        collector 非空时, 文件加载失败、记录被跳过、序列被规范化、疑似核酸都会作为数据质量事件记入其中(不影响原有日志与返回值)。
        """
        if invalid_issues is None:
            invalid_issues = []

        def emit(category: str, item: str = "", count: int = 1, detail: str = "") -> None:
            if collector is not None:
                collector.add(
                    QualityEvent(
                        stage=STAGE_LOAD,
                        category=category,
                        genome_id=genome_id,
                        genome_name=source_file_name,
                        item=item,
                        count=count,
                        detail=detail,
                    )
                )

        if not os.path.isfile(file_path):
            logger.warning(
                "Genome file does not exist; skipped and marked FAILED: genome_id=%s file_path=%s",
                genome_id, file_path,
            )
            emit(GENOME_FAILED, detail=f"file does not exist: {file_path}")
            return Genome(
                genome_id=genome_id,
                file_path=file_path,
                source_file_name=source_file_name,
                genes=[],
                status=GenomeStatus.FAILED,
            )

        genes: List[Gene] = []
        n_stripped_ws = n_uppercased = n_stripped_star = 0
        n_nucleotide_like = 0
        try:
            for header, raw_sequence in _parse_fasta(
                file_path, lambda category, item, count: emit(category, item, count)
            ):
                local_id = len(genes) + 1
                sequence, stripped_ws, uppercased, stripped_star = _normalize_sequence(
                    raw_sequence
                )
                n_stripped_ws += stripped_ws
                n_uppercased += uppercased
                n_stripped_star += stripped_star
                seq_id = header.split()[0] if header else f"record #{local_id}"
                if stripped_ws or uppercased or stripped_star:
                    operations = [
                        name for name, applied in (
                            ("internal whitespace removed", stripped_ws),
                            ("upper-cased", uppercased),
                            ("trailing '*' stripped", stripped_star),
                        ) if applied
                    ]
                    emit(SEQUENCE_NORMALIZED, seq_id, detail=", ".join(operations))
                if not sequence:
                    logger.warning(
                        "FASTA record is empty after normalization; skipped: file_path=%s header=%r",
                        file_path, header,
                    )
                    emit(RECORD_SKIPPED_EMPTY_AFTER_NORMALIZATION, seq_id)
                    continue
                residues = set(sequence)
                invalid_chars = residues - _VALID_RESIDUES
                if invalid_chars:
                    invalid_issues.append(
                        (source_file_name, seq_id, "".join(sorted(invalid_chars)))
                    )
                    continue
                if residues <= _NUCLEOTIDE_CHARS:
                    n_nucleotide_like += 1
                gene_id = f"{genome_id}|{local_id}"
                # original_header 取 header 第一个空白前的 token, 与 OrthoFinder习惯一致, 用于最终结果回填为用户可读的原始序列 ID。
                original_header = header.split()[0] if header else None
                genes.append(
                    Gene(
                        gene_id=gene_id,
                        genome_id=genome_id,
                        length=len(sequence),
                        sequence=sequence,
                        original_header=original_header,
                    )
                )
        except (OSError, UnicodeDecodeError) as exc:
            # UnicodeDecodeError 不是 OSError 子类: 非 UTF-8 文件按单文件失败处理, 不用 errors="replace" 以免静默改写序列 ID。
            logger.warning(
                "Failed to read genome file (including non-UTF-8 encoding); marked FAILED: genome_id=%s file_path=%s",
                genome_id, file_path, exc_info=True,
            )
            emit(GENOME_FAILED, detail=f"cannot read file ({type(exc).__name__}: {exc})")
            return Genome(
                genome_id=genome_id,
                file_path=file_path,
                source_file_name=source_file_name,
                genes=[],
                status=GenomeStatus.FAILED,
            )

        if not genes:
            logger.warning(
                "Genome file is empty (no sequences parsed); marked FAILED: genome_id=%s file_path=%s",
                genome_id, file_path,
            )
            emit(GENOME_FAILED, detail="no valid sequences parsed")
            return Genome(
                genome_id=genome_id,
                file_path=file_path,
                source_file_name=source_file_name,
                genes=[],
                status=GenomeStatus.FAILED,
            )

        if n_stripped_ws or n_uppercased or n_stripped_star:
            logger.warning(
                "Sequences normalized automatically: genome_id=%s file_path=%s "
                "internal whitespace removed in %d, upper-cased %d, trailing '*' stripped in %d",
                genome_id, file_path, n_stripped_ws, n_uppercased, n_stripped_star,
            )
        if n_nucleotide_like / len(genes) > _NUCLEOTIDE_SUSPECT_RATIO:
            logger.warning(
                "Suspected nucleotide sequences (%d/%d sequences consist only of ACGTUN; "
                "LINC needs protein sequences): genome_id=%s file_path=%s",
                n_nucleotide_like, len(genes), genome_id, file_path,
            )
            emit(
                SUSPECTED_NUCLEOTIDE,
                count=n_nucleotide_like,
                detail=f"{n_nucleotide_like}/{len(genes)} sequences consist only of ACGTUN; LINC needs protein sequences",
            )

        return Genome(
            genome_id=genome_id,
            file_path=file_path,
            source_file_name=source_file_name,
            genes=genes,
            status=GenomeStatus.LOADED,
        )

    @staticmethod
    def _log_summary(genomes: Dict[str, Genome]) -> None:
        total = len(genomes)
        loaded = [g for g in genomes.values() if g.status == GenomeStatus.LOADED]
        failed = [g for g in genomes.values() if g.status == GenomeStatus.FAILED]
        total_genes = sum(len(g.genes) for g in loaded)
        logger.info(
            "Genomes loaded: %d total, %d ok, %d failed (%d genes)",
            total, len(loaded), len(failed), total_genes,
        )
        for g in failed:
            logger.warning("Genome failed to load: genome_id=%s file_path=%s", g.genome_id, g.file_path)
