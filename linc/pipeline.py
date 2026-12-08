"""Pipeline: 串联 engine/ 五个 Stage 的编排层(含持久化/resume/append 扩展)。

设计依据: 多轮讨论确认(见 docs/开发进度.md):
- 不单独新建 `incremental_engine.py`, "增量并入"的核心算法已完整实现在
  `engine/global_join_stage.py` 里, Stage 编排顺序这件事直接放进本文件即可。
- `Pipeline.run()` 只负责编排 5 个 Stage 的调用顺序 + 通过 `RepositoryPort`
  做每个 Stage 产出的存取, 不负责生成摘要 dict/写 json/打印等表现层逻辑
  (这些仍由 cli.py 负责, 以便未来非 CLI 调用方式 (如 Python API) 可以直接
  复用 `Pipeline`)。
- 本次不做"朴素全量比对 vs 增量结果等价性"的端到端集成测试(暂缓)。

持久化: `--resume`/`--append` 均依托 `RepositoryPort` (实际为 `FileRepository`, 持久化到
`linc_work/state/`)已持久化的步骤结果:
- `resume()`: 按 genomes->intra_results->join_result->complete_ssn->families 的
  顺序检查哪些 Stage 已持久化过, 从中断点接着跑完剩余 Stage;
- `append()`: 新基因组只跑 GenomeLoadStage+IntraGenomeStage, 再与历史 `join_result` 接续运行 GlobalJoinStage(传入
  `initial_global_lib` 等), SSNBuilderStage/FamilyRefineStage 对合并后的完整数据全量重跑(不做增量优化, 保证正确性优先)。
"""
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Dict, Iterator, List, Optional, Tuple

from .core.entities import (
    CompleteSSN,
    Genome,
    GenomeIntraResult,
    GenomeStatus,
    IncrementalResult,
    OrthologFamily,
)
from .engine.collapse import CollapseRecord, compute_collapse_details
from .engine.family_refine_stage import FamilyRefineStage
from .engine.genome_load_stage import GenomeLoadStage, build_input_signature
from .engine.global_join_stage import GlobalJoinStage
from .engine.intra_genome_stage import IntraGenomeStage
from .engine.ssn_builder_stage import SSNBuilderStage
from .ports.storage_port import RepositoryPort
from .utils.data_quality_report import QualityEvent

logger = logging.getLogger(__name__)


class IndexMissingError(RuntimeError):
    """`--resume` 时发现历史 state 引用的比对索引已缺失。

    `GenomeIntraResult.genome_index` 只是 `AlignerPort.build_index` 返回的
    不透明 handle(如 mmseqs/diamond 的 DB 路径), state pkl 只持久化这个
    handle 本身, 不代表其指向的索引文件仍然存在。若用户手动删除了
    `linc_work/mmseqs_db`(或 diamond 对应目录)而 state 还在, 直接复用该
    handle 发起比对会在子进程层面崩溃、报错不友好, 因此在 `resume()` 中
    提前校验并抛出本异常, 由调用方(cli.py)给出清晰的修复指引。
    """


class ConfigMismatchError(RuntimeError):
    """`--resume`/`--append` 时发现本次算法参数与历史运行不一致。

    历史上 `resume()`/`append()` 会直接复用历史 state(用旧参数算出的
    `intra_results`/`join_result` 等)并用本次(可能不同的)参数继续跑后续
    Stage, 完全不报错, 产出新旧参数混搭的不一致结果。本异常在检测到参数
    不一致且调用方未显式传入 `force=True` 时抛出, 列出全部不一致的字段
    (历史值 vs 本次值), 要求用户确认后用 `--force` 显式覆盖继续, 或保持
    参数一致/重新完整运行。
    """


@dataclass
class PipelineConfig:
    """Pipeline 运行所需的全部算法参数, 收拢自 cli.py 的 `run` 命令选项。"""

    cutoff_i: float = 0.5
    cutoff_ii: float = 0.8
    cutoff_c: float = 0.5
    cov_mode: int = 0
    max_per_cluster: int = 5
    edge_completion_mode: str = "representative_member"
    mega_cluster_warning_threshold: Optional[int] = None
    inflation: float = 1.5
    edge_weight_mode: str = "identity_x_coverage"
    edge_weight_alpha: float = 0.5
    # 基因数 < 该值的连通分量不做 MCL 细分, 直接输出
    mcl_min_component_size: int = 5
    # 默认 False 即各 Stage 用完 search()/mcl 产生的中间文件即删, 避免 `linc_work` 无限累积; 设为 True
    # 保留全部中间产物以便调试(索引目录/state pkl 不受影响, 始终保留)。
    keep_intermediate: bool = False
    # 传给 mcl 的 `-te` 线程数(合并为全图一次mcl调用后, 通过 mcl 自身多线程利用多核); 0 表示不显式指定。纯性能参数, 不影响算法结果, 已在
    # `_check_config_consistency` 中排除, 不参与 resume/append 的参数一致性校验(修改线程数不应触发强制重算)。
    threads: int = 0
    # 组内自比对并发基因组数: 0 表示按可用核数自动分配(不超过总线程预算), 1 表示串行, >1 为显式并发数。纯性能参数, 不影响算法结果。
    intra_workers: int = 0
    # 搜索阶段(mmseqs/diamond)的 evalue 阈值, 即 aligner 的 -e 参数, 决定"哪些 hit 会被搜出来"。语义参数, 影响结果,
    # 纳入一致性校验(不加进 non_semantic_fields)。
    search_evalue: float = 1e-5
    # 调试出口: 非空时, GlobalJoinStage/SSNBuilderStage会把 cutoff 过滤之前的全部原始比对 hit(含低 identity 的)落盘到该目录, 供离线
    # RBB 等验证脚本使用。纯调试参数, 不改变任何算法逻辑, 不影响结果, 已加入 non_semantic_fields, 不参与 resume/append 的参数一致性校验。
    dump_raw_hits: Optional[str] = None
    # 接触判据的 evalue阈值。None = 最宽松(所有 search 返回的 hit 都算接触, 即 evalue <= 搜索阈值);
    # 设为更小值(如 1e-10)可收紧"接触"、减少 full 补边的搜索量(性能旋钮)。语义参数, 影响结果, 纳入一致性校验(不加进 non_semantic_fields)。
    touch_evalue: Optional[float] = None
    # 折叠式家族聚类: collapsed(默认)=高相似(>=cutoff_ii)成员折叠到代表上, 仅在代表图上 MCL 后再展开;
    # full_graph=全 SSN 上 MCL。语义参数, 纳入一致性校验。
    family_mode: str = "collapsed"
    # 比对后端身份("mmseqs" / "diamond"), 纳入一致性校验, 防止 --resume/--append 静默切换比对器;
    # None 表示未指定(兼容 Python API 直接构造或历史未记录该字段的 config.pkl)。
    aligner_backend: Optional[str] = None


@dataclass
class PipelineResult:
    """`Pipeline.run()` 的返回值, 汇总 5 个 Stage 的全部产出。"""

    genomes: Dict[str, Genome] = field(default_factory=dict)
    intra_results: Dict[str, GenomeIntraResult] = field(default_factory=dict)
    join_result: Optional[IncrementalResult] = None
    complete_ssn: Optional[CompleteSSN] = None
    families: List[OrthologFamily] = field(default_factory=list)
    # 各阶段墙钟耗时(秒), 键为 load/intra/join/ssn/family。resume 时被复用而未重跑的阶段记 None。只用于运行元数据, 不持久化。
    stage_seconds: Dict[str, Optional[float]] = field(default_factory=dict)
    # 逐基因组的耗时与比对统计: {"intra": {genome_id: {...}}, "join": {genome_id: {...}}}。只含本次实际重跑的阶段和基因组
    # (resume 复用的阶段对应子字典为空, append 只含新处理的基因组, --force 重算历史基因组时它们也计入)。不持久化,
    # 由 CLI 合并进 `genome_perf_stats.tsv`。
    genome_stats: Dict[str, Dict[str, Dict[str, object]]] = field(default_factory=dict)
    # 数据质量事件(load 阶段与 family 阶段): 只含本次实际重跑的阶段(resume 复用的阶段没有事件, append 的 load 事件只含新加载的基因组)。
    # 不持久化, 由 CLI 合并进 `data_quality_report.tsv`。
    quality_events: List[QualityEvent] = field(default_factory=list)
    # 折叠细节 `{被折叠基因: CollapseRecord}`: 仅 family_mode=collapsed 且本次实际计算了折叠映射时非空
    # (resume 在 ssn 与 family 都复用时不补算, append 按合并后的完整结果计算)。不持久化, 由 CLI 写成 `collapse_map.tsv`。
    collapse_details: Dict[str, CollapseRecord] = field(default_factory=dict)


STAGE_NAMES = ("load", "intra", "join", "ssn", "family")


@contextmanager
def _timed(store: Dict[str, Optional[float]], key: str) -> Iterator[None]:
    """把 with 块的墙钟耗时(秒)记入 `store[key]`; 块内抛异常时不记录。"""
    start = time.perf_counter()
    yield
    store[key] = round(time.perf_counter() - start, 3)


class Pipeline:
    """按顺序编排 GenomeLoadStage -> IntraGenomeStage -> GlobalJoinStage ->
    SSNBuilderStage -> FamilyRefineStage, 每个 Stage 跑完后通过
    `RepositoryPort` 保存其产出。
    """

    def __init__(
        self,
        aligner,
        clustering_for_intra,
        clustering_for_mcl,
        repository: RepositoryPort,
        config: PipelineConfig,
    ) -> None:
        self._aligner = aligner
        self._clustering_for_intra = clustering_for_intra
        self._clustering_for_mcl = clustering_for_mcl
        self._repository = repository
        self._config = config
        # 本次 run/resume/append 收集到的逐基因组统计(每次调用开头清空)。
        self._intra_stats: Dict[str, Dict[str, object]] = {}
        self._join_stats: Dict[str, Dict[str, object]] = {}
        # 本次 run/resume/append 收集到的数据质量事件(每次调用开头清空)。
        self._load_events: List[QualityEvent] = []
        self._family_events: List[QualityEvent] = []

    def _reset_genome_stats(self) -> None:
        self._intra_stats = {}
        self._join_stats = {}
        self._load_events = []
        self._family_events = []

    def _quality_events_snapshot(self) -> List[QualityEvent]:
        return list(self._load_events) + list(self._family_events)

    def _genome_stats_snapshot(self) -> Dict[str, Dict[str, Dict[str, object]]]:
        return {"intra": dict(self._intra_stats), "join": dict(self._join_stats)}

    def _check_genome_indexes(
        self,
        intra_results: Dict[str, GenomeIntraResult],
        action: str = "resume",
    ) -> None:
        """校验 `intra_results` 中每个非空 `genome_index` 对应的索引仍可用。

        `--resume` 从历史 state 加载 `intra_results` 时调用: 后续 Stage(GlobalJoinStage/
        SSNBuilderStage)会直接复用这些 handle 发起 `search`, 若对应索引已被用户手动删除, 应在此处提前失败并给出清晰指引, 而不是让比对工具子进程崩溃。

        `append()` 在 `edge_completion_mode == "full"` 且未触发 --force 重算时也调用本方法(full 模式补边会复用历史基因组的索引作为
        target), `action` 用于区分 `resume`/`append` 两种场景的报错文字。
        """
        if action not in ("resume", "append"):
            raise ValueError(f"Unknown action: {action!r}")
        missing = [
            genome_id
            for genome_id, intra in intra_results.items()
            if intra.genome_index is not None
            and not self._aligner.index_exists(intra.genome_index)
        ]
        if missing and action == "append":
            raise IndexMissingError(
                "--append failed: the alignment indexes of these historical genomes are "
                "missing (possibly deleted manually), but cross-genome edge completion in "
                "--edge-completion-mode full needs to reuse them: "
                f"{sorted(missing)}; this append has not written any result and the "
                "historical state is untouched. You can append with "
                "--edge-completion-mode representative_member (this mode does not need "
                "historical indexes, but the consistency check rejects it if it differs from "
                "the historical parameters, so first confirm the mode used by the historical "
                "run), or rerun a complete `linc run` on all data (including the batch to "
                "append) after cleaning -o or using a new output directory."
            )
        if missing:
            raise IndexMissingError(
                "--resume failed: the alignment indexes of these genomes are missing "
                "(possibly deleted manually) while the historical state still references "
                f"them: {sorted(missing)}; indexes and state must exist together to resume "
                "safely, so delete linc_work under the -o directory and rerun a complete "
                "`linc run`."
            )

    def _check_config_consistency(self, force: bool, action: str) -> bool:
        """校验本次算法参数(`self._config`)与历史持久化的参数是否一致。

        历史 state 不存在 `config.pkl`(旧 state)时,
        视为"无法校验", 只打印 warning 并放行, 不阻断 resume/append, 返回 `False`
        (不视为"发生了不一致", 不触发调用方的强制重算逻辑)。

        返回值 `mismatched: bool` 表示"本次是否检测到参数不一致(无论是否
        因 --force 被放行)"。调用方(`resume`/`append`)必须在 `mismatched`
        为 `True` 时, 忽略任何已持久化的 intra_results/join_result/
        complete_ssn/families 缓存, 强制用本次(新)参数从 IntraGenomeStage
        开始对全部历史基因组重新计算——否则 --force 只是放行了检查、却仍
        然复用旧参数算出的缓存, 产出会在同一次结果里悄悄混用新旧参数
        (风险1)。force 覆盖事件会写入 `append_audit_log` 持久化留痕, 不会
        因为随后 `save_config()` 更新基线而被悄悄抹掉(风险2)。
        """
        historical_config = self._repository.load_config()
        if historical_config is None:
            logger.warning(
                "No algorithm-parameter record (config.pkl) found in the historical state; "
                "it may be a legacy state written before this check existed, so the "
                "parameter consistency check was skipped."
            )
            return False
        current_config = asdict(self._config)
        # 纯性能/调试参数(不影响算法结果), 修改它们不应触发 ConfigMismatchError 或强制重算。
        non_semantic_fields = {"threads", "intra_workers", "dump_raw_hits", "keep_intermediate"}
        mismatched = {}
        for key, cur_val in current_config.items():
            if key in non_semantic_fields:
                continue
            hist_val = historical_config.get(key)
            if key == "aligner_backend" and (hist_val is None or cur_val is None):
                continue
            if hist_val != cur_val:
                mismatched[key] = (hist_val, cur_val)
        if not mismatched:
            return False
        detail = "; ".join(
            f"{key}: historical={hist!r}, current={cur!r}"
            for key, (hist, cur) in sorted(mismatched.items())
        )
        if force:
            logger.warning(
                "Algorithm parameters differ from the historical run, but --force was given: "
                "ignoring the persisted intra_results/join_result/complete_ssn/families "
                "caches and recomputing all historical genomes from IntraGenomeStage with the "
                "new parameters (close to a full rerun, slower than a normal resume/append) "
                "to avoid mixing old and new parameters: %s", detail,
            )
            self._repository.append_audit_log(
                {
                    "timestamp": datetime.now().isoformat(),
                    "event": "force_config_override",
                    "action": action,
                    "mismatched_fields": {
                        key: {"historical": hist, "current": cur}
                        for key, (hist, cur) in mismatched.items()
                    },
                }
            )
            return True
        raise ConfigMismatchError(
            f"--resume/--append failed: the algorithm parameters differ from the historical run: {detail}; "
            "continuing directly would mix old and new parameters. If you really want to "
            "override, add --force (this recomputes all historical genomes from "
            "IntraGenomeStage, at your own risk); otherwise keep the parameters identical to "
            "the historical run, or delete linc_work under the -o directory and rerun a "
            "complete `linc run`."
        )

    @staticmethod
    def _loaded_only(genomes: Dict[str, Genome]) -> Dict[str, Genome]:
        return {
            genome_id: genome
            for genome_id, genome in genomes.items()
            if genome.status == GenomeStatus.LOADED
        }

    def _resolve_intra_parallelism(self, n_genomes: int) -> Tuple[int, int]:
        """根据总线程预算与基因组数量决定组内自比对并发度 `(workers, per_worker_threads)`。"""
        config = self._config
        if n_genomes <= 1 or config.intra_workers == 1 or not hasattr(self._aligner, "with_threads"):
            return 1, config.threads
        total_threads = config.threads if config.threads > 0 else (os.cpu_count() or 1)
        if config.intra_workers > 1:
            workers = min(n_genomes, config.intra_workers)
        else:
            # 默认为每个并发基因组保留 4 线程(如 8 核 -> 2x4, 16 核 -> 4x4),
            # 兼顾 MMseqs2/DIAMOND 的单进程多核效率并避免过多并发子进程争抢内存带宽。
            workers = min(n_genomes, total_threads // 4)
            if workers < 2:
                return 1, config.threads
        per_worker_threads = max(1, total_threads // workers)
        return workers, per_worker_threads

    def _make_intra_stage(self, aligner) -> IntraGenomeStage:
        config = self._config
        return IntraGenomeStage(
            aligner=aligner,
            clustering=self._clustering_for_intra,
            cutoff_i=config.cutoff_i,
            cutoff_ii=config.cutoff_ii,
            cutoff_c=config.cutoff_c,
            cov_mode=config.cov_mode,
            max_per_cluster=config.max_per_cluster,
            cleanup_intermediate=not config.keep_intermediate,
            edge_completion_mode=config.edge_completion_mode,
        )

    def _run_intra(self, loaded_genomes: Dict[str, Genome]) -> Dict[str, GenomeIntraResult]:
        total = len(loaded_genomes)
        workers, per_worker_threads = self._resolve_intra_parallelism(total)
        if workers <= 1:
            intra_stage = self._make_intra_stage(self._aligner)
            results: Dict[str, GenomeIntraResult] = {}
            for idx, (genome_id, genome) in enumerate(loaded_genomes.items(), start=1):
                result = intra_stage.run(genome)
                results[genome_id] = result
                logger.info(
                    "Intra [%d/%d] %s: %d genes -> %d representatives",
                    idx, total, genome_id, result.n_genes, result.n_representatives,
                )
            self._intra_stats.update(intra_stage.genome_stats)
            return results

        worker_aligner = self._aligner.with_threads(per_worker_threads)
        logger.debug(
            "Running IntraGenomeStage concurrently: %d workers x %d threads/worker (%d genomes)",
            workers, per_worker_threads, total,
        )

        def _run_one(item: Tuple[str, Genome]) -> Tuple[str, GenomeIntraResult, Dict[str, object]]:
            gid, genome = item
            stage = self._make_intra_stage(worker_aligner)
            res = stage.run(genome)
            return gid, res, stage.genome_stats[gid]

        results = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, (genome_id, result, stats) in enumerate(
                pool.map(_run_one, loaded_genomes.items()), start=1
            ):
                results[genome_id] = result
                self._intra_stats[genome_id] = stats
                logger.info(
                    "Intra [%d/%d] %s: %d genes -> %d representatives",
                    idx, total, genome_id, result.n_genes, result.n_representatives,
                )
        return results

    def _run_join(
        self,
        loaded_genomes: Dict[str, Genome],
        intra_results: Dict[str, GenomeIntraResult],
        initial_global_lib=None,
        initial_ssn_edges=None,
        initial_cluster_counter: int = 0,
        initial_touching_map=None,
    ) -> IncrementalResult:
        """按 `PipelineConfig` 构造 `GlobalJoinStage` 并运行, 返回 `IncrementalResult`。

        `initial_*` 四个参数仅用于 `--append`: 传入历史全局库、稀疏边、簇计数器和
        touching_map, 让本次在历史基础上继续并入 `loaded_genomes`; 首次运行全部省略。
        """
        config = self._config
        join_stage = GlobalJoinStage(
            aligner=self._aligner,
            cutoff_i=config.cutoff_i,
            cutoff_ii=config.cutoff_ii,
            cutoff_c=config.cutoff_c,
            cov_mode=config.cov_mode,
            max_per_cluster=config.max_per_cluster,
            cleanup_intermediate=not config.keep_intermediate,
            dump_raw_hits=config.dump_raw_hits,
            touch_evalue=config.touch_evalue,
        )
        result = join_stage.run(
            loaded_genomes,
            intra_results,
            initial_global_lib=initial_global_lib,
            initial_ssn_edges=initial_ssn_edges,
            initial_cluster_counter=initial_cluster_counter,
            initial_touching_map=initial_touching_map,
        )
        self._join_stats.update(join_stage.genome_stats)
        return result

    def _run_ssn(
        self,
        loaded_genomes: Dict[str, Genome],
        intra_results: Dict[str, GenomeIntraResult],
        join_result: IncrementalResult,
        collapse_map: Optional[Dict[str, str]] = None,
    ) -> CompleteSSN:
        config = self._config
        if collapse_map is None:
            collapse_map = self._collapse_map(intra_results, join_result)
        ssn_stage = SSNBuilderStage(
            aligner=self._aligner,
            edge_completion_mode=config.edge_completion_mode,
            mega_cluster_warning_threshold=config.mega_cluster_warning_threshold,
            cutoff_i=config.cutoff_i,
            cutoff_c=config.cutoff_c,
            cov_mode=config.cov_mode,
            cleanup_intermediate=not config.keep_intermediate,
            dump_raw_hits=config.dump_raw_hits,
            collapsed_genes=set(collapse_map),
        )
        return ssn_stage.run(loaded_genomes, intra_results, join_result)

    def _collapse_details(
        self,
        intra_results: Dict[str, GenomeIntraResult],
        join_result: IncrementalResult,
    ) -> Dict[str, CollapseRecord]:
        """按 family_mode 计算折叠细节(非 collapsed 模式为空)。"""
        config = self._config
        if config.family_mode != "collapsed":
            return {}
        details = compute_collapse_details(
            join_result, intra_results, config.cutoff_ii, config.cutoff_c
        )
        logger.debug("family_mode=collapsed: collapsed %d gene(s)", len(details))
        return details

    @staticmethod
    def _anchor_map(details: Dict[str, CollapseRecord]) -> Dict[str, str]:
        """折叠细节 -> `{被折叠基因: 锚点}`, 供 SSN/Family 阶段使用。"""
        return {gene: record.anchor for gene, record in details.items()}

    def _collapse_map(
        self,
        intra_results: Dict[str, GenomeIntraResult],
        join_result: IncrementalResult,
    ) -> Dict[str, str]:
        return self._anchor_map(self._collapse_details(intra_results, join_result))

    def _run_family(
        self,
        complete_ssn: CompleteSSN,
        intra_results: Dict[str, GenomeIntraResult],
        join_result: IncrementalResult,
        collapse_map: Optional[Dict[str, str]] = None,
    ) -> List[OrthologFamily]:
        """按 `PipelineConfig` 构造 `FamilyRefineStage` 并运行, 返回同源家族列表。

        collapse_map 为 None 时由 `_collapse_map` 按 family_mode 现算(非 collapsed 模式为空);
        调用方也可传入已算好的映射, 以保证与 SSN 阶段用同一份。
        会把全部局部簇成员的基因 id 传给 Stage, 使零边的孤立基因也能成为独立家族。
        """
        config = self._config
        if collapse_map is None:
            collapse_map = self._collapse_map(intra_results, join_result)
        family_stage = FamilyRefineStage(
            clustering=self._clustering_for_mcl,
            inflation=config.inflation,
            edge_weight_mode=config.edge_weight_mode,
            edge_weight_alpha=config.edge_weight_alpha,
            cleanup_intermediate=not config.keep_intermediate,
            threads=config.threads,
            mcl_min_component_size=config.mcl_min_component_size,
        )
        # 传入全部基因id, 以便零边的孤立基因也能被显式补成图节点, 避免在 nx.connected_components() 中被静默忽略而从最终家族结果中消失(详见
        # family_refine_stage.py 模块docstring)。
        all_gene_ids = {
            gene_id
            for intra in intra_results.values()
            for cluster in intra.local_clusters
            for gene_id in cluster.member_ids
        }
        families = family_stage.run(
            complete_ssn,
            all_gene_ids=all_gene_ids,
            collapse_map=collapse_map,
        )
        self._family_events = list(family_stage.quality_events)
        return families

    def run(self, genome_files: List[str]) -> PipelineResult:
        """首次完整运行(无历史状态), 依次跑完 5 个 Stage 并逐一持久化。"""
        # 签名在加载前计算(取加载前的文件大小/mtime), 但要等第一阶段成功后才落盘:
        # 序列校验失败时不留下任何状态, 用户修好输入可直接重跑。
        input_signature = build_input_signature(genome_files)
        self._reset_genome_stats()
        stage_seconds: Dict[str, Optional[float]] = {}

        with _timed(stage_seconds, "load"):
            load_stage = GenomeLoadStage()
            genomes = load_stage.run(genome_files)
            self._load_events = list(load_stage.quality_events)
        # 签名、genomes 与初始语义配置同批原子提交, 避免首次运行在 intra/join 中途中断后
        # 缺失 config.pkl, 导致后续 --resume 更换参数时静默复用旧参数缓存。
        self._repository.commit_state_batch(
            {
                "input_signature": input_signature,
                "genomes": genomes,
                "config": asdict(self._config),
            }
        )

        loaded_genomes = self._loaded_only(genomes)

        with _timed(stage_seconds, "intra"):
            intra_results = self._run_intra(loaded_genomes)
            self._repository.save_intra_results(intra_results)

        with _timed(stage_seconds, "join"):
            join_result = self._run_join(loaded_genomes, intra_results)
            self._repository.save_join_result(join_result)

        # collapse_map 的计算归入 ssn 阶段计时。
        with _timed(stage_seconds, "ssn"):
            collapse_details = self._collapse_details(intra_results, join_result)
            collapse_map = self._anchor_map(collapse_details)
            complete_ssn = self._run_ssn(
                loaded_genomes, intra_results, join_result, collapse_map
            )
            self._repository.save_complete_ssn(complete_ssn)

        with _timed(stage_seconds, "family"):
            families = self._run_family(
                complete_ssn, intra_results, join_result, collapse_map
            )
            self._repository.save_families(families)

        # 持久化本次运行使用的全部算法参数, 供后续 --resume/--append 校验一致性。必须等全部 Stage 产出都已成功落盘之后才保存, 否则一旦中途崩溃,
        # config.pkl 会被"提前"更新为本次参数, 而部分 Stage 产出仍是旧参数(甚至是上一次运行遗留)的残留文件, 导致下次 resume
        # 时一致性校验对比的是"已经被更新过的历史 config", 无法察觉这个不一致。
        self._repository.save_config(asdict(self._config))

        return PipelineResult(
            genomes=genomes,
            intra_results=intra_results,
            join_result=join_result,
            complete_ssn=complete_ssn,
            families=families,
            stage_seconds=stage_seconds,
            genome_stats=self._genome_stats_snapshot(),
            quality_events=self._quality_events_snapshot(),
            collapse_details=collapse_details,
        )

    def resume(self, genome_files: List[str], force: bool = False) -> PipelineResult:
        """从上次中断处接着跑完剩余 Stage。

        要求 `genome_files` 与历史 `-i` 签名一致(由 cli.py 校验后调用本方法,
        本方法内部不再重复校验, 专注于"从哪个 Stage 接着跑")。

        `force`: 若本次算法参数与历史持久化的参数不一致, 默认抛出 `ConfigMismatchError`; 传入 `force=True` 则记 warning +
        持久化审计记录后继续执行, 并强制忽略所有已持久化的 Stage 缓存、从 IntraGenomeStage 开始用新参数对全部基因组重算。
        """
        repo = self._repository
        # 先处理上次 append 崩溃遗留的未完成批量提交。
        repo.recover_pending_commit()
        forced_override = self._check_config_consistency(force=force, action="resume")
        # 被复用而未重跑的阶段保持 None。
        stage_seconds: Dict[str, Optional[float]] = {name: None for name in STAGE_NAMES}
        self._reset_genome_stats()

        if repo.has_genomes():
            genomes = repo.load_genomes()
        else:
            with _timed(stage_seconds, "load"):
                load_stage = GenomeLoadStage()
                genomes = load_stage.run(genome_files)
                self._load_events = list(load_stage.quality_events)
                repo.save_genomes(genomes)

        loaded_genomes = self._loaded_only(genomes)

        # 一旦检测到参数不一致且用户显式 --force, 不能再信任任何已持久化的 intra_results/
        # join_result/complete_ssn/families 缓存(它们可能是用旧参数算出的)——必须强制忽略缓存, 从 IntraGenomeStage
        # 开始用本次新参数对全部历史基因组重新计算, 避免同一次产出里混用新旧参数。
        if forced_override or not repo.has_intra_results():
            with _timed(stage_seconds, "intra"):
                intra_results = self._run_intra(loaded_genomes)
                if not forced_override:
                    repo.save_intra_results(intra_results)
        else:
            intra_results = repo.load_intra_results()
            self._check_genome_indexes(intra_results)

        if forced_override or not repo.has_join_result():
            with _timed(stage_seconds, "join"):
                join_result = self._run_join(loaded_genomes, intra_results)
                if not forced_override:
                    repo.save_join_result(join_result)
        else:
            join_result = repo.load_join_result()

        need_ssn = forced_override or not repo.has_complete_ssn()
        need_families = forced_override or not repo.has_families()
        # collapse_map 的计算归入 ssn 阶段计时(只要 ssn/family 任一需要重跑就会计算; 只重跑 family 时它的耗时不单独记录)。
        collapse_start = time.perf_counter()
        # ssn 与 family 都复用时不补算折叠, collapse_details 为空(CLI 不重写 collapse_map.tsv)。
        collapse_details = (
            self._collapse_details(intra_results, join_result)
            if (need_ssn or need_families)
            else {}
        )
        collapse_map = self._anchor_map(collapse_details)
        collapse_seconds = time.perf_counter() - collapse_start

        if need_ssn:
            with _timed(stage_seconds, "ssn"):
                complete_ssn = self._run_ssn(
                    loaded_genomes, intra_results, join_result, collapse_map
                )
                if not forced_override:
                    repo.save_complete_ssn(complete_ssn)
            stage_seconds["ssn"] = round(stage_seconds["ssn"] + collapse_seconds, 3)
        else:
            complete_ssn = repo.load_complete_ssn()

        if need_families:
            with _timed(stage_seconds, "family"):
                families = self._run_family(
                    complete_ssn, intra_results, join_result, collapse_map
                )
                if not forced_override:
                    repo.save_families(families)
        else:
            families = repo.load_families()

        # forced_override 时所有重算阶段与新 config 同批原子提交, 中途崩溃绝不污染磁盘上的旧阶段缓存。
        if forced_override:
            repo.commit_state_batch(
                {
                    "intra_results": intra_results,
                    "join_result": join_result,
                    "complete_ssn": complete_ssn,
                    "families": families,
                    "config": asdict(self._config),
                }
            )
        else:
            repo.save_config(asdict(self._config))

        return PipelineResult(
            genomes=genomes,
            intra_results=intra_results,
            join_result=join_result,
            complete_ssn=complete_ssn,
            families=families,
            stage_seconds=stage_seconds,
            genome_stats=self._genome_stats_snapshot(),
            quality_events=self._quality_events_snapshot(),
            collapse_details=collapse_details,
        )

    def append(self, new_genome_files: List[str], force: bool = False) -> PipelineResult:
        """把 `new_genome_files` 追加到历史完整结果上。

        要求历史状态是一次完整运行的结果(由 cli.py 在调用前校验 5 个 Stage均已持久化, 本方法假定这一前提已满足)。流程:
        - 新基因组只跑 GenomeLoadStage + IntraGenomeStage;
        - 与历史 `join_result` 接续运行 GlobalJoinStage(新基因组按 Order-D
          并入历史全局库, cluster_id 从历史计数器接续);
        - SSNBuilderStage/FamilyRefineStage 对"历史+新增"合并后的完整数据
          全量重跑(不做增量优化, 保证正确性优先)。

        `force`: 若本次算法参数与历史持久化的参数不一致, 默认抛出 `ConfigMismatchError`; 传入 `force=True` 则记 warning +
        持久化审计记录后继续执行, 并强制对**全部历史基因组**用新参数重算 IntraGenomeStage、放弃增量并入优化、从头对全部基因组重跑
        GlobalJoinStage。
        """
        repo = self._repository
        # 先处理上次 append 崩溃遗留的未完成批量提交。
        repo.recover_pending_commit()
        forced_override = self._check_config_consistency(force=force, action="append")

        stage_seconds: Dict[str, Optional[float]] = {}
        self._reset_genome_stats()
        historical_genomes = repo.load_genomes()
        historical_intra = repo.load_intra_results()
        historical_join = repo.load_join_result()

        # 只有 full 模式的跨基因组补边会复用历史基因组索引作为 target; none/representative_member 模式用不到,
        # 不检查以免无谓拒绝。forced_override 时历史基因组会被重算并重建索引, 也无需检查。能走到这里说明本次模式与历史模式一致(否则上面已抛错)。放在加载新基因组之前,
        # 让缺失索引尽早、明确地失败。
        if self._config.edge_completion_mode == "full" and not forced_override:
            self._check_genome_indexes(historical_intra, action="append")

        with _timed(stage_seconds, "load"):
            load_stage = GenomeLoadStage()
            new_genomes = load_stage.run(
                new_genome_files, existing_genomes=historical_genomes
            )
            self._load_events = list(load_stage.quality_events)
        new_loaded = self._loaded_only(new_genomes)

        # intra 耗时含 --force 时对历史基因组的重算。
        intra_start = time.perf_counter()
        new_intra_results = self._run_intra(new_loaded)
        intra_seconds = time.perf_counter() - intra_start

        # 历史中 FAILED 且与本次新文件同名的条目由新条目取代(新条目有新的 genome_id, 不复用旧编号), 避免同一 source_file_name 在合并结果里出现两次;
        # 其余 FAILED 条目原样保留。
        new_source_names = {g.source_file_name for g in new_genomes.values()}
        retained_historical = {
            gid: g
            for gid, g in historical_genomes.items()
            if not (g.status == GenomeStatus.FAILED and g.source_file_name in new_source_names)
        }
        merged_genomes = {**retained_historical, **new_genomes}
        merged_loaded = self._loaded_only(merged_genomes)

        # append 场景下 `historical_intra`/`historical_join` 是用"历史参数"算出的, 若本次参数不一致且用户
        # --force 放行, 不能让历史基因组继续复用旧参数产出——必须用新参数对**全部历史基因组**重新跑 IntraGenomeStage, 并放弃"接续历史
        # join_result 增量并入"的优化路径, 改为对"历史+新增"全部基因组从头跑一次 GlobalJoinStage, 避免新旧参数在同一次产出里混搭。
        if forced_override:
            historical_loaded = self._loaded_only(historical_genomes)
            redo_start = time.perf_counter()
            historical_intra = self._run_intra(historical_loaded)
            intra_seconds += time.perf_counter() - redo_start
            merged_intra_results = {**historical_intra, **new_intra_results}
            with _timed(stage_seconds, "join"):
                join_result = self._run_join(merged_loaded, merged_intra_results)
        else:
            merged_intra_results = {**historical_intra, **new_intra_results}
            with _timed(stage_seconds, "join"):
                join_result = self._run_join(
                    new_loaded,
                    new_intra_results,
                    initial_global_lib=historical_join.global_lib,
                    initial_ssn_edges=historical_join.ssn_edges,
                    initial_cluster_counter=historical_join.cluster_counter,
                    initial_touching_map=historical_join.touching_map,
                )
            # 历史 join_result 的 touching_map 接续传入, GlobalJoinStage 会与新基因组的接触记录合并, 并把已被合并失效的历史簇 id
            # 重映射到现役簇(只处理历史条目), 避免 append 后历史基因组的"接触放宽"丢失。--force 重算分支是从头全量运行, 无需传入。
            # GlobalJoinStage 只按本次传入的基因组排出 processing_order, 这里接续历史顺序(历史基因组先处理、新基因组后处理),
            # 使保存的 processing_order 覆盖全部基因组, genome_report.tsv 的 processing_rank/families_first_seen 才完整。
            historical_order = list(historical_join.processing_order)
            historical_order_set = set(historical_order)
            join_result.processing_order = historical_order + [
                gid for gid in join_result.processing_order if gid not in historical_order_set
            ]
        stage_seconds["intra"] = round(intra_seconds, 3)

        with _timed(stage_seconds, "ssn"):
            collapse_details = self._collapse_details(merged_intra_results, join_result)
            collapse_map = self._anchor_map(collapse_details)
            complete_ssn = self._run_ssn(
                merged_loaded, merged_intra_results, join_result, collapse_map
            )
        with _timed(stage_seconds, "family"):
            families = self._run_family(
                complete_ssn, merged_intra_results, join_result, collapse_map
            )

        # 注意: `-i` 对应的 input_signature 不随 append 变化(`-i` 始终代表历史基础数据集, 只有 `-a` 每次追加的新目录才变化), 因此这里不更新
        # input_signature, 只更新实际的 Stage 产出。
        # 五个 Stage 产出与 config 并入同一次两阶段原子提交, 中途崩溃时要么整批生效、要么整批不生效(下次启动由 recover_pending_commit()
        # 前滚或清理), 不会出现 genomes 已含新基因组而 intra/join 仍是旧的混杂状态。config 同生共死。
        repo.commit_state_batch(
            {
                "genomes": merged_genomes,
                "intra_results": merged_intra_results,
                "join_result": join_result,
                "complete_ssn": complete_ssn,
                "families": families,
                "config": asdict(self._config),
            }
        )

        # append 审计轨迹——记录本次追加的原始文件/目录、实际新增的 genome_id 列表。 `skipped_genome_ids`
        # 字段预留给未来可能出现的"静默跳过重复"场景, 当前 `GenomeLoadStage._check_genome_id_conflicts` 遇到重复 genome_id
        # 会直接抛异常中止, 不存在静默跳过, 因此该字段目前恒为空。
        repo.append_audit_log(
            {
                "timestamp": datetime.now().isoformat(),
                "new_genome_files": list(new_genome_files),
                "new_genome_ids": sorted(new_genomes.keys()),
                "skipped_genome_ids": [],
            }
        )

        return PipelineResult(
            genomes=merged_genomes,
            intra_results=merged_intra_results,
            join_result=join_result,
            complete_ssn=complete_ssn,
            families=families,
            stage_seconds=stage_seconds,
            genome_stats=self._genome_stats_snapshot(),
            quality_events=self._quality_events_snapshot(),
            collapse_details=collapse_details,
        )
