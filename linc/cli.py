"""LINC 命令行入口。

CLI 不再手工串联 5 个 Stage, 而是构造 `pipeline.Pipeline` 并调用其 `run()` 一次性完成全部编排(GenomeLoadStage ->
IntraGenomeStage -> GlobalJoinStage -> SSNBuilderStage -> FamilyRefineStage); `cli.py` 只负责参数解析/校验,
以及把 `Pipeline.run()` 返回的 `PipelineResult`转换为各阶段的摘要 json/Orthogroups.txt 并打印, 不再包含任何 Stage
编排逻辑本身(便于未来非 CLI 调用方式直接复用 `Pipeline`)。CLI 接口形态本身(`linc run -i <目录> -o <输出目录>`)不受影响。

IntraGenomeStage/GlobalJoinStage 的比对后端可通过 `--aligner` 选择(二者共用
同一个 aligner 实例, 以便 GlobalJoinStage 复用 IntraGenomeStage 阶段已建好的
持久化索引, 避免重复建库):
- "mmseqs"(默认): 调用系统级 mmseqs2(需要已安装并在 PATH 中, 推荐通过 conda
  `linc` 环境提供), 使用真实序列比对结果。
- "diamond": 调用系统级 diamond(需要已安装并在 PATH 中, 推荐通过 conda `linc`
  环境提供), 使用真实序列比对结果。

MockAligner(假比对实现, 不依赖外部二进制程序)仅用于单元测试内部构造夹具, 不作为 CLI 可选项暴露(避免用户误以为默认在用真实比对, 生产环境运行必须显式使用真实比对后端)。
"""
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from typing import Callable, List, NoReturn, Optional, Tuple

import typer

from .adapters.aligners.mmseqs_adapter import MMseqsAligner, MMseqsConfig
from .adapters.aligners.diamond_adapter import DiamondAligner, DiamondConfig
from .adapters.clustering.mcl_adapter import MCLClustering, MCLConfig
from .adapters.clustering.union_find_adapter import UnionFindClustering
from .core.entities import (
    VALID_COV_MODES,
    VALID_EDGE_COMPLETION_MODES,
    VALID_EDGE_WEIGHT_MODES,
    GenomeStatus,
)
from .engine.genome_load_stage import (
    DuplicateSequenceIdError,
    GenomeIdConflictError,
    InvalidSequenceError,
    build_input_signature,
    discover_fasta_files,
)
from .adapters.storage.file_repo import FileRepository, StateCorruptedError
from .ports.aligner_port import AlignerPort
from .ports.clustering_port import ClusteringPort
from .pipeline import ConfigMismatchError, IndexMissingError, Pipeline, PipelineConfig
from .utils.data_quality_report import (
    FILE_NAME as DATA_QUALITY_REPORT_FILENAME,
    STAGE_FAMILY,
    STAGE_LOAD,
    count_issues,
    events_to_rows,
    merge_rows as merge_data_quality_rows,
    read_data_quality_report,
    write_data_quality_report,
)
from .utils.genome_perf_stats import (
    FILE_NAME as GENOME_PERF_STATS_FILENAME,
    build_genome_perf_rows,
    merge_rows as merge_genome_perf_rows,
    read_genome_perf_stats,
    write_genome_perf_stats,
)
from .utils.collapse_report import COLLAPSE_MAP_FILENAME, build_collapse_rows, write_collapse_map
from .utils.genome_report import GENOME_REPORT_FILENAME, build_genome_report, write_genome_report
from .utils.lock import PipelineLockedError, acquire_pipeline_lock
from .utils.manifest import (
    append_run_record,
    build_input_manifest,
    build_run_record,
    collect_tool_versions,
    now_iso,
)

app = typer.Typer(
    help=(
        "LINC: Linear incremental genome comparison that builds a sequence similarity "
        "network (SSN) and refines protein families via MCL."
    )
)


@app.callback()
def main() -> None:
    """LINC command-line tool."""
    pass


logger = logging.getLogger("linc")


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )


def _timeout_seconds_from_option(tool_timeout: int) -> Optional[int]:
    """`--tool-timeout` 取值转 Config.timeout_seconds: 0 表示不限时(None)。"""
    return None if tool_timeout == 0 else tool_timeout


def _build_clustering(output_dir: str, tool_timeout: int = 3600) -> ClusteringPort:
    """构造 MCLClustering 实例, 独立成函数以便测试通过 monkeypatch 注入假的聚类实现(与 `_build_aligner` 同样的理由: MCLClustering
    要求本机已安装系统级 `mcl`, 单测环境不应该强依赖该外部二进制)。 `tool_timeout` 为单次外部调用的超时秒数, 0 表示不限时。
    """
    mcl_work_dir = os.path.join(output_dir, "linc_work", "mcl")
    return MCLClustering(
        MCLConfig(
            work_dir=mcl_work_dir,
            timeout_seconds=_timeout_seconds_from_option(tool_timeout),
        )
    )


def _build_aligner(
    aligner_backend: str,
    threads: int,
    output_dir: str,
    evalue: float,
    tool_timeout: int = 3600,
) -> Optional[AlignerPort]:
    """根据 --aligner 取值构造真实比对后端实例。

    独立成函数以便测试通过 monkeypatch 注入 MockAligner(MockAligner 仅供单测内部构造夹具使用, 不作为 CLI 可选项暴露, test_cli.py
    对这类集成测试改为 monkeypatch 本函数, 而不是新增隐藏的 CLI 后门参数)。取值非法时返回 None, 由调用方负责报错退出。
    """
    timeout_seconds = _timeout_seconds_from_option(tool_timeout)
    if aligner_backend == "mmseqs":
        work_dir = os.path.join(output_dir, "linc_work", "mmseqs_db")
        return MMseqsAligner(MMseqsConfig(
            threads=threads, work_dir=work_dir, evalue=evalue,
            timeout_seconds=timeout_seconds,
        ))
    if aligner_backend == "diamond":
        work_dir = os.path.join(output_dir, "linc_work", "diamond_db")
        return DiamondAligner(DiamondConfig(
            threads=threads, work_dir=work_dir, evalue=evalue,
            timeout_seconds=timeout_seconds,
        ))
    return None


def _exit_with_error(message: str) -> NoReturn:
    """向 stderr 打印红色错误信息并以退出码 1 退出。"""
    typer.secho(message, fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


def _validate_cutoff_range(option_name: str, value: float) -> None:
    """校验阈值类参数落在 [0, 1] 区间内, 否则直接退出并提示。"""
    if not 0.0 <= value <= 1.0:
        _exit_with_error(f"{option_name} must be within [0, 1], got: {value}")


def _build_load_summary(genomes: dict) -> dict:
    loaded = [g for g in genomes.values() if g.status == GenomeStatus.LOADED]
    failed = [g for g in genomes.values() if g.status == GenomeStatus.FAILED]
    return {
        "total_genomes": len(genomes),
        "loaded_count": len(loaded),
        "failed_count": len(failed),
        "failed_genome_ids": [g.genome_id for g in failed],
        "genomes": {
            genome_id: {
                "status": genome.status.value if genome.status else None,
                "gene_count": len(genome.genes),
                "file_path": genome.file_path,
                # genome_id 为内部短编号, 此处附带原始文件名, 便于用户把 genome_id 对照回原始输入。
                "source_file_name": genome.source_file_name,
            }
            for genome_id, genome in genomes.items()
        },
    }


def _build_join_summary(result) -> dict:
    return {
        "processing_order": result.processing_order,
        "n_clusters_final": result.n_clusters_final,
        "n_representatives_final": result.n_representatives_final,
        "n_ssn_edges": len(result.ssn_edges),
        "clusters": [
            {
                "cluster_id": cluster.cluster_id,
                "n_representatives": len(cluster.representative_ids),
                "n_members": len(cluster.member_ids),
            }
            for cluster in result.global_lib.clusters
            if cluster.active
        ],
    }


def _build_ssn_summary(complete_ssn) -> dict:
    return {
        "edge_completion_mode": complete_ssn.edge_completion_mode,
        "n_edges": len(complete_ssn.edges),
    }


def _build_family_summary(
    families,
    inflation: float,
    edge_weight_mode: str,
    mcl_min_component_size: int = 5,
) -> dict:
    return {
        "inflation": inflation,
        "mcl_min_component_size": mcl_min_component_size,
        "edge_weight_mode": edge_weight_mode,
        "n_families": len(families),
        "families": [
            {
                "family_id": family.family_id,
                "component_id": family.component_id,
                "size": family.size,
                "edge_density": round(family.edge_density, 4),
            }
            for family in families
        ],
    }


def _build_gene_id_to_original(genomes: dict) -> dict:
    """构建 gene_id -> 原始序列 ID 的映射, 用于将 Orthogroups.txt 中的内部
    gene_id("{genome_id}|{local_id}")回填为用户可识别的原始 ID (原始 ID 不再因内部重编码而丢失)。

    original_header 的全局唯一性(基因组内与跨基因组)已由 GenomeLoadStage 在加载阶段强制校验(重复即中断, 取代此前的 "#N"消歧), 因此这里直接取
    original_header, 与 gene_genome.tsv、linc pan的口径天然一致。若 original_header 缺失(旧版 state 或解析异常), 回退使用内部
    gene_id 本身, 避免丢失成员。
    """
    mapping: dict = {}
    for genome in genomes.values():
        for gene in genome.genes:
            mapping[gene.gene_id] = gene.original_header or gene.gene_id
    return mapping


def _write_orthogroups_txt(families, gene_id_to_original: dict, path: str) -> None:
    """输出 Orthogroups.txt(一行一个 ortholog group), 格式与 OrthoFinder 一致: `OG0000000: gene_1 gene_2 ...`。

    OG 编号后跟英文冒号加一个空格, 之后是该家族全部成员的原始序列 ID(不再是 LINC 内部重编码后的 gene_id),
    成员之间用单个空格分隔, 按字典序排列。
    """
    with open(path, "w", encoding="utf-8") as fh:
        for family in families:
            members = [
                gene_id_to_original.get(gene_id, gene_id)
                for gene_id in sorted(family.member_genes)
            ]
            fh.write(f"{family.family_id}: {' '.join(members)}\n")


def _write_gene_genome_tsv(genomes: dict, path: str) -> None:
    """输出 gene_genome.tsv: 每行为"原始序列ID\t基因组名"(基因组名取
    Genome.source_file_name), 便于用户把任意序列对照回其所属的原始
    基因组文件, 不依赖内部 gene_id/genome_id 编码。
    """
    with open(path, "w", encoding="utf-8") as fh:
        for genome in genomes.values():
            for gene in genome.genes:
                header = gene.original_header or gene.gene_id
                fh.write(f"{header}\t{genome.source_file_name}\n")


def _build_intra_summary(intra_results: dict) -> dict:
    total_genes = sum(r.n_genes for r in intra_results.values())
    total_representatives = sum(r.n_representatives for r in intra_results.values())
    compression_ratio = (
        total_representatives / total_genes if total_genes > 0 else 0.0
    )
    return {
        "total_genes": total_genes,
        "total_representatives": total_representatives,
        "compression_ratio": round(compression_ratio, 4),
        "genomes": {
            genome_id: {
                "n_genes": r.n_genes,
                "n_clusters": r.n_clusters,
                "n_representatives": r.n_representatives,
                "n_orphans": len(r.orphan_genes),
                "compression_ratio": round(
                    r.n_representatives / r.n_genes, 4
                ) if r.n_genes > 0 else 0.0,
            }
            for genome_id, r in intra_results.items()
        },
    }


def _detect_existing_state(repository: FileRepository) -> List[str]:
    """返回 `-o` 下已存在的历史状态项名称(空列表表示全新目录)。

    判定标准: 有 `input_signature`, 或任一 Stage 产出(genomes/intra_results/join_result/complete_ssn/families)
    。 input_signature 文件损坏时同样视为"已有历史状态"(损坏文件本身就是历史遗留)。
    """
    found: List[str] = []
    try:
        if repository.load_input_signature() is not None:
            found.append("input_signature")
    except StateCorruptedError:
        found.append("input_signature (corrupted)")
    for name, has in (
        ("genomes", repository.has_genomes()),
        ("intra_results", repository.has_intra_results()),
        ("join_result", repository.has_join_result()),
        ("complete_ssn", repository.has_complete_ssn()),
        ("families", repository.has_families()),
    ):
        if has:
            found.append(name)
    return found


def _validate_run_options(
    *,
    input_dir: str,
    cutoff_i: float,
    cutoff_ii: float,
    cutoff_c: float,
    cov_mode: int,
    max_per_cluster: int,
    threads: int,
    tool_timeout: int,
    evalue: float,
    touch_evalue: Optional[float],
    family_mode: str,
    edge_completion_mode: str,
    mega_cluster_warning_threshold: Optional[int],
    inflation: float,
    mcl_min_component_size: int,
    edge_weight_mode: str,
    edge_weight_alpha: float,
    aligner_backend: str,
    resume: bool,
    append_dir: Optional[str],
) -> None:
    """校验 `run` 的全部命令行参数, 任一不合法就红字报错并以退出码 1 退出。

    只做不依赖外部状态的检查(以及 `-i`/`-a` 目录是否存在), 不碰锁和输出目录; 校验顺序
    与报错文案保持稳定。`--touch-evalue` 不严于 `--evalue` 只给黄色 warning, 不中断。
    """
    if not os.path.isdir(input_dir):
        _exit_with_error(f"Input directory does not exist: {input_dir}")

    _validate_cutoff_range("--cutoff-i", cutoff_i)
    _validate_cutoff_range("--cutoff-ii", cutoff_ii)
    _validate_cutoff_range("--cutoff-c", cutoff_c)
    if cutoff_i > cutoff_ii:
        _exit_with_error(
            f"--cutoff-i must not exceed --cutoff-ii (got cutoff_i={cutoff_i}, "
            f"cutoff_ii={cutoff_ii}): cutoff_ii is the higher-confidence threshold, "
            "and cutoff_i > cutoff_ii would produce semantically inconsistent results."
        )
    if cov_mode not in VALID_COV_MODES:
        _exit_with_error(
            f"Invalid --cov-mode: {cov_mode} (choose from: {', '.join(str(m) for m in VALID_COV_MODES)})"
        )
    if max_per_cluster < 1:
        _exit_with_error(f"--max-per-cluster must be >= 1, got: {max_per_cluster}")
    if threads < 0:
        _exit_with_error(f"--threads must be >= 0, got: {threads}")
    if tool_timeout < 0:
        _exit_with_error(f"--tool-timeout must be >= 0 (0 means no limit), got: {tool_timeout}")
    if evalue <= 0:
        _exit_with_error(f"--evalue must be > 0, got: {evalue}")
    if touch_evalue is not None and touch_evalue <= 0:
        _exit_with_error(
            f"--touch-evalue must be > 0 (or omitted for the most relaxed setting), got: {touch_evalue}"
        )
    if touch_evalue is not None and touch_evalue >= evalue:
        typer.secho(
            f"Warning: --touch-evalue ({touch_evalue}) >= --evalue ({evalue}); "
            "the touching criterion is not stricter than the search stage, so this option has no tightening effect.",
            fg=typer.colors.YELLOW, err=True,
        )
    if family_mode not in ("full_graph", "collapsed"):
        _exit_with_error(f"Invalid --family-mode: {family_mode} (choose from: full_graph, collapsed)")
    if edge_completion_mode not in VALID_EDGE_COMPLETION_MODES:
        _exit_with_error(
            f"Invalid --edge-completion-mode: {edge_completion_mode} "
            f"(choose from: {', '.join(VALID_EDGE_COMPLETION_MODES)})"
        )
    if mega_cluster_warning_threshold is not None and mega_cluster_warning_threshold < 1:
        _exit_with_error(
            f"--mega-cluster-warning-threshold must be >= 1, got: {mega_cluster_warning_threshold}"
        )
    if inflation <= 0:
        _exit_with_error(f"--inflation must be > 0, got: {inflation}")
    if mcl_min_component_size < 1:
        _exit_with_error(f"--mcl-min-component-size must be >= 1, got: {mcl_min_component_size}")
    if edge_weight_mode not in VALID_EDGE_WEIGHT_MODES:
        _exit_with_error(
            f"Invalid --edge-weight-mode: {edge_weight_mode} "
            f"(choose from: {', '.join(VALID_EDGE_WEIGHT_MODES)})"
        )
    _validate_cutoff_range("--edge-weight-alpha", edge_weight_alpha)
    if aligner_backend not in ("mmseqs", "diamond"):
        _exit_with_error(f"Unknown --aligner value: {aligner_backend} (choose from: mmseqs | diamond)")
    if resume and append_dir is not None:
        _exit_with_error(
            "--resume cannot be combined with -a/--append: --resume continues an "
            "interrupted run (no new data), while -a appends new genomes to a "
            "completed run; the two are mutually exclusive."
        )
    if append_dir is not None and not os.path.isdir(append_dir):
        _exit_with_error(f"Directory given to -a/--append does not exist: {append_dir}")


def _write_json(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)


def _write_run_manifest(
    *,
    output_dir: str,
    mode: str,
    started_at: str,
    started_perf: float,
    result,
    summaries: dict,
    aligner_backend: str,
    config: dict,
    runtime_options: dict,
    input_dir: str,
    genome_files: List[str],
    append_dir: Optional[str],
    append_files: List[str],
) -> Optional[str]:
    """把本次成功运行追加写入 `<output_dir>/run_manifest.json`, 返回文件路径。

    manifest 只是运行元数据, 任何失败(取版本、读 FASTA 算 sha256、写文件)都只打 warning 并返回 None,
    不让已经成功的运行失败。全新 `run` 从空记录重新开始, `--resume`/`-a` 追加一条。
    """
    try:
        inputs = {
            "input_dir": os.path.abspath(input_dir),
            "files": build_input_manifest(genome_files),
        }
        if append_dir is not None:
            inputs["append_dir"] = os.path.abspath(append_dir)
            inputs["append_files"] = build_input_manifest(append_files)
        load_summary = summaries["load"]
        intra_summary = summaries["intra"]
        results = {
            "genomes_loaded": load_summary["loaded_count"],
            "genomes_failed": load_summary["failed_count"],
            "total_genes": intra_summary["total_genes"],
            "total_representatives": intra_summary["total_representatives"],
            "compression_ratio": intra_summary["compression_ratio"],
            "n_clusters": summaries["join"]["n_clusters_final"],
            "n_ssn_edges": summaries["ssn"]["n_edges"],
            "edge_completion_mode": summaries["ssn"]["edge_completion_mode"],
            "n_families": summaries["family"]["n_families"],
        }
        record = build_run_record(
            mode=mode,
            started_at=started_at,
            finished_at=now_iso(),
            wall_seconds=time.perf_counter() - started_perf,
            tools=collect_tool_versions(aligner_backend),
            config=config,
            runtime_options=runtime_options,
            inputs=inputs,
            stage_seconds=result.stage_seconds,
            results=results,
        )
        return append_run_record(output_dir, record, fresh=(mode == "run"))
    except Exception as exc:
        logger.warning("Could not write the run manifest (%s); the run itself is unaffected", exc)
        return None


def _write_genome_report(result, output_dir: str) -> Optional[str]:
    """写出 `<output_dir>/genome_report.tsv`(每个基因组一行), 返回文件路径。

    报告只是结果概览, 任何失败都只打 warning 并返回 None, 不让已经成功的运行失败。
    """
    try:
        rows = build_genome_report(
            result.genomes,
            result.intra_results,
            result.families,
            result.join_result.processing_order,
        )
        return write_genome_report(rows, os.path.join(output_dir, GENOME_REPORT_FILENAME))
    except Exception as exc:
        logger.warning("Could not write the genome report (%s); the run itself is unaffected", exc)
        return None


def _write_collapse_map(result, output_dir: str) -> Optional[str]:
    """写出 `<output_dir>/collapse_map.tsv`(每个被折叠基因一行), 返回文件路径。

    只在本次运行实际算出了折叠细节(family_mode=collapsed 且映射非空)时写出: full_graph 模式不生成;
    `resume` 在 ssn 与 family 都复用而未补算折叠时也不写, 保留已有文件不动。`append` 和重跑过 ssn/family 的
    `resume` 按当前完整结果整体重写, 不与旧文件合并。任何失败都只打 warning 并返回 None, 不让已经成功的运行失败。
    """
    if not result.collapse_details:
        return None
    try:
        rows = build_collapse_rows(result.collapse_details, result.genomes, result.families)
        return write_collapse_map(rows, os.path.join(output_dir, COLLAPSE_MAP_FILENAME))
    except Exception as exc:
        logger.warning("Could not write the collapse map (%s); the run itself is unaffected", exc)
        return None


def _write_genome_perf_stats(result, output_dir: str, mode: str) -> Optional[str]:
    """写出/更新 `<output_dir>/genome_perf_stats.tsv`(逐基因组的耗时与比对统计), 返回文件路径。

    统计不持久化到 state, 这个文件本身就是累积记录: 全新 `run`(mode == "run")丢弃旧文件; `resume`/`append` 读取旧文件并与本次行合并
    (只更新本次实际重跑的阶段/基因组的列, 其余保留旧值)。任何失败都只打 warning 并返回 None, 不让已经成功的运行失败。
    """
    try:
        path = os.path.join(output_dir, GENOME_PERF_STATS_FILENAME)
        new_rows = build_genome_perf_rows(
            result.genomes, result.genome_stats, result.join_result.processing_order
        )
        old_rows = {} if mode == "run" else read_genome_perf_stats(path)
        return write_genome_perf_stats(path, merge_genome_perf_rows(old_rows, new_rows))
    except Exception as exc:
        logger.warning(
            "Could not write the per-genome performance stats (%s); the run itself is unaffected", exc
        )
        return None


def _write_data_quality_report(result, output_dir: str, mode: str) -> Optional[Tuple[str, int]]:
    """写出/更新 `<output_dir>/data_quality_report.tsv`(长表, 一行一个事件), 返回 (文件路径, issue 数)。

    事件不持久化到 state, 这个文件本身就是累积记录:
    - 全新 `run`: 丢弃旧文件, 只用本次事件;
    - `resume`: 读取旧文件, 只替换本次实际重跑阶段(load/family)的行, 被复用阶段的行保留;
    - `append`: 保留历史 load 行并追加新基因组的 load 行, family 行整体替换。
    issue 数不含纯信息类别(如因分量太小而跳过 MCL 的计数)。任何失败都只打 warning 并返回 None, 不让已经成功的运行失败。
    """
    try:
        path = os.path.join(output_dir, DATA_QUALITY_REPORT_FILENAME)
        new_rows = events_to_rows(result.quality_events, result.genomes)
        if mode == "run":
            rows = new_rows
        else:
            if mode == "append":
                replace_stages = {STAGE_FAMILY}
            else:
                replace_stages = {
                    stage for stage in (STAGE_LOAD, STAGE_FAMILY)
                    if result.stage_seconds.get(stage) is not None
                }
            rows = merge_data_quality_rows(read_data_quality_report(path), new_rows, replace_stages)
        return write_data_quality_report(path, rows), count_issues(rows)
    except Exception as exc:
        logger.warning(
            "Could not write the data quality report (%s); the run itself is unaffected", exc
        )
        return None


def _write_outputs_and_print_summary(
    result,
    *,
    output_dir: str,
    inflation: float,
    edge_weight_mode: str,
    mcl_min_component_size: int,
    edge_completion_mode: str,
    manifest_callback: Optional[Callable[[dict], Optional[str]]] = None,
    run_mode: str = "run",
) -> None:
    """写出五个 `*_summary.json`、`Orthogroups.txt`、`gene_genome.tsv`, 再打印末尾汇总块。

    `result` 是 `Pipeline.run/resume/append` 返回的 `PipelineResult`。各 Stage 的 summary
    仍照常落盘, 屏幕上只打印一个汇总块(基因组/代表/簇与边/家族/输出位置)。

    `manifest_callback` 非空时, 在全部输出写完后以五个 summary 字典(键 load/intra/join/ssn/family)调用,
    返回 manifest 路径(失败返回 None); 该路径会列入末尾 `Outputs:` 行。

    `run_mode`(run/resume/append)决定 `genome_perf_stats.tsv` 和 `data_quality_report.tsv` 是重新开始还是与旧文件合并。
    """
    os.makedirs(output_dir, exist_ok=True)

    summary = _build_load_summary(result.genomes)
    _write_json(os.path.join(output_dir, "load_summary.json"), summary)

    intra_summary = _build_intra_summary(result.intra_results)
    _write_json(os.path.join(output_dir, "intra_summary.json"), intra_summary)

    join_summary = _build_join_summary(result.join_result)
    _write_json(os.path.join(output_dir, "join_summary.json"), join_summary)

    ssn_summary = _build_ssn_summary(result.complete_ssn)
    _write_json(os.path.join(output_dir, "ssn_summary.json"), ssn_summary)

    family_summary = _build_family_summary(
        result.families, inflation, edge_weight_mode, mcl_min_component_size,
    )
    _write_json(os.path.join(output_dir, "family_summary.json"), family_summary)

    orthogroups_path = os.path.join(output_dir, "Orthogroups.txt")
    gene_id_to_original = _build_gene_id_to_original(result.genomes)
    _write_orthogroups_txt(result.families, gene_id_to_original, orthogroups_path)

    gene_genome_path = os.path.join(output_dir, "gene_genome.tsv")
    _write_gene_genome_tsv(result.genomes, gene_genome_path)

    genome_report_path = _write_genome_report(result, output_dir)
    genome_perf_stats_path = _write_genome_perf_stats(result, output_dir, run_mode)
    data_quality = _write_data_quality_report(result, output_dir, run_mode)
    collapse_map_path = _write_collapse_map(result, output_dir)

    manifest_path: Optional[str] = None
    if manifest_callback is not None:
        manifest_path = manifest_callback(
            {
                "load": summary,
                "intra": intra_summary,
                "join": join_summary,
                "ssn": ssn_summary,
                "family": family_summary,
            }
        )

    # Final summary block (the per-stage *_summary.json files are still written).
    typer.echo("")
    typer.echo(
        f"Genomes: {summary['loaded_count']} loaded, {summary['failed_count']} failed"
    )
    if summary["failed_count"]:
        typer.secho(
            f"Failed genomes: {', '.join(summary['failed_genome_ids'])}",
            fg=typer.colors.YELLOW,
        )
    typer.echo(
        f"Representatives: {intra_summary['total_genes']} genes -> "
        f"{intra_summary['total_representatives']} "
        f"({intra_summary['compression_ratio']:.1%})"
    )
    typer.echo(
        f"Clusters: {join_summary['n_clusters_final']}, "
        f"SSN edges: {ssn_summary['n_edges']} "
        f"(edge completion: {edge_completion_mode})"
    )
    typer.echo(f"Families: {family_summary['n_families']} orthogroups")
    if data_quality is not None and data_quality[1] > 0:
        typer.echo(
            f"Data quality: {data_quality[1]} issue(s) recorded "
            f"(see {DATA_QUALITY_REPORT_FILENAME})"
        )
    outputs = [orthogroups_path, gene_genome_path]
    if genome_report_path is not None:
        outputs.append(genome_report_path)
    if genome_perf_stats_path is not None:
        outputs.append(genome_perf_stats_path)
    if data_quality is not None:
        outputs.append(data_quality[0])
    if collapse_map_path is not None:
        outputs.append(collapse_map_path)
    outputs.append(os.path.join(output_dir, "*_summary.json"))
    if manifest_path is not None:
        outputs.append(manifest_path)
    typer.echo(f"Outputs: {', '.join(outputs)}")


@app.command()
def run(
    input_dir: str = typer.Option(
        ..., "-i", "--input-dir",
        help="Directory of input genome FASTA files (*.fasta/*.fa/*.faa). "
             "Must match the original input set (by file name) on --resume/--append.",
    ),
    output_dir: str = typer.Option(
        "output", "-o", "--output-dir", help="Output directory for result and summary files."
    ),
    append_dir: Optional[str] = typer.Option(
        None, "-a", "--append",
        help="Append mode: directory of one new batch of genome FASTA files to add to "
             "the existing results in -o. Each invocation appends exactly one batch; to "
             "add more batches, run the command again with another -a directory and the "
             "same -o (chained append). Results in -o already include all previously "
             "appended batches, so -i must always point to the original base dataset, "
             "not to the merged set. Mutually exclusive with --resume.",
    ),
    resume: bool = typer.Option(
        False, "--resume",
        help="Resume an interrupted run from -o, continuing from the last "
             "completed stage. Mutually exclusive with --append.",
    ),
    cutoff_i: float = typer.Option(
        0.5, "--cutoff-i", help="Cutoff-I: inclusion threshold for clustering."
    ),
    cutoff_ii: float = typer.Option(
        0.8, "--cutoff-ii", help="Cutoff-II: high-confidence threshold for representative selection."
    ),
    cutoff_c: float = typer.Option(
        0.5, "--cutoff-c", help="Cutoff-C: coverage threshold used together with --cutoff-i/--cutoff-ii "
             "for clustering and representative decisions. Set to 0.0 to disable coverage filtering."
    ),
    cov_mode: int = typer.Option(
        0, "--cov-mode",
        help="Coverage mode (as in mmseqs2 --cov-mode): "
             "0=min of query/subject coverage (default), 1=subject only, 2=query only. "
             "This only applies to the inclusion criterion (whether a hit forms an edge). "
             "The coverage stored on SSN edges, MCL edge weights, high-confidence decisions "
             "and collapse filtering always use min(query, subject) coverage, so with modes 1/2 "
             "they are stricter than the inclusion criterion.",
    ),
    max_per_cluster: int = typer.Option(
        5, "--max-per-cluster", help="Maximum number of representatives per local cluster."
    ),
    aligner_backend: str = typer.Option(
        "mmseqs", "--aligner",
        help="Alignment backend: mmseqs (default, requires mmseqs2 installed) "
             "or diamond (requires diamond installed).",
    ),
    threads: int = typer.Option(
        0, "--threads",
        help="Number of threads for mmseqs/diamond. 0 lets the tool use its own default "
             "(all cores).",
    ),
    evalue: float = typer.Option(
        1e-5, "--evalue",
        help="E-value threshold for the search stage (mmseqs/diamond): only hits with "
             "e-value <= this value are returned by the aligner. Higher values are more "
             "permissive (more divergent homologs, slower); lower values are stricter "
             "(faster, fewer hits). This is a semantic parameter and affects results.",
    ),
    tool_timeout: int = typer.Option(
        3600, "--tool-timeout",
        help="Time limit in seconds for EACH external tool call (mmseqs/diamond/mcl), not for "
             "the whole run. 0 disables the limit. Raise it if a single large alignment or "
             "MCL step legitimately takes longer than an hour. Pure runtime protection: it "
             "does not affect results and may differ between runs (e.g. raise it on --resume "
             "after a timeout).",
    ),
    edge_completion_mode: str = typer.Option(
        "representative_member", "--edge-completion-mode",
        help="SSN edge completion strategy: none (representative-representative edges only), "
             "representative_member (default, adds representative-member edges at no extra "
             "alignment cost), or full (adds all member-member edges within a cluster; "
             "cross-genome pairs require new alignments and can be slow for large clusters).",
    ),
    family_mode: str = typer.Option(
        "collapsed", "--family-mode",
        help="Family clustering mode: collapsed (default, members with identity >= cutoff-ii "
             "attached to a representative are folded away, MCL runs on the representative "
             "graph only, then members are expanded back into their anchor's family; much "
             "smaller MCL input on large redundant datasets) or full_graph (MCL on the full SSN).",
    ),
    touch_evalue: Optional[float] = typer.Option(
        None, "--touch-evalue",
        help="E-value threshold for the 'touching' criterion used by --edge-completion-mode "
             "full: a global cluster whose representative hits a genome below this e-value is "
             "marked as 'touching' that genome, so its members get cross-compared even if the "
             "hit is too weak to merge. None (default) treats every search hit as touching "
             "(maximally relaxed); set a smaller value (e.g. 1e-10) to tighten it and reduce "
             "full-stage cost.",
    ),
    mega_cluster_warning_threshold: Optional[int] = typer.Option(
        None, "--mega-cluster-warning-threshold",
        help="With --edge-completion-mode full, log a warning when a cluster's number of "
             "cross-genome pairs exceeds this threshold. Unset by default (no warning).",
    ),
    inflation: float = typer.Option(
        1.5, "--inflation",
        help="MCL inflation parameter controlling sub-family granularity: lower values yield "
             "coarser clusters, higher values yield finer ones. Requires mcl to be installed.",
    ),
    mcl_min_component_size: int = typer.Option(
        5, "--mcl-min-component-size",
        help="Connected components with fewer genes than this value skip MCL refinement and "
             "are output directly as a single family; only components with size >= this "
             "value are refined by MCL. Size is counted in representative genes: with "
             "--family-mode collapsed, genes collapsed into an anchor are not counted "
             "(they are attached to their anchor's family in the final output). "
             "Must be >= 1 (1 means no component is skipped; 2 reproduces the old "
             "behaviour where only singletons skip MCL).",
    ),
    edge_weight_mode: str = typer.Option(
        "identity_x_coverage", "--edge-weight-mode",
        help="Edge weight used by MCL: identity | coverage | "
             "identity_x_coverage (default, identity*coverage) | "
             "identity_coverage_weighted (alpha*identity + (1-alpha)*coverage, "
             "see --edge-weight-alpha) | bitscore (raw, unnormalized).",
    ),
    edge_weight_alpha: float = typer.Option(
        0.5, "--edge-weight-alpha",
        help="Weight of identity when --edge-weight-mode identity_coverage_weighted is used "
             "(coverage weight is 1-alpha); range [0, 1].",
    ),
    keep_intermediate: bool = typer.Option(
        False, "--keep-intermediate",
        help="Keep intermediate alignment/clustering files instead of deleting them after use. "
             "Index and state files are always kept regardless of this flag.",
    ),
    dump_raw_hits: Optional[str] = typer.Option(
        None, "--dump-raw-hits",
        help="Debug-only: dump all raw alignment hits (before the identity/coverage cutoff) "
             "from the join and full-completion stages into this directory, as TSV files "
             "raw_join_hits.tsv and raw_full_hits.tsv. Does not change any clustering logic.",
    ),
    force: bool = typer.Option(
        False, "--force",
        help="With --resume/--append, continue (with a warning) even if algorithm parameters "
             "differ from the historical run, instead of raising an error.",
    ),
    verbose: bool = typer.Option(False, "--verbose", help="Enable DEBUG-level logging."),
) -> None:
    """Run the LINC pipeline.

    Stages: GenomeLoadStage -> IntraGenomeStage -> GlobalJoinStage -> SSNBuilderStage
    -> FamilyRefineStage.
    """
    _setup_logging(verbose)

    _validate_run_options(
        input_dir=input_dir,
        cutoff_i=cutoff_i,
        cutoff_ii=cutoff_ii,
        cutoff_c=cutoff_c,
        cov_mode=cov_mode,
        max_per_cluster=max_per_cluster,
        threads=threads,
        tool_timeout=tool_timeout,
        evalue=evalue,
        touch_evalue=touch_evalue,
        family_mode=family_mode,
        edge_completion_mode=edge_completion_mode,
        mega_cluster_warning_threshold=mega_cluster_warning_threshold,
        inflation=inflation,
        mcl_min_component_size=mcl_min_component_size,
        edge_weight_mode=edge_weight_mode,
        edge_weight_alpha=edge_weight_alpha,
        aligner_backend=aligner_backend,
        resume=resume,
        append_dir=append_dir,
    )

    genome_files = discover_fasta_files(input_dir)
    if not genome_files:
        # 空输入目录此前只打 warning后继续执行整个 pipeline, 最终产出空的 Orthogroups.txt, 容易让用户误以为流程正常完成; 改为直接报错退出。
        _exit_with_error(f"No FASTA files (*.fasta/*.fa/*.faa) found in the input directory: {input_dir}")

    # 并发跑同一 -o 目录会互相破坏中间文件/state(search()里的rmtree+重建、FileRepository._save()的.tmp+os.replace均无并发保护)。
    # 在触及 output_dir 下任何文件(包括_build_aligner/_build_clustering 创建的索引工作目录)之前, 先以非阻塞方式获取该目录的独占锁;
    # 若已被另一进程占用, 立即报错退出, 不排队等待(互斥场景而非排队场景)。整个 pipeline 执行过程持有该锁直到命令结束(正常/异常退出都在 finally 里释放)。
    try:
        lock_cm = acquire_pipeline_lock(output_dir)
        lock_cm.__enter__()
    except PipelineLockedError as exc:
        _exit_with_error(str(exc))

    try:
        try:
            aligner = _build_aligner(
                aligner_backend, threads, output_dir, evalue, tool_timeout=tool_timeout
            )
        except RuntimeError as exc:
            # 缺失外部二进制(如 mmseqs/ diamond 未安装)时, 构造函数会抛出 RuntimeError, 这里统一兜底为干净的报错退出, 而不是让用户看到未捕获的
            # Python traceback。
            _exit_with_error(str(exc))
        if aligner is None:
            _exit_with_error(f"Unknown --aligner value: {aligner_backend} (choose from: mmseqs | diamond)")
        logger.debug("Aligner backend: %s", aligner_backend)

        state_dir = os.path.join(output_dir, "linc_work", "state")
        repository = FileRepository(state_dir)

        # 先处理上次 --append 崩溃遗留的未完成批量提交(前滚或清理), 否则下面的 has_*()/签名检查会看到半成品状态。
        try:
            if repository.recover_pending_commit():
                logger.warning("Recovered an unfinished state commit from a previous run; state is consistent again")
        except StateCorruptedError as exc:
            _exit_with_error(str(exc))

        # -o 下已有历史状态、又不带--resume/-a 时拒绝运行。否则会逐 Stage 覆盖旧产出, 并复用 linc_work 下旧批次的比对索引;
        # 中途崩溃还会留下新旧混杂的状态。--force 语义不变(仅在 --resume/-a 时生效), 想从头重跑请清理 -o 或换新目录。
        if not resume and append_dir is None:
            existing_state = _detect_existing_state(repository)
            if existing_state:
                _exit_with_error(
                    f"Existing run state found under -o {output_dir} (linc_work/state: "
                    f"{', '.join(existing_state)}), but neither --resume nor -a/--append was given. "
                    "Aborted to avoid overwriting old results or reusing alignment indexes from an "
                    "earlier batch. Choose one: (1) add --resume to continue the previous run; "
                    "(2) add -a/--append to append new genomes; "
                    "(3) clean that -o directory or use a new output directory and run again."
                )

        if resume or append_dir is not None:
            try:
                historical_signature = repository.load_input_signature()
            except StateCorruptedError as exc:
                _exit_with_error(str(exc))
            if historical_signature is None:
                _exit_with_error(
                    f"No previous run record found under -o {output_dir} (linc_work/state); "
                    "--resume/-a requires an earlier `linc run` in that directory."
                )
            # 兼容旧版签名格式(纯 basename 字符串列表): 旧格式只能做 basename级别比对(无法感知内容是否被替换), 新格式为 (basename, size,
            # mtime)三元组列表, 能进一步拦住"同名但内容已变"的误用场景(采用 大小+mtime 而非完整内容
            # MD5 的折中方案)。
            is_legacy_format = bool(historical_signature) and isinstance(historical_signature[0], str)
            if is_legacy_format:
                current_signature = sorted(os.path.basename(f) for f in genome_files)
                logger.warning(
                    "Historical input_signature uses the legacy format (basename only); the check "
                    "falls back to comparing file names and cannot detect replaced file content. "
                    "Consider a fresh full run to upgrade the signature format."
                )
            else:
                current_signature = build_input_signature(genome_files)
            if current_signature != historical_signature:
                _exit_with_error(
                    f"The genome file set found under -i {input_dir} does not match the recorded "
                    "history (--resume/-a requires -i to always point to the same original base "
                    f"dataset): history={historical_signature}, current={current_signature}"
                )

        if append_dir is not None:
            missing_stages = [
                name for name, has in (
                    ("genomes", repository.has_genomes()),
                    ("intra_results", repository.has_intra_results()),
                    ("join_result", repository.has_join_result()),
                    ("complete_ssn", repository.has_complete_ssn()),
                    ("families", repository.has_families()),
                ) if not has
            ]
            if missing_stages:
                _exit_with_error(
                    f"-a/--append requires -o {output_dir} to hold a completed run, "
                    f"but these stages have no stored output: {', '.join(missing_stages)}; "
                    "finish the previous run with --resume first, then run --append."
                )

        try:
            clustering_for_mcl = _build_clustering(output_dir, tool_timeout=tool_timeout)
        except RuntimeError as exc:
            # 缺失外部二进制(如 mcl 未安装)时, 构造函数会抛出 RuntimeError, 这里统一兜底为干净的报错退出, 而不是让用户看到未捕获的 Python
            # traceback。
            _exit_with_error(str(exc))

        pipeline_config = PipelineConfig(
            cutoff_i=cutoff_i,
            cutoff_ii=cutoff_ii,
            cutoff_c=cutoff_c,
            cov_mode=cov_mode,
            max_per_cluster=max_per_cluster,
            edge_completion_mode=edge_completion_mode,
            mega_cluster_warning_threshold=mega_cluster_warning_threshold,
            inflation=inflation,
            mcl_min_component_size=mcl_min_component_size,
            edge_weight_mode=edge_weight_mode,
            edge_weight_alpha=edge_weight_alpha,
            keep_intermediate=keep_intermediate,
            threads=threads,
            dump_raw_hits=dump_raw_hits,
            touch_evalue=touch_evalue,
            search_evalue=evalue,
            family_mode=family_mode,
        )
        pipeline = Pipeline(
            aligner=aligner,
            clustering_for_intra=UnionFindClustering(),
            clustering_for_mcl=clustering_for_mcl,
            repository=repository,
            config=pipeline_config,
        )

        run_mode = "append" if append_dir is not None else ("resume" if resume else "run")
        new_genome_files: List[str] = []
        started_at = now_iso()
        started_perf = time.perf_counter()
        try:
            if append_dir is not None:
                new_genome_files = discover_fasta_files(append_dir)
                if not new_genome_files:
                    # -a/--append 指向空目录(或目录内无受支持的FASTA文件)时, 此前会"成功"退出但实际未追加任何内容, 容易让用户误以为追加生效; 改为报错。
                    _exit_with_error(
                        f"No FASTA files (*.fasta/*.fa/*.faa) found in the -a/--append "
                        f"directory: {append_dir}"
                    )
                logger.info(
                    "Append mode: %d new genome file(s) found in %s (backend=%s, output=%s)",
                    len(new_genome_files), append_dir, aligner_backend, output_dir,
                )
                result = pipeline.append(new_genome_files, force=force)
            elif resume:
                logger.info(
                    "Resume mode: %d genome file(s) (backend=%s, output=%s)",
                    len(genome_files), aligner_backend, output_dir,
                )
                result = pipeline.resume(genome_files, force=force)
            else:
                logger.info(
                    "Starting run: %d genome file(s) (backend=%s, output=%s)",
                    len(genome_files), aligner_backend, output_dir,
                )
                result = pipeline.run(genome_files)
        except (
            GenomeIdConflictError,
            DuplicateSequenceIdError,
            InvalidSequenceError,
        ) as exc:
            _exit_with_error(str(exc))
        except (StateCorruptedError, IndexMissingError, ConfigMismatchError) as exc:
            _exit_with_error(str(exc))

        _write_outputs_and_print_summary(
            result,
            output_dir=output_dir,
            inflation=inflation,
            edge_weight_mode=edge_weight_mode,
            mcl_min_component_size=mcl_min_component_size,
            edge_completion_mode=edge_completion_mode,
            run_mode=run_mode,
            manifest_callback=lambda summaries: _write_run_manifest(
                output_dir=output_dir,
                mode=run_mode,
                started_at=started_at,
                started_perf=started_perf,
                result=result,
                summaries=summaries,
                aligner_backend=aligner_backend,
                config=asdict(pipeline_config),
                runtime_options={
                    "threads": threads,
                    "tool_timeout": tool_timeout,
                    "aligner": aligner_backend,
                    "evalue": evalue,
                    "force": force,
                    "dump_raw_hits": dump_raw_hits,
                },
                input_dir=input_dir,
                genome_files=genome_files,
                append_dir=append_dir,
                append_files=new_genome_files,
            ),
        )
    finally:
        lock_cm.__exit__(None, None, None)


@app.command()
def pan(
    output_dir: str = typer.Option(
        "output", "-o", "--output-dir",
        help="Path to the `linc run -o` output directory (contains linc_work/state).",
    ),
    report_dir: Optional[str] = typer.Option(
        None, "--report-dir",
        help="Custom report subdirectory. Defaults to <output_dir>/report.",
    ),
    family: Optional[List[str]] = typer.Option(
        None, "--family",
        help="Family ID(s) to render as interactive subgraphs. Repeatable; "
             "defaults to the top families by size.",
    ),
    graphml: bool = typer.Option(
        False, "--graphml",
        help="Also export the selected families' subgraph as ssn_view.graphml.",
    ),
    top_families: int = typer.Option(
        30, "--top-families", min=1,
        help="Number of top families / components listed in the report.",
    ),
    quiet: bool = typer.Option(
        False, "--quiet",
        help="Suppress progress logs; only print the final report location.",
    ),
) -> None:
    """Generate a read-only report from a completed `linc run` output: pan-genome
    classification, SSN/family/MCL statistics, SVG charts, an interactive family
    subgraph (ssn.html), run_summary.json and report.html."""
    _setup_logging(False)

    if quiet:
        logging.getLogger().setLevel(logging.WARNING)
    # 惰性导入: 报告模块依赖 networkx, 避免 `linc run` 启动时加载无关依赖。
    from .pan.loader import ReportInputError
    from .pan.report import generate_report

    # 与 `linc run` 互斥: 仅当 linc_work 已存在时才加锁(acquire_pipeline_lock 会创建
    # 该目录, -o 写错时不应凭空产生空目录; 不存在则交给 loader 报 State directory not found)。
    pan_lock_cm = None
    if os.path.isdir(os.path.join(output_dir, "linc_work")):
        try:
            pan_lock_cm = acquire_pipeline_lock(output_dir)
            pan_lock_cm.__enter__()
        except PipelineLockedError as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1)

    try:
        target = generate_report(
            output_dir,
            report_dir=report_dir,
            family_ids=family,
            graphml=graphml,
            top_n=top_families,
        )
    except ReportInputError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    finally:
        if pan_lock_cm is not None:
            pan_lock_cm.__exit__(None, None, None)

    typer.echo(f"Report generated: {target}")
    if not quiet:
        typer.echo(f"  run_summary.json: {os.path.join(target, 'run_summary.json')}")
        typer.echo(f"  report.html: {os.path.join(target, 'report.html')}")


if __name__ == "__main__":
    app()
