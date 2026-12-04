"""FamilyRefineStage: MCL 亚家族细分阶段(对应 v1 Step6)。

设计依据: docs/归档/STEP6_MCL亚家族细分.md + 的方案:
    1. 输入是 SSNBuilderStage 产出的 `CompleteSSN`(无论
       `edge_completion_mode` 是什么都要经过该阶段, 即使 `none` 模式下
       `CompleteSSN` 里也只有代表-代表边, 仍然是合法的、本阶段的输入)。
    2. 先把 `CompleteSSN.edges` 构建成一张 networkx 图(边权重用
       `SSNEdge.weight(edge_weight_mode, edge_weight_alpha)` 惰性计算,
       延续"存储原始值、按需计算权重"的既有设计), 按连通分量拆分
       (一个连通分量 = 一个"超家族", 对应 `OrthologFamily.component_id`)。
    3. 对每个连通分量分别调用外部 `mcl` 命令做细分(而不是整图一次性调用):
       - 连通分量基因数 < `mcl_min_component_size`(默认 5, CLI `--mcl-min-component-size`): 不调用 mcl,
         整个分量直接作为一个家族输出(含 size=1 的孤立节点: 无边输入对 mcl 没有意义)。计数口径为"代表基因数": collapsed 模式下被折叠基因已从图中去除、不计入
         size, 最终随锚点所在家族输出。
       - 其余连通分量(size >= `mcl_min_component_size`): 调用
         `ClusteringPort.cluster(subgraph, inflation=...)`
         (生产环境传入 `MCLClustering`), 得到的每个子簇生成一个
         `OrthologFamily`。
       - 注意: 图的节点不能只靠 `CompleteSSN.edges` 隐式添加 —— 若某基因在局部簇内是孤儿(无其他成员)且全局比对中也没有找到任何可连的代表, 它在 edges
         里完全不出现, 若不显式补充节点, 会被 `nx.connected_components()` 彻底忽略、从最终结果中静默消失(而不是被当作一个合法的 size=1
         独立家族保留)。`run()` 因此新增 `all_gene_ids` 参数, 用于在构建图后把全部基因显式 `add_node()`补齐。
    4. `edge_density` 按标准图密度公式计算(对每个家族的诱导子图): `2 * E / (N * (N-1))`, N<=1 时为 0.0。
    5. `family_id` 采用 OrthoFinder 风格编号 `OG0000000`, 按 `(component_id, 成员排序)` 排序后依次分配,
       以保证跨运行确定性(mcl/连通分量遍历顺序本身不保证跨运行一致, 排序后消除该非确定性, 延续项目一贯的"结果排序以消除非确定性来源"原则)。
"""
import logging
from typing import Dict, Iterable, List, Optional

import networkx as nx

from ..core.entities import CompleteSSN, OrthologFamily
from ..ports.clustering_port import ClusteringPort
from ..utils.data_quality_report import (
    COLLAPSE_ANCHOR_MISSING,
    MCL_MISSING_NODES_BACKFILLED,
    MCL_SKIPPED_SMALL_COMPONENTS,
    STAGE_FAMILY,
    QualityEvent,
    QualityEventCollector,
)

logger = logging.getLogger(__name__)


class FamilyRefineStage:
    """对应 v1 Step6 的 MCL 亚家族细分实现。"""

    def __init__(
        self,
        clustering: ClusteringPort,
        inflation: float = 1.5,
        edge_weight_mode: str = "identity_x_coverage",
        edge_weight_alpha: float = 0.5,
        cleanup_intermediate: bool = True,
        threads: int = 0,
        mcl_min_component_size: int = 5,
    ) -> None:
        """
        clustering: 聚类后端(`ClusteringPort`), 生产环境为 `MCLClustering`。
        inflation: MCL 的 inflation 参数。
        edge_weight_mode / edge_weight_alpha: `SSNEdge.weight()` 的权重口径与参数。
        cleanup_intermediate: 聚类结束后是否删除 mcl 落盘的中间文件(结果已转存进
            `OrthologFamily`, 默认删除)。
        threads: 传给 mcl 的线程数, 0 表示不显式指定。
        mcl_min_component_size: 代表基因数小于该值的连通分量不调用 MCL, 整体输出为
            一个家族; 大于等于该值才参与 MCL。
        """
        self._clustering = clustering
        self._inflation = inflation
        self._edge_weight_mode = edge_weight_mode
        self._edge_weight_alpha = edge_weight_alpha
        # mcl 落盘的中间文件(component_*/) 结果已转存进 OrthologFamily, 默认用完即删。
        self._cleanup_intermediate = cleanup_intermediate
        # 配合"全图一次mcl调用"的优化, 通过 mcl 原生 `-te` 参数利用多核(0 表示不显式指定, 与 CLI `--threads 0` 既有语义对齐)。
        self._threads = threads
        # 基因数 < 该值的连通分量不做 MCL 细分, 整体直接输出为一个家族; size >= 该值才调用 MCL。
        self._mcl_min_component_size = mcl_min_component_size
        # 数据质量事件(不持久化, 只在内存里供 Pipeline/CLI 汇总到 data_quality_report.tsv)。每次 `run` 开头清空, 调用 `run` 之后才有意义;
        # 事件里的 item 是内部 gene_id, 由报告构造处换成原始序列 ID。
        self.quality_events: List[QualityEvent] = []

    @staticmethod
    def _gene_event(category: str, gene_id: str, detail: str) -> QualityEvent:
        return QualityEvent(
            stage=STAGE_FAMILY,
            category=category,
            genome_id=gene_id.split("|", 1)[0],
            item=gene_id,
            detail=detail,
        )

    def run(
        self,
        complete_ssn: CompleteSSN,
        all_gene_ids: Optional[Iterable[str]] = None,
        collapse_map: Optional[Dict[str, str]] = None,
    ) -> List[OrthologFamily]:
        """把 `CompleteSSN` 细分为同源家族, 返回按 family_id 升序的 `OrthologFamily` 列表。

        complete_ssn: 上游 SSNBuilderStage 产出的完整 SSN。
        all_gene_ids: 全部基因 id。图的节点会据此显式补齐, 使在 edges 里完全不出现
            的孤立基因也成为 size=1 的家族, 而不是静默消失; None 表示只用 edges
            里出现的基因。
        collapse_map: `{被折叠基因: 锚点代表}`(family_mode=collapsed)。被折叠基因先从
            图和 all_gene_ids 里剔除, 不参与连通分量计数和 MCL, 最后并入锚点所在家族;
            因此 `mcl_min_component_size` 统计的是代表基因数。

        流程: 建图 -> 连通分量(按最小节点排序) -> 小分量直接成家族, 其余分量合并成
        一张图只调用一次 MCL(若 mcl 返回的分区漏了节点, 漏掉的基因各自成一个家族
        并打 warning) -> 按 (component_id, 成员) 排序后依次分配 `OG0000000` 形式的
        family_id -> 展开被折叠基因。`edge_density` 只基于展开前的代表图计算。
        """
        # family_mode=collapsed: collapse_map = {被折叠基因 -> 锚点代表}。
        # 被折叠基因不进入图/MCL, 聚类后按锚点所在家族展开。
        collector = QualityEventCollector()
        self.quality_events = []
        collapse_map = collapse_map or {}
        if collapse_map:
            if all_gene_ids is not None:
                all_gene_ids = [g for g in all_gene_ids if g not in collapse_map]
            complete_ssn = CompleteSSN(
                edges={
                    e for e in complete_ssn.edges
                    if e.source not in collapse_map and e.target not in collapse_map
                },
                edge_completion_mode=complete_ssn.edge_completion_mode,
            )
        graph = self._build_graph(complete_ssn, all_gene_ids)

        # 按最小节点排序连通分量, 保证遍历顺序跨运行确定(graph 的节点/边
        # 插入顺序已经按排序后的边构建, 这里再显式排序进一步保证稳妥)。
        components = sorted(
            (sorted(component) for component in nx.connected_components(graph)),
            key=lambda nodes: nodes[0],
        )

        # 把"每个连通分量一次mcl子进程"合并为"全图一次mcl调用", 调用次数从 O(分量数) 降到 O(1)。 mcl
        # 对不连通的子图天然不会产生交叉簇(markov转移概率在分量间为0), 因此合并调用的结果与逐分量调用在数学上是等价的, 只是子进程启动开销被摊薄, 并可通过 `-te`
        # 利用多核(由 MCLClustering.cluster的 threads 参数传入)。

        family_specs = []  # List[Tuple[component_id, member_ids: set]]
        gene_to_component_id = {}
        non_trivial_nodes = set()
        n_skipped_components = 0
        for component_id, component_nodes in enumerate(components, start=1):
            if len(component_nodes) < self._mcl_min_component_size:
                # 小连通分量(含无边的孤立节点): 不调用 mcl, 整个分量直接作为一个家族(孤立节点, 阈值参数化)。这里的 size 是图中的代表基因数, collapsed
                # 模式下不含被折叠基因。
                family_specs.append((component_id, set(component_nodes)))
                n_skipped_components += 1
                continue
            for gene_id in component_nodes:
                gene_to_component_id[gene_id] = component_id
            non_trivial_nodes.update(component_nodes)

        if non_trivial_nodes:
            combined_subgraph = graph.subgraph(non_trivial_nodes)
            index_id = "all_components"
            sub_clusters = self._clustering.cluster(
                combined_subgraph,
                inflation=self._inflation,
                index_id=index_id,
                threads=self._threads,
            )
            if self._cleanup_intermediate:
                self._clustering.cleanup(index_id=index_id)
            for member_ids in sub_clusters:
                member_ids = set(member_ids)
                # 每个 sub_cluster 必然完全落在某一个原始连通分量内部
                # (mcl 不会产生跨分量簇), 任取一个成员反查其 component_id
                # 即可, 以保持 OrthologFamily.component_id 的既有语义不变。
                sample_gene = next(iter(member_ids))
                component_id = gene_to_component_id[sample_gene]
                family_specs.append((component_id, member_ids))

            # 防御性校验 mcl 返回的分区是否覆盖了全部非孤立节点。外部工具异常(退化输入、版本差异等)可能返回不完整的分区, 若不校验, 未被任何子簇包含的基因会在后续生成
            # family 时被静默丢弃, 从最终结果中彻底消失而不报任何错误。这里采取"兜底补齐"而非直接抛异常中断整个 pipeline(因为这是外部工具输出异常,
            # 不是用户输入错误); 缺失的基因各自作为独立家族(size=1)补回, 并打印 warning 便于事后排查(按其原始 component_id 归属,
            # 而非笼统归为一个分量)。
            covered = set().union(*sub_clusters) if sub_clusters else set()
            missing = non_trivial_nodes - covered
            if missing:
                logger.warning(
                    "FamilyRefineStage: the mcl partition of the full graph (%d non-isolated "
                    "nodes) does not cover all nodes; %d gene(s) missing: %s; each was added "
                    "back as its own family to avoid silent loss (possibly caused by an "
                    "abnormal mcl exit or degenerate input).",
                    len(non_trivial_nodes), len(missing), sorted(missing),
                )
                for gene_id in sorted(missing):
                    family_specs.append((gene_to_component_id[gene_id], {gene_id}))
                    collector.add(self._gene_event(
                        MCL_MISSING_NODES_BACKFILLED, gene_id,
                        "not covered by the mcl partition; added back as its own family",
                    ))

        # 按 (component_id, 排序后的成员列表) 排序, 保证 family_id 分配顺序
        # 跨运行确定(mcl 输出簇的顺序/ dict 遍历顺序不保证跨运行一致)。
        family_specs.sort(key=lambda spec: (spec[0], sorted(spec[1])))

        # 展开: 被折叠基因归入其锚点所在家族; 锚点不在任何家族时(不应发生)
        # 各自作为独立家族兜底, 避免静默丢失。
        expanded: Dict[str, set] = {}
        if collapse_map:
            anchor_to_family_idx = {}
            for idx, (_, member_ids) in enumerate(family_specs):
                for gene_id in member_ids:
                    anchor_to_family_idx[gene_id] = idx
            for gene_id, anchor in sorted(collapse_map.items()):
                idx = anchor_to_family_idx.get(anchor)
                if idx is None:
                    logger.warning(
                        "FamilyRefineStage: anchor %s of collapsed gene %s is not in any family; "
                        "added it back as its own family", anchor, gene_id,
                    )
                    collector.add(self._gene_event(
                        COLLAPSE_ANCHOR_MISSING, gene_id,
                        f"anchor {anchor} is not in any family; added back as its own family",
                    ))
                    family_specs.append((0, {gene_id}))
                    continue
                expanded.setdefault(idx, set()).add(gene_id)

        families: List[OrthologFamily] = []
        for idx, (component_id, member_ids) in enumerate(family_specs):
            # 边密度只基于代表图(展开前的成员)计算
            density = self._edge_density(member_ids, graph)
            all_members = set(member_ids) | expanded.get(idx, set())
            families.append(
                OrthologFamily(
                    family_id=f"OG{idx:07d}",
                    component_id=component_id,
                    member_genes=all_members,
                    edge_density=density,
                )
            )

        if n_skipped_components:
            collector.add(QualityEvent(
                stage=STAGE_FAMILY,
                category=MCL_SKIPPED_SMALL_COMPONENTS,
                count=n_skipped_components,
                detail=(
                    f"{n_skipped_components} of {len(components)} connected component(s) with fewer than "
                    f"{self._mcl_min_component_size} representative gene(s) were output directly without MCL"
                ),
            ))
        self.quality_events = collector.events()

        logger.info(
            "Families built: %d orthogroups from %d connected components "
            "(%d skipped MCL as size < %d; inflation=%.2f, edge_weight_mode=%s)",
            len(families), len(components),
            n_skipped_components, self._mcl_min_component_size,
            self._inflation, self._edge_weight_mode,
        )
        return families

    def _build_graph(
        self,
        complete_ssn: CompleteSSN,
        all_gene_ids: Optional[Iterable[str]] = None,
    ) -> nx.Graph:
        # 按 (source, target) 排序后再插入, 消除 CompleteSSN.edges(set)
        # 遍历顺序的非确定性(与 mmseqs/diamond adapter 结果排序的既有原则
        # 一致), 保证后续连通分量/节点插入顺序跨运行确定。
        sorted_edges = sorted(
            complete_ssn.edges,
            key=lambda e: tuple(sorted((e.source, e.target))),
        )
        graph = nx.Graph()
        for edge in sorted_edges:
            graph.add_edge(
                edge.source, edge.target,
                weight=edge.weight(self._edge_weight_mode, self._edge_weight_alpha),
            )
        # 显式补全全部基因节点: 零边的孤立基因(局部无其他成员、全局也未找到任何可连代表)不会通过 add_edge 被加入图中, 若不补齐会在
        # nx.connected_components() 中彻底消失。按排序后的 gene_id 依次 add_node, 保证节点插入顺序跨运行确定。
        if all_gene_ids is not None:
            for gene_id in sorted(all_gene_ids):
                if gene_id not in graph:
                    graph.add_node(gene_id)
        return graph

    @staticmethod
    def _edge_density(member_ids, graph: nx.Graph) -> float:
        n = len(member_ids)
        if n <= 1:
            return 0.0
        subgraph = graph.subgraph(member_ids)
        e = subgraph.number_of_edges()
        return 2 * e / (n * (n - 1))
