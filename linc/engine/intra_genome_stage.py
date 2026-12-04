"""IntraGenomeStage: 基因组内自聚类阶段。

对应 v1 Step2(docs/归档/STEP2_基因组内自聚类.md)与设计文档 2.4 节的接口契约:
    输入: Genome
    输出: GenomeIntraResult

本阶段职责:
    1. 对基因组内全部基因做全对全比对(AlignerPort.align_all_vs_all)。
    2. 用 Cutoff-I 过滤比对结果,构建图,交给 ClusteringPort(Union-Find)
       做连通分量聚类,得到局部簇。
    3. 对每个局部簇选取代表序列(双阈值决策):
       - 单成员簇(孤儿基因): 自身为代表。
       - 多成员簇: 若簇内任意两个成员的 pairwise identity >= Cutoff-II 且
         coverage >= Cutoff-C(即任意两个成员都高度相似且覆盖充分, 真正
         意义上的"整体均质"), 选 1 个"中心代表"(与簇内其他成员平均相似度
         最高者); 否则(至少存在一对成员差异较大或覆盖不足, 可能存在亚型
         分化)走 multi_representative_clustering, 用贪心覆盖(k-center
         近似)选出多个代表, 数量不超过 max_per_cluster。

       注: v1 STEP2 文档字面写的判断依据是"最大" pairwise identity, 但这在语义上不成立(仅凭一对高相似度成员不能代表整体均质,
       且会导致贪心覆盖的停止条件永远无法触发), 经确认后改为"最小" pairwise identity 作为判断依据。进一步, 高置信判定("是否已被覆盖/是否整体均质")此前只看
       identity, 未考虑 coverage, 默认 cutoff_c=0.0(覆盖度过滤关闭)下会把 identity 高但 coverage
       很低的碎片匹配误判为高置信。修复后统一改为 identity >= cutoff_ii **且** coverage >= cutoff_c 的双条件判定, 与
       passes_inclusion_cutoff() 的 coverage 判据口径(cutoff_c)保持一致; 同时 --cutoff-c 默认值由 0.0 改为 0.5,
       使该过滤默认生效。

全对全比对复杂度为 O(n^2)(n 为单个基因组的基因数),这是 STEP2 文档强调的
"必须全量比对、不能增量"的固有开销;代表选取逻辑仅基于已有的相似度矩阵
做轻量级查表计算,不产生新的比对开销。
"""
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import networkx as nx

from ..core.entities import (
    COV_MODE_BIDIRECTIONAL,
    AlignmentResult,
    Genome,
    GenomeIntraResult,
    LocalCluster,
    passes_inclusion_cutoff,
)
from ..core.events import ClusterCreated, DomainEvent, EventBus
from ..ports.aligner_port import AlignerPort
from ..ports.clustering_port import ClusteringPort
from .hit_selection import best_hit_by_pair

logger = logging.getLogger(__name__)

# 稀疏邻接表: adjacency[a][b] = (identity, coverage), 每对有 hit 的无序基因只存最佳 hit, 双向各存一份; 没有 hit
# 的成员对不占空间。取代此前以 (a, b) 元组为键的 identity_map/coverage_map 两个大字典。
_Adjacency = Dict[str, Dict[str, Tuple[float, float]]]

_NO_HIT: Tuple[float, float] = (0.0, 0.0)


class IntraGenomeStage:
    """对应 v1 Step2 的现代化实现。"""

    def __init__(
        self,
        aligner: AlignerPort,
        clustering: ClusteringPort,
        cutoff_i: float = 0.5,
        cutoff_ii: float = 0.8,
        cutoff_c: float = 0.5,
        cov_mode: int = COV_MODE_BIDIRECTIONAL,
        max_per_cluster: int = 5,
        event_bus: Optional[EventBus] = None,
        cleanup_intermediate: bool = True,
        edge_completion_mode: str = "representative_member",
    ) -> None:
        """
        aligner / clustering: 比对后端与局部聚类后端(分别是 `AlignerPort`、`ClusteringPort`)。
        cutoff_i / cutoff_c / cov_mode: 纳入判据, identity 与 coverage 都达标的 hit 才在局部
            建图时连边; cov_mode 决定 coverage 的取值口径(见 `passes_inclusion_cutoff`)。
        cutoff_ii: “簇内足够相似”的 identity 阈值, 与 cutoff_c 一起用于判定簇是否整体均质以及
            成员是否已被某个代表覆盖。
        max_per_cluster: 每个非均质局部簇最多选出的代表数。
        event_bus: 可选, 用于发布 `ClusterCreated` 事件。
        cleanup_intermediate: 为 True 时自比对结束后删除 `search_intra_self` 中间目录;
            设为 False 可保留以便调试。
        edge_completion_mode: 决定持久化的 `pairwise_hits` 裁剪范围(none 不保留;
            representative_member 只保留至少一端是局部代表的 hit; full 保留全部)。
        """
        self._aligner = aligner
        self._clustering = clustering
        self._cutoff_i = cutoff_i
        self._cutoff_ii = cutoff_ii
        self._cutoff_c = cutoff_c
        self._cov_mode = cov_mode
        self._max_per_cluster = max_per_cluster
        self._event_bus = event_bus
        # pairwise_hits 按 edge_completion_mode 裁剪——none 模式下游完全不读取该数据, 无需收集; representative_member
        # 模式只需"至少一端是局部代表"的子集; 只有 full 模式才需要全量(供同局部簇内成员-成员边复用)。
        self._edge_completion_mode = edge_completion_mode
        # search() 落盘的中间文件(search_intra_self/) 结果已转存进 pairwise_hits, 默认用完即删, 避免 linc_work 无限累积; 设为
        # False 可保留以便调试。
        self._cleanup_intermediate = cleanup_intermediate
        # 逐基因组的耗时与比对统计(不持久化, 只在内存里供 Pipeline/CLI 汇总到 genome_perf_stats.tsv): {genome_id: {...}}。
        # 每次 `run(genome)` 只处理一个基因组, 所以按 genome_id 累积(同一 id 再次 run 会覆盖); 调用 `run` 之后才有意义。
        self.genome_stats: Dict[str, Dict[str, object]] = {}

    def run(self, genome: Genome) -> GenomeIntraResult:
        """对单个基因组做组内自比对, 聚成局部簇并为每个簇选出代表。

        流程: 建立持久化索引(下游 GlobalJoinStage 直接复用) -> 自比对 -> 过滤自身比对并按
        纳入判据建图 -> 每对无序基因只取一条最佳 hit 填入稀疏邻接表 -> 连通分量聚类成
        局部簇 -> 孤立基因自成代表, 其他簇均质则选 1 个中心代表, 否则用贪心覆盖选多个。

        返回 `GenomeIntraResult`: 包含局部簇、代表基因、孤立基因、统计计数、`genome_index`
        句柄, 以及按 `edge_completion_mode` 裁剪后的 `pairwise_hits`(保存的是原始全部 hit 的
        子集, 而不是仅最佳 hit)。基因组没有基因时返回只含 genome_id 的空结果。
        """
        start = time.perf_counter()
        genes = genome.genes
        n_genes = len(genes)

        if n_genes == 0:
            self.genome_stats[genome.genome_id] = {
                "seconds": round(time.perf_counter() - start, 3),
                "n_genes": 0,
                "n_hits": 0,
                "n_hits_pass": 0,
                "n_local_clusters": 0,
                "n_representatives": 0,
            }
            return GenomeIntraResult(genome_id=genome.genome_id)

        # build_index 持久化建库:建一次索引, 后续 GlobalJoinStage 反过来用全局库 query 该索引, 复用而不重新建库(详见
        # docs/LINC_技术框架设计_v2.md 第2.4节"GlobalJoinStage 性能方案")。
        genome_index = self._aligner.build_index(genes, index_id=genome.genome_id)
        # self_search=True: query 就是 genome_index 对应的同一份 genes, 让 aligner 直接复用已持久化的 genes.fasta/索引,
        # 不再重复写一份内容完全相同的 query.fasta。
        hits = self._aligner.search(genes, genome_index, tag="intra_self", self_search=True)
        if self._cleanup_intermediate:
            self._aligner.cleanup_search(genome_index, tag="intra_self")

        adjacency: _Adjacency = {}
        pairwise_hits: List[AlignmentResult] = []
        n_hits_pass = 0
        graph = nx.Graph()
        graph.add_nodes_from(gene.gene_id for gene in genes)
        for hit in hits:
            if hit.query_id == hit.subject_id:
                continue   # 自身比对(all-vs-all 场景下 query/target 来自同一份序列集合)
            pairwise_hits.append(hit)
            if passes_inclusion_cutoff(hit, self._cutoff_i, self._cutoff_c, self._cov_mode):
                graph.add_edge(hit.query_id, hit.subject_id)
                n_hits_pass += 1
        # 统计口径: 去掉自身比对后的原始 hit 数(裁剪 pairwise_hits 之前)与其中通过纳入判据的数量。
        n_hits_total = len(pairwise_hits)

        # 每对无序基因只取一条最佳 hit (identity -> coverage -> bitscore -> 字典序), 同一条 hit 的 identity 与 coverage
        # 一起存入邻接表, 不再各自"后写覆盖"。同步记录 coverage, 用于代表选取阶段的高置信判定不再只看 identity。建图(上方)仍遍历全部 hit,
        # pairwise_hits 也保留原始全部 hit。
        for hit in best_hit_by_pair(pairwise_hits).values():
            value = (hit.identity, hit.coverage)
            adjacency.setdefault(hit.query_id, {})[hit.subject_id] = value
            adjacency.setdefault(hit.subject_id, {})[hit.query_id] = value

        groups = self._clustering.cluster(graph)

        local_clusters: List[LocalCluster] = []
        local_representatives: List[str] = []
        orphan_genes: List[str] = []

        for index, member_ids in enumerate(groups):
            cluster_id = f"{genome.genome_id}|cluster_{index}"
            is_orphan = len(member_ids) == 1

            if is_orphan:
                representative_ids = list(member_ids)
                orphan_genes.extend(representative_ids)
            else:
                representative_ids = self._select_representatives(member_ids, adjacency)

            local_clusters.append(
                LocalCluster(
                    cluster_id=cluster_id,
                    member_ids=set(member_ids),
                    representative_ids=representative_ids,
                    is_orphan=is_orphan,
                )
            )
            local_representatives.extend(representative_ids)

            self._publish(
                ClusterCreated(
                    timestamp=_now(),
                    payload={
                        "genome_id": genome.genome_id,
                        "cluster_id": cluster_id,
                        "member_count": len(member_ids),
                        "representative_count": len(representative_ids),
                        "is_orphan": is_orphan,
                    },
                )
            )

        pairwise_hits = self._trim_pairwise_hits(pairwise_hits, local_representatives)

        self.genome_stats[genome.genome_id] = {
            "seconds": round(time.perf_counter() - start, 3),
            "n_genes": n_genes,
            "n_hits": n_hits_total,
            "n_hits_pass": n_hits_pass,
            "n_local_clusters": len(local_clusters),
            "n_representatives": len(local_representatives),
        }

        result = GenomeIntraResult(
            genome_id=genome.genome_id,
            local_clusters=local_clusters,
            local_representatives=local_representatives,
            orphan_genes=orphan_genes,
            n_genes=n_genes,
            n_clusters=len(local_clusters),
            n_representatives=len(local_representatives),
            genome_index=genome_index,
            pairwise_hits=pairwise_hits,
        )
        logger.debug(
            "IntraGenomeStage done: genome_id=%s n_genes=%d n_clusters=%d "
            "n_representatives=%d",
            genome.genome_id, n_genes, result.n_clusters, result.n_representatives,
        )
        return result

    def _select_representatives(self, member_ids, adjacency: _Adjacency) -> List[str]:
        members = sorted(member_ids)
        if self._is_homogeneous(members, adjacency):
            return [self._select_central_representative(members, adjacency)]
        return self._multi_representative_clustering(members, adjacency)

    def _is_homogeneous(self, members: List[str], adjacency: _Adjacency) -> bool:
        """簇是否"整体均质": 簇内任意两个成员都同时满足
        identity >= cutoff_ii 且 coverage >= cutoff_c。

        不能只看 identity。问题16: 只遍历邻接表中实际存在的 hit, 不再枚举全部成员对; 判定结果与逐对枚举完全等价:
        - 无 hit 的成员对按 (0.0, 0.0) 计。若该默认值本身达标(cutoff_ii<=0 且
          cutoff_c<=0), 则所有成员对(含无 hit 与全部真实 hit, 因 identity/coverage
          恒 >= 0)都必然达标, 簇整体均质, 直接返回 True;
        - 否则每个成员都必须与簇内其余 n-1 个成员各有一条达标 hit。
        """
        n = len(members)
        if n < 2:
            return True
        member_set = set(members)
        cutoff_ii, cutoff_c = self._cutoff_ii, self._cutoff_c
        if _NO_HIT[0] >= cutoff_ii and _NO_HIT[1] >= cutoff_c:
            return True

        for member in members:
            passing = 0
            for other, (identity, coverage) in adjacency.get(member, {}).items():
                if other not in member_set:
                    continue
                if identity >= cutoff_ii and coverage >= cutoff_c:
                    passing += 1
            if passing != n - 1:
                return False
        return True

    @staticmethod
    def _select_central_representative(members: List[str], adjacency: _Adjacency) -> str:
        """选取与簇内其他成员平均相似度最高的成员作为中心代表。

        问题16: 只累加邻接表中簇内实际存在的 hit。无 hit的成员对原本贡献 0.0, 而 x + 0.0 == x 在浮点下精确成立, 所以只要累加顺序仍是字典序,
        结果与逐对枚举逐位相同, 平局时的取舍也不变。
        """
        member_set = set(members)
        denominator = len(members) - 1
        best_member = members[0]
        best_avg = -1.0
        for member in members:
            neighbors = adjacency.get(member, {})
            total = 0.0
            for other in sorted(neighbors):
                if other in member_set:
                    total += neighbors[other][0]
            avg_identity = total / denominator
            if avg_identity > best_avg:
                best_avg = avg_identity
                best_member = member
        return best_member

    def _multi_representative_clustering(
        self, members: List[str], adjacency: _Adjacency
    ) -> List[str]:
        """贪心覆盖(k-center 近似)选出多个代表。

        1. 先选 1 个"中心代表"(与簇内其他成员平均相似度最高者)。
        2. 反复选"与已选代表集合的最大相似度最低"的剩余成员作为新代表(这一步仍用 identity 作为贪心多样性的依据), 直到达到 max_per_cluster 个,
           或剩余成员都已被某代表"覆盖"(覆盖判定改为 identity >= Cutoff-II且 coverage >= Cutoff-C 的双条件)为止。
        """
        representatives = [
            self._select_central_representative(members, adjacency)
        ]
        remaining = [m for m in members if m not in representatives]

        while remaining and len(representatives) < self._max_per_cluster:
            def max_sim_to_reps(member: str) -> float:
                neighbors = adjacency.get(member, {})
                return max(neighbors.get(rep, _NO_HIT)[0] for rep in representatives)

            def is_covered(member: str) -> bool:
                neighbors = adjacency.get(member, {})
                for rep in representatives:
                    identity, coverage = neighbors.get(rep, _NO_HIT)
                    if identity >= self._cutoff_ii and coverage >= self._cutoff_c:
                        return True
                return False

            # 修复: 不能先按 identity 贪心选出候选再单独检查该候选是否被覆盖——当多个剩余成员的 identity
            # 并列最低时,先选中的候选可能恰好"被覆盖"(双条件达标)而被提前 break,导致其他 identity 并列但 coverage
            # 不达标、真正"未被覆盖"的成员被遗漏。应先筛出所有"未被覆盖"的剩余成员,只要存在未覆盖成员就必须继续选代表(按 identity
            # 贪心挑其中相似度最低者),全部被覆盖才停止。
            uncovered = [m for m in remaining if not is_covered(m)]
            if not uncovered:
                break
            candidate = min(uncovered, key=max_sim_to_reps)
            representatives.append(candidate)
            remaining.remove(candidate)

        return representatives

    def _trim_pairwise_hits(
        self, pairwise_hits: List[AlignmentResult], local_representatives: List[str]
    ) -> List[AlignmentResult]:
        """按 `edge_completion_mode` 裁剪待持久化的 `pairwise_hits`。

        - none / representative_member: 只保留至少一端是局部代表的 hit。
          representative_member 下游在"代表-成员"补边分支里复用; none 下
          SSNBuilderStage 不读取, 但 family_mode=collapsed 的折叠映射需要
          "局部代表-成员"的相似度来挑选最相似的锚点代表, 因此同样保留;
        - full: 下游"同局部簇跨成员-成员"补边分支需要全量, 不裁剪。
        """
        if self._edge_completion_mode == "full":
            return pairwise_hits
        representative_set = set(local_representatives)
        return [
            hit
            for hit in pairwise_hits
            if hit.query_id in representative_set or hit.subject_id in representative_set
        ]

    def _publish(self, event: DomainEvent) -> None:
        if self._event_bus is not None:
            self._event_bus.publish(event)


def _now() -> datetime:
    return datetime.now()
