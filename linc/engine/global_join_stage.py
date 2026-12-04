"""GlobalJoinStage: 增量并入全局代表库(Step3,核心阶段)。

设计依据: docs/归档/STEP3_增量并入全局代表库.md(算法语义) + docs/LINC_技术框架设计_v2.md 第2.4节"GlobalJoinStage 性能方案"(工程实现,
三轮讨论确认):

- Order-D 确定性排序: (基因总数 ↓, 局部代表数 ↓, genome_id 字典序 ↑)。
- query/target 方向与 IntraGenomeStage 保持一致: 全局代表库整体作为 query,
  对该基因组在 IntraGenomeStage 阶段已建好的持久化索引(target)做比对,
  复用索引、不重新建库;一个基因组一次比对调用(基因组级批处理快照)。
  正确性依据: IntraGenomeStage.multi_representative_clustering 的贪心覆盖
  保证同一基因组内所有局部代表彼此 pairwise identity 必然 < Cutoff-II,
  批处理快照不会引入"同基因组内本应共享代表却被误判为各自新建簇"的问题。
- 双阈值决策树: 命中 0/1/>=2 个簇分三路处理, 一次比对结果同时用于
  簇归属判定/合并触发/代表裁决, 不二次比对。
"""
import logging
import os
import time
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Set

from ..core.entities import (
    COV_MODE_BIDIRECTIONAL,
    AlignmentResult,
    Gene,
    Genome,
    GenomeIntraResult,
    GlobalRepresentativeLibrary,
    IncrementalResult,
    SSNEdge,
    passes_inclusion_cutoff,
)
from ..core.events import (
    ClusterCreated,
    ClusterMerged,
    DomainEvent,
    EventBus,
    GenomeJoined,
    RepresentativeAdded,
)
from ..ports.aligner_port import AlignerPort

logger = logging.getLogger(__name__)


class GlobalJoinStage:
    """对应 v1 Step3: Order-D 排序 + 双阈值决策树, 增量并入全局代表库。"""

    def __init__(
        self,
        aligner: AlignerPort,
        cutoff_i: float = 0.5,
        cutoff_ii: float = 0.8,
        cutoff_c: float = 0.5,
        cov_mode: int = COV_MODE_BIDIRECTIONAL,
        max_per_cluster: int = 5,
        event_bus: Optional[EventBus] = None,
        cleanup_intermediate: bool = True,
        dump_raw_hits: Optional[str] = None,
        touch_evalue: Optional[float] = None,
    ) -> None:
        """
        aligner: 用全局代表库去搜索各基因组持久化索引的比对后端(`AlignerPort`)。
        cutoff_i / cutoff_c / cov_mode: 纳入判据, 只有通过它的 hit 才参与合并决策。
        cutoff_ii: 高置信阈值; identity >= cutoff_ii 且 coverage >= cutoff_c 才算高置信依附。
        max_per_cluster: 每个全局簇最多保留的代表数。
        event_bus: 可选的领域事件总线。
        cleanup_intermediate: 为 True 时每次 join 搜索后删除 `search_join` 中间目录。
        dump_raw_hits: 调试用, 非空时把 cutoff 过滤前的全部原始 hit 落盘到该目录。
        touch_evalue: 接触判据的 evalue 上限; None 表示最宽松(所有返回的 hit 都算接触)。
            它只用于记录 `touching_map`, 不参与合并决策。
        """
        self._aligner = aligner
        self._cutoff_i = cutoff_i
        self._cutoff_ii = cutoff_ii
        self._cutoff_c = cutoff_c
        self._cov_mode = cov_mode
        self._max_per_cluster = max_per_cluster
        self._event_bus = event_bus
        self._cluster_counter = 0
        # search() 落盘的中间文件(search_join/) 结果已转存进 IncrementalResult, 默认用完即删。
        self._cleanup_intermediate = cleanup_intermediate
        # 调试出口: 非空时把 cutoff 过滤前的全部原始比对 hit 落盘到该目录, 供离线 RBB 验证使用; 不改变任何算法逻辑。
        self._dump_raw_hits = dump_raw_hits
        # 新增(接触判据/纳入判据解耦设计方案): 接触判据的 evalue阈值。None = 最宽松(所有 search 返回的 hit
        # 都算接触)。只用于"打标记"(touching_map), 完全不参与下面的合并(纳入判据)逻辑。
        self._touch_evalue = touch_evalue
        self._touching_map: Dict[str, Set[str]] = defaultdict(set)
        # 逐基因组的耗时与比对/合并统计(不持久化, 只在内存里供 Pipeline/CLI 汇总到 genome_perf_stats.tsv): {genome_id: {...}}。
        # 每次 `run` 开头清空, 调用 `run` 之后才有意义; 没有局部代表的基因组也会记一条(计数为 0)。
        self.genome_stats: Dict[str, Dict[str, object]] = {}
        # 当前正在处理的基因组的计数器, 由 `run` 在每个基因组前重置, `_process_genome`/`_decide_and_apply` 累加。
        self._cur_stats: Dict[str, int] = defaultdict(int)

    def run(
        self,
        genomes: Dict[str, Genome],
        intra_results: Dict[str, GenomeIntraResult],
        initial_global_lib: Optional[GlobalRepresentativeLibrary] = None,
        initial_ssn_edges: Optional[set] = None,
        initial_cluster_counter: int = 0,
        initial_touching_map: Optional[Dict[str, Set[str]]] = None,
    ) -> IncrementalResult:
        """
        `initial_global_lib`/`initial_ssn_edges`/`initial_cluster_counter` (`--append` 设计): 若传入,
        本次运行将在历史全局库基础上继续处理 `genomes`/`intra_results`(通常仅为新追加的基因组), 而不是从空库开始; 省略时保持原有行为(从空库开始, 向后兼容)。

        `initial_touching_map`: 历史 `IncrementalResult.touching_map`。传入时, 本次新记录的接触关系会与之合并, 避免 append
        丢失历史基因组的接触记录。历史条目里的簇 id若已在本次或此前的合并中失效(active=False), 会在全部基因组处理完后用"该旧簇的代表基因 -> 现役簇"重映射;
        只重映射继承来的历史条目, 本次新记录的条目保持原样(范围 A)。省略时行为与原来完全一致。
        """
        order = self._order_d_sort(intra_results)
        logger.debug("Order-D processing order: %s", order)

        global_lib = initial_global_lib if initial_global_lib is not None else GlobalRepresentativeLibrary()
        ssn_edges = set(initial_ssn_edges) if initial_ssn_edges is not None else set()
        self._cluster_counter = initial_cluster_counter
        self._touching_map = defaultdict(set)
        self.genome_stats = {}
        # 继承来的历史条目单独保存(深拷贝, 不修改调用方传入的对象), 最后重映射
        # 后再并入 self._touching_map。
        inherited_touching: Dict[str, Set[str]] = {
            genome_id: set(cluster_ids)
            for genome_id, cluster_ids in (initial_touching_map or {}).items()
        }
        total = len(order)

        for idx, genome_id in enumerate(order, start=1):
            intra = intra_results[genome_id]
            genome = genomes[genome_id]
            logger.debug(
                "[%d/%d] Processing genome %s (local representatives=%d); "
                "current global library: %d clusters / %d representatives",
                idx, total, genome_id, intra.n_representatives,
                global_lib.n_active_clusters, global_lib.n_representatives,
            )
            self._cur_stats = defaultdict(int)
            genome_start = time.perf_counter()
            self._process_genome(genome, intra, global_lib, ssn_edges)
            self.genome_stats[genome_id] = {
                "seconds": round(time.perf_counter() - genome_start, 3),
                "n_query_genes": self._cur_stats.get("n_query_genes", 0),
                "n_hits": self._cur_stats.get("n_hits", 0),
                "n_hits_touching": self._cur_stats.get("n_hits_touching", 0),
                "n_hits_pass": self._cur_stats.get("n_hits_pass", 0),
                "n_new_clusters": self._cur_stats.get("n_new_clusters", 0),
                "n_merge_events": self._cur_stats.get("n_merge_events", 0),
                "n_clusters_absorbed": self._cur_stats.get("n_clusters_absorbed", 0),
            }
            logger.info(
                "Join [%d/%d] %s: %d clusters, %d representatives",
                idx, total, genome_id,
                global_lib.n_active_clusters, global_lib.n_representatives,
            )
            self._publish(
                GenomeJoined(
                    timestamp=_now(),
                    payload={
                        "genome_id": genome_id,
                        "n_local_representatives": intra.n_representatives,
                        "n_global_clusters_so_far": global_lib.n_active_clusters,
                        "n_global_representatives_so_far": global_lib.n_representatives,
                    },
                )
            )

        if inherited_touching:
            self._merge_inherited_touching(inherited_touching, global_lib)

        result = IncrementalResult(
            global_lib=global_lib,
            ssn_edges=ssn_edges,
            processing_order=order,
            n_clusters_final=global_lib.n_active_clusters,
            n_representatives_final=global_lib.n_representatives,
            cluster_counter=self._cluster_counter,
            touching_map=dict(self._touching_map),
        )
        logger.info(
            "Join done: %d genomes, %d clusters, %d representatives",
            len(order), result.n_clusters_final, result.n_representatives_final,
        )
        return result

    def _merge_inherited_touching(
        self,
        inherited: Dict[str, Set[str]],
        global_lib: GlobalRepresentativeLibrary,
    ) -> None:
        """把继承来的历史 touching_map 重映射到现役簇后并入 self._touching_map。

        簇 id 失效(被合并后 active=False)时, `merge_clusters` 会把旧簇每个
        代表基因在 `gene_to_cluster` 中改指新簇, 且旧簇的 `representative_ids`
        保留, 因此取旧簇任一代表(按字典序取最小, 保证确定性)反查即可得到
        现役簇; 链式合并同样成立。解析不到时保留原 id, 由 SSNBuilderStage
        照旧跳过。多个旧簇并入同一新簇时 Set 自然去重。
        """
        cluster_by_id: Dict[str, object] = {c.cluster_id: c for c in global_lib.clusters}
        n_remapped = 0
        for genome_id, cluster_ids in inherited.items():
            for cluster_id in cluster_ids:
                cluster = cluster_by_id.get(cluster_id)
                resolved = cluster_id
                if cluster is not None and not cluster.active:
                    for rep_id in sorted(cluster.representative_ids):
                        target_id = global_lib.gene_to_cluster.get(rep_id)
                        target = cluster_by_id.get(target_id) if target_id else None
                        if target is not None and target.active:
                            resolved = target_id
                            break
                    if resolved != cluster_id:
                        n_remapped += 1
                self._touching_map[genome_id].add(resolved)
        if n_remapped:
            logger.debug(
                "%d invalidated cluster record(s) in the inherited touching_map were remapped "
                "to active clusters", n_remapped
            )

    def _dump_hits(self, hits: List[AlignmentResult], tag: str) -> None:
        """把 cutoff 过滤前的全部原始 hit 追加落盘(调试出口, 不影响算法)。

        列: query_id, subject_id, identity, query_cover, subject_cover,
        bitscore, query_length, subject_length。用于离线 RBB 等验证脚本。
        """
        if not self._dump_raw_hits:
            return
        os.makedirs(self._dump_raw_hits, exist_ok=True)
        path = os.path.join(self._dump_raw_hits, f"raw_{tag}_hits.tsv")
        with open(path, "a", encoding="utf-8") as fh:
            for hit in hits:
                fh.write(
                    f"{hit.query_id}\t{hit.subject_id}\t{hit.identity}\t"
                    f"{hit.query_cover}\t{hit.subject_cover}\t{hit.bitscore}\t"
                    f"{hit.query_length}\t{hit.subject_length}\n"
                )

    @staticmethod
    def _order_d_sort(intra_results: Dict[str, GenomeIntraResult]) -> List[str]:
        """Order-D: (基因总数 ↓, 局部代表数 ↓, genome_id 字典序 ↑)。"""
        return sorted(
            intra_results.keys(),
            key=lambda gid: (
                -intra_results[gid].n_genes,
                -intra_results[gid].n_representatives,
                gid,
            ),
        )

    def _process_genome(
        self,
        genome: Genome,
        intra: GenomeIntraResult,
        global_lib: GlobalRepresentativeLibrary,
        ssn_edges: set,
    ) -> None:
        """把一个基因组的局部代表并入全局代表库(原地修改 global_lib 和 ssn_edges)。

        基因组级快照: 把处理该基因组之前的全局库整体作为 query, 对该基因组的持久化
        索引做一次搜索; 该基因组内所有局部代表(按 id 升序)的决策都基于同一份快照结果。
        双重判据: 接触判据(`touch_evalue`)只把被接触的簇记入 `touching_map`, 不影响合并;
        纳入判据通过的 hit 才按 subject(本基因组局部代表)分组交给 `_decide_and_apply`。
        没有局部代表时直接返回。
        """
        if not intra.local_representatives:
            return

        genes_by_id: Dict[str, Gene] = {g.gene_id: g for g in genome.genes}

        # 基因组级批处理快照:全局库整体作为 query, 对该基因组持久化索引做一次比对, 该基因组内所有局部代表的决策都基于同一份快照结果(处理这个基因组之前的全局库状态)。
        query_genes = global_lib.representative_genes()
        if query_genes and intra.genome_index is not None:
            hits = self._aligner.search(query_genes, intra.genome_index, tag="join")
            if self._cleanup_intermediate:
                self._aligner.cleanup_search(intra.genome_index, tag="join")
        else:
            hits = []

        self._dump_hits(hits, "join")
        self._cur_stats["n_query_genes"] = len(query_genes)
        self._cur_stats["n_hits"] = len(hits)

        # 【新增, 接触判据/纳入判据解耦设计方案】接触判据: 只打标记, 不参与 merge。默认(touch_evalue=None)所有返回 hit 都算接触。方向说明: 本次
        # search 的 query=全局代表、subject=本基因组基因, 故 hit.query_id 是全局代表 -> gene_to_cluster[hit.query_id]
        # 是该簇; 语义是"该簇接触了本基因组"。
        for hit in hits:
            if self._touch_evalue is not None and hit.evalue > self._touch_evalue:
                continue
            cluster_id = global_lib.gene_to_cluster.get(hit.query_id)
            if cluster_id is not None:
                self._touching_map[genome.genome_id].add(cluster_id)
                self._cur_stats["n_hits_touching"] += 1

        # 【现有, 不变】纳入判据: 只有强 hit 参与合并(进而决定 cutoff_ii 成员/代表)
        hits_by_gene: Dict[str, List[AlignmentResult]] = defaultdict(list)
        for hit in hits:
            if passes_inclusion_cutoff(hit, self._cutoff_i, self._cutoff_c, self._cov_mode):
                hits_by_gene[hit.subject_id].append(hit)
                self._cur_stats["n_hits_pass"] += 1

        for rep_id in sorted(intra.local_representatives):
            rep_gene = genes_by_id[rep_id]
            self._decide_and_apply(
                rep_gene, hits_by_gene.get(rep_id, []), global_lib, ssn_edges
            )

    def _decide_and_apply(
        self,
        rep_gene: Gene,
        rep_hits: List[AlignmentResult],
        global_lib: GlobalRepresentativeLibrary,
        ssn_edges: set,
    ) -> None:
        """双阈值决策树: 按命中簇数量(0/1/>=2)分三路处理。"""
        # 同一簇可能被多个代表命中, 取该簇的最佳(最高 identity)一条命中结果。
        hit_by_cluster: Dict[str, AlignmentResult] = {}
        for hit in rep_hits:
            cluster_id = global_lib.gene_to_cluster.get(hit.query_id)
            if cluster_id is None:
                continue
            cluster = global_lib.get_cluster(cluster_id)
            if cluster is None or not cluster.active:
                continue
            existing = hit_by_cluster.get(cluster_id)
            if existing is None or hit.identity > existing.identity:
                hit_by_cluster[cluster_id] = hit

        for hit in hit_by_cluster.values():
            ssn_edges.add(
                SSNEdge(
                    source=rep_gene.gene_id,
                    target=hit.query_id,
                    identity=hit.identity,
                    coverage=hit.coverage,
                    bitscore=hit.bitscore,
                    # source=rep_gene.gene_id 对应 hit.subject_id(本基因组局部代表是 search 调用的 subject 方),
                    # target=hit.query_id 对应全局库代表(query 方), 为未来 MCL 权重归一化预留。
                    source_length=hit.subject_length,
                    target_length=hit.query_length,
                )
            )

        if len(hit_by_cluster) == 0:
            # 路径①: 零簇命中 -> 创建新簇
            cluster_id = self._new_cluster_id()
            global_lib.add_new_cluster(cluster_id, rep_gene)
            self._cur_stats["n_new_clusters"] += 1
            self._publish(
                ClusterCreated(
                    timestamp=_now(),
                    payload={"cluster_id": cluster_id, "representative": rep_gene.gene_id},
                )
            )
            return

        if len(hit_by_cluster) == 1:
            # 路径②: 单簇命中
            (cluster_id, best_hit), = hit_by_cluster.items()
            # 高置信判定此前只看 identity, 改为 identity >= cutoff_ii 且 coverage >= cutoff_c的双条件判定, 避免 identity
            # 高但 coverage 很低的碎片匹配被误判为高置信。注意此处的 hit.coverage 是 AlignmentResult 的 bidirectional
            # property(min(query_cover, subject_cover)), 与 passes_inclusion_cutoff() 中按
            # self._cov_mode 计算的 coverage可能不同(当 cov_mode=1/2 时): 这是有意为之, 高置信判定采用更保守的双向 coverage, 避免在
            # cov_mode=1/2 下仅因单向 coverage达标就把一个实际上只单向覆盖的碎片匹配误判为高置信(并缓和默认 cutoff_c 由 0.0 改为 0.5
            # 后的影响)。
            if best_hit.identity >= self._cutoff_ii and best_hit.coverage >= self._cutoff_c:
                global_lib.add_member_only(cluster_id, rep_gene)
            else:
                cluster = global_lib.get_cluster(cluster_id)
                if len(cluster.representative_ids) < self._max_per_cluster:
                    global_lib.add_representative(cluster_id, rep_gene)
                    self._publish(
                        RepresentativeAdded(
                            timestamp=_now(),
                            payload={"cluster_id": cluster_id, "representative": rep_gene.gene_id},
                        )
                    )
                else:
                    global_lib.add_member_only(cluster_id, rep_gene)
            return

        # 路径③: 跨簇命中(>=2 簇)
        cluster_ids = list(hit_by_cluster.keys())
        # 同上, 路径③的高置信判定同样改为 identity >= cutoff_ii 且双向 coverage >= cutoff_c的双条件(hit.coverage 含义同上, 不随
        # cov_mode 变化)。
        any_cutoff_ii = any(
            hit.identity >= self._cutoff_ii and hit.coverage >= self._cutoff_c
            for hit in hit_by_cluster.values()
        )
        merged_id = self._new_cluster_id()
        # 每次跨簇命中记 1 次合并事件; 一次事件可吸收 >=2 个旧簇, 因此另记吸收的旧簇总数。
        # 净簇数变化 = n_new_clusters - (n_clusters_absorbed - n_merge_events)。
        self._cur_stats["n_merge_events"] += 1
        self._cur_stats["n_clusters_absorbed"] += len(cluster_ids)
        if any_cutoff_ii:
            global_lib.merge_clusters(cluster_ids, merged_id)
            global_lib.add_member_only(merged_id, rep_gene)
        else:
            global_lib.merge_clusters(cluster_ids, merged_id, new_representative=rep_gene)
        self._publish(
            ClusterMerged(
                timestamp=_now(),
                payload={
                    "merged_cluster_id": merged_id,
                    "source_cluster_ids": cluster_ids,
                    "triggered_by": rep_gene.gene_id,
                    "new_representative_added": not any_cutoff_ii,
                },
            )
        )

    def _new_cluster_id(self) -> str:
        cluster_id = f"global|cluster_{self._cluster_counter}"
        self._cluster_counter += 1
        return cluster_id

    def _publish(self, event: DomainEvent) -> None:
        if self._event_bus is not None:
            self._event_bus.publish(event)


def _now() -> datetime:
    return datetime.now()
