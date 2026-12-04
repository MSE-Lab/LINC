"""折叠式家族聚类(family_mode=collapsed)的折叠映射计算。

设计依据: docs/LINC_折叠式家族聚类设计方案.md(Q1~Q4)。

折叠对象:
    1. 全局成员: GlobalJoin 中以"仅成员"身份并入全局簇的局部代表, 且在
       `ssn_edges` 中与同簇某全局代表存在 identity >= cutoff_ii 且
       coverage >= cutoff_c 的边(高置信依附)。依附到 identity 最高的
       代表(并列时取 gene_id 字典序最小者, 保证确定性)。
       仅因代表数达上限而成为成员、但无高置信边的基因不折叠。
    2. 局部成员: 其所在局部簇的全部局部代表都已被折叠时, 该局部成员随
       局部代表一起折叠, 依附到其"最相似的已折叠局部代表"的锚点代表
       (无 pairwise 记录时取字典序最小的局部代表)。

`compute_collapse_details` 返回 `{被折叠基因 -> CollapseRecord}`(含锚点和依附证据),
`compute_collapse_map` 是其薄包装, 只返回 `{被折叠基因 -> 锚点全局代表}`。
锚点必为未被折叠的全局代表, 因此不存在依附链。
"""
from dataclasses import dataclass
from typing import Dict, Optional

from ..core.entities import GenomeIntraResult, IncrementalResult
from .hit_selection import best_hit_by_pair

KIND_GLOBAL_MEMBER = "global_member"
KIND_LOCAL_MEMBER = "local_member"


@dataclass(frozen=True)
class CollapseRecord:
    """单个被折叠基因的折叠记录。

    anchor: 锚点全局代表(未被折叠)。
    kind: `global_member`(凭 SSN 高置信边依附)或 `local_member`(随局部代表折叠)。
    identity / coverage: 依附证据。全局成员取证据边的值; 局部成员取与所经局部代表的最佳 hit,
        没有 pairwise 记录时为 None。
    via: 局部成员经由的局部代表基因 id; 全局成员为 None。
    """

    anchor: str
    kind: str
    identity: Optional[float] = None
    coverage: Optional[float] = None
    via: Optional[str] = None


def compute_collapse_map(
    join_result: IncrementalResult,
    intra_results: Dict[str, GenomeIntraResult],
    cutoff_ii: float,
    cutoff_c: float,
) -> Dict[str, str]:
    """计算折叠映射 `{被折叠基因: 锚点全局代表}`, 不修改任何输入对象。

    是 `compute_collapse_details` 的薄包装, 参数含义与选择规则见该函数。
    """
    details = compute_collapse_details(join_result, intra_results, cutoff_ii, cutoff_c)
    return {gene: record.anchor for gene, record in details.items()}


def compute_collapse_details(
    join_result: IncrementalResult,
    intra_results: Dict[str, GenomeIntraResult],
    cutoff_ii: float,
    cutoff_c: float,
) -> Dict[str, CollapseRecord]:
    """计算折叠记录 `{被折叠基因: CollapseRecord}`, 不修改任何输入对象。

    join_result: GlobalJoinStage 的结果, 提供现役全局簇和稀疏边。
    intra_results: 各基因组的局部结果, 用于局部成员的折叠。
    cutoff_ii / cutoff_c: 高置信依附阈值, 与 GlobalJoinStage 的高置信判据同口径。

    规则见模块 docstring: 全局成员依附 identity 最高的同簇全局代表(并列取 gene_id
    字典序最小); 局部成员仅在其局部簇全部代表都已折叠时, 随最相似的局部代表折叠。
    返回值的锚点必是未被折叠的全局代表, 因此不存在依附链。
    """
    gene_to_active_cluster: Dict[str, str] = {}
    global_reps = set()
    members_only = set()
    for cluster in join_result.global_lib.clusters:
        if not cluster.active:
            continue
        global_reps |= cluster.representative_ids
        members_only |= cluster.member_ids - cluster.representative_ids
        for gene_id in cluster.member_ids:
            gene_to_active_cluster[gene_id] = cluster.cluster_id

    # 全局成员 -> (-最佳 identity, 锚点代表, 证据边 coverage)
    best: Dict[str, tuple] = {}
    for edge in join_result.ssn_edges:
        if edge.identity < cutoff_ii or edge.coverage < cutoff_c:
            continue
        for member, rep in ((edge.source, edge.target), (edge.target, edge.source)):
            if member not in members_only or rep not in global_reps:
                continue
            if gene_to_active_cluster.get(member) != gene_to_active_cluster.get(rep):
                continue
            cand = (-edge.identity, rep, edge.coverage)
            if member not in best or cand < best[member]:
                best[member] = cand
    details: Dict[str, CollapseRecord] = {
        member: CollapseRecord(
            anchor=cand[1],
            kind=KIND_GLOBAL_MEMBER,
            identity=-cand[0],
            coverage=cand[2],
        )
        for member, cand in best.items()
    }

    # 局部成员: 所有局部代表均被折叠时才折叠
    for intra in intra_results.values():
        pair_hit: Optional[Dict[frozenset, object]] = None
        for local_cluster in intra.local_clusters:
            if local_cluster.is_orphan:
                continue
            reps = sorted(local_cluster.representative_ids)
            if not reps or any(r not in details for r in reps):
                continue
            if pair_hit is None:
                # 与 Stage 2/SSN 共用最佳 hit 规则; identity 相同时由 coverage/bitscore/字典序打破平局。
                pair_hit = best_hit_by_pair(intra.pairwise_hits)
            for member in sorted(local_cluster.member_ids - set(reps)):
                best_rep = min(
                    reps,
                    key=lambda r: (
                        -(pair_hit[frozenset((r, member))].identity
                          if frozenset((r, member)) in pair_hit else -1.0),
                        r,
                    ),
                )
                hit = pair_hit.get(frozenset((best_rep, member)))
                details[member] = CollapseRecord(
                    anchor=details[best_rep].anchor,
                    kind=KIND_LOCAL_MEMBER,
                    identity=hit.identity if hit is not None else None,
                    coverage=hit.coverage if hit is not None else None,
                    via=best_rep,
                )
    return details
