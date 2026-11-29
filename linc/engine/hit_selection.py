"""同一对无序基因多条 hit 的统一取舍规则。

代码深度检查问题9(2026-11-29 与用户确认): 同一对基因 A/B 可能同时有
A->B 与 B->A 两条 hit, 且数值不对称。此前 IntraGenomeStage(后写覆盖)、
SSNBuilderStage(`setdefault` 先写为准)、collapse(只比 identity)三处取法
各异, 导致同一对基因在不同环节用到不同的 hit。现统一为: 每对无序基因只取
一条"最佳 hit", 比较顺序:

    1. identity 较大者优先(与 collapse.py 原口径一致);
    2. identity 相同, coverage(`AlignmentResult.coverage`, 双向取小)较大者优先;
    3. 仍相同, bitscore 较大者优先;
    4. 仍相同, `(query_id, subject_id)` 字典序较小者优先, 保证完全确定,
       结果与输入 hit 的先后顺序无关。

本模块只放纯函数, 不依赖 ports, 不改变 `pairwise_hits` 的持久化内容。
"""
from typing import Dict, Iterable, Tuple

from ..core.entities import AlignmentResult


def hit_rank_key(hit: AlignmentResult) -> Tuple[float, float, float, str, str]:
    """hit 的排序键, 值越小越优。"""
    return (-hit.identity, -hit.coverage, -hit.bitscore, hit.query_id, hit.subject_id)


def best_hit_by_pair(
    hits: Iterable[AlignmentResult],
) -> Dict[frozenset, AlignmentResult]:
    """对每对无序基因 `frozenset({query_id, subject_id})` 只保留最佳 hit。"""
    best: Dict[frozenset, AlignmentResult] = {}
    for hit in hits:
        key = frozenset((hit.query_id, hit.subject_id))
        current = best.get(key)
        if current is None or hit_rank_key(hit) < hit_rank_key(current):
            best[key] = hit
    return best
