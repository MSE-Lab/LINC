"""
Zero-Clock Occam Similarity Graph (M3c_rmin07_CosSqrt_clad):
  1. Multi-genome species-pair reciprocal relative ratio r_u, r_v (zero global params)
  2. One-line cladistic same-species in-paralog rule
  3. Reciprocal hard cutoff min(r_u, r_v) >= 0.7
  4. Zero-hyperparameter 1-step self-inclusive shared-neighbor Cosine reweighting
"""

from __future__ import annotations

import math
from typing import Dict, FrozenSet, Iterable, List, Sequence, Tuple

from . import DEFAULT_RMIN_CUTOFF

Edge = Tuple[int, int, float]
_MIN_WEIGHT = 1e-4


def build_reciprocal_relative_graph(
    n: int,
    node_species: Sequence[FrozenSet[int]],
    bsr_edges: Iterable[Edge],
    rmin_cutoff: float = DEFAULT_RMIN_CUTOFF,
) -> List[Edge]:
    """
    Transform raw undirected BSR edges into reciprocal relative similarity edges.

    Properties:
      - Zero molecular clock and zero global parameters.
      - Historical species pairs remain 100% invariant when new genomes are appended.
      - Unanchored same-species in-paralogs use a relative fallback threshold
        based on their strongest same-species hit.
      - Deterministic tie-breaking via canonical integer node indices (sorted by seq_hash).
    """
    edge_list: List[Edge] = [
        (u, v, w) for u, v, w in bsr_edges if u != v and w > 0.0
    ]
    if not edge_list:
        return []

    # 1. Best cross-species hit per (node, other_species)
    best_other: Dict[Tuple[int, int], float] = {}
    best_partner: Dict[Tuple[int, int], int] = {}
    best_same = [0.0] * n

    for u, v, w in edge_list:
        su = node_species[u]
        sv = node_species[v]
        if len(su) == 1 and su == sv:
            if w > best_same[u]:
                best_same[u] = w
            if w > best_same[v]:
                best_same[v] = w
            continue
        for b in sv:
            if b in su:
                continue
            key = (u, b)
            prev = best_other.get(key, 0.0)
            if w > prev or (w == prev and v < best_partner[key]):
                best_other[key] = w
                best_partner[key] = v
        for a in su:
            if a in sv:
                continue
            key = (v, a)
            prev = best_other.get(key, 0.0)
            if w > prev or (w == prev and u < best_partner[key]):
                best_other[key] = w
                best_partner[key] = u

    # 2. Cladistic anchors for single-genome same-species in-paralogs
    min_rbh = [math.inf] * n
    max_cross = [1.0 if len(node_species[u]) > 1 else 0.0 for u in range(n)]
    min_best_cross = [math.inf] * n

    for (u, _b), w in best_other.items():
        if w > max_cross[u]:
            max_cross[u] = w
        if w < min_best_cross[u]:
            min_best_cross[u] = w
        v = best_partner[(u, _b)]
        sv = node_species[v]
        for a in node_species[u]:
            if a not in sv and best_partner.get((v, a)) == u:
                if w < min_rbh[u]:
                    min_rbh[u] = w
                if w < min_rbh[v]:
                    min_rbh[v] = w
                break

    same_threshold = [0.0] * n
    reference = [0.0] * n
    for u in range(n):
        if min_rbh[u] < math.inf:
            same_threshold[u] = min_rbh[u]
        elif min_best_cross[u] < math.inf:
            same_threshold[u] = min_best_cross[u]
        else:
            same_threshold[u] = rmin_cutoff * best_same[u]
        reference[u] = max_cross[u] if min_best_cross[u] < math.inf else best_same[u]

    # 3. Score & prune edges
    out: List[Edge] = []
    for u, v, bsr in edge_list:
        su = node_species[u]
        sv = node_species[v]
        if len(su) == 1 and su == sv:
            if bsr >= same_threshold[u] or bsr >= same_threshold[v]:
                denom = math.sqrt(max(1e-9, max(bsr, reference[u]) * max(bsr, reference[v])))
                wt = min(1.0, bsr / denom)
                if wt >= _MIN_WEIGHT:
                    out.append((u, v, wt))
            continue

        ru_sum = 0.0
        for b in sv:
            bu = 1.0 if b in su else best_other.get((u, b), bsr)
            ru_sum += min(1.0, bsr / max(1e-9, bu))
        ru = ru_sum / len(sv)

        rv_sum = 0.0
        for a in su:
            bv = 1.0 if a in sv else best_other.get((v, a), bsr)
            rv_sum += min(1.0, bsr / max(1e-9, bv))
        rv = rv_sum / len(su)

        if (ru if ru < rv else rv) < rmin_cutoff:
            continue

        wt = math.sqrt(ru * rv)
        if wt >= _MIN_WEIGHT:
            out.append((u, v, wt))

    return out


def cosine_reweight(n: int, edges: Iterable[Edge]) -> List[Edge]:
    """
    Zero-hyperparameter 1-step self-inclusive shared-neighbor Cosine reweighting:
      w'(u, v) = sqrt(w0(u, v) * cos(u, v)),
    where diagonal self-weight = 1.0 suppresses domain-fusion and chimera bridges.
    """
    adj: List[Dict[int, float]] = [{} for _ in range(n)]
    for u, v, w in edges:
        if u == v or w <= 0.0:
            continue
        if w > adj[u].get(v, 0.0):
            adj[u][v] = w
            adj[v][u] = w

    norm = [math.sqrt(1.0 + sum(w * w for w in adj[u].values())) for u in range(n)]

    out: List[Edge] = []
    for u in range(n):
        au = adj[u]
        if not au:
            continue
        nu = norm[u]
        for v, wuv in au.items():
            if u >= v:
                continue
            av = adj[v]
            if len(au) <= len(av):
                dot = 2.0 * wuv + sum(wuk * av[k] for k, wuk in au.items() if k in av)
            else:
                dot = 2.0 * wuv + sum(wvk * au[k] for k, wvk in av.items() if k in au)
            cos = min(1.0, dot / (nu * norm[v]))
            nw = math.sqrt(wuv * cos)
            if nw >= _MIN_WEIGHT:
                out.append((u, v, nw))
    return out


def build_similarity_graph(
    n: int,
    node_species: Sequence[FrozenSet[int]],
    bsr_edges: Iterable[Edge],
    rmin_cutoff: float = DEFAULT_RMIN_CUTOFF,
) -> List[Edge]:
    """Build the complete M3c_rmin07_CosSqrt_clad similarity graph from raw BSR edges."""
    w0 = build_reciprocal_relative_graph(n, node_species, bsr_edges, rmin_cutoff=rmin_cutoff)
    if not w0:
        return []
    return cosine_reweight(n, w0)
