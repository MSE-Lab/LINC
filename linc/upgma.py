"""
Exact Gene-Weighted Nearest-Neighbor Chain (NNC) Sparse UPGMA,
cross-process deterministic CC merge-tree caching, and sub-second tree recutting.
"""

from __future__ import annotations

import collections
import hashlib
import struct
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

from . import DEFAULT_MIN_SIM

Edge = Tuple[int, int, float]
MergeRecord = Tuple[float, int, int]          # (sim, rep_u_idx, rep_v_idx)
CachedMergeRecord = Tuple[float, str, str]    # (sim, rep_u_hash, rep_v_hash)
CCCache = Dict[bytes, List[CachedMergeRecord]]


@dataclass(slots=True)
class ClusterStats:
    """Summary statistics from connected-component NNC-UPGMA execution."""

    n_components: int = 0
    n_reused_components: int = 0
    n_multi_nodes: int = 0
    n_reused_nodes: int = 0
    n_merges: int = 0


def nnc_upgma_component(
    node_weights: Sequence[int],
    edges: Sequence[Edge],
    min_sim: float = DEFAULT_MIN_SIM,
) -> List[MergeRecord]:
    """
    Exact gene-weighted Nearest-Neighbor Chain (Benzecri/Murtagh) Sparse UPGMA.

    Nodes 0..k-1 MUST already be ordered canonically (e.g., by `seq_hash`).
    Breaking similarity ties by smallest canonical representative index guarantees:
      1. Zero tie cycles in the nearest-neighbor chain.
      2. Bit-for-bit equivalence to standard heap-based sparse UPGMA.
      3. Input-order invariance and O(E log V) amortized adjacency merges.
    """
    k = len(node_weights)
    if k <= 1 or not edges:
        return []
    if k == 2:
        best_w = max((w for u, v, w in edges if u != v), default=0.0)
        return [(best_w, 0, 1)] if best_w >= min_sim else []

    size = list(node_weights)
    rep = list(range(k))  # minimum canonical local index in each active cluster

    adj: List[Dict[int, float]] = [{} for _ in range(k)]
    for u, v, w in edges:
        if u == v or w <= 0.0:
            continue
        weighted_sum = w * size[u] * size[v]
        if weighted_sum > adj[u].get(v, 0.0):
            adj[u][v] = weighted_sum
            adj[v][u] = weighted_sum

    active = set(range(k))
    merges: List[MergeRecord] = []
    chain: List[int] = []

    while active:
        if not chain:
            u = next(iter(active))
            if not adj[u]:
                active.remove(u)
                continue
            chain.append(u)

        curr = chain[-1]
        ac = adj[curr]
        if not ac:
            chain.pop()
            active.discard(curr)
            continue

        sc = size[curr]
        best_sim = -1.0
        best_rep = k + 1
        best_nb = -1
        for nb, w_sum in ac.items():
            sim = w_sum / (sc * size[nb])
            r_nb = rep[nb]
            if sim > best_sim or (sim == best_sim and r_nb < best_rep):
                best_sim = sim
                best_rep = r_nb
                best_nb = nb

        if best_sim < min_sim:
            # By UPGMA reducibility, similarities can only decrease after merges,
            # so `curr` can never participate in any merge >= min_sim.
            chain.pop()
            active.discard(curr)
            for nb in list(ac.keys()):
                del adj[nb][curr]
            ac.clear()
            continue

        if len(chain) >= 2 and best_nb == chain[-2]:
            u = chain.pop()
            v = chain.pop()
            ru, rv = rep[u], rep[v]
            if ru < rv:
                merges.append((best_sim, ru, rv))
                merged_rep = ru
            else:
                merges.append((best_sim, rv, ru))
                merged_rep = rv

            # Small-to-large adjacency merge
            if len(adj[u]) >= len(adj[v]):
                dst, src = u, v
            else:
                dst, src = v, u

            adj_dst = adj[dst]
            adj_src = adj[src]
            adj_dst.pop(src, None)
            adj_src.pop(dst, None)

            for nb, w_sn in adj_src.items():
                adj_nb = adj[nb]
                del adj_nb[src]
                new_w = adj_dst.get(nb, 0.0) + w_sn
                adj_dst[nb] = new_w
                adj_nb[dst] = new_w

            adj_src.clear()
            size[dst] += size[src]
            rep[dst] = merged_rep
            active.discard(src)
        else:
            chain.append(best_nb)

    merges.sort(key=lambda m: (-m[0], m[1], m[2]))
    return merges


def fingerprint_component(
    comp_hashes: Sequence[str],
    comp_weights: Sequence[int],
    comp_edges: Sequence[Edge],
) -> bytes:
    """
    Deterministic cross-process 128-bit BLAKE2b fingerprint for a connected component.
    `comp_hashes` must already be sorted in canonical ascending order.
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(struct.pack("<I", len(comp_hashes)))
    for sh, w in zip(comp_hashes, comp_weights):
        h.update(sh.encode("ascii"))
        h.update(struct.pack("<I", w))
    canonical_edges = sorted(
        (
            (a, b, int(round(w * 1_000_000)))
            if a < b
            else (b, a, int(round(w * 1_000_000)))
        )
        for a, b, w in comp_edges
    )
    h.update(struct.pack("<I", len(canonical_edges)))
    for a, b, mw in canonical_edges:
        h.update(struct.pack("<III", a, b, mw))
    return h.digest()


def cluster_graph(
    seq_hashes: Sequence[str],
    node_weights: Sequence[int],
    edges: Iterable[Edge],
    prev_cc_cache: CCCache | None = None,
    min_sim: float = DEFAULT_MIN_SIM,
) -> Tuple[List[MergeRecord], CCCache, ClusterStats]:
    """
    Decompose the similarity graph into connected components (edges >= min_sim),
    reuse cached NNC-UPGMA merge trees for unchanged CCs, and compute only new/changed CCs.
    """
    n = len(seq_hashes)
    edge_list = [(u, v, w) for u, v, w in edges if u != v and w > 0.0]

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v, w in edge_list:
        if w >= min_sim:
            ru, rv = find(u), find(v)
            if ru != rv:
                if ru < rv:
                    parent[rv] = ru
                else:
                    parent[ru] = rv

    comp_nodes: Dict[int, List[int]] = collections.defaultdict(list)
    for i in range(n):
        comp_nodes[find(i)].append(i)

    # Sort nodes within each CC by seq_hash so local index 0..k-1 is strictly canonical
    local_idx = [0] * n
    for root, nodes in comp_nodes.items():
        if len(nodes) > 1:
            nodes.sort(key=lambda idx: seq_hashes[idx])
            for li, g_idx in enumerate(nodes):
                local_idx[g_idx] = li

    comp_edges: Dict[int, List[Edge]] = collections.defaultdict(list)
    for u, v, w in edge_list:
        ru = find(u)
        if ru == find(v) and len(comp_nodes[ru]) > 1:
            comp_edges[ru].append((local_idx[u], local_idx[v], w))

    hash_to_idx = {sh: i for i, sh in enumerate(seq_hashes)}
    new_cache: CCCache = {}
    all_merges: List[MergeRecord] = []
    stats = ClusterStats()

    for root, nodes in comp_nodes.items():
        if len(nodes) <= 1:
            continue
        stats.n_components += 1
        stats.n_multi_nodes += len(nodes)
        ce = comp_edges[root]
        c_hashes = [seq_hashes[i] for i in nodes]
        c_weights = [node_weights[i] for i in nodes]
        fp = fingerprint_component(c_hashes, c_weights, ce)

        if prev_cc_cache is not None and fp in prev_cc_cache:
            cached = prev_cc_cache[fp]
            for sim, ha, hb in cached:
                ia, ib = hash_to_idx[ha], hash_to_idx[hb]
                all_merges.append((sim, ia, ib) if ia < ib else (sim, ib, ia))
            new_cache[fp] = cached
            stats.n_reused_components += 1
            stats.n_reused_nodes += len(nodes)
        else:
            local_merges = nnc_upgma_component(c_weights, ce, min_sim=min_sim)
            cached_rec: List[CachedMergeRecord] = []
            for sim, lu, lv in local_merges:
                gu, gv = nodes[lu], nodes[lv]
                all_merges.append((sim, gu, gv) if gu < gv else (sim, gv, gu))
                ha, hb = c_hashes[lu], c_hashes[lv]
                cached_rec.append((sim, ha, hb) if ha < hb else (sim, hb, ha))
            new_cache[fp] = cached_rec

    all_merges.sort(key=lambda m: (-m[0], m[1], m[2]))
    stats.n_merges = len(all_merges)
    return all_merges, new_cache, stats


def cut_merges_to_families(
    merges: Sequence[MergeRecord],
    unique_members: Sequence[Sequence[str]],
    resolution: float,
) -> List[List[str]]:
    """
    Horizontally cut a saved NNC-UPGMA merge tree at `resolution` and expand
    unique sequences back to all original gene IDs.

    Returns deterministically ordered families (largest first, then lexicographically).
    """
    n = len(unique_members)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for sim, u, v in merges:
        if sim < resolution:
            continue
        ru, rv = find(u), find(v)
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv

    groups: Dict[int, List[str]] = collections.defaultdict(list)
    for idx, members in enumerate(unique_members):
        groups[find(idx)].extend(members)

    families: List[List[str]] = []
    for genes in groups.values():
        genes.sort()
        families.append(genes)

    families.sort(key=lambda fam: (-len(fam), fam[0]))
    return families
