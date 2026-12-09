"""Unit tests verifying exact NNC-UPGMA == Naive UPGMA equivalence, tie safety, and CC caching."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Set, Tuple

from linc.upgma import (
    cluster_graph,
    cut_merges_to_families,
    fingerprint_component,
    nnc_upgma_component,
)


def _naive_exact_upgma(
    node_weights: List[int],
    edges: List[Tuple[int, int, float]],
    min_sim: float = 0.01,
) -> List[Tuple[float, int, int]]:
    """Independent O(k^3) reference implementation of gene-weighted average linkage UPGMA."""
    k = len(node_weights)
    w_mat: Dict[Tuple[int, int], float] = {}
    for u, v, w in edges:
        if u == v or w <= 0.0:
            continue
        a, b = (u, v) if u < v else (v, u)
        ws = w * node_weights[a] * node_weights[b]
        if ws > w_mat.get((a, b), 0.0):
            w_mat[(a, b)] = ws

    clusters: Dict[int, Set[int]] = {i: {i} for i in range(k)}
    sizes: Dict[int, int] = {i: node_weights[i] for i in range(k)}
    merges: List[Tuple[float, int, int]] = []

    while len(clusters) > 1:
        keys = sorted(clusters.keys())
        best_sim = -1.0
        best_pair = (-1, -1)
        for i in range(len(keys)):
            a = keys[i]
            for j in range(i + 1, len(keys)):
                b = keys[j]
                ws = w_mat.get((a, b), 0.0)
                if ws <= 0.0:
                    continue
                sim = ws / (sizes[a] * sizes[b])
                if sim > best_sim or (sim == best_sim and (a, b) < best_pair):
                    best_sim = sim
                    best_pair = (a, b)
        if best_sim < min_sim:
            break
        a, b = best_pair
        merges.append((best_sim, a, b))
        for c in list(clusters.keys()):
            if c == a or c == b:
                continue
            w_ac = w_mat.pop((min(a, c), max(a, c)), 0.0)
            w_bc = w_mat.pop((min(b, c), max(b, c)), 0.0)
            if w_ac + w_bc > 0.0:
                w_mat[(min(a, c), max(a, c))] = w_ac + w_bc
        w_mat.pop((a, b), None)
        clusters[a] |= clusters.pop(b)
        sizes[a] += sizes.pop(b)

    merges.sort(key=lambda m: (-m[0], m[1], m[2]))
    return merges


def test_nnc_matches_naive_exact_upgma_across_random_weighted_graphs() -> None:
    rng = random.Random(2026)
    for trial in range(25):
        k = rng.randint(4, 18)
        weights = [rng.randint(1, 5) for _ in range(k)]
        edges: List[Tuple[int, int, float]] = []
        for u in range(k):
            for v in range(u + 1, k):
                if rng.random() < 0.35:
                    # Include both weak (< min_sim) and strong edges + occasional exact ties
                    w = rng.choice([0.005, 0.2, 0.5, 0.8]) if rng.random() < 0.3 else rng.random()
                    edges.append((u, v, w))

        ref = _naive_exact_upgma(weights, edges, min_sim=0.05)
        got = nnc_upgma_component(weights, edges, min_sim=0.05)

        assert len(got) == len(ref), f"trial {trial}: merge count mismatch"
        for (s1, u1, v1), (s2, u2, v2) in zip(got, ref):
            assert math.isclose(s1, s2, rel_tol=1e-11, abs_tol=1e-12), f"trial {trial}"

        # Exact identical partitions at every resolution threshold
        members = [[f"g{i}_{m}" for m in range(weights[i])] for i in range(k)]
        for res in (0.05, 0.15, 0.35, 0.60, 0.90):
            assert cut_merges_to_families(got, members, res) == cut_merges_to_families(
                ref, members, res
            )


def test_nnc_terminates_deterministically_on_equal_weight_tie_cycles() -> None:
    # C3, C4, C5, and K4 with all equal edge weights
    for k in (3, 4, 5):
        cycle_edges = [(i, (i + 1) % k, 0.8) for i in range(k)]
        merges = nnc_upgma_component([1] * k, cycle_edges, min_sim=0.01)
        assert len(merges) == k - 1
        assert merges == _naive_exact_upgma([1] * k, cycle_edges, min_sim=0.01)


def test_cc_cache_reuses_unchanged_components_only() -> None:
    hashes = [f"h{i:04d}" for i in range(6)]
    weights = [1, 2, 1, 1, 1, 1]
    # CC1 = {0, 1, 2}, CC2 = {3, 4, 5}
    edges = [(0, 1, 0.9), (1, 2, 0.8), (3, 4, 0.85), (4, 5, 0.75)]

    m1, cache1, s1 = cluster_graph(hashes, weights, edges, prev_cc_cache=None, min_sim=0.01)
    assert s1.n_components == 2
    assert s1.n_reused_components == 0

    # Append a new node 6 attached ONLY to CC2 -> CC1 must be 100% cache-reused!
    hashes2 = hashes + ["h0006"]
    weights2 = weights + [1]
    edges2 = edges + [(5, 6, 0.82)]

    m2, cache2, s2 = cluster_graph(hashes2, weights2, edges2, prev_cc_cache=cache1, min_sim=0.01)
    assert s2.n_components == 2
    assert s2.n_reused_components == 1
    assert s2.n_reused_nodes == 3

    # Must match fresh run with zero cache bit-for-bit
    m_fresh, _, _ = cluster_graph(hashes2, weights2, edges2, prev_cc_cache=None, min_sim=0.01)
    assert m2 == m_fresh
    assert len(cache2) == 2

    # Fingerprint is strictly cross-call deterministic
    fp1 = fingerprint_component(["a", "b"], [1, 2], [(0, 1, 0.75)])
    fp2 = fingerprint_component(["a", "b"], [1, 2], [(1, 0, 0.75)])
    assert fp1 == fp2


def test_recut_monotonicity_and_gene_conservation() -> None:
    merges = [(0.9, 0, 1), (0.6, 2, 3), (0.2, 0, 2)]
    members = [["g0a", "g0b"], ["g1"], ["g2"], ["g3"], ["g4"]]
    f_coarse = cut_merges_to_families(merges, members, resolution=0.1)
    f_mid = cut_merges_to_families(merges, members, resolution=0.5)
    f_fine = cut_merges_to_families(merges, members, resolution=0.95)

    assert len(f_coarse) == 2  # {g0a,g0b,g1,g2,g3}, {g4}
    assert len(f_mid) == 3     # {g0a,g0b,g1}, {g2,g3}, {g4}
    assert len(f_fine) == 5    # all unique nodes separate (identical g0a/g0b stay together!)
    assert ["g0a", "g0b"] in f_fine
    for fams in (f_coarse, f_mid, f_fine):
        flat = [g for fam in fams for g in fam]
        assert sorted(flat) == ["g0a", "g0b", "g1", "g2", "g3", "g4"]
