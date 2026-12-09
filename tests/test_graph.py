"""Unit tests for the Zero-Clock Occam similarity graph (M3c_rmin07_CosSqrt_clad)."""

from __future__ import annotations

import math

from linc.graph import (
    build_reciprocal_relative_graph,
    build_similarity_graph,
    cosine_reweight,
)


def _edge_dict(edges: list[tuple[int, int, float]]) -> dict[tuple[int, int], float]:
    return {(min(u, v), max(u, v)): w for u, v, w in edges}


def test_rmin_cutoff_prunes_weak_and_asymmetric_paralogs() -> None:
    # Species 0: node 0; Species 1: node 1 (ortholog, BSR=0.8), node 2 (weak paralog, BSR=0.4)
    # Species 1 also has node 3 whose only hit in sp0 is node 0 with BSR=0.3 (asymmetric!)
    nsp = [frozenset({0}), frozenset({1}), frozenset({1}), frozenset({1})]
    raw = [
        (0, 1, 0.8),  # r0 = 1.0, r1 = 1.0 -> keep (1.0)
        (0, 2, 0.4),  # r0 = 0.5, r2 = 1.0 -> rmin = 0.5 < 0.7 -> prune
        (0, 3, 0.3),  # r0 = 0.375, r3 = 1.0 -> rmin = 0.375 < 0.7 -> prune
    ]
    g = _edge_dict(build_reciprocal_relative_graph(4, nsp, raw, rmin_cutoff=0.7))
    assert set(g.keys()) == {(0, 1)}
    assert math.isclose(g[(0, 1)], 1.0)


def test_multigenome_mean_ratio_does_not_inflate_paralogs() -> None:
    # Node 0 is identical across sp0 & sp1; Node 1 is in sp1 (BSR=0.5 to node 0);
    # Node 2 is in sp2 (BSR=0.8 to node 0 and BSR=0.8 to node 1).
    # For edge (0, 1): su={0,1}, sv={1}. Since b=1 in su, bu=1.0 -> r_u = 0.5/1.0 = 0.5 < 0.7 -> PRUNED!
    nsp = [frozenset({0, 1}), frozenset({1}), frozenset({2})]
    raw = [(0, 1, 0.5), (0, 2, 0.8), (1, 2, 0.8)]
    g = _edge_dict(build_reciprocal_relative_graph(3, nsp, raw, rmin_cutoff=0.7))
    assert (0, 1) not in g
    assert (0, 2) in g and (1, 2) in g


def test_cladistic_same_species_inparalog_vs_outparalog() -> None:
    # sp0: nodes 0, 1 (recent in-paralog, BSR=0.90), node 2 (ancient out-paralog, BSR=0.40)
    # sp1: node 3 (RBH of node 0 with BSR=0.75)
    nsp = [frozenset({0}), frozenset({0}), frozenset({0}), frozenset({1})]
    raw = [
        (0, 3, 0.75),  # RBH: min_rbh[0] = 0.75
        (0, 1, 0.90),  # same-species >= min_rbh[0] -> KEPT
        (0, 2, 0.40),  # same-species < min_rbh[0] -> PRUNED
    ]
    g = _edge_dict(build_reciprocal_relative_graph(4, nsp, raw, rmin_cutoff=0.7))
    assert (0, 3) in g
    assert (0, 1) in g
    assert (0, 2) not in g


def test_species_specific_inparalog_without_cross_species_anchor_is_retained() -> None:
    nsp = [frozenset({0}), frozenset({0})]
    raw = [(0, 1, 0.9)]

    g = _edge_dict(build_reciprocal_relative_graph(2, nsp, raw, rmin_cutoff=0.7))

    assert set(g) == {(0, 1)}
    assert math.isclose(g[(0, 1)], 1.0)


def test_single_genome_weak_inparalog_edge_is_still_pruned() -> None:
    nsp = [frozenset({0}), frozenset({0}), frozenset({0})]
    raw = [(0, 1, 0.9), (0, 2, 0.5)]

    g = _edge_dict(build_reciprocal_relative_graph(3, nsp, raw, rmin_cutoff=0.7))

    assert set(g) == {(0, 1)}


def test_same_species_edge_with_cross_species_anchors_keeps_existing_weight() -> None:
    nsp = [frozenset({0}), frozenset({0}), frozenset({1}), frozenset({1}), frozenset({0})]
    raw = [
        (0, 1, 0.8),
        (0, 2, 0.7),
        (1, 2, 0.8),
        (0, 3, 0.95),
        (1, 3, 0.85),
        (4, 2, 0.9),
        (4, 3, 1.0),
    ]

    g = _edge_dict(build_reciprocal_relative_graph(5, nsp, raw, rmin_cutoff=0.7))

    assert math.isclose(g[(0, 1)], 0.8 / math.sqrt(0.95 * 0.85), rel_tol=0.0, abs_tol=1e-12)


def test_cosine_reweight_suppresses_chimera_bridge() -> None:
    # Two 4-cliques {0,1,2,3} and {4,5,6,7} with weight 1.0, joined by one bridge (3, 4) of weight 1.0
    edges = []
    for clique in ((0, 1, 2, 3), (4, 5, 6, 7)):
        for i in range(len(clique)):
            for j in range(i + 1, len(clique)):
                edges.append((clique[i], clique[j], 1.0))
    edges.append((3, 4, 1.0))

    rew = _edge_dict(cosine_reweight(8, edges))
    internal_w = rew[(0, 1)]
    bridge_w = rew[(3, 4)]
    assert internal_w > 0.95
    assert bridge_w < 0.65  # single shared-domain bridge strongly damped vs clique edges


def test_zero_global_parameter_invariance_on_unrelated_species() -> None:
    # Family A in sp0, sp1, sp2
    nsp_a = [frozenset({0}), frozenset({1}), frozenset({2})]
    raw_a = [(0, 1, 0.85), (1, 2, 0.80), (0, 2, 0.72)]
    g_before = _edge_dict(build_similarity_graph(3, nsp_a, raw_a))

    # Append completely unrelated Family B in sp3, sp4 with very different divergence (0.20)
    nsp_ab = nsp_a + [frozenset({3}), frozenset({4})]
    raw_ab = raw_a + [(3, 4, 0.20)]
    g_after = _edge_dict(build_similarity_graph(5, nsp_ab, raw_ab))

    for edge, w in g_before.items():
        assert math.isclose(g_after[edge], w, rel_tol=0.0, abs_tol=1e-12)
