"""`linc/engine/collapse.py` 与 FamilyRefineStage 折叠展开逻辑的单元测试。

使用手工构造的夹具, 不依赖外部 mcl/比对工具。
"""
from typing import List, Set

import networkx as nx

from linc.core.entities import (
    AlignmentResult,
    Cluster,
    CompleteSSN,
    GenomeIntraResult,
    GlobalRepresentativeLibrary,
    IncrementalResult,
    LocalCluster,
    SSNEdge,
)
from linc.engine.collapse import (
    KIND_GLOBAL_MEMBER,
    KIND_LOCAL_MEMBER,
    CollapseRecord,
    compute_collapse_details,
    compute_collapse_map,
)
from linc.engine.family_refine_stage import FamilyRefineStage


class _OneClusterPerComponent:
    def cluster(self, graph: nx.Graph, **params) -> List[Set[str]]:
        return [set(c) for c in nx.connected_components(graph)]

    def cleanup(self, index_id=None) -> None:
        return None


def _edge(a, b, identity=0.9, coverage=0.9):
    return SSNEdge(source=a, target=b, identity=identity, coverage=coverage, bitscore=100.0)


def _join(clusters, edges):
    lib = GlobalRepresentativeLibrary(clusters=clusters)
    return IncrementalResult(global_lib=lib, ssn_edges=set(edges))


def test_global_member_collapsed_to_highest_identity_rep():
    # 簇 c1 有两个代表 R1/R2, 成员 M 与两者都高相似, 依附 identity 更高的 R2
    cluster = Cluster(
        cluster_id="c1",
        representative_ids={"R1", "R2"},
        member_ids={"R1", "R2", "M"},
    )
    join = _join([cluster], [_edge("M", "R1", 0.85), _edge("M", "R2", 0.95)])
    result = compute_collapse_map(join, {}, cutoff_ii=0.8, cutoff_c=0.5)
    assert result == {"M": "R2"}


def test_low_identity_or_low_coverage_member_not_collapsed():
    cluster = Cluster(
        cluster_id="c1",
        representative_ids={"R1"},
        member_ids={"R1", "M1", "M2"},
    )
    join = _join(
        [cluster],
        [_edge("M1", "R1", identity=0.7), _edge("M2", "R1", identity=0.95, coverage=0.3)],
    )
    assert compute_collapse_map(join, {}, 0.8, 0.5) == {}


def test_inactive_cluster_ignored():
    cluster = Cluster(
        cluster_id="c1", representative_ids={"R1"},
        member_ids={"R1", "M"}, active=False,
    )
    join = _join([cluster], [_edge("M", "R1")])
    assert compute_collapse_map(join, {}, 0.8, 0.5) == {}


def test_local_members_follow_collapsed_local_representative():
    cluster = Cluster(
        cluster_id="c1", representative_ids={"R"}, member_ids={"R", "L"},
    )
    join = _join([cluster], [_edge("L", "R", 0.9)])
    # L 是局部代表(已折叠), X 是 L 的局部成员
    intra = GenomeIntraResult(
        genome_id="g",
        local_clusters=[
            LocalCluster(cluster_id="lc", member_ids={"L", "X"}, representative_ids=["L"]),
        ],
    )
    result = compute_collapse_map(join, {"g": intra}, 0.8, 0.5)
    assert result == {"L": "R", "X": "R"}


def test_local_members_not_collapsed_if_any_local_rep_not_collapsed():
    cluster = Cluster(
        cluster_id="c1", representative_ids={"R", "L2"}, member_ids={"R", "L1", "L2"},
    )
    join = _join([cluster], [_edge("L1", "R", 0.9)])
    intra = GenomeIntraResult(
        genome_id="g",
        local_clusters=[
            LocalCluster(
                cluster_id="lc", member_ids={"L1", "L2", "X"},
                representative_ids=["L1", "L2"],
            ),
        ],
    )
    result = compute_collapse_map(join, {"g": intra}, 0.8, 0.5)
    assert result == {"L1": "R"}


def test_local_member_tie_break_is_lexicographic_with_prefix_ids():
    # identity 并列(无 pairwise 记录)时取字典序最小的局部代表: "g|1" 是 "g|10" 的前缀, 应选 "g|1"
    cluster = Cluster(
        cluster_id="c1", representative_ids={"R1", "R2"},
        member_ids={"R1", "R2", "g|1", "g|10"},
    )
    join = _join([cluster], [_edge("g|1", "R1", 0.9), _edge("g|10", "R2", 0.9)])
    intra = GenomeIntraResult(
        genome_id="g",
        local_clusters=[
            LocalCluster(
                cluster_id="lc", member_ids={"g|1", "g|10", "X"},
                representative_ids=["g|1", "g|10"],
            ),
        ],
    )
    result = compute_collapse_map(join, {"g": intra}, 0.8, 0.5)
    assert result["X"] == "R1"


def test_local_member_anchor_uses_best_hit_identity_for_asymmetric_pairs():
    # 局部成员依附"最相似"的局部代表时,
    # 同一对基因两个方向的 hit 取最佳 hit(identity 较大者), 与 hit 先后顺序无关。
    # X 与 L1 的最佳 identity=0.9(另一方向仅 0.5), 与 L2 为 0.7 => 应依附 L1 的锚点 R1。
    cluster = Cluster(
        cluster_id="c1", representative_ids={"R1", "R2"},
        member_ids={"R1", "R2", "L1", "L2"},
    )
    join = _join([cluster], [_edge("L1", "R1", 0.9), _edge("L2", "R2", 0.9)])

    def _hit(q, s, identity):
        return AlignmentResult(
            query_id=q, subject_id=s, identity=identity,
            query_cover=0.9, subject_cover=0.9,
            evalue=0.0, bitscore=100.0, alignment_length=100,
        )

    hits = [_hit("L1", "X", 0.5), _hit("X", "L1", 0.9), _hit("L2", "X", 0.7)]
    for ordered in (hits, list(reversed(hits))):
        intra = GenomeIntraResult(
            genome_id="g",
            local_clusters=[
                LocalCluster(
                    cluster_id="lc", member_ids={"L1", "L2", "X"},
                    representative_ids=["L1", "L2"],
                ),
            ],
            pairwise_hits=ordered,
        )
        result = compute_collapse_map(join, {"g": intra}, 0.8, 0.5)
        assert result["X"] == "R1"


def _details_fixture():
    """R1/R2 为全局代表, M 为全局成员, L 为已折叠局部代表, X 为 L 的局部成员(与 L 有一条 hit)。"""
    cluster = Cluster(
        cluster_id="c1", representative_ids={"R1", "R2"},
        member_ids={"R1", "R2", "M", "L"},
    )
    join = _join(
        [cluster],
        [
            _edge("M", "R1", identity=0.85, coverage=0.7),
            _edge("M", "R2", identity=0.95, coverage=0.6),
            _edge("L", "R1", identity=0.9, coverage=0.8),
        ],
    )
    hit = AlignmentResult(
        query_id="L", subject_id="X", identity=0.88,
        query_cover=0.9, subject_cover=0.75,
        evalue=0.0, bitscore=100.0, alignment_length=100,
    )
    intra = GenomeIntraResult(
        genome_id="g",
        local_clusters=[
            LocalCluster(cluster_id="lc", member_ids={"L", "X"}, representative_ids=["L"]),
        ],
        pairwise_hits=[hit],
    )
    return join, {"g": intra}


def test_details_global_member_records_anchor_and_evidence_edge_values():
    join, intra = _details_fixture()
    details = compute_collapse_details(join, intra, cutoff_ii=0.8, cutoff_c=0.5)
    assert details["M"] == CollapseRecord(
        anchor="R2", kind=KIND_GLOBAL_MEMBER, identity=0.95, coverage=0.6, via=None,
    )
    assert details["L"] == CollapseRecord(
        anchor="R1", kind=KIND_GLOBAL_MEMBER, identity=0.9, coverage=0.8, via=None,
    )


def test_details_local_member_records_via_and_best_hit_evidence():
    join, intra = _details_fixture()
    details = compute_collapse_details(join, intra, cutoff_ii=0.8, cutoff_c=0.5)
    record = details["X"]
    assert record.kind == KIND_LOCAL_MEMBER
    assert record.anchor == "R1"
    assert record.via == "L"
    assert record.identity == 0.88
    # coverage 取 hit 的 min(query_cover, subject_cover)
    assert record.coverage == 0.75


def test_details_local_member_without_pairwise_hit_has_empty_evidence():
    join, intra = _details_fixture()
    intra["g"].pairwise_hits = []
    details = compute_collapse_details(join, intra, cutoff_ii=0.8, cutoff_c=0.5)
    record = details["X"]
    assert record.kind == KIND_LOCAL_MEMBER
    assert record.anchor == "R1"
    assert record.via == "L"
    assert record.identity is None
    assert record.coverage is None


def test_collapse_map_is_thin_wrapper_over_details():
    join, intra = _details_fixture()
    details = compute_collapse_details(join, intra, 0.8, 0.5)
    assert compute_collapse_map(join, intra, 0.8, 0.5) == {
        gene: record.anchor for gene, record in details.items()
    }
    assert set(details) == {"M", "L", "X"}


def test_details_does_not_mutate_inputs():
    join, intra = _details_fixture()
    edges_before = set(join.ssn_edges)
    hits_before = list(intra["g"].pairwise_hits)
    compute_collapse_details(join, intra, 0.8, 0.5)
    assert join.ssn_edges == edges_before
    assert intra["g"].pairwise_hits == hits_before


def test_family_refine_expands_collapsed_genes_into_anchor_family():
    ssn = CompleteSSN(edges={_edge("A", "B"), _edge("M", "A")})
    stage = FamilyRefineStage(clustering=_OneClusterPerComponent())
    families = stage.run(
        ssn,
        all_gene_ids=["A", "B", "M", "Z"],
        collapse_map={"M": "A"},
    )
    by_members = sorted(sorted(f.member_genes) for f in families)
    assert by_members == [["A", "B", "M"], ["Z"]]


def test_family_refine_without_collapse_map_unchanged():
    ssn = CompleteSSN(edges={_edge("A", "B")})
    stage = FamilyRefineStage(clustering=_OneClusterPerComponent())
    families = stage.run(ssn, all_gene_ids=["A", "B", "C"])
    assert sorted(sorted(f.member_genes) for f in families) == [["A", "B"], ["C"]]
