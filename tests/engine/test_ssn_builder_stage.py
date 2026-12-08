"""`linc/engine/ssn_builder_stage.py` 的单元测试。

测试策略: 直接手工构造 GenomeIntraResult/IncrementalResult 夹具(而非跑完整
GenomeLoadStage/IntraGenomeStage/GlobalJoinStage 流水线), 聚焦验证
SSNBuilderStage 本身在三种 edge_completion_mode 下的补边行为是否符合预期。
"""
import logging

from linc.adapters.aligners.mock_adapter import MockAligner
from linc.core.entities import (
    AlignmentResult,
    Gene,
    Genome,
    GenomeIntraResult,
    GlobalRepresentativeLibrary,
    IncrementalResult,
    LocalCluster,
    SSNEdge,
)
from linc.core.entities import Cluster as GlobalCluster
from linc.engine.ssn_builder_stage import SSNBuilderStage


def _gene(gene_id: str, genome_id: str, length: int = 100) -> Gene:
    return Gene(gene_id=gene_id, genome_id=genome_id, length=length)


def _hit(
    a: str, b: str, identity: float = 1.0, coverage: float = 1.0, bitscore: float = 150.0,
    query_length: int = 100, subject_length: int = 100,
) -> AlignmentResult:
    return AlignmentResult(
        query_id=a, subject_id=b, identity=identity,
        query_cover=coverage, subject_cover=coverage,
        evalue=1e-50, bitscore=bitscore, alignment_length=100,
        query_length=query_length, subject_length=subject_length,
    )


def _build_two_genome_fixture():
    """两个基因组, 各自一个局部簇(1代表+2成员), 全局合并为一个簇。"""
    a1, a2, a3 = _gene("A|1", "A"), _gene("A|2", "A"), _gene("A|3", "A")
    b1, b2, b3 = _gene("B|1", "B"), _gene("B|2", "B"), _gene("B|3", "B")

    genomes = {
        "A": Genome(genome_id="A", file_path="a.faa", genes=[a1, a2, a3]),
        "B": Genome(genome_id="B", file_path="b.faa", genes=[b1, b2, b3]),
    }

    intra_results = {
        "A": GenomeIntraResult(
            genome_id="A",
            local_clusters=[
                LocalCluster(
                    cluster_id="A|cluster_0",
                    member_ids={"A|1", "A|2", "A|3"},
                    representative_ids=["A|1"],
                    is_orphan=False,
                )
            ],
            local_representatives=["A|1"],
            n_genes=3, n_clusters=1, n_representatives=1,
            pairwise_hits=[
                _hit("A|1", "A|2"), _hit("A|1", "A|3"), _hit("A|2", "A|3"),
            ],
        ),
        "B": GenomeIntraResult(
            genome_id="B",
            local_clusters=[
                LocalCluster(
                    cluster_id="B|cluster_0",
                    member_ids={"B|1", "B|2", "B|3"},
                    representative_ids=["B|1"],
                    is_orphan=False,
                )
            ],
            local_representatives=["B|1"],
            n_genes=3, n_clusters=1, n_representatives=1,
            pairwise_hits=[
                _hit("B|1", "B|2"), _hit("B|1", "B|3"), _hit("B|2", "B|3"),
            ],
        ),
    }

    global_lib = GlobalRepresentativeLibrary(
        clusters=[
            GlobalCluster(
                cluster_id="global|cluster_0",
                representative_ids={"A|1", "B|1"},
                member_ids={"A|1", "A|2", "A|3", "B|1", "B|2", "B|3"},
                active=True,
            )
        ]
    )
    incremental_result = IncrementalResult(
        global_lib=global_lib,
        ssn_edges={SSNEdge(source="A|1", target="B|1", identity=1.0, coverage=1.0, bitscore=150.0)},
        processing_order=["A", "B"],
        n_clusters_final=1,
        n_representatives_final=2,
    )
    return genomes, intra_results, incremental_result


def test_none_mode_returns_sparse_ssn_unchanged():
    genomes, intra_results, incremental_result = _build_two_genome_fixture()
    stage = SSNBuilderStage(aligner=MockAligner(), edge_completion_mode="none")

    result = stage.run(genomes, intra_results, incremental_result)

    assert result.edge_completion_mode == "none"
    assert result.edges == incremental_result.ssn_edges


def test_representative_member_mode_adds_rep_member_edges_only():
    genomes, intra_results, incremental_result = _build_two_genome_fixture()
    stage = SSNBuilderStage(aligner=MockAligner(), edge_completion_mode="representative_member")

    result = stage.run(genomes, intra_results, incremental_result)

    expected_pairs = {
        frozenset(("A|1", "B|1")),
        frozenset(("A|1", "A|2")),
        frozenset(("A|1", "A|3")),
        frozenset(("B|1", "B|2")),
        frozenset(("B|1", "B|3")),
    }
    actual_pairs = {frozenset((e.source, e.target)) for e in result.edges}
    assert actual_pairs == expected_pairs
    # 不应包含同局部簇内的成员-成员边(representative_member 模式不补这部分)
    assert frozenset(("A|2", "A|3")) not in actual_pairs
    # 不应包含跨基因组的成员-成员边
    assert frozenset(("A|2", "B|2")) not in actual_pairs


def test_full_mode_adds_member_member_and_cross_genome_edges():
    genomes, intra_results, incremental_result = _build_two_genome_fixture()
    stage = SSNBuilderStage(aligner=MockAligner(), edge_completion_mode="full")

    result = stage.run(genomes, intra_results, incremental_result)

    actual_pairs = {frozenset((e.source, e.target)) for e in result.edges}
    # 同基因组内成员-成员边(免费复用)应该存在
    assert frozenset(("A|2", "A|3")) in actual_pairs
    assert frozenset(("B|2", "B|3")) in actual_pairs
    # 跨基因组的成员-成员边(需要真正发起新比对)也应该存在
    assert frozenset(("A|2", "B|2")) in actual_pairs
    assert frozenset(("A|3", "B|3")) in actual_pairs
    # 代表-成员边依旧保留
    assert frozenset(("A|1", "A|2")) in actual_pairs
    assert frozenset(("A|1", "B|1")) in actual_pairs


def test_full_mode_reuses_intra_hits_without_recomputing(monkeypatch):
    """同基因组内的边应直接复用 pairwise_hits, 不应触发新的比对调用。"""
    genomes, intra_results, incremental_result = _build_two_genome_fixture()

    call_count = {"n": 0}
    aligner = MockAligner()
    original = aligner.align_query_vs_subject

    def _counting_align(query, subject):
        call_count["n"] += 1
        return original(query, subject)

    monkeypatch.setattr(aligner, "align_query_vs_subject", _counting_align)

    stage = SSNBuilderStage(aligner=aligner, edge_completion_mode="full")
    stage.run(genomes, intra_results, incremental_result)

    # 只有跨基因组(A vs B)这一组基因组对会触发一次批量比对调用
    assert call_count["n"] == 1


def test_single_genome_cluster_skips_cross_genome_completion():
    """全局簇只涉及单一基因组时, full 模式不应触发任何新比对。"""
    a1, a2 = _gene("A|1", "A"), _gene("A|2", "A")
    genomes = {"A": Genome(genome_id="A", file_path="a.faa", genes=[a1, a2])}
    intra_results = {
        "A": GenomeIntraResult(
            genome_id="A",
            local_clusters=[
                LocalCluster(
                    cluster_id="A|cluster_0", member_ids={"A|1", "A|2"},
                    representative_ids=["A|1"], is_orphan=False,
                )
            ],
            local_representatives=["A|1"],
            n_genes=2, n_clusters=1, n_representatives=1,
            pairwise_hits=[_hit("A|1", "A|2")],
        ),
    }
    global_lib = GlobalRepresentativeLibrary(
        clusters=[GlobalCluster(cluster_id="global|cluster_0",
                                 representative_ids={"A|1"}, member_ids={"A|1", "A|2"}, active=True)]
    )
    incremental_result = IncrementalResult(global_lib=global_lib, ssn_edges=set())

    class _FailingAligner(MockAligner):
        def align_query_vs_subject(self, query, subject):
            raise AssertionError("单基因组簇不应触发跨基因组比对")

    stage = SSNBuilderStage(aligner=_FailingAligner(), edge_completion_mode="full")
    result = stage.run(genomes, intra_results, incremental_result)

    assert frozenset(("A|1", "A|2")) in {frozenset((e.source, e.target)) for e in result.edges}


def test_full_mode_edges_carry_source_target_length():
    """补边产生的 SSNEdge 应携带 source_length/target_length(为未来 MCL
    权重归一化预留), 且与实际 gene_id 对应的长度一致
    (而非固定取 query/subject 某一侧)。
    """
    a1 = _gene("A|1", "A", length=100)
    a2 = _gene("A|2", "A", length=120)
    b1 = _gene("B|1", "B", length=150)
    b2 = _gene("B|2", "B", length=170)
    genomes = {
        "A": Genome(genome_id="A", file_path="a.faa", genes=[a1, a2]),
        "B": Genome(genome_id="B", file_path="b.faa", genes=[b1, b2]),
    }
    intra_results = {
        "A": GenomeIntraResult(
            genome_id="A",
            local_clusters=[LocalCluster(
                cluster_id="A|cluster_0", member_ids={"A|1", "A|2"},
                representative_ids=["A|1"], is_orphan=False,
            )],
            local_representatives=["A|1"],
            n_genes=2, n_clusters=1, n_representatives=1,
            pairwise_hits=[_hit("A|1", "A|2", query_length=100, subject_length=120)],
            genome_index=[a1, a2],
        ),
        "B": GenomeIntraResult(
            genome_id="B",
            local_clusters=[LocalCluster(
                cluster_id="B|cluster_0", member_ids={"B|1", "B|2"},
                representative_ids=["B|1"], is_orphan=False,
            )],
            local_representatives=["B|1"],
            n_genes=2, n_clusters=1, n_representatives=1,
            pairwise_hits=[_hit("B|1", "B|2", query_length=150, subject_length=170)],
            genome_index=[b1, b2],
        ),
    }
    global_lib = GlobalRepresentativeLibrary(
        clusters=[GlobalCluster(
            cluster_id="global|cluster_0",
            representative_ids={"A|1", "B|1"},
            member_ids={"A|1", "A|2", "B|1", "B|2"},
            active=True,
        )]
    )
    incremental_result = IncrementalResult(
        global_lib=global_lib,
        ssn_edges={SSNEdge(source="A|1", target="B|1", identity=1.0, coverage=1.0)},
    )

    stage = SSNBuilderStage(aligner=MockAligner(), edge_completion_mode="full")
    result = stage.run(genomes, intra_results, incremental_result)

    edges_by_pair = {frozenset((e.source, e.target)): e for e in result.edges}

    # 同基因组内(免费复用 pairwise_hits)的代表-成员边, 长度应与 hit 一致
    rep_member_a = edges_by_pair[frozenset(("A|1", "A|2"))]
    assert {rep_member_a.source_length, rep_member_a.target_length} == {100, 120}

    # 跨基因组(真正新比对, 来自 MockAligner 按 Gene.length 填充)的成员-成员边
    cross_member = edges_by_pair[frozenset(("A|2", "B|2"))]
    assert {cross_member.source_length, cross_member.target_length} == {120, 170}


def test_mega_cluster_warning_is_logged_but_does_not_skip_completion(caplog):
    genomes, intra_results, incremental_result = _build_two_genome_fixture()
    stage = SSNBuilderStage(
        aligner=MockAligner(),
        edge_completion_mode="full",
        mega_cluster_warning_threshold=1,
    )

    with caplog.at_level(logging.WARNING):
        result = stage.run(genomes, intra_results, incremental_result)

    assert any("exceeding the threshold" in record.message for record in caplog.records)
    # 即使触发了 warning, 补边依然完整执行(不自动降级/拆分)
    actual_pairs = {frozenset((e.source, e.target)) for e in result.edges}
    assert frozenset(("A|2", "B|2")) in actual_pairs


def test_mega_cluster_warning_not_triggered_when_threshold_not_exceeded():
    genomes, intra_results, incremental_result = _build_two_genome_fixture()
    stage = SSNBuilderStage(
        aligner=MockAligner(),
        edge_completion_mode="full",
        mega_cluster_warning_threshold=1000,
    )
    import logging as _logging
    logger = _logging.getLogger("linc.engine.ssn_builder_stage")
    records = []
    handler = _logging.Handler()
    handler.emit = lambda record: records.append(record)
    logger.addHandler(handler)
    try:
        stage.run(genomes, intra_results, incremental_result)
    finally:
        logger.removeHandler(handler)
    assert not any("exceeding the threshold" in r.getMessage() for r in records)


def test_full_mode_uses_persisted_genome_index_not_align_query_vs_subject(monkeypatch):
    """当 GenomeIntraResult.genome_index 可用时, full 模式应调用 `search`
    (复用已持久化索引), 而不是重新建库的 `align_query_vs_subject`。
    """
    genomes, intra_results, incremental_result = _build_two_genome_fixture()
    # 模拟 IntraGenomeStage 已经 build_index 并持久化了索引 handle。
    intra_results["B"].genome_index = list(genomes["B"].genes)

    aligner = MockAligner()
    search_calls = {"n": 0}
    align_calls = {"n": 0}
    original_search = aligner.search
    original_align = aligner.align_query_vs_subject

    def _counting_search(query, index, tag=None):
        search_calls["n"] += 1
        return original_search(query, index, tag=tag)

    def _counting_align(query, subject):
        align_calls["n"] += 1
        return original_align(query, subject)

    monkeypatch.setattr(aligner, "search", _counting_search)
    monkeypatch.setattr(aligner, "align_query_vs_subject", _counting_align)

    stage = SSNBuilderStage(aligner=aligner, edge_completion_mode="full")
    result = stage.run(genomes, intra_results, incremental_result)

    assert search_calls["n"] == 1
    assert align_calls["n"] == 0
    actual_pairs = {frozenset((e.source, e.target)) for e in result.edges}
    assert frozenset(("A|2", "B|2")) in actual_pairs
    assert frozenset(("A|3", "B|3")) in actual_pairs


def test_full_mode_cleans_up_search_intermediate_by_default(monkeypatch):
    """full 模式下 search() 的中间文件
    结果已转存进 CompleteSSN, 默认(cleanup_intermediate=True)应在消费完
    结果后立即调用 `cleanup_search` 清理, tag/index 需与 search() 一致。
    """
    genomes, intra_results, incremental_result = _build_two_genome_fixture()
    intra_results["B"].genome_index = list(genomes["B"].genes)

    aligner = MockAligner()
    cleanup_calls = []
    original_cleanup = aligner.cleanup_search

    def _recording_cleanup(index, tag=None):
        cleanup_calls.append((index, tag))
        return original_cleanup(index, tag=tag)

    monkeypatch.setattr(aligner, "cleanup_search", _recording_cleanup)

    stage = SSNBuilderStage(aligner=aligner, edge_completion_mode="full")
    stage.run(genomes, intra_results, incremental_result)

    assert cleanup_calls == [(intra_results["B"].genome_index, "full_to_B")]


def test_full_mode_keep_intermediate_skips_cleanup(monkeypatch):
    """`cleanup_intermediate=False` 时不应调用 `cleanup_search`(保留中间
    文件以便调试)。
    """
    genomes, intra_results, incremental_result = _build_two_genome_fixture()
    intra_results["B"].genome_index = list(genomes["B"].genes)

    aligner = MockAligner()
    cleanup_calls = {"n": 0}
    original_cleanup = aligner.cleanup_search

    def _counting_cleanup(index, tag=None):
        cleanup_calls["n"] += 1
        return original_cleanup(index, tag=tag)

    monkeypatch.setattr(aligner, "cleanup_search", _counting_cleanup)

    stage = SSNBuilderStage(
        aligner=aligner, edge_completion_mode="full", cleanup_intermediate=False
    )
    stage.run(genomes, intra_results, incremental_result)

    assert cleanup_calls["n"] == 0


def test_full_mode_cross_genome_calls_independent_of_cluster_count(monkeypatch):
    """多个全局簇共享同一对基因组时, 跨基因组比对调用次数应只取决于
    "基因组对数量", 与簇数量无关。
    """
    a1, a2 = _gene("A|1", "A"), _gene("A|2", "A")
    a3, a4 = _gene("A|3", "A"), _gene("A|4", "A")
    b1, b2 = _gene("B|1", "B"), _gene("B|2", "B")
    b3, b4 = _gene("B|3", "B"), _gene("B|4", "B")

    genomes = {
        "A": Genome(genome_id="A", file_path="a.faa", genes=[a1, a2, a3, a4]),
        "B": Genome(genome_id="B", file_path="b.faa", genes=[b1, b2, b3, b4]),
    }
    intra_results = {
        "A": GenomeIntraResult(
            genome_id="A",
            local_clusters=[
                LocalCluster(cluster_id="A|cluster_0", member_ids={"A|1"},
                              representative_ids=["A|1"], is_orphan=True),
                LocalCluster(cluster_id="A|cluster_1", member_ids={"A|2"},
                              representative_ids=["A|2"], is_orphan=True),
                LocalCluster(cluster_id="A|cluster_2", member_ids={"A|3"},
                              representative_ids=["A|3"], is_orphan=True),
                LocalCluster(cluster_id="A|cluster_3", member_ids={"A|4"},
                              representative_ids=["A|4"], is_orphan=True),
            ],
            local_representatives=["A|1", "A|2", "A|3", "A|4"],
            n_genes=4, n_clusters=4, n_representatives=4,
            pairwise_hits=[],
        ),
        "B": GenomeIntraResult(
            genome_id="B",
            local_clusters=[
                LocalCluster(cluster_id="B|cluster_0", member_ids={"B|1"},
                              representative_ids=["B|1"], is_orphan=True),
                LocalCluster(cluster_id="B|cluster_1", member_ids={"B|2"},
                              representative_ids=["B|2"], is_orphan=True),
                LocalCluster(cluster_id="B|cluster_2", member_ids={"B|3"},
                              representative_ids=["B|3"], is_orphan=True),
                LocalCluster(cluster_id="B|cluster_3", member_ids={"B|4"},
                              representative_ids=["B|4"], is_orphan=True),
            ],
            local_representatives=["B|1", "B|2", "B|3", "B|4"],
            n_genes=4, n_clusters=4, n_representatives=4,
            pairwise_hits=[],
        ),
    }
    # 4个独立的全局簇, 每个簇都是 A/B 各一个成员(即都涉及同一对基因组 A,B)。
    global_lib = GlobalRepresentativeLibrary(
        clusters=[
            GlobalCluster(cluster_id=f"global|cluster_{i}",
                           representative_ids={f"A|{i + 1}", f"B|{i + 1}"},
                           member_ids={f"A|{i + 1}", f"B|{i + 1}"}, active=True)
            for i in range(4)
        ]
    )
    incremental_result = IncrementalResult(global_lib=global_lib, ssn_edges=set())

    aligner = MockAligner()
    align_calls = {"n": 0}
    original_align = aligner.align_query_vs_subject

    def _counting_align(query, subject):
        align_calls["n"] += 1
        return original_align(query, subject)

    monkeypatch.setattr(aligner, "align_query_vs_subject", _counting_align)

    stage = SSNBuilderStage(aligner=aligner, edge_completion_mode="full")
    result = stage.run(genomes, intra_results, incremental_result)

    # 4个簇共享同一对基因组(A,B), 应只触发1次比对调用(而不是4次)。
    assert align_calls["n"] == 1
    actual_pairs = {frozenset((e.source, e.target)) for e in result.edges}
    for i in range(4):
        assert frozenset((f"A|{i + 1}", f"B|{i + 1}")) in actual_pairs


def test_inactive_global_clusters_are_skipped():
    genomes, intra_results, incremental_result = _build_two_genome_fixture()
    incremental_result.global_lib.clusters[0].active = False

    stage = SSNBuilderStage(aligner=MockAligner(), edge_completion_mode="full")
    result = stage.run(genomes, intra_results, incremental_result)

    actual_pairs = {frozenset((e.source, e.target)) for e in result.edges}
    # 非活跃簇不应触发跨基因组补边, 但同基因组内的免费复用边依旧保留
    assert frozenset(("A|2", "B|2")) not in actual_pairs
    assert frozenset(("A|2", "A|3")) in actual_pairs


def test_representative_member_mode_filters_weak_reused_edges():
    """representative_member 模式下复用
    `pairwise_hits` 补代表-成员边时, 若某条 hit 的 identity 低于 cutoff_i,
    不应被补成边(与 GlobalJoinStage 统一走 passes_inclusion_cutoff() 的
    判据口径保持一致)。
    """
    genomes, intra_results, incremental_result = _build_two_genome_fixture()
    # 人为把 A|1-A|3 的 hit 改成低于默认 cutoff_i=0.5 的弱边
    intra_results["A"].pairwise_hits = [
        _hit("A|1", "A|2", identity=0.9, coverage=0.9),
        _hit("A|1", "A|3", identity=0.2, coverage=0.9),
        _hit("A|2", "A|3", identity=0.9, coverage=0.9),
    ]

    stage = SSNBuilderStage(
        aligner=MockAligner(), edge_completion_mode="representative_member",
        cutoff_i=0.5, cutoff_c=0.0,
    )
    result = stage.run(genomes, intra_results, incremental_result)

    actual_pairs = {frozenset((e.source, e.target)) for e in result.edges}
    assert frozenset(("A|1", "A|2")) in actual_pairs
    # 弱边(identity=0.2 < cutoff_i=0.5)不应被补边
    assert frozenset(("A|1", "A|3")) not in actual_pairs


def test_full_mode_filters_weak_member_member_reused_edges():
    """full 模式下成员-成员复用边同样需要过滤弱边。"""
    genomes, intra_results, incremental_result = _build_two_genome_fixture()
    intra_results["A"].pairwise_hits = [
        _hit("A|1", "A|2", identity=0.9, coverage=0.9),
        _hit("A|1", "A|3", identity=0.9, coverage=0.9),
        _hit("A|2", "A|3", identity=0.1, coverage=0.9),  # 弱边
    ]
    intra_results["B"].pairwise_hits = [
        _hit("B|1", "B|2", identity=0.9, coverage=0.9),
        _hit("B|1", "B|3", identity=0.9, coverage=0.9),
        _hit("B|2", "B|3", identity=0.9, coverage=0.9),
    ]

    stage = SSNBuilderStage(
        aligner=MockAligner(), edge_completion_mode="full",
        cutoff_i=0.5, cutoff_c=0.0,
    )
    result = stage.run(genomes, intra_results, incremental_result)

    actual_pairs = {frozenset((e.source, e.target)) for e in result.edges}
    assert frozenset(("A|1", "A|3")) in actual_pairs
    assert frozenset(("A|2", "A|3")) not in actual_pairs   # 弱边被过滤


def test_full_mode_filters_weak_cross_genome_new_search_edges():
    """full 模式下跨基因组新发起比对产生的边同样需要
    过滤弱边, 不能只按 evalue(mmseqs 搜索命中阈值)就纳入 SSN。

    注意: `_build_two_genome_fixture()` 的 `incremental_result.ssn_edges`
    里已预置了一条 A|1-B|1 的稀疏边(视为 GlobalJoinStage 已经按
    passes_inclusion_cutoff() 判定通过的既有结果, SSNBuilderStage 不应/
    不会重新过滤它), 因此本测试改用簇内另外两个此前未连接的成员
    (A|3 / B|2)来验证"新发起比对"路径的过滤行为, 避免与预置边混淆。
    """
    genomes, intra_results, incremental_result = _build_two_genome_fixture()
    aligner = MockAligner()
    # A|3 与 B|2 之间人为设一条低 identity 的弱命中(模拟 search 返回了低于
    # cutoff_i 的命中, 真实场景里 mmseqs evalue 过滤会比 identity 更宽松)
    aligner.set_result("A|3", "B|2", _hit("A|3", "B|2", identity=0.1, coverage=0.9))
    aligner.set_result("A|3", "B|3", _hit("A|3", "B|3", identity=0.9, coverage=0.9))

    stage = SSNBuilderStage(aligner=aligner, edge_completion_mode="full", cutoff_i=0.5, cutoff_c=0.0)
    result = stage.run(genomes, intra_results, incremental_result)

    actual_pairs = {frozenset((e.source, e.target)) for e in result.edges}
    assert frozenset(("A|3", "B|3")) in actual_pairs
    assert frozenset(("A|3", "B|2")) not in actual_pairs


def test_full_mode_fills_same_genome_cross_local_cluster_gap(monkeypatch):
    """同一基因组、不同局部簇、但被全局合并进同一个
    全局簇的两个基因, 其 SSN 边应被补齐(直接复用已有 pairwise_hits, 不
    触发任何新比对调用)。
    """
    a1, a2 = _gene("A|1", "A"), _gene("A|2", "A")
    genomes = {
        "A": Genome(genome_id="A", file_path="a.faa", genes=[a1, a2]),
    }
    intra_results = {
        "A": GenomeIntraResult(
            genome_id="A",
            # A|1 和 A|2 分属两个不同的局部簇(IntraGenomeStage 阶段未被
            # 聚到一起), 但 pairwise_hits 里仍保留了二者的全对全比对结果。
            local_clusters=[
                LocalCluster(cluster_id="A|cluster_0", member_ids={"A|1"},
                              representative_ids=["A|1"], is_orphan=True),
                LocalCluster(cluster_id="A|cluster_1", member_ids={"A|2"},
                              representative_ids=["A|2"], is_orphan=True),
            ],
            local_representatives=["A|1", "A|2"],
            n_genes=2, n_clusters=2, n_representatives=2,
            pairwise_hits=[_hit("A|1", "A|2", identity=0.95, coverage=0.9)],
        ),
    }
    # 全局合并路径把 A|1(局部簇0的代表)和 A|2(局部簇1的代表)拉进了同一个
    # 全局簇(例如二者都与其他基因组的某个代表相似, 经路径③合并到一起),
    # 此时该全局簇内只涉及单一基因组 A, 但 A|1/A|2 分属不同局部簇,
    # 二者之间的边之前会被"单基因组簇直接跳过"的旧逻辑漏掉。
    global_lib = GlobalRepresentativeLibrary(
        clusters=[
            GlobalCluster(
                cluster_id="global|cluster_0",
                representative_ids={"A|1"},
                member_ids={"A|1", "A|2"},
                active=True,
            )
        ]
    )
    incremental_result = IncrementalResult(
        global_lib=global_lib,
        ssn_edges=set(),
    )

    aligner = MockAligner()
    align_calls = {"n": 0}
    original_align = aligner.align_query_vs_subject

    def _counting_align(query, subject):
        align_calls["n"] += 1
        return original_align(query, subject)

    monkeypatch.setattr(aligner, "align_query_vs_subject", _counting_align)

    stage = SSNBuilderStage(aligner=aligner, edge_completion_mode="full")
    result = stage.run(genomes, intra_results, incremental_result)

    actual_pairs = {frozenset((e.source, e.target)) for e in result.edges}
    # 修复后: A|1-A|2 这条"同基因组跨局部簇"边应被补齐
    assert frozenset(("A|1", "A|2")) in actual_pairs
    # 补边直接查表复用, 不应触发任何新比对调用(簇内只有 A 这一个基因组,
    # 跨基因组比对逻辑不会被触发)
    assert align_calls["n"] == 0


def test_full_mode_merges_multiple_source_genomes_sharing_same_target(monkeypatch):
    """性能修复回归测试: 多个不同的 source 基因组
    若都需要查询同一个 target 基因组, 应只触发一次 search 调用(而不是
    按基因组对各自调用), 把调用次数从 O(基因组对数) 进一步降到
    O(作为target出现过的基因组数)。

    构造: A/B/C 三个基因组各一个基因, 全局合并为一个簇; 按字典序排列的
    基因组对是 (A,B)/(A,C)/(B,C), target 分别是 B/C/C —— C 被 A 和 B
    两个不同的 source 基因组共同查询, 验证针对 C 的 search 只调用一次。
    """
    a1, b1, c1 = _gene("A|1", "A"), _gene("B|1", "B"), _gene("C|1", "C")
    genomes = {
        "A": Genome(genome_id="A", file_path="a.faa", genes=[a1]),
        "B": Genome(genome_id="B", file_path="b.faa", genes=[b1]),
        "C": Genome(genome_id="C", file_path="c.faa", genes=[c1]),
    }
    intra_results = {
        gid: GenomeIntraResult(
            genome_id=gid,
            local_clusters=[
                LocalCluster(cluster_id=f"{gid}|cluster_0", member_ids={f"{gid}|1"},
                              representative_ids=[f"{gid}|1"], is_orphan=True),
            ],
            local_representatives=[f"{gid}|1"],
            n_genes=1, n_clusters=1, n_representatives=1,
            pairwise_hits=[],
            genome_index=list(genomes[gid].genes),
        )
        for gid in ("A", "B", "C")
    }
    global_lib = GlobalRepresentativeLibrary(
        clusters=[
            GlobalCluster(
                cluster_id="global|cluster_0",
                representative_ids={"A|1"},
                member_ids={"A|1", "B|1", "C|1"},
                active=True,
            )
        ]
    )
    incremental_result = IncrementalResult(global_lib=global_lib, ssn_edges=set())

    aligner = MockAligner()
    aligner.set_result("A|1", "B|1", _hit("A|1", "B|1"))
    aligner.set_result("A|1", "C|1", _hit("A|1", "C|1"))
    aligner.set_result("B|1", "C|1", _hit("B|1", "C|1"))

    search_calls_by_target = {}
    original_search = aligner.search

    def _counting_search(query, index, tag=None):
        key = tuple(sorted(g.gene_id for g in query))
        search_calls_by_target[key] = search_calls_by_target.get(key, 0) + 1
        return original_search(query, index, tag=tag)

    monkeypatch.setattr(aligner, "search", _counting_search)

    stage = SSNBuilderStage(aligner=aligner, edge_completion_mode="full")
    result = stage.run(genomes, intra_results, incremental_result)

    # target=C 的 query 应合并 A|1 和 B|1 为同一次调用(而不是分两次)。
    assert search_calls_by_target.get(("A|1", "B|1"), 0) == 1
    # 总调用次数应为 2(target=B 一次, target=C 一次), 而非 3(按基因组对)。
    assert sum(search_calls_by_target.values()) == 2

    actual_pairs = {frozenset((e.source, e.target)) for e in result.edges}
    assert frozenset(("A|1", "B|1")) in actual_pairs
    assert frozenset(("A|1", "C|1")) in actual_pairs
    assert frozenset(("B|1", "C|1")) in actual_pairs


# ---------------------------------------------------------------------------
# 接触判据/纳入判据解耦设计方案: touching_map 驱动的扩搜索范围
# + 去掉同簇过滤 相关单测。
# ---------------------------------------------------------------------------

def test_full_mode_touching_map_expands_search_to_genome_with_no_cluster_members():
    """核心场景: 全局簇 global|cluster_0 只有基因组 A 的成员(从未并入
    基因组 C), 但 GlobalJoinStage 记录了该簇"接触"过 C(弱命中、纳入判据
    不达标)。full 模式应据此把该簇在其它基因组(A)的成员也加入针对 C 的
    query, 即便二者原本分属不同的全局簇(C 自己的簇), 只要比对结果达标
    (passes_inclusion_cutoff)就应该成边(同簇过滤已去掉, 纳入判据兜底)。
    """
    a1 = _gene("A|1", "A")
    c1 = _gene("C|1", "C")
    genomes = {
        "A": Genome(genome_id="A", file_path="a.faa", genes=[a1]),
        "C": Genome(genome_id="C", file_path="c.faa", genes=[c1]),
    }
    intra_results = {
        "A": GenomeIntraResult(
            genome_id="A",
            local_clusters=[
                LocalCluster(cluster_id="A|cluster_0", member_ids={"A|1"},
                              representative_ids=["A|1"], is_orphan=True),
            ],
            local_representatives=["A|1"],
            n_genes=1, n_clusters=1, n_representatives=1,
            pairwise_hits=[],
        ),
        "C": GenomeIntraResult(
            genome_id="C",
            local_clusters=[
                LocalCluster(cluster_id="C|cluster_0", member_ids={"C|1"},
                              representative_ids=["C|1"], is_orphan=True),
            ],
            local_representatives=["C|1"],
            n_genes=1, n_clusters=1, n_representatives=1,
            pairwise_hits=[],
        ),
    }
    # 两个互不相干的全局簇: global|cluster_0 只有 A 的成员(从未并入C),
    # global|cluster_1 是 C 自己独立成的簇。
    global_lib = GlobalRepresentativeLibrary(
        clusters=[
            GlobalCluster(cluster_id="global|cluster_0",
                           representative_ids={"A|1"}, member_ids={"A|1"}, active=True),
            GlobalCluster(cluster_id="global|cluster_1",
                           representative_ids={"C|1"}, member_ids={"C|1"}, active=True),
        ]
    )
    incremental_result = IncrementalResult(
        global_lib=global_lib,
        ssn_edges=set(),
        # GlobalJoinStage 记录: global|cluster_0 这个簇接触过基因组 C
        # (弱命中, 纳入判据不达标, 从未真正合并), 但本次改动前这部分
        # target 基因组永远不会被纳入 full 模式的搜索范围。
        touching_map={"C": {"global|cluster_0"}},
    )

    aligner = MockAligner()
    aligner.set_result("A|1", "C|1", _hit("A|1", "C|1", identity=0.9, coverage=0.9))

    stage = SSNBuilderStage(aligner=aligner, edge_completion_mode="full")
    result = stage.run(genomes, intra_results, incremental_result)

    actual_pairs = {frozenset((e.source, e.target)) for e in result.edges}
    assert frozenset(("A|1", "C|1")) in actual_pairs


def test_full_mode_same_cluster_filter_removed_allows_cross_cluster_edges():
    """验证"去掉同簇过滤"的改动: query/subject 分属不同全局簇的真实高相似度
    命中, 此前会被"双方须属于同一个簇"的过滤直接丢弃, 现在应该保留
    (只要通过纳入判据)。

    构造: A|1/B|1 合并进同一个全局簇; B|2 是基因组B内另一个、未与任何人
    合并的独立局部簇(自成一个全局簇)。full 模式对 target=B 发起 search 时,
    索引(整个基因组B)天然包含 B|2, 若 A|1 与 B|2 恰好有一条高相似度命中,
    去掉同簇过滤前会被丢弃, 去掉后应该成边。
    """
    a1 = _gene("A|1", "A")
    b1, b2 = _gene("B|1", "B"), _gene("B|2", "B")
    genomes = {
        "A": Genome(genome_id="A", file_path="a.faa", genes=[a1]),
        "B": Genome(genome_id="B", file_path="b.faa", genes=[b1, b2]),
    }
    intra_results = {
        "A": GenomeIntraResult(
            genome_id="A",
            local_clusters=[
                LocalCluster(cluster_id="A|cluster_0", member_ids={"A|1"},
                              representative_ids=["A|1"], is_orphan=True),
            ],
            local_representatives=["A|1"],
            n_genes=1, n_clusters=1, n_representatives=1,
            pairwise_hits=[],
        ),
        "B": GenomeIntraResult(
            genome_id="B",
            local_clusters=[
                LocalCluster(cluster_id="B|cluster_0", member_ids={"B|1"},
                              representative_ids=["B|1"], is_orphan=True),
                LocalCluster(cluster_id="B|cluster_1", member_ids={"B|2"},
                              representative_ids=["B|2"], is_orphan=True),
            ],
            local_representatives=["B|1", "B|2"],
            n_genes=2, n_clusters=2, n_representatives=2,
            pairwise_hits=[_hit("B|1", "B|2", identity=0.1, coverage=0.1)],
            genome_index=[b1, b2],
        ),
    }
    global_lib = GlobalRepresentativeLibrary(
        clusters=[
            GlobalCluster(cluster_id="global|cluster_0",
                           representative_ids={"A|1", "B|1"},
                           member_ids={"A|1", "B|1"}, active=True),
            GlobalCluster(cluster_id="global|cluster_1",
                           representative_ids={"B|2"}, member_ids={"B|2"}, active=True),
        ]
    )
    incremental_result = IncrementalResult(global_lib=global_lib, ssn_edges=set())

    aligner = MockAligner()
    aligner.set_result("A|1", "B|1", _hit("A|1", "B|1", identity=0.9, coverage=0.9))
    # A|1 与分属另一个全局簇的 B|2 也恰好有一条高相似度命中。
    aligner.set_result("A|1", "B|2", _hit("A|1", "B|2", identity=0.9, coverage=0.9))

    stage = SSNBuilderStage(aligner=aligner, edge_completion_mode="full")
    result = stage.run(genomes, intra_results, incremental_result)

    actual_pairs = {frozenset((e.source, e.target)) for e in result.edges}
    assert frozenset(("A|1", "B|1")) in actual_pairs
    # 同簇过滤已去掉: A|1(cluster_0) 与 B|2(cluster_1) 虽分属不同全局簇,
    # 但纳入判据达标, 应该成边。
    assert frozenset(("A|1", "B|2")) in actual_pairs



def _asymmetric_intra(local_clusters, pairwise_hits, genome_id="A"):
    return GenomeIntraResult(
        genome_id=genome_id,
        local_clusters=local_clusters,
        local_representatives=[
            r for lc in local_clusters for r in lc.representative_ids
        ],
        n_genes=sum(len(lc.member_ids) for lc in local_clusters),
        n_clusters=len(local_clusters),
        n_representatives=sum(len(lc.representative_ids) for lc in local_clusters),
        pairwise_hits=pairwise_hits,
    )


def test_known_intra_edge_uses_best_hit_for_asymmetric_pair():
    # 同一对基因 A->B 与 B->A 数值不一致
    # 时, SSN 边取"最佳 hit"(identity 最大), 而不是 pairwise_hits 里先出现的那条;
    # 且与 hit 在列表中的先后顺序无关。
    weak = _hit("A|1", "A|2", identity=0.6, coverage=0.6, bitscore=60.0)
    strong = _hit("A|2", "A|1", identity=0.9, coverage=0.9, bitscore=90.0)
    local = LocalCluster(
        cluster_id="A|cluster_0", member_ids={"A|1", "A|2"},
        representative_ids=["A|1"], is_orphan=False,
    )
    incremental = IncrementalResult(
        global_lib=GlobalRepresentativeLibrary(clusters=[]), ssn_edges=set(),
    )

    for hits in ([weak, strong], [strong, weak]):
        stage = SSNBuilderStage(
            aligner=MockAligner(), edge_completion_mode="representative_member",
        )
        ssn = stage.run({}, {"A": _asymmetric_intra([local], hits)}, incremental)

        assert len(ssn.edges) == 1
        edge = next(iter(ssn.edges))
        assert {edge.source, edge.target} == {"A|1", "A|2"}
        assert edge.identity == 0.9
        assert edge.bitscore == 90.0


def test_cross_local_cluster_edge_uses_best_hit_for_asymmetric_pair():
    # 同基因组、跨局部簇的补边(full 模式, _pair_lookup_for 路径)同样取最佳 hit。
    weak = _hit("A|1", "A|2", identity=0.6, coverage=0.6, bitscore=60.0)
    strong = _hit("A|2", "A|1", identity=0.9, coverage=0.9, bitscore=90.0)
    local_clusters = [
        LocalCluster(
            cluster_id="A|cluster_0", member_ids={"A|1"},
            representative_ids=["A|1"], is_orphan=True,
        ),
        LocalCluster(
            cluster_id="A|cluster_1", member_ids={"A|2"},
            representative_ids=["A|2"], is_orphan=True,
        ),
    ]
    genomes = {
        "A": Genome(
            genome_id="A", file_path="a.faa",
            genes=[_gene("A|1", "A"), _gene("A|2", "A")],
        ),
    }
    global_cluster = GlobalCluster(
        cluster_id="c1", representative_ids={"A|1", "A|2"},
        member_ids={"A|1", "A|2"}, active=True,
    )
    incremental = IncrementalResult(
        global_lib=GlobalRepresentativeLibrary(clusters=[global_cluster]),
        ssn_edges=set(),
    )

    for hits in ([weak, strong], [strong, weak]):
        stage = SSNBuilderStage(aligner=MockAligner(), edge_completion_mode="full")
        ssn = stage.run(genomes, {"A": _asymmetric_intra(local_clusters, hits)}, incremental)

        assert len(ssn.edges) == 1
        edge = next(iter(ssn.edges))
        assert {edge.source, edge.target} == {"A|1", "A|2"}
        assert edge.identity == 0.9
        assert edge.bitscore == 90.0


def test_full_mode_touching_map_skips_collapsed_genes():
    """回归/优化测试(E2): touching_map 扩搜时跳过已折叠基因, 不发起无意义的比对查询。"""
    a_rep, a_col = _gene("A|rep", "A"), _gene("A|col", "A")
    b1 = _gene("B|1", "B")
    genomes = {
        "A": Genome(genome_id="A", file_path="a.faa", genes=[a_rep, a_col]),
        "B": Genome(genome_id="B", file_path="b.faa", genes=[b1]),
    }
    intra_results = {
        "A": GenomeIntraResult(
            genome_id="A",
            local_clusters=[
                LocalCluster("A|c0", {"A|rep", "A|col"}, ["A|rep"], is_orphan=False),
            ],
            local_representatives=["A|rep"],
            n_genes=2, n_clusters=1, n_representatives=1,
            pairwise_hits=[_hit("A|rep", "A|col", 0.95, 0.95)],
        ),
        "B": GenomeIntraResult(
            genome_id="B",
            local_clusters=[
                LocalCluster("B|c0", {"B|1"}, ["B|1"], is_orphan=True),
            ],
            local_representatives=["B|1"],
            n_genes=1, n_clusters=1, n_representatives=1,
            pairwise_hits=[],
            genome_index=[b1],
        ),
    }
    global_lib = GlobalRepresentativeLibrary(
        clusters=[
            GlobalCluster("global|cluster_0", {"A|rep"}, {"A|rep", "A|col"}, active=True),
        ]
    )
    incremental = IncrementalResult(
        global_lib=global_lib, ssn_edges=set(),
        touching_map={"B": {"global|cluster_0"}},
    )

    queried_ids = []

    class RecordingAligner(MockAligner):
        def search(self, query, index, tag=None, self_search=False):
            queried_ids.extend(g.gene_id for g in query)
            return []

    stage = SSNBuilderStage(
        aligner=RecordingAligner(),
        edge_completion_mode="full",
        collapsed_genes={"A|col"},
    )
    stage.run(genomes, intra_results, incremental)
    assert queried_ids == ["A|rep"]


def test_count_cross_genome_pairs_linear_formula_matches_pairwise_sum():
    members_by_genome = {"G1": ["a", "b", "c"], "G2": ["d", "e"], "G3": ["f"]}
    # 3*2 + 3*1 + 2*1 = 11
    assert SSNBuilderStage._count_cross_genome_pairs(members_by_genome, ["G1", "G2", "G3"]) == 11
