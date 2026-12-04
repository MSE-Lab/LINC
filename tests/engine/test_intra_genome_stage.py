"""IntraGenomeStage 单元测试。"""
from linc.adapters.aligners.mock_adapter import MockAligner
from linc.adapters.clustering.union_find_adapter import UnionFindClustering
from linc.core.entities import AlignmentResult, Gene, Genome
from linc.engine.intra_genome_stage import IntraGenomeStage


def _make_gene(genome_id: str, local_id: int, length: int = 100) -> Gene:
    return Gene(
        gene_id=f"{genome_id}|{local_id}",
        genome_id=genome_id,
        length=length,
        sequence="M" * length,
    )


def _result(
    a: Gene, b: Gene, identity: float, query_cover=None, subject_cover=None
) -> AlignmentResult:
    return AlignmentResult(
        query_id=a.gene_id,
        subject_id=b.gene_id,
        identity=identity,
        query_cover=identity if query_cover is None else query_cover,
        subject_cover=identity if subject_cover is None else subject_cover,
        evalue=0.0,
        bitscore=identity * 100,
        alignment_length=min(a.length, b.length),
    )


def _stage(
    aligner, cutoff_i=0.5, cutoff_ii=0.8, cutoff_c=0.0, cov_mode=0, max_per_cluster=5,
    edge_completion_mode="representative_member",
) -> IntraGenomeStage:
    return IntraGenomeStage(
        aligner=aligner,
        clustering=UnionFindClustering(),
        cutoff_i=cutoff_i,
        cutoff_ii=cutoff_ii,
        cutoff_c=cutoff_c,
        cov_mode=cov_mode,
        max_per_cluster=max_per_cluster,
        edge_completion_mode=edge_completion_mode,
    )


def test_empty_genome_returns_empty_result():
    genome = Genome(genome_id="g0", file_path="g0.faa", genes=[])
    result = _stage(MockAligner()).run(genome)

    assert result.n_genes == 0
    assert result.n_clusters == 0
    assert result.local_clusters == []
    assert result.orphan_genes == []


def test_single_gene_is_orphan_and_self_representative():
    g1 = _make_gene("g1", 1)
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[g1])

    result = _stage(MockAligner()).run(genome)

    assert result.n_clusters == 1
    assert result.orphan_genes == [g1.gene_id]
    assert result.local_clusters[0].is_orphan is True
    assert result.local_clusters[0].representative_ids == [g1.gene_id]


def test_two_dissimilar_genes_become_two_orphan_clusters():
    g1, g2 = _make_gene("g1", 1), _make_gene("g1", 2)
    aligner = MockAligner()
    aligner.set_result(g1.gene_id, g2.gene_id, _result(g1, g2, 0.1))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[g1, g2])

    result = _stage(aligner, cutoff_i=0.5).run(genome)

    assert result.n_clusters == 2
    assert set(result.orphan_genes) == {g1.gene_id, g2.gene_id}


def test_homogeneous_cluster_selects_single_central_representative():
    genes = [_make_gene("g1", i) for i in range(1, 4)]
    aligner = MockAligner()
    for i in range(len(genes)):
        for j in range(i + 1, len(genes)):
            aligner.set_result(genes[i].gene_id, genes[j].gene_id, _result(genes[i], genes[j], 0.9))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=genes)

    result = _stage(aligner, cutoff_i=0.5, cutoff_ii=0.8).run(genome)

    assert result.n_clusters == 1
    cluster = result.local_clusters[0]
    assert cluster.is_orphan is False
    assert len(cluster.representative_ids) == 1
    assert cluster.representative_ids[0] in {g.gene_id for g in genes}


def test_divergent_cluster_uses_multi_representative_clustering():
    # 构造一个簇: a-b-c-d 两两 identity >= cutoff_i(保证成簇),
    # 但 a 与 b 高度相似(0.95), c 与 d 高度相似(0.95),
    # 跨子群(a/b vs c/d)相似度仅 0.55(< cutoff_ii)。
    # 判断依据为"最小" pairwise identity(=0.55) < cutoff_ii=0.8,
    # 应触发多代表逻辑;覆盖阈值同为 0.8,a/c 应分别覆盖各自子群,
    # 贪心应恰好选出 2 个代表(a 覆盖 {a,b},c 覆盖 {c,d}),不应退化为全选。
    a, b, c, d = (_make_gene("g1", i) for i in range(1, 5))
    aligner = MockAligner()
    aligner.set_result(a.gene_id, b.gene_id, _result(a, b, 0.95))
    aligner.set_result(c.gene_id, d.gene_id, _result(c, d, 0.95))
    aligner.set_result(a.gene_id, c.gene_id, _result(a, c, 0.55))
    aligner.set_result(a.gene_id, d.gene_id, _result(a, d, 0.55))
    aligner.set_result(b.gene_id, c.gene_id, _result(b, c, 0.55))
    aligner.set_result(b.gene_id, d.gene_id, _result(b, d, 0.55))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[a, b, c, d])

    result = _stage(aligner, cutoff_i=0.5, cutoff_ii=0.8).run(genome)

    assert result.n_clusters == 1
    cluster = result.local_clusters[0]
    assert cluster.is_orphan is False
    assert len(cluster.member_ids) == 4
    # 贪心覆盖应恰好选出 2 个代表,而不是退化为全体成员都是代表
    assert len(cluster.representative_ids) == 2
    reps = set(cluster.representative_ids)
    # 代表应能覆盖两个子群(每个子群恰有一个代表)
    assert reps & {a.gene_id, b.gene_id}
    assert reps & {c.gene_id, d.gene_id}


def test_high_identity_but_low_coverage_pair_triggers_multi_representative():
    # a-b-c 两两 identity=0.9(均>=cutoff_ii=0.8), 但
    # a-c 这一对 coverage 很低(0.1, < cutoff_c=0.5), a-b/b-c 的 coverage
    # 都达标(0.9)。a-c 因 coverage 不达标不会直接连边(仍可经由 b 间接
    # 连通成一个簇), 但代表选取阶段若仍只看"最小 identity"会误判为"整体
    # 均质"而只选 1 个中心代表; 修复后 _select_representatives 要求簇内
    # 任意两个成员同时满足 identity>=cutoff_ii 且 coverage>=cutoff_c, a-c
    # 这一对不达标应触发 multi_representative_clustering, 选出 >= 2 个代表。
    a, b, c = (_make_gene("g1", i) for i in range(1, 4))
    aligner = MockAligner()
    aligner.set_result(a.gene_id, b.gene_id, _result(a, b, identity=0.9, query_cover=0.9, subject_cover=0.9))
    aligner.set_result(b.gene_id, c.gene_id, _result(b, c, identity=0.9, query_cover=0.9, subject_cover=0.9))
    aligner.set_result(a.gene_id, c.gene_id, _result(a, c, identity=0.9, query_cover=0.1, subject_cover=0.1))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[a, b, c])

    result = _stage(aligner, cutoff_i=0.5, cutoff_ii=0.8, cutoff_c=0.5).run(genome)

    assert result.n_clusters == 1
    cluster = result.local_clusters[0]
    assert len(cluster.member_ids) == 3
    # 修复前会错误地只选出 1 个中心代表; 修复后应为多代表(>= 2)。
    assert len(cluster.representative_ids) >= 2


def test_representative_count_never_exceeds_max_per_cluster():
    # 构造 6 个两两低相似度(刚好达到 cutoff_i 成簇)的基因, 验证代表数不超过上限
    genes = [_make_gene("g1", i) for i in range(1, 7)]
    aligner = MockAligner()
    for i in range(len(genes)):
        for j in range(i + 1, len(genes)):
            identity = 0.5 if (i, j) != (0, 1) else 0.6
            aligner.set_result(genes[i].gene_id, genes[j].gene_id, _result(genes[i], genes[j], identity))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=genes)

    result = _stage(aligner, cutoff_i=0.4, cutoff_ii=0.99, max_per_cluster=3).run(genome)

    assert result.n_clusters == 1
    cluster = result.local_clusters[0]
    assert len(cluster.representative_ids) <= 3


def test_cutoff_c_filters_out_low_coverage_hit_even_if_identity_passes():
    # identity 达标但覆盖度很低, 设置 cutoff_c=0.5 应让两个基因各自独立成孤儿簇,
    # 而不是因 identity 达标而被连边。
    g1, g2 = _make_gene("g1", 1), _make_gene("g1", 2)
    aligner = MockAligner()
    aligner.set_result(
        g1.gene_id, g2.gene_id,
        _result(g1, g2, identity=0.9, query_cover=0.1, subject_cover=0.1),
    )
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[g1, g2])

    result = _stage(aligner, cutoff_i=0.5, cutoff_c=0.5).run(genome)

    assert result.n_clusters == 2
    assert set(result.orphan_genes) == {g1.gene_id, g2.gene_id}


def test_cov_mode_subject_only_uses_subject_cover():
    # cov_mode=1(仅看 subject_cover): query_cover 很低但 subject_cover 达标,
    # 在该模式下应被连边成簇(与 cov_mode=0 双向模式的结果不同)。
    g1, g2 = _make_gene("g1", 1), _make_gene("g1", 2)
    aligner = MockAligner()
    aligner.set_result(
        g1.gene_id, g2.gene_id,
        _result(g1, g2, identity=0.9, query_cover=0.1, subject_cover=0.9),
    )
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[g1, g2])

    result = _stage(aligner, cutoff_i=0.5, cutoff_c=0.5, cov_mode=1).run(genome)

    assert result.n_clusters == 1
    assert set(result.orphan_genes) == set()


def test_n_representatives_matches_sum_across_clusters():
    g1, g2 = _make_gene("g1", 1), _make_gene("g1", 2)
    aligner = MockAligner()
    aligner.set_result(g1.gene_id, g2.gene_id, _result(g1, g2, 0.1))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[g1, g2])

    result = _stage(aligner).run(genome)

    assert result.n_representatives == sum(
        len(c.representative_ids) for c in result.local_clusters
    )
    assert result.n_representatives == len(result.local_representatives)


def test_pairwise_hits_includes_all_non_self_comparisons_for_ssn_builder_reuse():
    # pairwise_hits 应包含全部非自身比对结果(不论是否通过 cutoff 成簇),
    # 供 SSNBuilderStage 补边阶段直接复用, 避免重复发起比对
    #。
    g1, g2, g3 = (_make_gene("g1", i) for i in range(1, 4))
    aligner = MockAligner()
    aligner.set_result(g1.gene_id, g2.gene_id, _result(g1, g2, 0.9))
    # g1-g3 低于 cutoff_i, 不会成簇, 但仍应出现在 pairwise_hits 里
    aligner.set_result(g1.gene_id, g3.gene_id, _result(g1, g3, 0.1))
    aligner.set_result(g2.gene_id, g3.gene_id, _result(g2, g3, 0.1))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[g1, g2, g3])

    result = _stage(aligner, cutoff_i=0.5).run(genome)

    pairs = {frozenset((h.query_id, h.subject_id)) for h in result.pairwise_hits}
    assert pairs == {
        frozenset((g1.gene_id, g2.gene_id)),
        frozenset((g1.gene_id, g3.gene_id)),
        frozenset((g2.gene_id, g3.gene_id)),
    }


def test_cleans_up_search_intermediate_by_default(monkeypatch):
    """search() 的中间文件(search_intra_self/)
    结果已转存进 pairwise_hits, 默认(cleanup_intermediate=True)应在消费完
    结果后立即调用 `cleanup_search` 清理, index/tag 需与 search() 一致。
    """
    g1, g2 = _make_gene("g1", 1), _make_gene("g1", 2)
    aligner = MockAligner()
    aligner.set_result(g1.gene_id, g2.gene_id, _result(g1, g2, 0.9))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[g1, g2])

    cleanup_calls = []
    original_cleanup = aligner.cleanup_search

    def _recording_cleanup(index, tag=None):
        cleanup_calls.append((index, tag))
        return original_cleanup(index, tag=tag)

    monkeypatch.setattr(aligner, "cleanup_search", _recording_cleanup)

    stage = IntraGenomeStage(aligner=aligner, clustering=UnionFindClustering())
    result = stage.run(genome)

    assert cleanup_calls == [(result.genome_index, "intra_self")]


def test_keep_intermediate_skips_cleanup(monkeypatch):
    """`cleanup_intermediate=False` 时不应调用 `cleanup_search`(保留中间
    文件以便调试)。
    """
    g1, g2 = _make_gene("g1", 1), _make_gene("g1", 2)
    aligner = MockAligner()
    aligner.set_result(g1.gene_id, g2.gene_id, _result(g1, g2, 0.9))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[g1, g2])

    cleanup_calls = {"n": 0}
    original_cleanup = aligner.cleanup_search

    def _counting_cleanup(index, tag=None):
        cleanup_calls["n"] += 1
        return original_cleanup(index, tag=tag)

    monkeypatch.setattr(aligner, "cleanup_search", _counting_cleanup)

    stage = IntraGenomeStage(
        aligner=aligner, clustering=UnionFindClustering(), cleanup_intermediate=False
    )
    stage.run(genome)

    assert cleanup_calls["n"] == 0


def test_edge_completion_mode_none_keeps_representative_hits():
    """edge_completion_mode="none" 下 SSNBuilderStage 不读取 pairwise_hits,
    但 family_mode=collapsed 的折叠映射需要"局部代表-成员"相似度来挑选最相似
    的锚点代表, 因此与 representative_member 一样保留至少一端是局部代表的
    hit(不再裁剪为空)。
    """
    g1, g2, g3 = (_make_gene("g1", i) for i in range(1, 4))
    aligner = MockAligner()
    aligner.set_result(g1.gene_id, g2.gene_id, _result(g1, g2, 0.9))
    aligner.set_result(g1.gene_id, g3.gene_id, _result(g1, g3, 0.1))
    aligner.set_result(g2.gene_id, g3.gene_id, _result(g2, g3, 0.1))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[g1, g2, g3])

    result = _stage(aligner, cutoff_i=0.5, edge_completion_mode="none").run(genome)

    assert result.pairwise_hits != []
    representative_set = set(result.local_representatives)
    for hit in result.pairwise_hits:
        assert hit.query_id in representative_set or hit.subject_id in representative_set
    # 裁剪只影响持久化数据, 不应影响聚类/代表选取本身的正确性。
    assert result.n_clusters == 2


def test_edge_completion_mode_representative_member_trims_to_representative_only():
    """representative_member 模式下只保留"至少一端是局部代表"的 hit——
    构造一个 4 成员多代表簇, 使得至少一对 hit 的两端都不是代表, 验证该
    hit 被裁剪掉, 而含代表的 hit 被保留。
    """
    a, b, c, d = (_make_gene("g1", i) for i in range(1, 5))
    aligner = MockAligner()
    aligner.set_result(a.gene_id, b.gene_id, _result(a, b, 0.95))
    aligner.set_result(c.gene_id, d.gene_id, _result(c, d, 0.95))
    aligner.set_result(a.gene_id, c.gene_id, _result(a, c, 0.55))
    aligner.set_result(a.gene_id, d.gene_id, _result(a, d, 0.55))
    aligner.set_result(b.gene_id, c.gene_id, _result(b, c, 0.55))
    aligner.set_result(b.gene_id, d.gene_id, _result(b, d, 0.55))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[a, b, c, d])

    result = _stage(
        aligner, cutoff_i=0.5, cutoff_ii=0.8,
        edge_completion_mode="representative_member",
    ).run(genome)

    assert result.n_clusters == 1
    representative_set = set(result.local_representatives)
    assert len(representative_set) == 2  # 应恰好选出 2 个代表(a 覆盖 a/b, c 覆盖 c/d)

    for hit in result.pairwise_hits:
        assert hit.query_id in representative_set or hit.subject_id in representative_set
    # b-d 这对(两端都非代表)应被裁剪掉。
    kept_pairs = {frozenset((h.query_id, h.subject_id)) for h in result.pairwise_hits}
    non_representative_members = {a.gene_id, b.gene_id, c.gene_id, d.gene_id} - representative_set
    if len(non_representative_members) == 2:
        pruned_pair = frozenset(non_representative_members)
        assert pruned_pair not in kept_pairs


def test_edge_completion_mode_full_keeps_all_pairwise_hits():
    """full 模式下需要全量 pairwise_hits(供同局部簇内成员-成员边复用),
    不应做任何裁剪。
    """
    a, b, c, d = (_make_gene("g1", i) for i in range(1, 5))
    aligner = MockAligner()
    aligner.set_result(a.gene_id, b.gene_id, _result(a, b, 0.95))
    aligner.set_result(c.gene_id, d.gene_id, _result(c, d, 0.95))
    aligner.set_result(a.gene_id, c.gene_id, _result(a, c, 0.55))
    aligner.set_result(a.gene_id, d.gene_id, _result(a, d, 0.55))
    aligner.set_result(b.gene_id, c.gene_id, _result(b, c, 0.55))
    aligner.set_result(b.gene_id, d.gene_id, _result(b, d, 0.55))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[a, b, c, d])

    result = _stage(
        aligner, cutoff_i=0.5, cutoff_ii=0.8, edge_completion_mode="full",
    ).run(genome)

    kept_pairs = {frozenset((h.query_id, h.subject_id)) for h in result.pairwise_hits}
    assert kept_pairs == {
        frozenset((a.gene_id, b.gene_id)),
        frozenset((c.gene_id, d.gene_id)),
        frozenset((a.gene_id, c.gene_id)),
        frozenset((a.gene_id, d.gene_id)),
        frozenset((b.gene_id, c.gene_id)),
        frozenset((b.gene_id, d.gene_id)),
    }



class _FixedHitsAligner:
    """search() 返回预设 hit 列表的替身, 用于构造 A->B 与 B->A 数值不对称的场景
    (MockAligner.set_result 对两个方向存同一条结果, 无法表达不对称)。"""

    def __init__(self, hits):
        self._hits = list(hits)

    def build_index(self, genes, index_id=None):
        return list(genes)

    def search(self, query, index, tag=None, self_search=False):
        return list(self._hits)

    def cleanup_search(self, index, tag=None):
        return None


def _asymmetric_hits(a: Gene, b: Gene):
    # a->b 数值高, b->a 数值低; 两个方向的 hit 都通过 cutoff_i, 所以 a/b 成簇。
    return [_result(a, b, 0.9), _result(b, a, 0.6)]


def test_representative_selection_uses_best_hit_not_last_written():
    # 同一对基因两个方向数值不一致时,
    # 代表选取用"最佳 hit"(identity 最大), 而不是后写覆盖。
    # 最佳 hit identity=0.9 >= cutoff_ii => 簇整体均质, 只选 1 个中心代表;
    # 若沿用旧的"后写覆盖"(0.6 < cutoff_ii), 会走多代表逻辑选出 2 个代表。
    a, b = _make_gene("g1", 1), _make_gene("g1", 2)
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[a, b])

    result = _stage(
        _FixedHitsAligner(_asymmetric_hits(a, b)),
        cutoff_i=0.5, cutoff_ii=0.8, cutoff_c=0.5, edge_completion_mode="full",
    ).run(genome)

    assert result.n_clusters == 1
    assert len(result.local_clusters[0].representative_ids) == 1


def test_representative_selection_is_independent_of_hit_order():
    a, b = _make_gene("g1", 1), _make_gene("g1", 2)
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[a, b])
    hits = _asymmetric_hits(a, b)

    forward = _stage(
        _FixedHitsAligner(hits), cutoff_ii=0.8, cutoff_c=0.5, edge_completion_mode="full",
    ).run(genome)
    backward = _stage(
        _FixedHitsAligner(list(reversed(hits))),
        cutoff_ii=0.8, cutoff_c=0.5, edge_completion_mode="full",
    ).run(genome)

    assert (
        forward.local_clusters[0].representative_ids
        == backward.local_clusters[0].representative_ids
    )
    assert len(forward.local_clusters[0].representative_ids) == 1


def test_pairwise_hits_still_keep_all_raw_hits_for_asymmetric_pair():
    # 持久化的 pairwise_hits 保留原始全部 hit(存储格式不变), 取舍只发生在使用处。
    a, b = _make_gene("g1", 1), _make_gene("g1", 2)
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[a, b])

    result = _stage(
        _FixedHitsAligner(_asymmetric_hits(a, b)),
        cutoff_ii=0.8, cutoff_c=0.5, edge_completion_mode="full",
    ).run(genome)

    assert sorted((h.query_id, h.subject_id, h.identity) for h in result.pairwise_hits) == [
        (a.gene_id, b.gene_id, 0.9),
        (b.gene_id, a.gene_id, 0.6),
    ]


# ---------------------------------------------------------------------------
# identity_map/coverage_map 换成稀疏邻接表。
# 下面用"逐对枚举"的旧实现作参照, 验证新实现在各种稀疏/稠密/平局场景下选出的代表完全一致。
# ---------------------------------------------------------------------------
def _reference_representatives(members, identity_map, coverage_map, cutoff_ii, cutoff_c, max_per_cluster):
    """旧实现(以 (a, b) 元组为键的字典 + 逐对枚举)的原样复刻, 仅用于对照。"""
    members = sorted(members)

    def central(ms):
        best_member, best_avg = ms[0], -1.0
        for member in ms:
            others = [m for m in ms if m != member]
            avg = sum(identity_map.get((member, o), 0.0) for o in others) / len(others)
            if avg > best_avg:
                best_avg, best_member = avg, member
        return best_member

    homogeneous = True
    for i, a in enumerate(members):
        for b in members[i + 1:]:
            if (
                identity_map.get((a, b), 0.0) < cutoff_ii
                or coverage_map.get((a, b), 0.0) < cutoff_c
            ):
                homogeneous = False
                break
        if not homogeneous:
            break
    if homogeneous:
        return [central(members)]

    reps = [central(members)]
    remaining = [m for m in members if m not in reps]
    while remaining and len(reps) < max_per_cluster:
        def covered(m):
            return any(
                identity_map.get((m, r), 0.0) >= cutoff_ii
                and coverage_map.get((m, r), 0.0) >= cutoff_c
                for r in reps
            )

        uncovered = [m for m in remaining if not covered(m)]
        if not uncovered:
            break
        cand = min(uncovered, key=lambda m: max(identity_map.get((m, r), 0.0) for r in reps))
        reps.append(cand)
        remaining.remove(cand)
    return reps


def _random_hits(genes, rng, density):
    hits = []
    for i in range(len(genes)):
        for j in range(i + 1, len(genes)):
            if rng.random() > density:
                continue
            # 取粗粒度数值, 制造大量平局
            identity = rng.choice([0.3, 0.5, 0.6, 0.8, 0.9, 1.0])
            qc = rng.choice([0.2, 0.5, 0.9])
            sc = rng.choice([0.2, 0.5, 0.9])
            hits.append(_result(genes[i], genes[j], identity, query_cover=qc, subject_cover=sc))
            if rng.random() < 0.3:  # 部分基因对再加一条反向且数值不同的 hit
                other = rng.choice([0.4, 0.7, 0.95])
                hits.append(_result(genes[j], genes[i], other, query_cover=sc, subject_cover=qc))
    return hits


def test_adjacency_selection_matches_pairwise_enumeration_reference():
    import random

    from linc.engine.hit_selection import best_hit_by_pair

    genes = [_make_gene("g1", i) for i in range(1, 15)]
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=genes)
    settings = [
        # (cutoff_i, cutoff_ii, cutoff_c, max_per_cluster)
        (0.3, 0.8, 0.5, 5),
        (0.3, 0.8, 0.0, 3),
        (0.5, 0.9, 0.5, 5),
        (0.3, 0.0, 0.0, 5),   # 无 hit 的成员对默认值本身达标的边界情形
        (0.3, 0.0, 0.5, 5),
        (0.3, 0.6, 0.0, 2),
    ]
    checked_clusters = 0
    for seed in range(25):
        for density in (0.15, 0.5, 1.0):
            rng = random.Random(seed * 100 + int(density * 10))
            hits = _random_hits(genes, rng, density)
            for cutoff_i, cutoff_ii, cutoff_c, max_per in settings:
                result = _stage(
                    _FixedHitsAligner(hits),
                    cutoff_i=cutoff_i, cutoff_ii=cutoff_ii, cutoff_c=cutoff_c,
                    max_per_cluster=max_per, edge_completion_mode="full",
                ).run(genome)

                identity_map, coverage_map = {}, {}
                for hit in best_hit_by_pair(result.pairwise_hits).values():
                    for key in ((hit.query_id, hit.subject_id), (hit.subject_id, hit.query_id)):
                        identity_map[key] = hit.identity
                        coverage_map[key] = hit.coverage

                for cluster in result.local_clusters:
                    if cluster.is_orphan:
                        continue
                    expected = _reference_representatives(
                        cluster.member_ids, identity_map, coverage_map,
                        cutoff_ii, cutoff_c, max_per,
                    )
                    assert cluster.representative_ids == expected, (
                        seed, density, cutoff_i, cutoff_ii, cutoff_c, max_per
                    )
                    checked_clusters += 1
    assert checked_clusters > 0


def test_large_sparse_cluster_selects_representative_without_pairwise_enumeration():
    # 300 个成员的链状簇(只有相邻成员有 hit): 稀疏簇, 边数 O(n)。
    # 链两端的度最小, 中间成员平均 identity 最高; 并列时取字典序最小者。
    genes = [_make_gene("g1", i) for i in range(1, 301)]
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=genes)
    hits = [_result(genes[i], genes[i + 1], 0.9) for i in range(len(genes) - 1)]

    result = _stage(
        _FixedHitsAligner(hits), cutoff_i=0.5, cutoff_ii=0.8, cutoff_c=0.5, max_per_cluster=5,
    ).run(genome)

    assert result.n_clusters == 1
    cluster = result.local_clusters[0]
    assert len(cluster.member_ids) == 300
    # 链内多数成对没有 hit => 非均质 => 多代表, 且不超过上限。
    assert 2 <= len(cluster.representative_ids) <= 5
    assert len(set(cluster.representative_ids)) == len(cluster.representative_ids)



# ---------------------------------------------------------------- 逐基因组统计(genome_stats)


def test_genome_stats_for_homogeneous_cluster_counts_hits_and_outputs():
    genes = [_make_gene("g1", i) for i in range(1, 4)]
    aligner = MockAligner()
    for i in range(len(genes)):
        for j in range(i + 1, len(genes)):
            aligner.set_result(genes[i].gene_id, genes[j].gene_id, _result(genes[i], genes[j], 0.9))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=genes)

    stage = _stage(aligner, cutoff_i=0.5, cutoff_ii=0.8)
    result = stage.run(genome)

    stats = stage.genome_stats["g1"]
    assert stats["n_genes"] == 3
    assert stats["n_local_clusters"] == result.n_clusters
    assert stats["n_representatives"] == result.n_representatives
    assert stats["n_hits"] >= 3
    # 所有 hit 的 identity 都是 0.9, 覆盖度阈值为 0, 因此全部通过纳入判据。
    assert stats["n_hits_pass"] == stats["n_hits"]
    assert isinstance(stats["seconds"], float)
    assert stats["seconds"] >= 0.0


def test_genome_stats_counts_hits_that_fail_inclusion_cutoff():
    g1, g2 = _make_gene("g1", 1), _make_gene("g1", 2)
    aligner = MockAligner()
    aligner.set_result(g1.gene_id, g2.gene_id, _result(g1, g2, 0.1))
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[g1, g2])

    stage = _stage(aligner, cutoff_i=0.5)
    stage.run(genome)

    stats = stage.genome_stats["g1"]
    assert stats["n_hits"] >= 1
    assert stats["n_hits_pass"] == 0
    assert stats["n_local_clusters"] == 2


def test_genome_stats_for_empty_genome_are_all_zero():
    genome = Genome(genome_id="g0", file_path="g0.faa", genes=[])

    stage = _stage(MockAligner())
    stage.run(genome)

    stats = stage.genome_stats["g0"]
    assert stats["n_genes"] == 0
    assert stats["n_hits"] == 0
    assert stats["n_hits_pass"] == 0
    assert stats["n_local_clusters"] == 0
    assert stats["n_representatives"] == 0
    assert stats["seconds"] >= 0.0


def test_genome_stats_accumulate_per_genome_id_and_overwrite_on_rerun():
    g1 = _make_gene("g1", 1)
    other = _make_gene("g2", 1)
    stage = _stage(MockAligner())

    stage.run(Genome(genome_id="g1", file_path="g1.faa", genes=[g1]))
    stage.run(Genome(genome_id="g2", file_path="g2.faa", genes=[other]))
    assert set(stage.genome_stats) == {"g1", "g2"}

    stage.run(Genome(genome_id="g1", file_path="g1.faa", genes=[]))
    assert set(stage.genome_stats) == {"g1", "g2"}
    assert stage.genome_stats["g1"]["n_genes"] == 0
    assert stage.genome_stats["g2"]["n_genes"] == 1
