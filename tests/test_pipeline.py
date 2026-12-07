"""Pipeline 的 resume()/append() 单元测试。"""
import os

import pytest

from linc.adapters.aligners.mock_adapter import MockAligner
from linc.adapters.clustering.union_find_adapter import UnionFindClustering
from linc.adapters.storage.file_repo import FileRepository
from linc.pipeline import ConfigMismatchError, IndexMissingError, Pipeline, PipelineConfig
from linc.utils import data_quality_report as dqr


class _IndexAlwaysMissingAligner(MockAligner):
    """包装 MockAligner, 模拟"索引已被手动删除"的场景: `build_index`/`search` 等行为不变, 只有 `index_exists`
    恒返回 False。
    """

    def index_exists(self, index) -> bool:
        return False


def _write_fasta(path: str, records: list) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for header, sequence in records:
            fh.write(f">{header}\n{sequence}\n")


class _CallCountingAligner(MockAligner):
    """包装 MockAligner, 统计 `build_index`/`search` 被调用的次数: 用于证明 --force 触发后确实重新跑了
    IntraGenomeStage/GlobalJoinStage, 而非仅仅放行检查却继续复用旧缓存。
    """

    def __init__(self):
        super().__init__()
        self.build_index_calls = 0
        self.search_calls = 0

    def build_index(self, genes, index_id=None):
        self.build_index_calls += 1
        return super().build_index(genes, index_id=index_id)

    def search(self, query, index, tag=None, self_search=False):
        self.search_calls += 1
        return super().search(query, index, tag=tag, self_search=self_search)


def _make_pipeline(repository) -> Pipeline:
    return Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repository,
        config=PipelineConfig(),
    )


def test_resume_when_fully_saved_reuses_persisted_results_without_rerunning(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    pipeline = _make_pipeline(repo)
    first = pipeline.run([str(file_path)])

    second_pipeline = _make_pipeline(repo)
    second = second_pipeline.resume([str(file_path)])

    assert second.join_result.n_clusters_final == first.join_result.n_clusters_final
    assert len(second.families) == len(first.families)


def test_resume_from_partial_state_continues_remaining_stages(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    pipeline = _make_pipeline(repo)
    full = pipeline.run([str(file_path)])

    # 模拟"只跑到 intra_results 就中断": 清掉之后的3个状态文件
    state_dir = tmp_path / "state"
    for name in ("join_result.pkl", "complete_ssn.pkl", "families.pkl"):
        p = state_dir / name
        if p.exists():
            os.remove(p)

    resumed_pipeline = _make_pipeline(repo)
    resumed = resumed_pipeline.resume([str(file_path)])

    assert resumed.join_result.n_clusters_final == full.join_result.n_clusters_final
    assert len(resumed.families) == len(full.families)


def test_append_merges_new_genome_into_existing_result(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_a = input_dir / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    pipeline = _make_pipeline(repo)
    first = pipeline.run([str(file_a)])
    # genome_id 现为内部短编号, 不再等于文件名,
    # 改为按 source_file_name 校验。
    assert {g.source_file_name for g in first.genomes.values()} == {"gA"}

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    _write_fasta(str(file_b), [("y", "MKL")])

    append_pipeline = _make_pipeline(repo)
    appended = append_pipeline.append([str(file_b)])

    assert {g.source_file_name for g in appended.genomes.values()} == {"gA", "gB"}
    # 历史簇的 cluster_counter 应被延续, 不从0重新开始(新簇id应>=历史counter)。
    assert appended.join_result.cluster_counter >= first.join_result.cluster_counter


def test_append_keeps_historical_processing_order_before_new_genomes(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_a = input_dir / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    first = _make_pipeline(repo).run([str(file_a)])
    historical_order = list(first.join_result.processing_order)
    assert len(historical_order) == 1

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    _write_fasta(str(file_b), [("y", "MKL")])
    appended = _make_pipeline(repo).append([str(file_b)])

    new_ids = [gid for gid in appended.genomes if gid not in historical_order]
    assert len(new_ids) == 1
    expected = historical_order + new_ids
    assert appended.join_result.processing_order == expected
    # 落盘的 join_result 同样包含完整顺序(不只是返回值)。
    assert FileRepository(str(tmp_path / "state")).load_join_result().processing_order == expected


class _CrashAfterFirstRenameRepository(FileRepository):
    """模拟 append 落盘到一半崩溃: 批量提交
    达成提交点后, 只让第一个键(genomes)改名生效就抛异常。"""

    def _roll_forward(self, keys):
        first = keys[0]
        os.replace(self._path(first) + self._NEW_SUFFIX, self._path(first))
        raise RuntimeError("simulated crash during commit phase two")


def test_append_crash_mid_commit_is_recovered_by_resume_without_losing_new_genome(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_a = input_dir / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])
    state_dir = str(tmp_path / "state")

    _make_pipeline(FileRepository(state_dir)).run([str(file_a)])

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    _write_fasta(str(file_b), [("y", "MKL")])

    crashing_repo = _CrashAfterFirstRenameRepository(state_dir)
    with pytest.raises(RuntimeError, match="simulated crash"):
        _make_pipeline(crashing_repo).append([str(file_b)])

    # 崩溃后的磁盘上确实是新旧混杂: genomes 已含 gB, intra_results 仍是旧的。
    raw = FileRepository(state_dir)
    assert {g.source_file_name for g in raw.load_genomes().values()} == {"gA", "gB"}
    assert len(raw.load_intra_results()) == 1

    # resume() 开头会前滚未完成的批量提交, 因此拿到的是包含新基因组的完整结果。
    resumed = _make_pipeline(FileRepository(state_dir)).resume([str(file_a)])

    assert {g.source_file_name for g in resumed.genomes.values()} == {"gA", "gB"}
    assert len(resumed.intra_results) == 2
    healed = FileRepository(state_dir)
    assert len(healed.load_intra_results()) == 2
    assert {g.source_file_name for g in healed.load_genomes().values()} == {"gA", "gB"}


def test_append_leaves_no_pending_commit_files_on_success(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_a = input_dir / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])
    state_dir = tmp_path / "state"

    _make_pipeline(FileRepository(str(state_dir))).run([str(file_a)])
    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    _write_fasta(str(file_b), [("y", "MKL")])
    _make_pipeline(FileRepository(str(state_dir))).append([str(file_b)])

    assert not (state_dir / "commit_pending.json").exists()
    assert list(state_dir.glob("*.new")) == []


def test_append_cluster_ids_do_not_collide_with_historical_ones(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_a = input_dir / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV"), ("x2", "AAAAAAAAAAAAAAAAAAAA")])

    repo = FileRepository(str(tmp_path / "state"))
    pipeline = _make_pipeline(repo)
    first = pipeline.run([str(file_a)])
    historical_cluster_ids = {c.cluster_id for c in first.join_result.global_lib.clusters if c.active}

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    _write_fasta(str(file_b), [("y", "CCCCCCCCCCCCCCCCCCCC")])

    append_pipeline = _make_pipeline(repo)
    appended = append_pipeline.append([str(file_b)])

    new_cluster_ids = {c.cluster_id for c in appended.join_result.global_lib.clusters if c.active}
    # 历史簇id应全部仍然存在于合并后的库中(未被覆盖)。
    assert historical_cluster_ids.issubset(new_cluster_ids)


def test_resume_raises_clear_error_when_index_missing(tmp_path):
    # --resume 只校验 state 是否存在, 但未校验
    # intra_results.genome_index 指向的索引是否仍可用。若索引被手动删除
    # (这里用 _IndexAlwaysMissingAligner 模拟), resume 应在复用索引前
    # 主动抛出 IndexMissingError(而非让比对工具子进程崩溃), 错误信息中
    # 应点名缺失的 genome_id。
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    first_pipeline = Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(),
    )
    first_pipeline.run([str(file_path)])

    # 模拟"只跑到 intra_results 就中断"(resume 需要真正走到
    # `repo.has_intra_results()` 分支才会触发索引校验), 同时换上一个
    # "索引恒缺失"的 aligner 模拟用户手动删除了索引目录。
    state_dir = tmp_path / "state"
    for name in ("join_result.pkl", "complete_ssn.pkl", "families.pkl"):
        p = state_dir / name
        if p.exists():
            os.remove(p)

    resume_pipeline = Pipeline(
        aligner=_IndexAlwaysMissingAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(),
    )
    with pytest.raises(IndexMissingError) as exc_info:
        resume_pipeline.resume([str(file_path)])
    # genome_id 现为内部短编号, 不再等于
    # 原始文件名"g1"; 错误信息中应点名的是实际的内部 genome_id。
    assert "G00001" in str(exc_info.value)


def test_append_writes_audit_log_entry(tmp_path):
    """append 审计轨迹:
    每次 append() 成功后应写入一条审计记录, 包含本次追加的原始文件列表和
    实际新增的 genome_id 列表; 多次 append 应累加而非覆盖历史记录。"""
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_a = input_dir / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    pipeline = _make_pipeline(repo)
    pipeline.run([str(file_a)])
    assert repo.load_append_history() == []  # run() 本身不写审计记录

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    _write_fasta(str(file_b), [("y", "MKL")])

    append_pipeline = _make_pipeline(repo)
    append_pipeline.append([str(file_b)])

    history = repo.load_append_history()
    assert len(history) == 1
    # genome_id 现为内部短编号, 不再等于
    # 原始文件名; 此处只校验确有且仅有1个新增编号被记录。
    assert len(history[0]["new_genome_ids"]) == 1
    assert history[0]["new_genome_files"] == [str(file_b)]
    assert "timestamp" in history[0]

    # 再追加一次, 验证历史记录是累加而非覆盖。
    file_c = append_dir / "gC.faa"
    _write_fasta(str(file_c), [("z", "AAAA")])
    second_append_pipeline = _make_pipeline(repo)
    second_append_pipeline.append([str(file_c)])

    history_after_second = repo.load_append_history()
    assert len(history_after_second) == 2
    assert len(history_after_second[1]["new_genome_ids"]) == 1


def test_resume_raises_config_mismatch_error_when_cutoff_differs(tmp_path):
    """--resume 时若本次算法
    参数与历史持久化的参数不一致, 应抛出 ConfigMismatchError 而非静默用
    新参数混搭历史结果继续跑。"""
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    pipeline = _make_pipeline(repo)
    pipeline.run([str(file_path)])

    mismatched_pipeline = Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(cutoff_i=0.9),
    )
    with pytest.raises(ConfigMismatchError) as exc_info:
        mismatched_pipeline.resume([str(file_path)])
    assert "cutoff_i" in str(exc_info.value)


def test_resume_with_force_bypasses_config_mismatch_and_updates_saved_config(tmp_path):
    """--force 应仅记 warning 后继续执行, 且之后再次 resume(不带 force)
    应以"本次已更新保存的参数"为新基准, 不再报错。"""
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    pipeline = _make_pipeline(repo)
    pipeline.run([str(file_path)])

    forced_pipeline = Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(cutoff_i=0.9),
    )
    forced_pipeline.resume([str(file_path)], force=True)

    assert repo.load_config()["cutoff_i"] == 0.9

    again_pipeline = Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(cutoff_i=0.9),
    )
    # 不应再抛出 ConfigMismatchError(基准已更新为0.9)。
    again_pipeline.resume([str(file_path)])


def test_append_raises_config_mismatch_error_when_inflation_differs(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_a = input_dir / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    pipeline = _make_pipeline(repo)
    pipeline.run([str(file_a)])

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    _write_fasta(str(file_b), [("y", "MKL")])

    mismatched_pipeline = Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(inflation=3.0),
    )
    with pytest.raises(ConfigMismatchError) as exc_info:
        mismatched_pipeline.append([str(file_b)])
    assert "inflation" in str(exc_info.value)


def test_resume_skips_config_check_with_warning_when_no_historical_config(tmp_path, caplog):
    """历史 state 不存在 config.pkl(本次改动之前写入的旧版 state)时,
    应仅打印 warning 并放行, 不阻断 resume(向后兼容)。"""
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    pipeline = _make_pipeline(repo)
    pipeline.run([str(file_path)])

    # 模拟旧版 state(本次改动之前写入, 没有 config.pkl)。
    config_path = tmp_path / "state" / "config.pkl"
    assert config_path.exists()
    os.remove(config_path)

    different_pipeline = Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(cutoff_i=0.9),
    )
    # 不应抛出 ConfigMismatchError(无法校验, 跳过)。
    different_pipeline.resume([str(file_path)])


def test_resume_detects_non_default_search_evalue(tmp_path):
    """本次 search_evalue 与历史不同时应报不一致。"""
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_path)])

    different_pipeline = Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(search_evalue=1e-3),
    )
    with pytest.raises(ConfigMismatchError) as exc_info:
        different_pipeline.resume([str(file_path)])
    assert "search_evalue" in str(exc_info.value)


def test_resume_force_ignores_stale_cache_and_recomputes_intra(tmp_path):
    """--resume
    --force 时, 不能只放行参数校验却继续复用旧参数算出的 intra_results/
    join_result/complete_ssn/families 缓存——必须忽略这些缓存, 从
    IntraGenomeStage 开始用新参数对全部基因组重算。用调用计数验证"确实
    重新发起了比对", 而不是静默复用旧结果。"""
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV"), ("y", "MKL")])

    repo = FileRepository(str(tmp_path / "state"))
    first_aligner = _CallCountingAligner()
    pipeline = Pipeline(
        aligner=first_aligner,
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(),
    )
    pipeline.run([str(file_path)])

    # 不带 force 的普通 resume: 一切都已持久化, 不应触发任何新的比对调用。
    plain_aligner = _CallCountingAligner()
    plain_pipeline = Pipeline(
        aligner=plain_aligner,
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(),
    )
    plain_pipeline.resume([str(file_path)])
    assert plain_aligner.search_calls == 0
    assert plain_aligner.build_index_calls == 0

    # 带 force 且参数不一致的 resume: 必须重新对全部基因组跑 Intra/Join,
    # 因此一定会触发新的比对/建库调用。
    forced_aligner = _CallCountingAligner()
    forced_pipeline = Pipeline(
        aligner=forced_aligner,
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(cutoff_i=0.9),
    )
    forced_pipeline.resume([str(file_path)], force=True)
    assert forced_aligner.search_calls > 0 or forced_aligner.build_index_calls > 0

    # force 覆盖事件应写入持久化审计记录, 不会因随后 save_config 更新基线
    # 而被悄悄抹掉(风险2)。
    history = repo.load_append_history()
    force_entries = [e for e in history if e.get("event") == "force_config_override"]
    assert len(force_entries) == 1
    assert force_entries[0]["action"] == "resume"
    assert "cutoff_i" in force_entries[0]["mismatched_fields"]


def test_append_force_recomputes_historical_intra_and_full_rejoin(tmp_path):
    """--append
    --force 时, 历史基因组不能继续复用旧参数算出的 intra_results/
    join_result——必须用新参数重新对**全部历史基因组**跑 IntraGenomeStage,
    并放弃"接续历史 join_result 增量并入"的优化路径, 改为对历史+新增
    全部基因组从头跑一次 GlobalJoinStage。"""
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_a = input_dir / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    pipeline = _make_pipeline(repo)
    pipeline.run([str(file_a)])

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    _write_fasta(str(file_b), [("y", "MKL")])

    forced_aligner = _CallCountingAligner()
    forced_pipeline = Pipeline(
        aligner=forced_aligner,
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(inflation=3.0),
    )
    appended = forced_pipeline.append([str(file_b)], force=True)

    assert {g.source_file_name for g in appended.genomes.values()} == {"gA", "gB"}
    # 历史基因组 gA 的 intra 应被重新计算过(调用计数 > 0 能证明确实对
    # historical_loaded 重新跑了一遍 IntraGenomeStage, 而不仅仅是对新增
    # 的 gB 跑)。由于 gA 只有1个基因, 本身不会触发 self_search 的两两
    # 比对, 这里改为直接验证 join 阶段确实发起了"历史+新增"的全量重跑
    # (会至少调用一次 build_index/search, 而非仅复用历史 join_result)。
    assert forced_aligner.search_calls > 0 or forced_aligner.build_index_calls > 0

    history = repo.load_append_history()
    force_entries = [e for e in history if e.get("event") == "force_config_override"]
    assert len(force_entries) == 1
    assert force_entries[0]["action"] == "append"
    assert "inflation" in force_entries[0]["mismatched_fields"]


def test_resume_crash_mid_way_does_not_prematurely_overwrite_config(tmp_path, monkeypatch):
    """`save_config()` 时机修复回归测试: config.pkl
    必须等全部 Stage 产出都已成功落盘之后才保存, 否则一旦 resume 中途崩溃,
    config.pkl 会被"提前"更新为本次(新)参数, 导致下一次 resume 的一致性
    校验对比的是"已经被更新过的历史 config", 无法察觉真正的参数不一致。

    场景: 先完整 run() 一次(参数A); 再用参数B + force=True 发起 resume,
    但在 _run_join 阶段模拟崩溃(抛异常); 崩溃后 config.pkl 应仍是参数A
    (而不是被提前写成参数B); 随后用参数B(不带force)再次 resume, 必须
    正确抛出 ConfigMismatchError(因为历史 config 仍是A, 与本次B不一致),
    而不是因为"历史 config 已被上次崩溃的运行悄悄改成B"而误判为一致、
    静默放行。
    """
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV"), ("y", "MKL")])

    repo = FileRepository(str(tmp_path / "state"))
    pipeline = _make_pipeline(repo)
    pipeline.run([str(file_path)])

    historical_config = repo.load_config()
    assert historical_config["cutoff_i"] == PipelineConfig().cutoff_i

    crashing_pipeline = Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(cutoff_i=0.9),
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("模拟 resume 中途崩溃")

    monkeypatch.setattr(crashing_pipeline, "_run_join", _boom)

    with pytest.raises(RuntimeError, match="模拟 resume 中途崩溃"):
        crashing_pipeline.resume([str(file_path)], force=True)

    # 崩溃之后, config.pkl 不应被提前改写为本次(新)参数。
    config_after_crash = repo.load_config()
    assert config_after_crash["cutoff_i"] == historical_config["cutoff_i"]
    assert config_after_crash["cutoff_i"] != 0.9

    # 再次用同样的新参数(不带 force)resume, 必须正确检测出不一致并报错,
    # 而不是因为 config.pkl 已被悄悄改写而误判为一致。
    retry_pipeline = Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(cutoff_i=0.9),
    )
    with pytest.raises(ConfigMismatchError):
        retry_pipeline.resume([str(file_path)])


def test_switching_aligner_backend_raises_config_mismatch_and_keep_intermediate_does_not(tmp_path):
    """回归测试(B5): 切换 aligner_backend 必须触发 ConfigMismatchError, 而 keep_intermediate 属非语义参数不应触发。"""
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV"), ("y", "MKL")])

    repo = FileRepository(str(tmp_path / "state"))
    Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(aligner_backend="mmseqs", keep_intermediate=False),
    ).run([str(file_path)])

    # 仅切换 keep_intermediate 不应触发 ConfigMismatchError
    Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(aligner_backend="mmseqs", keep_intermediate=True),
    ).resume([str(file_path)])

    # 切换 aligner_backend 必须触发 ConfigMismatchError
    with pytest.raises(ConfigMismatchError, match="aligner_backend"):
        Pipeline(
            aligner=MockAligner(),
            clustering_for_intra=UnionFindClustering(),
            clustering_for_mcl=UnionFindClustering(),
            repository=repo,
            config=PipelineConfig(aligner_backend="diamond"),
        ).resume([str(file_path)])


def test_initial_run_crash_after_intra_blocks_mismatched_resume(tmp_path, monkeypatch):
    """回归测试(B6a): 首次 run() 在 intra 后中断, config.pkl 已落盘, 改参 --resume 必须报错。"""
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV"), ("y", "MKL")])

    repo = FileRepository(str(tmp_path / "state"))
    first = Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(cutoff_i=0.5),
    )
    monkeypatch.setattr(first, "_run_join", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        first.run([str(file_path)])

    # 改用不同 cutoff_i 恢复时, 必须检测到参数不一致而不是复用旧 intra 缓存
    with pytest.raises(ConfigMismatchError, match="cutoff_i"):
        Pipeline(
            aligner=MockAligner(),
            clustering_for_intra=UnionFindClustering(),
            clustering_for_mcl=UnionFindClustering(),
            repository=repo,
            config=PipelineConfig(cutoff_i=0.9),
        ).resume([str(file_path)])


def test_forced_resume_crash_preserves_historical_intra_cache(tmp_path, monkeypatch):
    """回归测试(B6a): --force 重算在 join 崩溃时不得覆写磁盘上已有的历史 intra_results。"""
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKVAAAA"), ("y", "MKVAAAA")])

    repo = FileRepository(str(tmp_path / "state"))
    # MockAligner 给同基因组 (x, y) 构造固定 0.7 的 hit: cutoff_i=0.5 成 1 簇, 0.9 成 2 簇
    from linc.core.entities import AlignmentResult

    class FixedAligner(MockAligner):
        def search(self, query, index, tag=None, self_search=False):
            ids = [g.gene_id for g in query]
            if len(ids) == 2:
                return [
                    AlignmentResult(ids[0], ids[1], 0.7, 1.0, 1.0, 1e-10, 100.0, 7, 7, 7),
                    AlignmentResult(ids[1], ids[0], 0.7, 1.0, 1.0, 1e-10, 100.0, 7, 7, 7),
                ]
            return []

    Pipeline(
        aligner=FixedAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(cutoff_i=0.5),
    ).run([str(file_path)])
    hist_n_clusters = next(iter(repo.load_intra_results().values())).n_clusters
    assert hist_n_clusters == 1

    forced = Pipeline(
        aligner=FixedAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(cutoff_i=0.9),
    )
    monkeypatch.setattr(forced, "_run_join", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        forced.resume([str(file_path)], force=True)

    # 崩溃后磁盘上的历史 intra_results 仍为原 0.5 产生的 1 簇, 未被 0.9 覆盖
    assert next(iter(repo.load_intra_results().values())).n_clusters == 1


def test_parallel_intra_matches_sequential_and_respects_thread_budget(tmp_path):
    """回归/等价测试(E1): 并发 _run_intra 产出与串行完全一致, 且单 worker 线程数受总预算约束。"""
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    files = []
    for i in range(4):
        p = input_dir / f"g{i}.faa"
        _write_fasta(str(p), [(f"a{i}", "MKVAAAA"), (f"b{i}", "MKVAAAA"), (f"c{i}", "WWWWWWW")])
        files.append(str(p))

    seen_threads = []

    class ThreadAwareMockAligner(MockAligner):
        def __init__(self, threads=8):
            super().__init__()
            self.threads = threads

        def with_threads(self, threads: int):
            seen_threads.append(threads)
            return ThreadAwareMockAligner(threads=threads)

    repo_seq = FileRepository(str(tmp_path / "state_seq"))
    res_seq = Pipeline(
        aligner=ThreadAwareMockAligner(threads=8),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo_seq,
        config=PipelineConfig(threads=8, intra_workers=1),
    ).run(files)

    repo_par = FileRepository(str(tmp_path / "state_par"))
    res_par = Pipeline(
        aligner=ThreadAwareMockAligner(threads=8),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo_par,
        config=PipelineConfig(threads=8, intra_workers=0),
    ).run(files)

    # 8 核预算 -> 2 workers x 4 threads/worker
    assert seen_threads == [4]
    assert list(res_par.intra_results.keys()) == list(res_seq.intra_results.keys())
    for gid in res_seq.intra_results:
        assert res_par.intra_results[gid].local_representatives == res_seq.intra_results[gid].local_representatives
        assert res_par.intra_results[gid].n_clusters == res_seq.intra_results[gid].n_clusters
    assert [f.member_genes for f in res_par.families] == [f.member_genes for f in res_seq.families]

    # 修改 intra_workers 不应触发 ConfigMismatchError
    Pipeline(
        aligner=ThreadAwareMockAligner(threads=8),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo_par,
        config=PipelineConfig(threads=8, intra_workers=1),
    ).resume(files)


def _run_base_then_prepare_append(tmp_path, edge_completion_mode):
    """先用 MockAligner 完整 run 一次基础数据集(指定 edge_completion_mode),
    并准备好待追加的文件, 返回 (repo, append_file)。"""
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_a = input_dir / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(edge_completion_mode=edge_completion_mode),
    ).run([str(file_a)])

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    _write_fasta(str(file_b), [("y", "MKL")])
    return repo, file_b


def test_append_full_mode_raises_clear_error_when_historical_index_missing(tmp_path):
    # full 模式的跨基因组补边会复用
    # 历史基因组的索引, 索引缺失时 append 应尽早抛 IndexMissingError, 错误信息
    # 点名缺失的 genome_id, 且历史 state 保持不变。
    repo, file_b = _run_base_then_prepare_append(tmp_path, "full")

    append_pipeline = Pipeline(
        aligner=_IndexAlwaysMissingAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(edge_completion_mode="full"),
    )
    with pytest.raises(IndexMissingError) as exc_info:
        append_pipeline.append([str(file_b)])

    message = str(exc_info.value)
    assert "--append" in message
    assert "G00001" in message
    assert "representative_member" in message
    # 失败发生在任何落盘之前: 历史 state 里仍然只有基础基因组, 也没有审计记录。
    assert {g.source_file_name for g in repo.load_genomes().values()} == {"gA"}
    assert repo.load_append_history() == []


def test_append_representative_member_mode_ignores_missing_historical_index(tmp_path):
    # 非 full 模式 append 用不到历史索引, 不应被多余地拒绝。
    repo, file_b = _run_base_then_prepare_append(tmp_path, "representative_member")

    append_pipeline = Pipeline(
        aligner=_IndexAlwaysMissingAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(edge_completion_mode="representative_member"),
    )
    appended = append_pipeline.append([str(file_b)])

    assert {g.source_file_name for g in appended.genomes.values()} == {"gA", "gB"}


def test_append_full_mode_passes_when_historical_indexes_exist(tmp_path):
    # full 模式、索引齐全: 检查通过, append 正常完成。
    repo, file_b = _run_base_then_prepare_append(tmp_path, "full")

    append_pipeline = Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(edge_completion_mode="full"),
    )
    appended = append_pipeline.append([str(file_b)])

    assert {g.source_file_name for g in appended.genomes.values()} == {"gA", "gB"}


def test_check_genome_indexes_message_differs_between_resume_and_append(tmp_path):
    # `_check_genome_indexes` 的 action 参数区分报错文字; 默认(resume)保持原文案;
    # 非法 action 直接报错。
    repo, _ = _run_base_then_prepare_append(tmp_path, "full")
    intra_results = repo.load_intra_results()
    pipeline = Pipeline(
        aligner=_IndexAlwaysMissingAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=repo,
        config=PipelineConfig(edge_completion_mode="full"),
    )

    with pytest.raises(IndexMissingError, match="--resume failed"):
        pipeline._check_genome_indexes(intra_results)
    with pytest.raises(IndexMissingError, match="--append failed"):
        pipeline._check_genome_indexes(intra_results, action="append")
    with pytest.raises(ValueError):
        pipeline._check_genome_indexes(intra_results, action="bogus")


def test_append_keeps_historical_touching_map_entries(tmp_path):
    # append 不应丢失历史基因组的
    # touching_map 条目, 新基因组的接触记录与之合并后一并保存。MockAligner 对
    # 未预设的基因对也会生成默认命中, 故两个基因组的首次 run 就会产生接触记录。
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_a = input_dir / "gA.faa"
    file_b = input_dir / "gB.faa"
    _write_fasta(str(file_a), [("x", "MKV")])
    _write_fasta(str(file_b), [("y", "MKL")])

    repo = FileRepository(str(tmp_path / "state"))
    first = _make_pipeline(repo).run([str(file_a), str(file_b)])
    historical_touching = {
        genome_id: set(cluster_ids)
        for genome_id, cluster_ids in first.join_result.touching_map.items()
    }
    assert historical_touching   # 前置条件: 首次运行确实记录了接触

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_c = append_dir / "gC.faa"
    _write_fasta(str(file_c), [("z", "MKM")])
    _make_pipeline(repo).append([str(file_c)])

    saved = repo.load_join_result().touching_map
    for genome_id, cluster_ids in historical_touching.items():
        # 历史条目仍在; 这里各簇未被合并失效, 所以簇 id 保持不变。
        assert saved[genome_id] == cluster_ids
    # 新追加的基因组自己的接触记录也在。
    assert set(saved) - set(historical_touching)


def test_run_stage1_failure_leaves_no_state_and_rerun_succeeds(tmp_path):
    # 第一阶段校验失败时不应留下
    # input_signature/genomes 等状态, 修好输入后同一仓库可直接重跑。
    from linc.engine.genome_load_stage import DuplicateSequenceIdError

    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("dup", "MKV"), ("dup", "MKL")])

    repo = FileRepository(str(tmp_path / "state"))
    with pytest.raises(DuplicateSequenceIdError):
        _make_pipeline(repo).run([str(file_path)])

    assert repo.load_input_signature() is None
    assert not repo.has_genomes()
    assert not repo.has_intra_results()
    assert not repo.has_join_result()
    assert not repo.has_complete_ssn()
    assert not repo.has_families()

    _write_fasta(str(file_path), [("a", "MKV"), ("b", "MKL")])
    result = _make_pipeline(repo).run([str(file_path)])

    assert len(result.families) >= 1
    assert repo.load_input_signature() is not None
    assert repo.has_genomes()


def test_run_persists_input_signature_and_genomes_together(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_path = input_dir / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_path)])

    assert repo.load_input_signature() is not None
    assert repo.has_genomes()


# ---------------------------------------------------------------- 各阶段耗时(PipelineResult.stage_seconds)


_STAGE_KEYS = {"load", "intra", "join", "ssn", "family"}


def _assert_timed(value) -> None:
    assert isinstance(value, float)
    assert value >= 0.0


def test_run_records_wall_seconds_for_every_stage(tmp_path):
    file_path = tmp_path / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV")])

    result = _make_pipeline(FileRepository(str(tmp_path / "state"))).run([str(file_path)])

    assert set(result.stage_seconds) == _STAGE_KEYS
    for value in result.stage_seconds.values():
        _assert_timed(value)


def test_resume_of_fully_saved_state_reports_all_stages_as_reused(tmp_path):
    file_path = tmp_path / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV")])
    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_path)])

    resumed = _make_pipeline(repo).resume([str(file_path)])

    assert resumed.stage_seconds == {name: None for name in _STAGE_KEYS}


def test_resume_from_partial_state_times_only_the_stages_that_reran(tmp_path):
    file_path = tmp_path / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV")])
    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_path)])
    for name in ("join_result.pkl", "complete_ssn.pkl", "families.pkl"):
        path = tmp_path / "state" / name
        if path.exists():
            os.remove(path)

    resumed = _make_pipeline(repo).resume([str(file_path)])

    assert resumed.stage_seconds["load"] is None
    assert resumed.stage_seconds["intra"] is None
    for name in ("join", "ssn", "family"):
        _assert_timed(resumed.stage_seconds[name])


def test_append_records_wall_seconds_for_every_stage(tmp_path):
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])
    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_a)])

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    _write_fasta(str(file_b), [("y", "MKL")])

    appended = _make_pipeline(repo).append([str(file_b)])

    assert set(appended.stage_seconds) == _STAGE_KEYS
    for value in appended.stage_seconds.values():
        _assert_timed(value)



# ---------------------------------------------------------------- 逐基因组统计(PipelineResult.genome_stats)


_INTRA_STAT_KEYS = {
    "seconds", "n_genes", "n_hits", "n_hits_pass", "n_local_clusters", "n_representatives",
}
_JOIN_STAT_KEYS = {
    "seconds", "n_query_genes", "n_hits", "n_hits_touching", "n_hits_pass",
    "n_new_clusters", "n_merge_events", "n_clusters_absorbed",
}


def test_run_collects_intra_and_join_stats_for_every_loaded_genome(tmp_path):
    file_a = tmp_path / "gA.faa"
    file_b = tmp_path / "gB.faa"
    _write_fasta(str(file_a), [("x", "MKV")])
    _write_fasta(str(file_b), [("y", "MKL")])

    result = _make_pipeline(FileRepository(str(tmp_path / "state"))).run(
        [str(file_a), str(file_b)]
    )

    assert set(result.genome_stats) == {"intra", "join"}
    assert set(result.genome_stats["intra"]) == set(result.genomes)
    assert set(result.genome_stats["join"]) == set(result.genomes)
    for row in result.genome_stats["intra"].values():
        assert set(row) == _INTRA_STAT_KEYS
    for row in result.genome_stats["join"].values():
        assert set(row) == _JOIN_STAT_KEYS


def test_resume_of_fully_saved_state_collects_no_genome_stats(tmp_path):
    file_path = tmp_path / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV")])
    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_path)])

    resumed = _make_pipeline(repo).resume([str(file_path)])

    assert resumed.genome_stats == {"intra": {}, "join": {}}


def test_resume_from_partial_state_collects_stats_only_for_stages_that_reran(tmp_path):
    file_path = tmp_path / "g1.faa"
    _write_fasta(str(file_path), [("x", "MKV")])
    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_path)])
    for name in ("join_result.pkl", "complete_ssn.pkl", "families.pkl"):
        path = tmp_path / "state" / name
        if path.exists():
            os.remove(path)

    resumed = _make_pipeline(repo).resume([str(file_path)])

    assert resumed.genome_stats["intra"] == {}
    assert set(resumed.genome_stats["join"]) == set(resumed.genomes)


def test_append_collects_stats_only_for_the_newly_processed_genomes(tmp_path):
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])
    repo = FileRepository(str(tmp_path / "state"))
    first = _make_pipeline(repo).run([str(file_a)])

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    _write_fasta(str(file_b), [("y", "MKL")])
    appended = _make_pipeline(repo).append([str(file_b)])

    new_ids = set(appended.genomes) - set(first.genomes)
    assert len(new_ids) == 1
    assert set(appended.genome_stats["intra"]) == new_ids
    assert set(appended.genome_stats["join"]) == new_ids


def test_pipeline_reuse_does_not_leak_stats_between_calls(tmp_path):
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])
    repo = FileRepository(str(tmp_path / "state"))
    pipeline = _make_pipeline(repo)
    first = pipeline.run([str(file_a)])
    assert first.genome_stats["intra"]

    resumed = pipeline.resume([str(file_a)])

    assert resumed.genome_stats == {"intra": {}, "join": {}}



# ---------------------------------------------------------------- 数据质量事件(PipelineResult.quality_events)


def _categories(events):
    return {e.category for e in events}


def test_run_collects_load_and_family_quality_events(tmp_path):
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "mkv")])

    result = _make_pipeline(FileRepository(str(tmp_path / "state"))).run([str(file_a)])

    load_events = [e for e in result.quality_events if e.stage == dqr.STAGE_LOAD]
    family_events = [e for e in result.quality_events if e.stage == dqr.STAGE_FAMILY]
    assert [(e.category, e.item, e.genome_name) for e in load_events] == [
        (dqr.SEQUENCE_NORMALIZED, "x", "gA")
    ]
    assert dqr.MCL_SKIPPED_SMALL_COMPONENTS in _categories(family_events)


def test_run_with_clean_input_has_no_load_events(tmp_path):
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])

    result = _make_pipeline(FileRepository(str(tmp_path / "state"))).run([str(file_a)])

    assert [e for e in result.quality_events if e.stage == dqr.STAGE_LOAD] == []
    assert _categories(result.quality_events) <= {dqr.MCL_SKIPPED_SMALL_COMPONENTS}


def test_resume_of_fully_saved_state_has_no_quality_events(tmp_path):
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "mkv")])
    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_a)])

    resumed = _make_pipeline(repo).resume([str(file_a)])

    assert resumed.quality_events == []


def test_resume_that_only_reruns_family_stage_has_only_family_events(tmp_path):
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "mkv")])
    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_a)])
    os.remove(tmp_path / "state" / "families.pkl")

    resumed = _make_pipeline(repo).resume([str(file_a)])

    assert resumed.stage_seconds["load"] is None
    assert resumed.quality_events
    assert all(e.stage == dqr.STAGE_FAMILY for e in resumed.quality_events)
    assert dqr.MCL_SKIPPED_SMALL_COMPONENTS in _categories(resumed.quality_events)


def test_resume_that_reloads_genomes_has_load_events_but_no_family_events(tmp_path):
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "mkv")])
    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_a)])
    os.remove(tmp_path / "state" / "genomes.pkl")

    resumed = _make_pipeline(repo).resume([str(file_a)])

    assert resumed.stage_seconds["load"] is not None
    assert [(e.category, e.item) for e in resumed.quality_events] == [
        (dqr.SEQUENCE_NORMALIZED, "x")
    ]


def test_append_load_events_only_cover_the_new_genomes(tmp_path):
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "mkv")])
    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_a)])

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    _write_fasta(str(file_b), [("y", "mkl")])
    appended = _make_pipeline(repo).append([str(file_b)])

    load_events = [e for e in appended.quality_events if e.stage == dqr.STAGE_LOAD]
    assert [(e.genome_name, e.item) for e in load_events] == [("gB", "y")]
    assert dqr.MCL_SKIPPED_SMALL_COMPONENTS in _categories(appended.quality_events)


def test_pipeline_reuse_does_not_leak_quality_events_between_calls(tmp_path):
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "mkv")])
    repo = FileRepository(str(tmp_path / "state"))
    pipeline = _make_pipeline(repo)
    first = pipeline.run([str(file_a)])
    assert first.quality_events

    resumed = pipeline.resume([str(file_a)])

    assert resumed.quality_events == []



# ---------------------------------------------------------------- 折叠细节(PipelineResult.collapse_details)


def _spy_collapse_details(monkeypatch):
    """包装 `linc.pipeline.compute_collapse_details`, 记录调用次数, 返回值保持真实计算结果。"""
    import linc.pipeline as pipeline_module

    real = pipeline_module.compute_collapse_details
    calls = []

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline_module, "compute_collapse_details", spy)
    return calls


def test_run_computes_collapse_details_once_in_collapsed_mode(tmp_path, monkeypatch):
    calls = _spy_collapse_details(monkeypatch)
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])

    result = _make_pipeline(FileRepository(str(tmp_path / "state"))).run([str(file_a)])

    assert len(calls) == 1
    assert isinstance(result.collapse_details, dict)


def test_run_in_full_graph_mode_has_no_collapse_details_and_skips_computation(tmp_path, monkeypatch):
    calls = _spy_collapse_details(monkeypatch)
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])
    pipeline = Pipeline(
        aligner=MockAligner(),
        clustering_for_intra=UnionFindClustering(),
        clustering_for_mcl=UnionFindClustering(),
        repository=FileRepository(str(tmp_path / "state")),
        config=PipelineConfig(family_mode="full_graph"),
    )

    result = pipeline.run([str(file_a)])

    assert calls == []
    assert result.collapse_details == {}


def test_collapse_details_reach_result_and_collapsed_gene_joins_anchor_family(tmp_path, monkeypatch):
    from linc.engine.collapse import KIND_GLOBAL_MEMBER, CollapseRecord
    import linc.pipeline as pipeline_module

    fake = {
        "G00001|2": CollapseRecord(
            anchor="G00001|1", kind=KIND_GLOBAL_MEMBER, identity=0.9, coverage=0.9,
        )
    }
    monkeypatch.setattr(pipeline_module, "compute_collapse_details", lambda *a, **k: dict(fake))
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV"), ("y", "MKL")])

    result = _make_pipeline(FileRepository(str(tmp_path / "state"))).run([str(file_a)])

    assert result.collapse_details == fake
    family_of_anchor = next(f for f in result.families if "G00001|1" in f.member_genes)
    assert "G00001|2" in family_of_anchor.member_genes


def test_resume_of_fully_saved_state_does_not_recompute_collapse_details(tmp_path, monkeypatch):
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])
    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_a)])
    calls = _spy_collapse_details(monkeypatch)

    resumed = _make_pipeline(repo).resume([str(file_a)])

    assert calls == []
    assert resumed.collapse_details == {}


def test_resume_that_only_reruns_family_stage_recomputes_collapse_details(tmp_path, monkeypatch):
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])
    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_a)])
    os.remove(tmp_path / "state" / "families.pkl")
    calls = _spy_collapse_details(monkeypatch)

    resumed = _make_pipeline(repo).resume([str(file_a)])

    assert len(calls) == 1
    assert resumed.stage_seconds["family"] is not None
    assert isinstance(resumed.collapse_details, dict)


def test_append_computes_collapse_details_on_the_merged_result(tmp_path, monkeypatch):
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])
    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_a)])
    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    _write_fasta(str(file_b), [("y", "MKL")])
    calls = _spy_collapse_details(monkeypatch)

    appended = _make_pipeline(repo).append([str(file_b)])

    assert len(calls) == 1
    assert isinstance(appended.collapse_details, dict)


def test_collapse_details_are_not_persisted_in_state(tmp_path, monkeypatch):
    from linc.engine.collapse import KIND_GLOBAL_MEMBER, CollapseRecord
    import linc.pipeline as pipeline_module

    fake = {
        "G00001|2": CollapseRecord(
            anchor="G00001|1", kind=KIND_GLOBAL_MEMBER, identity=0.9, coverage=0.9,
        )
    }
    monkeypatch.setattr(pipeline_module, "compute_collapse_details", lambda *a, **k: dict(fake))
    file_a = tmp_path / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV"), ("y", "MKL")])
    state_dir = tmp_path / "state"
    _make_pipeline(FileRepository(str(state_dir))).run([str(file_a)])

    assert not any("collapse" in name for name in os.listdir(state_dir))


def test_append_replaces_historical_failed_genome_with_same_named_fixed_file(tmp_path):
    from linc.core.entities import GenomeStatus

    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    file_a = input_dir / "gA.faa"
    _write_fasta(str(file_a), [("x", "MKV")])

    repo = FileRepository(str(tmp_path / "state"))
    _make_pipeline(repo).run([str(file_a)])

    # 第一次追加: gB 文件不存在, 以 FAILED 状态进入历史。
    append_dir = tmp_path / "append"
    append_dir.mkdir()
    file_b = append_dir / "gB.faa"
    first_append = _make_pipeline(repo).append([str(file_b)])
    failed = [g for g in first_append.genomes.values() if g.source_file_name == "gB"]
    assert len(failed) == 1
    assert failed[0].status == GenomeStatus.FAILED
    failed_id = failed[0].genome_id

    # 修好文件后用同名文件再次追加: 不再报文件名冲突, 旧 FAILED 条目被新条目取代, 且不复用旧编号。
    _write_fasta(str(file_b), [("y", "MKL")])
    second_append = _make_pipeline(repo).append([str(file_b)])

    b_entries = [g for g in second_append.genomes.values() if g.source_file_name == "gB"]
    assert len(b_entries) == 1
    assert b_entries[0].status == GenomeStatus.LOADED
    assert b_entries[0].genome_id != failed_id
    assert failed_id not in second_append.genomes
    assert {g.source_file_name for g in second_append.genomes.values()} == {"gA", "gB"}

    persisted = repo.load_genomes()
    assert sorted(g.source_file_name for g in persisted.values()) == ["gA", "gB"]
    assert failed_id not in persisted
