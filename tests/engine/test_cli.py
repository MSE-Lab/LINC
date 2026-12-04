"""linc.cli 的 CLI 集成测试(使用 typer.testing.CliRunner)。

本文件全部用例默认通过 autouse fixture 将 `linc.cli._build_aligner` monkeypatch 为
返回 MockAligner(MockAligner 不再作为 CLI 可选项暴露,
不引入隐藏的 --aligner 后门参数, 这类集成测试本意是验证 CLI 参数校验/日志/
摘要文件格式, 不需要依赖本机安装真实 mmseqs/diamond, 也不需要调用子进程)。"""
import json
import os

import pytest
from typer.testing import CliRunner

import linc.cli as cli_module
from linc.adapters.aligners.mock_adapter import MockAligner
from linc.adapters.clustering.union_find_adapter import UnionFindClustering
from linc.cli import app
# 在模块加载阶段(所有 autouse fixture 尚未运行前)捕获真实的 _build_aligner,
# 避免测试内部 "from linc.cli import _build_aligner" 在 fixture 已将其
# monkeypatch 为 MockAligner lambda 之后才读取、从而拿到被替换后的版本
# (否则 test_run_invalid_aligner_exits_with_error 会失效)。
_real_build_aligner = cli_module._build_aligner
_real_build_clustering = cli_module._build_clustering

runner = CliRunner()


@pytest.fixture(autouse=True)
def _use_mock_aligner(monkeypatch):
    monkeypatch.setattr(cli_module, "_build_aligner", lambda *a, **kw: MockAligner())


@pytest.fixture(autouse=True)
def _use_fake_clustering(monkeypatch):
    # FamilyRefineStage 的 MCL 细分步骤要求本机已安装系统级 mcl, 单测环境
    # 不应该强依赖该外部二进制; UnionFindClustering 同样满足 ClusteringPort
    # 接口(cluster(graph, **params) -> List[Set[str]]), 对每个连通分量
    # (本身已经是连通的子图)返回其自身作为唯一簇, 足以验证 CLI 层面的
    # 参数校验/日志/摘要文件格式, 不需要真实 MCL 聚类效果。
    monkeypatch.setattr(cli_module, "_build_clustering", lambda *a, **kw: UnionFindClustering())


STUB_TOOL_VERSIONS = {"mmseqs": "stub-mmseqs", "mcl": "stub-mcl"}


@pytest.fixture(autouse=True)
def _stub_tool_versions(monkeypatch):
    # run_manifest.json 会记录外部工具版本; 固定返回值, 避免单测去调用本机真实的 mmseqs/mcl 子进程。
    monkeypatch.setattr(
        cli_module, "collect_tool_versions", lambda aligner_backend: dict(STUB_TOOL_VERSIONS)
    )


def _write_fasta(path: str, records: list) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for header, sequence in records:
            fh.write(f">{header}\n{sequence}\n")


def test_run_loads_genomes_and_writes_summary(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV"), ("g2", "MKVLA")])

    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 0
    assert "1 loaded" in result.stdout

    summary_path = output_dir / "load_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_genomes"] == 1
    assert summary["loaded_count"] == 1
    assert summary["failed_count"] == 0
    genome_entry = next(iter(summary["genomes"].values()))
    assert genome_entry["gene_count"] == 2
    assert genome_entry["source_file_name"] == "genome01"


def test_run_reports_failed_genomes_without_crashing(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "good.faa"), [("g1", "MK")])
    (input_dir / "empty.faa").write_text("", encoding="utf-8")

    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 0
    assert "1 failed" in result.stdout

    summary = json.loads((output_dir / "load_summary.json").read_text(encoding="utf-8"))
    failed_id = summary["failed_genome_ids"][0]
    assert summary["genomes"][failed_id]["source_file_name"] == "empty"
    assert failed_id in result.stdout


def test_run_cutoff_i_greater_than_cutoff_ii_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir),
            "--cutoff-i", "0.9", "--cutoff-ii", "0.5",
        ],
    )

    assert result.exit_code != 0
    assert not output_dir.exists()


def test_run_cutoff_i_equal_to_cutoff_ii_is_allowed(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir),
            "--cutoff-i", "0.5", "--cutoff-ii", "0.5",
        ],
    )

    assert result.exit_code == 0


def test_run_nonexistent_input_dir_exits_with_error(tmp_path):
    missing_dir = str(tmp_path / "does_not_exist")
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["run", "-i", missing_dir, "-o", str(output_dir)]
    )

    assert result.exit_code != 0
    assert not output_dir.exists()


def test_run_empty_input_dir_exits_with_error(tmp_path):
    """输入目录下未发现任何 FASTA
    文件时应直接报错退出, 而不是"成功"产出一份空结果(此前的行为)。
    """
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 1
    assert not (output_dir / "load_summary.json").exists()


def test_run_writes_intra_summary_for_loaded_genomes(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    # g1/g2 序列长度相同 -> MockAligner 默认模式下 identity=1.0, 会被聚为同一簇;
    # g3 长度差异很大 -> 与 g1/g2 不成簇, 为孤儿基因。
    _write_fasta(
        str(input_dir / "genome01.faa"),
        [("g1", "MKV"), ("g2", "MKL"), ("g3", "MKVLAQWERTYUIOPASDFGH")],
    )

    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 0
    assert "Representatives:" in result.stdout

    intra_summary_path = output_dir / "intra_summary.json"
    assert intra_summary_path.exists()
    intra_summary = json.loads(intra_summary_path.read_text(encoding="utf-8"))
    assert intra_summary["total_genes"] == 3
    genome_summary = next(iter(intra_summary["genomes"].values()))
    assert genome_summary["n_genes"] == 3
    assert genome_summary["n_orphans"] >= 1


def test_run_intra_summary_skipped_for_failed_genomes(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    (input_dir / "empty.faa").write_text("", encoding="utf-8")

    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 0
    intra_summary = json.loads(
        (output_dir / "intra_summary.json").read_text(encoding="utf-8")
    )
    assert intra_summary["total_genes"] == 0
    assert intra_summary["genomes"] == {}


def test_run_writes_join_summary_across_genomes(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV"), ("g2", "MKL")])
    _write_fasta(str(input_dir / "genome02.faa"), [("g3", "MKV")])

    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 0
    assert "Clusters:" in result.stdout

    join_summary_path = output_dir / "join_summary.json"
    assert join_summary_path.exists()
    join_summary = json.loads(join_summary_path.read_text(encoding="utf-8"))
    load_summary = json.loads((output_dir / "load_summary.json").read_text(encoding="utf-8"))
    assert set(join_summary["processing_order"]) == set(load_summary["genomes"].keys())
    assert join_summary["n_clusters_final"] >= 1
    assert join_summary["n_representatives_final"] >= 1
    assert isinstance(join_summary["clusters"], list)


def test_run_join_summary_empty_when_no_genomes_loaded(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    (input_dir / "empty.faa").write_text("", encoding="utf-8")

    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 0
    join_summary = json.loads(
        (output_dir / "join_summary.json").read_text(encoding="utf-8")
    )
    assert join_summary["processing_order"] == []
    assert join_summary["n_clusters_final"] == 0
    assert join_summary["n_representatives_final"] == 0


def test_run_writes_ssn_summary_with_default_mode(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV"), ("g2", "MKL")])
    _write_fasta(str(input_dir / "genome02.faa"), [("g3", "MKV")])

    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 0
    assert "SSN edges:" in result.stdout

    ssn_summary_path = output_dir / "ssn_summary.json"
    assert ssn_summary_path.exists()
    ssn_summary = json.loads(ssn_summary_path.read_text(encoding="utf-8"))
    assert ssn_summary["edge_completion_mode"] == "representative_member"
    assert isinstance(ssn_summary["n_edges"], int)


def test_run_edge_completion_mode_none_is_accepted(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        ["run", "-i", str(input_dir), "-o", str(output_dir), "--edge-completion-mode", "none"],
    )

    assert result.exit_code == 0
    ssn_summary = json.loads((output_dir / "ssn_summary.json").read_text(encoding="utf-8"))
    assert ssn_summary["edge_completion_mode"] == "none"


def test_run_invalid_edge_completion_mode_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        ["run", "-i", str(input_dir), "-o", str(output_dir), "--edge-completion-mode", "bogus"],
    )

    assert result.exit_code != 0
    assert not output_dir.exists()


def test_run_invalid_mega_cluster_warning_threshold_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir),
            "--mega-cluster-warning-threshold", "0",
        ],
    )

    assert result.exit_code != 0
    assert not output_dir.exists()


def test_run_invalid_aligner_exits_with_error(tmp_path):
    """--aligner 取值非法(含已移除的 "mock")应报错退出, 不产出任何摘要文件
    (mock 不再作为 CLI 可选项暴露; 由于本用例要
    验证"真实 _build_aligner 对非法取值返回 None"的分支, 这里不使用
    autouse fixture 注入的 MockAligner, 而是单独 monkeypatch 还原真实
    _build_aligner 行为)。
    """
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    import pytest as _pytest
    monkeypatch = _pytest.MonkeyPatch()
    monkeypatch.setattr(cli_module, "_build_aligner", _real_build_aligner)
    try:
        result = runner.invoke(
            app,
            ["run", "-i", str(input_dir), "-o", str(output_dir), "--aligner", "mock"],
        )
    finally:
        monkeypatch.undo()

    assert result.exit_code != 0
    assert not output_dir.exists()


def test_run_missing_aligner_binary_exits_cleanly_without_traceback(tmp_path, monkeypatch):
    """当 `_build_aligner()` 因缺失
    外部二进制(如 mmseqs 未安装)抛出 `RuntimeError` 时, CLI 应以干净的
    `Exit(1)` + 红色错误信息退出, 而不是暴露未捕获的 Python traceback。
    """
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    def _raise(*args, **kwargs):
        raise RuntimeError("mmseqs executable not found, please install mmseqs2 first")

    monkeypatch.setattr(cli_module, "_build_aligner", _raise)

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "mmseqs executable not found" in result.stdout or "mmseqs executable not found" in (result.stderr or "")


def test_run_missing_clustering_binary_exits_cleanly_without_traceback(tmp_path, monkeypatch):
    """当 `_build_clustering()` 因
    缺失外部二进制(如 mcl 未安装)抛出 `RuntimeError` 时, CLI 应以干净的
    `Exit(1)` + 红色错误信息退出, 而不是暴露未捕获的 Python traceback。
    """
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    def _raise(*args, **kwargs):
        raise RuntimeError("mcl executable not found, please install mcl first")

    monkeypatch.setattr(cli_module, "_build_clustering", _raise)

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "mcl executable not found" in result.stdout or "mcl executable not found" in (result.stderr or "")


def test_run_exits_with_error_when_output_dir_already_locked(tmp_path):
    """若 `-o` 目录已被另一个正在
    运行的 linc 进程持有独占锁, 本次 `run()` 应立即报错退出, 而不是并发
    修改同一目录下的中间文件/state(不排队等待)。
    """
    import fcntl

    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    work_dir = output_dir / "linc_work"
    work_dir.mkdir(parents=True)
    lock_path = work_dir / "pipeline.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
        assert result.exit_code == 1
        assert "pipeline.lock" in (result.stdout or "") + (result.stderr or "") or \
            "in use by another running linc" in (result.stdout or "") + (result.stderr or "")
        # 未产出任何 Stage 结果(未触及锁保护范围内的任何文件)。
        assert not (output_dir / "load_summary.json").exists()
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_run_releases_lock_after_completion_allowing_subsequent_run(tmp_path):
    """命令正常结束后应释放锁,
    后续对同一 `-o` 目录的调用(如 --resume)应能正常获取锁并执行。
    """
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0

    second = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"]
    )
    assert second.exit_code == 0


def test_run_full_edge_completion_mode_end_to_end(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV"), ("g2", "MKL")])
    _write_fasta(str(input_dir / "genome02.faa"), [("g3", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        ["run", "-i", str(input_dir), "-o", str(output_dir), "--edge-completion-mode", "full"],
    )

    assert result.exit_code == 0
    ssn_summary = json.loads((output_dir / "ssn_summary.json").read_text(encoding="utf-8"))
    assert ssn_summary["edge_completion_mode"] == "full"


def test_run_writes_family_summary_and_orthogroups(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV"), ("g2", "MKL")])
    _write_fasta(str(input_dir / "genome02.faa"), [("g3", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 0
    assert "Families:" in result.stdout

    family_summary_path = output_dir / "family_summary.json"
    assert family_summary_path.exists()
    family_summary = json.loads(family_summary_path.read_text(encoding="utf-8"))
    assert family_summary["inflation"] == pytest.approx(1.5)
    assert family_summary["edge_weight_mode"] == "identity_x_coverage"
    assert isinstance(family_summary["n_families"], int)
    assert family_summary["n_families"] >= 1
    for family in family_summary["families"]:
        assert family["family_id"].startswith("OG")
        assert family["size"] >= 1

    orthogroups_path = output_dir / "Orthogroups.txt"
    assert orthogroups_path.exists()
    content = orthogroups_path.read_text(encoding="utf-8")
    lines = content.strip().splitlines()
    assert len(lines) == family_summary["n_families"]
    for line in lines:
        # 格式与 OrthoFinder 一致: "OG0000000: gene_1 gene_2 ..."
        assert "\t" not in line
        og_id, members = line.split(": ", 1)
        assert og_id.startswith("OG")
        assert len(og_id) == len("OG0000000")
        assert len(members.split(" ")) >= 1
    # 核心修复验证: Orthogroups.txt 中的成员 ID
    # 必须是原始 FASTA header("g1"/"g2"/"g3"), 不能是 LINC 内部重编码后的
    # gene_id(形如 "G00001|1")。
    assert "|" not in content
    all_members = " ".join(line.split(": ", 1)[1] for line in lines)
    for original_id in ("g1", "g2", "g3"):
        assert original_id in all_members.split(" ")


def test_run_custom_inflation_and_edge_weight_mode(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir),
            "--inflation", "2.0", "--edge-weight-mode", "bitscore",
        ],
    )

    assert result.exit_code == 0
    family_summary = json.loads(
        (output_dir / "family_summary.json").read_text(encoding="utf-8")
    )
    assert family_summary["inflation"] == pytest.approx(2.0)
    assert family_summary["edge_weight_mode"] == "bitscore"


def test_run_invalid_inflation_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        ["run", "-i", str(input_dir), "-o", str(output_dir), "--inflation", "0"],
    )

    assert result.exit_code != 0
    assert not output_dir.exists()


def test_run_family_summary_records_default_mcl_min_component_size(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    family_summary = json.loads(
        (output_dir / "family_summary.json").read_text(encoding="utf-8")
    )
    assert family_summary["mcl_min_component_size"] == 5


def test_run_custom_mcl_min_component_size_is_recorded(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir),
            "--mcl-min-component-size", "2",
        ],
    )

    assert result.exit_code == 0
    family_summary = json.loads(
        (output_dir / "family_summary.json").read_text(encoding="utf-8")
    )
    assert family_summary["mcl_min_component_size"] == 2


def test_run_invalid_mcl_min_component_size_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir),
            "--mcl-min-component-size", "0",
        ],
    )

    assert result.exit_code != 0
    assert not output_dir.exists()


def test_run_invalid_edge_weight_mode_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir),
            "--edge-weight-mode", "bogus",
        ],
    )

    assert result.exit_code != 0
    assert not output_dir.exists()


def test_run_invalid_edge_weight_alpha_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir),
            "--edge-weight-alpha", "1.5",
        ],
    )

    assert result.exit_code != 0
    assert not output_dir.exists()


# ---- --resume / -a/--append 持久化相关测试 ----

def test_run_resume_and_append_together_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    append_dir = tmp_path / "append"
    append_dir.mkdir()
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir),
            "--resume", "-a", str(append_dir),
        ],
    )

    assert result.exit_code != 0


def test_run_resume_without_prior_run_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"],
    )

    assert result.exit_code != 0


def test_run_resume_after_full_run_succeeds_and_matches(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV"), ("g2", "MKL")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0

    second = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"],
    )
    assert second.exit_code == 0

    join_summary = json.loads((output_dir / "join_summary.json").read_text(encoding="utf-8"))
    assert join_summary["n_clusters_final"] >= 1


def test_run_resume_with_mismatched_input_dir_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0

    other_input_dir = tmp_path / "genomes2"
    other_input_dir.mkdir()
    _write_fasta(str(other_input_dir / "genome02.faa"), [("g1", "MKV")])

    result = runner.invoke(
        app, ["run", "-i", str(other_input_dir), "-o", str(output_dir), "--resume"],
    )
    assert result.exit_code != 0
    assert "history" in result.stdout or "history" in (result.stderr or "")


def test_run_resume_with_same_filename_but_changed_content_exits_with_error(tmp_path):
    # resume/append 签名采用 大小+mtime(而非完整内容 MD5, 兼顾性能): 文件名不变, 但内容(进而
    # 大小)被替换, 应被新签名拦住, 而不是像旧逻辑(仅比 basename)那样静默通过。
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    fasta_path = input_dir / "genome01.faa"
    _write_fasta(str(fasta_path), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0

    # 同名文件, 内容被替换(序列变长, 文件大小随之变化)。
    _write_fasta(str(fasta_path), [("g1", "MKVLSTRAYQWERTYUIOPASDFGHJKLZXCVBNM")])

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"],
    )
    assert result.exit_code != 0
    assert "history" in result.stdout or "history" in (result.stderr or "")


def test_run_resume_with_legacy_basename_only_signature_still_works(tmp_path):
    # 兼容历史遗留的旧版签名格式(纯 basename 字符串列表):
    # 文件集合未变时应正常 resume 成功, 只是校验精度退化为仅比对文件名。
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV"), ("g2", "MKL")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0

    # 手动把已持久化的签名改写为旧版格式(纯 basename 字符串列表)。
    from linc.adapters.storage.file_repo import FileRepository
    state_dir = os.path.join(str(output_dir), "linc_work", "state")
    repo = FileRepository(state_dir)
    repo.save_input_signature(["genome01.faa"])

    second = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"],
    )
    assert second.exit_code == 0


def test_run_append_nonexistent_dir_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir),
            "-a", str(tmp_path / "does_not_exist"),
        ],
    )
    assert result.exit_code != 0


def test_run_append_empty_dir_exits_with_error(tmp_path):
    """-a/--append 指向的目录下未
    发现任何 FASTA 文件时应直接报错退出, 而不是"成功"但实际未追加任何
    内容(此前的行为)。
    """
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0

    append_dir = tmp_path / "append"
    append_dir.mkdir()

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "-a", str(append_dir)],
    )
    assert result.exit_code == 1
    load_summary_before = json.loads((output_dir / "load_summary.json").read_text(encoding="utf-8"))
    assert load_summary_before["total_genomes"] == 1


def test_run_append_without_complete_prior_state_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0

    # 人为破坏一个 Stage 的历史产出, 模拟"上次运行未完整结束"
    families_path = output_dir / "linc_work" / "state" / "families.pkl"
    assert families_path.exists()
    families_path.unlink()

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    _write_fasta(str(append_dir / "genome02.faa"), [("g2", "MKV")])

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "-a", str(append_dir)],
    )
    assert result.exit_code != 0
    assert "families" in result.stdout or "families" in (result.stderr or "")


def test_run_append_adds_new_genome_to_existing_result(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV"), ("g2", "MKL")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0
    first_load_summary = json.loads((output_dir / "load_summary.json").read_text(encoding="utf-8"))
    assert first_load_summary["total_genomes"] == 1

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    _write_fasta(str(append_dir / "genome02.faa"), [("g3", "MKV")])

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "-a", str(append_dir)],
    )

    assert result.exit_code == 0
    load_summary = json.loads((output_dir / "load_summary.json").read_text(encoding="utf-8"))
    assert load_summary["total_genomes"] == 2
    source_names = {g["source_file_name"] for g in load_summary["genomes"].values()}
    assert source_names == {"genome01", "genome02"}


def test_run_append_conflicting_genome_id_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    # 与历史 genome01 同名(genome_id 冲突)
    _write_fasta(str(append_dir / "genome01.faa"), [("g2", "MKL")])

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "-a", str(append_dir)],
    )
    assert result.exit_code != 0


# ---- resume/append 算法参数一致性校验 ----

def test_run_resume_with_different_cutoff_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir), "--resume",
            "--cutoff-i", "0.9",
        ],
    )
    assert result.exit_code != 0
    assert "cutoff_i" in result.stdout or "cutoff_i" in (result.stderr or "")


def test_run_resume_with_different_cutoff_and_force_succeeds(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir), "--resume",
            "--cutoff-i", "0.9", "--cutoff-ii", "0.95", "--force",
        ],
    )
    assert result.exit_code == 0


def test_run_append_with_different_inflation_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    _write_fasta(str(append_dir / "genome02.faa"), [("g2", "MKV")])

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir),
            "-a", str(append_dir), "--inflation", "3.0",
        ],
    )
    assert result.exit_code != 0
    assert "inflation" in result.stdout or "inflation" in (result.stderr or "")


# ---- 序列 ID 唯一性校验: 重复/空 ID 即中断 ----

def test_run_duplicate_sequence_id_across_genomes_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("gene1", "MKV")])
    _write_fasta(str(input_dir / "genome02.faa"), [("gene1", "MKL")])
    output_dir = tmp_path / "out"

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 1
    message = result.stdout + (result.stderr or "")
    assert "gene1" in message
    assert not (output_dir / "Orthogroups.txt").exists()


def test_run_duplicate_sequence_id_within_genome_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("gene1 a", "MKV"), ("gene1 b", "MKL")])
    output_dir = tmp_path / "out"

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 1
    assert "gene1" in result.stdout + (result.stderr or "")


def test_run_append_duplicate_sequence_id_with_history_exits_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("gene1", "MKV")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    _write_fasta(str(append_dir / "genome02.faa"), [("gene1", "MKL")])

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "-a", str(append_dir)],
    )

    assert result.exit_code == 1
    assert "gene1" in result.stdout + (result.stderr or "")
    load_summary = json.loads((output_dir / "load_summary.json").read_text(encoding="utf-8"))
    assert load_summary["total_genomes"] == 1


# ---- 序列内容校验: 非法字符即中断 ----

def test_run_invalid_sequence_characters_exit_with_error(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV"), ("badseq", "MK-VL")])
    output_dir = tmp_path / "out"

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 1
    message = result.stdout + (result.stderr or "")
    assert "badseq" in message
    assert "invalid character" in message
    assert not (output_dir / "Orthogroups.txt").exists()


def test_run_trailing_star_is_cleaned_and_run_succeeds(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV*"), ("g2", "mkl")])
    output_dir = tmp_path / "out"

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0


def test_run_append_invalid_sequence_exits_with_error_and_keeps_history(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"

    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    _write_fasta(str(append_dir / "genome02.faa"), [("g2", "MK*VL")])

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "-a", str(append_dir)],
    )

    assert result.exit_code == 1
    assert "g2" in result.stdout + (result.stderr or "")
    load_summary = json.loads((output_dir / "load_summary.json").read_text(encoding="utf-8"))
    assert load_summary["total_genomes"] == 1


# ---- 第一阶段校验失败不留状态 ----

def test_run_after_stage1_validation_failure_can_rerun_after_fixing_input(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    fasta = input_dir / "genome01.faa"
    _write_fasta(str(fasta), [("gene1", "MKV"), ("gene1", "MKL")])
    output_dir = tmp_path / "out"

    failed = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert failed.exit_code == 1

    # 修好输入后, 同一个 -o 不带任何标志直接重跑, 不应被"已有历史状态"拦截。
    _write_fasta(str(fasta), [("gene1", "MKV"), ("gene2", "MKL")])
    rerun = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert rerun.exit_code == 0
    assert (output_dir / "Orthogroups.txt").exists()


# ---- 已有历史状态时拒绝无标志重跑(--force 语义不变) ----

def _first_run(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV"), ("g2", "MKL")])
    output_dir = tmp_path / "out"
    first = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])
    assert first.exit_code == 0
    return input_dir, output_dir


def test_run_without_resume_or_append_on_existing_state_exits_with_error(tmp_path):
    input_dir, output_dir = _first_run(tmp_path)
    before = (output_dir / "load_summary.json").read_text(encoding="utf-8")

    # 换一批不同的输入, 仍指向同一个 -o: 必须拒绝, 且不得改动旧结果。
    other_input_dir = tmp_path / "genomes2"
    other_input_dir.mkdir()
    _write_fasta(str(other_input_dir / "other01.faa"), [("x1", "MKVLAQW")])

    result = runner.invoke(
        app, ["run", "-i", str(other_input_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 1
    message = result.stdout + (result.stderr or "")
    assert "--resume" in message
    assert "-a/--append" in message
    assert (output_dir / "load_summary.json").read_text(encoding="utf-8") == before


def test_run_with_force_but_without_resume_on_existing_state_is_still_rejected(tmp_path):
    input_dir, output_dir = _first_run(tmp_path)

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--force"]
    )

    assert result.exit_code == 1
    assert "--resume" in result.stdout + (result.stderr or "")


def test_run_rejects_when_only_input_signature_remains(tmp_path):
    input_dir, output_dir = _first_run(tmp_path)
    state_dir = output_dir / "linc_work" / "state"
    for name in ("genomes", "intra_results", "join_result", "complete_ssn", "families"):
        (state_dir / f"{name}.pkl").unlink()
    assert (state_dir / "input_signature.pkl").exists()

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 1
    assert "input_signature" in result.stdout + (result.stderr or "")


def test_run_rejects_when_only_a_stage_output_remains(tmp_path):
    input_dir, output_dir = _first_run(tmp_path)
    state_dir = output_dir / "linc_work" / "state"
    (state_dir / "input_signature.pkl").unlink()

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 1
    assert "genomes" in result.stdout + (result.stderr or "")


def test_run_on_output_dir_without_prior_state_runs_normally(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV")])
    output_dir = tmp_path / "out"
    # -o 目录已存在、甚至已有 linc_work, 但没有任何 state 产出: 视为全新运行。
    (output_dir / "linc_work").mkdir(parents=True)

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0


def test_run_resume_and_append_are_not_blocked_by_existing_state_check(tmp_path):
    input_dir, output_dir = _first_run(tmp_path)

    resumed = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"]
    )
    assert resumed.exit_code == 0

    append_dir = tmp_path / "append"
    append_dir.mkdir()
    _write_fasta(str(append_dir / "genome02.faa"), [("g3", "MKV")])
    appended = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "-a", str(append_dir)]
    )
    assert appended.exit_code == 0



# ---- --tool-timeout ----

def _make_timeout_input(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV"), ("g2", "MKVLA")])
    return input_dir, tmp_path / "out"


def _capture_builder_timeouts(monkeypatch):
    captured = {}

    def _fake_aligner(*args, **kwargs):
        captured["aligner"] = kwargs.get("tool_timeout")
        return MockAligner()

    def _fake_clustering(*args, **kwargs):
        captured["clustering"] = kwargs.get("tool_timeout")
        return UnionFindClustering()

    monkeypatch.setattr(cli_module, "_build_aligner", _fake_aligner)
    monkeypatch.setattr(cli_module, "_build_clustering", _fake_clustering)
    return captured


def test_run_tool_timeout_defaults_to_3600(tmp_path, monkeypatch):
    input_dir, output_dir = _make_timeout_input(tmp_path)
    captured = _capture_builder_timeouts(monkeypatch)

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0, result.stdout
    assert captured == {"aligner": 3600, "clustering": 3600}


def test_run_tool_timeout_custom_value_reaches_both_builders(tmp_path, monkeypatch):
    input_dir, output_dir = _make_timeout_input(tmp_path)
    captured = _capture_builder_timeouts(monkeypatch)

    result = runner.invoke(
        app,
        ["run", "-i", str(input_dir), "-o", str(output_dir), "--tool-timeout", "7200"],
    )

    assert result.exit_code == 0, result.stdout
    assert captured == {"aligner": 7200, "clustering": 7200}


def test_run_tool_timeout_zero_is_accepted(tmp_path, monkeypatch):
    input_dir, output_dir = _make_timeout_input(tmp_path)
    captured = _capture_builder_timeouts(monkeypatch)

    result = runner.invoke(
        app,
        ["run", "-i", str(input_dir), "-o", str(output_dir), "--tool-timeout", "0"],
    )

    assert result.exit_code == 0, result.stdout
    assert captured == {"aligner": 0, "clustering": 0}


def test_run_tool_timeout_negative_exits_with_error(tmp_path):
    input_dir, output_dir = _make_timeout_input(tmp_path)

    result = runner.invoke(
        app,
        ["run", "-i", str(input_dir), "-o", str(output_dir), "--tool-timeout", "-1"],
    )

    assert result.exit_code != 0
    assert not output_dir.exists()


def test_tool_timeout_can_differ_on_resume(tmp_path, monkeypatch):
    """--tool-timeout 是纯运行时参数, 不进参数一致性校验: --resume 时可以与首次不同。"""
    input_dir, output_dir = _make_timeout_input(tmp_path)

    first = runner.invoke(
        app,
        ["run", "-i", str(input_dir), "-o", str(output_dir), "--tool-timeout", "100"],
    )
    assert first.exit_code == 0, first.stdout

    captured = _capture_builder_timeouts(monkeypatch)
    resumed = runner.invoke(
        app,
        ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume",
         "--tool-timeout", "9000"],
    )

    assert resumed.exit_code == 0, resumed.stdout
    assert "different from" not in (resumed.stdout + (resumed.stderr or "")).lower()
    assert captured["aligner"] == 9000


def test_timeout_seconds_from_option_maps_zero_to_none():
    assert cli_module._timeout_seconds_from_option(0) is None
    assert cli_module._timeout_seconds_from_option(3600) == 3600


@pytest.mark.parametrize("backend", ["mmseqs", "diamond"])
def test_real_build_aligner_applies_tool_timeout_to_config(tmp_path, monkeypatch, backend):
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")

    custom = _real_build_aligner(backend, 0, str(tmp_path), 1e-5, tool_timeout=7200)
    unlimited = _real_build_aligner(backend, 0, str(tmp_path), 1e-5, tool_timeout=0)
    default = _real_build_aligner(backend, 0, str(tmp_path), 1e-5)

    assert custom._config.timeout_seconds == 7200
    assert unlimited._config.timeout_seconds is None
    assert default._config.timeout_seconds == 3600


def test_real_build_clustering_applies_tool_timeout_to_config(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")

    custom = _real_build_clustering(str(tmp_path), tool_timeout=7200)
    unlimited = _real_build_clustering(str(tmp_path), tool_timeout=0)
    default = _real_build_clustering(str(tmp_path))

    assert custom._config.timeout_seconds == 7200
    assert unlimited._config.timeout_seconds is None
    assert default._config.timeout_seconds == 3600


# ---- --family-mode ----

def _capture_family_mode(monkeypatch):
    captured = {}
    real_config_cls = cli_module.PipelineConfig

    def _capturing_config(*args, **kwargs):
        config = real_config_cls(*args, **kwargs)
        captured["family_mode"] = config.family_mode
        return config

    monkeypatch.setattr(cli_module, "_build_aligner", lambda *a, **k: MockAligner())
    monkeypatch.setattr(cli_module, "_build_clustering", lambda *a, **k: UnionFindClustering())
    monkeypatch.setattr(cli_module, "PipelineConfig", _capturing_config)
    return captured


def test_run_family_mode_defaults_to_collapsed(tmp_path, monkeypatch):
    input_dir, output_dir = _make_timeout_input(tmp_path)
    captured = _capture_family_mode(monkeypatch)

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0, result.stdout
    assert captured["family_mode"] == "collapsed"


def test_run_family_mode_full_graph_can_be_selected(tmp_path, monkeypatch):
    input_dir, output_dir = _make_timeout_input(tmp_path)
    captured = _capture_family_mode(monkeypatch)

    result = runner.invoke(
        app,
        ["run", "-i", str(input_dir), "-o", str(output_dir), "--family-mode", "full_graph"],
    )

    assert result.exit_code == 0, result.stdout
    assert captured["family_mode"] == "full_graph"



# ---------------------------------------------------------------- run_manifest.json(运行元数据)


_MANIFEST_STAGES = {"load", "intra", "join", "ssn", "family"}


def _make_manifest_inputs(tmp_path):
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "MKV"), ("g2", "MKVLA")])
    return input_dir


def _read_manifest(output_dir) -> dict:
    return json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))


def test_run_writes_manifest_with_expected_fields(tmp_path):
    import hashlib

    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "run", "-i", str(input_dir), "-o", str(output_dir),
            "--threads", "3", "--tool-timeout", "120",
        ],
    )

    assert result.exit_code == 0
    manifest = _read_manifest(output_dir)
    assert manifest["schema_version"] == 1
    assert len(manifest["runs"]) == 1
    run = manifest["runs"][0]
    assert run["mode"] == "run"
    assert run["tools"] == STUB_TOOL_VERSIONS
    assert run["wall_seconds"] >= 0
    for key in ("linc_version", "python", "platform", "started_at", "finished_at"):
        assert run[key]

    # config 是完整的 PipelineConfig; runtime_options 记录不进一致性校验的运行参数。
    assert run["config"]["family_mode"] == "collapsed"
    assert run["config"]["mcl_min_component_size"] == 5
    assert run["runtime_options"]["threads"] == 3
    assert run["runtime_options"]["tool_timeout"] == 120
    assert run["runtime_options"]["aligner"] == "mmseqs"
    assert run["runtime_options"]["force"] is False

    fasta_path = input_dir / "genome01.faa"
    assert run["inputs"]["input_dir"] == os.path.abspath(str(input_dir))
    assert run["inputs"]["files"] == [
        {
            "name": "genome01.faa",
            "size": fasta_path.stat().st_size,
            "sha256": hashlib.sha256(fasta_path.read_bytes()).hexdigest(),
        }
    ]
    assert "append_dir" not in run["inputs"]

    assert set(run["stage_seconds"]) == _MANIFEST_STAGES
    for value in run["stage_seconds"].values():
        assert isinstance(value, float) and value >= 0

    family_summary = json.loads((output_dir / "family_summary.json").read_text(encoding="utf-8"))
    assert run["results"]["n_families"] == family_summary["n_families"]
    assert run["results"]["genomes_loaded"] == 1
    assert run["results"]["genomes_failed"] == 0
    assert run["results"]["total_genes"] == 2


def test_run_lists_manifest_in_outputs_line(tmp_path):
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    outputs_line = next(line for line in result.stdout.splitlines() if line.startswith("Outputs:"))
    assert "run_manifest.json" in outputs_line
    assert not (output_dir / "run_manifest.json.tmp").exists()


def test_resume_appends_a_second_record_with_reused_stages_as_null(tmp_path):
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"]
    )

    assert result.exit_code == 0
    runs = _read_manifest(output_dir)["runs"]
    assert [r["mode"] for r in runs] == ["run", "resume"]
    assert runs[1]["stage_seconds"] == {name: None for name in _MANIFEST_STAGES}


def test_append_records_appended_files_and_all_stage_timings(tmp_path):
    input_dir = _make_manifest_inputs(tmp_path)
    append_dir = tmp_path / "batch2"
    append_dir.mkdir()
    _write_fasta(str(append_dir / "genome02.faa"), [("h1", "MKV")])
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-a", str(append_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 0
    runs = _read_manifest(output_dir)["runs"]
    assert [r["mode"] for r in runs] == ["run", "append"]
    appended = runs[1]
    assert appended["inputs"]["append_dir"] == os.path.abspath(str(append_dir))
    assert [f["name"] for f in appended["inputs"]["append_files"]] == ["genome02.faa"]
    # -i 仍代表最初的基础数据集。
    assert [f["name"] for f in appended["inputs"]["files"]] == ["genome01.faa"]
    assert set(appended["stage_seconds"]) == _MANIFEST_STAGES
    for value in appended["stage_seconds"].values():
        assert isinstance(value, float)
    assert appended["results"]["genomes_loaded"] == 2


def test_corrupt_manifest_does_not_break_resume(tmp_path):
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0
    (output_dir / "run_manifest.json").write_text("{not json", encoding="utf-8")

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"]
    )

    assert result.exit_code == 0
    runs = _read_manifest(output_dir)["runs"]
    assert [r["mode"] for r in runs] == ["resume"]


def test_manifest_write_failure_does_not_fail_the_run(tmp_path, monkeypatch):
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"

    def _boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cli_module, "append_run_record", _boom)

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    assert (output_dir / "Orthogroups.txt").exists()
    assert not (output_dir / "run_manifest.json").exists()
    outputs_line = next(line for line in result.stdout.splitlines() if line.startswith("Outputs:"))
    assert "run_manifest.json" not in outputs_line


def test_fresh_run_discards_a_stale_manifest(tmp_path):
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "run_manifest.json").write_text(
        json.dumps({"schema_version": 1, "runs": [{"mode": "stale"}]}), encoding="utf-8"
    )

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    assert [r["mode"] for r in _read_manifest(output_dir)["runs"]] == ["run"]


# ---------------------------------------------------------------- genome_report.tsv(每个基因组的质量与贡献报告)


def _read_genome_report(output_dir) -> list:
    lines = (output_dir / "genome_report.tsv").read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    return [dict(zip(header, line.split("\t"))) for line in lines[1:]]


def test_run_writes_genome_report_and_lists_it_in_outputs_line(tmp_path):
    from linc.utils.genome_report import COLUMNS

    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    header = (output_dir / "genome_report.tsv").read_text(encoding="utf-8").splitlines()[0]
    assert header.split("\t") == COLUMNS
    rows = _read_genome_report(output_dir)
    assert len(rows) == 1
    assert rows[0]["genome_id"] == "G00001"
    assert rows[0]["genome_name"] == "genome01"
    assert rows[0]["status"] == "loaded"
    assert rows[0]["n_genes"] == "2"
    assert rows[0]["processing_rank"] == "1"
    outputs_line = next(line for line in result.stdout.splitlines() if line.startswith("Outputs:"))
    assert "genome_report.tsv" in outputs_line
    assert not (output_dir / "genome_report.tsv.tmp").exists()


def test_append_rewrites_genome_report_with_new_genome(tmp_path):
    input_dir = _make_manifest_inputs(tmp_path)
    append_dir = tmp_path / "batch2"
    append_dir.mkdir()
    _write_fasta(str(append_dir / "genome02.faa"), [("h1", "MKV")])
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0
    assert len(_read_genome_report(output_dir)) == 1

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-a", str(append_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 0
    rows = _read_genome_report(output_dir)
    assert [row["genome_name"] for row in rows] == ["genome01", "genome02"]
    assert {row["processing_rank"] for row in rows} == {"1", "2"}


def test_genome_report_write_failure_only_warns_and_does_not_fail_the_run(tmp_path, monkeypatch):
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"

    def _boom(rows, path):
        raise OSError("disk full")

    monkeypatch.setattr(cli_module, "write_genome_report", _boom)

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    assert (output_dir / "Orthogroups.txt").exists()
    assert not (output_dir / "genome_report.tsv").exists()
    outputs_line = next(line for line in result.stdout.splitlines() if line.startswith("Outputs:"))
    assert "genome_report.tsv" not in outputs_line



# ---------------------------------------------------------------- genome_perf_stats.tsv(逐基因组的耗时与比对统计)


def _read_genome_perf_stats(output_dir) -> list:
    lines = (output_dir / "genome_perf_stats.tsv").read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    return [dict(zip(header, line.split("\t"))) for line in lines[1:]]


def test_run_writes_genome_perf_stats_and_lists_it_in_outputs_line(tmp_path):
    from linc.utils.genome_perf_stats import COLUMNS

    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    header = (output_dir / "genome_perf_stats.tsv").read_text(encoding="utf-8").splitlines()[0]
    assert header.split("\t") == list(COLUMNS)
    rows = _read_genome_perf_stats(output_dir)
    assert len(rows) == 1
    assert rows[0]["genome_id"] == "G00001"
    assert rows[0]["genome_name"] == "genome01"
    assert rows[0]["intra_n_genes"] == "2"
    assert rows[0]["join_rank"] == "1"
    assert rows[0]["join_n_new_clusters"] != ""
    assert float(rows[0]["intra_seconds"]) >= 0.0
    assert float(rows[0]["join_seconds"]) >= 0.0
    outputs_line = next(line for line in result.stdout.splitlines() if line.startswith("Outputs:"))
    assert "genome_perf_stats.tsv" in outputs_line
    assert not (output_dir / "genome_perf_stats.tsv.tmp").exists()


def test_append_keeps_historical_perf_rows_and_adds_new_genome(tmp_path):
    input_dir = _make_manifest_inputs(tmp_path)
    append_dir = tmp_path / "batch2"
    append_dir.mkdir()
    _write_fasta(str(append_dir / "genome02.faa"), [("h1", "MKV")])
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0
    before = _read_genome_perf_stats(output_dir)

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-a", str(append_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 0
    rows = _read_genome_perf_stats(output_dir)
    assert [row["genome_name"] for row in rows] == ["genome01", "genome02"]
    # 历史基因组本次没有重跑, 整行(含耗时)原样保留。
    assert rows[0] == before[0]
    assert rows[1]["intra_n_genes"] == "1"
    assert {row["join_rank"] for row in rows} == {"1", "2"}


def test_resume_keeps_reused_stage_perf_values(tmp_path):
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0
    before = _read_genome_perf_stats(output_dir)

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"]
    )

    assert result.exit_code == 0
    # 全部阶段都被复用, 没有新统计, 旧值全部保留。
    assert _read_genome_perf_stats(output_dir) == before


def test_fresh_run_discards_a_stale_genome_perf_stats_file(tmp_path):
    from linc.utils.genome_perf_stats import COLUMNS

    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    stale = ["GSTALE", "stale"] + [""] * (len(COLUMNS) - 2)
    (output_dir / "genome_perf_stats.tsv").write_text(
        "\t".join(COLUMNS) + "\n" + "\t".join(stale) + "\n", encoding="utf-8"
    )

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    assert [row["genome_id"] for row in _read_genome_perf_stats(output_dir)] == ["G00001"]


def test_corrupt_genome_perf_stats_does_not_break_resume(tmp_path):
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0
    (output_dir / "genome_perf_stats.tsv").write_text("not a tsv at all\n", encoding="utf-8")

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"]
    )

    assert result.exit_code == 0
    rows = _read_genome_perf_stats(output_dir)
    assert [row["genome_id"] for row in rows] == ["G00001"]
    # 旧文件不可读, 只剩本次行: resume 复用了全部阶段, 所以统计列留空, 但基因组名和 join_rank 仍在。
    assert rows[0]["genome_name"] == "genome01"
    assert rows[0]["join_rank"] == "1"
    assert rows[0]["intra_n_genes"] == ""


def test_genome_perf_stats_write_failure_only_warns_and_does_not_fail_the_run(tmp_path, monkeypatch):
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"

    def _boom(path, rows):
        raise OSError("disk full")

    monkeypatch.setattr(cli_module, "write_genome_perf_stats", _boom)

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    assert (output_dir / "Orthogroups.txt").exists()
    assert not (output_dir / "genome_perf_stats.tsv").exists()
    outputs_line = next(line for line in result.stdout.splitlines() if line.startswith("Outputs:"))
    assert "genome_perf_stats.tsv" not in outputs_line



# ---------------------------------------------------------------- data_quality_report.tsv(数据质量报告)


def _make_dirty_inputs(tmp_path):
    """genome01 里有一条小写序列(会被自动规范化并记入报告)。"""
    input_dir = tmp_path / "genomes"
    input_dir.mkdir()
    _write_fasta(str(input_dir / "genome01.faa"), [("g1", "mkv"), ("g2", "MKL")])
    return input_dir


def _quality_path(output_dir):
    return output_dir / "data_quality_report.tsv"


def _read_quality_rows(output_dir) -> list:
    lines = _quality_path(output_dir).read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    return [dict(zip(header, line.split("\t"))) for line in lines[1:]]


def _issue_rows(rows) -> list:
    return [row for row in rows if row["category"] != "mcl_skipped_small_components"]


def test_run_writes_data_quality_report_and_reports_issue_count(tmp_path):
    from linc.utils.data_quality_report import COLUMNS

    input_dir = _make_dirty_inputs(tmp_path)
    output_dir = tmp_path / "out"

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    header = _quality_path(output_dir).read_text(encoding="utf-8").splitlines()[0]
    assert header.split("\t") == list(COLUMNS)
    rows = _read_quality_rows(output_dir)
    normalized = [r for r in rows if r["category"] == "sequence_normalized"]
    assert len(normalized) == 1
    assert normalized[0]["stage"] == "load"
    assert normalized[0]["genome_id"] == "G00001"
    assert normalized[0]["genome_name"] == "genome01"
    assert normalized[0]["item"] == "g1"
    assert normalized[0]["detail"] == "upper-cased"
    assert any(r["category"] == "mcl_skipped_small_components" and r["stage"] == "family" for r in rows)
    assert f"Data quality: {len(_issue_rows(rows))} issue(s) recorded" in result.stdout
    assert "data_quality_report.tsv" in result.stdout
    outputs_line = next(line for line in result.stdout.splitlines() if line.startswith("Outputs:"))
    assert "data_quality_report.tsv" in outputs_line
    assert not (output_dir / "data_quality_report.tsv.tmp").exists()


def test_run_with_clean_input_writes_report_without_issue_line(tmp_path):
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    rows = _read_quality_rows(output_dir)
    assert _issue_rows(rows) == []
    assert "Data quality:" not in result.stdout
    outputs_line = next(line for line in result.stdout.splitlines() if line.startswith("Outputs:"))
    assert "data_quality_report.tsv" in outputs_line


def test_append_keeps_historical_load_rows_and_replaces_family_rows(tmp_path):
    input_dir = _make_dirty_inputs(tmp_path)
    append_dir = tmp_path / "batch2"
    append_dir.mkdir()
    _write_fasta(str(append_dir / "genome02.faa"), [("h1", "mkl")])
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-a", str(append_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 0
    rows = _read_quality_rows(output_dir)
    normalized = [(r["genome_name"], r["item"]) for r in rows if r["category"] == "sequence_normalized"]
    assert normalized == [("genome01", "g1"), ("genome02", "h1")]
    # family 行整体替换, 没有重复累积。
    assert len([r for r in rows if r["category"] == "mcl_skipped_small_components"]) == 1
    # load 行排在 family 行之前。
    stages = [r["stage"] for r in rows]
    assert stages == sorted(stages, key=lambda s: {"load": 0, "family": 1}[s])


def test_resume_with_all_stages_reused_leaves_report_unchanged(tmp_path):
    input_dir = _make_dirty_inputs(tmp_path)
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0
    before = _quality_path(output_dir).read_text(encoding="utf-8")

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"]
    )

    assert result.exit_code == 0
    assert _quality_path(output_dir).read_text(encoding="utf-8") == before


def test_resume_that_reruns_family_replaces_only_family_rows(tmp_path):
    from linc.utils.data_quality_report import COLUMNS

    input_dir = _make_dirty_inputs(tmp_path)
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0
    # 手工往旧报告里加一条"load 行"和一条"family 行"。
    stale_load = dict.fromkeys(COLUMNS, "")
    stale_load.update(stage="load", category="genome_failed", genome_id="GSTALE", count="1")
    stale_family = dict.fromkeys(COLUMNS, "")
    stale_family.update(
        stage="family", category="mcl_missing_nodes_backfilled", genome_id="GSTALE", item="old", count="1"
    )
    with open(_quality_path(output_dir), "a", encoding="utf-8") as fh:
        for row in (stale_load, stale_family):
            fh.write("\t".join(row[c] for c in COLUMNS) + "\n")
    os.remove(output_dir / "linc_work" / "state" / "families.pkl")

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"]
    )

    assert result.exit_code == 0
    rows = _read_quality_rows(output_dir)
    # load 阶段被复用: 旧 load 行(含手工加入的)保留。
    assert any(r["category"] == "genome_failed" and r["genome_id"] == "GSTALE" for r in rows)
    assert any(r["category"] == "sequence_normalized" for r in rows)
    # family 阶段重跑: 旧 family 行被替换。
    assert not any(r["category"] == "mcl_missing_nodes_backfilled" for r in rows)
    assert len([r for r in rows if r["category"] == "mcl_skipped_small_components"]) == 1


def test_fresh_run_discards_a_stale_data_quality_report(tmp_path):
    from linc.utils.data_quality_report import COLUMNS

    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    stale = dict.fromkeys(COLUMNS, "")
    stale.update(stage="load", category="genome_failed", genome_id="GSTALE", count="1")
    _quality_path(output_dir).write_text(
        "\t".join(COLUMNS) + "\n" + "\t".join(stale[c] for c in COLUMNS) + "\n", encoding="utf-8"
    )

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    assert not any(r["genome_id"] == "GSTALE" for r in _read_quality_rows(output_dir))


def test_corrupt_data_quality_report_does_not_break_resume(tmp_path):
    from linc.utils.data_quality_report import COLUMNS

    input_dir = _make_dirty_inputs(tmp_path)
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0
    _quality_path(output_dir).write_text("not a tsv at all\n", encoding="utf-8")

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"]
    )

    assert result.exit_code == 0
    # 旧文件不可读, 全部阶段被复用没有新事件: 只剩合法的表头。
    assert _quality_path(output_dir).read_text(encoding="utf-8") == "\t".join(COLUMNS) + "\n"


def test_data_quality_report_write_failure_does_not_fail_the_run(tmp_path, monkeypatch):
    input_dir = _make_dirty_inputs(tmp_path)
    output_dir = tmp_path / "out"

    def _boom(path, rows):
        raise OSError("disk full")

    monkeypatch.setattr(cli_module, "write_data_quality_report", _boom)

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    assert (output_dir / "Orthogroups.txt").exists()
    assert not _quality_path(output_dir).exists()
    outputs_line = next(line for line in result.stdout.splitlines() if line.startswith("Outputs:"))
    assert "data_quality_report.tsv" not in outputs_line
    assert "Data quality:" not in result.stdout


# ---------------------------------------------------------------- collapse_map.tsv(折叠映射报告)


def _collapse_map_path(output_dir):
    return output_dir / "collapse_map.tsv"


def _read_collapse_map(output_dir) -> list:
    lines = _collapse_map_path(output_dir).read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    return [dict(zip(header, line.split("\t"))) for line in lines[1:]]


def _patch_fake_collapse_details(monkeypatch):
    """让流水线把 G00001|2(原始 ID g2)折叠到 G00001|1(原始 ID g1), 从而得到确定的非空折叠细节。"""
    import linc.pipeline as pipeline_module
    from linc.engine.collapse import KIND_GLOBAL_MEMBER, CollapseRecord

    calls = []

    def fake(*args, **kwargs):
        calls.append(1)
        return {
            "G00001|2": CollapseRecord(
                anchor="G00001|1", kind=KIND_GLOBAL_MEMBER, identity=0.9, coverage=0.8,
            )
        }

    monkeypatch.setattr(pipeline_module, "compute_collapse_details", fake)
    return calls


def test_run_writes_collapse_map_in_collapsed_mode_and_lists_it_in_outputs_line(tmp_path, monkeypatch):
    from linc.utils.collapse_report import COLUMNS

    _patch_fake_collapse_details(monkeypatch)
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    header = _collapse_map_path(output_dir).read_text(encoding="utf-8").splitlines()[0]
    assert header.split("\t") == COLUMNS
    rows = _read_collapse_map(output_dir)
    assert len(rows) == 1
    assert rows[0]["gene"] == "g2"
    assert rows[0]["genome_name"] == "genome01"
    assert rows[0]["anchor"] == "g1"
    assert rows[0]["anchor_genome_name"] == "genome01"
    assert rows[0]["kind"] == "global_member"
    assert rows[0]["identity"] == "0.9000"
    assert rows[0]["coverage"] == "0.8000"
    assert rows[0]["via"] == ""
    assert rows[0]["family_id"].startswith("OG")
    outputs_line = next(line for line in result.stdout.splitlines() if line.startswith("Outputs:"))
    assert "collapse_map.tsv" in outputs_line
    assert not (output_dir / "collapse_map.tsv.tmp").exists()


def test_collapse_map_family_id_matches_orthogroups_txt(tmp_path, monkeypatch):
    _patch_fake_collapse_details(monkeypatch)
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"

    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0

    family_id = _read_collapse_map(output_dir)[0]["family_id"]
    line = next(
        line for line in (output_dir / "Orthogroups.txt").read_text(encoding="utf-8").splitlines()
        if line.startswith(family_id + ":")
    )
    assert "g2" in line.split(": ", 1)[1].split()


def test_run_in_full_graph_mode_does_not_write_collapse_map(tmp_path, monkeypatch):
    calls = _patch_fake_collapse_details(monkeypatch)
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--family-mode", "full_graph"]
    )

    assert result.exit_code == 0
    assert calls == []
    assert not _collapse_map_path(output_dir).exists()
    outputs_line = next(line for line in result.stdout.splitlines() if line.startswith("Outputs:"))
    assert "collapse_map.tsv" not in outputs_line


def test_resume_of_fully_saved_state_leaves_existing_collapse_map_untouched(tmp_path, monkeypatch):
    _patch_fake_collapse_details(monkeypatch)
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0
    _collapse_map_path(output_dir).write_text("sentinel\n", encoding="utf-8")

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"])

    assert result.exit_code == 0
    assert _collapse_map_path(output_dir).read_text(encoding="utf-8") == "sentinel\n"
    outputs_line = next(line for line in result.stdout.splitlines() if line.startswith("Outputs:"))
    assert "collapse_map.tsv" not in outputs_line


def test_resume_that_reruns_family_stage_rewrites_collapse_map(tmp_path, monkeypatch):
    _patch_fake_collapse_details(monkeypatch)
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0
    _collapse_map_path(output_dir).write_text("sentinel\n", encoding="utf-8")
    os.remove(output_dir / "linc_work" / "state" / "families.pkl")

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir), "--resume"])

    assert result.exit_code == 0
    rows = _read_collapse_map(output_dir)
    assert [row["gene"] for row in rows] == ["g2"]


def test_append_rewrites_collapse_map_from_the_merged_result(tmp_path, monkeypatch):
    _patch_fake_collapse_details(monkeypatch)
    input_dir = _make_manifest_inputs(tmp_path)
    append_dir = tmp_path / "batch2"
    append_dir.mkdir()
    _write_fasta(str(append_dir / "genome02.faa"), [("h1", "MKV")])
    output_dir = tmp_path / "out"
    assert runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)]).exit_code == 0
    _collapse_map_path(output_dir).write_text("sentinel\n", encoding="utf-8")

    result = runner.invoke(
        app, ["run", "-i", str(input_dir), "-a", str(append_dir), "-o", str(output_dir)]
    )

    assert result.exit_code == 0
    rows = _read_collapse_map(output_dir)
    assert [row["gene"] for row in rows] == ["g2"]


def test_collapse_map_write_failure_only_warns_and_does_not_fail_the_run(tmp_path, monkeypatch):
    _patch_fake_collapse_details(monkeypatch)
    input_dir = _make_manifest_inputs(tmp_path)
    output_dir = tmp_path / "out"

    def _boom(rows, path):
        raise OSError("disk full")

    monkeypatch.setattr(cli_module, "write_collapse_map", _boom)

    result = runner.invoke(app, ["run", "-i", str(input_dir), "-o", str(output_dir)])

    assert result.exit_code == 0
    assert (output_dir / "Orthogroups.txt").exists()
    assert not _collapse_map_path(output_dir).exists()
    outputs_line = next(line for line in result.stdout.splitlines() if line.startswith("Outputs:"))
    assert "collapse_map.tsv" not in outputs_line
