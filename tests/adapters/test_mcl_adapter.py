"""MCLClustering 单元测试。

通过 monkeypatch 替换 shutil.which/subprocess.run, 不依赖真实安装的 mcl
二进制程序, 可在任意环境下运行(包括未安装 mcl 的 CI)。
"""
import os
import subprocess

import networkx as nx
import pytest

from linc.adapters.clustering.mcl_adapter import MCLClustering, MCLConfig
from linc.ports.clustering_port import ClusteringPort


def test_missing_binary_raises_clear_error(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="mcl executable not found"):
        MCLClustering()


def test_satisfies_clustering_port(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mcl")
    assert isinstance(MCLClustering(), ClusteringPort)


def _fake_run_factory(cluster_lines):
    """构造一个假的 subprocess.run, 把预设的 mcl 输出内容写入结果文件。"""

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        output_path = cmd[cmd.index("-o") + 1]
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(cluster_lines))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return _fake_run


def test_cluster_writes_abc_and_parses_output(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mcl")
    cluster_lines = ["A\tB", "C"]
    monkeypatch.setattr(subprocess, "run", _fake_run_factory(cluster_lines))

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=0.9)
    graph.add_edge("B", "C", weight=0.3)

    clustering = MCLClustering(MCLConfig(work_dir=str(tmp_path / "mcl_work")))
    clusters = clustering.cluster(graph, inflation=1.5, index_id="component_1")

    assert clusters == [{"A", "B"}, {"C"}]

    abc_path = tmp_path / "mcl_work" / "component_1" / "input.abc"
    assert abc_path.exists()
    content = abc_path.read_text(encoding="utf-8")
    # 按 (min(u,v), max(u,v)) 排序写入, 消除边遍历顺序的非确定性。
    assert content.splitlines() == ["A\tB\t0.9", "B\tC\t0.3"]


def test_cluster_passes_inflation_to_command(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mcl")
    recorded_cmds = []

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        recorded_cmds.append(cmd)
        output_path = cmd[cmd.index("-o") + 1]
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write("A\tB")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=1.0)

    clustering = MCLClustering(MCLConfig(work_dir=str(tmp_path / "mcl_work")))
    clustering.cluster(graph, inflation=4.0, index_id="component_1")

    [cmd] = recorded_cmds
    assert cmd[cmd.index("-I") + 1] == "4.0"


def test_cluster_overwrites_previous_results_for_same_index_id(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mcl")

    work_dir = str(tmp_path / "mcl_work")
    component_dir = os.path.join(work_dir, "component_1")
    os.makedirs(component_dir, exist_ok=True)
    stale_path = os.path.join(component_dir, "stale.txt")
    with open(stale_path, "w", encoding="utf-8") as fh:
        fh.write("stale")

    monkeypatch.setattr(subprocess, "run", _fake_run_factory(["A\tB"]))

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=1.0)

    clustering = MCLClustering(MCLConfig(work_dir=work_dir))
    clustering.cluster(graph, inflation=1.5, index_id="component_1")

    assert not os.path.exists(stale_path)


def test_cleanup_removes_index_id_work_dir(tmp_path, monkeypatch):
    """数据管理优化第3项(2026-10-03 与用户确认): `cleanup(index_id=...)`
    应删除该 index_id 对应的 `work_dir/index_id/` 中间文件子目录。
    """
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mcl")
    work_dir = str(tmp_path / "mcl_work")
    clustering = MCLClustering(MCLConfig(work_dir=work_dir))
    monkeypatch.setattr(subprocess, "run", _fake_run_factory(["A\tB"]))

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=1.0)
    clustering.cluster(graph, inflation=1.5, index_id="component_1")

    component_dir = os.path.join(work_dir, "component_1")
    assert os.path.exists(component_dir)

    clustering.cleanup(index_id="component_1")

    assert not os.path.exists(component_dir)


def test_cleanup_with_none_index_id_is_noop(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mcl")
    clustering = MCLClustering()
    # 不应抛出异常。
    clustering.cleanup(index_id=None)


def test_empty_edge_graph_returns_singleton_clusters_without_calling_subprocess(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mcl")

    def _should_not_be_called(*args, **kwargs):
        raise AssertionError("subprocess.run 不应被调用")

    monkeypatch.setattr(subprocess, "run", _should_not_be_called)

    graph = nx.Graph()
    graph.add_node("A")
    graph.add_node("B")

    clustering = MCLClustering()
    clusters = clustering.cluster(graph, inflation=1.5)

    assert clusters == [{"A"}, {"B"}]


def test_cluster_passes_default_timeout_to_subprocess_run(monkeypatch, tmp_path):
    """工程审查问题8(2026-10-03 与用户确认): subprocess.run 应携带
    MCLConfig.timeout_seconds(默认3600秒), 避免外部工具卡死时进程
    永久挂起。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mcl")
    captured = {}

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        captured["timeout"] = kwargs.get("timeout")
        output_path = cmd[cmd.index("-o") + 1]
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write("A\tB\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=1.0)

    clustering = MCLClustering(MCLConfig(work_dir=str(tmp_path / "mcl_work")))
    clustering.cluster(graph, inflation=1.5)

    assert captured["timeout"] == 3600


def test_cluster_timeout_expired_raises_clear_runtime_error(monkeypatch, tmp_path):
    """工程审查问题8(2026-10-03 与用户确认): mcl 命令执行超时时,
    应被转换为清晰的 RuntimeError, 而不是让 subprocess.TimeoutExpired
    直接向上抛出。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mcl")

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout"))

    monkeypatch.setattr(subprocess, "run", _fake_run)

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=1.0)

    clustering = MCLClustering(
        MCLConfig(work_dir=str(tmp_path / "mcl_work"), timeout_seconds=5)
    )
    with pytest.raises(RuntimeError, match="timed out"):
        clustering.cluster(graph, inflation=1.5)


def test_cluster_with_positive_threads_adds_te_flag(monkeypatch, tmp_path):
    """工程审查问题9(2026-10-03 与用户确认): threads>0 时应在命令中追加
    mcl 原生的 `-te <threads>` 参数(内部矩阵运算多线程化), 配合
    FamilyRefineStage 把逐分量调用合并为全图一次调用后利用多核。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mcl")
    recorded_cmds = []

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        recorded_cmds.append(cmd)
        output_path = cmd[cmd.index("-o") + 1]
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write("A\tB")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=1.0)

    clustering = MCLClustering(MCLConfig(work_dir=str(tmp_path / "mcl_work")))
    clustering.cluster(graph, inflation=1.5, index_id="all_components", threads=8)

    [cmd] = recorded_cmds
    assert cmd[cmd.index("-te") + 1] == "8"


def test_cluster_with_zero_or_none_threads_omits_te_flag(monkeypatch, tmp_path):
    """threads=0(默认) 或 None 时不应追加 `-te` 参数(与 mmseqs/diamond 的
    `--threads 0` 既有语义一致: 0/None 表示不显式指定)。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mcl")
    recorded_cmds = []

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        recorded_cmds.append(cmd)
        output_path = cmd[cmd.index("-o") + 1]
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write("A\tB")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=1.0)

    clustering = MCLClustering(MCLConfig(work_dir=str(tmp_path / "mcl_work")))
    clustering.cluster(graph, inflation=1.5, index_id="component_a", threads=0)
    clustering.cluster(graph, inflation=1.5, index_id="component_b", threads=None)

    assert all("-te" not in cmd for cmd in recorded_cmds)


def test_default_work_dir_is_none():
    """代码深度检查问题13(2026-11-29 与用户确认): work_dir 不再有相对路径默认值。"""
    assert MCLConfig().work_dir is None


def test_cluster_without_work_dir_raises_value_error(monkeypatch, tmp_path):
    """work_dir 为 None 时, 有边图的 cluster 抛 ValueError, 不调用 mcl, 也不在 cwd 下建目录。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mcl")
    monkeypatch.chdir(tmp_path)

    def _should_not_be_called(*args, **kwargs):
        raise AssertionError("subprocess.run 不应被调用")

    monkeypatch.setattr(subprocess, "run", _should_not_be_called)

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=1.0)

    clustering = MCLClustering()
    with pytest.raises(ValueError, match="work_dir"):
        clustering.cluster(graph, inflation=1.5, index_id="all_components")

    assert list(tmp_path.iterdir()) == []


def test_cleanup_without_work_dir_raises_value_error(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/mcl")
    clustering = MCLClustering()
    with pytest.raises(ValueError, match="work_dir"):
        clustering.cleanup(index_id="all_components")
