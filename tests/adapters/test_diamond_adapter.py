"""DiamondAligner 单元测试。

通过 monkeypatch 替换 shutil.which/subprocess.run, 不依赖真实安装的 diamond
二进制程序, 可在任意环境下运行(包括未安装 diamond 的 CI)。风格对齐
`test_mmseqs_adapter.py`。
"""
import logging
import os
import subprocess

import pytest

from linc.adapters.aligners.diamond_adapter import DiamondAligner, DiamondConfig
from linc.core.entities import Gene
from linc.ports.aligner_port import AlignerPort


def _tmp_work_dir(tmp_path):
    return str(tmp_path / "linc_work")


def _gene(gene_id: str, length: int) -> Gene:
    return Gene(gene_id=gene_id, genome_id="g1", length=length, sequence="M" * length)


def test_missing_binary_raises_clear_error(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="diamond executable not found"):
        DiamondAligner()


def test_satisfies_aligner_port(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    assert isinstance(DiamondAligner(), AlignerPort)


def _fake_run_factory(tsv_lines):
    """构造一个假的 subprocess.run, 把预设的 tsv 内容写入 blastp 的结果文件。"""

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        if cmd[1] == "blastp":
            result_tsv = cmd[cmd.index("-o") + 1]
            with open(result_tsv, "w", encoding="utf-8") as fh:
                fh.write("\n".join(tsv_lines))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return _fake_run


def test_align_all_vs_all_parses_result_and_filters_self_hit(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    tsv_lines = [
        "g1|1\tg1|1\t100.0\t100.0\t100.0\t0.0\t200.0\t100\t100\t100",  # 自身比对, 应被过滤
        "g1|1\tg1|2\t85.5\t90.0\t95.0\t1e-30\t150.0\t90\t100\t100",
    ]
    monkeypatch.setattr(subprocess, "run", _fake_run_factory(tsv_lines))

    aligner = DiamondAligner()
    genes = [_gene("g1|1", 100), _gene("g1|2", 100)]
    results = aligner.align_all_vs_all(genes)

    assert len(results) == 1
    [result] = results
    assert result.query_id == "g1|1"
    assert result.subject_id == "g1|2"
    assert result.identity == pytest.approx(0.855)
    assert result.query_cover == pytest.approx(0.9)
    assert result.subject_cover == pytest.approx(0.95)
    assert result.coverage == pytest.approx(0.9)
    assert result.evalue == pytest.approx(1e-30)
    assert result.bitscore == pytest.approx(150.0)
    assert result.alignment_length == 90


def test_align_query_vs_subject_uses_separate_fasta(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    tsv_lines = ["q1\ts1\t50.0\t50.0\t50.0\t1e-5\t20.0\t10\t10\t20"]
    monkeypatch.setattr(subprocess, "run", _fake_run_factory(tsv_lines))

    aligner = DiamondAligner()
    query = [_gene("q1", 10)]
    subject = [_gene("s1", 20)]
    results = aligner.align_query_vs_subject(query, subject)

    assert len(results) == 1
    assert results[0].identity == pytest.approx(0.5)


def test_align_all_vs_all_parses_query_subject_length(monkeypatch):
    """qlen/slen 列应解析为 query_length/subject_length, 为未来 MCL 权重
    归一化(如 OrthoFinder 式长度校正)预留(2026-10-02 与用户确认)。
    """
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    tsv_lines = ["g1|1\tg1|2\t85.5\t90.0\t95.0\t1e-30\t150.0\t90\t120\t130"]
    monkeypatch.setattr(subprocess, "run", _fake_run_factory(tsv_lines))

    aligner = DiamondAligner()
    results = aligner.align_all_vs_all([_gene("g1|1", 120), _gene("g1|2", 130)])

    assert len(results) == 1
    assert results[0].query_length == 120
    assert results[0].subject_length == 130


def test_empty_query_or_subject_returns_empty_without_calling_subprocess(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")

    def _should_not_be_called(*args, **kwargs):
        raise AssertionError("subprocess.run 不应被调用")

    monkeypatch.setattr(subprocess, "run", _should_not_be_called)

    aligner = DiamondAligner()
    assert aligner.align_all_vs_all([]) == []
    assert aligner.align_query_vs_subject([_gene("q1", 10)], []) == []


def test_malformed_output_line_is_skipped(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    tsv_lines = ["g1|1\tg1|2\t85.5\t90.0\t95.0\t1e-30\t150.0"]  # 缺一列
    monkeypatch.setattr(subprocess, "run", _fake_run_factory(tsv_lines))

    aligner = DiamondAligner()
    results = aligner.align_all_vs_all([_gene("g1|1", 100), _gene("g1|2", 100)])
    assert results == []


def test_non_numeric_field_line_is_skipped_not_raised(monkeypatch):
    # 列数正确但某字段是无法转为 float 的非数值字符串(如工具异常输出),
    # 应跳过该行而不抛异常中断流水线(注意 "nan"/"inf" 本身能被 float()
    # 合法解析, 这里用一个真正非数值的字符串 "N/A" 来触发 ValueError)。
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    tsv_lines = [
        "g1|1\tg1|2\tN/A\t90.0\t95.0\t1e-30\t150.0\t90\t100\t100",
        "g1|1\tg1|3\t85.5\t90.0\t95.0\t1e-30\t150.0\t90\t100\t100",
    ]
    monkeypatch.setattr(subprocess, "run", _fake_run_factory(tsv_lines))

    aligner = DiamondAligner()
    results = aligner.align_all_vs_all(
        [_gene("g1|1", 100), _gene("g1|2", 100), _gene("g1|3", 100)]
    )

    assert len(results) == 1
    assert results[0].subject_id == "g1|3"


def test_subprocess_failure_raises_runtime_error(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")

    def _fake_run_fail(cmd, check, capture_output, text, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=1, cmd=cmd, stderr="diamond: command failed"
        )

    monkeypatch.setattr(subprocess, "run", _fake_run_fail)

    aligner = DiamondAligner()
    with pytest.raises(RuntimeError, match="diamond command failed"):
        aligner.align_all_vs_all([_gene("g1|1", 100), _gene("g1|2", 100)])


def test_custom_config_values_are_used_in_command(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    captured_cmd = {}

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        if cmd[1] == "blastp":
            captured_cmd["cmd"] = cmd
            result_tsv = cmd[cmd.index("-o") + 1]
            with open(result_tsv, "w", encoding="utf-8") as fh:
                fh.write("")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    aligner = DiamondAligner(
        DiamondConfig(sensitivity="ultra-sensitive", evalue=1e-10, threads=4)
    )
    aligner.align_all_vs_all([_gene("g1|1", 100), _gene("g1|2", 100)])

    cmd = captured_cmd["cmd"]
    assert "--ultra-sensitive" in cmd
    assert "1e-10" in cmd
    assert "--threads" in cmd
    assert "4" in cmd


def test_default_threads_zero_omits_threads_flag(monkeypatch):
    """threads<=0(默认)时不应传递 --threads。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    captured_cmd = {}

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        if cmd[1] == "blastp":
            captured_cmd["cmd"] = cmd
            result_tsv = cmd[cmd.index("-o") + 1]
            with open(result_tsv, "w", encoding="utf-8") as fh:
                fh.write("")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    aligner = DiamondAligner()  # 默认 DiamondConfig(threads=0)
    aligner.align_all_vs_all([_gene("g1|1", 100), _gene("g1|2", 100)])

    cmd = captured_cmd["cmd"]
    assert "--threads" not in cmd


def _capture_blastp_cmd(monkeypatch, config=None):
    """运行一次 align_all_vs_all 并返回传给 diamond blastp 的命令行。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    captured_cmd = {}

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        if cmd[1] == "blastp":
            captured_cmd["cmd"] = cmd
            result_tsv = cmd[cmd.index("-o") + 1]
            with open(result_tsv, "w", encoding="utf-8") as fh:
                fh.write("")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    aligner = DiamondAligner(config) if config else DiamondAligner()
    aligner.align_all_vs_all([_gene("g1|1", 100), _gene("g1|2", 100)])
    return captured_cmd["cmd"]


def test_default_max_target_seqs_is_passed_to_blastp(monkeypatch):
    """diamond 默认只保留 25 条命中, 必须显式传 --max-target-seqs(默认 100000,
    与 mmseqs 的 max_seqs 对齐, 2026-11-26 与用户确认)。"""
    cmd = _capture_blastp_cmd(monkeypatch)

    assert "--max-target-seqs" in cmd
    assert cmd[cmd.index("--max-target-seqs") + 1] == "100000"


def test_custom_max_target_seqs_is_passed_to_blastp(monkeypatch):
    cmd = _capture_blastp_cmd(monkeypatch, DiamondConfig(max_target_seqs=500))

    assert cmd[cmd.index("--max-target-seqs") + 1] == "500"


def test_max_hsps_one_is_passed_to_blastp(monkeypatch):
    """代码深度检查问题11(2026-11-29 与用户确认): 显式传 --max-hsps 1,
    使新旧版本 diamond 下每对序列只有一条记录, 与 mmseqs 的 coverage 口径对齐。"""
    cmd = _capture_blastp_cmd(monkeypatch)

    assert "--max-hsps" in cmd
    assert cmd[cmd.index("--max-hsps") + 1] == "1"


def test_search_with_persistent_index_passes_max_target_seqs(monkeypatch, tmp_path):
    """基于持久化索引的 search() 路径同样应带上 --max-target-seqs。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    captured = {}

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        if cmd[1] == "blastp":
            captured["cmd"] = cmd
            result_tsv = cmd[cmd.index("-o") + 1]
            with open(result_tsv, "w", encoding="utf-8") as fh:
                fh.write("")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    aligner = DiamondAligner(DiamondConfig(work_dir=_tmp_work_dir(tmp_path)))
    index = aligner.build_index([_gene("g1|1", 100)], index_id="genome_x")
    aligner.search([_gene("g1|2", 100)], index)

    cmd = captured["cmd"]
    assert cmd[cmd.index("--max-target-seqs") + 1] == "100000"


def test_build_index_runs_makedb_and_returns_persistent_db_path(monkeypatch, tmp_path):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    captured = {}

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    aligner = DiamondAligner(DiamondConfig(work_dir=_tmp_work_dir(tmp_path)))
    index = aligner.build_index([_gene("g1|1", 100)], index_id="genome_x")

    assert "makedb" in captured["cmd"]
    assert index is not None
    assert "genome_x" in index


def test_build_index_reuses_existing_index_without_calling_subprocess(monkeypatch, tmp_path):
    """幂等性回归测试(工程审查 force 风险修复, 2026-10-03 与用户确认):
    若 index_id 对应的 `.dmnd` 索引文件已存在(index_exists 为 True),
    build_index 应直接复用返回现有路径, 不重新调用 makedb 子进程——避免
    --force 全量重算等场景下对序列未变、仅算法参数变化的历史基因组做
    冗余建库。
    """
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")

    def _should_not_be_called(*args, **kwargs):
        raise AssertionError("subprocess.run 不应被调用(应复用已存在的索引)")

    monkeypatch.setattr(subprocess, "run", _should_not_be_called)

    work_dir = _tmp_work_dir(tmp_path)
    aligner = DiamondAligner(DiamondConfig(work_dir=work_dir))
    # 2026-11-26(代码深度检查问题1): 复用前会比对 genes.fasta 的 sha256, 因此
    # 已有索引目录里必须带有与本次序列内容一致的 genes.fasta。
    _, db_path = _seed_existing_index(work_dir, "genome_x", [_gene("g1|1", 100)])

    index = aligner.build_index([_gene("g1|1", 100)], index_id="genome_x")
    assert index == db_path


def _seed_existing_index(work_dir, index_id, genes, write_fasta=True):
    """在 work_dir 下造一个"已存在"的假 diamond 索引目录。"""
    index_dir = os.path.join(work_dir, index_id)
    os.makedirs(index_dir, exist_ok=True)
    db_path = os.path.join(index_dir, "db")
    with open(f"{db_path}.dmnd", "w", encoding="utf-8") as fh:
        fh.write("fake dmnd")
    if write_fasta:
        DiamondAligner._write_fasta(genes, os.path.join(index_dir, "genes.fasta"))
    return index_dir, db_path


def test_build_index_rebuilds_when_sequence_content_differs(monkeypatch, tmp_path, caplog):
    """同一 index_id、序列内容不同(换输入重跑): 必须清空旧索引目录并重建,
    旧的 search_* 中间结果一并清掉, 并打 warning, 不中断。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    calls = []

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    work_dir = _tmp_work_dir(tmp_path)
    index_dir, _ = _seed_existing_index(work_dir, "G00001", [_gene("G00001|1", 100)])
    stale_search = os.path.join(index_dir, "search_intra_self")
    os.makedirs(stale_search)
    with open(os.path.join(stale_search, "result.tsv"), "w", encoding="utf-8") as fh:
        fh.write("stale")

    aligner = DiamondAligner(DiamondConfig(work_dir=work_dir))
    with caplog.at_level(logging.WARNING):
        index = aligner.build_index([_gene("G00001|1", 50)], index_id="G00001")

    assert [c[1] for c in calls] == ["makedb"]
    assert index == os.path.join(index_dir, "db")
    with open(os.path.join(index_dir, "genes.fasta"), encoding="utf-8") as fh:
        assert fh.read() == ">G00001|1\n" + "M" * 50 + "\n"
    assert not os.path.exists(stale_search)
    assert "G00001" in caplog.text and "cleared the old index directory and rebuilt" in caplog.text


def test_build_index_rebuilds_when_genes_fasta_missing(monkeypatch, tmp_path):
    """索引文件在、但 genes.fasta 缺失(无法校验内容): 视为不一致, 重建。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    calls = []

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    work_dir = _tmp_work_dir(tmp_path)
    genes = [_gene("g1|1", 100)]
    index_dir, _ = _seed_existing_index(work_dir, "genome_x", genes, write_fasta=False)

    aligner = DiamondAligner(DiamondConfig(work_dir=work_dir))
    aligner.build_index(genes, index_id="genome_x")

    assert [c[1] for c in calls] == ["makedb"]
    assert os.path.isfile(os.path.join(index_dir, "genes.fasta"))


def test_build_index_reuses_after_build_and_rebuilds_only_on_change(monkeypatch, tmp_path):
    """端到端: 首次建库 -> 相同序列再调用复用(不再 makedb) -> 序列变化重建。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    calls = []

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        calls.append(cmd)
        if cmd[1] == "makedb":
            db_path = cmd[cmd.index("-d") + 1]
            with open(f"{db_path}.dmnd", "w", encoding="utf-8") as fh:
                fh.write("fake dmnd")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    aligner = DiamondAligner(DiamondConfig(work_dir=_tmp_work_dir(tmp_path)))
    genes = [_gene("g1|1", 100), _gene("g1|2", 80)]

    first = aligner.build_index(genes, index_id="genome_x")
    assert len(calls) == 1
    second = aligner.build_index(list(genes), index_id="genome_x")
    assert second == first
    assert len(calls) == 1

    aligner.build_index([_gene("g1|1", 100), _gene("g1|2", 81)], index_id="genome_x")
    assert len(calls) == 2


def test_build_index_empty_genes_returns_none_without_calling_subprocess(monkeypatch, tmp_path):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")

    def _should_not_be_called(*args, **kwargs):
        raise AssertionError("subprocess.run 不应被调用")

    monkeypatch.setattr(subprocess, "run", _should_not_be_called)

    aligner = DiamondAligner(DiamondConfig(work_dir=_tmp_work_dir(tmp_path)))
    assert aligner.build_index([]) is None


def test_index_exists_true_when_dmnd_file_present(tmp_path):
    # 第二轮漏洞5回归测试: index_exists 应据此判断 --resume 时索引是否可用。
    db_path = os.path.join(str(tmp_path), "db")
    with open(f"{db_path}.dmnd", "w", encoding="utf-8") as fh:
        fh.write("fake dmnd")

    aligner = DiamondAligner(DiamondConfig(work_dir=_tmp_work_dir(tmp_path)))
    assert aligner.index_exists(db_path) is True


def test_index_exists_false_when_dmnd_file_missing(tmp_path):
    # 索引目录被手动删除(或从未建立)时应返回 False, 而不是让 blastp 子进程崩溃。
    db_path = os.path.join(str(tmp_path), "does_not_exist", "db")
    aligner = DiamondAligner(DiamondConfig(work_dir=_tmp_work_dir(tmp_path)))
    assert aligner.index_exists(db_path) is False
    assert aligner.index_exists(None) is False


def test_search_runs_blastp_against_persisted_index_without_query_makedb(monkeypatch, tmp_path):
    """diamond 的 search() 不需要像 mmseqs 那样对 query 单独建库, 只调用一次 blastp。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    calls = []

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        calls.append(cmd)
        result_tsv = cmd[cmd.index("-o") + 1]
        with open(result_tsv, "w", encoding="utf-8") as fh:
            fh.write("q1\ts1\t80.0\t0.8\t0.8\t1e-10\t100.0\t50\t10\t10")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    aligner = DiamondAligner(DiamondConfig(work_dir=_tmp_work_dir(tmp_path)))
    persisted_index = os.path.join(str(tmp_path), "persisted", "db")
    results = aligner.search([_gene("q1", 10)], persisted_index)

    # search() 只应调用一次 blastp(不需要像 mmseqs 那样先 createdb query)
    assert len(calls) == 1
    assert calls[0][1] == "blastp"
    assert calls[0][calls[0].index("-d") + 1] == persisted_index
    # 比对中间文件(query.fasta/result.tsv)应持久化保存在 index 所在目录的
    # search/ 子目录下, 不使用临时目录(与 mmseqs_adapter 保持一致)。
    assert os.path.exists(os.path.join(str(tmp_path), "persisted", "search", "query.fasta"))
    assert os.path.exists(os.path.join(str(tmp_path), "persisted", "search", "result.tsv"))
    assert len(results) == 1
    assert results[0].identity == pytest.approx(0.8)


def test_search_overwrites_previous_results_for_same_index_dir(monkeypatch, tmp_path):
    """重跑同一 index(如同一 genome_id)时应覆盖旧的 search/ 目录内容。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        result_tsv = cmd[cmd.index("-o") + 1]
        with open(result_tsv, "w", encoding="utf-8") as fh:
            fh.write("q1\ts1\t80.0\t0.8\t0.8\t1e-10\t100.0\t50\t10\t10")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    aligner = DiamondAligner(DiamondConfig(work_dir=_tmp_work_dir(tmp_path)))
    persisted_index = os.path.join(str(tmp_path), "persisted", "db")

    search_dir = os.path.join(str(tmp_path), "persisted", "search")
    os.makedirs(search_dir, exist_ok=True)
    stale_file = os.path.join(search_dir, "stale.txt")
    with open(stale_file, "w", encoding="utf-8") as fh:
        fh.write("stale")

    aligner.search([_gene("q1", 10)], persisted_index)

    assert not os.path.exists(stale_file)
    assert os.path.exists(os.path.join(search_dir, "result.tsv"))


def test_search_tag_uses_separate_subdir_and_does_not_overwrite_other_tags(monkeypatch, tmp_path):
    """不同 tag 的 search 调用应写入各自独立的子目录, 互不覆盖
    (2026-10-02 与用户确认: 修复 intra自比对/join/full补边三类调用共用
    固定 `search/` 子目录而互相覆盖彼此中间结果的问题)。
    """
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        result_tsv = cmd[cmd.index("-o") + 1]
        with open(result_tsv, "w", encoding="utf-8") as fh:
            fh.write("q1\ts1\t80.0\t0.8\t0.8\t1e-10\t100.0\t50\t10\t10")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    aligner = DiamondAligner(DiamondConfig(work_dir=_tmp_work_dir(tmp_path)))
    persisted_index = os.path.join(str(tmp_path), "persisted", "db")

    aligner.search([_gene("q1", 10)], persisted_index, tag="full_from_genomeA")
    aligner.search([_gene("q2", 10)], persisted_index, tag="full_from_genomeC")

    result_a = os.path.join(
        str(tmp_path), "persisted", "search_full_from_genomeA", "result.tsv"
    )
    result_c = os.path.join(
        str(tmp_path), "persisted", "search_full_from_genomeC", "result.tsv"
    )
    assert os.path.exists(result_a)
    assert os.path.exists(result_c)


def test_search_self_search_reuses_genes_fasta_without_rewriting_query(monkeypatch, tmp_path):
    """self_search=True(2026-10-02, 方案3, 与用户确认): query 与 index 为同一份
    序列集合(IntraGenomeStage 自比对场景)时, 应直接复用 build_index 已写好的
    genes.fasta 作为 blastp 的查询输入, 不再重新写一份内容100%重复的
    query.fasta。
    """
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    calls = []

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        calls.append(cmd)
        result_tsv = cmd[cmd.index("-o") + 1]
        with open(result_tsv, "w", encoding="utf-8") as fh:
            fh.write("q1\tq1\t100.0\t1.0\t1.0\t0.0\t100.0\t50\t10\t10")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    aligner = DiamondAligner(DiamondConfig(work_dir=_tmp_work_dir(tmp_path)))
    index_dir = os.path.join(str(tmp_path), "persisted")
    os.makedirs(index_dir, exist_ok=True)
    genes_fasta = os.path.join(index_dir, "genes.fasta")
    with open(genes_fasta, "w", encoding="utf-8") as fh:
        fh.write(">q1\nMMMMMMMMMM\n")
    persisted_index = os.path.join(index_dir, "db")

    aligner.search(
        [_gene("q1", 10)], persisted_index, tag="intra_self", self_search=True
    )

    assert len(calls) == 1
    # blastp 的 -q 应直接指向已存在的 genes.fasta, 而非新建的 query.fasta。
    assert calls[0][calls[0].index("-q") + 1] == genes_fasta
    assert not os.path.exists(
        os.path.join(index_dir, "search_intra_self", "query.fasta")
    )
    assert os.path.exists(os.path.join(index_dir, "search_intra_self", "result.tsv"))


def test_search_empty_query_or_index_returns_empty_without_calling_subprocess(monkeypatch, tmp_path):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")

    def _should_not_be_called(*args, **kwargs):
        raise AssertionError("subprocess.run 不应被调用")

    monkeypatch.setattr(subprocess, "run", _should_not_be_called)

    aligner = DiamondAligner(DiamondConfig(work_dir=_tmp_work_dir(tmp_path)))
    assert aligner.search([], "/fake/db") == []
    assert aligner.search([_gene("q1", 10)], None) == []


def test_cleanup_search_removes_tagged_subdir_but_not_index(monkeypatch, tmp_path):
    """数据管理优化第3项(2026-10-03 与用户确认): `cleanup_search(index, tag)`
    应删除 `<index_dir>/search_<tag>/` 中间文件子目录, 不影响索引本身。
    """
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        result_tsv = cmd[cmd.index("-o") + 1]
        with open(result_tsv, "w", encoding="utf-8") as fh:
            fh.write("q1\ts1\t80.0\t0.8\t0.8\t1e-10\t100.0\t50\t10\t10")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    aligner = DiamondAligner(DiamondConfig(work_dir=_tmp_work_dir(tmp_path)))
    persisted_index = os.path.join(str(tmp_path), "persisted", "db")
    os.makedirs(os.path.dirname(persisted_index), exist_ok=True)
    with open(f"{persisted_index}.dmnd", "w", encoding="utf-8") as fh:
        fh.write("fake db")

    aligner.search([_gene("q1", 10)], persisted_index, tag="join")
    search_dir = os.path.join(str(tmp_path), "persisted", "search_join")
    assert os.path.exists(search_dir)

    aligner.cleanup_search(persisted_index, tag="join")

    assert not os.path.exists(search_dir)
    # 索引本身不受影响。
    assert os.path.exists(f"{persisted_index}.dmnd")


def test_cleanup_search_with_falsy_index_is_noop(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    aligner = DiamondAligner()
    # 不应抛出任何异常。
    aligner.cleanup_search(None, tag="join")
    aligner.cleanup_search("", tag="join")


def test_run_diamond_search_passes_default_timeout_to_subprocess_run(monkeypatch):
    """工程审查问题8(2026-10-03 与用户确认): subprocess.run 应携带
    DiamondConfig.timeout_seconds(默认3600秒), 避免外部工具卡死时进程
    永久挂起。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    captured = []

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        captured.append(kwargs.get("timeout"))
        if cmd[1] == "blastp":
            result_tsv = cmd[cmd.index("-o") + 1]
            with open(result_tsv, "w", encoding="utf-8") as fh:
                fh.write("")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    aligner = DiamondAligner()
    aligner.align_all_vs_all([_gene("g1", 10), _gene("g2", 10)])

    assert captured == [3600, 3600]


def test_run_diamond_search_timeout_expired_raises_clear_runtime_error(monkeypatch):
    """工程审查问题8(2026-10-03 与用户确认): diamond 命令执行超时时,
    应被转换为清晰的 RuntimeError, 而不是让 subprocess.TimeoutExpired
    直接向上抛出。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")

    def _fake_run(cmd, check, capture_output, text, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout"))

    monkeypatch.setattr(subprocess, "run", _fake_run)

    aligner = DiamondAligner(DiamondConfig(timeout_seconds=5))
    with pytest.raises(RuntimeError, match="timed out"):
        aligner.align_all_vs_all([_gene("g1", 10), _gene("g2", 10)])


def test_default_work_dir_is_none():
    """代码深度检查问题13(2026-11-29 与用户确认): work_dir 不再有相对路径默认值。"""
    assert DiamondConfig().work_dir is None


def test_build_index_without_work_dir_raises_value_error(monkeypatch, tmp_path):
    """work_dir 为 None 时 build_index 抛 ValueError, 且不会在 cwd 下悄悄创建目录。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    monkeypatch.chdir(tmp_path)

    def _should_not_be_called(*args, **kwargs):
        raise AssertionError("subprocess.run 不应被调用")

    monkeypatch.setattr(subprocess, "run", _should_not_be_called)

    aligner = DiamondAligner()
    with pytest.raises(ValueError, match="work_dir"):
        aligner.build_index([_gene("g1|1", 100)], index_id="genome_x")

    assert list(tmp_path.iterdir()) == []


def test_build_index_empty_genes_without_work_dir_returns_none(monkeypatch):
    """空序列集合没有索引可建, 不需要 work_dir, 仍返回 None。"""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/diamond")
    assert DiamondAligner().build_index([]) is None
