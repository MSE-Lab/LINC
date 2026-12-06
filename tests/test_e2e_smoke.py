"""使用真实 mmseqs2 / diamond / mcl 的轻量端到端正确性测试。

在测试内确定性生成 3 个微型合成蛋白基因组(共 12 条约 150 aa 序列), 覆盖:
- 高相似跨物种核心同源基因 + 同物种近期旁系(触发 collapsed 折叠与还原);
- 中等相似 5 成员同源家族(连通分量 >= 默认 mcl_min_component_size=5, 真实触发 mcl);
- 物种特有孤立基因(验证不误合并、不丢基因)。

通过环境变量 `CI` 区分运行环境: 本地未安装外部二进制时跳过, CI 环境缺失工具则直接失败。
"""
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, FrozenSet, List, Set, Tuple

import pytest
from typer.testing import CliRunner

from linc.cli import app

pytestmark = pytest.mark.e2e

runner = CliRunner()

_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

EXPECTED_FAMILIES: Set[FrozenSet[str]] = {
    frozenset({"ga_core1", "ga_core1_dup", "gb_core1", "gc_core1"}),
    frozenset({"ga_mcl1", "ga_mcl2", "gb_mcl1", "gb_mcl2", "gc_mcl1"}),
    frozenset({"ga_uniq"}),
    frozenset({"gb_uniq"}),
    frozenset({"gc_uniq"}),
}
ALL_GENES: Set[str] = set().union(*EXPECTED_FAMILIES)


def _require_binaries(*names: str) -> None:
    missing = [name for name in names if shutil.which(name) is None]
    if not missing:
        return
    msg = f"Missing required external binaries in PATH: {', '.join(missing)}"
    if os.environ.get("CI"):
        pytest.fail(msg)
    pytest.skip(msg)


def _random_protein(rng: random.Random, length: int = 160) -> str:
    return "".join(rng.choice(_AMINO_ACIDS) for _ in range(length))


def _mutate(seq: str, rate: float, rng: random.Random) -> str:
    chars = list(seq)
    n_mut = int(len(chars) * rate)
    for idx in rng.sample(range(len(chars)), n_mut):
        choices = [aa for aa in _AMINO_ACIDS if aa != chars[idx]]
        chars[idx] = rng.choice(choices)
    return "".join(chars)


def _build_synthetic_genomes() -> Dict[str, List[Tuple[str, str]]]:
    rng = random.Random(42)
    core_anc = _random_protein(rng)
    mcl_anc = _random_protein(rng)

    ga_core1 = _mutate(core_anc, 0.03, rng)
    return {
        "genome_a.faa": [
            ("ga_core1", ga_core1),
            ("ga_core1_dup", _mutate(ga_core1, 0.04, rng)),
            ("ga_mcl1", _mutate(mcl_anc, 0.14, rng)),
            ("ga_mcl2", _mutate(mcl_anc, 0.14, rng)),
            ("ga_uniq", _random_protein(rng)),
        ],
        "genome_b.faa": [
            ("gb_core1", _mutate(core_anc, 0.04, rng)),
            ("gb_mcl1", _mutate(mcl_anc, 0.14, rng)),
            ("gb_mcl2", _mutate(mcl_anc, 0.14, rng)),
            ("gb_uniq", _random_protein(rng)),
        ],
        "genome_c.faa": [
            ("gc_core1", _mutate(core_anc, 0.04, rng)),
            ("gc_mcl1", _mutate(mcl_anc, 0.14, rng)),
            ("gc_uniq", _random_protein(rng)),
        ],
    }


def _write_genomes(target_dir: Path, names: List[str]) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    genomes = _build_synthetic_genomes()
    for name in names:
        lines = [f">{gene_id}\n{seq}\n" for gene_id, seq in genomes[name]]
        (target_dir / name).write_text("".join(lines), encoding="utf-8")


def _parse_orthogroups(path: Path) -> Tuple[Set[FrozenSet[str]], List[str]]:
    families: Set[FrozenSet[str]] = set()
    all_members: List[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        _, members_str = line.split(":", 1)
        members = members_str.split()
        assert members, f"Empty orthogroup line: {raw_line}"
        families.add(frozenset(members))
        all_members.extend(members)
    return families, all_members


def _assert_expected_orthogroups(output_dir: Path) -> Set[FrozenSet[str]]:
    og_path = output_dir / "Orthogroups.txt"
    assert og_path.exists()
    families, all_members = _parse_orthogroups(og_path)
    # 基因守恒: 不丢基因、不重复归属
    assert len(all_members) == len(ALL_GENES)
    assert set(all_members) == ALL_GENES
    assert families == EXPECTED_FAMILIES
    return families


def test_mmseqs_run_resume_append_and_pan_end_to_end(tmp_path: Path) -> None:
    _require_binaries("mmseqs", "mcl")

    # 1. 全量 run + 正确性与基因守恒
    full_in = tmp_path / "full_in"
    _write_genomes(full_in, ["genome_a.faa", "genome_b.faa", "genome_c.faa"])
    full_out = tmp_path / "full_out"

    res = runner.invoke(
        app, ["run", "-i", str(full_in), "-o", str(full_out), "--threads", "2"]
    )
    assert res.exit_code == 0, res.output
    full_families = _assert_expected_orthogroups(full_out)

    # 2. 删掉下游状态后 --resume, 结果应与全量 run 严格一致
    state_dir = full_out / "linc_work" / "state"
    (state_dir / "complete_ssn.pkl").unlink()
    (state_dir / "families.pkl").unlink()

    res_resume = runner.invoke(
        app,
        ["run", "-i", str(full_in), "-o", str(full_out), "--resume", "--threads", "2"],
    )
    assert res_resume.exit_code == 0, res_resume.output
    resume_families = _assert_expected_orthogroups(full_out)
    assert resume_families == full_families

    # 3. 增量 append(先跑 2 个基因组, 再 -a 追加第 3 个), 结果应与全量一致
    base_in = tmp_path / "base_in"
    extra_in = tmp_path / "extra_in"
    _write_genomes(base_in, ["genome_a.faa", "genome_b.faa"])
    _write_genomes(extra_in, ["genome_c.faa"])
    append_out = tmp_path / "append_out"

    res_base = runner.invoke(
        app, ["run", "-i", str(base_in), "-o", str(append_out), "--threads", "2"]
    )
    assert res_base.exit_code == 0, res_base.output

    res_append = runner.invoke(
        app,
        [
            "run",
            "-i",
            str(base_in),
            "-o",
            str(append_out),
            "-a",
            str(extra_in),
            "--threads",
            "2",
        ],
    )
    assert res_append.exit_code == 0, res_append.output
    append_families = _assert_expected_orthogroups(append_out)
    assert append_families == full_families

    # 4. linc pan 泛基因组报告可正常生成且统计自洽
    res_pan = runner.invoke(app, ["pan", "-o", str(append_out), "--quiet"])
    assert res_pan.exit_code == 0, res_pan.output
    summary_path = append_out / "report" / "run_summary.json"
    assert summary_path.exists()
    assert (append_out / "report" / "report.html").exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["counts"]["n_genomes"] == 3
    assert summary["counts"]["n_genes"] == len(ALL_GENES)
    assert summary["counts"]["n_families"] == len(EXPECTED_FAMILIES)
    assert summary["counts"]["n_genes_without_family"] == 0
    # 验证 5 成员中等相似家族确实构成 >=5 节点的连通分量, 触发了真实 mcl
    assert summary["mcl"]["component_size"]["max"] >= 5


def test_diamond_backend_end_to_end(tmp_path: Path) -> None:
    _require_binaries("diamond", "mcl")

    in_dir = tmp_path / "diamond_in"
    _write_genomes(in_dir, ["genome_a.faa", "genome_b.faa", "genome_c.faa"])
    out_dir = tmp_path / "diamond_out"

    res = runner.invoke(
        app,
        [
            "run",
            "-i",
            str(in_dir),
            "-o",
            str(out_dir),
            "--aligner",
            "diamond",
            "--threads",
            "2",
        ],
    )
    assert res.exit_code == 0, res.output
    _assert_expected_orthogroups(out_dir)
