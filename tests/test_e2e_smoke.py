"""使用真实大肠杆菌蛋白质组(testdatasets/ecoli32)与真实 mmseqs2 / diamond / mcl 的端到端测试。

覆盖完整主干链路: `linc run` -> `--resume` -> `-a/--append` -> `linc pan`,
并校验基因守恒、泛基因组生物学不变量、collapsed 折叠与真实 MCL 触发。
本地未安装外部二进制时跳过, CI 环境缺失工具或数据集则直接失败。
"""
import json
import os
import shutil
from pathlib import Path
from typing import List, Set, Tuple

import pytest
from typer.testing import CliRunner

from linc.cli import app

pytestmark = pytest.mark.e2e

runner = CliRunner()

REPO_ROOT = Path(__file__).resolve().parent.parent
ECOLI32_DIR = REPO_ROOT / "testdatasets" / "ecoli32"
ECOLI3_FILES = (
    "GCA_000005845.2.faa",
    "GCA_000007445.1.faa",
    "GCA_000008865.2.faa",
)
THREADS = str(min(4, os.cpu_count() or 2))


def _require_binaries(*names: str) -> None:
    missing = [name for name in names if shutil.which(name) is None]
    if not missing:
        return
    msg = f"Missing required external binaries in PATH: {', '.join(missing)}"
    if os.environ.get("CI"):
        pytest.fail(msg)
    pytest.skip(msg)


def _stage_ecoli_genomes(target_dir: Path, names: Tuple[str, ...]) -> Set[str]:
    """将指定真实大肠杆菌 FASTA 软链到 target_dir, 返回所有基因的原始 header 集合。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    gene_ids: Set[str] = set()
    for name in names:
        src = ECOLI32_DIR / name
        if not src.exists():
            msg = f"Missing real test dataset file: {src}"
            if os.environ.get("CI"):
                pytest.fail(msg)
            pytest.skip(msg)
        dst = target_dir / name
        os.symlink(src, dst)
        for line in src.read_text(encoding="utf-8").splitlines():
            if line.startswith(">"):
                gene_ids.add(line[1:].strip().split()[0])
    return gene_ids


def _parse_orthogroups(path: Path) -> Tuple[List[Set[str]], List[str]]:
    families: List[Set[str]] = []
    all_members: List[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        _, members_str = line.split(":", 1)
        members = members_str.split()
        assert members, f"Empty orthogroup line: {raw_line}"
        families.append(set(members))
        all_members.extend(members)
    return families, all_members


def _assert_real_orthogroups_valid(
    output_dir: Path, expected_genes: Set[str]
) -> Tuple[List[Set[str]], str]:
    og_path = output_dir / "Orthogroups.txt"
    assert og_path.exists()
    og_text = og_path.read_text(encoding="utf-8")
    families, all_members = _parse_orthogroups(og_path)

    # 1. 基因守恒: 不丢基因、不重复归属
    assert len(all_members) == len(expected_genes)
    assert set(all_members) == expected_genes
    # 2. 生物学不变量: 大肠杆菌菌株间高度保守, 应存在大量多基因同源家族而非退化为全孤立基因
    multi_gene_families = [f for f in families if len(f) >= 2]
    assert len(multi_gene_families) >= 2500
    assert len(families) < len(expected_genes) * 0.85
    # 3. collapsed 模式应有实际折叠记录
    collapse_map = output_dir / "collapse_map.tsv"
    assert collapse_map.exists()
    assert len(collapse_map.read_text(encoding="utf-8").splitlines()) > 1000
    return families, og_text


def test_mmseqs_real_ecoli_run_resume_append_and_pan(tmp_path: Path) -> None:
    _require_binaries("mmseqs", "mcl")

    base_in = tmp_path / "base_in"
    extra_in = tmp_path / "extra_in"
    out_dir = tmp_path / "mmseqs_out"
    genes_2 = _stage_ecoli_genomes(base_in, ECOLI3_FILES[:2])
    genes_3 = genes_2 | _stage_ecoli_genomes(extra_in, ECOLI3_FILES[2:])

    # 1. 2 株真实大肠杆菌全流程 run
    res = runner.invoke(
        app,
        ["run", "-i", str(base_in), "-o", str(out_dir), "--aligner", "mmseqs", "--threads", THREADS],
    )
    assert res.exit_code == 0, res.output
    _, og_text_run = _assert_real_orthogroups_valid(out_dir, genes_2)

    # 2. 删掉下游状态后 --resume, 结果应与首次 run 逐字节一致
    state_dir = out_dir / "linc_work" / "state"
    (state_dir / "complete_ssn.pkl").unlink()
    (state_dir / "families.pkl").unlink()
    res_resume = runner.invoke(
        app,
        [
            "run", "-i", str(base_in), "-o", str(out_dir),
            "--aligner", "mmseqs", "--resume", "--threads", THREADS,
        ],
    )
    assert res_resume.exit_code == 0, res_resume.output
    _, og_text_resume = _assert_real_orthogroups_valid(out_dir, genes_2)
    assert og_text_resume == og_text_run

    # 3. -a/--append 增量并入第 3 株大肠杆菌
    res_append = runner.invoke(
        app,
        [
            "run", "-i", str(base_in), "-o", str(out_dir),
            "-a", str(extra_in), "--aligner", "mmseqs", "--threads", THREADS,
        ],
    )
    assert res_append.exit_code == 0, res_append.output
    families_3, _ = _assert_real_orthogroups_valid(out_dir, genes_3)

    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert [r["mode"] for r in manifest["runs"]] == ["run", "resume", "append"]

    # 4. linc pan 泛基因组报告可正常生成且统计自洽
    res_pan = runner.invoke(app, ["pan", "-o", str(out_dir), "--quiet"])
    assert res_pan.exit_code == 0, res_pan.output
    assert (out_dir / "report" / "report.html").exists()
    summary = json.loads((out_dir / "report" / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["n_genomes"] == 3
    assert summary["counts"]["n_genes"] == len(genes_3)
    assert summary["counts"]["n_families"] == len(families_3)
    assert summary["counts"]["n_genes_without_family"] == 0
    assert summary["mcl"]["component_size"]["max"] >= 5


def test_diamond_real_ecoli_run_and_pan(tmp_path: Path) -> None:
    _require_binaries("diamond", "mcl")

    in_dir = tmp_path / "diamond_in"
    out_dir = tmp_path / "diamond_out"
    genes_2 = _stage_ecoli_genomes(in_dir, ECOLI3_FILES[:2])

    res = runner.invoke(
        app,
        ["run", "-i", str(in_dir), "-o", str(out_dir), "--aligner", "diamond", "--threads", THREADS],
    )
    assert res.exit_code == 0, res.output
    families_2, _ = _assert_real_orthogroups_valid(out_dir, genes_2)

    res_pan = runner.invoke(app, ["pan", "-o", str(out_dir), "--quiet"])
    assert res_pan.exit_code == 0, res_pan.output
    assert (out_dir / "report" / "report.html").exists()
    summary = json.loads((out_dir / "report" / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["n_genomes"] == 2
    assert summary["counts"]["n_genes"] == len(genes_2)
    assert summary["counts"]["n_families"] == len(families_2)
    assert summary["counts"]["n_genes_without_family"] == 0
