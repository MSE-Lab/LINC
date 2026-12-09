"""Real-data end-to-end tests on 3 E. coli genomes using real DIAMOND and MMseqs2 binaries."""

from __future__ import annotations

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
ECOLI_DIR = Path(__file__).resolve().parent.parent / "testdatasets" / "ecoli32"
ECOLI3_FILES = (
    "GCA_000005845.2.faa",
    "GCA_000008865.2.faa",
    "GCA_000010485.1.faa",
)
THREADS = str(min(4, os.cpu_count() or 1))


def _require_binary(name: str) -> None:
    if shutil.which(name) is None:
        pytest.skip(f"External binary '{name}' not found on PATH")


def _stage_genomes(dst: Path, filenames: Tuple[str, ...]) -> Set[str]:
    dst.mkdir(parents=True, exist_ok=True)
    genes: Set[str] = set()
    for fname in filenames:
        src = ECOLI_DIR / fname
        if not src.is_file():
            pytest.skip(f"Missing real test genome: {src}")
        target = dst / fname
        shutil.copy2(src, target)
        with open(target, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(">"):
                    genes.add(line[1:].strip().split()[0])
    return genes


def _parse_orthogroups(og_path: Path) -> Tuple[List[Set[str]], List[str]]:
    families: List[Set[str]] = []
    all_members: List[str] = []
    for raw in og_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        _, members_str = line.split(":", 1)
        members = members_str.split()
        assert members
        families.append(set(members))
        all_members.extend(members)
    return families, all_members


def _assert_valid_ecoli(out_dir: Path, expected_genes: Set[str]) -> Tuple[List[Set[str]], str]:
    og_path = out_dir / "Orthogroups.txt"
    assert og_path.is_file()
    og_text = og_path.read_text(encoding="utf-8")
    families, all_members = _parse_orthogroups(og_path)

    # 100% gene conservation (no dropped or duplicated genes)
    assert len(all_members) == len(expected_genes)
    assert set(all_members) == expected_genes
    # Biological sanity: closely related E. coli strains share thousands of orthogroups
    multi = [f for f in families if len(f) >= 2]
    assert len(multi) >= 2500
    assert len(families) < len(expected_genes) * 0.80
    return families, og_text


@pytest.mark.parametrize("backend", ["diamond", "mmseqs"])
def test_real_ecoli3_run_recut_append_and_batch_parity(tmp_path: Path, backend: str) -> None:
    _require_binary(backend)

    base_in = tmp_path / "base"
    extra_in = tmp_path / "extra"
    all_in = tmp_path / "all"
    out_inc = tmp_path / f"out_{backend}_inc"
    out_batch = tmp_path / f"out_{backend}_batch"

    genes_2 = _stage_genomes(base_in, ECOLI3_FILES[:2])
    genes_3 = genes_2 | _stage_genomes(extra_in, ECOLI3_FILES[2:])
    _stage_genomes(all_in, ECOLI3_FILES)

    # 1. Full run on 2 genomes
    r_run = runner.invoke(
        app,
        [
            "run", "-i", str(base_in), "-o", str(out_inc),
            "--aligner", backend, "--sensitivity", "fast", "--threads", THREADS,
        ],
    )
    assert r_run.exit_code == 0, r_run.output
    fams_2, og_2_05 = _assert_valid_ecoli(out_inc, genes_2)

    # 2. Sub-second recut to finer resolution and back to 0.05 (byte-for-byte identical)
    r_fine = runner.invoke(app, ["recut", "-o", str(out_inc), "-r", "0.15"])
    assert r_fine.exit_code == 0, r_fine.output
    fams_fine, _ = _assert_valid_ecoli(out_inc, genes_2)
    assert len(fams_fine) >= len(fams_2)

    r_back = runner.invoke(app, ["recut", "-o", str(out_inc), "-r", "0.05"])
    assert r_back.exit_code == 0, r_back.output
    assert (out_inc / "Orthogroups.txt").read_text(encoding="utf-8") == og_2_05

    # 3. Incremental append of genome 3 (inherits aligner + sensitivity automatically)
    r_app = runner.invoke(
        app, ["run", "-o", str(out_inc), "-a", str(extra_in), "--threads", THREADS]
    )
    assert r_app.exit_code == 0, r_app.output
    fams_inc_3, _ = _assert_valid_ecoli(out_inc, genes_3)
    summary_app = json.loads((out_inc / "run_summary.json").read_text(encoding="utf-8"))
    assert summary_app["mode"] == "append"
    assert summary_app["n_genomes"] == 3
    assert summary_app["n_reused_components"] > 0

    # 4. Batch parity on all 3 genomes: >= 99% exact family set identity
    r_batch = runner.invoke(
        app,
        [
            "run", "-i", str(all_in), "-o", str(out_batch),
            "--aligner", backend, "--sensitivity", "fast", "--threads", THREADS,
        ],
    )
    assert r_batch.exit_code == 0, r_batch.output
    fams_batch_3, _ = _assert_valid_ecoli(out_batch, genes_3)

    batch_multi = {frozenset(f) for f in fams_batch_3 if len(f) >= 2}
    inc_multi = {frozenset(f) for f in fams_inc_3 if len(f) >= 2}
    exact_overlap = len(batch_multi & inc_multi) / max(1, len(batch_multi))
    assert exact_overlap >= 0.99, f"{backend}: Batch vs Append exact overlap = {exact_overlap:.4f}"
