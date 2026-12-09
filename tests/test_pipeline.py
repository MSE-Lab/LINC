"""End-to-end unit tests for run, append (Batch == Append + CC cache), recut, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from linc.aligner import MockAligner
from linc.cli import app
from linc.fasta import FastaError
from linc.pipeline import RunConfig, append_pipeline, recut_pipeline, run_pipeline
from linc.state import StateError


def _write_genome(directory: Path, name: str, genes: list[tuple[str, str]]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    p = directory / f"{name}.faa"
    p.write_text("".join(f">{gid}\n{seq}\n" for gid, seq in genes), encoding="utf-8")
    return p


def _asymmetric_kmer_scorer(qseq: str, tseq: str) -> float:
    """Deterministic slightly asymmetric protein scorer mimicking real BLAST/DIAMOND."""
    k = 4
    q_kmers = {qseq[i : i + k] for i in range(max(0, len(qseq) - k + 1))}
    t_kmers = {tseq[i : i + k] for i in range(max(0, len(tseq) - k + 1))}
    if not q_kmers or not t_kmers:
        return 0.0
    shared = len(q_kmers & t_kmers)
    if shared == 0:
        return 0.0
    # Slight asymmetry based on query length to verify bidirectional incremental alignment!
    base = 120.0 * (shared / len(q_kmers))
    return base if len(qseq) >= len(tseq) else base * 0.92


def _make_synthetic_genomes() -> dict[str, list[tuple[str, str]]]:
    # 3 distinct protein families across 4 genomes + 1 family with exact identical sequence across genomes
    fam_a = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
    fam_b = "MNPQRSTVWYWWWWWWWWWWYYYYYYYYYY"
    fam_c = "HHHHHHHHHHKKKKKKKKKKRRRRRRRRRR"

    def mutate(seq: str, pos: int, ch: str) -> str:
        return seq[:pos] + ch + seq[pos + 1 :]

    return {
        "sp1": [
            ("sp1|A1", fam_a),
            ("sp1|B1", fam_b),
            ("sp1|C1", fam_c),
            ("sp1|U1", "DDDDDDDDDDFFFFFFFFFFGGGGGGGGGG"),
        ],
        "sp2": [
            ("sp2|A1", mutate(fam_a, 5, "A")),
            ("sp2|B1", fam_b),  # exact duplicate of sp1|B1!
            ("sp2|C1", mutate(fam_c, 10, "A")),
        ],
        "sp3": [
            ("sp3|A1", mutate(fam_a, 12, "V")),
            ("sp3|B1", mutate(fam_b, 3, "L")),
            ("sp3|C1", mutate(fam_c, 20, "N")),
        ],
        "sp4": [
            # sp4 touches fam_a (novel variant) and fam_b (exact duplicate), does NOT touch fam_c!
            ("sp4|A1", mutate(fam_a, 20, "I")),
            ("sp4|B1", fam_b),
        ],
    }


def test_batch_equals_append_and_cc_cache_reuses_untouched(tmp_path: Path) -> None:
    genomes = _make_synthetic_genomes()
    base_dir = tmp_path / "base"
    extra_dir = tmp_path / "extra"
    all_dir = tmp_path / "all"

    for name in ("sp1", "sp2", "sp3"):
        _write_genome(base_dir, name, genomes[name])
        _write_genome(all_dir, name, genomes[name])
    _write_genome(extra_dir, "sp4", genomes["sp4"])
    _write_genome(all_dir, "sp4", genomes["sp4"])

    out_batch = tmp_path / "out_batch"
    out_inc = tmp_path / "out_inc"

    s_batch = run_pipeline(
        all_dir,
        out_batch,
        config=RunConfig(resolution=0.05),
        aligner=MockAligner(_asymmetric_kmer_scorer),
    )
    run_pipeline(
        base_dir,
        out_inc,
        config=RunConfig(resolution=0.05),
        aligner=MockAligner(_asymmetric_kmer_scorer),
    )
    inc_aligner = MockAligner(_asymmetric_kmer_scorer)
    s_app = append_pipeline(extra_dir, out_inc, aligner=inc_aligner)

    # Batch == Append byte-for-byte identical Orthogroups.txt!
    og_batch = (out_batch / "Orthogroups.txt").read_text(encoding="utf-8")
    og_inc = (out_inc / "Orthogroups.txt").read_text(encoding="utf-8")
    assert og_inc == og_batch
    assert s_app.n_genomes == 4
    assert s_app.n_genes == s_batch.n_genes
    assert s_app.n_new_unique == 1  # sp4|B1 was already exact-hashed -> only sp4|A1 aligned!
    assert len(inc_aligner.calls) == 2  # bidirectional: (new->all) and (old->new)
    assert s_app.n_reused_components >= 1  # fam_c CC untouched -> 100% cache hit!


def test_append_with_all_exact_duplicates_makes_zero_aligner_calls(tmp_path: Path) -> None:
    genomes = _make_synthetic_genomes()
    base_dir = tmp_path / "base"
    extra_dir = tmp_path / "extra"
    _write_genome(base_dir, "sp1", genomes["sp1"])
    _write_genome(base_dir, "sp2", genomes["sp2"])
    # sp5 has only sequences already verbatim in sp1/sp2
    _write_genome(extra_dir, "sp5", [("sp5|B1", genomes["sp1"][1][1])])

    out_dir = tmp_path / "out"
    run_pipeline(base_dir, out_dir, aligner=MockAligner(_asymmetric_kmer_scorer))
    aligner2 = MockAligner(_asymmetric_kmer_scorer)
    s_app = append_pipeline(extra_dir, out_dir, aligner=aligner2)

    assert s_app.n_new_unique == 0
    assert aligner2.calls == []


def test_recut_and_safety_guards(tmp_path: Path) -> None:
    genomes = _make_synthetic_genomes()
    base_dir = tmp_path / "base"
    for name in ("sp1", "sp2", "sp3"):
        _write_genome(base_dir, name, genomes[name])

    out_dir = tmp_path / "out"
    run_pipeline(
        base_dir,
        out_dir,
        config=RunConfig(resolution=0.05),
        aligner=MockAligner(_asymmetric_kmer_scorer),
    )
    og_05 = (out_dir / "Orthogroups.txt").read_text(encoding="utf-8")

    # Overwriting without force fails
    with pytest.raises(StateError, match="--force"):
        run_pipeline(base_dir, out_dir, aligner=MockAligner(_asymmetric_kmer_scorer))

    # Recut higher resolution and back to 0.05 (byte-for-byte identical)
    s_fine = recut_pipeline(out_dir, resolution=0.95)
    assert s_fine.mode == "recut"
    s_back = recut_pipeline(out_dir, resolution=0.05)
    assert s_back.resolution == 0.05
    assert (out_dir / "Orthogroups.txt").read_text(encoding="utf-8") == og_05

    # Recut below min_sim fails clearly
    with pytest.raises(ValueError, match="below the saved tree floor"):
        recut_pipeline(out_dir, resolution=0.001)

    # Append with mismatched sensitivity or duplicate genome fails clearly
    extra_dir = tmp_path / "extra"
    _write_genome(extra_dir, "sp4", genomes["sp4"])
    with pytest.raises(StateError, match="Aligner mismatch"):
        append_pipeline(
            extra_dir,
            out_dir,
            aligner=MockAligner(_asymmetric_kmer_scorer, sensitivity="remote"),
        )

    dup_dir = tmp_path / "dup"
    _write_genome(dup_dir, "sp1", [("sp1|Z1", "QQQQQQQQQQ")])
    with pytest.raises(FastaError, match="Duplicate genome name"):
        append_pipeline(dup_dir, out_dir, aligner=MockAligner(_asymmetric_kmer_scorer))


def test_cli_run_recut_append_and_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    ver = runner.invoke(app, ["--version"])
    assert ver.exit_code == 0
    assert "linc " in ver.output

    missing_i = runner.invoke(app, ["run", "-o", str(tmp_path / "out")])
    assert missing_i.exit_code == 2

    def fake_create_aligner(backend: str, sensitivity: str = "sensitive", **_kw):
        m = MockAligner(_asymmetric_kmer_scorer, sensitivity=sensitivity)
        m.name = backend
        return m

    monkeypatch.setattr("linc.pipeline.create_aligner", fake_create_aligner)

    genomes = _make_synthetic_genomes()
    base_dir = tmp_path / "base"
    extra_dir = tmp_path / "extra"
    for name in ("sp1", "sp2", "sp3"):
        _write_genome(base_dir, name, genomes[name])
    _write_genome(extra_dir, "sp4", genomes["sp4"])
    out_dir = tmp_path / "cli_out"

    r1 = runner.invoke(
        app,
        ["run", "-i", str(base_dir), "-o", str(out_dir), "--aligner", "mmseqs", "--sensitivity", "fast"],
    )
    assert r1.exit_code == 0, r1.output
    summary1 = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary1["mode"] == "run"
    assert summary1["aligner"] == "mmseqs"
    assert summary1["sensitivity"] == "fast"

    r2 = runner.invoke(app, ["recut", "-o", str(out_dir), "-r", "0.10"])
    assert r2.exit_code == 0, r2.output

    # Append inherits aligner=mmseqs, sensitivity=fast automatically without specifying them!
    r3 = runner.invoke(app, ["run", "-o", str(out_dir), "-a", str(extra_dir)])
    assert r3.exit_code == 0, r3.output
    summary3 = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary3["mode"] == "append"
    assert summary3["n_genomes"] == 4

    # Mismatched --aligner on append is rejected
    r_bad = runner.invoke(
        app, ["run", "-o", str(out_dir), "-a", str(extra_dir), "--aligner", "diamond"]
    )
    assert r_bad.exit_code == 1
