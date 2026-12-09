"""Unit tests for DIAMOND / MMseqs2 aligner command construction and BSR aggregation."""

from __future__ import annotations

import math

import pytest

from linc.aligner import (
    DiamondAligner,
    MMseqsAligner,
    create_aligner,
    hits_to_undirected_bsr,
)


def test_diamond_sensitivity_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")

    d_fast = DiamondAligner(sensitivity="fast", threads=4)
    cmd_fast = d_fast.build_search_cmd("q.faa", "db", "out.tsv")
    assert "--default" not in cmd_fast
    assert "--more-sensitive" not in cmd_fast
    assert "--ultra-sensitive" not in cmd_fast
    assert "-p" in cmd_fast and "4" in cmd_fast
    assert "--max-hsps" in cmd_fast

    d_sens = DiamondAligner(sensitivity="sensitive")
    cmd_sens = d_sens.build_search_cmd("q.faa", "db", "out.tsv")
    assert "--more-sensitive" in cmd_sens

    d_rem = DiamondAligner(sensitivity="remote")
    cmd_rem = d_rem.build_search_cmd("q.faa", "db", "out.tsv")
    assert "--ultra-sensitive" in cmd_rem


def test_mmseqs_sensitivity_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")

    m_fast = MMseqsAligner(sensitivity="fast", threads=8)
    cmd_fast = m_fast.build_search_cmd("q.faa", "t.faa", "out.tsv", "tmp")
    assert ["-s", "4.5"] == cmd_fast[cmd_fast.index("-s") : cmd_fast.index("-s") + 2]
    assert "--num-iterations" not in cmd_fast
    assert "--threads" in cmd_fast

    m_sens = MMseqsAligner(sensitivity="sensitive")
    cmd_sens = m_sens.build_search_cmd("q.faa", "t.faa", "out.tsv", "tmp")
    assert ["-s", "7.5"] == cmd_sens[cmd_sens.index("-s") : cmd_sens.index("-s") + 2]
    assert "--num-iterations" not in cmd_sens

    m_rem = MMseqsAligner(sensitivity="remote")
    cmd_rem = m_rem.build_search_cmd("q.faa", "t.faa", "out.tsv", "tmp")
    assert "--num-iterations" in cmd_rem
    assert cmd_rem[cmd_rem.index("--num-iterations") + 1] == "2"


def test_invalid_aligner_or_sensitivity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    with pytest.raises(ValueError, match="Invalid sensitivity"):
        DiamondAligner(sensitivity="bogus")
    with pytest.raises(ValueError, match="Unknown aligner"):
        create_aligner("blastp")


def test_hits_to_undirected_bsr_symmetry_and_clamping() -> None:
    h2i = {"h0": 0, "h1": 1, "h2": 2}
    self_bs = [100.0, 400.0, 100.0]
    hits = [
        ("h0", "h0", 100.0),   # self-hit ignored
        ("h0", "h1", 80.0),    # asymmetric lower
        ("h1", "h0", 120.0),   # asymmetric higher -> wins: 120 / sqrt(100*400) = 0.6
        ("h2", "h0", 150.0),   # > self_bs -> clamped to 1.0
        ("h0", "missing", 50.0),
    ]
    edges = hits_to_undirected_bsr(hits, h2i, self_bs)
    assert set(edges.keys()) == {(0, 1), (0, 2)}
    assert math.isclose(edges[(0, 1)], 120.0 / 200.0, rel_tol=1e-9)
    assert math.isclose(edges[(0, 2)], 1.0, rel_tol=1e-9)

    # Incremental update keeps higher BSR
    hits_to_undirected_bsr([("h0", "h1", 160.0)], h2i, self_bs, existing_edges=edges)
    assert math.isclose(edges[(0, 1)], 0.8, rel_tol=1e-9)
