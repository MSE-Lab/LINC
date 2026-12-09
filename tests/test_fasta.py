"""Unit tests for FASTA loading, BLOSUM62 self-bitscore, and Exact-Hash deduplication."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from linc.fasta import (
    FastaError,
    discover_fasta_files,
    exact_hash_dedup,
    genome_name_from_path,
    hash_sequence,
    load_genomes,
    read_fasta,
    self_bitscore,
)


def _write_fa(path: Path, records: list[tuple[str, str]], gz: bool = False) -> Path:
    text = "".join(f">{gid} desc\n{seq}\n" for gid, seq in records)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def test_discover_and_read_plain_and_gzip(tmp_path: Path) -> None:
    p1 = _write_fa(tmp_path / "b_genome.faa", [("g2", "mkrta*"), ("g1", "ACDE\nFGHI")])
    p2 = _write_fa(tmp_path / "a_genome.fasta.gz", [("g3", "WWWWWW")], gz=True)
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")

    files = discover_fasta_files(tmp_path)
    assert files == [p2, p1]
    assert genome_name_from_path(p2) == "a_genome"
    assert genome_name_from_path(p1) == "b_genome"

    recs1 = read_fasta(p1)
    assert recs1 == [("g2", "MKRTA"), ("g1", "ACDEFGHI")]
    recs2 = read_fasta(p2)
    assert recs2 == [("g3", "WWWWWW")]


def test_fasta_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(FastaError):
        discover_fasta_files(tmp_path / "missing")
    with pytest.raises(FastaError):
        discover_fasta_files(tmp_path)  # empty dir

    dup = tmp_path / "dup.faa"
    dup.write_text(">g1\nAAAA\n>g1\nCCCC\n", encoding="utf-8")
    with pytest.raises(FastaError, match="Duplicate gene ID"):
        read_fasta(dup)

    empty_seq = tmp_path / "empty.faa"
    empty_seq.write_text(">g1\n***\n", encoding="utf-8")
    with pytest.raises(FastaError, match="Empty sequence"):
        read_fasta(empty_seq)

    non_ascii = tmp_path / "bad.faa"
    non_ascii.write_text(">g1\nAAAA\u00e9\n", encoding="utf-8")
    with pytest.raises(FastaError, match="Non-ASCII"):
        read_fasta(non_ascii)


def test_load_genomes_rejects_cross_genome_duplicates(tmp_path: Path) -> None:
    p1 = _write_fa(tmp_path / "g1.faa", [("shared_id", "ACDEFG")])
    p2 = _write_fa(tmp_path / "g2.faa", [("shared_id", "HIKLMN")])
    with pytest.raises(FastaError, match="across genomes"):
        load_genomes([p1, p2])

    with pytest.raises(FastaError, match="Duplicate genome name"):
        load_genomes([p1], existing_genome_names=["g1"])


def test_self_bitscore_properties() -> None:
    assert self_bitscore("A") >= 1.0
    assert self_bitscore("WWWWWWWWWW") > self_bitscore("AAAAAAAAAA")
    assert self_bitscore("ACDEFGHIKLMNPQRSTVWY" * 5) > self_bitscore("ACDEFGHIKLMNPQRSTVWY")
    assert self_bitscore("XXXUOO*") >= 1.0


def test_exact_hash_dedup_order_invariant_and_incremental() -> None:
    g0 = [("A|1", "MKTAYIAKQRQISFVK"), ("A|2", "MKTAYIAKQRQISFVK"), ("A|3", "GGGGGGGGGG")]
    g1 = [("B|1", "MKTAYIAKQRQISFVK"), ("B|2", "HHHHHHHHHH")]

    u_fwd, new_fwd = exact_hash_dedup([g0, g1])
    u_rev, new_rev = exact_hash_dedup([list(reversed(g1)), list(reversed(g0))])

    assert set(u_fwd.keys()) == set(u_rev.keys())
    assert new_fwd == new_rev
    sh_shared = hash_sequence("MKTAYIAKQRQISFVK")
    assert u_fwd[sh_shared].members == ["A|1", "A|2", "B|1"]
    assert u_fwd[sh_shared].weight == 3
    assert u_fwd[sh_shared].species == {0, 1}

    # Incremental append: 1 existing sequence + 1 novel sequence
    g2 = [("C|1", "MKTAYIAKQRQISFVK"), ("C|2", "CCCCCCCCCC")]
    u_inc, new_inc = exact_hash_dedup([g2], start_genome_id=2, existing=u_fwd)
    assert new_inc == [hash_sequence("CCCCCCCCCC")]
    assert u_inc[sh_shared].species == {0, 1, 2}
    assert u_inc[sh_shared].weight == 4
