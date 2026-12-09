"""Unified minimal DIAMOND / MMseqs2 aligner backends and BSR edge aggregation."""

from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

from . import DEFAULT_EVALUE

logger = logging.getLogger(__name__)

VALID_ALIGNERS = ("diamond", "mmseqs")
VALID_SENSITIVITIES = ("fast", "sensitive", "remote")

Hit = Tuple[str, str, float]  # (query_id, target_id, bitscore)


class Aligner(Protocol):
    """Minimal aligner protocol returning (query_id, target_id, bitscore) hits."""

    name: str
    sensitivity: str

    def align_pairs(
        self,
        queries: Sequence[Tuple[str, str]],
        targets: Sequence[Tuple[str, str]],
    ) -> List[Hit]:
        ...


def _write_fasta(records: Sequence[Tuple[str, str]], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for seq_id, seq in records:
            fh.write(f">{seq_id}\n{seq}\n")


def _parse_hits_tsv(path: str) -> List[Hit]:
    hits: List[Hit] = []
    if not os.path.exists(path):
        return hits
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            bs = float(parts[2])
            if bs > 0.0:
                hits.append((parts[0], parts[1], bs))
    return hits


def _run_cmd(cmd: Sequence[str], label: str, timeout: Optional[int]) -> None:
    logger.debug("Running %s: %s", label, " ".join(cmd))
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{label} timed out after {timeout}s") from exc
    if res.returncode != 0:
        stderr = (res.stderr or "").strip()
        stdout = (res.stdout or "").strip()
        detail = stderr or stdout or f"exit code {res.returncode}"
        raise RuntimeError(f"{label} failed (exit {res.returncode}): {detail}")


@dataclass(slots=True)
class DiamondAligner:
    """DIAMOND blastp backend with Occam sensitivity presets."""

    sensitivity: str = "sensitive"
    evalue: float = DEFAULT_EVALUE
    threads: int = 0
    max_target_seqs: int = 100_000
    timeout_seconds: Optional[int] = 3600
    name: str = "diamond"

    def __post_init__(self) -> None:
        if self.sensitivity not in VALID_SENSITIVITIES:
            raise ValueError(
                f"Invalid sensitivity '{self.sensitivity}'; expected one of {VALID_SENSITIVITIES}"
            )
        if shutil.which("diamond") is None:
            raise RuntimeError(
                "diamond executable not found on PATH (install via bioconda: diamond)."
            )

    def _sensitivity_args(self) -> List[str]:
        if self.sensitivity == "fast":
            return []  # DIAMOND default mode (never pass invalid '--default')
        if self.sensitivity == "sensitive":
            return ["--more-sensitive"]
        return ["--ultra-sensitive"]  # remote

    def build_search_cmd(self, query_fasta: str, db_path: str, out_tsv: str) -> List[str]:
        cmd = [
            "diamond",
            "blastp",
            "-q", query_fasta,
            "-d", db_path,
            "-o", out_tsv,
            "--outfmt", "6", "qseqid", "sseqid", "bitscore",
            "-e", str(self.evalue),
            "--max-target-seqs", str(self.max_target_seqs),
            "--max-hsps", "1",
            "--quiet",
            *self._sensitivity_args(),
        ]
        if self.threads > 0:
            cmd.extend(["-p", str(self.threads)])
        return cmd

    def align_pairs(
        self,
        queries: Sequence[Tuple[str, str]],
        targets: Sequence[Tuple[str, str]],
    ) -> List[Hit]:
        if not queries or not targets:
            return []
        with tempfile.TemporaryDirectory(prefix="linc_diamond_") as tmp:
            q_fa = os.path.join(tmp, "query.faa")
            t_fa = os.path.join(tmp, "target.faa")
            db = os.path.join(tmp, "target")
            out_tsv = os.path.join(tmp, "hits.tsv")
            _write_fasta(queries, q_fa)
            _write_fasta(targets, t_fa)
            makedb = ["diamond", "makedb", "--in", t_fa, "-d", db, "--quiet"]
            if self.threads > 0:
                makedb.extend(["-p", str(self.threads)])
            _run_cmd(makedb, "diamond makedb", self.timeout_seconds)
            _run_cmd(self.build_search_cmd(q_fa, db, out_tsv), "diamond blastp", self.timeout_seconds)
            return _parse_hits_tsv(out_tsv)


@dataclass(slots=True)
class MMseqsAligner:
    """MMseqs2 easy-search backend with Occam sensitivity presets (including iter=2 profile)."""

    sensitivity: str = "sensitive"
    evalue: float = DEFAULT_EVALUE
    threads: int = 0
    max_seqs: int = 100_000
    timeout_seconds: Optional[int] = 3600
    name: str = "mmseqs"

    def __post_init__(self) -> None:
        if self.sensitivity not in VALID_SENSITIVITIES:
            raise ValueError(
                f"Invalid sensitivity '{self.sensitivity}'; expected one of {VALID_SENSITIVITIES}"
            )
        if shutil.which("mmseqs") is None:
            raise RuntimeError(
                "mmseqs executable not found on PATH (install via bioconda: mmseqs2)."
            )

    def _sensitivity_args(self) -> List[str]:
        if self.sensitivity == "fast":
            return ["-s", "4.5"]
        if self.sensitivity == "sensitive":
            return ["-s", "7.5"]
        return ["-s", "7.5", "--num-iterations", "2"]  # remote profile search

    def build_search_cmd(
        self, query_fasta: str, target_fasta: str, out_tsv: str, work_dir: str
    ) -> List[str]:
        cmd = [
            "mmseqs",
            "easy-search",
            query_fasta,
            target_fasta,
            out_tsv,
            work_dir,
            "--format-output", "query,target,bits",
            "-e", str(self.evalue),
            "--max-seqs", str(self.max_seqs),
            "-v", "1",
            *self._sensitivity_args(),
        ]
        if self.threads > 0:
            cmd.extend(["--threads", str(self.threads)])
        return cmd

    def align_pairs(
        self,
        queries: Sequence[Tuple[str, str]],
        targets: Sequence[Tuple[str, str]],
    ) -> List[Hit]:
        if not queries or not targets:
            return []
        with tempfile.TemporaryDirectory(prefix="linc_mmseqs_") as tmp:
            q_fa = os.path.join(tmp, "query.faa")
            t_fa = os.path.join(tmp, "target.faa")
            out_tsv = os.path.join(tmp, "hits.tsv")
            work = os.path.join(tmp, "work")
            os.makedirs(work, exist_ok=True)
            _write_fasta(queries, q_fa)
            _write_fasta(targets, t_fa)
            _run_cmd(
                self.build_search_cmd(q_fa, t_fa, out_tsv, work),
                "mmseqs easy-search",
                self.timeout_seconds,
            )
            return _parse_hits_tsv(out_tsv)


class MockAligner:
    """In-memory aligner for deterministic unit tests without external binaries."""

    def __init__(
        self,
        scorer: Callable[[str, str], float],
        sensitivity: str = "sensitive",
        min_score: float = 1e-9,
    ) -> None:
        self._scorer = scorer
        self.name = "mock"
        self.sensitivity = sensitivity
        self._min_score = min_score
        self.calls: List[Tuple[int, int]] = []

    def align_pairs(
        self,
        queries: Sequence[Tuple[str, str]],
        targets: Sequence[Tuple[str, str]],
    ) -> List[Hit]:
        self.calls.append((len(queries), len(targets)))
        hits: List[Hit] = []
        for qid, qseq in queries:
            for tid, tseq in targets:
                score = self._scorer(qseq, tseq)
                if score > self._min_score:
                    hits.append((qid, tid, float(score)))
        return hits


def create_aligner(
    backend: str,
    sensitivity: str = "sensitive",
    threads: int = 0,
    evalue: float = DEFAULT_EVALUE,
    timeout_seconds: Optional[int] = 3600,
) -> Aligner:
    """Instantiate a real aligner backend ('diamond' or 'mmseqs')."""
    if backend == "diamond":
        return DiamondAligner(
            sensitivity=sensitivity,
            evalue=evalue,
            threads=threads,
            timeout_seconds=timeout_seconds,
        )
    if backend == "mmseqs":
        return MMseqsAligner(
            sensitivity=sensitivity,
            evalue=evalue,
            threads=threads,
            timeout_seconds=timeout_seconds,
        )
    raise ValueError(f"Unknown aligner '{backend}'; expected one of {VALID_ALIGNERS}")


def hits_to_undirected_bsr(
    hits: Iterable[Hit],
    hash_to_idx: Dict[str, int],
    self_bs: Sequence[float],
    existing_edges: Dict[Tuple[int, int], float] | None = None,
) -> Dict[Tuple[int, int], float]:
    """
    Aggregate directed (query, target, bitscore) hits into canonical undirected
    (u, v) -> BSR edges where u < v and BSR = min(1.0, max_bs / sqrt(BS_self(u) * BS_self(v))).
    """
    best_bsr: Dict[Tuple[int, int], float] = {} if existing_edges is None else existing_edges
    for qid, tid, bs in hits:
        if bs <= 0.0:
            continue
        u = hash_to_idx.get(qid)
        v = hash_to_idx.get(tid)
        if u is None or v is None or u == v:
            continue
        if u > v:
            u, v = v, u
        denom = math.sqrt(self_bs[u] * self_bs[v])
        bsr = bs / denom
        if bsr > 1.0:
            bsr = 1.0
        key = (u, v)
        if bsr > best_bsr.get(key, 0.0):
            best_bsr[key] = bsr
    return best_bsr
