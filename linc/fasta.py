"""FASTA loading, BLOSUM62 self-bitscore, and 100% lossless Exact-Hash deduplication."""

from __future__ import annotations

import gzip
import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

FASTA_SUFFIXES = (".fa", ".faa", ".fasta", ".pep")

# Standard NCBI BLOSUM62 diagonal scores & ungapped Karlin-Altschul constants
BLOSUM62_DIAG: Dict[str, int] = {
    "A": 4, "R": 5, "N": 6, "D": 6, "C": 9, "Q": 5, "E": 5, "G": 6,
    "H": 8, "I": 4, "L": 4, "K": 5, "M": 5, "F": 6, "P": 7, "S": 4,
    "T": 5, "W": 11, "Y": 7, "V": 4, "B": 4, "Z": 4, "J": 4, "X": -1,
    "U": 9, "O": 5,
}
_KA_LAMBDA = 0.3176
_KA_LN_K = math.log(0.134)
_LN2 = math.log(2.0)


class FastaError(ValueError):
    """Raised when input FASTA discovery or parsing fails."""


@dataclass(slots=True)
class UniqueSequence:
    """One exact unique protein sequence across one or more genomes."""

    seq_hash: str
    sequence: str
    self_bs: float
    members: List[str] = field(default_factory=list)
    species: Set[int] = field(default_factory=set)

    @property
    def weight(self) -> int:
        return len(self.members)


def self_bitscore(seq: str) -> float:
    """Compute ungapped BLOSUM62 self-alignment bitscore for a protein sequence."""
    raw = 0
    diag = BLOSUM62_DIAG
    for ch in seq:
        raw += diag.get(ch, 4)
    bs = (_KA_LAMBDA * raw - _KA_LN_K) / _LN2
    return bs if bs > 1.0 else 1.0


def hash_sequence(seq: str) -> str:
    """Return a deterministic 96-bit BLAKE2b hex digest for an uppercase protein sequence."""
    return hashlib.blake2b(seq.encode("ascii"), digest_size=12).hexdigest()


def genome_name_from_path(path: Path) -> str:
    """Extract a clean genome name by stripping optional .gz and FASTA suffix."""
    name = path.name
    lower = name.lower()
    if lower.endswith(".gz"):
        name = name[:-3]
        lower = name.lower()
    for suffix in FASTA_SUFFIXES:
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _is_fasta_file(path: Path) -> bool:
    if not path.is_file():
        return False
    lower = path.name.lower()
    if lower.endswith(".gz"):
        lower = lower[:-3]
    return any(lower.endswith(suffix) for suffix in FASTA_SUFFIXES)


def discover_fasta_files(input_path: str | Path) -> List[Path]:
    """Discover protein FASTA files in a directory (or accept a single file), sorted by name."""
    p = Path(input_path)
    if not p.exists():
        raise FastaError(f"Input path does not exist: {p}")
    if p.is_file():
        if not _is_fasta_file(p):
            raise FastaError(f"Unsupported FASTA file extension: {p}")
        return [p]
    files = sorted((child for child in p.iterdir() if _is_fasta_file(child)), key=lambda x: x.name)
    if not files:
        raise FastaError(
            f"No FASTA files ({', '.join(FASTA_SUFFIXES)}) found in directory: {p}"
        )
    return files


def read_fasta(path: Path) -> List[Tuple[str, str]]:
    """Read (gene_id, cleaned_uppercase_sequence) records from a plain or gzipped FASTA."""
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    records: List[Tuple[str, str]] = []
    seen_ids: Set[str] = set()
    cur_id: str | None = None
    chunks: List[str] = []

    def _flush() -> None:
        if cur_id is None:
            return
        seq = "".join(chunks).upper().rstrip("*")
        if not seq:
            raise FastaError(f"Empty sequence for '{cur_id}' in {path}")
        if not seq.isascii():
            raise FastaError(f"Non-ASCII sequence characters for '{cur_id}' in {path}")
        records.append((cur_id, seq))

    with opener(path, "rt", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                _flush()
                header = line[1:].strip()
                if not header:
                    raise FastaError(f"Empty FASTA header in {path}")
                gene_id = header.split()[0]
                if gene_id in seen_ids:
                    raise FastaError(f"Duplicate gene ID '{gene_id}' in {path}")
                seen_ids.add(gene_id)
                cur_id = gene_id
                chunks = []
            else:
                if cur_id is None:
                    raise FastaError(f"Sequence data before first '>' header in {path}")
                chunks.append("".join(line.split()))
        _flush()

    if not records:
        raise FastaError(f"No sequences found in FASTA file: {path}")
    return records


def load_genomes(
    paths: Sequence[Path],
    existing_genome_names: Iterable[str] = (),
    existing_gene_ids: Set[str] | None = None,
) -> Tuple[List[str], List[List[Tuple[str, str]]]]:
    """Load multiple genome FASTAs while enforcing unique genome and gene IDs."""
    seen_genomes: Set[str] = set(existing_genome_names)
    seen_genes: Set[str] = set(existing_gene_ids) if existing_gene_ids is not None else set()
    genome_names: List[str] = []
    genome_records: List[List[Tuple[str, str]]] = []

    for path in paths:
        gname = genome_name_from_path(path)
        if gname in seen_genomes:
            raise FastaError(f"Duplicate genome name '{gname}' (file: {path})")
        records = read_fasta(path)
        for gene_id, _ in records:
            if gene_id in seen_genes:
                raise FastaError(f"Duplicate gene ID '{gene_id}' across genomes (file: {path})")
            seen_genes.add(gene_id)
        seen_genomes.add(gname)
        genome_names.append(gname)
        genome_records.append(records)

    return genome_names, genome_records


def exact_hash_dedup(
    genome_records: Sequence[Sequence[Tuple[str, str]]],
    start_genome_id: int = 0,
    existing: Dict[str, UniqueSequence] | None = None,
) -> Tuple[Dict[str, UniqueSequence], List[str]]:
    """
    100% lossless exact-sequence deduplication (order-invariant).

    Merges new genome records into `existing` (if provided) and returns:
      - updated mapping `seq_hash -> UniqueSequence`
      - list of newly created `seq_hash` keys (sorted) that require alignment
    """
    unique_map: Dict[str, UniqueSequence] = {} if existing is None else existing
    new_hashes: Set[str] = set()

    for offset, records in enumerate(genome_records):
        sp_id = start_genome_id + offset
        for gene_id, seq in records:
            sh = hash_sequence(seq)
            entry = unique_map.get(sh)
            if entry is None:
                unique_map[sh] = UniqueSequence(
                    seq_hash=sh,
                    sequence=seq,
                    self_bs=self_bitscore(seq),
                    members=[gene_id],
                    species={sp_id},
                )
                new_hashes.add(sh)
            else:
                if entry.sequence != seq:
                    raise RuntimeError(f"Hash collision detected for {sh}")
                entry.members.append(gene_id)
                entry.species.add(sp_id)

    for entry in unique_map.values():
        entry.members.sort()

    return unique_map, sorted(new_hashes)
