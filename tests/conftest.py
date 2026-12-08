"""Shared test helpers for LINC test suite."""

from pathlib import Path
from typing import Iterable, Tuple, Union


def write_fasta(path: Union[str, Path], records: Iterable[Tuple[str, str]]) -> None:
    """Write `(header, sequence)` tuples to a FASTA file."""
    with open(path, "w", encoding="utf-8") as fh:
        for header, sequence in records:
            fh.write(f">{header}\n{sequence}\n")
