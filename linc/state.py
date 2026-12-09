"""Compact binary persistence (array/zlib), atomic file replacement, and directory locking."""

from __future__ import annotations

import array
import contextlib
import json
import os
import pickle
import struct
import sys
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

from .fasta import UniqueSequence
from .upgma import CCCache, MergeRecord

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

SCHEMA_VERSION = 1
_BSR_MAGIC = b"LBS1"
_TREE_MAGIC = b"LTR1"
_ZLIB_LEVEL = 1


class StateError(RuntimeError):
    """Raised when persisted state is missing, locked, corrupt, or incompatible."""


@dataclass(slots=True)
class SavedMeta:
    """Human-readable metadata persisted in state/meta.json."""

    schema_version: int
    aligner: str
    sensitivity: str
    evalue: float
    rmin_cutoff: float
    min_sim: float
    resolution: float
    genomes: List[str]
    n_genes: int
    n_unique: int
    n_bsr_edges: int
    n_merges: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "aligner": self.aligner,
            "sensitivity": self.sensitivity,
            "evalue": self.evalue,
            "rmin_cutoff": self.rmin_cutoff,
            "min_sim": self.min_sim,
            "resolution": self.resolution,
            "genomes": self.genomes,
            "n_genes": self.n_genes,
            "n_unique": self.n_unique,
            "n_bsr_edges": self.n_bsr_edges,
            "n_merges": self.n_merges,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SavedMeta":
        ver = data.get("schema_version")
        if ver != SCHEMA_VERSION:
            raise StateError(
                f"Incompatible state schema version {ver!r}; expected {SCHEMA_VERSION}."
            )
        try:
            return cls(
                schema_version=int(ver),
                aligner=str(data["aligner"]),
                sensitivity=str(data["sensitivity"]),
                evalue=float(data["evalue"]),
                rmin_cutoff=float(data["rmin_cutoff"]),
                min_sim=float(data["min_sim"]),
                resolution=float(data["resolution"]),
                genomes=[str(g) for g in data["genomes"]],
                n_genes=int(data["n_genes"]),
                n_unique=int(data["n_unique"]),
                n_bsr_edges=int(data["n_bsr_edges"]),
                n_merges=int(data["n_merges"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise StateError(f"Corrupt state metadata: {exc}") from exc


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Atomically write raw bytes to `path` via same-directory temp file + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to `path`."""
    atomic_write_bytes(path, text.encode("utf-8"))


@contextlib.contextmanager
def acquire_output_lock(output_dir: Path) -> Iterator[None]:
    """Acquire an exclusive non-blocking advisory lock inside `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / ".linc.lock"
    with open(lock_path, "a+", encoding="utf-8") as fh:
        if fcntl is not None:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise StateError(
                    f"Output directory is locked by another running LINC process: {output_dir}"
                ) from exc
        try:
            yield
        finally:
            if fcntl is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _pack_triples(magic: bytes, triples: Sequence[Tuple[int, int, float]]) -> bytes:
    """Pack (uint32, uint32, float64) triples into compact zlib-compressed little-endian bytes."""
    n = len(triples)
    u_arr = array.array("I", (t[0] for t in triples))
    v_arr = array.array("I", (t[1] for t in triples))
    w_arr = array.array("d", (t[2] for t in triples))
    if sys.byteorder != "little":  # pragma: no cover
        u_arr.byteswap()
        v_arr.byteswap()
        w_arr.byteswap()
    raw = u_arr.tobytes() + v_arr.tobytes() + w_arr.tobytes()
    return magic + struct.pack("<I", n) + zlib.compress(raw, level=_ZLIB_LEVEL)


def _unpack_triples(magic: bytes, blob: bytes) -> Tuple[array.array, array.array, array.array]:
    """Unpack compact binary (uint32, uint32, float64) arrays."""
    if len(blob) < 8 or blob[:4] != magic:
        raise StateError("Corrupt or unrecognized binary state file header.")
    (n,) = struct.unpack("<I", blob[4:8])
    raw = zlib.decompress(blob[8:])
    expected = n * 16
    if len(raw) != expected:
        raise StateError(f"Corrupt binary payload length: got {len(raw)}, expected {expected}.")
    u_arr = array.array("I")
    v_arr = array.array("I")
    w_arr = array.array("d")
    u_arr.frombytes(raw[0 : 4 * n])
    v_arr.frombytes(raw[4 * n : 8 * n])
    w_arr.frombytes(raw[8 * n : 16 * n])
    if sys.byteorder != "little":  # pragma: no cover
        u_arr.byteswap()
        v_arr.byteswap()
        w_arr.byteswap()
    return u_arr, v_arr, w_arr


class StateStore:
    """Compact on-disk state under `<output_dir>/state/`."""

    def __init__(self, output_dir: Path) -> None:
        self.state_dir = output_dir / "state"
        self.meta_path = self.state_dir / "meta.json"
        self.seqs_path = self.state_dir / "sequences.bin.zlib"
        self.bsr_path = self.state_dir / "bsr_edges.bin"
        self.tree_path = self.state_dir / "tree.bin"
        self.cc_cache_path = self.state_dir / "cc_cache.bin.zlib"

    def exists(self) -> bool:
        return self.meta_path.is_file()

    def load_meta(self) -> SavedMeta:
        if not self.meta_path.is_file():
            raise StateError(
                f"No existing LINC state found at {self.state_dir}; run `linc run -i ... -o ...` first."
            )
        try:
            data = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StateError(f"Failed to read state metadata {self.meta_path}: {exc}") from exc
        return SavedMeta.from_dict(data)

    def save_meta(self, meta: SavedMeta) -> None:
        atomic_write_text(self.meta_path, json.dumps(meta.to_dict(), indent=2) + "\n")

    def save_full(
        self,
        meta: SavedMeta,
        unique_seqs: Sequence[UniqueSequence],
        bsr_edges: Dict[Tuple[int, int], float],
        merges: Sequence[MergeRecord],
        cc_cache: CCCache,
    ) -> None:
        """Persist all state files atomically, writing meta.json last as commit marker."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        seq_blob = zlib.compress(
            pickle.dumps(list(unique_seqs), protocol=pickle.HIGHEST_PROTOCOL),
            level=_ZLIB_LEVEL,
        )
        atomic_write_bytes(self.seqs_path, seq_blob)

        bsr_triples = [(u, v, w) for (u, v), w in bsr_edges.items()]
        atomic_write_bytes(self.bsr_path, _pack_triples(_BSR_MAGIC, bsr_triples))

        tree_triples = [(u, v, sim) for sim, u, v in merges]
        atomic_write_bytes(self.tree_path, _pack_triples(_TREE_MAGIC, tree_triples))

        cache_blob = zlib.compress(
            pickle.dumps(cc_cache, protocol=pickle.HIGHEST_PROTOCOL),
            level=_ZLIB_LEVEL,
        )
        atomic_write_bytes(self.cc_cache_path, cache_blob)

        # Commit marker written last
        self.save_meta(meta)

    def load_sequences(self) -> List[UniqueSequence]:
        try:
            raw = zlib.decompress(self.seqs_path.read_bytes())
            seqs = pickle.loads(raw)
        except Exception as exc:
            raise StateError(f"Failed to load sequences state {self.seqs_path}: {exc}") from exc
        if not isinstance(seqs, list):
            raise StateError("Corrupt sequences state: expected a list.")
        return seqs

    def load_bsr_edges(self) -> Dict[Tuple[int, int], float]:
        try:
            u_arr, v_arr, w_arr = _unpack_triples(_BSR_MAGIC, self.bsr_path.read_bytes())
        except StateError:
            raise
        except Exception as exc:
            raise StateError(f"Failed to load BSR edges {self.bsr_path}: {exc}") from exc
        return {(u, v): w for u, v, w in zip(u_arr, v_arr, w_arr)}

    def load_merges(self) -> List[MergeRecord]:
        try:
            u_arr, v_arr, s_arr = _unpack_triples(_TREE_MAGIC, self.tree_path.read_bytes())
        except StateError:
            raise
        except Exception as exc:
            raise StateError(f"Failed to load merge tree {self.tree_path}: {exc}") from exc
        return [(s, u, v) for u, v, s in zip(u_arr, v_arr, s_arr)]

    def load_cc_cache(self) -> CCCache:
        if not self.cc_cache_path.is_file():
            return {}
        try:
            raw = zlib.decompress(self.cc_cache_path.read_bytes())
            cache = pickle.loads(raw)
        except Exception as exc:
            raise StateError(f"Failed to load CC cache {self.cc_cache_path}: {exc}") from exc
        if not isinstance(cache, dict):
            raise StateError("Corrupt CC cache state: expected a dict.")
        return cache
