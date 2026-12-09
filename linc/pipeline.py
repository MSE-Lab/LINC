"""End-to-end Occam UPGMA pipeline: full run, CC-cached lossless append, and sub-second recut."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import DEFAULT_EVALUE, DEFAULT_MIN_SIM, DEFAULT_RESOLUTION, DEFAULT_RMIN_CUTOFF
from .aligner import (
    VALID_ALIGNERS,
    VALID_SENSITIVITIES,
    Aligner,
    create_aligner,
    hits_to_undirected_bsr,
)
from .fasta import UniqueSequence, discover_fasta_files, exact_hash_dedup, load_genomes
from .graph import build_similarity_graph
from .state import SCHEMA_VERSION, SavedMeta, StateError, StateStore, acquire_output_lock, atomic_write_text
from .upgma import CCCache, ClusterStats, MergeRecord, cluster_graph, cut_merges_to_families

logger = logging.getLogger("linc")


@dataclass(slots=True)
class RunConfig:
    """Minimal orthogonal configuration for the Occam UPGMA pipeline."""

    aligner: str = "diamond"
    sensitivity: str = "sensitive"
    resolution: float = DEFAULT_RESOLUTION
    threads: int = 0
    evalue: float = DEFAULT_EVALUE
    rmin_cutoff: float = DEFAULT_RMIN_CUTOFF
    min_sim: float = DEFAULT_MIN_SIM
    timeout_seconds: Optional[int] = 3600

    def validate(self) -> None:
        if self.aligner not in VALID_ALIGNERS:
            raise ValueError(f"Invalid aligner '{self.aligner}'; expected one of {VALID_ALIGNERS}")
        if self.sensitivity not in VALID_SENSITIVITIES:
            raise ValueError(
                f"Invalid sensitivity '{self.sensitivity}'; expected one of {VALID_SENSITIVITIES}"
            )
        if not (0.0 <= self.resolution <= 1.0):
            raise ValueError(f"resolution must be within [0.0, 1.0], got {self.resolution}")
        if not (0.0 < self.rmin_cutoff <= 1.0):
            raise ValueError(f"rmin_cutoff must be within (0.0, 1.0], got {self.rmin_cutoff}")
        if not (0.0 <= self.min_sim <= 1.0):
            raise ValueError(f"min_sim must be within [0.0, 1.0], got {self.min_sim}")
        if self.threads < 0:
            raise ValueError(f"threads must be >= 0, got {self.threads}")


@dataclass(slots=True)
class PipelineSummary:
    """Structured summary returned by run / append / recut and saved to run_summary.json."""

    mode: str
    aligner: str
    sensitivity: str
    resolution: float
    n_genomes: int
    n_genes: int
    n_unique: int
    n_new_unique: int
    n_bsr_edges: int
    n_graph_edges: int
    n_families: int
    n_multi_families: int
    n_singletons: int
    n_components: int
    n_reused_components: int
    n_reused_nodes: int
    n_multi_nodes: int
    timings_sec: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "aligner": self.aligner,
            "sensitivity": self.sensitivity,
            "resolution": self.resolution,
            "n_genomes": self.n_genomes,
            "n_genes": self.n_genes,
            "n_unique": self.n_unique,
            "n_new_unique": self.n_new_unique,
            "n_bsr_edges": self.n_bsr_edges,
            "n_graph_edges": self.n_graph_edges,
            "n_families": self.n_families,
            "n_multi_families": self.n_multi_families,
            "n_singletons": self.n_singletons,
            "n_components": self.n_components,
            "n_reused_components": self.n_reused_components,
            "n_reused_nodes": self.n_reused_nodes,
            "n_multi_nodes": self.n_multi_nodes,
            "timings_sec": self.timings_sec,
        }


def format_orthogroups(families: Sequence[Sequence[str]]) -> str:
    """Format families in standard OrthoFinder `Orthogroups.txt` format."""
    lines = [f"OG{idx:07d}: {' '.join(genes)}" for idx, genes in enumerate(families)]
    return "\n".join(lines) + ("\n" if lines else "")


def _write_outputs(
    output_dir: Path,
    families: Sequence[Sequence[str]],
    summary: PipelineSummary,
) -> None:
    atomic_write_text(output_dir / "Orthogroups.txt", format_orthogroups(families))
    atomic_write_text(
        output_dir / "run_summary.json",
        json.dumps(summary.to_dict(), indent=2) + "\n",
    )


def _summarize_families(families: Sequence[Sequence[str]]) -> Tuple[int, int, int]:
    n_total = len(families)
    n_multi = sum(1 for fam in families if len(fam) >= 2)
    return n_total, n_multi, n_total - n_multi


def _graph_and_cluster(
    unique_seqs: Sequence[UniqueSequence],
    bsr_edges: Dict[Tuple[int, int], float],
    rmin_cutoff: float,
    min_sim: float,
    prev_cc_cache: Optional[CCCache],
) -> Tuple[int, List[MergeRecord], CCCache, ClusterStats, float, float]:
    n = len(unique_seqs)
    node_species = [frozenset(u.species) for u in unique_seqs]
    seq_hashes = [u.seq_hash for u in unique_seqs]
    node_weights = [u.weight for u in unique_seqs]

    t_g = time.perf_counter()
    raw_triples = [(u, v, w) for (u, v), w in bsr_edges.items()]
    sim_edges = build_similarity_graph(n, node_species, raw_triples, rmin_cutoff=rmin_cutoff)
    graph_s = round(time.perf_counter() - t_g, 3)

    t_u = time.perf_counter()
    merges, cc_cache, stats = cluster_graph(
        seq_hashes=seq_hashes,
        node_weights=node_weights,
        edges=sim_edges,
        prev_cc_cache=prev_cc_cache,
        min_sim=min_sim,
    )
    upgma_s = round(time.perf_counter() - t_u, 3)
    return len(sim_edges), merges, cc_cache, stats, graph_s, upgma_s


def run_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    config: Optional[RunConfig] = None,
    aligner: Optional[Aligner] = None,
    force: bool = False,
) -> PipelineSummary:
    """Execute a full lossless Exact-Hash -> Align -> M3c Graph -> NNC-UPGMA run."""
    cfg = config or RunConfig()
    if aligner is None:
        cfg.validate()
    else:
        if not (0.0 <= cfg.resolution <= 1.0):
            raise ValueError(f"resolution must be within [0.0, 1.0], got {cfg.resolution}")
    effective_min_sim = min(cfg.min_sim, cfg.resolution)

    out_dir = Path(output_dir)
    store = StateStore(out_dir)

    with acquire_output_lock(out_dir):
        if store.exists() and not force:
            raise StateError(
                f"Existing state found in {out_dir}. Pass `-a <extra_dir>` to append genomes, "
                f"`linc recut -o {out_dir}` to re-cut families, or `--force` to overwrite."
            )

        t_total = time.perf_counter()
        timings: Dict[str, float] = {}

        t0 = time.perf_counter()
        paths = discover_fasta_files(input_path)
        genome_names, genome_records = load_genomes(paths)
        unique_map, new_hashes = exact_hash_dedup(genome_records, start_genome_id=0)
        unique_seqs = [unique_map[sh] for sh in sorted(unique_map.keys())]
        timings["load_dedup"] = round(time.perf_counter() - t0, 3)

        n_genes = sum(u.weight for u in unique_seqs)
        logger.info(
            "Loaded %d genomes (%d genes -> %d lossless unique sequences)",
            len(genome_names),
            n_genes,
            len(unique_seqs),
        )

        active_aligner = aligner or create_aligner(
            backend=cfg.aligner,
            sensitivity=cfg.sensitivity,
            threads=cfg.threads,
            evalue=cfg.evalue,
            timeout_seconds=cfg.timeout_seconds,
        )

        t0 = time.perf_counter()
        seq_pairs = [(u.seq_hash, u.sequence) for u in unique_seqs]
        hits = active_aligner.align_pairs(seq_pairs, seq_pairs)
        hash_to_idx = {u.seq_hash: i for i, u in enumerate(unique_seqs)}
        self_bs = [u.self_bs for u in unique_seqs]
        bsr_edges = hits_to_undirected_bsr(hits, hash_to_idx, self_bs)
        timings["align"] = round(time.perf_counter() - t0, 3)

        n_graph_edges, merges, cc_cache, stats, graph_s, upgma_s = _graph_and_cluster(
            unique_seqs=unique_seqs,
            bsr_edges=bsr_edges,
            rmin_cutoff=cfg.rmin_cutoff,
            min_sim=effective_min_sim,
            prev_cc_cache=None,
        )
        timings["graph"] = graph_s
        timings["upgma"] = upgma_s

        t0 = time.perf_counter()
        unique_members = [u.members for u in unique_seqs]
        families = cut_merges_to_families(merges, unique_members, cfg.resolution)
        timings["cut"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        meta = SavedMeta(
            schema_version=SCHEMA_VERSION,
            aligner=active_aligner.name,
            sensitivity=active_aligner.sensitivity,
            evalue=cfg.evalue,
            rmin_cutoff=cfg.rmin_cutoff,
            min_sim=effective_min_sim,
            resolution=cfg.resolution,
            genomes=genome_names,
            n_genes=n_genes,
            n_unique=len(unique_seqs),
            n_bsr_edges=len(bsr_edges),
            n_merges=len(merges),
        )
        store.save_full(meta, unique_seqs, bsr_edges, merges, cc_cache)
        n_fam, n_multi, n_single = _summarize_families(families)
        timings["save"] = round(time.perf_counter() - t0, 3)
        timings["total"] = round(time.perf_counter() - t_total, 3)

        summary = PipelineSummary(
            mode="run",
            aligner=active_aligner.name,
            sensitivity=active_aligner.sensitivity,
            resolution=cfg.resolution,
            n_genomes=len(genome_names),
            n_genes=n_genes,
            n_unique=len(unique_seqs),
            n_new_unique=len(new_hashes),
            n_bsr_edges=len(bsr_edges),
            n_graph_edges=n_graph_edges,
            n_families=n_fam,
            n_multi_families=n_multi,
            n_singletons=n_single,
            n_components=stats.n_components,
            n_reused_components=0,
            n_reused_nodes=0,
            n_multi_nodes=stats.n_multi_nodes,
            timings_sec=timings,
        )
        _write_outputs(out_dir, families, summary)
        return summary


def append_pipeline(
    extra_input_path: str | Path,
    output_dir: str | Path,
    aligner_name: Optional[str] = None,
    sensitivity: Optional[str] = None,
    resolution: Optional[float] = None,
    threads: int = 0,
    timeout_seconds: Optional[int] = 3600,
    aligner: Optional[Aligner] = None,
) -> PipelineSummary:
    """
    Lossless incremental `--append`:
      1. Exact-Hash merges new genomes; already-seen unique sequences require ZERO alignment.
      2. Only novel unique sequences run bidirectional alignment (new->all, old->new).
      3. Zero-clock M3c graph preserves untouched CCs bit-for-bit -> CC-cached NNC reuse.
    """
    out_dir = Path(output_dir)
    store = StateStore(out_dir)

    with acquire_output_lock(out_dir):
        t_total = time.perf_counter()
        timings: Dict[str, float] = {}

        t0 = time.perf_counter()
        meta = store.load_meta()

        # Semantic consistency guard: never silently mix aligner backends or sensitivities
        if aligner is not None:
            if aligner.name != meta.aligner or aligner.sensitivity != meta.sensitivity:
                raise StateError(
                    f"Aligner mismatch on --append: existing state used "
                    f"({meta.aligner}, {meta.sensitivity}), got ({aligner.name}, {aligner.sensitivity})."
                )
            active_aligner = aligner
        else:
            if aligner_name is not None and aligner_name != meta.aligner:
                raise StateError(
                    f"Aligner mismatch on --append: existing state used '{meta.aligner}', "
                    f"got '{aligner_name}'."
                )
            if sensitivity is not None and sensitivity != meta.sensitivity:
                raise StateError(
                    f"Sensitivity mismatch on --append: existing state used '{meta.sensitivity}', "
                    f"got '{sensitivity}'."
                )
            active_aligner = create_aligner(
                backend=meta.aligner,
                sensitivity=meta.sensitivity,
                threads=threads,
                evalue=meta.evalue,
                timeout_seconds=timeout_seconds,
            )

        res = meta.resolution if resolution is None else resolution
        if not (0.0 <= res <= 1.0):
            raise ValueError(f"resolution must be within [0.0, 1.0], got {res}")
        effective_min_sim = min(meta.min_sim, res)

        old_unique = store.load_sequences()
        old_bsr = store.load_bsr_edges()
        prev_cc_cache = store.load_cc_cache() if effective_min_sim == meta.min_sim else None
        timings["load_state"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        existing_gene_ids: Set[str] = {gid for u in old_unique for gid in u.members}
        extra_paths = discover_fasta_files(extra_input_path)
        new_genome_names, new_records = load_genomes(
            extra_paths,
            existing_genome_names=meta.genomes,
            existing_gene_ids=existing_gene_ids,
        )
        old_hashes = [u.seq_hash for u in old_unique]
        unique_map = {u.seq_hash: u for u in old_unique}
        unique_map, new_hashes = exact_hash_dedup(
            new_records,
            start_genome_id=len(meta.genomes),
            existing=unique_map,
        )
        unique_seqs = [unique_map[sh] for sh in sorted(unique_map.keys())]
        hash_to_idx = {u.seq_hash: i for i, u in enumerate(unique_seqs)}

        # Remap historical BSR edges to new canonical sorted indices
        old_to_new = [hash_to_idx[sh] for sh in old_hashes]
        bsr_edges: Dict[Tuple[int, int], float] = {}
        for (ou, ov), w in old_bsr.items():
            nu, nv = old_to_new[ou], old_to_new[ov]
            if nu > nv:
                nu, nv = nv, nu
            bsr_edges[(nu, nv)] = w
        timings["load_dedup"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        if new_hashes:
            new_set = set(new_hashes)
            new_pairs = [(sh, unique_map[sh].sequence) for sh in new_hashes]
            all_pairs = [(u.seq_hash, u.sequence) for u in unique_seqs]
            old_pairs = [
                (u.seq_hash, u.sequence) for u in unique_seqs if u.seq_hash not in new_set
            ]
            # Bidirectional incremental alignment: (new -> all) U (old -> new)
            new_hits = active_aligner.align_pairs(new_pairs, all_pairs)
            if old_pairs:
                new_hits.extend(active_aligner.align_pairs(old_pairs, new_pairs))
            self_bs = [u.self_bs for u in unique_seqs]
            hits_to_undirected_bsr(new_hits, hash_to_idx, self_bs, existing_edges=bsr_edges)
        timings["align"] = round(time.perf_counter() - t0, 3)

        n_graph_edges, merges, cc_cache, stats, graph_s, upgma_s = _graph_and_cluster(
            unique_seqs=unique_seqs,
            bsr_edges=bsr_edges,
            rmin_cutoff=meta.rmin_cutoff,
            min_sim=effective_min_sim,
            prev_cc_cache=prev_cc_cache,
        )
        timings["graph"] = graph_s
        timings["upgma"] = upgma_s

        t0 = time.perf_counter()
        unique_members = [u.members for u in unique_seqs]
        families = cut_merges_to_families(merges, unique_members, res)
        timings["cut"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        all_genomes = list(meta.genomes) + new_genome_names
        n_genes = sum(u.weight for u in unique_seqs)
        new_meta = SavedMeta(
            schema_version=SCHEMA_VERSION,
            aligner=active_aligner.name,
            sensitivity=active_aligner.sensitivity,
            evalue=meta.evalue,
            rmin_cutoff=meta.rmin_cutoff,
            min_sim=effective_min_sim,
            resolution=res,
            genomes=all_genomes,
            n_genes=n_genes,
            n_unique=len(unique_seqs),
            n_bsr_edges=len(bsr_edges),
            n_merges=len(merges),
        )
        store.save_full(new_meta, unique_seqs, bsr_edges, merges, cc_cache)
        n_fam, n_multi, n_single = _summarize_families(families)
        timings["save"] = round(time.perf_counter() - t0, 3)
        timings["total"] = round(time.perf_counter() - t_total, 3)

        summary = PipelineSummary(
            mode="append",
            aligner=active_aligner.name,
            sensitivity=active_aligner.sensitivity,
            resolution=res,
            n_genomes=len(all_genomes),
            n_genes=n_genes,
            n_unique=len(unique_seqs),
            n_new_unique=len(new_hashes),
            n_bsr_edges=len(bsr_edges),
            n_graph_edges=n_graph_edges,
            n_families=n_fam,
            n_multi_families=n_multi,
            n_singletons=n_single,
            n_components=stats.n_components,
            n_reused_components=stats.n_reused_components,
            n_reused_nodes=stats.n_reused_nodes,
            n_multi_nodes=stats.n_multi_nodes,
            timings_sec=timings,
        )
        _write_outputs(out_dir, families, summary)
        return summary


def recut_pipeline(output_dir: str | Path, resolution: float) -> PipelineSummary:
    """Re-cut saved NNC-UPGMA merge tree at a new resolution without re-aligning or re-clustering."""
    if not (0.0 <= resolution <= 1.0):
        raise ValueError(f"resolution must be within [0.0, 1.0], got {resolution}")

    out_dir = Path(output_dir)
    store = StateStore(out_dir)

    with acquire_output_lock(out_dir):
        t_total = time.perf_counter()
        meta = store.load_meta()
        if resolution < meta.min_sim:
            raise ValueError(
                f"Requested resolution {resolution} is below the saved tree floor "
                f"min_sim={meta.min_sim}; re-run with a lower --resolution."
            )

        t0 = time.perf_counter()
        unique_seqs = store.load_sequences()
        merges = store.load_merges()
        load_s = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        unique_members = [u.members for u in unique_seqs]
        families = cut_merges_to_families(merges, unique_members, resolution)
        cut_s = round(time.perf_counter() - t0, 3)

        meta.resolution = resolution
        store.save_meta(meta)

        n_fam, n_multi, n_single = _summarize_families(families)
        summary = PipelineSummary(
            mode="recut",
            aligner=meta.aligner,
            sensitivity=meta.sensitivity,
            resolution=resolution,
            n_genomes=len(meta.genomes),
            n_genes=meta.n_genes,
            n_unique=meta.n_unique,
            n_new_unique=0,
            n_bsr_edges=meta.n_bsr_edges,
            n_graph_edges=0,
            n_families=n_fam,
            n_multi_families=n_multi,
            n_singletons=n_single,
            n_components=0,
            n_reused_components=0,
            n_reused_nodes=0,
            n_multi_nodes=0,
            timings_sec={
                "load_tree": load_s,
                "cut": cut_s,
                "total": round(time.perf_counter() - t_total, 3),
            },
        )
        _write_outputs(out_dir, families, summary)
        return summary
