# LINC (`UPGMA` branch)

[![CI](https://github.com/MSE-Lab/LINC/actions/workflows/ci.yml/badge.svg)](https://github.com/MSE-Lab/LINC/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

**LINC (`UPGMA`)** is a minimal, lossless incremental protein family clustering framework built around Occam's Razor: **zero `mcl` dependency, zero molecular-clock heuristics, zero lossy pre-clustering, and a single user-facing granularity knob (`--resolution`)**.

---

## Method Overview (4 Steps)

1. **100% Lossless Exact-Hash Deduplication (`linc/fasta.py`)**
   Identical protein sequences across genomes are collapsed losslessly into canonical `BLAKE2b` unique-sequence nodes carrying their exact species set $S_u$, gene multiplicity $m_u$, and ungapped BLOSUM62 self-bitscore $\mathrm{BS}_{\mathrm{self}}(u)$.
2. **Pluggable Alignment & BSR (`linc/aligner.py`)**
   Supports **DIAMOND** and **MMseqs2** with three sensitivity presets (`fast`, `sensitive`, `remote`, using `-e 1e-5` and no `pident`/`coverage` hard cliff). Directed hits are symmetrized into undirected Bitscore Self-Ratios:
   $$\mathrm{BSR}(u, v) = \min\!\left(1,\; \frac{\max(\mathrm{bs}(u\to v),\, \mathrm{bs}(v\to u))}{\sqrt{\mathrm{BS}_{\mathrm{self}}(u)\cdot \mathrm{BS}_{\mathrm{self}}(v)}}\right)$$
3. **Zero-Clock Reciprocal Relative Graph + Shared-Neighbor Cosine (`linc/graph.py`)**
   - **Cross-species / multi-genome edges**: normalized against each node's best hit per target species ($\mathrm{best}(u, B)=1$ when $B \in S_u$):
     $$r_u = \frac{1}{|S_v|}\sum_{B\in S_v}\frac{\mathrm{BSR}(u,v)}{\mathrm{best}(u,B)}, \qquad r_v = \frac{1}{|S_u|}\sum_{A\in S_u}\frac{\mathrm{BSR}(u,v)}{\mathrm{best}(v,A)}$$
     Pruned iff $\min(r_u, r_v) < 0.7$, weighted by $w_0 = \sqrt{r_u r_v}$.
   - **Same-species in-paralogs (1-line cladistic rule)**: an edge is kept when its BSR meets either endpoint's threshold: the minimum cross-species RBH BSR, or the minimum best cross-species BSR if no RBH exists. If an endpoint has no cross-species hits, its fallback threshold is `rmin_cutoff` times its strongest same-species BSR.
   - **1-step zero-hyperparameter Cosine reweighting**: $w'(u,v) = \sqrt{w_0(u,v)\cdot \cos(u,v)}$ (self-inclusive diagonal $1.0$) suppresses chimeric and shared-domain bridge edges.
   - Because there are **no global parameters**, historical connected components untouched by newly appended genomes remain bit-for-bit invariant.
4. **Exact Gene-Weighted NNC-UPGMA + Persistent Merge Tree (`linc/upgma.py`, `linc/state.py`)**
   Runs exact Benzécri/Murtagh Nearest-Neighbor Chain sparse UPGMA per connected component (provably identical to heap UPGMA, ~10× faster in pure Python, and zero `mcl` dependency). Persists compact binary edges (`float64` + `zlib`) and CC-hashed merge trees for lossless `--append` and sub-second `linc recut`.

---

## Installation

```bash
conda env create -f environment.yml
conda activate linc
```

Dependencies: `python >= 3.11`, `typer`, and at least one aligner (`diamond` or `mmseqs`). No `mcl`, `networkx`, or `numpy` required.

---

## Usage

### 1. Full Run
```bash
linc run -i <genomes_dir> -o <out_dir> \
    --aligner diamond \
    --sensitivity sensitive \
    --resolution 0.05 \
    --threads 8
```

Sensitivity presets:
- `fast`: `DIAMOND` default / `MMseqs2 -s 4.5` (intra-species / genus-level strains)
- `sensitive` *(default)*: `DIAMOND --more-sensitive` / `MMseqs2 -s 7.5` (cross-species)
- `remote`: `DIAMOND --ultra-sensitive` / `MMseqs2 -s 7.5 --num-iterations 2` (cross-phylum / distant homologs)

### 2. Incremental Append (`-a / --append`)
Only truly novel unique sequences are aligned bidirectionally; untouched connected components reuse cached NNC-UPGMA merge trees directly. Aligner and sensitivity are inherited automatically from `state/meta.json`:
```bash
linc run -o <out_dir> -a <new_genomes_dir> --threads 8
```

### 3. Sub-second Resolution Recut (`linc recut`)
Adjust family granularity directly from the persisted merge tree without re-aligning or re-clustering:
```bash
linc recut -o <out_dir> --resolution 0.08
```

### Outputs
- `<out_dir>/Orthogroups.txt`: OrthoFinder-compatible protein families (`OG0000000: gene1 gene2 ...`)
- `<out_dir>/run_summary.json`: genome/gene/unique counts, CC cache reuse rate, and stage timings
- `<out_dir>/state/`: compact binary state (`meta.json`, `sequences.bin.zlib`, `bsr_edges.bin`, `tree.bin`, `cc_cache.bin.zlib`)

---

## Repository Layout

```text
linc/
├── fasta.py      # FASTA loading, BLOSUM62 self-bitscore, lossless Exact-Hash dedup
├── aligner.py    # Unified DIAMOND / MMseqs2 backends and BSR edge aggregation
├── graph.py      # Zero-clock M3c reciprocal relative graph + cladistic rule + Cosine-sqrt
├── upgma.py      # Exact gene-weighted NNC-UPGMA, CC merge-tree cache, and cut_merges
├── state.py      # Compact binary float64/zlib state persistence & directory lock
├── pipeline.py   # run / append / recut orchestration
└── cli.py        # Minimal CLI (`linc run`, `linc recut`)
```

## Testing

```bash
# Unit tests (no external binaries required)
pytest -m "not e2e"

# Real-data E. coli e2e tests (requires diamond and/or mmseqs on PATH)
pytest -m e2e
```
