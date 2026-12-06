# LINC

[![CI](https://github.com/MSE-Lab/LINC/actions/workflows/ci.yml/badge.svg)](https://github.com/MSE-Lab/LINC/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

**LINC** (**L**arge-scale **I**ncremental **N**etwork-based **C**lustering) is a modern, high-performance bioinformatics framework for **incremental comparative genomics, Sequence Similarity Network (SSN) construction, ortholog family clustering (MCL)**, and **pan-genome analysis**.

---

## 🌟 Key Features

- **⚡ True Incremental Clustering**: Add new genomes without recomputing all-vs-all alignments across historical datasets. Order-D sorting and dual-cutoff decision trees ensure efficient, scalable joining.
- **🎯 Full Cross-Run Reproducibility**: Rigorously eliminates non-deterministic factors (thread scheduling ties, aligner output row jitter, hash randomization) to guarantee bit-level reproducible clustering results.
- **🔌 Pluggable Aligners & Clusterers**: Supports **MMseqs2** and **DIAMOND** as ultra-fast alignment backends, and system **MCL** for robust orthogroup refinement.
- **🔄 Fault-Tolerant Checkpoint & Resume**: Built-in stage-level state serialization (pickle + gzip) supports seamless recovery (`--resume`) and chainable incremental dataset expansion (`-a / --append`).
- **🧬 Built-in Pan-Genome Analysis**: Includes the `linc pan` toolkit to directly calculate gene presence/absence matrices, core/soft-core/shell/cloud partitions, and per-genome breakdown tables.

---

## 🏗️ Architecture & Workflow

LINC employs a **Hexagonal Architecture (Ports & Adapters)** decoupled into 5 sequential pipeline stages:

```
[FASTA Genomes]
       │
       ▼
┌─────────────────────────┐
│ 1. GenomeLoadStage      │  Load FASTA files, assign G00001 IDs & track original headers
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│ 2. IntraGenomeStage     │  Self-alignment & k-center greedy coverage to pick local reps
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│ 3. GlobalJoinStage      │  Order-D sorting & dual-cutoff decision tree against Global Rep Library
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│ 4. SSNBuilderStage      │  Construct Sequence Similarity Network (none / rep-member / full)
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│ 5. FamilyRefineStage    │  Connected components & MCL graph clustering -> Orthogroups.txt
│                         │  (default `collapsed` mode: high-identity members are folded into their anchor, MCL runs on the representative graph only, then they rejoin the anchor's family)
└────────────┬────────────┘
             │
             ▼
    [Orthogroups.txt & gene_genome.tsv]
             │
             ▼ (optional)
┌─────────────────────────┐
│       linc pan          │  Pan-genome matrix & core/accessory classification
└─────────────────────────┘
```

> **Performance note on Stage 3 (`GlobalJoinStage`):** genomes are joined one at a time in Order-D order. For each genome, the *current* Global Rep Library is used as the query set and searched against that genome's own persistent alignment index (each genome index is built only once). As genomes are added, the library grows, so the per-genome search workload grows with it and the total Stage 3 runtime scales roughly with (number of genomes × size of the representative library). This is negligible for tens of genomes, but becomes noticeable for hundreds to thousands of genomes, where the library can reach hundreds of thousands of sequences. The dominant cost is the alignment search itself, not building the query database. To see whether this matters for your data, run with `--verbose` and compare the time between consecutive `Join [i/N]` log lines. If a single step is too slow and hits the per-call time limit, raise `--tool-timeout`.

---

## 📦 Installation & Deployment

> **Supported platforms:** Linux and macOS. On Windows, please use WSL2 or Docker. LINC uses a process-level file lock (`fcntl.flock`, POSIX only) to protect the output directory, and the external tools (`mmseqs2`, `diamond`, `mcl`) are likewise targeted at Linux/macOS; on native Windows `import linc.utils.lock` fails with `ModuleNotFoundError`.

### Recommended: Conda / Mamba Environment

LINC requires Python >= 3.11 and external bioconda binaries (`mmseqs2`, `diamond`, `mcl`). The fastest way to deploy on servers is via `environment.yml`, which pins the tested external tool versions: `mmseqs2=18.8cc5c`, `diamond=2.2.8` and `mcl=22.282` (the bioconda spelling of MCL release `22-282`). Other versions are not tested, and results may differ slightly across tool versions.

```bash
# 1. Clone repository
git clone https://github.com/MSE-Lab/LINC.git
cd LINC

# 2. Create conda environment (contains mmseqs2, diamond, mcl, python dependencies)
conda env create -f environment.yml

# 3. Activate environment
conda activate linc

# 4. Install LINC in editable mode
pip install -e .
```

### Manual Installation

If you manage dependencies manually:

```bash
# Install external tools via conda/system package manager
conda install -c bioconda -c conda-forge mmseqs2=18.8cc5c diamond=2.2.8 mcl=22.282

# Install Python package
pip install -e .
```

Verify installation:
```bash
linc --help
```

---

## 🚀 Quick Start

### 1. Run Protein Family Clustering (`linc run`)

Given a directory of protein FASTA files (`.fa`, `.fasta`, `.faa`).

> **Input convention:** the sequence ID (the token of the FASTA header before the first whitespace) must be **unique both within each genome and across all genomes** (including previously processed genomes when using `-a/--append`), and must not be empty. Otherwise `linc run` aborts at the first stage and lists the offending IDs. Prefixing the header with the genome name (e.g. `>GCA_000005845.2|ORF_00001 ...`) is the recommended way to guarantee this.

> **Sequence content:** sequences are normalized losslessly while loading (upper-cased, internal whitespace removed, a single trailing `*` stop codon stripped; a summary warning is logged). After normalization only the 20 standard amino acids plus `B Z J X U O` are allowed; any other character (including a `*` in the middle of a sequence) aborts `linc run` at the first stage and lists up to 10 offending sequences. A genome in which more than 90% of the sequences consist only of `A C G T U N` triggers a "suspected nucleotide sequences" warning (not an error). A FASTA file that is not valid UTF-8 is marked as failed and skipped with a warning, while the other files continue to load. Genomes already stored in an existing `linc_work` are not re-validated.

```bash
# Standard run using MMseqs2 backend
linc run -i /path/to/genomes -o output/ --aligner mmseqs --threads 8

# Using DIAMOND backend
linc run -i /path/to/genomes -o output_diamond/ --aligner diamond --threads 8
```

> **Output directory convention:** if `-o` already contains a previous run (`linc_work/state`), a plain `linc run` (without `--resume` or `-a/--append`) is refused with an error, so old results and cached alignment indexes are never silently overwritten or reused. Use `--resume` to continue, `-a/--append` to add genomes, or clean `-o` / pick a new directory to start over (`--force` only relaxes the parameter-consistency check of `--resume`/`-a`; it does not discard existing state). Alignment indexes under `linc_work` are additionally verified by a sha256 fingerprint of the sequences before reuse; on mismatch they are rebuilt with a warning.

### 2. Resume Interrupted Runs (`--resume`)

If a run was stopped midway, resume from the last completed stage:

```bash
linc run -i /path/to/genomes -o output/ --resume
```

### 3. Incrementally Append New Genomes (`-a / --append`)

Add newly sequenced genomes into an existing clustering result without full re-computation:

```bash
linc run -i /path/to/genomes -a /path/to/new_genomes -o output/
```

Each invocation appends exactly one batch. Appends can be chained by running the command again with another `-a` directory: `-i` must always keep pointing to the original base dataset (A), while `-o` already contains all previously appended batches.

```bash
linc run -i A -a B -o out    # append B       -> A+B
linc run -i A -a C -o out    # append C again -> A+B+C
```

### 4. Pan-Genome Analysis (`linc pan`)

Generate a read-only report from a completed `linc run` output directory (pan-genome classification, presence/absence matrix, SSN/family/MCL statistics, SVG charts, an interactive family subgraph and an HTML report):

```bash
linc pan -o output/
```

`-o` points to the same directory that was passed to `linc run -o`; `linc pan` reads the state under `output/linc_work/state` (it does not read `Orthogroups.txt` or `gene_genome.tsv`) and writes everything into `output/report/` by default (override with `--report-dir`).

> **Concurrency and safety:** `linc pan` is read-only with respect to `linc_work/state`, and it takes the same exclusive directory lock as `linc run`: it cannot run at the same time as `linc run` (or another `linc pan`) on the same `-o`; the later process is refused with an error. If a previous `linc run` was interrupted while committing state (e.g. during `--append`), `linc pan` refuses to read the possibly mixed old/new state and asks you to recover it first by rerunning the original command with `--resume` (or repeating the original `-a` command).

---

## ⚙️ CLI Reference

### `linc run` Parameters

| Option | Default | Description |
| :--- | :--- | :--- |
| `-i, --input-dir` | *Required* | Directory containing historical/base FASTA genomes |
| `-o, --output-dir` | *Required* | Working directory for state cache and final output |
| `-a, --append` | `None` | Directory containing one new batch of genomes to append incrementally (one batch per invocation; chain by re-running with another `-a` and the same `-o`; `-i` stays the base dataset) |
| `--resume / --no-resume` | `False` | Resume execution from existing checkpoint state |
| `--force / --no-force` | `False` | Force rerun on parameter mismatch during resume/append |
| `--aligner` | `mmseqs` | Aligner backend: `mmseqs` or `diamond` |
| `--threads` | `0` | Number of CPU threads (0 = auto-detect all cores) |
| `--tool-timeout` | `3600` | Time limit in seconds for **each** external tool call (mmseqs/diamond/mcl), not for the whole run; `0` disables the limit. Raise it if a single large alignment or MCL step legitimately takes longer than an hour. Pure runtime protection: it does not affect results and may differ between runs (e.g. raise it on `--resume` after a timeout) |
| `--evalue` | `1e-5` | E-value threshold for the search stage (mmseqs/diamond): only hits with e-value <= this value are returned. Higher values are more permissive (more divergent homologs, slower); lower values are stricter. A semantic parameter that affects results |
| `--cutoff-i` | `0.5` | Loose similarity threshold for intra-genome candidate grouping |
| `--cutoff-ii` | `0.8` | Strict high-confidence threshold for representative joining |
| `--cutoff-c` | `0.5` | Coverage cutoff for high-confidence match decisions |
| `--cov-mode` | `0` | Coverage mode for the inclusion criterion: `0` (bidirectional, min of query/subject), `1` (target), `2` (query). Edge coverage, MCL edge weights, high-confidence decisions and collapse filtering always use `min(query, subject)` coverage; with modes 1/2 these are stricter than the inclusion criterion |
| `--max-per-cluster` | `5` | Maximum number of representatives allowed per local cluster |
| `--edge-completion-mode` | `representative_member` | SSN edge mode: `none`, `representative_member`, or `full` |
| `--family-mode` | `collapsed` | Family clustering mode: `collapsed` (members with identity >= `--cutoff-ii` attached to a representative are folded away, MCL runs on the representative graph only, then members rejoin their anchor's family) or `full_graph` (MCL on the full SSN) |
| `--inflation` | `1.5` | MCL inflation parameter (-I) for family refinement |
| `--mcl-min-component-size` | `5` | Connected components with fewer genes than this value skip MCL and are output directly as one family (`size < N` skipped, `size >= N` refined by MCL); must be >= 1, `2` reproduces the previous behaviour (only singletons skipped). Size is counted in representative genes: with `--family-mode collapsed`, genes collapsed into an anchor are not counted (they join their anchor's family in the output) |
| `--edge-weight-mode` | `identity_x_coverage` | SSN edge weight mode used by MCL: `identity`, `coverage`, `identity_x_coverage`, `identity_coverage_weighted` (`alpha*identity + (1-alpha)*coverage`, see `--edge-weight-alpha`), `bitscore` (raw, unnormalized) |
| `--edge-weight-alpha` | `0.5` | Weight of identity when `--edge-weight-mode identity_coverage_weighted` is used (coverage weight is `1-alpha`); range [0, 1] |
| `--touch-evalue` | none | E-value threshold for the "touching" criterion used by `--edge-completion-mode full`: a global cluster whose representative hits a genome below this e-value is marked as touching that genome, so its members get cross-compared even if the hit is too weak to merge. Unset means every search hit counts as touching (maximally relaxed); a smaller value (e.g. `1e-10`) tightens it and reduces `full` stage cost |
| `--mega-cluster-warning-threshold` | none | With `--edge-completion-mode full`, log a warning when a cluster's number of cross-genome pairs exceeds this threshold. Unset means no warning |
| `--keep-intermediate` | off | Keep intermediate alignment/clustering files instead of deleting them after use. Index and state files are always kept |
| `--dump-raw-hits` | none | Debug only: dump all raw alignment hits (before the identity/coverage cutoff) from the join and full-completion stages into the given directory as `raw_join_hits.tsv` and `raw_full_hits.tsv`. Does not change any clustering logic |
| `--verbose` | off | Enable DEBUG-level logging |

### `linc pan` Parameters

| Option | Default | Description |
| :--- | :--- | :--- |
| `-o, --output-dir` | `output` | The `linc run -o` output directory (must contain `linc_work/state`) |
| `--report-dir` | `<output_dir>/report` | Custom directory for the report files |
| `--family` | top families by size | Family ID to render as an interactive subgraph in `ssn.html`; repeatable |
| `--graphml` | `False` | Also export the selected families' subgraph as `ssn_view.graphml` |
| `--top-families` | `30` | Number of top families / components listed in the report (must be >= 1) |
| `--quiet` | `False` | Suppress progress logs; only print the final report location |

---

## 📊 Output File Specifications

Running `linc run` generates the following files in `--output-dir`:

- **`Orthogroups.txt`**: One orthogroup per line in the OrthoFinder format `OG0000000: gene_1 gene_2 ...` (the OG ID, a colon and a space, then the original sequence IDs of all members separated by single spaces and sorted lexicographically).
- **`gene_genome.tsv`**: TSV mapping table mapping each original protein ID to its source genome FASTA filename.
- **`genome_report.tsv`**: One row per genome, a quick quality and contribution overview (rewritten on every `run`, `--resume` and `-a`). Columns: `genome_id`, `genome_name`, `status`; intra-genome stats (`n_genes`, `n_local_clusters`, `n_local_representatives`, `n_orphans`, `compression_ratio`; empty for genomes that failed to load); family stats (`n_genes_in_families`, `n_families`, `n_unique_families` = families found only in this genome); the genome's genes split by family category (`genes_core`, `genes_soft_core`, `genes_shell`, `genes_cloud`, `genes_singleton`, same rule and gene-count unit as `per_genome_breakdown.tsv` of `linc pan`); `families_first_seen` and `processing_rank`; and `flags`. `families_first_seen` credits each family to the first genome that contains it in the Order-D processing order, so it measures how many families a genome newly brought at its turn; it depends on that order and is not the same as "which genome created the global cluster". `flags` is a semicolon-separated hint only and never affects results: `failed`, `low_gene_count` / `high_gene_count` (below 0.5x / above 2x the median gene count), `compression_outlier` (compression ratio more than 0.1 away from the median), `high_unique_families` (more than 20% of the genome's families are unique to it). Outlier hints are skipped when fewer than 3 genomes loaded. A problem writing this file only produces a warning without failing the run.
- **`genome_perf_stats.tsv`**: One row per genome with its timing and alignment statistics, a wide TSV that is handy for plotting scaling curves. Columns: `genome_id`, `genome_name`; Stage 2 (intra-genome) `intra_seconds`, `intra_n_genes`, `intra_n_hits` (raw self-alignment hits, self hits excluded), `intra_n_hits_pass` (hits passing the inclusion criterion), `intra_n_local_clusters`, `intra_n_representatives`; Stage 3 (global join) `join_rank` (position in the Order-D processing order), `join_seconds`, `join_n_query_genes` (global representatives used as the query for this genome), `join_n_hits`, `join_n_hits_touching` (hits counted in the touching map), `join_n_hits_pass`, `join_n_new_clusters`, `join_n_merge_events` (number of cross-cluster merge events: a representative hitting two or more global clusters counts as one event), `join_n_clusters_absorbed` (total number of old clusters absorbed by those events; one event can absorb three or more clusters, so the net cluster change of a genome is `join_n_new_clusters - (join_n_clusters_absorbed - join_n_merge_events)`). Unavailable values are left empty, never written as `0`. The statistics are not stored in the state, so this file is itself the cumulative record: a fresh `linc run` starts it over; `--resume` keeps the values of stages that were reused and only updates the stages that actually reran; `-a` keeps the historical rows and adds the newly processed genomes (with `--force`, the recomputed historical genomes are updated too). If the file is deleted before a `--resume`/`-a`, the earlier rows cannot be recovered. A missing or corrupt file only produces a warning, and a problem writing it never fails the run.
- **`data_quality_report.tsv`**: A long-format TSV (one row per event) listing the cases that were handled safely but that you may want to audit later; these used to appear only as warnings in the log. Columns: `stage` (`load` or `family`), `category`, `genome_id`, `genome_name`, `item` (original sequence ID; empty for summary rows), `count`, `detail`. Categories: `genome_failed` (file missing, unreadable or non-UTF-8, or no valid sequence), `record_skipped_empty`, `record_skipped_empty_after_normalization`, `stray_sequence_before_header`, `sequence_normalized` (whitespace removed, upper-cased or trailing `*` stripped), `suspected_nucleotide`, `mcl_skipped_small_components` (informational: number of components output directly without MCL because they are smaller than `--mcl-min-component-size`), `mcl_missing_nodes_backfilled` and `collapse_anchor_missing` (defensive fallbacks in the family stage; `item` is the original sequence ID). Per-sequence categories list at most the first 50 sequences per genome and category; the rest are merged into one summary row. A `run` starts the file afresh, `--resume` only replaces the rows of the stages that actually reran, and `-a` keeps the historical `load` rows, appends the new genomes' rows and replaces the `family` rows. The final summary block prints `Data quality: N issue(s) recorded` when there is anything other than the informational category. A failure to write the file is only a warning.
- **`collapse_map.tsv`**: Written only with `--family-mode collapsed` (the default) when at least one gene was collapsed in this run; one row per collapsed gene, sorted by original sequence ID. It records which representative each gene was attached to and on what evidence, which also explains why the SSN has far fewer edges than the join stage. Columns: `gene`, `genome_name`, `anchor` (the uncollapsed global representative, original sequence ID), `anchor_genome_name`, `kind` (`global_member`: attached through a high-confidence SSN edge; `local_member`: collapsed together with its local representatives), `identity` and `coverage` (the attachment evidence: the edge values for a global member, the best intra-genome hit to the local representative for a local member; empty when there is no recorded hit; for a `local_member` these values describe the hit to `via`, not to `anchor`, so they may fall below `--cutoff-ii` and `--cutoff-c`, because local clusters are only built with `--cutoff-i`), `via` (for a local member, the local representative it followed; empty otherwise) and `family_id` (the final family, matching `Orthogroups.txt`). `full_graph` mode does not produce it. `--resume` rewrites it only when the SSN or family stage reran (a fully reused resume leaves any existing file untouched), and `-a` rewrites it from the merged result. It is not stored in the state directory. A failure to write the file is only a warning.
- **`load_summary.json`**: Gene and genome counts loaded across datasets.
- **`intra_summary.json`**: Compression statistics and local cluster counts per genome.
- **`join_summary.json`**: Global join statistics and representative library metrics.
- **`ssn_summary.json`**: SSN node and edge completion statistics.
- **`family_summary.json`**: MCL clustering metrics and family size distribution.
- **`run_manifest.json`**: Reproducibility record, `{"schema_version": 1, "runs": [...]}`. Every successful `linc run`, `--resume` and `-a` appends one record (a fresh `linc run` starts the list over): `mode`, start/finish time and wall seconds, LINC/Python/platform versions, the versions of the external tools actually used (mmseqs or diamond, and mcl; `null` if a version cannot be read), the full algorithm config, runtime options (`threads`, `--tool-timeout`, `--aligner`, `--evalue`, `--force`, `--dump-raw-hits`), the input FASTA files (name, size, sha256; plus the `-a` batch when appending), per-stage wall seconds (`load`, `intra`, `join`, `ssn`, `family`; `null` for stages reused on `--resume`) and the headline result counts. Failed runs are not recorded, and a problem writing this file only produces a warning without failing the run.

Running `linc pan` writes the following files into the report directory (`<output_dir>/report/` by default):

- **`report.html`**: Self-contained report page linking all the files below.
- **`ssn.html`**: Interactive family subgraph (Cytoscape; loaded from a CDN).
- **`run_summary.json`**: Machine-readable summary of the whole run. A copy is also written to `<output_dir>/run_summary.json`.
- **`presence_absence_matrix.tsv`**: Gene copy-number matrix across all genomes for each orthogroup.
- **`pan_genome_summary.tsv`**: Pan-genome classification breakdown (number and percentage of orthogroups), plus the `single-copy-core` and `cloud+singleton` rows:
  - **Core**: Present in $\ge 99\%$ of genomes
  - **Soft-Core**: Present in $[95\%, 99\%)$ of genomes
  - **Shell**: Present in $[15\%, 95\%)$ of genomes
  - **Cloud**: Present in $< 15\%$ of genomes
  - **Singleton**: Single-gene families
- **`per_genome_breakdown.tsv`**: Number of genes per category for each individual genome.
- **`ssn_nodes.tsv`**, **`ssn_edges.tsv`**: All SSN gene nodes (family, component, degree, representative flag, length) and edges (identity, coverage, bitscore, weight, same-family flag).
- **`family_members.tsv`**, **`family_stats.tsv`**: Family membership list; per-family size, genome count, edge density and pan-genome category.
- **`mcl_components.tsv`**, **`cluster_size_distribution.tsv`**: Connected components before MCL with their sub-family split; family size histogram.
- **SVG charts**: `cluster_size_distribution.svg`, `mcl_before_after.svg`, `mcl_top_components.svg`, `pan_genome_families.svg`, `pan_genome_genes.svg`.
- **`ssn_view.graphml`**: Only with `--graphml`.

---

## 🧪 Testing & Verification

Run the comprehensive unit and integration test suite:

```bash
pytest tests/ -v
```

---

## 📚 Technical Documentation

For in-depth architectural and algorithmic specifications, refer to:

- [docs/LINC_技术框架设计_v2.md](docs/LINC_技术框架设计_v2.md) — Architectural design, contracts, and stage specifications
- [docs/开发进度.md](docs/开发进度.md) — Detailed development log and changelog
- [docs/归档/](docs/归档/) — Algorithm design notes and historical revisions

---

## 📄 License

This project is licensed under the GNU General Public License v3 or later (GPL-3.0-or-later) - see the [LICENSE](LICENSE) file for details.
