"""Minimal Occam CLI for LINC (`linc run` and `linc recut`)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import typer

from . import DEFAULT_RESOLUTION, __version__
from .aligner import VALID_ALIGNERS, VALID_SENSITIVITIES
from .fasta import FastaError
from .pipeline import PipelineSummary, RunConfig, append_pipeline, recut_pipeline, run_pipeline
from .state import StateError

app = typer.Typer(
    help=(
        "LINC (UPGMA): Lossless incremental protein family clustering via reciprocal "
        "relative similarity graphs and exact sparse NNC-UPGMA."
    ),
    no_args_is_help=True,
)


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def _print_summary(summary: PipelineSummary, output_dir: Path) -> None:
    typer.echo(
        f"[{summary.mode}] genomes={summary.n_genomes} genes={summary.n_genes} "
        f"unique={summary.n_unique} (new={summary.n_new_unique}) | "
        f"families={summary.n_families} (multi={summary.n_multi_families}, "
        f"singletons={summary.n_singletons}) | resolution={summary.resolution}"
    )
    if summary.mode == "append" and summary.n_components > 0:
        pct = 100.0 * summary.n_reused_components / summary.n_components
        typer.echo(
            f"[cache] reused {summary.n_reused_components}/{summary.n_components} CCs ({pct:.1f}%)"
        )
    typer.echo(
        f"[time] total={summary.timings_sec.get('total', 0.0):.2f}s "
        f"-> {output_dir / 'Orthogroups.txt'}"
    )


@app.callback(invoke_without_command=True)
def main(
    version: bool = typer.Option(False, "--version", help="Show version and exit."),
) -> None:
    if version:
        typer.echo(f"linc {__version__}")
        raise typer.Exit()


@app.command("run")
def cmd_run(
    output: Path = typer.Option(
        ..., "-o", "--output", help="Output directory (stores Orthogroups.txt and state/)."
    ),
    input_dir: Optional[Path] = typer.Option(
        None, "-i", "--input", help="Directory of input protein FASTA files (required for fresh run)."
    ),
    append: Optional[Path] = typer.Option(
        None, "-a", "--append", help="Directory (or file) of new genome FASTAs to append incrementally."
    ),
    aligner: Optional[str] = typer.Option(
        None,
        "--aligner",
        help=f"Alignment backend ({'/'.join(VALID_ALIGNERS)}). Defaults to 'diamond' on fresh run, inherited on --append.",
    ),
    sensitivity: Optional[str] = typer.Option(
        None,
        "--sensitivity",
        help=f"Sensitivity preset ({'/'.join(VALID_SENSITIVITIES)}). Defaults to 'sensitive' on fresh run, inherited on --append.",
    ),
    resolution: Optional[float] = typer.Option(
        None,
        "--resolution",
        "-r",
        help=f"Horizontal UPGMA cut threshold from 0.0 to 1.0 (default: {DEFAULT_RESOLUTION}; larger = finer families).",
    ),
    threads: int = typer.Option(0, "--threads", "-t", help="Aligner threads (0 = tool default)."),
    timeout: int = typer.Option(3600, "--timeout", help="Subprocess timeout in seconds (0 = unlimited)."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing output directory on fresh run."),
    verbose: bool = typer.Option(False, "-v", "--verbose", help="Enable debug logging."),
) -> None:
    """Run full lossless clustering or incrementally append new genomes (-a/--append)."""
    _setup_logging(verbose)
    timeout_sec = None if timeout == 0 else timeout

    if append is None and input_dir is None:
        typer.echo("Error: -i/--input is required unless -a/--append is specified.", err=True)
        raise typer.Exit(code=2)

    try:
        if append is not None:
            summary = append_pipeline(
                extra_input_path=append,
                output_dir=output,
                aligner_name=aligner,
                sensitivity=sensitivity,
                resolution=resolution,
                threads=threads,
                timeout_seconds=timeout_sec,
            )
        else:
            assert input_dir is not None
            cfg = RunConfig(
                aligner=aligner or "diamond",
                sensitivity=sensitivity or "sensitive",
                resolution=DEFAULT_RESOLUTION if resolution is None else resolution,
                threads=threads,
                timeout_seconds=timeout_sec,
            )
            summary = run_pipeline(
                input_path=input_dir,
                output_dir=output,
                config=cfg,
                force=force,
            )
    except (FastaError, StateError, ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _print_summary(summary, output)


@app.command("recut")
def cmd_recut(
    output: Path = typer.Option(
        ..., "-o", "--output", help="Existing LINC output directory containing state/tree.bin."
    ),
    resolution: float = typer.Option(
        ..., "--resolution", "-r", help="New horizontal UPGMA cut threshold (min_sim to 1.0)."
    ),
    verbose: bool = typer.Option(False, "-v", "--verbose", help="Enable debug logging."),
) -> None:
    """Re-cut saved NNC-UPGMA merge tree at a new resolution in sub-second time."""
    _setup_logging(verbose)
    try:
        summary = recut_pipeline(output_dir=output, resolution=resolution)
    except (StateError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _print_summary(summary, output)
