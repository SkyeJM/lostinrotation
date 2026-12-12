"""Command-line entry point: one command per pipeline stage, ``lir <stage>``.

Stages, in run order: corpus, sweep (optional), extract, fit, evaluate, analyze,
export-site. Three auxiliary commands sit outside the run: probe, rehydrate and serve.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Annotated, Optional

import typer

from lir.config import ConfigError, load_config

app = typer.Typer(
    name="lir",
    help="Lost in Rotation: measure what fails to cross when one model's states are rotated into another.",
    no_args_is_help=True,
    add_completion=False,
)

ConfigOption = Annotated[Path, typer.Option("--config", "-c", help="Path to the config file.")]
DeviceOption = Annotated[Optional[str], typer.Option("--device", help="Force cuda, mps or cpu.")]
DEFAULT_CONFIG = Path("config.yaml")


class ModelRole(str, Enum):
    A = "A"
    B = "B"


class Direction(str, Enum):
    A2B = "A2B"
    B2A = "B2A"


def _load(config: Path):
    try:
        return load_config(config)
    except ConfigError as err:
        typer.secho(f"config error: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err


@app.command()
def corpus(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Stage 1 (CPU): build the mixed corpus of nine content classes."""
    cfg = _load(config)
    from lir import corpus as stage

    try:
        result = stage.run(cfg, echo=typer.echo)
    except stage.CorpusError as err:
        typer.secho(f"corpus failed: {err}", fg=typer.colors.RED, err=True)
        typer.echo("corpus.parquet was not written.", err=True)
        raise typer.Exit(code=1) from err
    for warning in result["warnings"]:
        typer.secho(f"warning: {warning}", fg=typer.colors.YELLOW, err=True)


@app.command()
def sweep(config: ConfigOption = DEFAULT_CONFIG, device: DeviceOption = None) -> None:
    """Stage 2 (GPU, optional): pick the layer pair on web validation documents."""
    cfg = _load(config)
    from lir import sweep as stage

    try:
        stage.run(cfg, echo=typer.echo, device=device)
    except stage.SweepError as err:
        typer.secho(f"sweep failed: {err}", fg=typer.colors.RED, err=True)
        typer.echo("The manifest was not changed.", err=True)
        raise typer.Exit(code=1) from err


@app.command()
def extract(
    model: Annotated[ModelRole, typer.Option("--model", "-m", help="Which model's states to write.")],
    config: ConfigOption = DEFAULT_CONFIG,
    device: DeviceOption = None,
) -> None:
    """Stage 3 (GPU): write one model's mid-layer states to disk."""
    cfg = _load(config)
    from lir import extract as stage

    try:
        result = stage.run(cfg, model.value, echo=typer.echo, device=device)
    except stage.ExtractError as err:
        typer.secho(f"extract failed: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err
    for warning in result["warnings"]:
        typer.secho(f"warning: {warning}", fg=typer.colors.YELLOW, err=True)


@app.command()
def fit(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Stage 4 (CPU): pair positions and fit every map and control."""
    cfg = _load(config)
    from lir import maps as stage

    try:
        result = stage.run(cfg, echo=typer.echo)
    except stage.FitError as err:
        typer.secho(f"fit failed: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err
    for failure in result["failures"]:
        typer.secho(f"check failed: {failure}", fg=typer.colors.RED, err=True)
    if result["failures"]:
        raise typer.Exit(code=1)


@app.command()
def evaluate(
    direction: Annotated[Direction, typer.Option("--direction", "-d", help="Source to receiver.")],
    config: ConfigOption = DEFAULT_CONFIG,
    device: DeviceOption = None,
    resume: Annotated[bool, typer.Option("--resume", help="Keep the classes an interrupted run finished.")] = False,
    size_check: Annotated[bool, typer.Option(
        "--size-check", help="After the eval run: score `pooled` refit on N positions, for the ledger's size check.",
    )] = False,
) -> None:
    """Stage 5 (GPU): run the patched forward passes and score every token."""
    cfg = _load(config)
    from lir import evaluate as stage

    try:
        if size_check:
            stage.size_check(cfg, direction.value, echo=typer.echo, device=device)
            return
        result = stage.run(cfg, direction.value, echo=typer.echo, device=device, resume=resume)
    except stage.EvaluateError as err:
        typer.secho(f"evaluate failed: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err
    for failure in result["failures"]:
        typer.secho(f"check failed: {failure}", fg=typer.colors.RED, err=True)
    if result["failures"]:
        raise typer.Exit(code=1)


@app.command()
def analyze(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Stage 6 (CPU): write the tables, the loss ledger, the figures and the results in FINDINGS.md."""
    cfg = _load(config)
    from lir import analyze as stage

    try:
        stage.run(cfg, echo=typer.echo)
    except stage.AnalyzeError as err:
        typer.secho(f"analyze failed: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err


@app.command("export-site")
def export_site(
    config: ConfigOption = DEFAULT_CONFIG,
    out: Annotated[Optional[Path], typer.Option("--out", help="Where to write. Default: site/public/data beside the config.")] = None,
) -> None:
    """Stage 7 (CPU): write the explorer's JSON."""
    cfg = _load(config)
    from lir import export_site as stage

    try:
        stage.run(cfg, out=out, echo=typer.echo)
    except stage.ExportError as err:
        typer.secho(f"export-site failed: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err


@app.command()
def rehydrate(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Auxiliary: rebuild token text locally from doc ids and character offsets."""
    cfg = _load(config)
    from lir import evaluate as stage

    try:
        stage.rehydrate(cfg, echo=typer.echo)
    except stage.EvaluateError as err:
        typer.secho(f"rehydrate failed: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err


@app.command()
def probe(config: ConfigOption = DEFAULT_CONFIG, device: DeviceOption = None) -> None:
    """Auxiliary (GPU or CPU): setup probe for start rule, patch identity, pairing and model health."""
    cfg = _load(config)
    from lir import probe as stage

    try:
        result = stage.run(cfg, echo=typer.echo, device=device)
    except stage.ProbeError as err:
        typer.secho(f"probe failed: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err
    for warning in result["warnings"]:
        typer.secho(f"warning: {warning}", fg=typer.colors.YELLOW, err=True)
    for failure in result["failures"]:
        typer.secho(f"check failed: {failure}", fg=typer.colors.RED, err=True)
    if result["failures"]:
        raise typer.Exit(code=1)


@app.command()
def serve(
    config: ConfigOption = DEFAULT_CONFIG,
    port: Annotated[int, typer.Option("--port", help="The port to listen on, on 127.0.0.1.")] = 8765,
    device: DeviceOption = None,
) -> None:
    """Auxiliary (GPU or CPU): local live mode for the explorer (POST /translate). Keeps both models loaded."""
    cfg = _load(config)
    from lir import serve as stage

    try:
        stage.run(cfg, port=port, echo=typer.echo, device=device)
    except stage.ServeError as err:
        typer.secho(f"serve failed: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from err


if __name__ == "__main__":
    app()
