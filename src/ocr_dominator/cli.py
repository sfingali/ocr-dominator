"""Command-line interface for OCR Dominator (Click)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from . import pipeline
from .config import load_config

STAGES = ("pdf2png", "ocr", "merge", "arbitrate", "quality")


@click.group()
@click.version_option(package_name="ocr-dominator")
def cli() -> None:
    """OCR Dominator: multi-model OCR arbitration pipeline."""


@cli.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--stage",
    type=click.Choice(STAGES),
    default=None,
    help="Run only a single stage instead of the full pipeline.",
)
def run(config_path: str, stage: str | None) -> None:
    """Run the pipeline (or a single stage) from CONFIG_PATH."""
    config = load_config(config_path)
    click.echo(f"Project: {config.project_name}  ->  {config.project_dir}")

    if stage is None:
        pipeline.run_all(config)
        return

    if stage == "pdf2png":
        pipeline.stage_pdf2png(config)
    elif stage == "ocr":
        pipeline.stage_ocr(config)
    elif stage == "merge":
        pipeline.stage_merge(config)
    elif stage == "arbitrate":
        pipeline.stage_arbitrate(config)
    elif stage == "quality":
        pipeline.stage_quality(config)


@cli.command()
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False))
def status(project_dir: str) -> None:
    """Show pipeline status for a project output directory."""
    snap = pipeline.status(Path(project_dir))
    click.echo(json.dumps(snap, indent=2))


@cli.command()
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8099, show_default=True, type=int)
def review(project_dir: str, host: str, port: int) -> None:
    """Launch the human review GUI for PROJECT_DIR."""
    from .review_gui.app import create_app

    app = create_app(Path(project_dir))
    click.echo(f"Review GUI: http://{host}:{port}/  (project: {project_dir})")
    app.run(host=host, port=port, debug=False)


def main() -> None:
    """Console-script entry point."""
    try:
        cli()
    except Exception as err:  # noqa: BLE001  # pragma: no cover - top-level guard
        click.echo(f"error: {err}", err=True)
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
