"""Stage 1 — PDF ingestion: render each page to a high-DPI PNG.

Uses PyMuPDF (``fitz``) which needs no external system binaries, making the
pipeline portable. Output pages are numbered ``page_001.png`` and up.
"""

from __future__ import annotations

from pathlib import Path

from .config import Config
from .utils import ensure_dir, page_stem


def _render_with_pymupdf(pdf_path: Path, pages_dir: Path, dpi: int, fmt: str,
                         resume: bool) -> list[Path]:
    import fitz  # PyMuPDF

    outputs: list[Path] = []
    doc = fitz.open(pdf_path)
    try:
        zoom = dpi / 72.0  # PDF user space is 72 DPI
        matrix = fitz.Matrix(zoom, zoom)
        for index in range(doc.page_count):
            stem = page_stem(index + 1)
            out_path = pages_dir / f"{stem}.{fmt}"
            outputs.append(out_path)
            if resume and out_path.exists() and out_path.stat().st_size > 0:
                continue
            page = doc.load_page(index)
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            pixmap.save(out_path)
    finally:
        doc.close()
    return outputs


def page_filename(page_number: int, ext: str | None = None) -> str:
    """Return the zero-padded page stem (e.g. ``page_001``), optionally with ext."""
    stem = page_stem(page_number)
    if ext:
        return f"{stem}.{ext.lstrip('.')}"
    return stem


def ingest(config: Config) -> list[Path]:
    """Render every page of the configured PDF to an image.

    Returns the ordered list of page image paths. Honors ``resume`` so
    re-running does not re-render pages that already exist.
    """
    pdf_path = Path(config.pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages_dir = ensure_dir(config.project_dir / "pages")
    fmt = config.pdf.image_format.lower()

    outputs = _render_with_pymupdf(
        pdf_path=pdf_path,
        pages_dir=pages_dir,
        dpi=config.pdf.dpi,
        fmt=fmt,
        resume=config.arbitration.resume,
    )
    return outputs
