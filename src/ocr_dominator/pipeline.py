"""Pipeline orchestrator: wires the five stages together.

Each stage function is independently runnable (for ``--stage`` mode) and idempotent
under ``resume`` so a crashed or quota-exhausted run can be restarted safely.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from . import diff_detect, gemini_arb, merge_corpus, ocr_glm, ocr_qwen, pdf_ingest
from .config import Config


def stage_pdf2png(config: Config) -> List[Path]:
    """Stage 1: render the PDF to page PNGs."""
    print(f"[pdf2png] rendering {config.pdf_abspath} at {config.pdf.dpi} DPI")
    pages = pdf_ingest.ingest_pdf(config)
    print(f"[pdf2png] {len(pages)} page image(s) in {config.project_dir / 'pages'}")
    return pages


def stage_ocr(config: Config) -> None:
    """Stage 2: run both OCR models over every page image."""
    pages = pdf_ingest.list_page_images(config)
    if not pages:
        print("[ocr] no page images found; running pdf2png first")
        pages = stage_pdf2png(config)
    print(f"[ocr] running Qwen over {len(pages)} page(s)")
    ocr_qwen.run(config, pages)
    print(f"[ocr] running GLM over {len(pages)} page(s)")
    ocr_glm.run(config, pages)
    print("[ocr] done")


def stage_arbitrate(config: Config) -> Dict:
    """Stage 3+4: detect disagreements then arbitrate disputed pages."""
    print("[diff] detecting disagreements")
    diff_report = diff_detect.run(config)
    print(
        f"[diff] {diff_report['disputed_count']}/{diff_report['total_pages']} "
        "page(s) disputed"
    )
    print("[arbitrate] arbitrating disputed pages with Gemini")
    result = gemini_arb.run(config)
    print(
        f"[arbitrate] arbitrated={result['arbitrated']} "
        f"passthrough={result['passthrough']}"
    )
    return result


def stage_merge(config: Config) -> Dict:
    """Stage 5: merge the corpus, verify, and summarize."""
    print("[merge] merging corpus and generating summary")
    summary = merge_corpus.run(config)
    print(merge_corpus.format_summary(summary))
    return summary


def run_all(config: Config) -> Dict:
    """Run the complete pipeline end-to-end."""
    stage_pdf2png(config)
    stage_ocr(config)
    stage_arbitrate(config)
    return stage_merge(config)


def status(project_dir: Path) -> Dict:
    """Return a snapshot of how far the pipeline has progressed.

    Args:
        project_dir: The ``output/{project_name}/`` directory to inspect.
    """
    project = Path(project_dir)

    def _count(sub: str, pattern: str) -> int:
        d = project / sub
        return len(list(d.glob(pattern))) if d.exists() else 0

    snap = {
        "project_dir": str(project),
        "exists": project.exists(),
        "pages": _count("pages", "page_*.*"),
        "ocr_qwen": _count("ocr_qwen", "page_*.txt"),
        "ocr_glm": _count("ocr_glm", "page_*.txt"),
        "arbitration_reports": _count("arbitration_reports", "page_*.json"),
        "pages_final": _count("pages_final", "page_*.txt"),
        "full_text": (project / "full_text.txt").exists(),
        "summary": (project / "summary.json").exists(),
    }
    return snap
