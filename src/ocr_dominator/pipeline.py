"""Pipeline orchestrator: wires the stages together.

Each stage function is independently runnable (for ``--stage`` mode) and idempotent
under ``resume`` so a crashed or quota-exhausted run can be restarted safely.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from . import (
    diff_detect,
    gemini_arb,
    merge_corpus,
    merge_smart,
    ocr_glm,
    ocr_qwen,
    pdf_ingest,
    quality_check,
)
from .config import Config


def stage_pdf2png(config: Config) -> List[Path]:
    """Stage 1: render the PDF to page PNGs."""
    print(f"[pdf2png] rendering {config.pdf_path} at {config.pdf.dpi} DPI")
    pages = pdf_ingest.ingest(config)
    print(f"[pdf2png] {len(pages)} page image(s) in {config.project_dir / 'pages'}")
    return pages


def stage_ocr(config: Config) -> None:
    """Stage 2: run both OCR models over every page image."""
    pages_dir = config.project_dir / "pages"
    fmt = config.pdf.image_format
    pages = sorted(pages_dir.glob(f"page_*.{fmt}"))
    if not pages:
        print("[ocr] no page images found; running pdf2png first")
        pages = stage_pdf2png(config)
    print(f"[ocr] running Qwen over {len(pages)} page(s)")
    ocr_qwen.run(config)
    print(f"[ocr] running GLM over {len(pages)} page(s)")
    ocr_glm.run(config)
    print("[ocr] done")


def stage_arbitrate(config: Config) -> Dict:
    """Stage 3+4: detect disagreements then arbitrate disputed pages."""
    print("[diff] detecting disagreements")
    disagreements = diff_detect.detect(config)
    disputed = sum(1 for d in disagreements.values() if not d.agree)
    print(
        f"[diff] {disputed}/{len(disagreements)} page(s) disputed"
    )
    print("[arbitrate] arbitrating disputed pages with Gemini")
    result = gemini_arb.arbitrate(config)
    print(
        f"[arbitrate] arbitrated={result['pages_arbitrated']} "
        f"agreed={result['pages_agreed']}"
    )
    return result


def stage_merge(config: Config) -> Dict:
    """Stage 3.5: smart line-level merge of Qwen + GLM outputs."""
    print("[merge] running smart line-level alignment merge")
    stats = merge_smart.run(config)
    total = sum(
        v for k, v in stats.items() if k in ("merged_qwen", "merged_glm", "routed_qwen",
                                              "routed_glm_flagged", "merged", "qwen_only", "glm_only")
    )
    # stats uses Counter with composite keys like "merged_qwen120_glm45"
    merged_sources = sum(
        v for k, v in stats.items() if k.startswith("merged_")
    )
    print(f"  Pages with line-level alignment: {merged_sources}")
    return stats


def stage_quality(config: Config) -> str:
    """Stage 6: post-arbitration quality validation and review targets."""
    print("[quality] running structural validation + confidence scoring")
    report_path = quality_check.run(config)
    print(f"  Report: {report_path}")
    return report_path


def run_all(config: Config) -> Dict:
    """Run the complete pipeline end-to-end."""
    stage_pdf2png(config)
    stage_ocr(config)
    stage_merge(config)
    stage_arbitrate(config)
    summary = merge_corpus.run(config)
    stage_quality(config)
    return summary


def status(project_dir: Path) -> Dict:
    """Return a snapshot of how far the pipeline has progressed.

    Args:
        project_dir: The ``output/{project_name}/`` directory to inspect.
    """
    project = Path(project_dir)

    def _count(sub: str, pattern: str) -> int:
        d = project / sub
        return len(list(d.glob(pattern))) if d.exists() else 0

    return {
        "project_dir": str(project),
        "exists": project.exists(),
        "pages": _count("pages", "page_*.*"),
        "ocr_qwen": _count("ocr_qwen", "page_*.txt"),
        "ocr_glm": _count("ocr_glm", "page_*.txt"),
        "pages_merged": _count("pages_merged", "page_*.txt"),
        "arbitration_reports": _count("arbitration_reports", "page_*.json"),
        "pages_final": _count("pages_final", "page_*.txt"),
        "full_text": (project / "full_text.txt").exists(),
        "summary": (project / "summary.json").exists(),
        "quality_report": (project / "quality_report.md").exists(),
    }
