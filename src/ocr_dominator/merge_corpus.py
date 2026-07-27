"""Stage 5: merge the final pages into a corpus and build the summary report.

Concatenates ``pages_final/*.txt`` into ``full_text.txt``, aggregates
correction statistics into ``summary.json``, and lists the pages that still
need a human eye — those where Gemini flagged a real error we could not safely
auto-apply (``skipped_not_in_base`` / ``skipped_not_in_any_source``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .config import Config
from .gemini_arb import NEEDS_HUMAN_STATUSES, STATUS_APPLIED
from .pdf_ingest import page_filename
from .verify import run as verify_run


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def run(config: Config, *, page_separator: str = "\n\n") -> Dict:
    """Merge pages and write ``full_text.txt`` + ``summary.json``.

    Returns:
        The summary dict (also persisted).
    """
    project = config.project_dir
    final_dir = project / "pages_final"
    reports_dir = project / "arbitration_reports"

    final_files = sorted(final_dir.glob("page_*.txt"))

    # --- concatenate corpus -------------------------------------------------
    parts: List[str] = []
    for f in final_files:
        parts.append(_read(f))
    full_text = page_separator.join(parts)
    (project / "full_text.txt").write_text(full_text, encoding="utf-8")

    # --- aggregate arbitration statistics -----------------------------------
    status_totals: Dict[str, int] = {}
    corrections_applied = 0
    corrections_skipped = 0
    arbitrated_pages = 0
    pages_needing_review: List[Dict] = []

    for report_path in sorted(reports_dir.glob("page_*.json")):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        arbitrated_pages += 1
        page = report.get("page")
        review_hits: List[Dict] = []
        for corr in report.get("corrections", []):
            status = corr.get("status", "unknown")
            status_totals[status] = status_totals.get(status, 0) + 1
            if status == STATUS_APPLIED:
                corrections_applied += 1
            else:
                corrections_skipped += 1
            if status in NEEDS_HUMAN_STATUSES:
                review_hits.append(
                    {
                        "span": corr.get("span", ""),
                        "correct": corr.get("correct", ""),
                        "status": status,
                    }
                )
        if review_hits:
            pages_needing_review.append(
                {"page": page, "verdict": report.get("verdict"), "corrections": review_hits}
            )

    # --- verification pass ---------------------------------------------------
    verification = verify_run(config)

    summary = {
        "project_name": config.project_name,
        "pages_total": len(final_files),
        "pages_arbitrated": arbitrated_pages,
        "pages_passthrough": len(final_files) - arbitrated_pages,
        "corrections_applied": corrections_applied,
        "corrections_skipped": corrections_skipped,
        "status_totals": status_totals,
        "pages_needing_review": pages_needing_review,
        "review_page_count": len(pages_needing_review),
        "full_text_chars": len(full_text),
        "verification": verification.to_dict(),
    }

    (project / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def format_summary(summary: Dict) -> str:
    """Render a human-readable summary block for the console."""
    lines = [
        f"Project:              {summary.get('project_name')}",
        f"Pages total:          {summary.get('pages_total')}",
        f"Pages arbitrated:     {summary.get('pages_arbitrated')}",
        f"Pages passthrough:    {summary.get('pages_passthrough')}",
        f"Corrections applied:  {summary.get('corrections_applied')}",
        f"Corrections skipped:  {summary.get('corrections_skipped')}",
        f"Pages needing review: {summary.get('review_page_count')}",
        f"Full text chars:      {summary.get('full_text_chars')}",
    ]
    verification = summary.get("verification", {})
    lines.append(
        f"Verification:         {'OK' if verification.get('ok') else 'ISSUES'}"
        f" ({verification.get('issue_count', 0)} issues,"
        f" {verification.get('checked_corrections', 0)} applied checked)"
    )
    breakdown = summary.get("status_totals", {})
    if breakdown:
        lines.append("Status breakdown:")
        for status, count in sorted(breakdown.items()):
            lines.append(f"  {status}: {count}")
    return "\n".join(lines)
