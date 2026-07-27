"""Post-arbitration quality validation: structural checks, confidence scoring,
and prioritized human-review targets.

Produces ``quality_report.md`` in the project directory.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from .config import Config
from .utils import read_text, write_text


# ---------------------------------------------------------------------------
# Page classification (same heuristic as merge_smart)
# ---------------------------------------------------------------------------


def _classify(text: str) -> str:
    lower = text.lower()
    url_count = len(re.findall(r"https?://", lower))
    dot_leader = text.count(".....") + text.count("……")
    if url_count > 5:
        return "reference"
    if dot_leader > 3 or "table of contents" in lower or "contents" in lower[:100]:
        return "toc"
    return "body"


# ---------------------------------------------------------------------------
# Structural validators
# ---------------------------------------------------------------------------


def validate_toc(texts: Dict[str, str]) -> List[Tuple[str, int, int, str]]:
    """Check TOC page numbers are monotonic. Returns (page, prev, curr, line)."""
    issues: List[Tuple[str, int, int, str]] = []
    for pg_name, text in texts.items():
        if _classify(text) != "toc":
            continue
        prev = -1
        for line in text.split("\n"):
            nums = re.findall(r"\b(\d+)\b\s*$", line)
            if nums:
                n = int(nums[-1])
                # Only flag substantial drops (>5) — minor decreases are
                # typically chapter-relative numbering or footnotes.
                if n < prev and (prev - n) > 5:
                    issues.append((pg_name, prev, n, line.strip()[:80]))
                prev = max(prev, n)
    return issues


def validate_references(texts: Dict[str, str]) -> List[Tuple[str, str, str, str]]:
    """Check reference pages: broken URLs, non-sequential superscript refs."""
    issues: List[Tuple[str, str, str, str]] = []
    for pg_name, text in texts.items():
        if _classify(text) != "reference":
            continue
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if "http:/" in line and "http://" not in line:
                issues.append((pg_name, f"line {i}", "broken URL (single slash)", line.strip()[:100]))

        refs = []
        for line in lines:
            found = re.findall(r"\^{?(\d+)\}?", line)
            refs.extend(int(r) for r in found)
        if refs:
            prev = refs[0]
            for r in refs[1:]:
                if r < prev and r > 1:
                    issues.append((pg_name, "refs", f"ref {r} after {prev} (non-sequential)", ""))
                    break
                prev = r
    return issues


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------


def build_confidence(
    qwen_texts: Dict[str, str],
    glm_texts: Dict[str, str],
    merged_stems: set,
    arbitrated_stems: set,
) -> Tuple[List, List, List]:
    """Assign confidence level: TRUSTED, FLAGGED, or REVIEW."""
    trusted: List = []
    flagged: List = []
    review: List = []

    all_stems = set(qwen_texts) | set(glm_texts)

    for stem in sorted(all_stems):
        qwen_text = qwen_texts.get(stem, "")
        glm_text = glm_texts.get(stem, "")
        merged_text_available = stem in merged_stems
        was_arbitrated = stem in arbitrated_stems
        # Re-classify properly
        pt = _classify(qwen_text or glm_text)

        qwen_empty = len(qwen_text.strip()) < 20
        glm_empty = len(glm_text.strip()) < 20

        if pt == "reference":
            status, reason = "FLAGGED", "reference page — URLs need human verification"
        elif qwen_empty and not glm_empty:
            status, reason = "REVIEW", "Qwen returned empty — GLM-only, unverified"
        elif glm_empty and not qwen_empty:
            status, reason = "REVIEW", "GLM returned empty — Qwen-only, unverified"
        elif was_arbitrated:
            status, reason = "TRUSTED", "vision-arbitrated"
        else:
            qlen = len(qwen_text)
            glen = len(glm_text)
            ratio = max(qlen, glen) / max(min(qlen, glen), 1)
            if ratio > 3:
                status = "REVIEW"
                reason = f"large size disparity ({qlen:,} vs {glen:,} chars)"
            else:
                status = "TRUSTED"
                reason = "models agreed (merged alignment)"

        entry = (stem, pt, status, reason)
        if status == "TRUSTED":
            trusted.append(entry)
        elif status == "FLAGGED":
            flagged.append(entry)
        else:
            review.append(entry)

    return trusted, flagged, review


# ---------------------------------------------------------------------------
# Human review targets
# ---------------------------------------------------------------------------


def human_targets(
    qwen_texts: Dict[str, str],
    glm_texts: Dict[str, str],
    toc_issues: List,
    ref_issues: List,
    flagged: List,
    review: List,
) -> List[Tuple[str, str, str, str]]:
    """Prioritized list for manual review: P1 > P2 > P3."""
    targets: List[Tuple[str, str, str, str]] = []

    for pg, prev, curr, line in toc_issues:
        targets.append(("P1", pg, f"TOC: page {curr} after {prev}", line))
    for pg, loc, desc, line in ref_issues:
        targets.append(("P1", pg, f"Ref {loc}: {desc}", line))
    for pg, pt, status, reason in flagged:
        targets.append(("P2", pg, f"Flagged: {reason}", ""))
    for pg, pt, status, reason in review:
        q = len(qwen_texts.get(pg, ""))
        g = len(glm_texts.get(pg, ""))
        targets.append(("P3", pg, f"Review: {reason} (Qwen={q:,} GLM={g:,})", ""))

    targets.sort()
    return targets


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------


def run(config: Config) -> str:
    """Run all quality checks and write ``quality_report.md``."""
    project = config.project_dir
    qwen_dir = project / "ocr_qwen"
    glm_dir = project / "ocr_glm"
    merged_dir = project / "pages_merged"
    arb_dir = project / "pages_final"

    # Load texts
    qwen_texts: Dict[str, str] = {}
    glm_texts: Dict[str, str] = {}
    for d, store in [(qwen_dir, qwen_texts), (glm_dir, glm_texts)]:
        if d.exists():
            for p in d.glob("page_*.txt"):
                store[p.stem] = read_text(p)

    merged_stems = {p.stem for p in merged_dir.glob("page_*.txt")} if merged_dir.exists() else set()
    arb_stems = {p.stem for p in arb_dir.glob("page_*.txt")} if arb_dir.exists() else set()

    # Run checks
    toc_issues = validate_toc(qwen_texts)
    ref_issues = validate_references(qwen_texts)
    trusted, flagged, review = build_confidence(qwen_texts, glm_texts, merged_stems, arb_stems)
    targets = human_targets(qwen_texts, glm_texts, toc_issues, ref_issues, flagged, review)

    total = len(trusted) + len(flagged) + len(review)

    # Build markdown
    lines = [
        "# OCR Dominator — Quality Report",
        "",
        f"**Total pages:** {total}",
        "",
        "## Confidence",
        "",
        "| Level | Count | % |",
        "|-------|-------|---|",
        f"| TRUSTED | {len(trusted)} | {len(trusted)/max(total,1)*100:.0f}% |",
        f"| FLAGGED | {len(flagged)} | {len(flagged)/max(total,1)*100:.0f}% |",
        f"| REVIEW | {len(review)} | {len(review)/max(total,1)*100:.0f}% |",
        "",
        "## Structural Issues",
        "",
        f"- TOC numbering breaks: {len(toc_issues)}",
    ]
    for pg, prev, curr, line in toc_issues[:10]:
        lines.append(f"  - {pg}: {prev} → {curr}: `{line}`")
    if len(toc_issues) > 10:
        lines.append(f"  - ... and {len(toc_issues)-10} more")

    lines.append(f"- Reference issues: {len(ref_issues)}")
    for pg, loc, desc, line in ref_issues[:10]:
        lines.append(f"  - page_{pg} {loc}: {desc}")
    if len(ref_issues) > 10:
        lines.append(f"  - ... and {len(ref_issues)-10} more")

    lines += [
        "",
        "## Human Review Targets",
        "",
    ]
    for priority in ["P1", "P2", "P3"]:
        items = [t for t in targets if t[0] == priority]
        lines.append(f"### {priority} ({len(items)} pages)")
        for pri, pg, desc, line in items[:10]:
            lines.append(f"- **[{pri}]** {pg}: {desc}")
        if len(items) > 10:
            lines.append(f"- ... and {len(items)-10} more")
        lines.append("")

    report_path = project / "quality_report.md"
    write_text(report_path, "\n".join(lines))
    return str(report_path)
