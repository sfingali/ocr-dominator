"""Stage 3.5 — Smart merge: line-level alignment of Qwen + GLM outputs.

Unlike the simple concatenation in merge_corpus.py, this module:
- Normalizes Qwen (dot-leader collapse) and GLM (dedup-only)
- Classifies pages: body, TOC, reference
- Routes by page type: TOC → Qwen, References → GLM, Body → merged
- For body pages: line-level alignment via SequenceMatcher, keeping the longer
  version on disagreements and Qwen's prose on agreements
- Post-processes: removes prefix overlaps, exact duplicates, tile-overlap seams
"""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Tuple

from .config import Config
from .utils import ensure_dir, list_pages, read_text, write_text, write_json

# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def normalize_qwen(text: str) -> str:
    """Collapse dot-leader runs (common Qwen artifact on TOC pages)."""
    text = re.sub(r"\.{5,}", " ..... ", text)
    text = re.sub(r" {3,}", "  ", text)
    return text


def normalize_glm(text: str) -> str:
    """GLM tiles are already deduplicated. Just strip trailing whitespace."""
    return text.strip()


# ---------------------------------------------------------------------------
# Page classification
# ---------------------------------------------------------------------------


def classify(text: str) -> str:
    """Classify page as 'toc', 'reference', or 'body'."""
    lower = text.lower()
    url_count = len(re.findall(r"https?://", lower))
    dot_leader = text.count(".....") + text.count("……")

    if url_count > 5:
        return "reference"

    if dot_leader > 3 or "table of contents" in lower or "contents" in lower[:100]:
        return "toc"

    if re.match(r"^\d+\.\s+[A-Z]", text.strip()):
        return "body"

    return "body"


# ---------------------------------------------------------------------------
# Line deduplication
# ---------------------------------------------------------------------------


def dedup_lines(text: str) -> str:
    """Remove prefix-overlap lines, exact duplicates, and tile-overlap seams."""
    lines = text.split("\n")
    if len(lines) < 2:
        return text

    cleaned = [lines[0]]
    for i in range(1, len(lines)):
        curr = lines[i].strip()
        prev = lines[i - 1].strip()

        # Exact duplicate
        if curr == prev:
            continue

        # Skip if current starts with end of previous (prefix overlap from tiles)
        if len(curr) > 20 and prev.endswith(curr[:max(len(curr)//2, 10)]):
            continue

        # Overlap seam: end of prev == start of curr
        if len(curr) > 30 and len(prev) > 30:
            overlap_len = min(40, len(curr), len(prev))
            if prev[-overlap_len:] == curr[:overlap_len]:
                if len(curr) > len(prev):
                    cleaned[-1] = curr
                continue

        cleaned.append(curr)

    return "\n".join(cleaned)


# ---------------------------------------------------------------------------
# Line-level alignment + merge
# ---------------------------------------------------------------------------


def align_and_merge(
    qwen_text: str,
    glm_text: str,
    page_type: str,
) -> Tuple[str, str]:
    """Align lines and merge with type-specific routing.

    Returns ``(merged_text, source_label)`` where *source_label* describes
    the merge strategy used (e.g. ``"routed_qwen"``, ``"merged_qwen120_glm45"``).
    """
    qwen_lines = [l.strip() for l in qwen_text.split("\n") if l.strip()]
    glm_lines = [l.strip() for l in glm_text.split("\n") if l.strip()]

    if not qwen_lines:
        return dedup_lines("\n".join(glm_lines)), "glm_only"
    if not glm_lines:
        return dedup_lines("\n".join(qwen_lines)), "qwen_only"

    if page_type == "toc":
        return dedup_lines("\n".join(qwen_lines)), "routed_qwen"

    if page_type == "reference":
        return dedup_lines("\n".join(glm_lines)), "routed_glm_flagged"

    # Body: line-level alignment
    matcher = SequenceMatcher(None, qwen_lines, glm_lines)
    merged: List[str] = []
    qwen_kept = 0
    glm_kept = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            merged.extend(qwen_lines[i1:i2])
            qwen_kept += i2 - i1
        elif tag == "replace":
            q_block = qwen_lines[i1:i2]
            g_block = glm_lines[j1:j2]
            if sum(len(l) for l in q_block) >= sum(len(l) for l in g_block):
                merged.extend(q_block)
                qwen_kept += i2 - i1
            else:
                merged.extend(g_block)
                glm_kept += j2 - j1
        elif tag == "delete":
            merged.extend(qwen_lines[i1:i2])
            qwen_kept += i2 - i1
        elif tag == "insert":
            merged.extend(glm_lines[j1:j2])
            glm_kept += j2 - j1

    result = dedup_lines("\n".join(merged))
    source = f"merged_qwen{qwen_kept}_glm{glm_kept}"
    return result, source


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------


def run(config: Config) -> Dict[str, int]:
    """Run smart merge over all pages, writing to ``pages_merged/``."""
    project = config.project_dir
    qwen_dir = project / "ocr_qwen"
    glm_dir = project / "ocr_glm"
    out_dir = ensure_dir(project / "pages_merged")

    stats: Dict[str, int] = Counter()
    total_qwen_chars = 0
    total_glm_chars = 0
    total_merged_chars = 0

    for glm_path in sorted(glm_dir.glob("page_*.txt")):
        stem = glm_path.stem
        qwen_path = qwen_dir / f"{stem}.txt"
        out_path = out_dir / f"{stem}.txt"

        if config.arbitration.resume and out_path.exists():
            continue

        qwen_raw = read_text(qwen_path)
        glm_raw = read_text(glm_path)

        qwen_text = normalize_qwen(qwen_raw)
        glm_text = normalize_glm(glm_raw)

        page_type = classify(qwen_text if qwen_text else glm_text)
        stats[page_type] += 1

        merged_text, source = align_and_merge(qwen_text, glm_text, page_type)
        stats[source] += 1

        total_qwen_chars += len(qwen_text)
        total_glm_chars += len(glm_text)
        total_merged_chars += len(merged_text)

        write_text(out_path, merged_text)

    merged_total = sum(v for k, v in stats.items() if k not in ("body", "toc", "reference"))
    summary = {
        "pages_processed": merged_total,
        "classification": {k: v for k, v in stats.items() if k in ("body", "toc", "reference")},
        "merge_strategy": {k: v for k, v in stats.items() if k not in ("body", "toc", "reference")},
        "qwen_chars": total_qwen_chars,
        "glm_chars": total_glm_chars,
        "merged_chars": total_merged_chars,
    }
    write_json(project / "merge_stats.json", summary)
    return dict(stats)
