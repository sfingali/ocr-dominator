"""Stage 3 — disagreement detection between the two OCR transcripts.

Compares Qwen and GLM output for each page using ``difflib.SequenceMatcher``
and classifies the differences by kind (named entity, URL, numeric,
structural). Pages whose transcripts are substantively different are flagged
for Gemini arbitration; pages that agree pass straight through keeping the
longer (more complete) transcript.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List

from .config import Config
from .utils import ensure_dir, list_pages, read_text, write_json

# Multi-word capitalized names, e.g. "Ada Lovelace", "New York Times".
NAMED_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)+\b")
URL_RE = re.compile(r"https?://[^\s)>\]]+|www\.[^\s)>\]]+", re.IGNORECASE)
NUMBER_RE = re.compile(r"\d[\d,\.]*\d|\d")


@dataclass
class PageDisagreement:
    """Summary of how two transcripts differ for one page."""

    page: str
    similarity: float
    agree: bool
    qwen_chars: int
    glm_chars: int
    named_entity_diffs: List[str] = field(default_factory=list)
    url_diffs: List[str] = field(default_factory=list)
    numeric_diffs: List[str] = field(default_factory=list)
    structural_diffs: Dict[str, int] = field(default_factory=dict)
    # Ordered, paired disagreement locations: {"kind", "qwen", "glm"}.
    spans: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "page": self.page,
            "similarity": round(self.similarity, 4),
            "agree": self.agree,
            "qwen_chars": self.qwen_chars,
            "glm_chars": self.glm_chars,
            "named_entity_diffs": self.named_entity_diffs,
            "url_diffs": self.url_diffs,
            "numeric_diffs": self.numeric_diffs,
            "structural_diffs": self.structural_diffs,
            "spans": self.spans,
        }


def _set_diff(pattern: re.Pattern, a: str, b: str) -> List[str]:
    """Return tokens present in exactly one of ``a``/``b`` for ``pattern``."""
    sa = set(pattern.findall(a))
    sb = set(pattern.findall(b))
    return sorted(sa.symmetric_difference(sb))


def _classify_fragment(text: str) -> str:
    """Bucket a disputed fragment into the most specific category it matches."""
    if URL_RE.search(text):
        return "url"
    if NAMED_ENTITY_RE.search(text):
        return "named_entity"
    if NUMBER_RE.search(text):
        return "numeric"
    return "structural"


def disputed_spans(a: str, b: str, max_spans: int = 40) -> List[Dict[str, str]]:
    """Return ordered, paired disagreement locations between ``a`` and ``b``.

    Uses :class:`difflib.SequenceMatcher` opcodes so each entry captures the
    Qwen fragment and the corresponding GLM fragment for one contiguous
    disagreement, e.g. ``{"kind": "numeric", "qwen": "$4,500", "glm": "$4,800"}``.
    Purely whitespace differences are ignored, and the list is capped at
    ``max_spans`` to keep prompts and API payloads bounded.
    """
    spans: List[Dict[str, str]] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b).get_opcodes():
        if tag == "equal":
            continue
        qtext = a[i1:i2].strip()
        gtext = b[j1:j2].strip()
        if not qtext and not gtext:
            continue
        spans.append({
            "kind": _classify_fragment(qtext or gtext),
            "qwen": qtext,
            "glm": gtext,
        })
        if len(spans) >= max_spans:
            break
    return spans


def _structural_diffs(a: str, b: str) -> Dict[str, int]:
    a_lines = a.splitlines()
    b_lines = b.splitlines()
    a_paras = [p for p in re.split(r"\n\s*\n", a) if p.strip()]
    b_paras = [p for p in re.split(r"\n\s*\n", b) if p.strip()]
    return {
        "qwen_lines": len(a_lines),
        "glm_lines": len(b_lines),
        "line_delta": abs(len(a_lines) - len(b_lines)),
        "qwen_paragraphs": len(a_paras),
        "glm_paragraphs": len(b_paras),
        "paragraph_delta": abs(len(a_paras) - len(b_paras)),
    }


def compare_page(page: str, qwen_text: str, glm_text: str,
                 agree_threshold: float = 0.97) -> PageDisagreement:
    """Classify the disagreements between two transcripts of one page.

    ``agree`` is True when overall similarity is high AND no named-entity, URL,
    or numeric token differs — those categories are semantically important
    enough that even a single difference warrants arbitration.
    """
    similarity = SequenceMatcher(None, qwen_text, glm_text).ratio()

    ne = _set_diff(NAMED_ENTITY_RE, qwen_text, glm_text)
    urls = _set_diff(URL_RE, qwen_text, glm_text)
    nums = _set_diff(NUMBER_RE, qwen_text, glm_text)
    struct = _structural_diffs(qwen_text, glm_text)

    agree = (
        similarity >= agree_threshold
        and not ne
        and not urls
        and not nums
    )

    return PageDisagreement(
        page=page,
        similarity=similarity,
        agree=agree,
        qwen_chars=len(qwen_text),
        glm_chars=len(glm_text),
        named_entity_diffs=ne,
        url_diffs=urls,
        numeric_diffs=nums,
        structural_diffs=struct,
        spans=disputed_spans(qwen_text, glm_text),
    )


def detect(config: Config) -> Dict[str, PageDisagreement]:
    """Run disagreement detection over all pages.

    Writes ``diff_reports/disagreements.json`` and returns a mapping of page
    stem to :class:`PageDisagreement`.
    """
    project = config.project_dir
    qwen_dir = project / "ocr_qwen"
    glm_dir = project / "ocr_glm"
    reports_dir = ensure_dir(project / "diff_reports")

    qwen_pages = list_pages(qwen_dir, "txt")
    results: Dict[str, PageDisagreement] = {}

    for qwen_path in qwen_pages:
        stem = qwen_path.stem
        qwen_text = read_text(qwen_path)
        glm_text = read_text(glm_dir / f"{stem}.txt")
        results[stem] = compare_page(stem, qwen_text, glm_text)

    payload = {
        "pages": {stem: d.to_dict() for stem, d in results.items()},
        "disputed": sorted(stem for stem, d in results.items() if not d.agree),
        "agreed": sorted(stem for stem, d in results.items() if d.agree),
    }
    write_json(reports_dir / "disagreements.json", payload)
    return results
