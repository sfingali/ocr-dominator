"""Stage 4 — Gemini arbitration of disputed pages, with strict safety.

The design principle here is that a corrector which hallucinates is *worse*
than no corrector. Every correction Gemini proposes must survive a battery of
validations before it is allowed to mutate the text, and every correction —
applied or not — is logged with exactly one machine-readable outcome.

The correction-application logic (:func:`apply_corrections`) is deliberately
pure and side-effect free so it can be unit-tested without any network access.
"""

from __future__ import annotations

import base64
import json
import time
from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import requests

from .config import Config, ModelConfig
from .diff_detect import detect
from .utils import ensure_dir, list_pages, read_json, read_text, write_json, write_text

# ---------------------------------------------------------------------------
# Correction outcome status codes
# ---------------------------------------------------------------------------
STATUS_APPLIED = "applied"
STATUS_NOT_IN_ANY_SOURCE = "skipped_not_in_any_source"
STATUS_NOT_IN_BASE = "skipped_not_in_base"
STATUS_AMBIGUOUS = "skipped_ambiguous_location"
STATUS_EMPTY = "skipped_empty"
STATUS_NOOP = "skipped_noop"
STATUS_TOO_LONG = "skipped_too_long"
STATUS_LOW_SIMILARITY = "skipped_low_similarity"
STATUS_MISSING_TYPE = "rejected_missing_type"

# Outcomes that mean "Gemini found a real error we could not safely auto-fix"
# and therefore warrant human attention.
HUMAN_REVIEW_STATUSES = {
    STATUS_NOT_IN_BASE,
    STATUS_NOT_IN_ANY_SOURCE,
    STATUS_AMBIGUOUS,
    STATUS_LOW_SIMILARITY,
    STATUS_TOO_LONG,
}
NEEDS_HUMAN_STATUSES = HUMAN_REVIEW_STATUSES

GEMINI_PROMPT = (
    "You are an OCR arbitration judge. You are given an image of a single "
    "document page and two independent OCR transcriptions of it, labelled "
    "QWEN and GLM. Decide which transcription is more faithful to the image, "
    "and propose precise corrections for the winning transcription where it "
    "still disagrees with the image.\n\n"
    "Return ONLY valid JSON matching this schema exactly:\n"
    "{\n"
    '  "verdict": "qwen" | "glm" | "mixed",\n'
    '  "corrections": [\n'
    '    {"type": "correction", "span": "<exact wrong text copied verbatim '
    'from the chosen OCR output>", "correct": "<what the image actually '
    'says>"}\n'
    "  ]\n"
    "}\n\n"
    "Rules:\n"
    '- Every correction object MUST include "type": "correction".\n'
    "- The \"span\" MUST be copied verbatim from one of the OCR transcripts, "
    "long enough to be unique on the page.\n"
    "- Only propose a correction when the image clearly contradicts the OCR "
    "text. When both transcripts already match the image, return an empty "
    "corrections list.\n"
    "- If the page is illegible, set verdict to the model that has content and "
    "return empty corrections. Do NOT describe image quality.\n"
)

# JSON schema handed to Gemini for structured-output enforcement.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["qwen", "glm", "mixed"]},
        "corrections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["correction"]},
                    "span": {"type": "string"},
                    "correct": {"type": "string"},
                },
                "required": ["type", "span", "correct"],
            },
        },
    },
    "required": ["verdict", "corrections"],
}


# ---------------------------------------------------------------------------
# Pure correction-application logic (unit-testable, no network)
# ---------------------------------------------------------------------------
@dataclass
class CorrectionOutcome:
    """The recorded fate of one proposed correction."""

    span: str
    correct: str
    status: str
    start: int = -1
    end: int = -1
    similarity: float = 0.0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "span": self.span,
            "correct": self.correct,
            "status": self.status,
            "start": self.start,
            "end": self.end,
            "similarity": round(self.similarity, 4),
            "note": self.note,
            "applied": self.status == STATUS_APPLIED,
        }


def _span_in(text: str, span: str) -> bool:
    return span in text


def apply_corrections(
    base_text: str,
    qwen_text: str,
    glm_text: str,
    corrections: list[dict[str, Any]],
    min_similarity: float,
    max_correction_length: int,
) -> tuple[str, list[CorrectionOutcome]]:
    """Validate and apply corrections to a *frozen copy* of ``base_text``.

    Safety guarantees, enforced here and only here:

    * Any correction lacking ``"type": "correction"`` is rejected up front.
    * A correction's ``span`` must appear verbatim in at least one source
      (base/qwen/glm) and must appear in ``base_text`` to be applicable.
    * A ``span`` that occurs more than once in ``base_text`` is rejected as an
      ambiguous location.
    * Replacements longer than ``max_correction_length`` and replacements whose
      similarity to the span falls below ``min_similarity`` are rejected.
    * Valid edits are collected as ``(start, end, correct)`` and spliced
      **right-to-left** onto the frozen original so earlier offsets never
      shift under later edits.

    Returns the corrected text and the per-correction outcome list (input
    order preserved).
    """
    frozen = base_text  # never mutated; edits are computed against this
    outcomes: list[CorrectionOutcome] = []
    edits: list[tuple[int, int, str, int]] = []  # (start, end, correct, outcome_idx)

    for correction in corrections:
        # (a) Rigid type gate — reject before touching any text.
        if not isinstance(correction, dict) or correction.get("type") != "correction":
            outcomes.append(
                CorrectionOutcome(
                    span=str((correction or {}).get("span", "")) if isinstance(correction, dict) else "",
                    correct=str((correction or {}).get("correct", "")) if isinstance(correction, dict) else "",
                    status=STATUS_MISSING_TYPE,
                    note="missing or invalid 'type' field",
                )
            )
            continue

        span = str(correction.get("span", ""))
        correct = str(correction.get("correct", ""))

        # Empty span cannot be located.
        if not span:
            outcomes.append(CorrectionOutcome(span, correct, STATUS_EMPTY,
                                              note="empty span"))
            continue

        # No-op: nothing would change.
        if span == correct:
            outcomes.append(CorrectionOutcome(span, correct, STATUS_NOOP,
                                              note="span equals correct"))
            continue

        # Replacement length guard.
        if len(correct) > max_correction_length:
            outcomes.append(CorrectionOutcome(span, correct, STATUS_TOO_LONG,
                                              note=f"len(correct)={len(correct)}"))
            continue

        # Span must exist verbatim in at least one source.
        if not (_span_in(frozen, span) or _span_in(qwen_text, span)
                or _span_in(glm_text, span)):
            outcomes.append(CorrectionOutcome(span, correct, STATUS_NOT_IN_ANY_SOURCE,
                                              note="span not found in base/qwen/glm"))
            continue

        # Span must exist in the base text (that is what we splice).
        occurrences = frozen.count(span)
        if occurrences == 0:
            outcomes.append(CorrectionOutcome(span, correct, STATUS_NOT_IN_BASE,
                                              note="span present in another source but not in base"))
            continue

        # Ambiguous location — refuse to guess which occurrence to edit.
        if occurrences > 1:
            outcomes.append(CorrectionOutcome(span, correct, STATUS_AMBIGUOUS,
                                              note=f"{occurrences} occurrences in base"))
            continue

        similarity = SequenceMatcher(None, span, correct).ratio()
        if similarity < min_similarity:
            outcomes.append(CorrectionOutcome(span, correct, STATUS_LOW_SIMILARITY,
                                              similarity=similarity,
                                              note="span/correct too dissimilar"))
            continue

        # Valid. Record the edit; commit happens after all are validated.
        start = frozen.index(span)
        end = start + len(span)
        outcome = CorrectionOutcome(span, correct, STATUS_APPLIED, start=start,
                                    end=end, similarity=similarity)
        outcomes.append(outcome)
        edits.append((start, end, correct, len(outcomes) - 1))

    # Guard against two applied edits overlapping (spans that intersect on the
    # base). Keep the earliest, demote later overlappers to ambiguous.
    edits.sort(key=lambda e: e[0])
    accepted: list[tuple[int, int, str, int]] = []
    last_end = -1
    for start, end, correct, idx in edits:
        if start < last_end:
            outcomes[idx].status = STATUS_AMBIGUOUS
            outcomes[idx].note = "overlaps an earlier applied correction"
            continue
        accepted.append((start, end, correct, idx))
        last_end = end

    # Splice right-to-left on the frozen original.
    result = frozen
    for start, end, correct, _idx in sorted(accepted, key=lambda e: e[0], reverse=True):
        result = result[:start] + correct + result[end:]

    return result, outcomes


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------
class RateLimiter:
    """Sliding-window limiter enforcing at most ``rpm`` calls per minute.

    Records real call timestamps rather than sleeping a fixed amount, so bursts
    are throttled precisely to the configured requests-per-minute budget.
    """

    def __init__(self, rpm: int) -> None:
        self.rpm = max(0, int(rpm))
        self._calls: deque[float] = deque()

    def wait(self) -> None:
        if self.rpm <= 0:
            return
        now = time.monotonic()
        window = 60.0
        while self._calls and now - self._calls[0] >= window:
            self._calls.popleft()
        if len(self._calls) >= self.rpm:
            sleep_for = window - (now - self._calls[0])
            if sleep_for > 0:
                time.sleep(sleep_for)
            now = time.monotonic()
            while self._calls and now - self._calls[0] >= window:
                self._calls.popleft()
        self._calls.append(time.monotonic())


# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------
def _gemini_url(cfg: ModelConfig) -> str:
    if cfg.endpoint:
        return cfg.endpoint
    return (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{cfg.model}:generateContent"
    )


def _parse_gemini_json(data: dict[str, Any]) -> dict[str, Any]:
    """Extract and parse the model's JSON text from a generateContent body."""
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("Gemini returned no candidates")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if not text:
        raise ValueError("Gemini returned empty content")
    # Tolerate accidental markdown fences.
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    return json.loads(text)


def _format_disputed_spans(spans: list[dict[str, str]] | None,
                           max_spans: int = 40) -> str:
    """Render diff-detected disagreements as a focused prompt section.

    Turns the structured span pairs from :mod:`diff_detect` into lines like
    ``- [numeric] QWEN says "$4,500" vs GLM says "$4,800"`` so Gemini spends its
    attention on the exact tokens the two transcripts disagree on rather than
    re-diffing the whole page itself. Returns an empty string when there is
    nothing to highlight.
    """
    if not spans:
        return ""
    lines: list[str] = []
    for span in spans[:max_spans]:
        qtext = span.get("qwen", "").strip()
        gtext = span.get("glm", "").strip()
        if not qtext and not gtext:
            continue
        kind = span.get("kind", "text")
        q_repr = repr(qtext) if qtext else "(nothing)"
        g_repr = repr(gtext) if gtext else "(nothing)"
        lines.append(f"- [{kind}] QWEN says {q_repr} vs GLM says {g_repr}")
    if not lines:
        return ""
    return (
        "\n=== DISPUTED TOKENS (resolve each against the image) ===\n"
        "These are the exact spans where the two transcripts disagree. For each, "
        "decide what the image actually says.\n" + "\n".join(lines) + "\n"
    )


def call_gemini(
    image_path: Path,
    qwen_text: str,
    glm_text: str,
    cfg: ModelConfig,
    truncation: int,
    image_format: str,
    limiter: RateLimiter | None = None,
    disputed_spans: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Send one page to Gemini and return the parsed verdict dict.

    Raises :class:`RuntimeError` if every retry attempt fails.
    """
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    mime = "image/png" if image_format.lower() == "png" else f"image/{image_format.lower()}"

    user_text = (
        f"{GEMINI_PROMPT}\n\n"
        f"=== QWEN ===\n{qwen_text[:truncation]}\n\n"
        f"=== GLM ===\n{glm_text[:truncation]}\n"
        f"{_format_disputed_spans(disputed_spans)}"
    )

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": user_text},
                    {"inline_data": {"mime_type": mime, "data": b64}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": cfg.temperature,
            "maxOutputTokens": cfg.max_tokens,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }

    headers = {"Content-Type": "application/json"}
    params = {}
    if cfg.api_key:
        # Prefer header auth; also pass as query param for compatibility.
        headers["x-goog-api-key"] = cfg.api_key
        params["key"] = cfg.api_key

    url = _gemini_url(cfg)
    last_error: Exception | None = None
    if cfg.retries < 1:
        raise RuntimeError(
            f"GLM/Gemini call: retries must be >= 1, got {cfg.retries}"
        )
    for attempt in range(1, cfg.retries + 1):
        try:
            if limiter is not None:
                limiter.wait()
            resp = requests.post(url, json=payload, headers=headers,
                                 params=params, timeout=cfg.timeout)
            if resp.status_code == 429:
                raise requests.HTTPError("429 rate limited")
            resp.raise_for_status()
            return _parse_gemini_json(resp.json())
        except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < cfg.retries:
                time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(
        f"Gemini arbitration failed for {image_path.name} after "
        f"{cfg.retries} attempts: {last_error}"
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _choose_base(qwen_text: str, glm_text: str) -> tuple[str, str]:
    """Return (base_text, base_label): the longer, more complete transcript."""
    if len(glm_text) > len(qwen_text):
        return glm_text, "glm"
    return qwen_text, "qwen"


def _write_report(reports_dir: Path, stem: str, report: dict[str, Any]) -> None:
    write_json(reports_dir / f"{stem}.json", report)


def arbitrate(config: Config) -> dict[str, Any]:
    """Run disagreement detection + Gemini arbitration over all pages.

    Agreed pages pass through with the longer transcript. Disputed pages are
    sent to Gemini and corrected under the safety guarantees. Writes an
    arbitration report and a final text file per page. Returns aggregate stats.
    """
    project = config.project_dir
    pages_dir = project / "pages"
    qwen_dir = project / "ocr_qwen"
    glm_dir = project / "ocr_glm"
    merged_dir = project / "pages_merged"
    reports_dir = ensure_dir(project / "arbitration_reports")
    final_dir = ensure_dir(project / "pages_final")

    disagreements = detect(config)
    limiter = RateLimiter(config.gemini.rate_limit_rpm)

    # Load human review state to guard against overwriting reviewed pages.
    review_state_path = project / "human_review" / "review_state.json"
    reviewed_pages: set = set()
    if review_state_path.exists():
        try:
            rs = json.loads(review_state_path.read_text("utf-8"))
            reviewed_pages = {
                k for k, v in rs.items() if isinstance(v, dict) and v.get("reviewed")
            }
        except (json.JSONDecodeError, OSError):
            pass

    stats: dict[str, Any] = {
        "pages_total": 0,
        "pages_agreed": 0,
        "pages_disputed": 0,
        "pages_arbitrated": 0,
        "corrections_proposed": 0,
        "corrections_applied": 0,
        "corrections_skipped": 0,
        "skips_by_reason": {},
        "human_review_pages": [],
        "errors": {},
    }

    image_pages = list_pages(pages_dir, config.pdf.image_format)

    for image_path in image_pages:
        stem = image_path.stem
        stats["pages_total"] += 1

        final_path = final_dir / f"{stem}.txt"
        report_path = reports_dir / f"{stem}.json"

        # Resume: skip pages already fully processed.
        if config.arbitration.resume and final_path.exists() and report_path.exists():
            report = read_json(report_path, {})
            _accumulate(stats, report)
            continue

        qwen_text = read_text(qwen_dir / f"{stem}.txt")
        glm_text = read_text(glm_dir / f"{stem}.txt")
        merged_text = read_text(merged_dir / f"{stem}.txt")
        has_merged = bool(merged_text.strip())
        base_text, base_label = _choose_base(qwen_text, glm_text)

        disagreement = disagreements.get(stem)
        agree = disagreement.agree if disagreement else (qwen_text == glm_text)

        if agree:
            stats["pages_agreed"] += 1
            agreed_text = merged_text if has_merged else base_text
            agreed_label = "merged" if has_merged else base_label
            report = {
                "page": stem,
                "arbitrated": False,
                "verdict": agreed_label,
                "base_label": agreed_label,
                "base_chars": len(agreed_text),
                "final_chars": len(agreed_text),
                "corrections": [],
                "note": (
                    "models agreed; used smart-merged transcript"
                    if has_merged
                    else "models agreed; kept longer transcript"
                ),
            }
            if stem not in reviewed_pages:
                write_text(final_path, agreed_text)
            _write_report(reports_dir, stem, report)
            _accumulate(stats, report)
            continue

        stats["pages_disputed"] += 1

        # Dispute — arbitrate with Gemini.
        try:
            verdict = call_gemini(
                image_path=image_path,
                qwen_text=qwen_text,
                glm_text=glm_text,
                cfg=config.gemini,
                truncation=config.arbitration.text_truncation,
                image_format=config.pdf.image_format,
                limiter=limiter,
                disputed_spans=disagreement.spans if disagreement else None,
            )
        except RuntimeError as exc:
            # Arbitration unavailable — fall back to merged (or base) text, flag it.
            stats["errors"][stem] = str(exc)
            fallback_text = merged_text if has_merged else base_text
            fallback_label = "merged" if has_merged else base_label
            report = {
                "page": stem,
                "arbitrated": False,
                "verdict": fallback_label,
                "base_label": fallback_label,
                "base_chars": len(fallback_text),
                "final_chars": len(fallback_text),
                "corrections": [],
                "error": str(exc),
                "note": (
                    "gemini call failed; kept smart-merged text"
                    if has_merged
                    else "gemini call failed; kept base text"
                ),
            }
            if stem not in reviewed_pages:
                write_text(final_path, fallback_text)
            _write_report(reports_dir, stem, report)
            _accumulate(stats, report)
            continue

        # Honor Gemini's verdict on which transcript to use as the base.
        # If the verdict-chosen transcript is shorter, fall back to the
        # longer one — never shrink coverage on Gemini's say-so alone.
        chosen_verdict = str(verdict.get("verdict", base_label)).lower()
        if chosen_verdict == "qwen":
            arb_base = qwen_text if len(qwen_text) >= len(glm_text) else glm_text
            arb_base_label = "qwen"
        elif chosen_verdict == "glm":
            arb_base = glm_text if len(glm_text) >= len(qwen_text) else qwen_text
            arb_base_label = "glm"
        else:  # "mixed" or unknown → smart-merged text when available, else longer
            arb_base = merged_text if has_merged else base_text
            arb_base_label = "merged" if has_merged else base_label

        corrections = verdict.get("corrections")
        if not isinstance(corrections, list):
            corrections = []

        final_text, outcomes = apply_corrections(
            base_text=arb_base,
            qwen_text=qwen_text,
            glm_text=glm_text,
            corrections=corrections,
            min_similarity=config.arbitration.min_similarity,
            max_correction_length=config.arbitration.max_correction_length,
        )

        report = {
            "page": stem,
            "arbitrated": True,
            "verdict": chosen_verdict,
            "base_label": base_label,
            "arb_base_label": arb_base_label,
            "base_chars": len(arb_base),
            "final_chars": len(final_text),
            "corrections": [o.to_dict() for o in outcomes],
        }
        if stem not in reviewed_pages:
            write_text(final_path, final_text)
        _write_report(reports_dir, stem, report)

        stats["pages_arbitrated"] += 1
        _accumulate(stats, report)

    stats["human_review_pages"] = sorted(set(stats["human_review_pages"]))
    write_json(project / "arbitration_stats.json", stats)
    return stats


def _accumulate(stats: dict[str, Any], report: dict[str, Any]) -> None:
    """Fold one page report's correction outcomes into the aggregate stats."""
    corrections = report.get("corrections", []) or []
    needs_human = False
    for c in corrections:
        stats["corrections_proposed"] += 1
        status = c.get("status", "")
        if status == STATUS_APPLIED:
            stats["corrections_applied"] += 1
        else:
            stats["corrections_skipped"] += 1
            stats["skips_by_reason"][status] = stats["skips_by_reason"].get(status, 0) + 1
            if status in HUMAN_REVIEW_STATUSES:
                needs_human = True
    if needs_human:
        stats["human_review_pages"].append(report.get("page", ""))
