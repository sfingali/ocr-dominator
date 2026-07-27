"""Flask application for human review of arbitrated pages.

Serves a dark-themed, dependency-light UI (vanilla HTML/CSS/JS) that shows, for
each arbitrated page: the page image, both OCR outputs, the final arbitrated
text, and every correction with its status. A reviewer can accept, reject, or
edit each correction and save the human-approved text back to ``pages_final``.

Human decisions are persisted to ``human_review/review_state.json`` so review
progress survives restarts. The original arbitration reports are never mutated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from flask import Flask, abort, jsonify, render_template, request, send_file

NEEDS_HUMAN_STATUSES = {"skipped_not_in_base", "skipped_not_in_any_source"}


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _page_num(stem: str) -> int:
    return int(stem.split("_")[1])


def _derive_counts(corrections: list) -> dict:
    """Derive a status→count summary from a list of correction outcomes."""
    counts: dict = {}
    for c in corrections:
        status = c.get("status", "unknown")
        counts[status] = counts.get(status, 0) + 1
    return counts


def create_app(project_dir: Path) -> Flask:
    """Build the Flask app bound to a specific project output directory."""
    project_dir = Path(project_dir).resolve()
    if not project_dir.exists():
        raise FileNotFoundError(f"Project directory not found: {project_dir}")

    reports_dir = project_dir / "arbitration_reports"
    final_dir = project_dir / "pages_final"
    pages_dir = project_dir / "pages"
    qwen_dir = project_dir / "ocr_qwen"
    glm_dir = project_dir / "ocr_glm"
    diff_reports_dir = project_dir / "diff_reports"
    review_dir = project_dir / "human_review"
    review_dir.mkdir(parents=True, exist_ok=True)
    state_path = review_dir / "review_state.json"

    app = Flask(__name__)

    # ------------------------------------------------------------------ state
    def load_state() -> Dict:
        if state_path.exists():
            return json.loads(state_path.read_text(encoding="utf-8"))
        return {}

    def save_state(state: Dict) -> None:
        state_path.write_text(
            json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def find_image(page: int) -> Optional[Path]:
        if not pages_dir.exists():
            return None
        for candidate in sorted(pages_dir.glob(f"page_{page:03d}.*")):
            return candidate
        return None

    def diff_for_page(page: int) -> Dict:
        """Return the diff_detect classification for one page, or ``{}``.

        Reads ``diff_reports/disagreements.json`` on demand so the highlight
        data (similarity, per-category token diffs, and the ordered
        Qwen-vs-GLM ``spans``) can be surfaced to the frontend.
        """
        report = diff_reports_dir / "disagreements.json"
        if not report.exists():
            return {}
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
        return data.get("pages", {}).get(f"page_{page:03d}", {})

    def review_page_numbers() -> List[int]:
        if not reports_dir.exists():
            return []
        nums = [
            _page_num(p.stem)
            for p in reports_dir.glob("page_*.json")
            if p.stem.startswith("page_")
        ]
        return sorted(nums)

    # ------------------------------------------------------------------ routes
    @app.route("/")
    def index():  # type: ignore[no-untyped-def]
        return render_template("index.html", project_name=project_dir.name)

    @app.route("/api/pages")
    def api_pages():  # type: ignore[no-untyped-def]
        state = load_state()
        pages = []
        for page in review_page_numbers():
            report = json.loads((reports_dir / f"page_{page:03d}.json").read_text("utf-8"))
            corrections = report.get("corrections", [])
            needs_human = any(
                c.get("status") in NEEDS_HUMAN_STATUSES for c in corrections
            )
            pstate = state.get(str(page), {})
            pages.append(
                {
                    "page": page,
                    "verdict": report.get("verdict"),
                    "correction_count": len(corrections),
                    "applied_count": sum(
                        1 for c in corrections if c.get("status") == "applied"
                    ),
                    "needs_human": needs_human,
                    "reviewed": bool(pstate.get("reviewed")),
                }
            )
        reviewed = sum(1 for p in pages if p["reviewed"])
        return jsonify(
            {
                "project": project_dir.name,
                "pages": pages,
                "total": len(pages),
                "reviewed": reviewed,
            }
        )

    @app.route("/api/page/<int:page>")
    def api_page(page: int):  # type: ignore[no-untyped-def]
        report_path = reports_dir / f"page_{page:03d}.json"
        if not report_path.exists():
            abort(404, description="no arbitration report for this page")
        report = json.loads(report_path.read_text("utf-8"))
        state = load_state().get(str(page), {})
        final_text = state.get("final_text")
        if final_text is None:
            final_text = _read(final_dir / f"page_{page:03d}.txt")
        return jsonify(
            {
                "page": page,
                "verdict": report.get("verdict"),
                "base_label": report.get("base_label"),
                "arb_base_label": report.get("arb_base_label", report.get("base_label")),
                "qwen": _read(qwen_dir / f"page_{page:03d}.txt"),
                "glm": _read(glm_dir / f"page_{page:03d}.txt"),
                "final": final_text,
                "corrections": report.get("corrections", []),
                "counts": _derive_counts(report.get("corrections", [])),
                "diff": diff_for_page(page),
                "error": report.get("error"),
                "has_image": find_image(page) is not None,
                "reviewed": bool(state.get("reviewed")),
                "decisions": state.get("decisions", {}),
            }
        )

    @app.route("/image/<int:page>")
    def image(page: int):  # type: ignore[no-untyped-def]
        img = find_image(page)
        if img is None:
            abort(404)
        return send_file(img)

    @app.route("/api/review/<int:page>", methods=["POST"])
    def api_review(page: int):  # type: ignore[no-untyped-def]
        payload = request.get_json(force=True, silent=True) or {}
        final_text = payload.get("final_text")
        decisions = payload.get("decisions", {})
        reviewed = bool(payload.get("reviewed", True))

        if final_text is None:
            abort(400, description="final_text is required")

        # Persist the human-approved text back to pages_final.
        final_dir.mkdir(parents=True, exist_ok=True)
        (final_dir / f"page_{page:03d}.txt").write_text(final_text, encoding="utf-8")

        state = load_state()
        state[str(page)] = {
            "reviewed": reviewed,
            "final_text": final_text,
            "decisions": decisions,
        }
        save_state(state)
        return jsonify({"ok": True, "page": page, "reviewed": reviewed})

    return app
