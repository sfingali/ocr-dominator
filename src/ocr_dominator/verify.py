"""Post-arbitration verification.

Reads back every final page and confirms that every correction which claims
``applied`` actually appears in the output text. Any discrepancy is flagged —
this is the last line of defense against silent corruption in the splice logic.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

from .config import Config
from .gemini_arb import STATUS_APPLIED
from .pdf_ingest import page_filename


@dataclass
class VerificationIssue:
    page: int
    span: str
    correct: str
    reason: str

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class VerificationResult:
    checked_pages: int = 0
    checked_corrections: int = 0
    issues: List[VerificationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> Dict:
        return {
            "checked_pages": self.checked_pages,
            "checked_corrections": self.checked_corrections,
            "issue_count": len(self.issues),
            "ok": self.ok,
            "issues": [i.to_dict() for i in self.issues],
        }


def run(config: Config) -> VerificationResult:
    """Verify every ``applied`` correction is present in its final page text.

    Returns:
        A :class:`VerificationResult`; also written to
        ``arbitration_reports/verification.json``.
    """
    project = config.project_dir
    reports_dir = project / "arbitration_reports"
    final_dir = project / "pages_final"

    result = VerificationResult()

    for report_path in sorted(reports_dir.glob("page_*.json")):
        page = int(report_path.stem.split("_")[1])
        report = json.loads(report_path.read_text(encoding="utf-8"))
        final_path = final_dir / f"{page_filename(page)}.txt"
        final_text = final_path.read_text(encoding="utf-8") if final_path.exists() else ""

        result.checked_pages += 1
        for corr in report.get("corrections", []):
            if corr.get("status") != STATUS_APPLIED:
                continue
            result.checked_corrections += 1
            correct = corr.get("correct", "")
            if correct and correct not in final_text:
                result.issues.append(
                    VerificationIssue(
                        page=page,
                        span=corr.get("span", ""),
                        correct=correct,
                        reason="applied replacement text not found in final page",
                    )
                )

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "verification.json").write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result
