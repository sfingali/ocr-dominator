"""Tests for OCR Dominator's safety-critical logic (no network required)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

from click.testing import CliRunner
from PIL import Image

from ocr_dominator import merge_corpus, quality_check, verify
from ocr_dominator.cli import cli
from ocr_dominator.config import ArbitrationConfig, load_config
from ocr_dominator.diff_detect import compare_page
from ocr_dominator.gemini_arb import (
    HUMAN_REVIEW_STATUSES,
    NEEDS_HUMAN_STATUSES,
    STATUS_AMBIGUOUS,
    STATUS_APPLIED,
    STATUS_LOW_SIMILARITY,
    STATUS_MISSING_TYPE,
    STATUS_NOOP,
    STATUS_NOT_IN_ANY_SOURCE,
    STATUS_NOT_IN_BASE,
    STATUS_TOO_LONG,
    apply_corrections,
    arbitrate,
)
from ocr_dominator.gpu_deploy import render_chunk_runner_script
from ocr_dominator.pdf_ingest import page_filename
from ocr_dominator.review_gui.app import (
    NEEDS_HUMAN_STATUSES as GUI_NEEDS_HUMAN_STATUSES,
)

ARB = ArbitrationConfig(min_similarity=0.15, max_correction_length=500)


def _statuses(outcomes):
    return [o.status for o in outcomes]


def _make_config(tmp_path: Path, *, resume: bool = False) -> object:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        f"project_name: test_proj\n"
        f"pdf_path: {tmp_path / 'book.pdf'}\n"
        f"output_root: {tmp_path / 'output'}\n"
        f"arbitration:\n"
        f"  resume: {'true' if resume else 'false'}\n",
        encoding="utf-8",
    )
    return load_config(cfg_file)


def test_missing_type_rejected():
    corrs = [{"span": "teh", "correct": "the"}]  # no "type"
    base = "teh cat"
    text, outcomes = apply_corrections(
        base, base, base, corrs, ARB.min_similarity, ARB.max_correction_length
    )
    assert _statuses(outcomes) == [STATUS_MISSING_TYPE]
    assert text == base  # unchanged


def test_valid_correction_applied():
    base = "the quik brown fox"
    corrs = [{"type": "correction", "span": "quik", "correct": "quick"}]
    text, outcomes = apply_corrections(
        base, base, "", corrs, ARB.min_similarity, ARB.max_correction_length
    )
    assert _statuses(outcomes) == [STATUS_APPLIED]
    assert text == "the quick brown fox"


def test_right_to_left_splice_preserves_offsets():
    # Two edits of different lengths; applied right-to-left must both land.
    base = "aaa BBB ccc DDD eee"
    corrs = [
        {"type": "correction", "span": "BBB", "correct": "B"},
        {"type": "correction", "span": "DDD", "correct": "DELTA-DELTA"},
    ]
    text, outcomes = apply_corrections(
        base, base, "", corrs, ARB.min_similarity, ARB.max_correction_length
    )
    assert all(o.status == STATUS_APPLIED for o in outcomes)
    assert text == "aaa B ccc DELTA-DELTA eee"


def test_span_not_in_any_source_rejected():
    base = "hello world"
    corrs = [{"type": "correction", "span": "zzz", "correct": "yyy"}]
    text, outcomes = apply_corrections(
        base, base, base, corrs, ARB.min_similarity, ARB.max_correction_length
    )
    assert _statuses(outcomes) == [STATUS_NOT_IN_ANY_SOURCE]
    assert text == base


def test_span_in_other_model_but_not_base_rejected():
    base = "hello world"
    qwen = "hello world"
    glm = "hallo wörld"
    corrs = [{"type": "correction", "span": "wörld", "correct": "world"}]
    text, outcomes = apply_corrections(
        base, qwen, glm, corrs, ARB.min_similarity, ARB.max_correction_length
    )
    assert _statuses(outcomes) == [STATUS_NOT_IN_BASE]
    assert text == base


def test_ambiguous_span_rejected():
    base = "cat cat cat"
    corrs = [{"type": "correction", "span": "cat", "correct": "dog"}]
    text, outcomes = apply_corrections(
        base, base, "", corrs, ARB.min_similarity, ARB.max_correction_length
    )
    assert _statuses(outcomes) == [STATUS_AMBIGUOUS]
    assert text == base


def test_noop_rejected():
    base = "same text"
    corrs = [{"type": "correction", "span": "same", "correct": "same"}]
    _, outcomes = apply_corrections(
        base, base, "", corrs, ARB.min_similarity, ARB.max_correction_length
    )
    assert _statuses(outcomes) == [STATUS_NOOP]


def test_too_long_rejected():
    base = "x marks"
    arb = ArbitrationConfig(min_similarity=0.0, max_correction_length=3)
    corrs = [{"type": "correction", "span": "x", "correct": "xxxxxxxx"}]
    _, outcomes = apply_corrections(
        base, base, "", corrs, arb.min_similarity, arb.max_correction_length
    )
    assert _statuses(outcomes) == [STATUS_TOO_LONG]


def test_low_similarity_rejected():
    base = "abcdef ghijkl"
    arb = ArbitrationConfig(min_similarity=0.9, max_correction_length=500)
    corrs = [{"type": "correction", "span": "abcdef", "correct": "ZZZZZZ"}]
    _, outcomes = apply_corrections(
        base, base, "", corrs, arb.min_similarity, arb.max_correction_length
    )
    assert _statuses(outcomes) == [STATUS_LOW_SIMILARITY]


def test_frozen_base_not_mutated():
    base = "the quik fox"
    original = base
    corrs = [{"type": "correction", "span": "quik", "correct": "quick"}]
    apply_corrections(
        base, base, "", corrs, ARB.min_similarity, ARB.max_correction_length
    )
    assert base == original  # local string unchanged


def test_compare_page_detects_differences():
    q = "The White House in 2001 at http://a.com"
    g = "The Vhite House in 2011 at http://b.com"
    diff = compare_page("page_001", q, g)
    assert diff.agree is False
    assert diff.url_diffs
    assert diff.numeric_diffs


def test_compare_page_agreement_not_disputed():
    text = "Identical line one.\nIdentical line two."
    diff = compare_page("page_002", text, text)
    assert diff.agree is True
    assert diff.similarity == 1.0


def test_config_env_substitution(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_SECRET_KEY", "super-secret")
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "project_name: t\n"
        "pdf_path: ./x.pdf\n"
        "gemini:\n"
        "  api_key: ${MY_SECRET_KEY}\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.gemini.api_key == "super-secret"
    assert cfg.project_name == "t"


def test_config_env_default(tmp_path):
    os.environ.pop("UNSET_VAR_XYZ", None)
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "project_name: ${UNSET_VAR_XYZ:-fallback}\npdf_path: ./x.pdf\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.project_name == "fallback"


def test_config_min_similarity_default_aligned(tmp_path):
    cfg = _make_config(tmp_path)
    assert cfg.arbitration.min_similarity == ArbitrationConfig.min_similarity == 0.50


def test_page_filename_and_human_review_statuses():
    assert page_filename(1) == "page_001"
    assert page_filename(12, "png") == "page_012.png"
    assert len(HUMAN_REVIEW_STATUSES) == 5
    assert NEEDS_HUMAN_STATUSES == HUMAN_REVIEW_STATUSES
    assert GUI_NEEDS_HUMAN_STATUSES == HUMAN_REVIEW_STATUSES


def test_arbitrate_uses_pages_merged_when_agreed(tmp_path):
    cfg = _make_config(tmp_path)
    proj = cfg.project_dir
    (proj / "pages").mkdir(parents=True)
    (proj / "pages" / "page_001.png").write_bytes(b"png")
    (proj / "ocr_qwen").mkdir()
    (proj / "ocr_glm").mkdir()
    (proj / "pages_merged").mkdir()

    raw = "Line one.\nLine two."
    (proj / "ocr_qwen" / "page_001.txt").write_text(raw, encoding="utf-8")
    (proj / "ocr_glm" / "page_001.txt").write_text(raw, encoding="utf-8")
    (proj / "pages_merged" / "page_001.txt").write_text(
        "Merged normalized text.", encoding="utf-8"
    )

    stats = arbitrate(cfg)
    assert stats["pages_agreed"] == 1
    assert (proj / "pages_final" / "page_001.txt").read_text(encoding="utf-8") == (
        "Merged normalized text."
    )
    report = json.loads(
        (proj / "arbitration_reports" / "page_001.json").read_text(encoding="utf-8")
    )
    assert report["base_label"] == "merged"


def test_quality_check_validates_pages_final(tmp_path):
    cfg = _make_config(tmp_path)
    proj = cfg.project_dir
    (proj / "ocr_qwen").mkdir(parents=True)
    (proj / "ocr_glm").mkdir()
    (proj / "pages_final").mkdir()

    broken_ref = (
        "https://example.com/1\n"
        "https://example.com/2\n"
        "https://example.com/3\n"
        "https://example.com/4\n"
        "https://example.com/5\n"
        "https://example.com/6\n"
        "http:/broken-single-slash.example"
    )
    clean_ref = broken_ref.replace("http:/broken", "https://fixed")

    # Raw Qwen has broken URL, but pages_final has fixed URL -> 0 ref issues.
    (proj / "ocr_qwen" / "page_001.txt").write_text(broken_ref, encoding="utf-8")
    (proj / "ocr_glm" / "page_001.txt").write_text(clean_ref, encoding="utf-8")
    (proj / "pages_final" / "page_001.txt").write_text(clean_ref, encoding="utf-8")

    report_path = Path(quality_check.run(cfg))
    report_text = report_path.read_text(encoding="utf-8")
    assert "Reference issues: 0" in report_text

    # Now put broken URL in pages_final -> must be detected without double page_ prefix.
    (proj / "pages_final" / "page_001.txt").write_text(broken_ref, encoding="utf-8")
    report_text = Path(quality_check.run(cfg)).read_text(encoding="utf-8")
    assert "Reference issues: 1" in report_text
    assert "page_page_" not in report_text
    assert "page_001 line 6" in report_text


def test_verify_and_merge_corpus_offline(tmp_path):
    cfg = _make_config(tmp_path)
    proj = cfg.project_dir
    (proj / "pages_final").mkdir(parents=True)
    (proj / "arbitration_reports").mkdir(parents=True)

    (proj / "pages_final" / "page_001.txt").write_text(
        "the quick brown fox", encoding="utf-8"
    )
    (proj / "arbitration_reports" / "page_001.json").write_text(
        json.dumps(
            {
                "page": "page_001",
                "verdict": "qwen",
                "corrections": [
                    {"span": "quik", "correct": "quick", "status": STATUS_APPLIED},
                    {"span": "cat", "correct": "dog", "status": STATUS_AMBIGUOUS},
                ],
            }
        ),
        encoding="utf-8",
    )

    v_res = verify.run(cfg)
    assert v_res.ok is True
    assert v_res.checked_corrections == 1

    summary = merge_corpus.run(cfg)
    assert summary["pages_total"] == 1
    assert summary["corrections_applied"] == 1
    assert summary["review_page_count"] == 1
    assert (proj / "full_text.txt").read_text(encoding="utf-8") == "the quick brown fox"


def test_gpu_deploy_tile_boundary_and_image_extension(tmp_path, monkeypatch):
    pages_dir = tmp_path / "book.v1" / "pages"
    out_dir = tmp_path / "out"
    pages_dir.mkdir(parents=True)
    chunk_file = pages_dir / "chunk_1.txt"
    chunk_file.write_text("page_001.jpg\n", encoding="utf-8")
    Image.new("RGB", (1500, 1850), color="white").save(pages_dir / "page_001.jpg")

    script = render_chunk_runner_script(
        vllm_url="http://localhost:8000/v1/chat/completions",
        chunk_file=str(chunk_file),
        pages_dir=str(pages_dir),
        out_dir=str(out_dir),
    )

    runner_path = tmp_path / "chunk_runner.py"
    runner_path.write_text(script, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("chunk_runner", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Geometry that previously triggered an infinite loop (h - tile_h <= prev_y).
    for dims in [(1500, 1850), (1500, 1000), (1500, 2000), (1500, 200)]:
        img = Image.new("RGB", dims, color="white")
        tiles = mod.tile_page(img)
        assert tiles, f"expected non-empty tiles for {dims}"
        ys = [y for y, _ in tiles]
        assert ys == sorted(ys)
        assert ys[0] == 0
        last_y, last_tile = tiles[-1]
        assert last_y + last_tile.size[1] == dims[1]

    # Verify main() resolves page_001.jpg even when PAGES_DIR contains a dot.
    monkeypatch.setattr(mod, "ocr_tile", lambda tile, retries=3: "Sample extracted text " * 4)
    mod.main()
    out_txt = out_dir / "page_001.txt"
    assert out_txt.exists()
    assert "Sample extracted text" in out_txt.read_text(encoding="utf-8")


def test_cli_help():
    runner = CliRunner()
    res = runner.invoke(cli, ["--help"])
    assert res.exit_code == 0
    assert "OCR Dominator" in res.output
