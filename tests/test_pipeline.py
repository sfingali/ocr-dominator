"""Tests for OCR Dominator's safety-critical logic (no network required)."""

from __future__ import annotations

import os

from ocr_dominator.config import ArbitrationConfig, load_config
from ocr_dominator.diff_detect import analyze_page
from ocr_dominator.gemini_arb import (
    STATUS_AMBIGUOUS,
    STATUS_APPLIED,
    STATUS_LOW_SIM,
    STATUS_NOOP,
    STATUS_NOT_IN_ANY,
    STATUS_NOT_IN_BASE,
    STATUS_NO_TYPE,
    STATUS_TOO_LONG,
    apply_corrections,
)

ARB = ArbitrationConfig(min_similarity=0.15, max_correction_length=500)


def _statuses(outcomes):
    return [o.status for o in outcomes]


def test_missing_type_rejected():
    corrs = [{"span": "teh", "correct": "the"}]  # no "type"
    base = "teh cat"
    text, outcomes = apply_corrections(base, base, base, corrs, ARB)
    assert _statuses(outcomes) == [STATUS_NO_TYPE]
    assert text == base  # unchanged


def test_valid_correction_applied():
    base = "the quik brown fox"
    corrs = [{"type": "correction", "span": "quik", "correct": "quick"}]
    text, outcomes = apply_corrections(base, base, "", corrs, ARB)
    assert _statuses(outcomes) == [STATUS_APPLIED]
    assert text == "the quick brown fox"


def test_right_to_left_splice_preserves_offsets():
    # Two edits of different lengths; applied right-to-left must both land.
    base = "aaa BBB ccc DDD eee"
    corrs = [
        {"type": "correction", "span": "BBB", "correct": "B"},
        {"type": "correction", "span": "DDD", "correct": "DELTA-DELTA"},
    ]
    text, outcomes = apply_corrections(base, base, "", corrs, ARB)
    assert all(o.status == STATUS_APPLIED for o in outcomes)
    assert text == "aaa B ccc DELTA-DELTA eee"


def test_span_not_in_any_source_rejected():
    base = "hello world"
    corrs = [{"type": "correction", "span": "zzz", "correct": "yyy"}]
    text, outcomes = apply_corrections(base, base, base, corrs, ARB)
    assert _statuses(outcomes) == [STATUS_NOT_IN_ANY]
    assert text == base


def test_span_in_other_model_but_not_base_rejected():
    base = "hello world"
    qwen = "hello world"
    glm = "hallo wörld"
    corrs = [{"type": "correction", "span": "wörld", "correct": "world"}]
    text, outcomes = apply_corrections(base, qwen, glm, corrs, ARB)
    assert _statuses(outcomes) == [STATUS_NOT_IN_BASE]
    assert text == base


def test_ambiguous_span_rejected():
    base = "cat cat cat"
    corrs = [{"type": "correction", "span": "cat", "correct": "dog"}]
    text, outcomes = apply_corrections(base, base, "", corrs, ARB)
    assert _statuses(outcomes) == [STATUS_AMBIGUOUS]
    assert text == base


def test_noop_rejected():
    base = "same text"
    corrs = [{"type": "correction", "span": "same", "correct": "same"}]
    _, outcomes = apply_corrections(base, base, "", corrs, ARB)
    assert _statuses(outcomes) == [STATUS_NOOP]


def test_too_long_rejected():
    base = "x marks"
    arb = ArbitrationConfig(min_similarity=0.0, max_correction_length=3)
    corrs = [{"type": "correction", "span": "x", "correct": "xxxxxxxx"}]
    _, outcomes = apply_corrections(base, base, "", corrs, arb)
    assert _statuses(outcomes) == [STATUS_TOO_LONG]


def test_low_similarity_rejected():
    base = "abcdef ghijkl"
    arb = ArbitrationConfig(min_similarity=0.9, max_correction_length=500)
    corrs = [{"type": "correction", "span": "abcdef", "correct": "ZZZZZZ"}]
    _, outcomes = apply_corrections(base, base, "", corrs, arb)
    assert _statuses(outcomes) == [STATUS_LOW_SIM]


def test_frozen_base_not_mutated():
    base = "the quik fox"
    original = base
    corrs = [{"type": "correction", "span": "quik", "correct": "quick"}]
    apply_corrections(base, base, "", corrs, ARB)
    assert base == original  # local string unchanged


def test_analyze_page_detects_differences():
    q = "The White House in 2001 at http://a.com"
    g = "The Vhite House in 2011 at http://b.com"
    diff = analyze_page(1, q, g)
    assert diff.disputed is True
    assert diff.urls_only_qwen or diff.urls_only_glm
    assert diff.numbers_only_qwen or diff.numbers_only_glm


def test_analyze_page_agreement_not_disputed():
    text = "Identical line one.\nIdentical line two."
    diff = analyze_page(2, text, text)
    assert diff.disputed is False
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
