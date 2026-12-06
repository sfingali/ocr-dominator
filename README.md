# OCR Dominator

A **text-agnostic, multi-model OCR arbitration pipeline**. Feed it any PDF and it
will:

1. **Ingest** — render every page to a high-DPI PNG.
2. **Dual OCR** — run two competing OCR models over each page:
   - **Qwen 2.5-VL** via an [Ollama](https://ollama.com) endpoint.
   - **GLM-OCR 0.9B** via an OpenAI-compatible `/v1/chat/completions` endpoint.
3. **Detect disagreements** — compare the two transcripts line-by-line with
   `difflib.SequenceMatcher`, flagging named-entity, URL, numeric, and structural
   differences. Pages where the models agree pass straight through (keeping the
   longer, more complete transcript).
4. **Arbitrate** — send each disputed page image plus both transcripts to
   **Gemini Flash-Lite**, which returns a rigid JSON verdict. Corrections are
   applied under strict safety guarantees (see below).
5. **Merge** — concatenate final pages into `full_text.txt` and emit a summary
   report, including the list of pages that need a human.

A dark-themed **web review GUI** then lets a human inspect disputed passages
side-by-side with the page image and accept/reject/edit each correction.

## Safety guarantees (Stage 4)

The arbitration step is deliberately paranoid — an OCR corrector that
hallucinates is worse than no corrector at all. Every correction must survive:

- **`type` gate** — a correction object without `"type": "correction"` is
  rejected before any text is touched.
- **Frozen base** — corrections are spliced onto a *frozen copy* of the base
  text (the longer of the two OCR outputs).
- **Right-to-left splicing** — edits are collected as
  `(start, end, replacement)` tuples, sorted by offset, and applied from the end
  of the document backwards so earlier offsets never shift.
- **Verbatim span check** — the `span` to be replaced must appear *verbatim* in
  at least one source (base, qwen, or glm), and must appear in the base text to
  be applied.
- **Uniqueness** — if the span occurs more than once in the base text the
  correction is rejected (ambiguous location).
- **Per-correction logging** — every correction records exactly one outcome:
  `applied`, `skipped_not_in_any_source`, `skipped_not_in_base`,
  `skipped_ambiguous_location`, `skipped_empty`, `skipped_noop`,
  `skipped_too_long`, or `skipped_low_similarity`.
- **Read-back verification** — after arbitration, every `applied` correction is
  confirmed present in the final page text; discrepancies are flagged.

## Install

```bash
cd ocr-dominator
pip install -e .
```

## Configure

```bash
cp config.yaml.example config.yaml
$EDITOR config.yaml
export GEMINI_API_KEY=your-key-here
```

## Run

```bash
ocr-dominator run config.yaml                    # full pipeline
ocr-dominator run --stage pdf2png config.yaml    # just render pages
ocr-dominator run --stage ocr config.yaml        # just dual OCR
ocr-dominator run --stage arbitrate config.yaml  # detect + arbitrate
ocr-dominator run --stage merge config.yaml      # smart line-level merge
ocr-dominator run --stage quality config.yaml    # structural quality check
ocr-dominator status output/my_book/             # show progress
ocr-dominator review output/my_book/             # launch review GUI
```

The pipeline is **resumable**: with `arbitration.resume: true` (the default),
re-running skips items whose output already exists — handy after hitting an API
quota.

## Output layout

```
output/{project_name}/
├── pages/                 # PNG per page
├── ocr_qwen/              # raw Qwen text per page
├── ocr_glm/               # raw GLM text per page
├── diff_reports/          # disagreements.json
├── pages_merged/          # smart line-aligned Qwen + GLM merge
├── arbitration_reports/   # page_NNN.json (verdict + per-correction outcomes)
├── pages_final/           # final arbitrated text per page
├── full_text.txt          # concatenated corpus
├── summary.json           # statistics + human-review list
├── quality_report.md      # post-arbitration structural & confidence report
└── human_review/          # review_state.json written by the GUI
```

## Development

```bash
pip install -e '.[dev]'
pytest
```

The test suite exercises the arbitration safety logic (right-to-left splicing,
span validation, uniqueness, `type` gating) and the disagreement detector
without needing any live model endpoints.
