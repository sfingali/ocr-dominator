"""Stage 2a — Qwen 2.5-VL OCR via the Ollama ``/api/generate`` endpoint.

Ollama accepts base64-encoded images in the ``images`` array and returns the
transcription in the ``response`` field. All network faults (timeouts,
connection errors, 429s, malformed/empty bodies) are retried with backoff.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import List

import requests

from .config import Config, ModelConfig
from .utils import ensure_dir, list_pages, read_text, write_text

OCR_PROMPT = (
    "You are a precise OCR engine. Transcribe ALL text visible in this image "
    "exactly as it appears, preserving line breaks, paragraph structure, "
    "punctuation, capitalization, numbers, and URLs. Do not summarize, "
    "translate, comment, or add any text that is not in the image. Output only "
    "the transcribed text."
)


def _encode_image(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("ascii")


def transcribe_image(image_path: Path, cfg: ModelConfig) -> str:
    """Transcribe a single image with Qwen via Ollama.

    Raises :class:`RuntimeError` if every retry attempt fails.
    """
    payload = {
        "model": cfg.model,
        "prompt": OCR_PROMPT,
        "images": [_encode_image(image_path)],
        "stream": False,
        "options": {
            "temperature": cfg.temperature,
            "num_predict": cfg.max_tokens,
        },
    }

    last_error: Exception | None = None
    for attempt in range(1, cfg.retries + 1):
        try:
            resp = requests.post(cfg.endpoint, json=payload, timeout=cfg.timeout)
            if resp.status_code == 429:
                raise requests.HTTPError("429 rate limited")
            resp.raise_for_status()
            data = resp.json()
            text = (data.get("response") or "").strip()
            if not text:
                raise ValueError("Empty response from Qwen/Ollama")
            return text
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt < cfg.retries:
                time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(
        f"Qwen OCR failed for {image_path.name} after {cfg.retries} attempts: {last_error}"
    )


def run(config: Config) -> List[Path]:
    """Transcribe every page image with Qwen, writing ``ocr_qwen/page_NNN.txt``.

    Honors ``resume`` to skip pages already transcribed. Returns output paths.
    """
    pages_dir = config.project_dir / "pages"
    out_dir = ensure_dir(config.project_dir / "ocr_qwen")
    images = list_pages(pages_dir, config.pdf.image_format)

    outputs: List[Path] = []
    for image_path in images:
        out_path = out_dir / f"{image_path.stem}.txt"
        outputs.append(out_path)
        if config.arbitration.resume and read_text(out_path).strip():
            continue
        text = transcribe_image(image_path, config.qwen)
        write_text(out_path, text)
    return outputs
