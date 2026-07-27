"""Stage 2b — GLM-OCR 0.9B via an OpenAI-compatible chat-completions endpoint.

The image is sent as a base64 ``data:`` URL inside a multimodal user message,
matching the OpenAI vision message schema that most GLM-OCR servers (vLLM,
SGLang, etc.) expose at ``/v1/chat/completions``.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import List

import requests

from .config import Config, ModelConfig
from .ocr_qwen import OCR_PROMPT
from .utils import ensure_dir, list_pages, read_text, write_text


def _data_url(image_path: Path, image_format: str) -> str:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    mime = "image/png" if image_format.lower() == "png" else f"image/{image_format.lower()}"
    return f"data:{mime};base64,{b64}"


def transcribe_image(image_path: Path, cfg: ModelConfig, image_format: str = "png") -> str:
    """Transcribe a single image with GLM-OCR.

    Raises :class:`RuntimeError` if every retry attempt fails.
    """
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    payload = {
        "model": cfg.model,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": OCR_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": _data_url(image_path, image_format)},
                    },
                ],
            }
        ],
    }

    last_error: Exception | None = None
    for attempt in range(1, cfg.retries + 1):
        try:
            resp = requests.post(
                cfg.endpoint, json=payload, headers=headers, timeout=cfg.timeout
            )
            if resp.status_code == 429:
                raise requests.HTTPError("429 rate limited")
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise ValueError("No choices in GLM response")
            message = choices[0].get("message", {})
            content = message.get("content", "")
            if isinstance(content, list):  # some servers return content parts
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            text = (content or "").strip()
            if not text:
                raise ValueError("Empty response from GLM-OCR")
            return text
        except (requests.RequestException, ValueError, KeyError) as exc:
            last_error = exc
            if attempt < cfg.retries:
                time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(
        f"GLM OCR failed for {image_path.name} after {cfg.retries} attempts: {last_error}"
    )


def run(config: Config) -> List[Path]:
    """Transcribe every page image with GLM-OCR, writing ``ocr_glm/page_NNN.txt``."""
    pages_dir = config.project_dir / "pages"
    out_dir = ensure_dir(config.project_dir / "ocr_glm")
    images = list_pages(pages_dir, config.pdf.image_format)

    outputs: List[Path] = []
    for image_path in images:
        out_path = out_dir / f"{image_path.stem}.txt"
        outputs.append(out_path)
        if config.arbitration.resume and read_text(out_path).strip():
            continue
        text = transcribe_image(image_path, config.glm, config.pdf.image_format)
        write_text(out_path, text)
    return outputs
