"""Stage 2b — GLM-OCR 0.9B via an OpenAI-compatible chat-completions endpoint.

GLM-OCR has a limited vision resolution and cannot process full page images at
300+ DPI. Pages are split into tiles using the Pixtral-paper 1.5:1 aspect ratio
with configurable overlap, each tile is OCR'd individually, and results are
merged with overlap deduplication to produce a clean page transcript.
"""

from __future__ import annotations

import base64
import hashlib
import io
import time
from pathlib import Path
from typing import List, Tuple

import requests
from PIL import Image

from .config import Config, ModelConfig, TilingConfig
from .utils import ensure_dir, list_pages, read_text, write_text

# Prompt sent per tile — GLM-OCR needs explicit extraction instruction
GLM_TILE_PROMPT = (
    "Extract ALL text from this document region. "
    "Preserve paragraphs, line breaks, and reading order. "
    "Output ONLY the text — no commentary."
)


# ---------------------------------------------------------------------------
# Tiling
# ---------------------------------------------------------------------------

def tile_page(
    img: Image.Image,
    ratio: float = 1.5,
    overlap: float = 0.2,
) -> List[Tuple[int, Image.Image]]:
    """Split a page image into tiles at the given width:height aspect ratio.

    Returns a list of ``(y_offset, tile_image)`` tuples in top-to-bottom order.
    A 20 % vertical overlap prevents text from being cut at tile seams. The
    last tile is expanded to the page bottom to avoid a tiny leftover sliver.
    """
    w, h = img.size
    tile_h = int(w / ratio)
    step = max(int(tile_h * (1.0 - overlap)), 1)

    tiles: List[Tuple[int, Image.Image]] = []
    y = 0
    while y < h:
        remaining = h - y
        # If the remaining strip is small, extend the last tile to cover it.
        if remaining < tile_h * 0.3:
            y = max(0, h - tile_h)
            tile = img.crop((0, y, w, h))
            tiles.append((y, tile))
            break
        tile = img.crop((0, y, w, min(y + tile_h, h)))
        tiles.append((y, tile))
        y += step
    return tiles


# ---------------------------------------------------------------------------
# Per-tile OCR
# ---------------------------------------------------------------------------

def _data_url(image_path: Path, image_format: str) -> str:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    mime = "image/png" if image_format.lower() == "png" else f"image/{image_format.lower()}"
    return f"data:{mime};base64,{b64}"


def _encode_tile(tile: Image.Image, image_format: str = "png") -> str:
    """Base64-encode a PIL Image tile in memory — no temp files."""
    buf = io.BytesIO()
    tile.save(buf, format="PNG" if image_format.lower() == "png" else image_format.upper())
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if image_format.lower() == "png" else f"image/{image_format.lower()}"
    return f"data:{mime};base64,{b64}"


def ocr_tile(
    tile: Image.Image,
    cfg: ModelConfig,
    image_format: str = "png",
) -> str:
    """Send a single tile to GLM-OCR via the chat-completions endpoint.

    Encodes the tile in memory (no temp files) — safe for parallel use.
    Retries once on empty responses.
    """
    data_url = _encode_tile(tile, image_format)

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
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url},
                    },
                    {"type": "text", "text": GLM_TILE_PROMPT},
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
                time.sleep(min(2 ** attempt, 30))
                continue
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise ValueError("No choices in GLM response")
            message = choices[0].get("message", {})
            content = message.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            text = (content or "").strip()
            if not text:
                raise ValueError("Empty response from GLM-OCR tile")
            return text
        except (requests.RequestException, ValueError, KeyError) as exc:
            last_error = exc
            if attempt < cfg.retries:
                time.sleep(min(2 ** attempt, 30))

    return ""


# ---------------------------------------------------------------------------
# Overlap deduplication
# ---------------------------------------------------------------------------

def dedup_text(
    text: str,
    window: int = 3,
    min_len: int = 40,
) -> str:
    """Remove duplicate spans at tile seams caused by vertical overlap.

    Uses a sliding-window MD5 hash to detect repeated line spans that appear
    when two overlapping tiles both capture the same text region. Duplicate
    spans are removed from the later occurrence (bottom-to-top to preserve
    indices).

    Returns the deduplicated text (may be unchanged if no duplicates found).
    """
    lines = text.split("\n")
    n = len(lines)
    if n < 6:
        return text

    seen: dict[str, int] = {}
    to_remove: set[int] = set()

    for i in range(n - window + 1):
        chunk = "\n".join(lines[i : i + window])
        if len(chunk) <= min_len:
            continue
        h = hashlib.md5(chunk.strip().encode()).hexdigest()
        if h in seen:
            prev_pos = seen[h]
            if i - prev_pos > 2:  # not adjacent — genuine overlap duplicate
                for j in range(i, min(i + window, n)):
                    to_remove.add(j)
        else:
            seen[h] = i

    if not to_remove:
        return text

    cleaned = [line for idx, line in enumerate(lines) if idx not in to_remove]
    return "\n".join(cleaned)


# ---------------------------------------------------------------------------
# Page-level transcription
# ---------------------------------------------------------------------------

def transcribe_image(
    image_path: Path,
    cfg: ModelConfig,
    tiling: TilingConfig,
    image_format: str = "png",
) -> str:
    """Transcribe a single page image with GLM-OCR, using tiling if enabled.

    When tiling is enabled, the image is split into tiles at the configured
    aspect ratio with overlap, OCR'd individually, merged, and deduplicated.
    When tiling is disabled (small pages or high-resolution GLM variants),
    the full image is sent in a single request.
    """
    if not tiling.enabled:
        # Single-request fallback for models that handle full pages.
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
                        {"type": "text", "text": GLM_TILE_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": _data_url(image_path, image_format)},
                        },
                    ],
                }
            ],
        }
        for attempt in range(1, cfg.retries + 1):
            try:
                resp = requests.post(
                    cfg.endpoint, json=payload, headers=headers, timeout=cfg.timeout
                )
                resp.raise_for_status()
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    raise ValueError("No choices")
                content = choices[0].get("message", {}).get("content", "")
                if isinstance(content, list):
                    content = "".join(
                        p.get("text", "") for p in content if isinstance(p, dict)
                    )
                text = (content or "").strip()
                if text:
                    return text
            except (requests.RequestException, ValueError, KeyError):
                if attempt < cfg.retries:
                    time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(
            f"GLM OCR failed for {image_path.name} after {cfg.retries} attempts"
        )

    # ── Tiled path ──────────────────────────────────────────────────
    img = Image.open(image_path).convert("RGB")
    tiles = tile_page(img, ratio=tiling.tile_ratio, overlap=tiling.overlap)

    results: List[str] = []
    for i, (y_offset, tile) in enumerate(tiles):
        t0 = time.time()
        text = ocr_tile(tile, cfg, image_format)
        elapsed = time.time() - t0
        if text:
            results.append(text)
        # One retry on genuinely empty tiles.
        if not text:
            text = ocr_tile(tile, cfg, image_format)
            if text:
                results.append(text)

    merged = "\n\n".join(results)
    if not merged.strip():
        raise RuntimeError(f"All GLM tiles returned empty for {image_path.name}")

    # Deduplicate overlap seams.
    deduped = dedup_text(
        merged,
        window=tiling.dedup_window,
        min_len=tiling.dedup_min_len,
    )
    return deduped


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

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
        text = transcribe_image(
            image_path, config.glm, config.tiling, config.pdf.image_format
        )
        write_text(out_path, text)
    return outputs
