"""Shared helpers: path management, page numbering, and IO conveniences."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and parents) if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def page_stem(page_number: int) -> str:
    """Return the zero-padded page stem, e.g. ``page_001`` for page 1."""
    return f"page_{page_number:03d}"


def page_number_from_stem(stem: str) -> int:
    """Inverse of :func:`page_stem`; tolerates a trailing extension."""
    stem = Path(stem).stem
    digits = stem.rsplit("_", 1)[-1]
    return int(digits)


def list_pages(pages_dir: Path, ext: str) -> List[Path]:
    """Return page files in ``pages_dir`` matching ``ext``, sorted by number."""
    if not pages_dir.is_dir():
        return []
    ext = ext.lstrip(".")
    files = [p for p in pages_dir.glob(f"page_*.{ext}") if p.is_file()]
    return sorted(files, key=lambda p: page_number_from_stem(p.name))


def read_text(path: Path) -> str:
    """Read a UTF-8 text file, returning ``""`` if it does not exist."""
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    """Write UTF-8 text, creating parent directories as needed."""
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def read_json(path: Path, default: Any = None) -> Any:
    """Read a JSON file, returning ``default`` if it is missing or invalid."""
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def write_json(path: Path, data: Any) -> None:
    """Write ``data`` as pretty-printed UTF-8 JSON."""
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
