"""Configuration loading with environment-variable substitution.

The YAML config is the single source of truth for endpoints, credentials,
paths, and thresholds. Secrets are referenced with ``${ENV_VAR}`` syntax and
resolved from the process environment at load time so keys never live on disk.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _replace_env(match: re.Match[str]) -> str:
    var_name = match.group(1)
    default = match.group(2)
    env_val = os.environ.get(var_name)
    if env_val:
        return env_val
    if default is not None:
        return default
    return ""


def _substitute_env(value: Any) -> Any:
    """Recursively replace ``${VAR}`` and ``${VAR:-default}`` placeholders.

    Missing variables without a default resolve to an empty string rather than
    raising, so that stages which do not need a given secret can still run.
    """
    if isinstance(value, str):
        return _ENV_PATTERN.sub(_replace_env, value)
    if isinstance(value, dict):
        return {k: _substitute_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_env(v) for v in value]
    return value


@dataclass
class ModelConfig:
    """Connection settings shared by the OCR / arbitration model clients."""

    endpoint: str = ""
    model: str = ""
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout: int = 120
    retries: int = 3
    rate_limit_rpm: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        return cls(
            endpoint=str(data.get("endpoint", "")),
            model=str(data.get("model", "")),
            api_key=str(data.get("api_key", "")),
            temperature=float(data.get("temperature", 0.0)),
            max_tokens=int(data.get("max_tokens", 4096)),
            timeout=int(data.get("timeout", 120)),
            retries=int(data.get("retries", 3)),
            rate_limit_rpm=int(data.get("rate_limit_rpm", 0)),
        )


@dataclass
class PdfConfig:
    dpi: int = 300
    image_format: str = "png"


@dataclass
class ArbitrationConfig:
    min_similarity: float = 0.50  # Below this, treat correction as hallucination
    max_correction_length: int = 500
    text_truncation: int = 3000
    resume: bool = True


@dataclass
class TilingConfig:
    """GLM-OCR tiling: split tall pages into tiles for GLM's resolution limit."""
    enabled: bool = True
    tile_ratio: float = 1.5      # width:height aspect ratio (Pixtral paper)
    overlap: float = 0.2          # vertical overlap between tiles
    dedup_window: int = 3         # sliding window size for overlap dedup
    dedup_min_len: int = 40       # minimum chunk length to consider for dedup


@dataclass
class ReviewConfig:
    host: str = "127.0.0.1"
    port: int = 8099


@dataclass
class Config:
    """Fully-resolved runtime configuration."""

    project_name: str
    pdf_path: str
    output_root: str
    pdf: PdfConfig
    qwen: ModelConfig
    glm: ModelConfig
    gemini: ModelConfig
    arbitration: ArbitrationConfig
    tiling: TilingConfig
    review: ReviewConfig
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def project_dir(self) -> Path:
        """Absolute path to this project's output directory."""
        return (Path(self.output_root) / self.project_name).resolve()

    @classmethod
    def load(cls, path: str | os.PathLike) -> Config:
        """Load, env-substitute, and validate a YAML config file."""
        cfg_path = Path(path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")

        with cfg_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        raw = _substitute_env(raw)

        project_name = str(raw.get("project_name", "project"))
        pdf_path = str(raw.get("pdf_path", ""))
        output_root = str(raw.get("output_root", "./output"))

        pdf_raw = raw.get("pdf", {}) or {}
        arb_raw = raw.get("arbitration", {}) or {}
        tile_raw = raw.get("tiling", {}) or {}
        review_raw = raw.get("review", {}) or {}

        return cls(
            project_name=project_name,
            pdf_path=pdf_path,
            output_root=output_root,
            pdf=PdfConfig(
                dpi=int(pdf_raw.get("dpi", 300)),
                image_format=str(pdf_raw.get("image_format", "png")),
            ),
            qwen=ModelConfig.from_dict(raw.get("qwen", {}) or {}),
            glm=ModelConfig.from_dict(raw.get("glm", {}) or {}),
            gemini=ModelConfig.from_dict(raw.get("gemini", {}) or {}),
            arbitration=ArbitrationConfig(
                min_similarity=float(
                    arb_raw.get("min_similarity", ArbitrationConfig.min_similarity)
                ),
                max_correction_length=int(arb_raw.get("max_correction_length", 500)),
                text_truncation=int(arb_raw.get("text_truncation", 3000)),
                resume=bool(arb_raw.get("resume", True)),
            ),
            tiling=TilingConfig(
                enabled=bool(tile_raw.get("enabled", True)),
                tile_ratio=float(tile_raw.get("tile_ratio", 1.5)),
                overlap=float(tile_raw.get("overlap", 0.2)),
                dedup_window=int(tile_raw.get("dedup_window", 3)),
                dedup_min_len=int(tile_raw.get("dedup_min_len", 40)),
            ),
            review=ReviewConfig(
                host=str(review_raw.get("host", "127.0.0.1")),
                port=int(review_raw.get("port", 8099)),
            ),
            raw=raw,
        )


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load configuration from ``path`` (defaults to ``config.yaml``)."""
    return Config.load(Path("config.yaml") if path is None else path)
