"""OCR Dominator — a text-agnostic, multi-model OCR arbitration pipeline.

The package renders PDF pages to images, transcribes each page with two
competing OCR models (Qwen via Ollama and GLM-OCR), detects disagreements,
arbitrates disputes with Gemini vision under strict safety guarantees, and
exposes a web GUI for final human review.
"""

__version__ = "1.0.0"
