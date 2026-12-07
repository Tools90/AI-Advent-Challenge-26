from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
MODEL_DIR = Path(os.getenv("OLLAMA_MODELS", r"D:\Soft\LLM\ollama"))

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8096"))

CONTEXT_SIZES = [2048, 4096, 8192, 16384, 32768, 65536, 131072]
