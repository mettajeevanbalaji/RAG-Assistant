"""Configuration: environment variables only; the API key is a SecretStr and is never printed."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from pydantic import SecretStr

from .errors import ConfigError

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PDF = BASE_DIR / "data" / "Invest Telangana Global Summit 2026 Report.pdf"
DEFAULT_INDEX_DIR = BASE_DIR / "data" / "index"

DEFAULT_GEN_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBED_MODEL = "gemini-embedding-001"

MAX_PDF_BYTES = 20 * 1024 * 1024      # refuse huge files
MAX_QUESTION_CHARS = 500              # refuse huge prompts


def _int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}.") from None
    if not lo <= value <= hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}.")
    return value


@dataclass(frozen=True)
class Settings:
    api_key: SecretStr | None = field(default=None, repr=False)
    gen_model: str = DEFAULT_GEN_MODEL
    embed_model: str = DEFAULT_EMBED_MODEL
    chunk_size: int = 800        # characters, fixed
    chunk_overlap: int = 100     # characters, fixed
    top_k: int = 4
    temperature: float = 0.1
    timeout_seconds: int = 60
    max_retries: int = 3
    index_dir: Path = DEFAULT_INDEX_DIR

    def require_api_key(self) -> str:
        if self.api_key is None or not self.api_key.get_secret_value().strip():
            raise ConfigError(
                "GOOGLE_API_KEY is not set. Put it in a .env file (see .env.example), export it, "
                "or paste it in the app sidebar. Get a key at https://aistudio.google.com/apikey"
            )
        return self.api_key.get_secret_value().strip()

    def with_api_key(self, key: str) -> "Settings":
        from dataclasses import replace
        return replace(self, api_key=SecretStr(key.strip()))


def load_settings() -> Settings:
    load_dotenv(BASE_DIR / ".env", override=False)
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    size = _int("CHUNK_SIZE", 800, 200, 4000)
    overlap = _int("CHUNK_OVERLAP", 100, 0, 1000)
    if overlap >= size:
        raise ConfigError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
    return Settings(
        api_key=SecretStr(key) if key else None,
        gen_model=os.getenv("GEMINI_GEN_MODEL", DEFAULT_GEN_MODEL).strip(),
        embed_model=os.getenv("GEMINI_EMBED_MODEL", DEFAULT_EMBED_MODEL).strip(),
        chunk_size=size,
        chunk_overlap=overlap,
        top_k=_int("TOP_K", 4, 1, 20),
    )
