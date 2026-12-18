"""Error types and safe, user-facing error messages (no secrets, no stack traces)."""
from __future__ import annotations

import re

_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")


class RagError(Exception):
    """Base class: the message is safe to show to the user."""


class ConfigError(RagError):
    """Bad or missing configuration (for example no API key)."""


class IngestionError(RagError):
    """The source document could not be loaded or indexed."""


class IndexNotReadyError(RagError):
    """No index exists yet; run ingestion first."""


class QueryError(RagError):
    """The question was rejected (empty, too long)."""


def redact(text: str, secret: str | None = None) -> str:
    """Remove the API key (and anything shaped like one) from text."""
    if secret:
        text = text.replace(secret, "[REDACTED]")
    return _KEY_PATTERN.sub("[REDACTED]", text)


def describe_error(exc: BaseException, secret: str | None = None) -> str:
    """Turn any exception into a short, actionable, secret-free message."""
    if isinstance(exc, RagError):
        return redact(str(exc), secret)
    raw = redact(str(exc), secret).lower()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (401, 403) or "api key" in raw or "api_key" in raw or "permission_denied" in raw:
        return "Gemini rejected the API key. Check GOOGLE_API_KEY."
    if code == 404 or "not_found" in raw or "is not found" in raw:
        return "Model not found. Set GEMINI_GEN_MODEL / GEMINI_EMBED_MODEL to a model your key can use."
    if code == 429 or "quota" in raw or "rate" in raw and "limit" in raw or "resource_exhausted" in raw:
        return "Gemini rate limit or quota reached. Wait a minute and try again."
    if "timeout" in raw or "timed out" in raw or "deadline" in raw:
        return "Gemini took too long to respond. Try again."
    if code in (500, 502, 503, 504) or "unavailable" in raw:
        return "Gemini is temporarily unavailable. Try again shortly."
    if any(w in raw for w in ("connection", "network", "resolve", "ssl", "proxy", "unreachable")):
        return "Could not reach Gemini (network problem). Check your internet connection or proxy."
    return f"Unexpected error ({type(exc).__name__})."
