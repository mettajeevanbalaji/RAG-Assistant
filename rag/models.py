"""Gemini model factories (LangChain) plus a retrying embeddings wrapper."""
from __future__ import annotations

import logging
import time

from langchain_core.embeddings import Embeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from .config import Settings

log = logging.getLogger(__name__)
_TRANSIENT = (429, 500, 502, 503, 504)


def build_llm(settings: Settings) -> ChatGoogleGenerativeAI:
    """Chat model. The client itself retries transient network/API errors (max_retries)."""
    return ChatGoogleGenerativeAI(
        model=settings.gen_model,
        google_api_key=settings.require_api_key(),
        timeout=settings.timeout_seconds,
        max_retries=settings.max_retries,
    )


class RetryingEmbeddings(Embeddings):
    """Wraps any LangChain Embeddings and retries rate-limit / 5xx errors with backoff."""

    def __init__(self, inner: Embeddings, attempts: int = 4, base_delay: float = 2.0):
        self._inner = inner
        self._attempts = max(1, attempts)
        self._base_delay = base_delay

    def _call(self, fn, *args):
        delay = self._base_delay
        for attempt in range(1, self._attempts + 1):
            try:
                return fn(*args)
            except Exception as exc:  # noqa: BLE001 - decided by status code below
                code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                transient = code in _TRANSIENT or "resource_exhausted" in str(exc).lower()
                if not transient or attempt == self._attempts:
                    raise
                log.warning("Embedding call failed (%s); retrying in %.0fs", code, delay)
                time.sleep(delay)
                delay = min(delay * 2, 30)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._call(self._inner.embed_documents, texts)

    def embed_query(self, text: str) -> list[float]:
        return self._call(self._inner.embed_query, text)


def build_embeddings(settings: Settings) -> Embeddings:
    """Gemini embeddings. Documents use RETRIEVAL_DOCUMENT, queries RETRIEVAL_QUERY (LangChain's defaults)."""
    inner = GoogleGenerativeAIEmbeddings(
        model=settings.embed_model,
        google_api_key=settings.require_api_key(),
    )
    return RetryingEmbeddings(inner)
