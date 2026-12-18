"""RagService: one object the CLI and the Streamlit app both use."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseLanguageModel

from .config import DEFAULT_PDF, MAX_QUESTION_CHARS, Settings
from .errors import IndexNotReadyError, QueryError, RagError, describe_error
from .generation import build_answer_chain
from .ingestion import IndexBundle, build_index, load_index
from .models import build_embeddings, build_llm
from .retrievers import BM25Retriever, HybridRetriever

log = logging.getLogger(__name__)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def validate_question(question: str) -> str:
    q = _CONTROL.sub(" ", question or "").strip()
    if not q:
        raise QueryError("Please type a question.")
    if len(q) > MAX_QUESTION_CHARS:
        raise QueryError(f"Question is too long (max {MAX_QUESTION_CHARS} characters).")
    return q


@dataclass
class Answer:
    question: str
    docs: list[Document]
    text: str


class RagService:
    def __init__(self, settings: Settings, bundle: IndexBundle, llm: BaseLanguageModel | None = None):
        self.settings = settings
        self.bundle = bundle
        self._llm = llm
        self._pool = max(settings.top_k * 4, 12)  # candidates fetched per retriever before fusion
        self._sparse = BM25Retriever(docs=bundle.chunks, k=self._pool)

    @classmethod
    def from_settings(cls, settings: Settings, pdf_path: str | Path = DEFAULT_PDF, *,
                      rebuild: bool = False, embeddings: Embeddings | None = None,
                      llm: BaseLanguageModel | None = None) -> "RagService":
        """Load the saved index, building it first if it is missing or stale."""
        embeddings = embeddings or build_embeddings(settings)
        bundle = None
        if not rebuild:
            try:
                bundle = load_index(settings, embeddings, pdf_path)
            except IndexNotReadyError as exc:
                log.info("Index not usable (%s); rebuilding.", exc)
        if bundle is None:
            bundle = build_index(settings, pdf_path, embeddings)
        return cls(settings, bundle, llm)

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, question: str, top_k: int | None = None, dense_weight: float = 0.5) -> list[Document]:
        q = validate_question(question)
        if not 0.0 <= dense_weight <= 1.0:
            raise QueryError("dense_weight must be between 0 and 1.")
        k = top_k or self.settings.top_k
        dense = self.bundle.vector_store.as_retriever(search_kwargs={"k": self._pool})
        hybrid = HybridRetriever(dense=dense, sparse=self._sparse, k=k,
                                 dense_weight=dense_weight, sparse_weight=1.0 - dense_weight)
        try:
            return hybrid.invoke(q)
        except Exception as exc:  # noqa: BLE001
            raise RagError(describe_error(exc, self._secret())) from exc

    # ------------------------------------------------------------------ generation
    def _chain(self):
        if self._llm is None:
            self._llm = build_llm(self.settings)
        return build_answer_chain(self._llm)

    def _secret(self) -> str | None:
        return self.settings.api_key.get_secret_value() if self.settings.api_key else None

    def stream_answer(self, question: str, docs: list[Document]) -> Iterator[str]:
        q = validate_question(question)
        if not docs:
            yield "I could not find that in the report."
            return
        try:
            yield from self._chain().stream({"question": q, "docs": docs})
        except RagError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise RagError(describe_error(exc, self._secret())) from exc

    def ask(self, question: str, top_k: int | None = None, dense_weight: float = 0.5) -> Answer:
        docs = self.retrieve(question, top_k, dense_weight)
        return Answer(question, docs, "".join(self.stream_answer(question, docs)))
