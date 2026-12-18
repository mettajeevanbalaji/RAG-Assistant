"""Fixed-size chunking with overlap (LangChain CharacterTextSplitter).

Every chunk is at most `chunk_size` characters and consecutive chunks share `chunk_overlap`
characters. Splits happen on spaces, so words are never cut in half.
"""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

from .errors import IngestionError


def make_splitter(chunk_size: int, chunk_overlap: int) -> CharacterTextSplitter:
    if chunk_overlap >= chunk_size:
        raise IngestionError("chunk_overlap must be smaller than chunk_size.")
    return CharacterTextSplitter(
        separator=" ",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        strip_whitespace=True,
    )


def chunk_documents(pages: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split page Documents into fixed-size chunks and give each a stable `chunk_id`."""
    chunks = make_splitter(chunk_size, chunk_overlap).split_documents(pages)
    if not chunks:
        raise IngestionError("Chunking produced no chunks.")
    counters: dict[int, int] = {}
    for chunk in chunks:
        page = int(chunk.metadata.get("page", 0))
        index = counters.get(page, 0)
        counters[page] = index + 1
        chunk.metadata["chunk_id"] = f"p{page}-c{index}"
    return chunks
