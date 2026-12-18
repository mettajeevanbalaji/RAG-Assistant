"""Data ingestion pipeline: PDF -> pages -> fixed-size chunks -> embeddings -> on-disk index.

The index is three small JSON files (no pickle, so loading cannot execute code):
  manifest.json  settings and a hash of the source PDF, used to detect a stale index
  chunks.json    the chunk texts and metadata (used by the keyword retriever)
  vectors.json   the embedded chunks (LangChain InMemoryVectorStore dump)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from .chunking import chunk_documents
from .config import Settings
from .errors import IndexNotReadyError, IngestionError
from .loaders import load_pdf, validate_pdf_path

log = logging.getLogger(__name__)
FORMAT_VERSION = 1


@dataclass
class IndexBundle:
    chunks: list[Document]
    vector_store: InMemoryVectorStore
    manifest: dict


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _expected_manifest(settings: Settings, pdf_sha: str, pdf_name: str, n_chunks: int) -> dict:
    return {
        "format": FORMAT_VERSION,
        "pdf_name": pdf_name,
        "pdf_sha256": pdf_sha,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "embed_model": settings.embed_model,
        "n_chunks": n_chunks,
    }


def build_index(settings: Settings, pdf_path: str | Path, embeddings: Embeddings) -> IndexBundle:
    """Run the whole ingestion pipeline and save the index to settings.index_dir."""
    pdf = validate_pdf_path(pdf_path)
    pages = load_pdf(pdf)
    chunks = chunk_documents(pages, settings.chunk_size, settings.chunk_overlap)
    log.info("Loaded %d pages, made %d chunks", len(pages), len(chunks))

    store = InMemoryVectorStore(embedding=embeddings)
    try:
        store.add_documents(chunks, ids=[f"{c.metadata['page']}-{c.metadata['chunk_id']}" for c in chunks])
    except Exception as exc:  # embedding failure: nothing is saved, old index stays intact
        raise IngestionError("Embedding the chunks failed; the existing index was not changed.") from exc

    manifest = _expected_manifest(settings, _sha256(pdf), pdf.name, len(chunks))
    out = Path(settings.index_dir)
    out.mkdir(parents=True, exist_ok=True)
    store.dump(str(out / "vectors.json.tmp"))
    os.replace(out / "vectors.json.tmp", out / "vectors.json")
    _atomic_write(out / "chunks.json", json.dumps([c.model_dump() for c in chunks], ensure_ascii=False))
    _atomic_write(out / "manifest.json", json.dumps(manifest, indent=2))  # written last = commit point
    return IndexBundle(chunks, store, manifest)


def load_index(settings: Settings, embeddings: Embeddings, pdf_path: str | Path | None = None) -> IndexBundle:
    """Load a saved index; raise IndexNotReadyError if it is missing, damaged or out of date."""
    d = Path(settings.index_dir)
    try:
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        raw_chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        store = InMemoryVectorStore.load(str(d / "vectors.json"), embeddings)
        chunks = [Document(page_content=c["page_content"], metadata=c["metadata"]) for c in raw_chunks]
    except FileNotFoundError:
        raise IndexNotReadyError("No index found yet. Run: python ingest.py") from None
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
        raise IndexNotReadyError("The saved index is damaged. Run: python ingest.py --rebuild") from None

    wanted = {
        "format": FORMAT_VERSION,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "embed_model": settings.embed_model,
    }
    if any(manifest.get(k) != v for k, v in wanted.items()) or manifest.get("n_chunks") != len(chunks):
        raise IndexNotReadyError("The index was built with different settings. Run: python ingest.py --rebuild")
    if pdf_path is not None and _sha256(validate_pdf_path(pdf_path)) != manifest.get("pdf_sha256"):
        raise IndexNotReadyError("The PDF changed since the index was built. Run: python ingest.py --rebuild")
    return IndexBundle(chunks, store, manifest)
