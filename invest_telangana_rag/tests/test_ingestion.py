import json

import pytest

from rag.chunking import chunk_documents
from rag.config import Settings, load_settings
from rag.errors import ConfigError, IndexNotReadyError, IngestionError
from rag.ingestion import build_index, load_index
from rag.loaders import clean_text, load_pdf


def test_pdf_loads_with_page_metadata(pdf_path):
    pages = load_pdf(pdf_path)
    assert len(pages) == 3
    assert [p.metadata["page"] for p in pages] == [1, 2, 3]
    assert pages[0].metadata["source"] == pdf_path.name      # file name only, never a full path
    assert "Invest Telangana" in pages[0].page_content


def test_loader_rejects_bad_input(tmp_path):
    with pytest.raises(IngestionError, match="not found"):
        load_pdf(tmp_path / "missing.pdf")
    with pytest.raises(IngestionError, match="Only .pdf"):
        load_pdf(tmp_path / "x.txt")
    fake = tmp_path / "fake.pdf"
    fake.write_text("this is not a pdf")
    with pytest.raises(IngestionError, match="bad header"):
        load_pdf(fake)
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4\ngarbage garbage")
    with pytest.raises(IngestionError):
        load_pdf(broken)


def test_clean_text_removes_control_chars_and_joins_hyphens():
    assert clean_text("a\x00b\x07 c") == "a b c"
    assert clean_text("invest-\nment  grew") == "investment grew"


def test_chunks_are_fixed_size_with_overlap_and_unique_ids(pdf_path):
    chunks = chunk_documents(load_pdf(pdf_path), 300, 50)
    assert len(chunks) > 10
    assert all(len(c.page_content) <= 300 for c in chunks)
    ids = [(c.metadata["page"], c.metadata["chunk_id"]) for c in chunks]
    assert len(set(ids)) == len(ids)
    same_page = [c for c in chunks if c.metadata["page"] == 1]
    tail = same_page[0].page_content.split()[-3:]
    assert " ".join(tail) in same_page[1].page_content        # overlap really exists


def test_overlap_must_be_smaller_than_size(pdf_path):
    with pytest.raises(IngestionError):
        chunk_documents(load_pdf(pdf_path), 100, 100)


def test_build_then_load_roundtrip(settings, embeddings, pdf_path):
    built = build_index(settings, pdf_path, embeddings)
    assert built.manifest["n_chunks"] == len(built.chunks)
    loaded = load_index(settings, embeddings, pdf_path)
    assert [c.page_content for c in loaded.chunks] == [c.page_content for c in built.chunks]
    assert not list(settings.index_dir.glob("*.tmp"))          # atomic writes leave no temp files


def test_missing_stale_and_damaged_index(settings, embeddings, pdf_path, tmp_path):
    with pytest.raises(IndexNotReadyError, match="ingest.py"):
        load_index(settings, embeddings, pdf_path)
    build_index(settings, pdf_path, embeddings)
    other = Settings(index_dir=settings.index_dir, chunk_size=500, chunk_overlap=50)
    with pytest.raises(IndexNotReadyError, match="different settings"):
        load_index(other, embeddings, pdf_path)
    changed = tmp_path / "other.pdf"
    changed.write_bytes(pdf_path.read_bytes() + b"\n%extra")
    with pytest.raises(IndexNotReadyError, match="PDF changed"):
        load_index(settings, embeddings, changed)
    (settings.index_dir / "chunks.json").write_text("{not json")
    with pytest.raises(IndexNotReadyError, match="damaged"):
        load_index(settings, embeddings, pdf_path)


def test_embedding_failure_keeps_old_index(settings, embeddings, pdf_path):
    build_index(settings, pdf_path, embeddings)
    before = (settings.index_dir / "manifest.json").read_text()

    class Broken:
        def embed_documents(self, texts):
            raise RuntimeError("503 unavailable")

    with pytest.raises(IngestionError, match="existing index was not changed"):
        build_index(settings, pdf_path, Broken())
    assert (settings.index_dir / "manifest.json").read_text() == before


def test_index_files_are_plain_json(settings, embeddings, pdf_path):
    build_index(settings, pdf_path, embeddings)
    for name in ("manifest.json", "chunks.json", "vectors.json"):
        json.loads((settings.index_dir / name).read_text())    # no pickle anywhere


def test_config_secret_handling(monkeypatch):
    with pytest.raises(ConfigError, match="GOOGLE_API_KEY"):
        Settings().require_api_key()
    s = Settings().with_api_key("AIzaSuperSecretValue1234567890abcdef")
    assert "SuperSecret" not in repr(s) and "SuperSecret" not in str(s)
    monkeypatch.setenv("CHUNK_SIZE", "300")
    monkeypatch.setenv("CHUNK_OVERLAP", "400")
    with pytest.raises(ConfigError):
        load_settings()
    monkeypatch.setenv("CHUNK_OVERLAP", "abc")
    with pytest.raises(ConfigError):
        load_settings()
