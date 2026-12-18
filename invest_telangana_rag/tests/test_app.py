"""Streamlit smoke test: the real app script, with the Gemini-backed parts swapped for stand-ins."""
import pytest
from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from streamlit.testing.v1 import AppTest

from pathlib import Path

from rag.config import DEFAULT_PDF
from rag.service import RagService
from conftest import make_llm


APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def patched(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-fake-key-for-testing-1234567890")
    monkeypatch.setattr("rag.config.DEFAULT_INDEX_DIR", tmp_path / "index")
    real = RagService.from_settings.__func__

    def fake_from_settings(cls, settings, pdf_path=DEFAULT_PDF, **kw):
        from dataclasses import replace
        settings = replace(settings, index_dir=tmp_path / "index")
        return real(cls, settings, pdf_path, embeddings=DeterministicFakeEmbedding(size=64),
                    llm=make_llm("Pledges were about 9.7 lakh crore [1]."), **{k: v for k, v in kw.items() if k == "rebuild"})

    monkeypatch.setattr(RagService, "from_settings", classmethod(fake_from_settings))


def test_app_answers_a_question(patched):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.chat_input[0].set_value("How much investment was pledged?").run()
    assert not at.exception
    texts = " ".join(m.value for m in at.markdown)
    assert "9.7 lakh crore" in texts


def test_app_asks_for_key_when_missing(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.setattr("rag.config.load_dotenv", lambda *a, **k: False)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("API key" in i.value for i in at.info)
