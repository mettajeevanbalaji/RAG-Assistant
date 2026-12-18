import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from rag.config import DEFAULT_PDF, Settings


@pytest.fixture
def pdf_path():
    return DEFAULT_PDF


@pytest.fixture
def settings(tmp_path):
    return Settings(index_dir=tmp_path / "index")


@pytest.fixture
def embeddings():
    return DeterministicFakeEmbedding(size=64)


def make_llm(*texts):
    return GenericFakeChatModel(messages=iter([AIMessage(content=t) for t in texts]))


@pytest.fixture
def llm_factory():
    return make_llm
