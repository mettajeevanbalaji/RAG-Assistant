"""Load the source PDF into LangChain Documents (one per page), with safety checks."""
from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .config import MAX_PDF_BYTES
from .errors import IngestionError

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """Drop control characters, join hyphenated line breaks, collapse whitespace."""
    text = _CONTROL.sub(" ", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def validate_pdf_path(path: str | Path) -> Path:
    p = Path(path)
    if p.suffix.lower() != ".pdf":
        raise IngestionError("Only .pdf files are supported.")
    if not p.is_file():
        raise IngestionError(f"PDF not found: {p.name}. Put it in the data/ folder or pass --pdf.")
    if p.stat().st_size > MAX_PDF_BYTES:
        raise IngestionError(f"PDF is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB; refusing to load it.")
    with p.open("rb") as fh:
        if fh.read(5) != b"%PDF-":
            raise IngestionError("File does not look like a real PDF (bad header).")
    return p


def load_pdf(path: str | Path) -> list[Document]:
    """Return one Document per non-empty page. Metadata holds only the file name (no full path)."""
    p = validate_pdf_path(path)
    try:
        reader = PdfReader(str(p))
        if reader.is_encrypted:
            raise IngestionError("PDF is password protected.")
        docs = []
        for number, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if text:
                docs.append(Document(page_content=text, metadata={"source": p.name, "page": number}))
    except IngestionError:
        raise
    except (PyPdfError, ValueError, OSError, KeyError) as exc:
        raise IngestionError(f"Could not read the PDF ({type(exc).__name__}).") from exc
    if not docs:
        raise IngestionError("No text found in the PDF (is it a scanned image?).")
    return docs
