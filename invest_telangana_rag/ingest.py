#!/usr/bin/env python
"""Build (or rebuild) the search index from the PDF.   python ingest.py [--pdf FILE] [--rebuild]"""
from __future__ import annotations

import argparse
import logging
import sys

from rag.config import DEFAULT_PDF, load_settings
from rag.errors import RagError, describe_error
from rag.ingestion import build_index
from rag.models import build_embeddings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdf", default=str(DEFAULT_PDF), help="PDF to index (default: the summit report in data/)")
    ap.add_argument("--rebuild", action="store_true", help="accepted for clarity; ingest always rebuilds")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    secret = None
    try:
        settings = load_settings()
        secret = settings.api_key.get_secret_value() if settings.api_key else None
        bundle = build_index(settings, args.pdf, build_embeddings(settings))
    except RagError as exc:
        print(f"Error: {describe_error(exc, secret)}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {describe_error(exc, secret)}", file=sys.stderr)
        return 1
    m = bundle.manifest
    print(f"Indexed {m['pdf_name']}: {m['n_chunks']} chunks "
          f"(size {m['chunk_size']}, overlap {m['chunk_overlap']}) -> {settings.index_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
