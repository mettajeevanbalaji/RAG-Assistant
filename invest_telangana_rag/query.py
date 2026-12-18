#!/usr/bin/env python
"""Ask a question from the terminal.   python query.py "How much investment was pledged?" """
from __future__ import annotations

import argparse
import sys

from rag.config import load_settings
from rag.errors import RagError, describe_error
from rag.service import RagService


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--dense-weight", type=float, default=0.5, help="0 = keyword only, 1 = vector only")
    ap.add_argument("--retrieve-only", action="store_true", help="show matching chunks, skip the Gemini answer")
    args = ap.parse_args(argv)
    secret = None
    try:
        settings = load_settings()
        secret = settings.api_key.get_secret_value() if settings.api_key else None
        service = RagService.from_settings(settings)
        docs = service.retrieve(args.question, args.top_k, args.dense_weight)
        if not args.retrieve_only:
            print("\n--- Answer ---")
            for piece in service.stream_answer(args.question, docs):
                print(piece, end="", flush=True)
            print()
    except RagError as exc:
        print(f"Error: {describe_error(exc, secret)}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {describe_error(exc, secret)}", file=sys.stderr)
        return 1
    print("\n--- Sources ---")
    for i, d in enumerate(docs, 1):
        m = d.metadata
        print(f"[{i}] page {m.get('page')}  rrf={m.get('rrf_score')}  vector#{m.get('dense_rank')}  keyword#{m.get('bm25_rank')}")
        print("    " + d.page_content[:160].replace("\n", " ") + "...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
