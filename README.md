# Hybrid RAG Assistant: Invest Telangana Global Summit 2026

Ask questions about the summit report and get answers grounded in the PDF, with the source chunks shown.

- **Ingestion:** PDF -> pages -> fixed-size chunks (800 chars, 100 overlap) -> Gemini embeddings -> JSON index on disk
- **Retrieval:** BM25 keyword search + vector search, merged with weighted Reciprocal Rank Fusion (RRF)
- **Generation:** LangChain LCEL chain with Gemini, answering only from the retrieved text
- **App:** Streamlit chat UI (plus `ingest.py` and `query.py` command-line tools)

## Setup (Windows PowerShell, Python 3.10 or newer)
```
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env        # then put your GOOGLE_API_KEY in .env
python ingest.py              # builds data/index (needs the key, about 12 chunks)
streamlit run app.py
```
Get a key at https://aistudio.google.com/apikey. The app also builds the index by itself on first run, and you may paste the key in the sidebar instead of using `.env`.

Command line: `python query.py "What are CURE, PURE and RARE?"` (add `--retrieve-only` to skip the Gemini answer, `--dense-weight 0` for keyword-only).
Tests (offline, no key needed): `python -m pytest`

## Layout
| File | Job |
|---|---|
| `rag/config.py` | settings from environment, key kept as `SecretStr` |
| `rag/errors.py` | safe error types, key redaction, friendly messages |
| `rag/loaders.py` | validate and read the PDF into LangChain `Document`s |
| `rag/chunking.py` | fixed-size chunking (`CharacterTextSplitter`) |
| `rag/models.py` | `ChatGoogleGenerativeAI`, `GoogleGenerativeAIEmbeddings` + retry wrapper |
| `rag/ingestion.py` | build / save / load the index (atomic JSON writes) |
| `rag/retrievers.py` | `BM25Retriever` and `HybridRetriever` (both LangChain `BaseRetriever`) |
| `rag/generation.py` | prompt and LCEL chain |
| `rag/service.py` | one entry point used by the app and the CLI |
| `app.py`, `ingest.py`, `query.py` | Streamlit UI and CLI tools |

## How the five criteria are covered
1. **Task completeness:** ingestion with fixed chunking, hybrid retrieval, Streamlit app, source display, controls for chunk count and vector/keyword weight.
2. **Secure coding:** key only from environment or sidebar (never logged, redacted from errors, not written to disk); PDF size, extension and header checks; question length and control-character limits; the index is plain JSON (no pickle); the prompt treats retrieved text as untrusted data; Streamlit telemetry off.
3. **Modularity:** one job per module, one `RagService` shared by every front end.
4. **Error handling:** missing key, bad PDF, damaged or stale index (auto-rebuild), rate limits and timeouts (retries), vector search down (falls back to keyword search and says so), and one clear message instead of a stack trace.
5. **LangChain API:** `Document`, `CharacterTextSplitter`, `Embeddings`, `InMemoryVectorStore`, `BaseRetriever`, `ChatPromptTemplate`, LCEL (`|`, `RunnablePassthrough.assign`), `StrOutputParser`, `ChatGoogleGenerativeAI`.

## Notes and limits
- Not yet run against live Gemini by the author (no key or network access in the build environment). Offline tests use stand-in models and cover everything except the real Gemini calls.
- Default models: `gemini-3.5-flash-lite` for answers, `gemini-embedding-001` for vectors. If you see "model not found", set `GEMINI_GEN_MODEL` / `GEMINI_EMBED_MODEL` in `.env`.
- "Fixed chunking" splits at a fixed size but on word boundaries, so words are never cut. Changing `CHUNK_SIZE` or `CHUNK_OVERLAP` makes the index stale; it rebuilds automatically.
- The report is only 3 pages, so the index is tiny. The in-memory vector store is fine here; use a real vector database for large corpora.
