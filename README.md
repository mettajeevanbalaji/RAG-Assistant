# Invest Telangana RAG Assistant

A hybrid Retrieval-Augmented Generation (RAG) assistant for the **Invest Telangana Global Summit 2026 report**. Ask a question in natural language and receive an answer grounded in the PDF, with the source chunks shown for verification.

> Live Gemini access is not verified in this repository's build environment. Offline tests use stand-in models and do not require an API key.

## Features

- **Grounded answers:** The response is generated from retrieved report text only.
- **Hybrid retrieval:** Combines BM25 keyword search with Gemini vector search using weighted Reciprocal Rank Fusion (RRF).
- **Source visibility:** Relevant document chunks are displayed alongside answers.
- **Streamlit interface:** Adjust chunk count and dense-retrieval weight in the sidebar.
- **Command-line tools:** Ingest the PDF or retrieve answers without opening the UI.
- **Resilient retrieval:** Falls back to keyword search if vector retrieval fails.
- **Safe JSON index:** The index is stored on disk as JSON; it is never serialized with `pickle`.

## Architecture

```mermaid
flowchart LR
    PDF[PDF report] --> Load[Validate and load pages]
    Load --> Chunk[Fixed-size chunks]
    Chunk --> Embed[Gemini embeddings]
    Embed --> Index[JSON disk index]

    Question[User question] --> Hybrid[BM25 + vector retrieval]
    Index --> Hybrid
    Hybrid --> Context[Top-k source chunks]
    Context --> Prompt[Grounded LCEL prompt]
    Prompt --> Gemini[Gemini response]
    Gemini --> UI[Streamlit or CLI]
```
<<<<<<< HEAD
py -m venv .venv
.venv\Scripts\Activate.ps1
=======

The ingestion pipeline splits the PDF into 800-character chunks with 100-character overlap. Retrieval merges keyword and vector rankings, then sends the selected context to Gemini with a prompt that treats the retrieved text as untrusted data.

## Quick Start

### Prerequisites

- Python 3.10 or newer
- A Google AI API key for live Gemini ingestion and generation
- A PDF report at `invest_telangana_rag/data/Invest Telangana Global Summit 2026 Report.pdf`

Gemini API calls require network access and may incur usage costs according to your Google AI plan.

### Windows PowerShell

```powershell
cd invest_telangana_rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
>>>>>>> d2e1336ac05ad5ba5bcdc01fba90763e06050490
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and set:

```dotenv
GOOGLE_API_KEY=your_api_key_here
```

Build the index and start the app:

```powershell
python ingest.py
streamlit run app.py
```

### macOS and Linux

```bash
cd invest_telangana_rag
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and set:

```dotenv
GOOGLE_API_KEY=your_api_key_here
```

Build the index and start the app:

```bash
python ingest.py
streamlit run app.py
```

You can also paste the API key into the Streamlit sidebar instead of creating `.env`.

Get an API key from <https://aistudio.google.com/apikey>.

## Example Questions

```text
What are CURE, PURE and RARE?
What investment incentives does the report describe?
Which sectors are highlighted in the report?
How does the Telangana policy ecosystem support investment?
```

## Command Line

Generate an answer:

```bash
python query.py "What are CURE, PURE and RARE?"
```

Retrieve source chunks without calling Gemini:

```bash
python query.py "What is CURE?" --retrieve-only
```

Use keyword-only retrieval:

```bash
python query.py "What is CURE?" --dense-weight 0
```

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `GOOGLE_API_KEY` | unset | Google AI API key |
| `GEMINI_API_KEY` | unset | Alternative API-key variable |
| `GEMINI_GEN_MODEL` | `gemini-3.5-flash-lite` | Gemini model used for answers |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Gemini model used for embeddings |
| `CHUNK_SIZE` | `800` | Chunk size in characters |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks |
| `TOP_K` | `4` | Number of chunks retrieved |

If you receive a model-not-found error, set `GEMINI_GEN_MODEL` or `GEMINI_EMBED_MODEL` to models available in your Google AI project.

## Project Structure

| Path | Purpose |
| --- | --- |
| `invest_telangana_rag/app.py` | Streamlit chat interface |
| `invest_telangana_rag/ingest.py` | Index-building command-line entry point |
| `invest_telangana_rag/query.py` | Question-answering command-line entry point |
| `invest_telangana_rag/rag/config.py` | Environment settings and validation |
| `invest_telangana_rag/rag/loaders.py` | PDF validation and document loading |
| `invest_telangana_rag/rag/chunking.py` | Fixed-size text chunking |
| `invest_telangana_rag/rag/models.py` | Gemini chat and embedding models |
| `invest_telangana_rag/rag/ingestion.py` | Index creation, loading, saving, and invalidation |
| `invest_telangana_rag/rag/retrievers.py` | BM25 and hybrid retrievers |
| `invest_telangana_rag/rag/generation.py` | Grounded LCEL generation chain |
| `invest_telangana_rag/rag/service.py` | Shared application service |

## Testing

Run the offline test suite:

```bash
cd invest_telangana_rag
python -m pytest
```

Tests use stand-in embeddings and chat models, so they do not require a key or network access. Live Gemini calls, PDF ingestion, and the Streamlit UI have not been validated end-to-end in the build environment.

## Implementation Highlights

- **Modularity:** One `RagService` entry point is shared by the Streamlit app and CLI tools.
- **Security:** API keys are held in `SecretStr`, excluded from logs and error output, and never written to the index.
- **Input validation:** PDFs are checked by size, extension, and header; questions are bounded and checked for control characters.
- **Error handling:** Missing keys, damaged or stale indexes, rate limits, timeouts, and retriever failures produce clear user-facing messages.
- **LangChain APIs:** Uses `Document`, `CharacterTextSplitter`, `Embeddings`, `InMemoryVectorStore`, `BaseRetriever`, `ChatPromptTemplate`, LCEL, and `StrOutputParser`.

## Notes and Limitations

- The report is three pages, so its index is small and an in-memory vector store is sufficient.
- Fixed chunking uses word boundaries despite the fixed character target, so words are not cut.
- Changing `CHUNK_SIZE` or `CHUNK_OVERLAP` changes the index configuration and automatically triggers a rebuild.
- Dense retrieval falls back to keyword search if vector search is unavailable.
- Use a persistent vector database for larger document collections.
