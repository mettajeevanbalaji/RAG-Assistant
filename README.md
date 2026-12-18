# Invest Telangana RAG Assistant

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C)](https://python.langchain.com/)

A ground-source question-answering assistant for the **Invest Telangana Global Summit 2026 report**. It combines keyword search and Gemini embeddings, answers only from retrieved report text, and shows every source chunk used for verification.

> Gemini access requires a Google AI API key. The test suite is fully offline and uses stand-in models; no API key or network access is required to run tests.

## What it does

- Retrieves relevant PDF sections with **BM25 + Gemini vector search**
- Merges rankings with weighted **Reciprocal Rank Fusion**
- Generates cited answers through a grounded LangChain prompt
- Shows page numbers and rank metadata for each source chunk
- Provides both a **Streamlit chat UI** and a **terminal interface**
- Falls back to keyword retrieval when the Gemini embedding service is unavailable
- Validates and invalidates a stale or damaged JSON index automatically

## How it works

```mermaid
flowchart LR
    PDF[Report PDF] --> LOAD[Validate and extract pages]
    LOAD --> CHUNK[800-character chunks]
    CHUNK --> EMBED[Gemini embeddings]
    EMBED --> INDEX[(JSON index)]

    QUESTION[Question] --> RETRIEVE[Hybrid retrieval]
    INDEX --> RETRIEVE
    RETRIEVE --> CONTEXT[Top-k chunks]
    CONTEXT --> PROMPT[Grounded prompt]
    PROMPT --> GEMINI[Gemini answer]
    GEMINI --> UI[Streamlit or CLI]
```

The PDF is split into overlapping chunks. Each query runs against both an in-memory BM25 index and the saved dense-vector index, then Reciprocal Rank Fusion combines the rankings before the final context is sent to Gemini.

## Quick start

### Requirements

- Python 3.10 or newer
- A Google AI API key for live ingestion and answer generation
- Network access for Gemini API calls

Create a key in [Google AI Studio](https://aistudio.google.com/apikey).

### 1. Clone and enter the project

```bash
git clone https://github.com/mettajeevanbalaji/RAG-Assistant.git
cd RAG-Assistant/invest_telangana_rag
```

### 2. Create a virtual environment

**macOS/Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### 3. Configure Gemini

Open `.env` and replace the placeholder:

```dotenv
GOOGLE_API_KEY=your_api_key_here
```

`GEMINI_API_KEY` is also accepted as a fallback. You can instead enter the key in the Streamlit sidebar; keys entered there remain in memory for the browser session.

### 4. Build the index

```bash
python ingest.py
```

The command validates the bundled PDF, creates chunks and embeddings, and writes `data/index/{manifest,chunks,vectors}.json`.

### 5. Start the app

```bash
streamlit run app.py
```

Open the URL printed by Streamlit, then ask a question or choose a suggested prompt.

## Try it

```text
How much investment was pledged at the summit?
Where and when was the summit held?
What are CURE, PURE and RARE?
Which sectors attracted the most investment?
What investment incentives does the report describe?
```

## Command line

Generate an answer:

```bash
python query.py "What are CURE, PURE and RARE?"
```

Show matching chunks without calling Gemini:

```bash
python query.py "What is CURE?" --retrieve-only
```

Search by keywords only:

```bash
python query.py "What is CURE?" --dense-weight 0
```

Control the number of retrieved chunks:

```bash
python query.py "What is CURE?" --top-k 6
```

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `GOOGLE_API_KEY` | unset | Primary Google AI API key |
| `GEMINI_API_KEY` | unset | Alternative API-key name |
| `GEMINI_GEN_MODEL` | `gemini-3.5-flash-lite` | Model used to generate answers |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Model used to embed PDF chunks |
| `CHUNK_SIZE` | `800` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `100` | Character overlap between chunks |
| `TOP_K` | `4` | Default number of chunks retrieved |

If a model is unavailable, set `GEMINI_GEN_MODEL` or `GEMINI_EMBED_MODEL` to a model enabled for your Google AI project.

Changing chunking or embedding settings creates a different index. The app rebuilds automatically when the loaded index is missing or stale.

## Project structure

```text
invest_telangana_rag/
├── app.py                  # Streamlit interface
├── ingest.py               # Index-building CLI
├── query.py                # Question-answering CLI
├── data/
│   └── Invest Telangana Global Summit 2026 Report.pdf
└── rag/
    ├── config.py           # Environment settings and validation
    ├── loaders.py          # PDF validation and loading
    ├── chunking.py         # Character chunking
    ├── models.py           # Gemini chat and embedding models
    ├── ingestion.py        # Index creation, loading, and invalidation
    ├── retrievers.py       # BM25 and hybrid retrieval
    ├── generation.py       # Grounded LangChain generation
    ├── service.py          # Shared UI and CLI service
    └── errors.py           # Safe, actionable error messages
```

## Tests

```bash
cd invest_telangana_rag
python -m pytest
```

The suite uses stand-in embeddings and chat models for retrieval and generation tests, so it does not require credentials or network access.

## Implementation notes

- **Shared service:** `RagService` provides the retrieval and generation API used by both interfaces.
- **Grounding:** Retrieved text is treated as untrusted context, and the generation prompt requires answers to stay within that context.
- **Safe configuration:** API keys use `SecretStr` and are redacted from user-facing errors.
- **Validation:** PDF size/type/header, question length/control characters, and index settings are checked.
- **Resilience:** Dense retrieval failures degrade to BM25 instead of stopping the entire query.
- **Index safety:** The index uses JSON files rather than `pickle`, avoiding executable deserialization.
- **Scale:** The bundled report is small, making an in-memory vector store appropriate. Larger document collections should use a persistent vector database.

## Known limitations

- Live Gemini calls and the PDF ingestion UI have not been end-to-end tested in every host environment.
- Answers are limited to the content in the bundled report.
- Fixed-size chunks may split a sentence at the chunk boundary.
- The index is local to `invest_telangana_rag/data/index`.
- Replacing the PDF or changing chunk or embedding settings requires rebuilding the index.
