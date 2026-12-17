# Local PDF RAG

This project indexes digital PDFs and answers questions with citations to the source document and page. Files and extracted page text stay on the local filesystem. Chunk text and Ollama embeddings are indexed in PostgreSQL 18 with ParadeDB `pg_search` and `pgvector`. The application is an MCP HTTP server; it has no separate web frontend.

Scanned pages without embedded text are rejected. OCR, image input, URL ingestion, document deletion, authentication, and a web UI are not implemented.

## Architecture

```text
ingest_pdf(relative_path)
  → validate path/PDF and calculate SHA-256 document ID
  → save original and extracted page text under data/documents/<doc_id>/
  → chunk text, embed with Ollama, persist to ParadeDB

ask_question(question)
  → embed question and retrieve by vector, BM25, or hybrid RRF
  → require indexed filesystem metadata and evidence IDs
  → answer with the configured local Ollama model and page citations
```

The filesystem is the source of truth for originals, page text, and lifecycle metadata. PostgreSQL stores the searchable chunk index. The MCP tools call `IngestionService` and `QuestionService`; SQL is isolated in `db.py`.

## Project structure

```text
document-rag/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .env.example
├── documents/                 # input inbox; application reads only
├── data/                      # runtime data; excluded from Git
└── src/
    └── rag_ocr/
        ├── __init__.py
        ├── main.py
        ├── mcp_server.py
        ├── config.py
        ├── logging_setup.py
        ├── ingestion.py
        ├── validation.py
        ├── normalization.py
        ├── indexing.py
        ├── retrieval_qa.py
        ├── storage.py
        ├── db.py
        ├── ollama_client.py
        └── schema.sql
└── tests/
    ├── conftest.py
    ├── unit/
    └── integration/
```

`normalization.py` is an additional focused helper. There is no `ocr.py`: OCR is not implemented, and scanned pages are explicitly rejected.

## Prerequisites

- Python 3.11 or newer
- PostgreSQL 18 with compatible ParadeDB `pg_search` and `pgvector` extensions, running directly in WSL2 or on another configured host
- Ollama running locally with `qwen3-embedding:0.6b` and the configured answer model
- An MCP-compatible client to connect to the MCP endpoint

For PostgreSQL setup, install a ParadeDB build compatible with PostgreSQL 18 and ensure `pg_search` is in `shared_preload_libraries` before starting PostgreSQL. `pgvector` must also be installed. The application creates the `vector` and `pg_search` extensions, tables, and indexes at startup; the connecting role needs permission to create extensions and schema objects. Plain PostgreSQL without `pg_search` is not sufficient for BM25 search.

## Python setup

From the repository root in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

`requirements.txt` installs the project in editable mode with its test dependencies. Do not commit `.env`; `.env.example` contains placeholders only.

## Ollama configuration

Start Ollama and pull the models:

```powershell
ollama pull qwen3-embedding:0.6b
ollama pull qwen2.5:3b
```

The defaults are `OLLAMA_BASE_URL=http://localhost:11434`, `EMBEDDING_MODEL_ID=qwen3-embedding:0.6b`, and `GENERATION_MODEL_ID=qwen2.5:3b`. The embedding model returns 1024 dimensions, matching the database column. Update `.env` if the locally configured answer model or Ollama endpoint differs.

## Database configuration and initialization

Set either `DATABASE_URL` or the individual `DATABASE_HOST`, `DATABASE_PORT`, `DATABASE_NAME`, `DATABASE_USER`, and `DATABASE_PASSWORD` values in `.env`. `DATABASE_URL` takes precedence. The defaults target `localhost:5432` and database `document_rag`.

When the server starts, it runs the idempotent SQL in `src/rag_ocr/schema.sql`, then verifies that both extensions are present. Initialization does not drop existing data. The schema provides vector cosine search, ParadeDB BM25 search, and the document/chunk tables. Configure WSL2 networking so the Windows Python process can reach the PostgreSQL listener.

## Start the MCP server

```powershell
python -m rag_ocr.main
```

The server binds to `127.0.0.1:8000`; connect the MCP client to `http://127.0.0.1:8000/mcp`. Logging level can be set with `LOG_LEVEL`.

## MCP tools

- `ingest_pdf(relative_path: str)`: reads a PDF by relative path from `DOCUMENTS_INBOX` (default `documents`), validates and indexes it, and returns its SHA-256 document ID and status. Re-ingesting an already indexed hash is idempotent.
- `ask_question(question: str)`: searches indexed chunks and returns an answer, refusal status, and document/page citations. If retrieval or the model cannot provide valid evidence IDs, the service refuses instead of returning an unsupported answer.

Retrieval is selected by `RETRIEVAL_STRATEGY` (`vector`, `bm25`, or `hybrid`, default `hybrid`). Hybrid retrieval combines vector and BM25 ranks with RRF (`RRF_K`, default 60); it does not combine incompatible raw score scales. `RETRIEVAL_TOP_K` defaults to 5. `VECTOR_DISTANCE_THRESHOLD` defaults to the existing provisional 0.70 value and is applied only in vector-only mode.

## Document storage

The input inbox and persisted application data are separate. The application reads PDFs from `documents/` and does not modify that directory. For each SHA-256 document ID, it stores:

```text
data/documents/<doc_id>/
├── original.pdf
├── meta.json
└── pages/
    └── page_0001.txt
```

Metadata tracks status (`UPLOADED`, `PROCESSING`, `INDEXED`, or `FAILED`) and extracted-page references. Runtime `data/` is excluded from Git. Existing records using the previous `pages/0001.txt` filename remain readable.

## Tests

Run the unit suite, which uses fake repositories and Ollama clients:

```powershell
python -m pytest tests\unit -q
```

The four integration tests require a real compatible ParadeDB database. Set a dedicated test database URL before running them; they initialize the schema and create temporary records that are deleted after each check:

```powershell
$env:PARADEDB_TEST_DATABASE_URL = "postgresql://USER:PASSWORD@HOST:5432/TEST_DATABASE"
python -m pytest tests\integration -q
```

The integration suite checks vector retrieval, BM25 retrieval, hybrid RRF, persistence across separate connections, and transaction rollback. It must not be pointed at a database whose contents should not be changed.
