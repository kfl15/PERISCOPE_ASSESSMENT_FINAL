# Nodi Bank Loan Desk Assistant

For a complete laptop-to-laptop Codex handoff, start with [`CODEX_HANDOFF_PROMPT.md`](CODEX_HANDOFF_PROMPT.md).

Architecture: [visual diagram](docs/assessment_pipeline.svg) · [editable Draw.io source](docs/assessment_pipeline.drawio) · [runbook](ARCHITECTURE_AND_RUNBOOK.md)

One reusable pipeline combining the strongest ideas from the three preparation repos:

- **RAG MVP:** loading, chunking, persistent Chroma vectors, hybrid retrieval, and citations
- **Routing Engine:** source discovery, explainable routing, and SQLite access
- **Intent Pipeline:** deterministic pre-routing, validation, fallbacks, and traces

The chat model still performs real tool/function calling. The deterministic router is an advisory safety and observability layer, not a replacement for the agent loop.

For the complete explanation and interview walkthrough, read [`ARCHITECTURE_AND_RUNBOOK.md`](ARCHITECTURE_AND_RUNBOOK.md).

## Runtime profiles

- Fully local: `cp .env.ollama.example .env`
- Original Wi-Fi gateway: `cp .env.gateway.example .env`

Both profiles use the same application code and OpenAI-compatible client.

## Run locally with Ollama

The checked local-only rehearsal profile uses:

- chat/tool model: `qwen2.5:1.5b`
- embedding model: `qwen3-embedding:0.6b`
- vision model: `granite3.2-vision:2b`

```bash
cp .env.ollama.example .env
source .venv/bin/activate
python provider_check.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The supplied assessment documents are in `data/documents/`, and `loans.db` is
in `data/databases/`. The old generated rehearsal documents have been removed.

Dense vectors, chunk text, and source metadata persist in the local Chroma
collection at `data/chroma/`. That generated directory is intentionally ignored
by Git and is rebuilt automatically during startup when `AUTO_INGEST=1`.

If the embedding provider is unavailable during ingestion, the same chunks are
persisted in lexical-only mode and remain searchable with BM25. If embeddings
fail only at query time, that request automatically degrades to BM25 instead
of taking the assistant offline. `/health` and ingestion results expose the
active `hybrid` or `lexical_only` mode and the last dense-retrieval error.

## Assessment provider split

The supplied bank gateway currently exposes chat models but no working
`/embeddings` model. The assessment profile therefore uses the bank gateway
for chat/tool calling and local Ollama for multilingual embeddings:

```env
AI_BASE_URL=https://192.168.10.128/v1
AI_API_KEY=...
CHAT_MODEL=qwen-9b
SSL_CERT_FILE=../candidate-kit/candidate-kit/llm/caddy-root.crt

EMBEDDING_BASE_URL=http://127.0.0.1:11434/v1
EMBEDDING_API_KEY=ollama
EMBEDDING_MODEL=qwen3-embedding:0.6b
```

Install the local embedding model once with:

```bash
ollama pull qwen3-embedding:0.6b
```

## Change these inputs for another assessment

1. Put supplied documents in `data/documents/`.
2. Put supplied `.db`, `.sqlite`, or `.sqlite3` files in `data/databases/`.
3. Copy the matching runtime profile to `.env` and change only:

```env
AI_BASE_URL=...
AI_API_KEY=...
CHAT_MODEL=...
EMBEDDING_BASE_URL=...
EMBEDDING_API_KEY=...
EMBEDDING_MODEL=...
VISION_MODEL=...
```

No application code should need editing.

## First-time setup today

```bash
cd ASSESMENT_PIPELINE
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.ollama.example .env
python preflight.py
```

## Run onsite

```bash
source .venv/bin/activate
python preflight.py
python provider_check.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`provider_check.py` makes one embedding request and one forced tool-call request. It catches an incorrect URL, key, model name, or incompatible function-calling response before you start building. The first NumPy import can take several seconds, so wait for the result instead of interrupting it.

With `AUTO_INGEST=1`, documents are indexed during startup. Check readiness:

```bash
curl http://127.0.0.1:8000/health
```

Ask a question:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the minimum credit score for a Personal Loan?"}'
```

The response contains exactly `answer`, `citations`, and `status`. Status is
either `answered` or `not_found`. Interactive documentation is at
`http://127.0.0.1:8000/docs`.

## Supported inputs

- PDF: page-level text extraction; best-effort vision for image-only page content
- TXT, Markdown, log, HTML, JSON
- CSV and TSV with row citations
- DOCX and PPTX without extra packages
- XLSX without extra packages; legacy XLS needs optional `pandas` + `xlrd`
- PNG, JPG, JPEG, and WEBP through the provided vision model
- Any number of SQLite databases

Old binary `.doc` uses `antiword` if available; otherwise convert it to DOCX.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Configuration and ingestion status |
| POST | `/ask` | Grounded Loan Desk question answering |

## Pipeline

```text
Files -> format loaders -> source-aware chunks -> embeddings -> hybrid index
                                                           |
Question -> intent/source hint -> chat model tool loop -----+
                              -> search_documents -> cited excerpts
                              -> inspect_databases -> schema
                              -> query_database -> read-only rows
                              -> grounded answer + exact evidence + citations + trace
```

Dense similarity is fused with BM25 ranking, so semantic questions and exact IDs/names both work. SQLite connections use read-only mode, reject mutating SQL, limit returned rows, and enforce a query timeout.

Chroma uses persistent cosine vector search for dense retrieval. BM25 is rebuilt in process from the same persisted chunk text, and stable chunk IDs join both ranked lists before reciprocal-rank fusion.

## Run the supplied evaluation

With the API running on port 8000, execute all 11 supplied cases through the
public `/ask` endpoint:

```bash
python evaluate.py
```

Use `python evaluate.py --llm-judge` to add one secondary batch LLM review
after deterministic status, citation, and fact scoring. The LLM review is
reported separately and never overrides the deterministic score.

## What to explain in the walkthrough

1. **Why local Chroma:** it demonstrates a real persistent vector database while remaining embedded in the FastAPI process and requiring no separate server.
2. **Why hybrid retrieval:** Chroma embeddings handle meaning; BM25 protects exact business terms and identifiers.
3. **Why the model does not receive direct database access:** it calls a validated, read-only SQL tool.
4. **Why evidence is kept internally:** the agent validates supporting chunks or database rows, while the public response exposes only the required citations.
5. **Why deterministic routing plus agent tools:** the router adds a traceable hint, while tool calling handles ambiguous/multi-source questions.
6. **How correctness is measured:** known-answer terms, expected citations, absent-answer behavior, and tool traces.

## 90-minute priority order

1. Configure `.env`, copy data, run preflight.
2. Start API and verify `/health`.
3. Test one document question and one SQL question.
4. Fix only format/schema-specific issues discovered from the supplied data.
5. Add three evaluation cases and run them.
6. Use remaining time for prompt/retrieval tuning—not new features.

