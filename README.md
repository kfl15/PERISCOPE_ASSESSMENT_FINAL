# Nodi Bank Loan Desk Assistant

Architecture: [visual diagram](docs/assessment_pipeline.svg) · [editable Draw.io source](docs/assessment_pipeline.drawio) · [runbook](ARCHITECTURE_AND_RUNBOOK.md) · [one-page design note](DESIGN_NOTE.pdf) ([Markdown](DESIGN_NOTE.md)) · [recorded benchmark summary](benchmark_results.json) · [offline routing report](offline_routing_report.json) · [router study notes](docs/ROUTER_STUDY.md) · [presentation preparation](docs/PRESENTATION_GUIDE.md)

One reusable pipeline combining the strongest ideas from the three preparation repos:

- **RAG MVP:** loading, chunking, persistent Chroma vectors, hybrid retrieval, and citations
- **Routing Engine:** source discovery, explainable routing, and SQLite access
- **Intent Pipeline:** deterministic pre-routing, validation, fallbacks, and traces

Router V2 returns an executable plan. Clear loan and document questions take direct paths, database questions receive only read-only database tools, and multi-source questions retain the full tool-calling loop. Low-confidence wording may receive one LLM interpretation and a deterministic reroute; unresolved requests use the broader agent.

For the complete explanation and interview walkthrough, read [`ARCHITECTURE_AND_RUNBOOK.md`](ARCHITECTURE_AND_RUNBOOK.md).

[Follow one request from FastAPI to the answer](docs/QUESTION_WALKTHROUGH.md) for the class directory, debugger setup and recorded execution paths.

## Try semantic routing locally

V3 is opt-in. Run these commands from the repository root with the local provider configured. A fresh directory keeps this experiment separate from your usual Chroma index. Vision is disabled for the recorded benchmark.

```bash
export ROUTER_MODE=semantic SEMANTIC_STRICT=1 ENABLE_VISION=0
export CHROMA_PATH="$(mktemp -d)" AUTO_INGEST=0
.venv/bin/python -c 'from app.config import Settings; from app.service import AssistantService; print(AssistantService(Settings()).ingest())'
.venv/bin/python evaluate_router.py --semantic --cases tests/fixtures/semantic_regressions.json --output "$CHROMA_PATH/regressions.json"
.venv/bin/python evaluate_router.py --semantic --cases tests/fixtures/semantic_challenge.json --output "$CHROMA_PATH/challenge.json"
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Use `--semantic-only` in place of `--semantic` for a faster V3-only check. Add `--no-resolver` to disable chat planning while retaining embeddings. The challenge measures first-route selection on 200 questions. For the 11 original cases use `evaluate.py` against the running API or `evaluate.py --local-mode semantic --output "$CHROMA_PATH/answers.json"` in the configured shell for internal tool counts. See [the V3 progress log](planAndProgress.md) and [comparison](docs/v3-baseline-2026-12-22.json).

```mermaid
flowchart LR
    Q[Question] --> E[Query embedding]
    E --> I[Closest intent examples]
    E --> P[Passages and BM25]
    E --> S[Schema descriptions]
    I --> R[Route selection]
    P --> R
    S --> R
    R -->|clear| T[Allowed tools]
    R -->|uncertain| L[Validated planner]
    L --> T
    L -->|unsupported| N[not_found]
    T --> V[Evidence and citation checks]
    V --> A[Public answer]
```

V3 embeds bilingual examples and schema descriptions once per service and refreshes them when the schema, examples or embedding model change. It matches the two nearest examples per intent and uses passage, schema and lexical evidence. Scores are provisional ranking signals. A planner may select one available tool bundle. It cannot change the question, applicant ID or product. Missing or invalid plans lead to `not_found`. The public API fields are unchanged.

Check `/health` for `router_mode`, `last_semantic_query`, `semantic_error` and `vector_store.dense_available`. Strict mode requires a successful dense lookup when documents are present and an index built with the configured model. Re-ingest into a separate directory when switching models. In normal mode an outage can fall back to V2 signals and BM25. A degraded status marks that condition. The latest query status is diagnostic and may change after another request.

Stop the test server and open a new terminal to restore the original environment. The default remains `ROUTER_MODE=adaptive`.

## Runtime profiles

- Fully local: `cp .env.ollama.example .env`
- Original Wi-Fi gateway: `cp .env.gateway.example .env`

Both profiles use the same application code and OpenAI-compatible client.

The default `ROUTER_MODE=adaptive` enables Router V2. Set `ROUTER_MODE=legacy`
to compare its decisions with the preserved advisory routing logic. This mode
uses the current agent implementation; it is not a replay of the complete
original application revision.

## Run locally with Ollama

The checked local-only rehearsal profile uses:

- chat/tool model: `qwen2.5:1.5b`
- embedding model: `qwen3-embedding:0.6b`
- vision model: `granite3.2-vision:2b`

```bash
ollama pull qwen2.5:1.5b
ollama pull qwen3-embedding:0.6b
# Optional when using the vision model:
ollama pull granite3.2-vision:2b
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

The loan calculations and some document-processing rules are specific to the
Nodi Bank assessment. Review and update those rules before using other data;
changing the input files alone does not adapt the eligibility logic.

## First-time setup today

Use Python 3.11 or 3.12; the pinned RapidOCR package does not support Python 3.13+.

```bash
python3.12 -m venv .venv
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
Question -> Router V2 decision + confidence
             | direct loan -> deterministic eligibility service
             | direct docs -> retrieval -> grounded synthesis
             | database    -> restricted read-only SQL agent
             | uncertain   -> one validated interpretation -> reroute
             | multi-source/fallback -> full tool-calling agent
                                      -> grounded answer + citations + internal trace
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

Compare the original and adaptive routers on the 30 labeled routing cases:

```bash
python evaluate_router.py
```

Use `python evaluate_router.py --calibrate` to test thresholds `0.60` through
`0.90` on 20 calibration cases and verify the selected value on 10 held-out
cases. `--no-resolver` provides a fast offline deterministic check.

To reproduce the design note's controlled tool-selection failure without a
live model, run `python simulate_tool_failure.py`. The fake model deliberately
returns no tool call twice; this is a simulation, not a benchmark.

## What to explain in the walkthrough

1. **Why local Chroma:** it demonstrates a real persistent vector database while remaining embedded in the FastAPI process and requiring no separate server.
2. **Why hybrid retrieval:** Chroma embeddings handle meaning; BM25 protects exact business terms and identifiers.
3. **Why the model does not receive direct database access:** it calls a validated, read-only SQL tool.
4. **Why evidence is kept internally:** tool results and traces can be inspected internally, while the public response exposes citations. Citations do not by themselves prove that an answer is correct.
5. **Why adaptive routing plus agent tools:** clear requests use short deterministic or restricted paths, while genuine multi-source requests retain flexible tool calling.
6. **How correctness is measured:** known-answer terms, expected citations, absent-answer behavior, and tool traces.

## 90-minute priority order

1. Configure `.env`, copy data, run preflight.
2. Start API and verify `/health`.
3. Test one document question and one SQL question.
4. Fix only format/schema-specific issues discovered from the supplied data.
5. Add three evaluation cases and run them.
6. Use remaining time for prompt/retrieval tuning—not new features.

