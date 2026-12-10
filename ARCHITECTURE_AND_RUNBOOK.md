# Architecture and Runbook

## Visual architecture

![Assessment pipeline architecture](docs/assessment_pipeline.svg)

Files: [editable Draw.io diagram](docs/assessment_pipeline.drawio) · [SVG](docs/assessment_pipeline.svg) · [PNG](docs/assessment_pipeline.png)

## What the system does

It answers questions from supplied documents and SQLite databases without trusting the language model's memory. The model must call controlled tools, receives retrieved evidence, and then writes a grounded answer. The public API returns exactly `answer`, `citations`, and `status`; detailed evidence and traces remain internal.

## Full architecture

```text
                         INGESTION
PDF / DOCX / XLSX / TXT / images / other supported files
                         |
                  format-specific loaders
                         |
       source-aware sections (page, row, sheet, line range)
                         |
          configurable structural/character chunking
                         |
          OpenAI-compatible embedding endpoint (may be a separate provider)
                         |
      persistent Chroma cosine vector search
      + BM25 lexical index for exact terms and IDs

                          QUERY
User -> POST /ask -> adaptive routing decision + confidence
                         |
              OpenAI-compatible chat model
                         |
                 function/tool calling loop
                  /                     \
     search_documents              inspect_databases
     (vector + BM25/RRF)                  |
                                      query_database
                                    (read-only SQLite)
                  \                     /
                    cited tool evidence
                         |
                grounded final answer
                         |
             answer + citations + answered/not_found status
```

## Ingestion, step by step

1. `SourceRegistry` discovers supported documents and SQLite files automatically.
2. Each loader preserves the strongest natural boundary:
   - PDF: policy sections; scanned penalty-table rows are extracted by local OCR
   - Excel/CSV: configurable rows; currently one data row per chunk
   - DOCX: configurable line groups; currently 50 lines per chunk
   - images: description/transcription from the vision model
   - ordinary prose: sentence-aware character chunks with overlap
3. Every chunk receives a stable ID and citation such as `D01_Credit_Policy.pdf#page-2`.
4. The embedding endpoint converts chunks into vectors.
5. Chroma persists each vector together with its chunk text, stable chunk ID, and serialized source metadata in `data/chroma/`. It uses cosine similarity to find semantically related chunks.
6. BM25 statistics are built from the same chunk text in process. Dense retrieval handles meaning; BM25 protects exact names, codes, and identifiers.
7. Search results from Chroma and BM25 are joined by chunk ID and combined using reciprocal-rank fusion.

## Question answering, step by step

1. `/ask` receives `{"question":"..."}`.
2. Router V2 selects the intent, execution strategy, allowed tools, and confidence. Low-confidence wording receives one validated interpretation before deterministic rerouting.
3. Clear loan and document questions use direct paths, database questions receive only read-only SQL tools, and genuine multi-source questions use the full tool loop.
4. `search_documents` embeds the query, calculates cosine similarity and BM25 scores, then fuses both rankings with reciprocal-rank fusion.
5. Application-ID questions call deterministic read-only loan tools for lookup, EMI, DBR, effective rates, and eligibility; general SQLite questions use schema inspection and validated SQL.
6. SQL is opened in read-only mode. Mutating statements, multiple statements, excessive rows, and long-running queries are blocked.
7. The final model stage receives the evidence and writes the answer. Internal evidence is reduced to the required public fields only.
8. If evidence is absent, the response uses `not_found` and returns no citations.

## Start locally with Ollama

From the repository root:

```bash
source .venv/bin/activate
cp .env.ollama.example .env
python provider_check.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open:

- API documentation: `http://127.0.0.1:8000/docs`
- health/configuration: `http://127.0.0.1:8000/health`

Test a question:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the minimum credit score for a Personal Loan?"}'
```

## Switch to the assessment server

The supplied gateway provides chat and tool calling. No authorized gateway model supports `/embeddings`, so the current assessment profile uses local Ollama embeddings.

Copy the assessment template. Chat and embeddings may use different
OpenAI-compatible endpoints:

```bash
cp .env.gateway.example .env
```

Change only these values using the information they provide:

```env
AI_BASE_URL=...
AI_API_KEY=...
CHAT_MODEL=...
EMBEDDING_BASE_URL=...
EMBEDDING_API_KEY=...
EMBEDDING_MODEL=...
VISION_MODEL=...
```

Then run:

```bash
python provider_check.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Run the 11 supplied checks through the public API:

```bash
python evaluate.py --llm-judge
```

Because Ollama and the assessment gateway both expose the OpenAI protocol,
the application can use the gateway for chat/tool calling and Ollama for
embeddings without changing loaders, chunking, retrieval, tools, citations,
or evaluation.

## Two-minute architecture explanation

> The system has separate ingestion and query paths. During ingestion, it discovers each document, uses a format-specific loader, preserves source metadata such as page, row, sheet, or line range, and creates chunks. It calls an OpenAI-compatible embedding endpoint and stores vectors, text, and metadata in persistent local Chroma storage. BM25 ranks the same chunks lexically, and reciprocal-rank fusion combines both result lists. At query time, Router V2 returns an explainable execution plan. Clear loan and document requests use direct paths, database requests receive restricted read-only SQL tools, and genuine multi-source requests retain full function calling. The final answer is generated only from returned evidence; the API exposes only the required answer, citations, and status.

## What to demonstrate

1. Show `/health` and point out persistent Chroma, cosine vector search, BM25, and reciprocal-rank fusion.
2. Ask one document-policy question and one applicant question through `/ask`.
3. Ask one unsupported question and show `not_found` with no citations.
4. Open a returned citation and explain how page/section metadata prevents untraceable answers.
5. Show the evaluation report and explain that correctness is checked with known answers and expected sources, not by appearance alone.

## Important tradeoffs to explain

- Chroma PersistentClient demonstrates durable vector storage without requiring a separate database server; production could move the same collection behind a Chroma server.
- BM25 remains a lightweight in-process lexical index and is rehydrated from Chroma's persisted documents on startup.
- Hybrid retrieval improves both semantic recall and exact identifier matching.
- Structural chunks are preferred over arbitrary character cuts when the file format provides reliable boundaries.
- Deterministic routing improves observability, while model tool calling retains flexibility for ambiguous or multi-source questions.
- Read-only SQL and source citations reduce the damage caused by hallucinated model actions or claims.
