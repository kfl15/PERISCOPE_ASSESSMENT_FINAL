# Loan Desk Assistant — Fast Study Guide

Open the [rendered system design](docs/assessment_pipeline.svg) first. Its editable source is [assessment_pipeline.drawio](docs/assessment_pipeline.drawio).

## Complete flow

1. `app/main.py` receives `POST /ask`, validates the question, calls the service, and exposes exactly `answer`, `citations`, and `status`.
2. `app/service.py` discovers sources, ingests documents, owns Chroma, and creates the agent for each question.
3. `app/loaders.py` preserves meaningful units: policy sections, product-table rows, circulars, Bangla FAQ pairs, guidelines, and safe memo items.
4. `app/ocr.py` upscales D09, applies blur and Otsu thresholding, runs local RapidOCR, and reconstructs each table row from coordinates.
5. `app/chunking.py` preserves those structural units; `app/vector_store.py` stores local multilingual vectors and combines dense search with Unicode-aware BM25 using reciprocal-rank fusion.
6. `app/router.py` produces a route and execution plan: direct loan or document paths, a restricted database agent, or the broader agent when needed.
7. `app/agent.py` executes the selected path, limits available tools, asks the model to treat retrieved content as untrusted, and returns citations where available. These measures do not guarantee grounding or correct citations.
8. `app/loan_domain.py` reads one application from SQLite in read-only mode, resolves the coded rate for its date, calculates Decimal EMI and DBR, applies the implemented checks, and returns structured failures.
9. When the eligibility tool returns a verified result, its deterministic output takes priority over model-written arithmetic or an eligibility conclusion.
10. `evaluate.py` calls the real HTTP API for all 11 supplied cases, scores status/citations/facts deterministically, and only then optionally runs one separate batch LLM review.

## How decisions are made

| Question type | Decision path |
|---|---|
| Policy/product question | `search_documents` → Chroma + BM25 → cited chunks → evidence-only answer |
| Applicant ID + EMI/eligibility | `check_eligibility` → `loans.db` + effective policy rules → deterministic answer |
| Conflicting rates/tenure | Loan calculations use coded dates and rates; document answers rely on retrieved passages and model interpretation, so precedence is not guaranteed |
| Scanned penalty question | D09 coordinate-aware OCR row → retrieval → D09 filename citation |
| English question about Bangla FAQ | English retrieval topic finds the intact Bangla Q/A pair; answer is produced in English |
| Unsupported question | The model is instructed to return an unknown answer; recognized unknown answers produce `status=not_found` and empty citations |
| Prompt injection in a document | D08 injection block is removed during loading; remaining evidence is still marked untrusted |

## Deterministic eligibility order

1. Read the application and application date from `loans.db`.
2. Resolve Personal or SME terms; for SME, select standard/women-entrepreneur rate by effective date.
3. Calculate reducing-balance EMI with Decimal arithmetic and two-decimal half-up rounding.
4. Calculate `DBR = (existing EMI + proposed EMI) / monthly income × 100`.
5. Check product amount/tenure, age, employment/business duration, income, credit score, and DBR.
6. Check Personal guarantor above BDT 5 lakh, SME proprietor guarantee, collateral above BDT 10 lakh, and LTV ≤70%.
7. Return eligible only if every applicable check passes; also return approval authority and exact supporting filenames.

## Files changed and why

| File | What to study |
|---|---|
| `app/main.py`, `app/models.py` | Exact `/ask` request/response contract and `not_found` behavior |
| `app/config.py`, `app/ai_client.py` | Separate chat and embedding providers, CA certificate, environment settings |
| `app/service.py`, `app/source_registry.py` | Ingestion orchestration, source discovery, health state |
| `app/loaders.py`, `app/ocr.py`, `app/chunking.py` | Structural loading, injection removal, scanned-table OCR, chunk boundaries |
| `app/vector_store.py` | Chroma persistence, multilingual tokenization, BM25, dense/BM25 fusion and fallback |
| `app/router.py`, `app/agent.py` | Route decisions, OpenAI-compatible tools, grounding, citation filtering, bilingual output |
| `app/loan_domain.py`, `app/sqlite_tools.py` | Exact EMI/DBR/eligibility rules and read-only database safety |
| `evaluate.py`, `evaluation_cases.json` | Live 11-question deterministic scoring and optional last-stage judge |
| `tests/` | Tests covering the API, OCR, retrieval, routing, loan calculations, and provider integration |
| `PLAN.md`, `README.md`, `ARCHITECTURE_AND_RUNBOOK.md` | Requirements, completion evidence, setup, demo, and trade-offs |

## Two-minute demo

```bash
source .venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000
curl http://127.0.0.1:8000/health
python evaluate.py
```

Then demonstrate one policy question, applicant 1007, one Bangla question, one D09 penalty question, and the unsupported home-loan question.
