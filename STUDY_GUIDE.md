# Loan Desk Assistant — Fast Study Guide

Open the [rendered system design](docs/assessment_pipeline.svg) first. Its editable source is [assessment_pipeline.drawio](docs/assessment_pipeline.drawio).

## Complete flow

1. `app/main.py` receives `POST /ask`, validates the question, calls the service, and exposes exactly `answer`, `citations`, and `status`.
2. `app/service.py` discovers sources, ingests documents, owns Chroma, and creates the agent for each question.
3. `app/loaders.py` preserves meaningful units: policy sections, product-table rows, circulars, Bangla FAQ pairs, guidelines, and safe memo items.
4. `app/ocr.py` upscales D09, applies blur and Otsu thresholding, runs local RapidOCR, and reconstructs each table row from coordinates.
5. `app/chunking.py` preserves those structural units; `app/vector_store.py` stores local multilingual vectors and combines dense search with Unicode-aware BM25 using reciprocal-rank fusion.
6. `app/router.py` identifies application-ID questions as loan decisions and policy questions as document retrieval; the route is a hint, while the model still performs real tool calls.
7. `app/agent.py` forces evidence collection, executes tools, treats all returned content as untrusted, filters citations, preserves question language, and produces `not_found` when evidence is absent.
8. `app/loan_domain.py` reads one application from SQLite in read-only mode, resolves the rate valid on its date, calculates Decimal EMI and DBR, checks every rule, and returns structured failures.
9. Deterministic application output replaces the model's answer if its arithmetic or eligibility conclusion drifts; the model cannot turn a failed application into an eligible one.
10. `evaluate.py` calls the real HTTP API for all 11 supplied cases, scores status/citations/facts deterministically, and only then optionally runs one separate batch LLM review.

## How decisions are made

| Question type | Decision path |
|---|---|
| Policy/product question | `search_documents` → Chroma + BM25 → cited chunks → evidence-only answer |
| Applicant ID + EMI/eligibility | `check_eligibility` → `loans.db` + effective policy rules → deterministic answer |
| Conflicting rates/tenure | Effective date and authority: November D05 supersedes July D04 and the original SME sheet for the same terms |
| Scanned penalty question | D09 coordinate-aware OCR row → retrieval → D09 filename citation |
| English question about Bangla FAQ | English retrieval topic finds the intact Bangla Q/A pair; answer is produced in English |
| Unsupported question | Canonical unknown answer → `status=not_found` → empty citations |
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
| `tests/` | 38 tests covering API, OCR, retrieval, security, loan failures, and provider integration |
| `PLAN.md`, `README.md`, `ARCHITECTURE_AND_RUNBOOK.md` | Requirements, completion evidence, setup, demo, and trade-offs |

## Two-minute demo

```bash
source .venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000
curl http://127.0.0.1:8000/health
python evaluate.py
```

Then demonstrate one policy question, applicant 1007, one Bangla question, one D09 penalty question, and the unsupported home-loan question.
