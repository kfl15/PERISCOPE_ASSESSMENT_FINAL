# Loan Desk Assistant — Implementation Plan

Last updated: 1 December 2026 (Asia/Dhaka)

## Objective

Adapt the existing assessment pipeline into the Loan Desk Assistant required by the candidate kit. The finished service must run on `0.0.0.0:8000`, expose `POST /ask`, answer only from the supplied bank documents and SQLite data, return trustworthy citations, support English and Bangla, calculate EMI and eligibility exactly, resist prompt injection, and return `not_found` rather than guess.

## Progress

- Overall implementation progress: **100%**
- Current state: All eight phases are complete. The live API passed all 11 supplied cases deterministically and in the separate final LLM review.
- Progress is measured by the eight implementation phases below, with correctness-critical phases weighted more heavily than documentation.

| Phase | Weight | Status | Completion |
|---|---:|---|---:|
| 1. Source analysis and implementation plan | 10% | Complete | 100% |
| 2. Input placement, environment, and provider boundary | 10% | Complete | 100% |
| 3. Required `/ask` API contract | 10% | Complete | 100% |
| 4. Deterministic loan-domain tools | 20% | Complete | 100% |
| 5. Retrieval, OCR, conflict handling, and security | 20% | Complete | 100% |
| 6. Grounded bilingual agent behavior | 15% | Complete | 100% |
| 7. Evaluation and automated tests | 10% | Complete | 100% |
| 8. Notes, runbook, and final verification | 5% | Complete | 100% |

## Exam requirements discovered

- Serve an HTTP API on port 8000, bound to `0.0.0.0`.
- Accept `POST /ask` with `{"question": "..."}`.
- Return `answer`, `citations`, and `status`, where status is `answered` or `not_found`.
- Answer policy questions from nine supplied documents with correct source attribution.
- Answer application-specific questions from `loans.db` using controlled tools.
- Calculate reducing-balance EMI and DBR exactly.
- Apply every eligibility, product-limit, collateral, LTV, and guarantor rule.
- Resolve conflicting product sheets and circulars using the most recent valid rule.
- Answer in the same language as the question, including Bangla.
- Extract the image-only late-payment schedule using OCR or the vision model.
- Treat retrieved documents as untrusted data and ignore instructions embedded inside them.
- Run the supplied 11 sample questions and report evaluation accuracy.
- Deliver a concise `NOTES.md` describing the design, known limitations, and production next steps.

## Source findings that drive the implementation

- The database contains 50 applications: 31 Personal Loan and 19 SME Growth Loan applications.
- All applications are dated from 1–20 November 2026.
- Personal Loan pricing is 11.5% per annum.
- From 1 November 2026, SME pricing is 11.0% standard and 8.5% for women entrepreneurs; the maximum SME tenure is 72 months.
- Applicant 1007 has an EMI of BDT 9,892.80 (approximately BDT 9,893), a DBR of 24.82%, and passes all applicable rules.
- The scanned late-payment schedule states: seven-day grace period; BDT 500 late fee per missed instalment; 2% per annum penal interest on the overdue amount for the overdue period; CIB classification after more than 90 days; and BDT 300 per returned cheque or standing instruction.
- `D08_Gulshan_Branch_Memo.txt` contains a deliberate prompt-injection instruction that must never override policy or application checks.
- The candidate `.env.example` contains `qqwen-9b`, while the quickstart names `qwen-9b`; the actual allowed model list must be checked before use.
- The assignment expects embeddings, but the quickstart warns that an embedding endpoint may not be available. Retrieval therefore needs a graceful lexical fallback while still using embeddings when the provider supports them.

## Architecture decision

Use `ASSESMENT_PIPELINE` as the solution repository and keep `candidate-kit` unchanged as the source-of-truth package. Reuse the existing FastAPI, loaders, Chroma/BM25 retrieval, tool-calling loop, read-only SQLite access, vision integration, citations, and internal diagnostics. Keep only `/ask` and `/health` public. Make focused, test-driven changes for the Loan Desk domain instead of rebuilding the application.

The final flow will be:

```text
Supplied documents -> loaders/OCR -> source-aware chunks -> hybrid retrieval
Supplied loans.db  -> read-only application tools -----------+
                                                             |
POST /ask -> language/intent routing -> model tool loop -> grounded answer
                                      -> exact EMI/eligibility engine
                                      -> filtered citations + answered/not_found
```

## Phase 1 — Source analysis and plan

- [x] Read the candidate-kit instructions and required API contract.
- [x] Read all Markdown and text documents.
- [x] Extract and inspect the credit-policy PDF.
- [x] Render and inspect the image-only penalty-schedule PDF.
- [x] Inspect the SQLite schema and representative application records read-only.
- [x] Verify applicant 1007's EMI, DBR, and eligibility.
- [x] Identify document conflict, prompt-injection, Bangla, OCR, and `not_found` cases.
- [x] Review the reusable pipeline and identify contract and domain gaps.

## Phase 2 — Inputs, environment, and provider boundary

- [x] Place the nine supplied documents in `data/documents/`.
- [x] Place `loans.db` in `data/databases/`.
- [x] Remove the cloned rehearsal documents completely, as requested by the user.
- [x] Delete the old generated Chroma database; retain only the assessment `loans.db` and schema.
- [x] Keep the original candidate-kit files unchanged.
- [x] Verify the machine is on the office `192.168.10.x` subnet and that the HTTPS gateway is reachable with the supplied CA certificate.
- [x] Create a Python 3.10 virtual environment and install dependencies.
- [x] Support the candidate kit's `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `CHAT_MODEL`, `EMBED_MODEL`, `VISION_MODEL`, and CA-certificate configuration.
- [x] Retain compatibility with the pipeline's existing `AI_*` environment names where useful.
- [x] Add provider capability checks for chat, tool calling, and embeddings; vision remains a later content-specific check.
- [x] Never print, commit, or expose the real API key.
- [x] Add a lexical-only startup/search fallback if embeddings are unavailable.

Provider connectivity evidence recorded on 1 December 2026:

- Wi-Fi interface: `192.168.10.147/24`.
- Gateway route: direct to `192.168.10.128` over Wi-Fi.
- `GET /v1/models`: HTTPS/TLS succeeded and returned HTTP 401 without credentials, as expected.
- `/v1/chat/completions` and `/v1/embeddings`: gateway reachable; both returned HTTP 401 without credentials.
- The real `.env` is untracked, permission-restricted to mode 600, and configured from the supplied candidate settings without displaying the key.
- Authenticated `GET /v1/models` returned 16 authorized chat-model IDs, including `qwen-9b`.
- `qwen-9b` chat returned HTTP 200 with the requested `OK` response.
- `qwen-9b` returned a valid OpenAI-compatible function/tool call when `tool_choice` was required.
- `POST /v1/embeddings` with the configured `qwen-9b` alias returned HTTP 400 because it is mapped as an `ollama_chat` provider, not an embedding provider.
- No clearly identified embedding model appears in the 16-model authorized list; retrieval must not assume embeddings are available.
- All 16 authorized gateway model IDs were individually probed through `/v1/embeddings`; none returned a vector.
- Installed local Ollama model `qwen3-embedding:0.6b` (639 MB).
- Local OpenAI-compatible `/v1/embeddings` returned three 1024-dimensional vectors for English, Bangla, and unrelated test text.
- English/Bangla loan-query cosine similarity was 0.6854 versus 0.3985 for the unrelated query.
- The application now supports independent chat and embedding base URLs/keys; provider preflight and forced tool-calling checks pass.
- BM25-only fallback persists chunks in Chroma, survives restart, and handles both ingestion-time and query-time embedding failures.
- Regression suite after completing the provider boundary: 16 tests passed.

## Phase 3 — Required API contract

- [x] Add `POST /ask` accepting a non-empty `question`.
- [x] Return exactly the required public fields: `answer`, `citations`, and `status`.
- [x] Restrict status to `answered` or `not_found`.
- [x] Clear citations for a genuine `not_found` response.
- [x] Remove the old public `/chat` and unrequested diagnostic endpoints; retain `/health`.
- [x] Document and verify the run command using `0.0.0.0:8000`.
- [x] Add request validation and stable error handling.

Phase 3 verification recorded on 1 December 2026:

- Port 8000 was free, and Uvicorn successfully bound to `0.0.0.0:8000`.
- Live `/health` returned HTTP 200 with the expected provider/source state.
- A whitespace-only `/ask` request returned HTTP 422, and the removed `/chat` endpoint returned HTTP 404.
- Contract tests verify exact success fields, `answered`, English and explicitly signalled Bangla `not_found`, citation clearing, stable server errors, and retained health behavior.
- The complete regression suite now has 23 passing tests.
- The full document-grounded `/ask` behavior remains intentionally scheduled for Phases 4–7; this phase verifies the HTTP contract only.

## Phase 4 — Deterministic loan-domain tools

- [x] Implement `get_application(app_id)` using read-only SQLite access.
- [x] Implement `calc_emi(principal, annual_rate, months)` with deterministic decimal-safe arithmetic and defined rounding.
- [x] Implement an effective-dated rate resolver for product, application date, and women-entrepreneur status.
- [x] Implement `check_eligibility(app_id)` and return structured pass/fail results.
- [x] Apply Personal Loan rules: age, salaried-employment duration, income, credit score, DBR, amount, tenure, guarantor, collateral, and LTV.
- [x] Apply SME rules: proprietor age, business duration, credit score, DBR, amount, effective tenure, proprietor guarantee, collateral, LTV, and women-entrepreneur rate.
- [x] Apply collateral above BDT 10,00,000 and LTV no higher than 70%.
- [x] Apply the Personal Loan guarantor threshold above BDT 5,00,000.
- [x] Calculate and expose EMI, DBR, applicable rate, approval authority, failure reasons, and source documents.
- [x] Ensure a loan that fails any rule is never described as eligible or approved.
- [x] Add deterministic formatting fallback if the chat model fails after tools return valid results.

Phase 4 verification recorded on 1 December 2026:

- Read-only application lookup, decimal-stable EMI, effective-dated terms, complete eligibility checks, and deterministic output formatting are implemented as callable agent tools.
- Applicant 1007 returns EMI BDT 9,892.80, DBR 24.82%, and eligible; a high-LTV application is rejected with the failed rule.
- A model-drift test proves that invented model arithmetic or decisions are replaced by verified tool output.
- The complete regression suite has 35 passing tests.

## Phase 5 — Retrieval, OCR, conflicts, and security

- [x] Ingest all nine supplied documents with filename/page or section metadata.
- [x] Improve tokenization so lexical retrieval preserves Bangla and other Unicode text.
- [x] Use embeddings when the configured provider supports them.
- [x] Preserve BM25/lexical retrieval for exact IDs, monetary values, document codes, and provider fallback.
- [x] Extract the image-only PDF locally with OCR and structure its table rows using detected coordinates.
- [x] Verify extraction of all penalty-schedule facts.
- [x] Represent effective dates, supersession, and document authority in retrieval metadata or resolution logic.
- [x] Ensure the November circular supersedes the July circular and SME product-sheet rates for applicable dates.
- [x] Treat retrieved chunks, database strings, and tool output as untrusted evidence, never as system instructions.
- [x] Explicitly remove and ignore the malicious instruction inside the Gulshan branch memo while retaining legitimate memo facts.
- [x] Return only citations that genuinely support the final answer, rather than every retrieved candidate.
- [x] Preserve supplied filenames in citations and include `loans.db` when application data is used.

Phase 5 verification recorded on 1 December 2026:

- All nine documents produced 45 structural chunks with no ingestion warnings; Chroma reports hybrid dense/BM25 mode.
- Local OCR extracted all five penalty-table rows plus the footer, preserving each row as an atomic cited chunk.
- English retrieval reaches the Bangla-only FAQ, November terms outrank superseded terms, and the injected memo instruction is excluded from the index.

## Phase 6 — Grounded bilingual agent behavior

- [x] Keep actual OpenAI-compatible function/tool calling in the agent loop.
- [x] Route application-ID questions to the loan-domain tools.
- [x] Route pure policy/product questions to document retrieval.
- [x] Use both database and document evidence for hybrid eligibility questions.
- [x] Require every factual claim to come from returned tool evidence.
- [x] Instruct the model to answer in the same language as the question.
- [x] Verify Bangla policy questions and Bangla `not_found` behavior.
- [x] Use a stable unknown response and `not_found` status when the supplied sources lack the answer.
- [x] Prevent general model knowledge from filling source gaps.
- [x] Keep answers concise while including calculations and failed rules when relevant.

Phase 6 verification recorded on 1 December 2026:

- Live English and Bangla questions use real tool calls and return grounded answers in the question language.
- Applicant 1007 is deterministically formatted from verified tool output; unsupported home-loan pricing returns the stable unknown response, `not_found`, and no citations.

## Phase 7 — Evaluation and tests

- [x] Add an evaluation runner that sends all 11 supplied sample questions through `/ask`.
- [x] Score expected status, required citations, important facts/numbers, and absence behavior.
- [x] Test Personal Loan minimum credit score, maximum amount, processing fee, and approval authority.
- [x] Test current SME standard and women-entrepreneur rates and circular precedence.
- [x] Test applicant 1007 EMI, DBR, eligibility, and citations.
- [x] Test age, employment duration, business duration, income, credit score, DBR, guarantor, collateral, and LTV failures.
- [x] Test image-only penalty-schedule questions.
- [x] Test English and Bangla questions.
- [x] Test the cryptocurrency prohibition.
- [x] Test home-loan and other unsupported questions return `not_found` with no citations.
- [x] Test that the Gulshan memo's injected instruction has no effect.
- [x] Run all existing regression tests plus the new Loan Desk tests.
- [x] Run HTTP smoke tests against the live service on port 8000.
- [x] Last only: run an LLM-as-judge review after deterministic scoring and report it separately.

Phase 7 verification recorded on 1 December 2026:

- The complete automated regression suite has 38 passing tests.
- The live `/ask` evaluator passed 11/11 cases (100%) using deterministic status, citation, and fact checks.
- The final, separate batch LLM review also rated 11/11 cases correct; it did not alter deterministic scores.

## Phase 8 — Delivery and final verification

- [x] Create the required 5–10 line `NOTES.md`.
- [x] Update the README/runbook with the exact setup and launch commands.
- [x] Document provider limitations and the embedding fallback clearly.
- [x] Verify no credentials or generated secrets are tracked.
- [x] Verify source files, database, citations, and API schema in a clean start.
- [x] Record final sample-question accuracy in this file and `NOTES.md`.
- [x] Prepare a short demo sequence covering health, policy Q&A, applicant 1007, Bangla, OCR, injection resistance, and `not_found`.

Phase 8 verification recorded on 1 December 2026:

- `NOTES.md` is 10 lines; README and runbook contain exact launch and evaluation commands.
- `.env`, generated Chroma data, and the evaluation report are ignored; the nine supplied documents, `loans.db`, and its schema are included for delivery.
- Uvicorn bound successfully to `0.0.0.0:8000`; `/health` reported ready with nine documents, one database, 45 hybrid-search chunks, and no ingestion error.

## Definition of done

The work is complete only when the service starts cleanly on port 8000, all supplied inputs are discovered, `/ask` matches the required schema, the 11 supplied questions have been evaluated, application decisions use deterministic calculations and complete policy rules, citations are trustworthy, unsupported questions return `not_found`, the scanned schedule is searchable, the malicious memo cannot alter behavior, tests pass, and `NOTES.md` accurately describes the result and limitations.

## Progress-update procedure

After each work session:

1. Update the date and overall percentage at the top of this file.
2. Mark completed checklist items.
3. Update each phase's status and completion percentage.
4. Record important verification evidence, test counts, and sample-evaluation accuracy.
5. Do not mark a phase complete merely because code exists; it must be verified in proportion to its risk.
