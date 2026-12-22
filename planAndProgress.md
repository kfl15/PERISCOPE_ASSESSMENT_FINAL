# Router V3 plan and progress

## Resume here

| Field | Last checkpoint |
| --- | --- |
| Updated | 2026-12-22, Asia/Dhaka |
| Repository | `/mnt/data/2027/1_PERISCOPE_LAB_ASSESMENT` |
| Starting point | `main` at `47e4afe305e3a7f3b997d10d7b6a093dbf431a66` |
| Completed | V3 runs locally as an opt-in mode. 78 tests pass. The three regression cases, 30 original routes, 11 API cases and 200 challenge routes were checked. |
| In progress | The V3 implementation and walkthrough are on `feature/semantic-router-v3`. V2 remains the default. |
| Next task | **P2.2 and P1.6**. Separate applicant calculations from applicant-to-policy comparisons. Read the results below before changing scores. Use a new development set and reserve fresh questions for validation. |
| Working tree at checkpoint | See git status on the feature branch. No deployment. |
| Open questions | Mixed-source selection, conflicting evidence, semantic score calibration, gateway compatibility and full answer accuracy on the 200-case set remain open. |

**Goal** — A user asking about borrowing rules should get policy evidence even if they never mention a product name. A user asking about actual applications should get record evidence. Different wording for the same intent should lead to the same supported answer.

### How to continue after an interruption

1. Read this section and the last progress entry. Check the latest user instructions before resuming.
2. From the repository root, run `git status --short --branch`, `git log -1 --oneline`, `git diff --stat` and `git diff --cached --stat`. Inspect untracked files too. Preserve unrelated work. If code and checklist disagree, verify what runs before changing either.
3. Resume the named task. Reproduce any outstanding failure first. Keep the original V2 [plan](PLAN.md) and [design note](DESIGN_NOTE.md) as historical references.
4. **At the start of each task**, update the in-progress row with the task ID and files. **After each meaningful change or test**, save the result, outstanding work and next action here. Record partial work before switching tasks or ending a session.
5. Check off a task only after verifying its acceptance condition. Append a dated entry to the log. Include the branch or commit when available, test commands, pass/fail counts, report paths and remaining blockers. Never copy credentials, raw customer records or private environment values into this file.

Suggested resume prompt: “Read `planAndProgress.md`, inspect the working tree, continue from the next unfinished task, and update the checkpoint and log as you work.”

## Baseline and reproduced failure

- [x] **P0.1** Trace the request from [service](app/service.py) through [agent](app/agent.py), [router](app/router.py) and [retrieval](app/vector_store.py).
- [x] **P0.2** Run the router unit tests and both offline routing baselines.
- [x] **P0.3** Reproduce the wording sensitivity using the real document names and SQLite schema.

V2 scores phrases, application IDs, filename tokens and schema overlap. A strong score can select restricted tools before any passage is retrieved. The optional LLM rewrites unclear questions, so a confident mistake can bypass it. Document search already combines Chroma cosine similarity and BM25 using reciprocal rank fusion. Embedding failures can leave only BM25 available. The exam runtime and its actual retrieval mode have not been verified.

### First regression cases

These results came from `QueryRouter(resolver_enabled=False).plan` with both sources available. They measure the first routing decision. A later agent fallback can still change the final answer.

| Question | V2 route and score | Expected source and evidence |
| --- | --- | --- |
| What is the maximum amount I can borrow with an SME Growth Loan? | documents, 0.8667 | Product sheet and applicable circulars for the permitted amount |
| What is the maximum amount I can borrow for business expansion? | database, 1.0000 | Product documents. The [SME sheet](data/documents/D03_SME_Growth_Loan_Product_Sheet.md) explicitly lists business expansion. Clarify if several products fit. |
| What is the maximum requested amount? | database, 0.8667 | SQLite aggregate over `applications.requested_amount` |

For the second case, V2 counted “maximum”, the schema tokens “amount” and “business”, and an aggregation bonus. Its score of 1.0 is a heuristic. It does not establish that an answer is correct.

| Evidence | Legacy V1 | Adaptive V2 | Conditions |
| --- | --- | --- | --- |
| Fresh offline routing, 2026-12-22 | 20/30 | 28/30 | Resolver off, threshold 0.80, macro F1 0.6754 and 0.9351 respectively |
| [Historical routing benchmark](benchmark_results.json) | 20/30 | 30/30 | Local Ollama, V2 used the resolver three times |
| Historical end-to-end benchmark | 4/11 | 9/11 | Same historical benchmark. A separate [evaluation report](evaluation_report.json) records 10/11. Reproduce with matched settings before comparing. |

## Proposed design

```text
Question → normalize language, IDs, amounts and units
         → embed once and gather evidence in parallel where practical
             ├─ semantic intent examples
             ├─ document passages from Chroma and BM25
             └─ database descriptions and schema
         → compare evidence and source availability
             ├─ clear intent → restricted tools or deterministic calculation
             └─ ambiguous or mixed intent → validated plan or clarification
         → execute → verify evidence and citations → return /ask response
```

Keep `legacy` and `adaptive` available. Introduce `semantic` as an opt-in mode until the comparisons justify changing the default. Preserve local Ollama and gateway support and the exact public `/ask` fields `answer`, `citations` and `status`. Keep internal diagnostics separate.

## Phase 1 — Semantic routing and evidence

- [x] **P1.1 — Regression tests.** Work on a separate V3 branch when implementation begins. Add the three cases above to a development fixture. Record V2 behavior, then test the desired V3 routes and selected tools. Confirm that the second case exposes the defect and that the third protects SQL routing. Keep these known cases out of the blind evaluation.
- [x] **P1.2 — Mode and interfaces.** Extend `app/config.py`, `app/models.py`, `app/router.py`, `app/agent.py` and `app/service.py`. Pass a request-scoped evidence object into V3. Verify V1 and V2 still work without any new model calls. Use a separate evaluation index to protect existing data.
- [x] **P1.3 — Intent matching.** Add `app/intent_examples.py` and `app/semantic_router.py`. Start with `qwen3-embedding:0.6b`. Embed diverse English, Bangla and Banglish examples for documents, database, loan, hybrid and conversation. Cache reference vectors by model and example version. Compare the query against several examples per intent with cosine similarity. Test paraphrases and weak or tied matches with fixed vectors and the real model.
- [x] **P1.4 — Document evidence before routing.** Refactor `app/vector_store.py` and `app/service.py` to accept a precomputed query vector, return passage evidence and reuse matching results in `app/agent.py`. Keep BM25 for exact terms. Ensure zero-score lexical matches and missing ranks get no artificial ranking credit. Test dense-only matches, lexical-only matches, ties and empty indexes. Confirm an unchanged query is embedded only once.
- [x] **P1.5 — Schema meaning.** Add `app/schema_index.py` and integrate `app/source_registry.py`. Embed table and column descriptions. Map “earnings” to `monthly_income`, “amount applied for” to `requested_amount`, existing repayments to `existing_emi`, repayment duration to `tenure_months` and creditworthiness to `credit_score`. Refresh when schema, descriptions or model change. Verify “Who earns the most?” routes to SQL. Never infer approval or disbursement from requested amounts.
- [ ] **P1.6 — Decision policy.** Combine intent similarity, passage relevance, schema support, entities, exact terms and disagreement. Compare scores on calibration data before choosing weights or margins. A strong keyword alone must not override contradictory evidence. Check source availability. Escalate uncertain cases. Trace why each route won without presenting similarity as a probability.

**Phase 1 exit check** — The three regression cases choose supported tools, a semantic paraphrase reaches the relevant passage, and legacy modes pass their existing tests. Confirm a real embedding call was used in the semantic test.

## Phase 2 — Planning, execution and failure handling

- [x] **P2.1 — Structured planning.** Add `app/query_planner.py` and typed plan validation in `app/models.py`. For conflicting or multi-source requests, let the model propose an intent, required tools, IDs and retrieval query. Verify IDs, numbers, products, source availability and allowed tools against the original request. Reject malformed plans and unsupported actions. Bound retries and fall back to safe tools, clarification or the existing `not_found` response.
- [ ] **P2.2 — Execute and verify.** In `app/agent.py`, reuse retrieved evidence when the query and filters still match. For “Is applicant 1007 eligible according to the latest credit policy?”, check the record with `check_eligibility` and retrieve the effective policy via `search_documents`. Require both sources for a combined claim. Surface conflicts between coded rules and policy. Test missing evidence, incorrect citations and failed tools.
- [x] **P2.3 — Preserve safeguards.** Retain Bangla digit normalization, context-aware ID extraction, read-only SQL, tool allow-lists and deterministic EMI, DBR and eligibility logic in `app/loan_domain.py` and `app/sqlite_tools.py`. Test that amounts and dates never become applicant IDs. Keep API contract tests passing.
- [x] **P2.4 — Make degraded operation visible.** Extend `app/service.py`, `app/vector_store.py` and health reporting. Distinguish index readiness from actual per-query dense retrieval. Report semantic routing, dense retrieval, BM25 availability, embedding model, degraded state and sanitized failure reasons. Add a strict evaluation mode that fails if required semantic operations are unavailable. Test ingestion failure, query failure, model mismatch and recovery.
- [ ] **P2.5 — Runtime checks.** Exercise local Ollama and gateway configurations separately. Test planner output validity, fallback behavior and latency. Document unavailable providers as unverified. Keep secrets out of traces and reports.

**Phase 2 exit check** — Mixed questions use all required evidence, outages are visible, strict runs cannot silently pass with keyword-only search, and unsupported financial claims are withheld.

## Phase 3 — Independent evaluation and release decision

- [x] **P3.1 — Freeze an independent evaluation set.** Prepare at least 200 cases using the allocation below. Assign one primary category per case and secondary language and risk tags. Keep paraphrase families together and separate from intent examples and calibration. Label acceptable routes, required evidence, expected facts, citations or clarification. Review ambiguous labels before scoring.
- [x] **P3.2 — Compare engines.** Extend `evaluate_router.py` and `evaluate.py` for V3. Run V1, V2 and V3 against the same corpus, model versions, runtime profile and cases. Retain the original 30 routing and 11 answer cases. Record resolver and planner settings. Compare V3 with semantic signals disabled to measure their contribution.
- [ ] **P3.3 — Measure outcomes.** Report route accuracy, macro F1, confident mistakes, paraphrase consistency, passage recall at k, answer correctness, citation support, clarification quality, fallback and degradation rates, model and tool calls, and median and p95 latency. Break down results by category. Save dated reports separately and investigate regressions.
- [ ] **P3.4 — Decide and document.** Compare against a freshly measured V2 baseline. Look for fewer confident errors and better unseen paraphrase answers without regression on existing answer cases or safeguards. Record tradeoffs before changing defaults. Update README, diagrams and runbook with setup, results, known limitations and rollback via `ROUTER_MODE=adaptive`.

| Primary test category | Planned cases |
| --- | ---: |
| English | 25 |
| Bangla | 25 |
| Banglish | 25 |
| Semantic paraphrases | 30 |
| No obvious keywords | 25 |
| Misleading keywords | 20 |
| Typos | 15 |
| Multi-source reasoning | 20 |
| Ambiguous or unanswerable | 15 |
| **Total** | **200** |

Development examples include “I missed my installment. What happens now?”, “১০০৭ নম্বর আবেদনকারী কি ঋণ পাবেন?” and “Amar business baranor jonno koto taka pabo?”. Keep these examples out of the independent test set.

## First results and release decision

The [dated report](docs/v3-baseline-2026-12-22.json) includes per-category results, timings and the actual routes for missed IDs. The [challenge fixture](tests/fixtures/semantic_challenge.json) contains questions, reference facts, expected sources and family labels.

| Measurement | V1 | V2 | V3 |
| --- | ---: | ---: | ---: |
| Original first routes | 20/30 | 30/30 | 30/30 |
| Original API answers | 8/11 | 10/11 | 10/11 |
| Challenge first routes, chat planning disabled | 54/200 | 31/200 | 120/200 |
| Challenge first routes, chat planning available | 54/200 | 55/200 | 138/200 |
| Excluding 15 cases labeled clarify | 54/185 | 55/185 | 131/185 |
| Mixed-source cases, chat planning available | 5/20 | 10/20 | 6/20 |
| Chat resolver or planner calls in the 200-case run | 0 | 167 | 64 |

**Keep V2 as the default.** V3 improved first-route selection overall but missed 14 of 20 mixed cases. Ten of those went to the loan calculation alone. Inspect V167, V169 and V172 to understand the failure. A calculation can give a valid eligibility decision while ignoring a specific question about collateral or a guarantor. Build new paired development cases for the same applicant asking for a calculation versus comparison against a policy. Verify the required tools and the cited answer. Preserve these first results as the baseline.

The challenge was written here before its first run. The 200 questions reuse families, and only V3 can explicitly return `clarify`. In V3 the public response for that route is `not_found`. Treat the 200-case figures as routing measurements. V1 and V2 can recover downstream. The three modes use different score scales and cannot be compared as calibrated probabilities. The original 30 cases were used during development. Reruns after inspecting this set are diagnostic. Use a separate blind set for release claims.

## Verification commands

Run from the repository root. The first two checks work without an LLM. Use fresh report paths to avoid overwriting historical results.

```bash
.venv/bin/python -B -m unittest tests.test_router
reports=$(mktemp -d)
.venv/bin/python -B evaluate_router.py --no-resolver --output "$reports/offline.json"
```

For later integration checks, use a configured provider and a running test API on port 8000. Verify its router mode and index first. Startup can ingest documents. See [README](README.md#try-semantic-routing-locally) for separate index creation, semantic comparisons and the strict local evaluator.

```bash
.venv/bin/python -B evaluate_router.py --output "$reports/routing.json"
.venv/bin/python -B evaluate.py --base-url http://127.0.0.1:8000 --output "$reports/answers.json"
```

## Progress log

### 2026-12-22 — P0 complete

Reviewed the routing and retrieval paths at `47e4afe`. All 14 router unit tests passed. The offline evaluator reproduced 20/30 for V1 and 28/30 for V2. Confirmed the business-expansion error against the actual registry. The offline report was temporary and the results are recorded above. No live provider or end-to-end run was performed in this checkpoint. Next task is P1.1 when implementation starts.

### Template for the next entry

- Date, task ID, branch and revision
- Files changed and decisions made
- Checks run, results and saved report paths
- Remaining issue or partial work
- Exact next action

### 2026-12-22 — Implementation started on feature/semantic-router-v3
Added tests/fixtures/semantic_regressions.json. Both original modes got 2/3 with --no-resolver. R2 selected SQL. Ingested 9 files into a separate temporary Chroma index with local Ollama and vision disabled. All 45 chunks embedded. Next, implement V3 and verify the fixture.


### 2026-12-22 — Local embedding and execution checks
V3 routed all three regression questions correctly using Qwen embeddings. The first strict run caught a missing citation despite correct SQL, a Bangla retrieval miss and an incomplete loan-only answer to a mixed question. Added scalar citation verification, bilingual lexical expansion and mixed-source requirements. Recheck these before declaring the phase complete.


### 2026-12-22 — First live API comparison
70 tests passed via unittest discovery. In the isolated index with local qwen3-embedding:0.6b and qwen3-vl:8b-instruct, V1/V2/V3 routed 20/30, 30/30 and 30/30. V3 used one planner call. FastAPI TestClient scored 8/11, 10/11 and 10/11. V3 S5 said “no early settlement fee” while the scorer looked for “no fee”. The scorer was unchanged. Confirmed R1–R3 return cited answers, and the mixed eligibility question used both tools. Strict mode requires a tagged index. No deployment or default change. P1.6 needs independent evidence, P2.2 needs further conflict tests, P2.5 lacks gateway verification.


### 2026-12-22 — Challenge set frozen before scoring
Added 200 manually written questions in tests/fixtures/semantic_challenge.json across all nine planned categories. Questions share labeled families and reference facts. They were written in this session separately from the intent examples. They are not an external examination. With the chat resolver disabled, V1/V2/V3 chose 54/200, 31/200 and 120/200 expected first routes. Only 4/20 V3 mixed cases matched without a planner. A live comparison is running. Keep this measurement separate from any future tuning.

### 2026-12-22 — Evaluation tooling
The local scoring CLI now supports `evaluate.py --local-mode semantic` against an existing index. The routing CLI accepts `--semantic` for comparison and `--semantic-only` for a quick V3 check. Added tests for disjoint question text, first-route accuracy, source recall, scalar citations, lexical ties and degradation. Latest completed suite passed 75 tests. The original 30 and 11 case files are unchanged.


### 2026-12-22 — Comparison finished and checkpoint saved
All 78 tests passed with `CHROMA_PATH=$(mktemp -d) .venv/bin/python -m unittest discover -s tests`. The final `--semantic-only --no-resolver` run passed all three regression routes and tool allow-lists. A fresh `evaluate.py --local-mode semantic` run confirmed 10/11 with zero semantic errors. The original scorer still failed S5. V3 retrieved the expected document among the top five on 84.85% of document-labeled challenge cases. Run details are summarized above and in the dated JSON. The planner uses a validated fixed tool bundle and preserves the original question and ID. Only the local Ollama provider was exercised live. No main-branch switch, config activation, commit, push or deployment was performed. Next work is the mixed-source regression and evidence validation, followed by broader end-to-end measurements.


### 2026-12-22 — Request walkthrough and Git checkpoint

The [question walkthrough](docs/QUESTION_WALKTHROUGH.md) maps 23 classes and follows real FastAPI requests through V2 and V3. It includes VS Code breakpoints for the routing decision and executed tools. The 78-test suite passed again before packaging this checkpoint. Continue with the mixed-source regression above.
