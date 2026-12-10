# Nodi Bank Loan Desk Assistant — Design Note

## Problem and why it matters

Bank staff need answers that may depend on policy documents, product sheets, circulars, scanned tables, and application records in SQLite. The existing assistant already provides ingestion, retrieval, database tools, loan calculations, and a public API. This final-round improvement focuses on its original advisory router, which used simple terms and generally left every tool available to the model; ambiguous routing and unnecessary model calls were therefore difficult to control or measure.

## Architecture

![Code-grounded system architecture](docs/assessment_pipeline.svg)

The upper workflow is the retained assistant foundation. It discovers supported documents and SQLite databases; loaders, local RapidOCR and optional vision produce source-aware chunks. Document search combines OpenAI-compatible embeddings, persistent Chroma cosine search, BM25, and reciprocal-rank fusion, with a BM25-only fallback. SQLite remains separately protected by validated read-only access.

The lower workflow expands only Router V2. At `POST /ask`, weighted English/Bangla signals, schema and filename overlap, an explicitly labelled application ID, confidence, and winning margin produce a `RouteDecision`. A low-confidence question may receive one structured LLM interpretation; numbers and critical terms are validated before one deterministic reroute. The decision selects an existing execution path: direct document retrieval, deterministic loan eligibility, a database agent restricted to inspection/read-only query tools, or the bounded full-agent loop. The public response remains `answer`, `citations`, and `status`.

## Key trade-offs and assumptions

| Decision | Benefit | Cost / assumption |
|---|---|---|
| Deterministic router before the agent | Explainable routing, fewer irrelevant tools and model calls | Signals and the confidence threshold are domain-calibrated, not universal |
| Direct, restricted, and full-agent paths | Clear requests are faster; database access has a smaller tool boundary | More execution branches must be tested and explained |
| Chroma + BM25 with rank fusion | Covers semantic wording plus exact IDs, codes, and names | Chroma is disk-persistent; BM25 statistics are rebuilt in process |
| Deterministic EMI, DBR, terms, and eligibility | Prevents model arithmetic or rule drift | The loan-domain implementation must be updated when policies change |
| Environment-selected OpenAI-compatible clients | The same application code supports Ollama or the supplied gateway | Results and latency still depend on the configured models and hardware |

The assessment assumes local supplied sources, read-only SQLite access, and no production authentication or multi-tenant isolation. SQL validation, row/time limits, tool allow-lists, bounded model rounds, one resolver call, one fallback, and source citations are implemented boundaries rather than prompt-only claims.

## How I measured it

`benchmark_results.json` records one local Ollama run on 2026-12-10. Thirty labelled routing cases compare the preserved legacy mode with adaptive routing; eleven public `/ask` cases check expected facts and sources.

| Measure | Legacy | Adaptive |
|---|---:|---:|
| Routing accuracy | 20/30 (66.7%) | 30/30 (100%) |
| End-to-end accuracy | 4/11 (36.4%) | 9/11 (81.8%) |
| Average model calls/request | 2.09 | 0.73 |
| Average latency/request | 8.31 s | 2.66 s |

The routing set is small and domain-specific, so confidence is a routing heuristic rather than a probability. Resolver-backed cases are model-dependent; a later spot-check produced 29/30 while keeping zero wrong high-confidence routes.

## What did not work, and what I would do next

The local 1.5B chat model still missed the early-settlement condition and approval-authority table in two end-to-end cases. The low-confidence resolver can also reject a useful spelling correction when the small model returns weak structured output. I kept these failures visible instead of adding answer-specific rules.

Next I would simplify and document `agent.py`, expand the held-out Bangla and misspelling set, run repeated evaluations to measure resolver variance, and move changing policy parameters into versioned configuration. For production, I would add authentication, audit storage, concurrency/load testing, and a reproducible OCR runtime.

Editable architecture: [`docs/assessment_pipeline.drawio`](docs/assessment_pipeline.drawio)

---

## Router evolution: previous router vs Router V2

The improvement is limited to the routing decision layer. Document ingestion, retrieval, database tools, loan calculations, `agent.py`, and the public API remain the existing assistant foundation.

| Area | Previous router — `_legacy_plan()` | Router V2 — adaptive mode |
|---|---|---|
| Input matching | Lowercase substring checks and simple token sets. | `_tokens()` normalizes English/Bangla text and digits; `_contains_tokens()` matches complete words and phrases. |
| Application ID | `_LEGACY_APPLICATION_ID` recognized only an unlabelled `10xx` number when a loan term was also present. | `extract_application_id()` accepts explicitly labelled English or Bangla IDs and avoids treating an arbitrary number as an ID. |
| Routing evidence | Scored only document and database hints using legacy terms, schema overlap, and document-name overlap. | `_score()` separately scores documents, database, and loan using weighted bilingual signals, schema overlap, filename overlap, aggregation context, and an explicit application ID. |
| Decision rule | A two-point document/database lead selected that source; otherwise it returned hybrid. Document/database/hybrid confidence was recorded as `0.0`. | `_adaptive_plan()` handles conversation, multi-source and hard-loan cases, ranks available routes, and calculates winning margin and confidence against the configurable threshold. |
| Tool access | Every non-conversation route became `full_agent` with all tools available. | `_strategy()` selects no tools, a direct tool, restricted database tools, or the bounded full agent. |
| Unclear questions | Returned hybrid and let the full tool-calling agent inspect both sources. | `_resolve()` may interpret the question once. `_critical_terms()` and `_valid_rewrite()` protect numbers, product names, named entities, and quoted text before one deterministic reroute. Failure keeps the original question and safely uses the full agent. |
| Explainability | Returned a basic intent, reason, and document/database scores. | `_decision()` builds a `RouteDecision` containing intent, reason, confidence, margin, route scores, matched signals, application ID, execution strategy, and allowed tools. |

### Router V2 function map

| Function | Work performed |
|---|---|
| `plan()` | Selects preserved legacy mode or adaptive Router V2 using configuration. |
| `_tokens()` | Produces normalized complete-word tokens while preserving English and Bangla text. |
| `_contains_tokens()` | Checks complete signal words or phrases without accidental partial-word matches. |
| `extract_application_id()` | Extracts only an explicitly labelled English or Bangla application ID. |
| `_score()` | Collects document, database, and loan evidence; it does not choose the final intent. |
| `_adaptive_plan()` | Applies special rules, ranks routes, calculates margin/confidence, and invokes the resolver only when needed. |
| `_resolve()` | Requests one structured LLM interpretation and reroutes only an accepted rewrite. |
| `_critical_terms()` / `_valid_rewrite()` | Find and protect important facts from being silently changed by the resolver. |
| `_strategy()` | Converts the selected intent into the execution strategy and tool allow-list. |
| `_decision()` | Packages the selected route and its evidence into the final `RouteDecision`. |
