# Final-Round Plan — Local Ollama + Routing Engine V2

## Goal

Extend the existing Loan Desk Assistant with:

1. A fully local Ollama runtime while preserving the original Wi-Fi gateway setup.
2. A measurable Routing Engine V2 as the main final-round contribution.
3. A clean, reproducible submission with evidence of improvement.

## Four-Hour Timebox

### 0:00–0:45 — Dual runtime setup

- [x] Add `.env.ollama.example` and `.env.gateway.example`.
- [x] Keep provider selection configuration-only; do not fork application logic.
- [x] Verify local embeddings and tool calling.
- [x] Fix setup instructions and provider checks.

### 0:45–2:15 — Routing Engine V2

- [ ] Implement the approved V2 design below.

### 2:15–3:15 — Tests and comparison

- Add focused router unit tests.
- Add approximately 30 labeled English/Bangla routing cases.
- Compare legacy vs adaptive routing on:
  - route accuracy;
  - end-to-end answer accuracy;
  - average latency;
  - model calls and tool calls;
  - fallback rate.
- Re-run the existing 11 `/ask` evaluation cases.

### 3:15–4:00 — Submission packaging

- Save the benchmark results.
- Update README with local and gateway quickstarts.
- Write the one-page `DESIGN_NOTE.md`.
- Document baseline vs final-round additions.
- Run final tests, commit changes, tag the release, and push.

## Success Criteria

- A reviewer can run the project locally with Ollama using documented commands.
- The original gateway profile remains usable without code changes.
- `/ask` keeps the exact `answer`, `citations`, and `status` contract.
- Adaptive routing reaches at least 90% accuracy on the labeled routing set.
- Existing 11-case answer accuracy does not regress.
- The report shows an honest before/after comparison.

## Non-Goals

- No UI, Docker deployment, fine-tuning, or new loan products.
- No large architecture rewrite.
- No unmeasured feature additions.
- Demo video only if time remains after correctness and documentation.

## Routing Engine V2 Design

### Current V1 baseline

The existing `QueryRouter`:

- classifies requests as `conversation`, `loan`, `documents`, `database`, or `hybrid`;
- detects greetings and `10xx` application IDs with a small English/Bangla vocabulary;
- scores document keywords, database keywords, schema overlap, and filename overlap;
- returns an intent, reason, document score, and database score;
- gives the agent an advisory hint, while the chat model still chooses and calls the first tool.

Current flow:

```text
Question -> V1 route hint -> model chooses tool -> tool executes -> model answers
```

### V1 limitations

#### 1. The scores are hints, not confidence

V1 counts matching keywords and source tokens, then compares the document and database scores using a fixed margin. The returned decision does not say how certain it is. A strong document match and a weak document match can therefore produce the same `documents` label.

Why it matters: the agent cannot safely decide when to trust the route and when to ask the full tool-calling model to resolve ambiguity.

Example: “What is the Personal Loan processing fee?” is clearly a document question, while “Show me the loan information” is ambiguous. V1 cannot express that difference as `0.95` versus `0.45` confidence.

#### 2. The route does not control execution

V1 adds the route to a system prompt, but still sends every available tool to the model. The model may follow the hint, ignore it, or select an unnecessary tool.

Why it matters: routing does not yet provide a strong safety or cost boundary. A document request can still expose database tools, and a database request can still expose document and loan tools.

Example: after V1 selects `documents`, the model is asked to call `search_documents`, but `query_database`, `check_eligibility`, and the other tools remain available.

#### 3. Predictable requests still require model-based tool selection

Even when the correct action is already known, V1 first calls the chat model and asks it to produce that tool call. A second model call is then normally used to write the answer.

Why it matters: this increases latency and creates a failure point for a small local model without improving the decision.

Example: “Is applicant 1007 eligible?” always requires `check_eligibility(1007)`, but V1 still asks the model to choose that tool before the deterministic loan service runs.

#### 4. Application-ID recognition is tied to the sample data

V1 recognizes only IDs matching `10xx`. This works for the supplied database but is not reusable when another dataset uses longer or differently numbered IDs.

Why it matters: routing behavior should come from the question and available schema, not from one assessment dataset's numbering pattern.

Example: “Check eligibility for application 24581” would not receive the high-certainty `loan` route.

#### 5. Bangla routing coverage is narrow

V1 includes only a few Bangla loan terms. Document and database routing vocabularies are mainly English, so many Bangla policy or aggregation questions become `hybrid` even when their intent is clear.

Why it matters: unnecessary hybrid routing increases model work and can make English and Bangla versions of the same request behave differently.

Example: a Bangla question asking how many applications exist should select the database workflow, not the generic hybrid workflow.

#### 6. Ambiguity is detected but not planned

When document and database scores are close, V1 returns `hybrid` and leaves the complete decision to the model. It does not describe which source should be tried first or what evidence would justify trying the second source.

Why it matters: multi-source behavior is less predictable and may cause unnecessary tool calls.

Example: “Compare applicant 1007 with the policy limit” genuinely needs database and document evidence, while “Tell me about applicant 1007” may need only the application workflow.

#### 7. Recovery is incomplete

The current agent has a deterministic emergency fallback for some loan-model failures, but there is no general, bounded cross-route recovery plan for empty document results, database tool errors, or invalid tool arguments.

Why it matters: recovery behavior depends on where the failure occurred instead of following one clear policy. Unbounded retries must also be avoided.

Example: if document retrieval returns no useful evidence because a question was misrouted, V1 does not explicitly permit one controlled retry through the full agent.

#### 8. Routing improvement is not measured

The existing 11 cases measure final answer facts, citations, and status. They do not contain expected route labels or compare router versions.

Why it matters: we can say the router is explainable, but we cannot prove that V2 routes more accurately, reduces calls, or improves latency.

### Router V2 improvements

V2 keeps deterministic, explainable routing but turns the hint into an executable plan:

```text
Question -> V2 decision + confidence
             | high confidence -> direct/restricted workflow
             | low confidence  -> LLM intent resolver
             |                    -> validated rewrite -> reroute/full agent
             | failure/empty   -> one safe fallback
                                  -> grounded answer
```

#### 1. Confidence-aware decisions

V2 will return a deterministic routing-certainty score, per-route scores, the winning margin, and matched signals. This is a practical heuristic score, not a statistical probability.

For scored routes:

```text
top_score    = highest route score
second_score = second-highest route score
margin       = top_score - second_score

strength     = min(top_score / 4, 1)
separation   = min(margin / 3, 1)
confidence   = 0.6 * strength + 0.4 * separation
```

Clear hard rules, such as a greeting or an explicit application ID with EMI/eligibility intent, receive `0.98` confidence. A scored route is trusted only when it meets both the configured confidence threshold and a clear winning margin. Otherwise, the low-confidence LLM resolver is used.

The threshold is configurable and will not be assumed to be universally correct. `0.80` is only the initial value.

Threshold calibration plan:

1. Split the 30 labeled routing cases by route: 20 calibration cases and 10 held-out cases.
2. Test thresholds `0.60`, `0.65`, `0.70`, `0.75`, `0.80`, `0.85`, and `0.90`.
3. For each threshold, measure wrong high-confidence routes, route accuracy, resolver usage, model calls, and latency.
4. First minimize wrong direct routes; then require at least 90% routing accuracy; finally prefer fewer resolver calls and lower latency.
5. Lock the selected threshold and verify it on the 10 held-out cases and the existing 11 end-to-end `/ask` cases.

Because 30 cases are a small assessment dataset, this is practical calibration rather than proof of a universally optimal threshold. The final report will state that limitation honestly.

Result: obvious requests take the shortest safe path, while uncertain requests retain model flexibility and the threshold is supported by measured evidence.

#### 2. Richer English/Bangla intent signals

- Replace flat keyword sets with small weighted bilingual maps for `loan`, `documents`, and `database`.
- Give a strong multi-word phrase `+2` and a relevant single term `+1`.
- Continue using database-schema and document-name overlap as additional evidence.
- Match complete tokens and phrases instead of raw substrings. This prevents terms such as `per` from matching inside `personal`.
- Record every matched signal so the route remains explainable.
- Keep approximately 10–15 clear domain signals per route; do not build a large dictionary.
- Test that equivalent English/Bangla questions select the same route, phrases score more strongly than single terms, and partial substrings do not match.
- Leave unknown or misspelled wording at low confidence so the LLM resolver can handle it later.

Example structure:

```python
ROUTE_SIGNALS = {
    "documents": {"policy": 1, "processing fee": 2, "নীতি": 1, "প্রসেসিং ফি": 2},
    "database": {"how many": 2, "average": 1, "কতটি": 2, "গড়": 1},
    "loan": {"eligible": 1, "monthly emi": 2, "যোগ্য": 1, "মাসিক কিস্তি": 2},
}
```

Result: equivalent English and Bangla questions should follow equivalent workflows while keeping the logic small and explainable.

#### 3. Generalized application-ID recognition

The current router recognizes only four-digit application IDs beginning with `10`. V2 will replace that fixed pattern with a small `extract_application_id()` helper.

- Recognize integer IDs of different lengths when they appear beside clear English or Bangla labels such as `application`, `applicant`, `application ID`, `আবেদন`, or `আবেদনকারী`.
- Support examples such as `1007`, `9001`, and `25001` instead of assuming only `10xx` IDs.
- Do not treat amounts, interest rates, years, or tenures such as `500000 taka`, `11%`, `2026`, or `36 months` as application IDs.
- Do not use a number for hard routing when application context is missing. Leave that request at normal or low confidence so the LLM resolver can inspect it.
- Add positive tests for varied ID lengths and English/Bangla labels, plus negative tests for amounts, rates, years, and tenures.

Result: the router becomes less tied to the supplied dataset while keeping the rule simple, explainable, and resistant to false matches.

#### 4. Explicit execution-strategy selection

The current router returns only an intent, so the agent still decides how to execute the request. V2 will also return a `strategy`:

- `no_tools`: greetings or thanks.
- `direct`: high-confidence loan or document requests.
- `restricted_agent`: high-confidence database requests.
- `full_agent`: hybrid, unresolved, or genuinely multi-source requests.

The route-to-strategy mapping will be deterministic. The agent will follow the selected strategy instead of interpreting the intent and making the same decision again. Tests will verify that every route receives the correct strategy.

Result: the router produces a transparent, executable plan while keeping the decision logic simple enough to explain.

#### 5. Primary and allowed-tool selection

The router will return both `primary_tool` and `allowed_tools`:

- `conversation`: no tools.
- `loan/direct`: `check_eligibility` is the primary and only allowed tool.
- `documents/direct`: `search_documents` is the primary and only allowed tool.
- `database/restricted_agent`: allow only `inspect_databases` and `query_database`.
- `hybrid/full_agent`: allow all existing tools, with no fixed primary tool.

The agent must reject any tool outside the returned allow-list. Tests will verify each route-to-tool mapping and confirm that disallowed tool calls are blocked.

Result: fewer irrelevant choices, smaller prompts, safer execution, and a clearer security boundary.

#### 6. Better hybrid and multi-source detection

The current router can select `hybrid` too easily when route scores are merely close or weak. V2 will use `hybrid/full_agent` only when:

- at least two routes have strong evidence, initially a score of `2` or more for each route;
- the question connects those routes using terms such as `compare`, `against`, `according to`, `তুলনা`, or `অনুযায়ী`; or
- ambiguity still remains after the low-confidence LLM resolver.

For example, “Compare application 1007 with the policy limit” contains strong loan and document evidence and requires both sources. Weak, tied, or unclear signals will go to the resolver first instead of going directly to `hybrid`. The decision trace will record the routes and matched signals that caused the multi-source decision. Tests will cover genuine multi-source requests and false-hybrid prevention.

Result: `hybrid` becomes an intentional multi-source strategy rather than a generic destination for uncertain questions.

#### 7. Low-confidence LLM question interpretation and rewriting

The resolver will run only when deterministic confidence is below the selected threshold. `router.py` will send the original question, route descriptions, document names, and database/schema terms to the configured chat model. The resolver may correct spelling and clarify the question with relevant domain keywords while retaining meaningful terms from the original question.

The model must return strict structured output containing:

- the interpreted question;
- predicted intent;
- preserved critical terms;
- a short interpretation summary;
- resolver confidence.

The interpreted question will pass through the deterministic router one more time; the LLM resolver cannot directly select tools. The rewritten question will be used only for routing and retrieval, while the final answer will still address the original question. When a rewrite is accepted, the existing `answer` field will begin with a short “Interpreted as:” line so the user can verify the interpretation without changing the API schema.

Only one resolver call is allowed per request, so this process cannot create a loop. It will use the existing configured chat-model client rather than a provider-specific implementation, preserving support for both Ollama and the previous runtime. Tests will cover English and Bangla misspellings, valid structured output, the one-call limit, deterministic rerouting, and confirmation that clear questions skip the resolver.

Result: misspelled or unclear questions can be understood more accurately without forcing every request through an extra model call. The user may see a concise interpretation summary, but never private chain-of-thought.

#### 8. Critical-term validation and safe fallback planning

Rewrite validation will be deterministic instead of trusting the LLM alone. The router will extract application IDs, numbers, product names, and known entities from the original question and require the interpreted question to preserve them exactly. A rewrite will be rejected if it removes or changes a critical term or introduces a conflicting number. If the resolver output is rejected or malformed, the `full_agent` will receive the original question. The original question always remains authoritative.

Fallback will follow these bounded rules:

- A primary workflow failure, invalid output, or empty evidence may invoke `full_agent` once.
- The fallback always receives the original question.
- No second fallback or retry loop is allowed.
- Fallback text cannot replace deterministic loan calculations or eligibility decisions.
- If the fallback also finds no evidence, return `not_found`; if it has an operational failure, return a controlled error.
- Record the fallback reason and outcome in the internal trace.

Tests will cover changed IDs or numbers, missing product names, conflicting added numbers, malformed resolver output, empty evidence, tool failure, and the one-fallback limit.

Result: the system can recover safely without changing the user's facts, creating loops, or allowing fallback prose to override deterministic decisions.

#### 9. Explainable routing traces with matched signals and reasons

V2 will create one internal `routing_trace` containing:

- the selected route, confidence, winning margin, and per-route scores;
- matched signals with their weights;
- the selected strategy, primary tool, and allowed tools;
- whether the resolver ran and whether its rewrite was accepted;
- executed tools;
- fallback usage, reason, and outcome;
- model-call count, tool-call count, and elapsed time; and
- one short, rule-based decision reason.

The trace will not contain private chain-of-thought, model prompts, or secrets. It will remain internal, so the public `/ask` response will continue to return only `answer`, `citations`, and `status`. Tests will verify trace completeness and confirm that internal fields never leak through the public API.

Result: each routing decision can be explained and V1/V2 behavior can be compared with evidence.

### File-level scope

| File | Planned change |
|---|---|
| `app/router.py` | All V2 decision logic: scoring, confidence, LLM intent resolution, rewrite validation, strategy, tools, fallback, and reasons |
| `app/models.py` | Small `RouteDecision` field extension |
| `app/config.py` | Small router environment settings |
| `app/agent.py` | Small execution layer that follows the routing plan |
| `tests/` and evaluator | Prove routing behavior and measure improvement |

The router owns every routing decision; the agent only executes the returned plan.

### Modes

- `legacy`: preserve the current advisory router for the baseline.
- `adaptive`: enable confidence-based execution and safe fallback.
- Default submission mode: `adaptive`.

### Route taxonomy

| Route | Purpose | Primary execution |
|---|---|---|
| `conversation` | Greetings and thanks | No tools |
| `loan` | Applicant EMI, DBR, rate, or eligibility | Direct deterministic `check_eligibility` |
| `documents` | Policy, product, fee, guideline, FAQ, or penalty | Direct retrieval, then one grounded synthesis call |
| `database` | Counts, lists, comparisons, and aggregations | Restricted SQL workflow |
| `hybrid` | Genuine multi-source request or unresolved ambiguity after the resolver | Full agent with all tools |

### Route decision contract

Extend `RouteDecision` with:

- `intent` and `confidence` from `0.0` to `1.0`;
- the winning margin and per-route scores;
- `strategy`: `no_tools`, `direct`, `restricted_agent`, or `full_agent`;
- `primary_tool` and `allowed_tools`;
- matched signals and their weights;
- optional interpreted question, preserved terms, interpretation summary, and resolver confidence;
- whether the LLM resolver was used and accepted;
- human-readable reason;
- optional fallback route, reason, and outcome;
- the internal `routing_trace`.

### Decision policy

1. Apply high-certainty rules first: conversation and application-ID loan requests.
2. Score document, database, and loan signals using English/Bangla terms, schema overlap, and source metadata.
3. Select a route directly when its score and margin meet `ROUTER_CONFIDENCE_THRESHOLD`.
4. For low-confidence input, ask the LLM resolver for a structured interpretation.
5. Validate that critical original terms and facts remain unchanged.
6. Rerun deterministic routing with the accepted interpretation while retaining the original question.
7. Use the original question with `full_agent` if the rewrite is rejected; use `hybrid/full_agent` if genuine multi-source ambiguity remains.
8. Generalize application-ID extraction instead of assuming only `10xx` IDs.

### Execution policy

- `loan/direct`: call the deterministic loan service without a model tool-selection call.
- `documents/direct`: retrieve evidence first, then let the model synthesize from that evidence only.
- `database/restricted_agent`: expose only database inspection/query tools.
- `hybrid/full_agent`: retain the current complete tool loop.
- Use an accepted interpreted question only for route selection and retrieval; answer the original question.
- Keep `/ask` output unchanged: `answer`, `citations`, and `status`.

### Fallback policy

- Permit at most one fallback per request.
- Fall back to the full agent only after tool failure, empty evidence, or invalid model tool output.
- Record the fallback reason and outcome.
- Never allow fallback text to override deterministic loan calculations or eligibility.
- Stop with `not_found` when both primary and fallback paths lack evidence.

### Observability

Record internally:

- route, confidence, winning margin, strategy, scores, and weighted matched signals;
- resolver use, rewrite acceptance, and the interpretation summary;
- selected, allowed, and executed tools;
- whether fallback was used, why, and its outcome;
- model-call count, tool-call count, elapsed milliseconds, and a short rule-based reason.

Do not record chain-of-thought, prompts, or secrets, and do not add these fields to the public `/ask` response.

### Configuration

```env
ROUTER_MODE=adaptive
ROUTER_CONFIDENCE_THRESHOLD=0.80
ROUTER_FALLBACK_ENABLED=1
ROUTER_LLM_RESOLVER_ENABLED=1
```

### Tests

- Router unit tests: all five routes, confidence bounds, Bangla, varied application IDs, false-ID prevention, misspellings, genuine multi-source queries, and false-hybrid prevention.
- Resolver tests: accepted rewrite, rejected fact-changing rewrite, critical-term preservation, malformed output, disabled resolver, resolver failure, and the one-call limit.
- Agent tests: direct loan dispatch, direct document retrieval, restricted SQL tools, blocked disallowed tools, and the one-fallback limit.
- Regression tests: API contract, citations, deterministic decisions, `not_found` behavior, trace completeness, and confirmation that internal trace fields do not leak publicly.

### Measurement

- Create 30 labeled routing cases: six per route, including English, Bangla, misspellings, and ambiguous wording.
- Compare `legacy` and `adaptive` using route accuracy and macro F1.
- Compare end-to-end answer accuracy, latency, model calls, tool calls, and fallback rate.
- Report resolver usage, rewrite acceptance, and critical-term preservation rates.
- Keep the existing 11-case `/ask` evaluation as the no-regression gate.

### Implementation order

1. Extend configuration and `RouteDecision`.
2. Implement adaptive scoring, confidence, and the validated LLM resolver in `router.py`.
3. Add route-aware execution and bounded fallback in `agent.py`.
4. Add router and agent tests.
5. Add the labeled dataset and comparison runner.
6. Run both modes, save results, and update documentation.

## Priority If Time Runs Short

1. Local Ollama reproducibility.
2. Adaptive router with safe fallback.
3. Measured legacy-vs-adaptive comparison.
4. Design note and README.
5. Optional presentation extras.

## Final Implementation Clarifications

1. **Resolver connection:** `AssessmentAgent` will inject the configured chat client and model into `QueryRouter`. Provider setup remains outside the router; all resolver prompts, parsing, validation, and routing decisions remain inside `router.py`.
2. **Confidence rule:** hard-rule matches receive fixed high confidence. Scored routes use normalized top-score strength plus the margin over the second route. Direct/restricted execution requires both the calibrated `ROUTER_CONFIDENCE_THRESHOLD` and a clear winning margin; otherwise the LLM resolver runs first. The hybrid path is used only for genuine multi-source requests or ambiguity that remains after resolution. `0.80` is only the initial calibration value.
3. **Rewrite rejection:** malformed output or any rewrite that changes/removes critical facts is rejected. The original question goes to the full agent, the resolver is not called recursively, and the rejection is recorded in the trace.
4. **Interpretation display:** whenever a rewrite is accepted, the existing `answer` string will begin with a concise, same-language `Interpreted as:` line. No new public API field is added.
5. **Benchmark traces:** route decisions and execution metrics will be collected through the internal `service.answer()` result. The public `/ask` contract remains unchanged and no debug endpoint is required.
