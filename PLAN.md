# Final-Round Plan — Local Ollama + Routing Engine V2

## Goal

Extend the existing Loan Desk Assistant with:

1. A fully local Ollama runtime while preserving the original Wi-Fi gateway setup.
2. A measurable Routing Engine V2 as the main final-round contribution.
3. A clean, reproducible submission with evidence of improvement.

## Four-Hour Timebox

### 0:00–0:45 — Dual runtime setup

- Add `.env.ollama.example` and `.env.gateway.example`.
- Keep provider selection configuration-only; do not fork application logic.
- Verify local chat, embeddings, vision, and tool calling.
- Fix setup instructions and provider checks.

### 0:45–2:15 — Routing Engine V2

- Preserve `ROUTER_MODE=legacy` as the baseline.
- Add `ROUTER_MODE=adaptive` with route confidence and reasons.
- Routes: conversation, loan decision, documents, database, and hybrid.
- Directly dispatch high-confidence loan/document requests.
- Restrict tools for confident database routes.
- Use the full agent for low-confidence or hybrid requests.
- Add one bounded fallback when the primary route fails or returns no evidence.
- Record route, confidence, selected workflow, fallback, model calls, and latency.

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

## Priority If Time Runs Short

1. Local Ollama reproducibility.
2. Adaptive router with safe fallback.
3. Measured legacy-vs-adaptive comparison.
4. Design note and README.
5. Optional presentation extras.
