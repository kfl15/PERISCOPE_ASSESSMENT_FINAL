# Router study notes

## Router evolution: previous router vs Router V2

The main improvement is routing and execution. Document ingestion, retrieval, database tools, loan calculations, and the public API were retained; `agent.py` was changed to execute the new plans, restrict tools, and handle fallback.

| Area | Previous router — `_legacy_plan()` | Router V2 — adaptive mode |
|---|---|---|
| Input matching | Lowercase substring checks and simple token sets. | `_tokens()` normalizes English/Bangla text and digits; `_contains_tokens()` matches complete words and phrases. |
| Application ID | `_LEGACY_APPLICATION_ID` matched a `10xx` number when a loan term was present, whether or not the number was labelled. | `extract_application_id()` accepts explicitly labelled English or Bangla IDs and avoids treating an arbitrary number as an ID. |
| Routing evidence | Scored only document and database hints using legacy terms, schema overlap, and document-name overlap. | `_score()` separately scores documents, database, and loan using weighted bilingual signals, schema overlap, filename overlap, aggregation context, and an explicit application ID. |
| Decision rule | A two-point document/database lead selected that source; otherwise it returned hybrid. Document/database/hybrid confidence was recorded as `0.0`. | `_adaptive_plan()` handles conversation, multi-source and hard-loan cases, ranks available routes, and calculates winning margin and confidence against the configurable threshold. |
| Tool access | Every non-conversation route became `full_agent` with all tools available. | `_strategy()` selects no tools, a direct tool, restricted database tools, or the bounded full agent. |
| Unclear questions | Returned hybrid and let the full tool-calling agent inspect both sources. | `_resolve()` may interpret the question once. `_critical_terms()` and `_valid_rewrite()` check detected numbers and terms before one deterministic reroute. These checks do not guarantee that meaning is preserved. Failure keeps the original question and uses the full agent. |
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
| `_critical_terms()` / `_valid_rewrite()` | Check detected numbers and key terms in the rewrite; they do not verify that the meaning of every term is preserved. |
| `_strategy()` | Converts the selected intent into the execution strategy and tool allow-list. |
| `_decision()` | Packages the selected route and its evidence into the final `RouteDecision`. |
