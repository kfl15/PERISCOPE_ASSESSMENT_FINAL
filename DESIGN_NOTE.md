# Router V2 Design Note

## Problem

The original router returned an advisory intent, but the chat model still saw every tool and chose the first action. It had no confidence score, recognized only sample-style `10xx` application IDs, had limited Bangla coverage, and used `hybrid` as a general ambiguity path. Clear questions therefore paid for avoidable model calls, while routing errors were difficult to measure.

## Design

Router V2 keeps the decision logic deterministic and explainable. Weighted English/Bangla signals, schema and filename overlap, a winning margin, and a configurable threshold produce a route, confidence, matched signals, execution strategy, primary tool, and tool allow-list.

- Clear applicant questions call deterministic eligibility logic directly.
- Clear document questions retrieve first and use one grounded synthesis call.
- Database questions expose only schema inspection and read-only SQL tools.
- Genuine multi-source questions use the full agent.
- Low-confidence wording gets at most one LLM interpretation. Numbers, application IDs, product names, and named entities are validated before deterministic rerouting.
- A failed primary path may use the full agent once; retries cannot loop.

The public `/ask` response is unchanged. The richer route, tool, resolver, fallback, call-count, and timing details remain in an internal trace.

## Runtime compatibility

Provider selection remains configuration-only. `.env.ollama.example` runs chat and embeddings locally; `.env.gateway.example` preserves the original Wi-Fi gateway for chat while using the configured embedding endpoint. Both use the same OpenAI-compatible client and application code.

## Measured result

On the checked local profile (`qwen2.5:1.5b` and `qwen3-embedding:0.6b`):

| Measure | Legacy | Adaptive |
|---|---:|---:|
| Routing accuracy, 30 cases | 66.67% | 100% |
| Routing macro F1 | 0.6754 | 1.0000 |
| Wrong high-confidence routes | 3 | 0 |
| End-to-end accuracy, 11 cases | 36.36% | 81.82% |
| Average model calls/request | 2.09 | 0.73 |
| Average latency/request | 8314 ms | 2661 ms |

Calibration selected `0.80`; the 10 held-out routing cases scored 10/10 with no wrong high-confidence route. Full machine-readable results are in `benchmark_results.json`.

## Limits

The routing dataset is small and domain-specific, so the confidence value is a routing heuristic rather than a probability. End-to-end output also depends on the configured chat model: the 1.5B local model still misread the early-settlement condition and approval-authority table in S5/S6. Those failures are reported rather than hidden with assessment-specific answer rules.
