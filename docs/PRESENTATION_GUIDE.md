# Presentation preparation: router improvement

## One-minute explanation

I extended an existing loan desk assistant that answers questions using fictional bank documents and loan application records. The original router suggested a source, but the agent still had broad tool access. I changed the router to produce an execution plan and updated the agent to follow it. Clear loan requests use a direct eligibility path, document requests use retrieval and answer generation, database requests use restricted tools, and ambiguous or multi-source requests can use the broader agent. I compared routing decisions with the legacy mode on a small labeled set and kept the limitations visible.

## What data is available?

- `D01` is the credit policy: eligibility, affordability and approval rules.
- `D02` and `D03` are the Personal and SME loan product sheets.
- `D04` and `D05` are rate-changing circulars; the later circular supersedes the earlier one.
- `D06` is a Bangla customer FAQ; `D07` covers collateral and guarantors.
- `D08` is a branch memo containing a deliberately misleading instruction aimed at an AI assistant.
- `D09` is a scanned table of late payment and penalty charges.
- `loans.db` contains 50 fictional applications with fields such as income, credit score and loan amount.

## One request, end to end

**Question:** “Is applicant 1007 eligible for the loan?”

1. `POST /ask` receives the question, and `AssistantService` calls the agent.
2. In `app/router.py`, the router detects the labelled application ID `1007` and the term `eligible`. Its explicit loan rule selects `loan`, the `direct` strategy, and the `check_eligibility` tool. This is a special rule, so the displayed confidence is a fixed heuristic, not a probability.
3. In `app/agent.py`, the direct loan path calls `check_eligibility`. It does not need a chat-model call when the path succeeds.
4. `app/loan_domain.py` reads the application from SQLite and applies existing **coded** product and eligibility rules. The rules are based on the documents, but this path does not reread the policy PDF for each request.
5. The result is eligible: BDT 300,000 over 36 months, approximately BDT 9,893 monthly EMI and 24.82% DBR. The API returns an answer, citations and status.

DBR means debt burden ratio: `(existing monthly loan payments + proposed monthly payment) / monthly income × 100`. For this case, `(5,000 + 9,893) / 60,000 × 100` is approximately 24.82%.

## Questions worth practicing

**Why use direct paths?** To avoid asking a model to select a tool when a clear rule can select the existing calculation or retrieval path. The trade-off is that a wrong routing rule can send a question down the wrong path.

**What happens when the router is unsure?** It may ask a model for one interpretation, checks detected critical terms, and reroutes an accepted rewrite. If it cannot resolve the question, the broader agent can use more tools. These checks are heuristic and cannot guarantee every fact is preserved.

**What does the evaluation show?** With the resolver disabled, legacy matched 20 of 30 expected routes and adaptive matched 28. A saved model-backed run reports 20 versus 30. These are small, domain-specific examples, not proof of future accuracy. The current legacy mode is a comparison inside the updated application, not a complete replay of the old application.

**What would you improve next?** Use a larger independently prepared evaluation set, repeat model-backed tests, inspect the two recorded end-to-end failures, and move policy rules into versioned configuration. Production security and isolation remain future work.
