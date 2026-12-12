# Nodi Bank Loan Desk Assistant — Router Improvement

## Problem and scope

- Bank staff need answers from **loan policies** and **application records**.
- The existing assistant already had document search, SQLite access, loan calculations and an API.
- The old router suggested a source, but the agent still had broad tool access. For this round, I improved routing **and its execution**.

## Architecture

![Assistant architecture and Router V2 flow](docs/assessment_pipeline.svg)

[Open the editable Draw.io diagram](docs/assessment_pipeline.drawio)

- **Routing signals:** English/Bangla phrases, application IDs, database schema and document names.
- **Execution paths:**
  - **Loan eligibility:** call the existing eligibility service directly to check an applicant's record against coded rules.
  - **Policy question:** retrieve relevant document passages, then use them to generate an answer.
  - **Database question:** let the agent inspect and query the database using restricted read-only tools.
  - **Uncertain or multi-source question:** use the broader agent when the question needs multiple sources or remains unclear.
- **Unclear wording:** an optional LLM proposes one rewrite. The router checks detected numbers and key terms before rerouting; rejected or failed rewrites use the original question.
- **Agent changes:** added execution paths, tool allow-lists and a bounded fallback. The public API remains unchanged.

## Example: Bangla eligibility question

**Question:** “আবেদনকারী ১০০৭ যোগ্য কি?” — Is applicant 1007 eligible?

| Previous router | Router V2 |
|---|---|
| **1. Read the question.**<br>• The ID pattern does not match Bangla digits `১০০৭`.<br><br>**2. Choose a route.**<br>• Select the broader **hybrid** agent.<br><br>**3. Ask the LLM to choose a tool.**<br>• It may select `check_eligibility`.<br><br>**4. Run the chosen tool.**<br>• If eligibility is selected, read and check the application.<br><br>**5. Ask the LLM to continue.**<br>• Use the tool result to prepare an answer. | **1. Read and route the question.**<br>• Normalize `১০০৭` to `1007`.<br>• Recognize the eligibility question and select **loan**.<br><br>**2. Check eligibility directly.**<br>• Call `check_eligibility(1007)` and apply the coded rules.<br><br>**3. Return the result.**<br>• Format the answer directly—no chat-model call on this successful path. |

- **Evidence:** case `L03` in `offline_routing_report.json`, with the LLM resolver disabled.
- **Routing result:** previous → `hybrid`; V2 → `loan` (the expected route).
- **Time:** the recorded 11-question run averaged **8.31 seconds** for legacy and **2.66 seconds** for V2. This is an overall average, not a measurement of this specific question.
- **Limit:** the previous steps show a possible tool-calling sequence; the LLM may choose different tools. The routing test does not measure the final answer for this case.

## Example: when the model does not choose a tool

**Question:** “What is the monthly EMI for applicant 1007?”

| Previous router | Router V2 |
|---|---|
| **1. Route the question.**<br>• Send it to the agent with the `loan` hint.<br><br>**2. Ask the model to choose a tool.**<br>• In this simulated failure, the model returns no tool call.<br><br>**3. Retry the model.**<br>• The simulated model again returns no tool call.<br><br>**4. Result:** “I don't know based on the provided sources.” | **1. Route the question.**<br>• Select the direct loan path.<br><br>**2. Run the eligibility tool.**<br>• Read applicant `1007` and calculate the EMI using the existing rules.<br><br>**3. Result:** about **BDT 9,893 per month**.<br>• No chat-model call is needed on this successful path. |

- **What this demonstrates:** V2 can answer this question even when tool selection by a model fails.
- **Test condition:** this was a controlled simulation using a fake model that returned no tool call twice; it was not a live-model benchmark or proof that the previous router always fails.

## Measurement

| Measurement | Previous | V2 |
|---|---:|---:|
| Routing matches, resolver disabled | 20/30 | 28/30 |
| Routing matches, earlier model-backed run | 20/30 | 30/30 |
| End-to-end checks passed, earlier run | 4/11 | 9/11 |
| Average model calls per request, earlier run | 2.09 | 0.73 |
| Average request latency, earlier run | 8.31 s | 2.66 s |

- **Limit:** small, domain-specific test sets; the saved model-backed run lacks detailed per-request traces. Legacy mode is evaluated within the current codebase.

## Next step: source-aware SourceRegistry

- Extend `SourceRegistry` to record each file's type and recommended extraction method.
- Select an extractor for each source:
  - Text or Markdown → text extraction.
  - HTML → extract readable text.
  - PDF with embedded text → PDF text extraction.
  - Scanned PDF → OCR, with a vision-language model where needed.
- Process different files concurrently: register each source, then extract and chunk it while other files are being registered or processed.
- The project already discovers sources and selects loaders; this plan would make the registry's extraction decisions explicit and support parallel processing.
