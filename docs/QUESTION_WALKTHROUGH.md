# Follow one question through the Loan Desk

Start at [the FastAPI handler](../app/main.py#L70). The most useful pause is [agent.py line 961](../app/agent.py#L961). At that line, the router has chosen a path and the agent is about to act on it.

## One question, two paths

> What is the maximum amount I can borrow for business expansion?

I sent this question through FastAPI TestClient in each mode using the same local Ollama models and a separate 45-chunk index. Both responses cited the SME Growth Loan product sheet. These are the main calls observed on this run. Counts and fallback behavior can change on another run.

```mermaid
flowchart TD
  A["POST /ask · AskRequest"] --> B["main.ask()"]
  B --> C["AssistantService.answer()"]
  C --> D["SourceRegistry.refresh()"]
  D --> E["New AssessmentAgent · answer()"]
  E -->|V2 adaptive| F["QueryRouter.plan()"]
  F --> G["Database route"]
  G --> H["Inspect schema · run SQL four times"]
  H --> I["Fallback · search documents"]
  E -->|V3 semantic| J["SemanticRouter.collect()"]
  J --> K["Embed question · search Chroma and BM25"]
  K --> L["QueryRouter.plan()"]
  L --> M["Document route · reuse search hits"]
  I --> N["Synthesize answer and select citations"]
  M --> N
  N --> O["public_response() · AskResponse"]
```

The key distinction is **when the agent sees the passages**. In V3 they are available at [the routing decision](../app/agent.py#L959). The document tool can reuse the matches. In V2 the first search in this run happened during [fallback](../app/agent.py#L639).

## Where to pause in VS Code

Set a breakpoint by clicking the left gutter. Use F5 to continue to the next breakpoint, F11 to step into a call and F10 to step over it. In **Run and Debug**, select an entry in **Call Stack** to see the variables for that caller.

| Stop | Watch or expand | What you learn |
| --- | --- | --- |
| [main.py · 70](../app/main.py#L70) | `request.question` | What FastAPI received after validation |
| [service.py · 133](../app/service.py#L133) | `self.settings.router_mode`, `self.index.size` | Which mode and index are active |
| [agent.py · 959](../app/agent.py#L959) | `self.evidence` | In V3, inspect `similarities`, `schema_match` and `hits`. In V2 this is normally None. |
| [agent.py · 961](../app/agent.py#L961) | `route.intent`, `route.reason`, `route.allowed_tools` | Why the next branch was chosen |
| [service.py · 134](../app/service.py#L134) | `result["routing_trace"]`, `result["tool_trace"]` | What actually ran, including retries and fallbacks |
| [main.py · 44](../app/main.py#L44) | `result["citations"]` | Which evidence makes it to the public response |

Start with just the fourth and fifth stops. The [public response](../app/main.py#L53) exposes only answer, citations and status. Inspect the trace before that conversion.

### Reproduce in the debugger

For a repeatable local session with Ollama already configured, add this entry to the `configurations` array in a VS Code Python debug configuration. It starts a separate test API on localhost. Startup rebuilds the walkthrough index. Use a fresh path if that name already holds anything important.

```json
{
  "name": "Loan Desk · follow one question",
  "type": "debugpy",
  "request": "launch",
  "module": "uvicorn",
  "python": "${workspaceFolder}/.venv/bin/python",
  "args": ["app.main:app", "--host", "127.0.0.1", "--port", "8017"],
  "cwd": "${workspaceFolder}",
  "env": {
    "CHROMA_PATH": "${workspaceFolder}/data/chroma/walkthrough",
    "AUTO_INGEST": "1",
    "ENABLE_VISION": "0",
    "ROUTER_MODE": "semantic",
    "SEMANTIC_STRICT": "1",
    "INCLUDE_DEBUG_TRACE": "1"
  },
  "justMyCode": true
}
```

Select that configuration, press F5 and wait for startup. Open [FastAPI docs](http://127.0.0.1:8017/docs), expand **POST /ask**, choose **Try it out**, paste the request below and press **Execute**. VS Code pauses while the browser waits. Continue with F5 until the response arrives.

```json
{"question":"What is the maximum amount I can borrow for business expansion?"}
```

Stop the debugger with Shift+F5. Change only the test configuration's `ROUTER_MODE` to `adaptive` to compare V2. If an index or embedding check fails, inspect [health](http://127.0.0.1:8017/health).

## Two more paths observed in V3

| Question | Agent method | Evidence |
| --- | --- | --- |
| Is applicant 1007 eligible for the loan? | [Direct loan](../app/agent.py#L731) | [Eligibility calculation](../app/loan_domain.py#L180) uses the application record and coded rules. |
| What is the maximum requested amount? | [Restricted agent loop](../app/agent.py#L471) | The agent inspected the schema, then [executed read-only SQL](../app/sqlite_tools.py#L41). |

Both V3 requests gathered semantic evidence first. Searching the index does not guarantee that the document tool will supply the answer.

## Class directory

There are 23 class definitions under `app/` in this snapshot. The service survives across requests. Each request gets a fresh agent. Creation of a tool object does not mean its tool ran.

| Lifetime or role | Class | Connection |
| --- | --- | --- |
| Startup | [Settings](../app/config.py#L29) | Selects providers, paths and router mode. |
| Startup | [AssistantService](../app/service.py#L17) | Created in [main.py](../app/main.py#L14). Owns clients, registry, index and optional semantic router. |
| Shared | [SourceRegistry](../app/source_registry.py#L41) | Discovers documents and inspects SQLite schemas. |
| Refresh | [DatabaseSource](../app/source_registry.py#L27) | Describes a registered database for routing and SQL. |
| Shared | [ChromaHybridIndex](../app/vector_store.py#L51) | Stores chunks, combines vector and lexical matches, returns search hits. |
| Shared in V3 | [SemanticRouter](../app/semantic_router.py#L31) | Compares the question to intent examples, schema descriptions and passages. |
| Input | [AskRequest](../app/models.py#L68) | Validates the question before FastAPI calls the handler. |
| Per request | [AssessmentAgent](../app/agent.py#L135) | Constructs the router and tool services. Executes the selected plan. |
| Per request | [QueryRouter](../app/router.py#L223) | Chooses a plan using the configured mode. |
| V3 data | [RoutingEvidence](../app/models.py#L88) | Carries similarities, the question vector and retrieved passages. |
| Search result | [SearchHit](../app/models.py#L37) | Links one chunk to dense, lexical and combined scores. |
| Optional | [ToolPlan](../app/query_planner.py#L7) | Validates the chat planner's choice for uncertain V3 requests. |
| Decision | [RouteDecision](../app/models.py#L45) | Specifies intent, strategy, allowed tools and reasons. |
| Tool | [ReadOnlySQLiteTool](../app/sqlite_tools.py#L17) | Validates and runs a read-only query. |
| Tool | [LoanDomainService](../app/loan_domain.py#L113) | Retrieves applications and computes eligibility, EMI and DBR. |
| Output | [AskResponse](../app/models.py#L81) | Defines the three public fields. |
| Ingestion | [LoadedSection](../app/models.py#L10) | Text and source location from a loader. |
| Ingestion | [Chunk](../app/models.py#L23) | A searchable piece of a section with citation metadata. |
| Ingestion | [VisionDescriber](../app/vision.py#L8) | Optional model for interpreting visual inputs. |
| Ingestion | [LocalOCR](../app/ocr.py#L48) | Extracts text from scanned content. |
| Ingestion | [OCRLine](../app/ocr.py#L13) | Holds recognized text and position. |
| Ingestion | [_TextHTMLParser](../app/loaders.py#L30) | Extracts text from HTML. |
| Ingestion | [UnsupportedDocumentError](../app/loaders.py#L26) | Signals a format the loader cannot process. |

For a new class, use **Go to Definition** with F12 and **Find All References** with Shift+F12. The line links above describe this revision and can move as the code changes.

[VS Code navigation](https://code.visualstudio.com/docs/editing/editingevolved) · [Python debugger](https://code.visualstudio.com/docs/python/debugging)
