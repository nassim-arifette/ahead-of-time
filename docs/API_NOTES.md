# API notes: mistralai 3.11.0, langfuse 5.3.0, clickhouse-connect 1.14.0

Checked on 2026-12-05 against `.venv` (Python 3.11.0).
How each item was checked:
- **[src]**: the signature or field names were read from the installed package.
- **[run]**: the snippet ran offline, with a mocked HTTP transport or an in-memory OTel exporter, and no API keys.
- **[docs]**: the item comes from the official docs on the date above.

> Note: `uv run python` currently fails because the project build expects `src/ahead_of_time/__init__.py`.
> Until that file exists, use `.venv/Scripts/python.exe` or `uv run --no-project python`.

---

## 1. mistralai 3.11.0

### Import / client [src][run]
In 3.x the import is **`from mistralai.client import Mistral`**. `from mistralai import Mistral` raises ImportError, because `mistralai` is a namespace package.

```python
import os
from mistralai.client import Mistral
client = Mistral(api_key=os.environ["MISTRAL_API_KEY"], timeout_ms=60_000)  # also: server="eu"/"us", server_url=..., retry_config=...
```

### Chat with tools: full round trip [run]
```python
import json
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
        # optional: "strict": True
    },
}]
messages = [{"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Weather in Paris?"}]

resp = client.chat.complete(
    model="mistral-large-4-0",
    messages=messages,
    tools=tools,
    tool_choice="auto",          # "auto" | "none" | "any" | "required"
    parallel_tool_calls=True,
    temperature=0.2, max_tokens=1024,
)
choice = resp.choices[0]
msg = choice.message                       # AssistantMessage
# choice.finish_reason: "stop" | "length" | "model_length" | "error" | "tool_calls"

messages.append(msg)                       # the AssistantMessage object can be appended as is
for tc in msg.tool_calls or []:            # ToolCall(id, type, index, function=FunctionCall(name, arguments))
    args = tc.function.arguments
    args = json.loads(args) if isinstance(args, str) else args   # type is Union[str, dict]
    result = {"temp": 21}
    messages.append({"role": "tool", "tool_call_id": tc.id,
                     "name": tc.function.name, "content": json.dumps(result)})

resp2 = client.chat.complete(model="mistral-large-4-0", messages=messages, tools=tools)
print(resp2.choices[0].message.content)    # str, or a list of chunks (TextChunk.text) in some cases
```

The second request sent this payload (taken from the mock):
`{"role":"assistant","content":"","tool_calls":[{"function":{"name":..,"arguments":"{...}"},"type":"function","index":0,"id":"call_1"}],"prefix":false}`, then
`{"role":"tool","tool_call_id":"call_1","name":"get_weather","content":"{...}"}`.

Field names [src]:
- `AssistantMessage(role, content, tool_calls, prefix)`
- `ToolMessage(content, role="tool", tool_call_id, name)`
- `UserMessage(content)`
- `SystemMessage(content)`
- Typed classes live in `mistralai.client.models`. Plain dicts also work.

### Usage [run]
```python
u = resp.usage                    # UsageInfo
u.prompt_tokens, u.completion_tokens, u.total_tokens
u.prompt_tokens_details           # PromptTokensDetails(cached_tokens, audio_tokens) or None
```
Other response fields: `resp.id`, `resp.model`, `resp.created`.

### JSON mode / structured output [run]
```python
# JSON mode
client.chat.complete(model=..., messages=..., response_format={"type": "json_object"})

# JSON schema, raw form. "schema" is the alias of JSONSchema.schema_definition.
client.chat.complete(model=..., messages=..., response_format={
    "type": "json_schema",
    "json_schema": {"name": "Answer", "schema": {...}, "strict": True}})

# Pydantic helper. It builds a strict json_schema (additionalProperties: false) and parses the reply.
from pydantic import BaseModel
class Answer(BaseModel):
    answer: str
p = client.chat.parse(Answer, model="mistral-small-latest", messages=[...], temperature=0)
p.choices[0].message.parsed       # -> Answer instance, or None
p.usage                           # same UsageInfo
```

Async variants: `complete_async`, `parse_async`. Streaming: `stream`, `stream_async`, `parse_stream`.
Other `chat.complete` parameters: `reasoning_effort` (`'none'|'minimal'|'low'|'medium'|'high'|'xhigh'|'max'`), `prompt_mode='reasoning'`, `random_seed`, `metadata`, `prompt_cache_key`, `service_tier`.

### Model IDs and pricing [docs] (USD per 1M tokens)
| Model | API id(s) shown in docs | Input | Cached input | Output | Context |
|---|---|---|---|---|---|
| Mistral Large 4 (v26.10, GA) | `mistral-large-4-0`, `mistral-large` | 0.70 | 0.07 | 2.10 | 1M |
| Mistral Medium 3.5 (v26.04) | `mistral-medium-3-5-26-04`, `mistral-medium-latest` (the models overview page also lists `mistral-medium-3-5`) | **not on official pricing page**; a search snippet says 1.50 / 0.15 / 7.50 (UNVERIFIED) | | | 256K |
| Mistral Small 4 (v26.03) | `mistral-small-4-0-26-03`, `mistral-small-2603`, `mistral-small-latest` | 0.15 | not listed | 0.60 | 256K |

Notes and flags:
- **Large 4.** The docs do **not** list `mistral-large-latest` as an alias of Large 4. Use `mistral-large-4-0`.
- **Previous Large.** Large 3 is `mistral-large-2512`. It is deprecated on 2026-10-31 and retires on 2027-04-30.
- **Medium 3.5.** It is marked **deprecated as of 2026-10-31**; the docs recommend Large 4 for new integrations. Its price was not on https://docs.mistral.ai/inference/pricing when checked.
- **Checking an id.** Without a key the ids could not be resolved live. With a key, `client.models.list()` gives the authoritative list.
- **Sources.** https://docs.mistral.ai/models/mistral-large-4-0.md, https://docs.mistral.ai/models/mistral-small-4-0-26-03, https://docs.mistral.ai/models/mistral-medium-3-5-26-04, https://docs.mistral.ai/inference/pricing

---

## 2. langfuse 5.3.0 (OpenTelemetry-based)

### Init from env [src][run]
Environment variables read by the SDK:
- `LANGFUSE_PUBLIC_KEY`
- `LANGFUSE_SECRET_KEY`
- **`LANGFUSE_BASE_URL`**: preferred. `LANGFUSE_HOST` still works but is marked *deprecated* in `environment_variables.py`. The default is `https://cloud.langfuse.com`.
- Optional: `LANGFUSE_TRACING_ENVIRONMENT`, `LANGFUSE_RELEASE`, `LANGFUSE_SAMPLE_RATE`, `LANGFUSE_FLUSH_AT`, `LANGFUSE_FLUSH_INTERVAL`, `LANGFUSE_DEBUG`, `LANGFUSE_TRACING_ENABLED`.

```python
from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()            # singleton built from env
# or explicitly: Langfuse(public_key=..., secret_key=..., base_url=..., environment=..., release=...)
langfuse.auth_check()              # network call; optional
```

### Trace with nested agents / tools / generations [run]
There is **no `update_current_trace` in v5**. Trace-level attributes are set with `propagate_attributes(...)`, a module-level function. Trace input and output come from the **root observation's** input and output.

```python
from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

@observe(name="search_tool", as_type="tool")      # as_type: span|agent|tool|chain|retriever|evaluator|guardrail|generation|embedding
def search(q): return {"hits": 3}                  # args are captured as input, the return value as output

@observe(name="researcher", as_type="agent")
def researcher(q):
    with langfuse.start_as_current_observation(
        name="mistral-chat", as_type="generation",
        model="mistral-large-4-0",
        input=messages, model_parameters={"temperature": 0.2},
    ) as gen:
        resp = client.chat.complete(model="mistral-large-4-0", messages=messages)
        gen.update(
            output=resp.choices[0].message.content,
            usage_details={"input": resp.usage.prompt_tokens, "output": resp.usage.completion_tokens},
            cost_details={"input": resp.usage.prompt_tokens * 0.70e-6,
                          "output": resp.usage.completion_tokens * 2.10e-6},   # USD
        )
    return search(q)

with langfuse.start_as_current_observation(name="run", as_type="span", input={"q": "hi"}) as root:
    with propagate_attributes(trace_name="pipeline-run", session_id="sess-1", user_id="u-1",
                              tags=["dev"], metadata={"run_id": "r1"}, version="v1"):
        out = researcher("hi")
        trace_id = langfuse.get_current_trace_id()   # 32-hex string; equals root.trace_id
        obs_id   = langfuse.get_current_observation_id()
    root.update(output=out)                          # becomes the trace output

langfuse.flush()        # call at the end of scripts and jobs; shutdown() also flushes
```

The offline run confirmed:
- All 4 spans share one trace id.
- The OTel attributes written are `langfuse.trace.name`, `session.id`, `user.id`, `langfuse.trace.tags`, `langfuse.trace.metadata.run_id`, `langfuse.observation.type`, `langfuse.observation.model.name`, `langfuse.observation.usage_details` and `langfuse.observation.cost_details`.

Details:
- **Manual end.** `start_observation(...)` returns an object you must `.end()` yourself. `start_as_current_observation(...)` is a context manager and ends the observation on exit.
- **Child observations.** Observations also have `.start_observation(...)` and `.start_as_current_observation(...)`.
- **Updating the current observation.** Use `langfuse.update_current_span(output=..., metadata=...)` or `langfuse.update_current_generation(model=, usage_details=, cost_details=, ...)`.
- **Gotcha with @observe.** Inside an `@observe` function, the function's return value overwrites any `output` you set with `update_current_span`. To stop that, use `@observe(capture_output=False)`.
- **Propagation limits.** `propagate_attributes` only affects the current span and spans created after it, so call it early. `user_id`, `session_id` and `trace_name` must be ASCII and at most 200 characters. `metadata` values are coerced to str, and values over 200 characters are dropped.
- **Usage keys.** `usage_details` is `Dict[str,int]`; the keys `input` and `output` are the ones used in the Langfuse Mistral docs.
- **Cost.** `cost_details` is `Dict[str,float]` in USD. If you leave it out, Langfuse infers cost server-side only if it has a model definition matching the model name. UNVERIFIED whether it has one for `mistral-large-4-0`, so pass cost explicitly.
- **Object attributes.** Observation objects expose `.id` and `.trace_id`.

### Scores [src][run]
```python
langfuse.score_current_trace(name="quality", value=0.8)               # data_type defaults to numeric for floats
langfuse.score_current_span(name="json_valid", value=1.0, data_type="NUMERIC")
gen.score(name="json_valid", value=1.0)          # on an observation object
root.score_trace(name="quality", value=0.8)       # trace of that observation
langfuse.create_score(name="quality", value=0.8, trace_id=trace_id,
                      observation_id=None, comment="...", data_type="NUMERIC")  # outside of context
```
`data_type` takes `'NUMERIC' | 'CATEGORICAL' | 'BOOLEAN' | 'TEXT' | 'CORRECTION'`. Scores are sent through the background batch and flushed by `flush()`.

### Trace id / URL [src]
```python
trace_id = langfuse.get_current_trace_id()
url = langfuse.get_trace_url(trace_id=trace_id)   # f"{base_url}/project/{project_id}/traces/{trace_id}"
```
`get_trace_url` makes an API call (with keys) to look up the project id, and returns `None` if that fails.
To choose the trace id up front, use `Langfuse.create_trace_id(seed="run-123")` together with `start_as_current_observation(trace_context={"trace_id": tid}, ...)`.

### Native Mistral integration? [src][docs]
**No native Langfuse wrapper for the Mistral SDK.** The Langfuse package ships drop-in modules only for OpenAI (`langfuse.openai`) and LangChain.
The docs page https://langfuse.com/integrations/model-providers/mistral-sdk recommends wrapping calls by hand: `@observe(as_type="generation")` plus `update_current_generation(usage_details={"input": prompt_tokens, "output": completion_tokens})`.

The v5 default span filter does accept the OTel scope `opentelemetry.instrumentation.mistralai` (it is in `KNOWN_LLM_INSTRUMENTATION_SCOPE_PREFIXES`). So a third-party OpenLLMetry instrumentor for Mistral would export, but it is **not installed** and its compatibility with mistralai 3.x is UNVERIFIED.
By default v5 exports only Langfuse spans, `gen_ai.*` spans and known instrumentor scopes. To change that, use `Langfuse(should_export_span=...)`.

### Reading data back (for export to another DB) [src][docs]
In v5, **`api.trace.get` / `api.trace.list` and `api.sessions` are removed**; `api.trace` only has `delete` and `delete_multiple`. Everything goes through **observations v2**, which needs a Langfuse v4+ server. Langfuse Cloud qualifies.

```python
from datetime import datetime, timedelta, timezone
since = datetime.now(timezone.utc) - timedelta(days=1)

rows = []
for page in langfuse.iter_observation_pages(          # auto-paginates on page.meta.cursor
        from_start_time=since, type="GENERATION",       # or trace_id=..., session_id=..., name=...
        fields="core,basic,time,model,usage,metrics,trace_context",
        limit=1000):
    for o in page.data:                                 # ObservationV2 (pydantic, snake_case attrs)
        rows.append(dict(
            id=o.id, trace_id=o.trace_id, parent_id=o.parent_observation_id, type=o.type,
            name=o.name, start_time=o.start_time, end_time=o.end_time,
            model=o.model, usage=o.usage_details, cost=o.cost_details,
            total_cost=o.total_cost,          # USD
            latency_s=o.latency,              # seconds
            ttft_s=o.time_to_first_token,     # seconds
            session_id=o.session_id, user_id=o.user_id,
            trace_name=o.trace_name, tags=o.tags, env=o.environment))
```

- **Single page.** Use `langfuse.api.observations.get_many(fields=..., limit=<=1000, cursor=..., trace_id=..., from_start_time=..., to_start_time=..., filter=<json str>)`. It returns `ObservationsV2Response(data, meta.cursor)`. Keep paging until `meta.cursor` is None; pages may be empty while the cursor is still set.
- **Field groups** for `fields`:
  - `core`: id, traceId, startTime, endTime, projectId, parentObservationId, type
  - `basic`: name, level, statusMessage, version, environment, bookmarked, public, userId, sessionId, isRootObservation
  - `time`: completionStartTime, createdAt, updatedAt
  - `io`: input, output (raw strings)
  - `metadata`
  - `model`: model, internalModelId, modelParameters
  - `usage`: usageDetails, costDetails, totalCost, usagePricingTierName
  - `prompt`
  - `metrics`: latency, timeToFirstToken
  - `trace_context`: tags, release, traceName
  - The default is `core` + `basic` only.
- **Other read endpoints.** `langfuse.api.metrics.metrics(query=<json str>)` returns aggregates. `langfuse.api.scores.get_many(trace_id=..., observation_id=..., cursor=...)` returns scores. Async versions are on `langfuse.async_api` and `aiter_observation_pages`.
- **Freshness.** Observations v2 and metrics v2 are real-time; other endpoints can lag by about 10 minutes (per the docstring).
- **Deduplication.** Rows are not deduplicated; dedupe by `id`.

---

## 3. clickhouse-connect 1.14.0 [src]

```python
import clickhouse_connect
client = clickhouse_connect.get_client(
    host="xxx.clickhouse.cloud", username="default", password=os.environ["CH_PASSWORD"],
    port=8443, secure=True, database="default")   # all keyword-only
# port 8443/443 alone implies https; secure=True alone defaults the port to 8443

client.command("CREATE TABLE IF NOT EXISTS obs (id String, ts DateTime64(3), cost Float64, emb Array(Float32)) "
               "ENGINE = MergeTree ORDER BY (ts, id)")

# row-oriented insert with explicit column names
client.insert("obs", [["a", dt, 0.001, [0.1, 0.2, 0.3]],
                      ["b", dt, 0.002, np.array([0.4, 0.5], dtype=np.float32)]],
              column_names=["id", "ts", "cost", "emb"])
# column-oriented: client.insert("obs", [ids, tss, costs, embs], column_names=[...], column_oriented=True)
# to skip the DESCRIBE round trip, add column_type_names=["String","DateTime64(3)","Float64","Array(Float32)"]

# pandas
df = client.query_df("SELECT * FROM obs WHERE cost > {min:Float64}", parameters={"min": 0.0})
client.insert_df("obs", df)                     # column_names defaults to df.columns; it calls insert() internally
rows = client.query("SELECT count() FROM obs").result_rows
client.close()
```

- **Array(Float32).** The value in the column can be a Python `list[float]` or a 1-D `np.ndarray(float32)` per row. Both serialize through the native `Array(Float32)` type; checked offline with `get_from_name('Array(Float32)').write_column`, since no server was available. In `insert_df`, use an object-dtype column whose cells are lists or arrays.
- **Parameter binding.** Server-side `{name:Type}` placeholders are used above. Client-side `%(name)s` also exists, but only the server-side form appears in this note.
- **Return type of `command`.** It returns `str | int | Sequence[str] | QuerySummary`.
- **Dependencies.** pandas 3.1.2 and numpy 2.4.6 are installed in the venv.
- **NOT verified against a live server.** That covers the actual network inserts and queries; no server or chdb was available.
