# Structured Outputs and Tools

Reliable production AI systems do not scrape free-form prose with brittle regexes — they force the model to emit **schema-validated JSON (structured outputs)** and invoke **typed Python functions (tool calling)**.

> **Package & Version Compatibility (Pydantic v2, OpenAI SDK, LangChain v1.0+)**
> - Schema definitions: `pydantic` v2 (`BaseModel`, `Field`, `field_validator`, `model_validator`)
> - OpenAI native structured outputs: `openai` SDK (`client.responses.parse(..., text_format=Schema)` and `client.beta.chat.completions.parse(..., response_format=Schema)`)
> - LangChain structured outputs & tools: `langchain-core` (`@tool`, `InjectedToolArg`, `model.with_structured_output(Schema)`, `model.bind_tools(tools)`)
> - LangChain v1.0+ agent factory: **`from langchain.agents import create_agent`** (built on LangGraph!)
> - **DEPRECATED / LEGACY:**
>   - `PydanticOutputParser` — avoid when the model supports native **`model.with_structured_output(Schema)`** (fallback only for legacy text-only models lacking tool/JSON-schema support)
>   - `AgentExecutor` — moved to `langchain-classic`
>   - `langgraph.prebuilt.create_react_agent` — deprecated in favor of **`from langchain.agents import create_agent`**

---

## Important Syntax

| Syntax / Import | Purpose |
| :--- | :--- |
| `from pydantic import BaseModel, Field, field_validator, model_validator` | Define and validate Pydantic v2 schemas |
| `model.with_structured_output(Schema)` | LangChain native structured output (returns validated `Schema` instance) |
| `model.with_structured_output(Schema, include_raw=True)` | Returns `{"raw": AIMessage, "parsed": Schema \| None, "parsing_error": Exception \| None}` |
| `client.responses.parse(model=..., input=..., text_format=Schema)` | OpenAI Responses API structured output (`response.output_parsed`) |
| `client.beta.chat.completions.parse(model=..., messages=..., response_format=Schema)` | OpenAI Chat Completions structured output (`.choices[0].message.parsed` & `.refusal`) |
| `from langchain_core.tools import tool, InjectedToolArg` | Turn Python functions into tool schemas; hide runtime-only args from the LLM |
| `model.bind_tools(tools)` | Attach tool JSON schemas to a chat model (returns `AIMessage` with `.tool_calls`) |
| `from langchain.agents import create_agent` | High-level LangChain v1.0+ agent builder powered by LangGraph |
| `create_agent(model=..., tools=..., system_prompt=...)` | Create a ready-to-invoke tool-calling agent |

---

## Commonly Used Methods & Functions

| API | Input | Output / Accessor | Notes |
| :--- | :--- | :--- | :--- |
| `Field(description=..., ge=..., le=..., min_length=...)` | Metadata & constraints | JSON schema field rules | Clear `description` dramatically improves LLM accuracy |
| `Literal["bug", "feature", "billing"]` | Fixed enum values | JSON Schema `enum` | Constrains classification outputs cleanly |
| `with_structured_output(Schema)` | Pydantic class / TypedDict / JSON Schema | `Schema` instance | Use `strict=True` where provider supports schema guarantees |
| `with_structured_output(Schema, include_raw=True)` | Pydantic class | Dict with `raw`, `parsed`, `parsing_error` | Essential for logging token usage & graceful retry/fallback |
| `client.responses.parse(..., text_format=Schema)` | `input` messages/text | `response.output_parsed` | Check refusal items in `response.output` before reading parsed |
| `client.beta.chat.completions.parse(..., response_format=Schema)` | `messages` list | `msg.parsed` or `msg.refusal` | Always check `if msg.refusal:` before using `msg.parsed` |
| `@tool` | Function w/ type hints + docstring | `BaseTool` object | Inspect generated schema via `my_tool.args_schema.model_json_schema()` |
| `Annotated[str, InjectedToolArg]` | Function parameter | Omitted from LLM schema | Inject secrets, `user_id`, or DB sessions securely at runtime |
| `response.tool_calls` | From `model.bind_tools(tools).invoke(...)` | `list[dict]` (`name`, `args`, `id`) | Empty list `[]` if model answered directly |

---

## Syntax Examples with Expected Outputs

### 1. Pydantic v2 Schema with `Field`, `Literal`, and Validators

```python
from typing import Literal
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator


class SupportTicket(BaseModel):
    summary: str = Field(..., min_length=5, max_length=120, description="One-line issue summary")
    category: Literal["bug", "billing", "feature", "security"] = Field(
        description="Primary ticket category"
    )
    severity: int = Field(..., ge=1, le=5, description="1 = low, 5 = critical outage")
    affected_users: int = Field(default=1, ge=1, description="Estimated impacted users")
    requires_escalation: bool = Field(
        default=False,
        description="True for security incidents or severity >= 4",
    )

    @field_validator("summary")
    @classmethod
    def strip_summary(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def enforce_escalation_rule(self) -> "SupportTicket":
        if (self.category == "security" or self.severity >= 4) and not self.requires_escalation:
            raise ValueError("Security tickets and severity >= 4 must set requires_escalation=True")
        return self


ticket = SupportTicket(
    summary="  Login fails with HTTP 500  ",
    category="bug",
    severity=4,
    requires_escalation=True,
)
print(ticket.model_dump())

try:
    SupportTicket(summary="Token leak", category="security", severity=3, requires_escalation=False)
except ValidationError as exc:
    print("Caught validation error:", exc.errors()[0]["msg"])
```

**Expected Output (deterministic — no API key needed!):**
```text
{'summary': 'Login fails with HTTP 500', 'category': 'bug', 'severity': 4, 'affected_users': 1, 'requires_escalation': True}
Caught validation error: Value error, Security tickets and severity >= 4 must set requires_escalation=True
```

---

### 2. LangChain `model.with_structured_output(Schema)` (vs Legacy `PydanticOutputParser`)

> **Why avoid `PydanticOutputParser`?** It injects verbose format instructions into the prompt and parses raw text with regex/JSON loads, which fails more often and wastes tokens. Use native **`model.with_structured_output(Schema)`** whenever supported by your provider.

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Direct structured output (returns SupportTicket instance)
structured_llm = llm.with_structured_output(SupportTicket, strict=True)
# ticket = structured_llm.invoke("Our SSO login returns 500 errors for all 200 employees!")
# print(type(ticket), ticket.category, ticket.severity)

# Safer production variant: include_raw=True exposes parsing_error & token metadata
safe_llm = llm.with_structured_output(SupportTicket, include_raw=True)
# result = safe_llm.invoke("Our SSO login returns 500 errors for all 200 employees!")
# if result["parsing_error"] is None:
#     print("Parsed:", result["parsed"])
# else:
#     print("Parse failed:", result["parsing_error"])
```

**Expected Output (illustrative — requires `OPENAI_API_KEY`):**
```text
<class '__main__.SupportTicket'> bug 5
Parsed: summary='SSO login returns 500 errors for all employees' category='bug' severity=5 affected_users=200 requires_escalation=True
```

---

### 3. OpenAI SDK Native Structured Outputs (`responses.parse` & `beta.chat.completions.parse`)

```python
from openai import OpenAI
from pydantic import BaseModel, Field


class CalendarEvent(BaseModel):
    title: str = Field(description="Short event name")
    date: str = Field(description="ISO date YYYY-MM-DD if known")
    participants: list[str]


client = OpenAI()

# Option A: Modern OpenAI Responses API (`text_format=`)
resp = client.responses.parse(
    model="gpt-4o-mini",
    input=[
        {"role": "system", "content": "Extract structured calendar event details."},
        {"role": "user", "content": "Alice and Bob meet on 2026-05-14 for the API design review."},
    ],
    text_format=CalendarEvent,
)
event = resp.output_parsed
print("Responses API:", event)

# Option B: Chat Completions Parse API (`response_format=`)
completion = client.beta.chat.completions.parse(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "Extract structured calendar event details."},
        {"role": "user", "content": "Alice and Bob meet on 2026-05-14 for the API design review."},
    ],
    response_format=CalendarEvent,
)
message = completion.choices[0].message
if message.refusal:
    print("Model refused:", message.refusal)
else:
    print("Chat Completions API:", message.parsed)
```

**Expected Output (illustrative — requires `OPENAI_API_KEY`):**
```text
Responses API: title='API design review' date='2026-05-14' participants=['Alice', 'Bob']
Chat Completions API: title='API design review' date='2026-05-14' participants=['Alice', 'Bob']
```

> **Note on parameter names:** It is very easy to mix these up!
> - `client.responses.parse(..., text_format=Schema)` → read **`response.output_parsed`**
> - `client.beta.chat.completions.parse(..., response_format=Schema)` → read **`completion.choices[0].message.parsed`** (after checking **`.refusal`**)

---

### 4. `@tool` Decorator, Schema Inspection & `InjectedToolArg`

LangChain automatically builds the JSON schema from your function **name**, **type hints**, and **docstring**. Mark internal runtime parameters (auth tokens, `user_id`, DB handles) with `Annotated[..., InjectedToolArg]` so the LLM **never sees or fabricates them**.

```python
import json
from typing import Annotated
from langchain_core.tools import InjectedToolArg, tool


@tool
def get_order_status(
    order_id: str,
    user_id: Annotated[str, InjectedToolArg],
) -> str:
    """Look up the shipping status for a customer's order ID (e.g. 'ORD-1042')."""
    fake_db = {
        ("user-7", "ORD-1042"): "Shipped — arriving Tuesday",
        ("user-7", "ORD-2099"): "Processing at warehouse",
    }
    return fake_db.get((user_id, order_id), "Order not found for this account.")


# Inspect tool schema sent to the LLM — notice `user_id` is EXCLUDED!
print("Tool name:", get_order_status.name)
print("LLM schema:", json.dumps(get_order_status.args_schema.model_json_schema(), indent=2))
print("Tool call schema (includes injected):", get_order_status.tool_call_schema.model_json_schema())

# Execute locally with the trusted runtime user_id injected by your backend
print("Result:", get_order_status.invoke({"order_id": "ORD-1042", "user_id": "user-7"}))
```

**Expected Output (deterministic — no API key needed!):**
```text
Tool name: get_order_status
LLM schema: {
  "description": "Look up the shipping status for a customer's order ID (e.g. 'ORD-1042').",
  "properties": {
    "order_id": {
      "title": "Order Id",
      "type": "string"
    }
  },
  "required": [
    "order_id"
  ],
  "title": "get_order_status",
  "type": "object"
}
Tool call schema (includes injected): {'description': "Look up the shipping status for a customer's order ID (e.g. 'ORD-1042').", 'properties': {'order_id': {'title': 'Order Id', 'type': 'string'}, 'user_id': {'title': 'User Id', 'type': 'string'}}, 'required': ['order_id', 'user_id'], 'title': 'get_order_status', 'type': 'object'}
Result: Shipped — arriving Tuesday
```

---

### 5. `model.bind_tools(tools)` & Manual Tool Execution Loop

```python
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


@tool
def convert_temperature(value: float, from_unit: str, to_unit: str) -> float:
    """Convert temperature between 'C' (Celsius) and 'F' (Fahrenheit)."""
    if from_unit == "C" and to_unit == "F":
        return round(value * 9 / 5 + 32, 2)
    if from_unit == "F" and to_unit == "C":
        return round((value - 32) * 5 / 9, 2)
    raise ValueError(f"Unsupported conversion: {from_unit} -> {to_unit}")


tools = [convert_temperature]
tool_map = {t.name: t for t in tools}
llm_with_tools = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)

messages = [HumanMessage(content="What is 25 C in Fahrenheit?")]
response = llm_with_tools.invoke(messages)
print("Tool calls requested:", response.tool_calls)

# Append assistant message + execute each requested tool
messages.append(response)
for call in response.tool_calls:
    result = tool_map[call["name"]].invoke(call["args"])
    messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

# Send tool results back for the final natural-language answer
final = llm_with_tools.invoke(messages)
print("Final answer:", final.content)
```

**Expected Output (illustrative — requires `OPENAI_API_KEY`):**
```text
Tool calls requested: [{'name': 'convert_temperature', 'args': {'value': 25, 'from_unit': 'C', 'to_unit': 'F'}, 'id': 'call_abc123', 'type': 'tool_call'}]
Final answer: 25°C is 77.0°F.
```

---

## Practical Real-World Examples

### 1. Creating a Tool-Calling Agent with `langchain.agents.create_agent` (LangChain v1.0+)

`create_agent` replaces both legacy `AgentExecutor` and `langgraph.prebuilt.create_react_agent` — and runs on LangGraph under the hood (supporting checkpointers, streaming, and structured output).

```python
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


@tool
def search_kb(query: str) -> str:
    """Search the internal engineering knowledge base."""
    if "deploy" in query.lower():
        return "Deployments run via GitHub Actions on merge to main with canary rollout."
    return "No matching KB article found."


@tool
def calculate_sla_minutes(tier: str) -> int:
    """Return critical incident response SLA in minutes for 'standard' or 'enterprise'."""
    return {"standard": 1440, "enterprise": 60}.get(tier.lower(), 1440)


agent = create_agent(
    model=ChatOpenAI(model="gpt-4o-mini", temperature=0),
    tools=[search_kb, calculate_sla_minutes],
    system_prompt=(
        "You are a concise engineering ops assistant. "
        "Always use tools to look up facts rather than guessing."
    ),
)

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "How do we deploy, and what is the enterprise critical SLA?"}
    ]
})
print(result["messages"][-1].content)
```

**Expected Output (illustrative — requires `OPENAI_API_KEY`):**
```text
Deployments run via GitHub Actions on merge to `main` using a canary rollout.
The Enterprise plan critical incident response SLA is 60 minutes (1 hour).
```

---

### 2. Handling Refusals, Validation Errors, and Self-Healing Retries

Even with strict JSON schemas, semantic **Pydantic validators** (`@field_validator`, `@model_validator`) can fail, or models can return a **safety refusal**. This pattern handles both cleanly with bounded retries.

```python
from typing import TypeVar
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


def invoke_structured_with_retries(
    llm,
    prompt: str,
    schema: type[T],
    max_retries: int = 2,
) -> tuple[T | None, str | None]:
    """
    Returns (parsed_model, refusal_or_error_message).
    Feeds Pydantic validation feedback back to the LLM on retry.
    """
    safe_chain = llm.with_structured_output(schema, include_raw=True)
    current_prompt = prompt

    for attempt in range(max_retries + 1):
        out = safe_chain.invoke(current_prompt)
        raw_msg = out["raw"]

        # 1. Check provider-level refusal (never retry blindly on safety refusals!)
        refusal = raw_msg.additional_kwargs.get("refusal") if raw_msg else None
        if refusal:
            return None, f"Refused: {refusal}"

        # 2. Success path
        if out["parsing_error"] is None and out["parsed"] is not None:
            return out["parsed"], None

        # 3. Retry with exact validation feedback
        err = out["parsing_error"]
        if attempt == max_retries:
            return None, f"Failed validation after {max_retries + 1} attempts: {err}"

        current_prompt = (
            f"{prompt}\n\n"
            f"Your previous output failed validation with this error:\n{err}\n"
            "Fix the error and return a valid response strictly matching the schema."
        )

    return None, "Unexpected retry exhaustion"
```

---

## Common Mistakes & Solutions

| Mistake | Why It Breaks / Hurts | Fix |
| :--- | :--- | :--- |
| ❌ Using `PydanticOutputParser` on GPT-4o / Claude / Gemini | Brittle text parsing, extra prompt tokens, higher failure rate | ✅ Use `model.with_structured_output(Schema)` or OpenAI `client.responses.parse(..., text_format=Schema)` |
| ❌ Mixing up `text_format=` vs `response_format=` in OpenAI SDK | Raises `TypeError: unexpected keyword argument` | ✅ `responses.parse(..., text_format=Schema)` vs `beta.chat.completions.parse(..., response_format=Schema)` |
| ❌ Letting the LLM pass `user_id` or `auth_token` as normal tool args | Prompt injection can impersonate another user! | ✅ Mark sensitive runtime args with `Annotated[str, InjectedToolArg]` and inject them server-side |
| ❌ Returning `raw_msg.parsed` without checking `.refusal` | `parsed` is `None` on refusals, triggering downstream `AttributeError` | ✅ Always check `if message.refusal:` (OpenAI) or `parsing_error` (`include_raw=True`) |
| ❌ Calling `model.bind_tools(tools)` and expecting it to execute the Python function | `bind_tools` only returns `.tool_calls` JSON requests — it does NOT run your code | ✅ Run a loop executing `tool_map[call["name"]].invoke(call["args"])` or use `create_agent` / `ToolNode` |
| ❌ Writing `@tool` functions without type hints or docstrings | Generates an empty/vague schema, causing bad LLM tool selection | ✅ Always type-annotate every parameter and write a concise, clear docstring |
| ❌ Using `AgentExecutor` or `create_react_agent` in new code | Deprecated legacy APIs in LangChain v1.0+ | ✅ Use `from langchain.agents import create_agent` |

---

## When to Use Each Method

| Need | Recommended Approach |
| :--- | :--- |
| Extract clean typed objects in a LangChain app | `model.with_structured_output(Schema, include_raw=True)` |
| Extract typed objects directly via OpenAI Responses API | `client.responses.parse(..., text_format=Schema)` → `.output_parsed` |
| Extract typed objects directly via OpenAI Chat Completions | `client.beta.chat.completions.parse(..., response_format=Schema)` → `.parsed` |
| Legacy model without native JSON schema / tool support | `PydanticOutputParser` (fallback only) |
| Custom single-step tool call inspection / middleware | `model.bind_tools(tools)` + inspect `response.tool_calls` |
| Standard autonomous tool-calling agent | `create_agent(model=..., tools=..., system_prompt=...)` from `langchain.agents` |
| Complex multi-node workflow with approvals/retries | Custom `StateGraph` + `ToolNode` (see [langgraph_basics.md](langgraph_basics.md)) |
| Securely passing `user_id`, DB session, or API keys to a tool | `Annotated[T, InjectedToolArg]` |

---

## Practice Exercises

### Easy
1. **Define a Validated Extraction Schema:** Create a Pydantic v2 `InvoiceItem(name: str, qty: int, unit_price: float)` and `Invoice(vendor: str, items: list[InvoiceItem], total: float)` with a `@model_validator` that ensures `total` matches `sum(i.qty * i.unit_price for i in items)` within `0.01`.

<details><summary>Solution</summary>

```python
from pydantic import BaseModel, Field, model_validator


class InvoiceItem(BaseModel):
    name: str
    qty: int = Field(..., ge=1)
    unit_price: float = Field(..., ge=0.0)


class Invoice(BaseModel):
    vendor: str
    items: list[InvoiceItem] = Field(..., min_length=1)
    total: float = Field(..., ge=0.0)

    @model_validator(mode="after")
    def verify_total(self) -> "Invoice":
        expected = round(sum(i.qty * i.unit_price for i in self.items), 2)
        if abs(self.total - expected) > 0.01:
            raise ValueError(f"total {self.total} != computed sum {expected}")
        return self


inv = Invoice(vendor="Acme", items=[InvoiceItem(name="Widget", qty=2, unit_price=9.5)], total=19.0)
print(inv.model_dump())
```
</details>

### Easy
2. **Inspect `@tool` JSON Schema:** Write a `@tool` named `fetch_weather(city: str, units: Literal["celsius", "fahrenheit"] = "celsius") -> str` and print `fetch_weather.args_schema.model_json_schema()` to verify the enum and default appear correctly.

<details><summary>Solution</summary>

```python
import json
from typing import Literal
from langchain_core.tools import tool


@tool
def fetch_weather(city: str, units: Literal["celsius", "fahrenheit"] = "celsius") -> str:
    """Fetch current weather summary for a given city."""
    return f"22° ({units}) and clear in {city}."


print(json.dumps(fetch_weather.args_schema.model_json_schema(), indent=2))
```
</details>

### Medium
3. **Hide Secrets with `InjectedToolArg`:** Create a `@tool` called `create_note(title: str, body: str, workspace_id: Annotated[str, InjectedToolArg]) -> dict` and assert `"workspace_id"` is **not** in `create_note.args_schema.model_json_schema()["properties"]`.

<details><summary>Solution</summary>

```python
from typing import Annotated
from langchain_core.tools import InjectedToolArg, tool


@tool
def create_note(
    title: str,
    body: str,
    workspace_id: Annotated[str, InjectedToolArg],
) -> dict:
    """Create a new note in the user's current workspace."""
    return {"workspace_id": workspace_id, "title": title, "body": body}


llm_props = create_note.args_schema.model_json_schema()["properties"]
assert "workspace_id" not in llm_props
assert {"title", "body"} == set(llm_props.keys())
print(create_note.invoke({"title": "Hi", "body": "Notes", "workspace_id": "ws-123"}))
```
</details>

### Medium
4. **Safe Tool Dispatch Helper:** Write `execute_tool_calls(tool_calls: list[dict], tools: list[BaseTool]) -> list[ToolMessage]` that looks up each tool by name, catches unknown tool names or runtime exceptions, and returns clean `ToolMessage` error strings instead of crashing the agent loop.

<details><summary>Solution</summary>

```python
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool


def execute_tool_calls(tool_calls: list[dict], tools: list[BaseTool]) -> list[ToolMessage]:
    registry = {t.name: t for t in tools}
    messages: list[ToolMessage] = []
    for call in tool_calls:
        name = call["name"]
        call_id = call["id"]
        if name not in registry:
            messages.append(ToolMessage(content=f"Error: unknown tool '{name}'", tool_call_id=call_id))
            continue
        try:
            output = registry[name].invoke(call["args"])
            messages.append(ToolMessage(content=str(output), tool_call_id=call_id))
        except Exception as exc:
            messages.append(ToolMessage(content=f"Tool '{name}' failed: {exc}", tool_call_id=call_id))
    return messages
```
</details>

### Advanced
5. **Test `invoke_structured_with_retries` Offline:** Create a fake runnable whose `.with_structured_output(schema, include_raw=True)` fails validation on attempt 1 and succeeds on attempt 2, verifying that the retry prompt actually contains the previous error message.

<details><summary>Solution</summary>

```python
from langchain_core.messages import AIMessage
from pydantic import BaseModel


class Tag(BaseModel):
    label: str


class FakeStructuredRunnable:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def with_structured_output(self, schema, include_raw: bool = False):
        return self

    def invoke(self, prompt: str) -> dict:
        self.calls.append(prompt)
        if len(self.calls) == 1:
            return {"raw": AIMessage(content="bad"), "parsed": None, "parsing_error": ValueError("missing label")}
        return {"raw": AIMessage(content='{"label":"python"}'), "parsed": Tag(label="python"), "parsing_error": None}


fake = FakeStructuredRunnable()
parsed, err = invoke_structured_with_retries(fake, "Classify this text", Tag, max_retries=2)
assert err is None and parsed == Tag(label="python")
assert "missing label" in fake.calls[1]
print("Passed:", parsed)
```
</details>

### Advanced
6. **Build a Citation-Safe Structured RAG Classifier:** Combine `with_structured_output` with a Pydantic `QueryIntent(intent: Literal["lookup", "calculation", "chitchat"], needs_retrieval: bool, search_query: str | None)` schema and a router function that skips vector search when `needs_retrieval` is `False`.

<details><summary>Solution</summary>

```python
from typing import Literal
from pydantic import BaseModel, Field, model_validator


class QueryIntent(BaseModel):
    intent: Literal["lookup", "calculation", "chitchat"]
    needs_retrieval: bool
    search_query: str | None = Field(default=None, description="Clean search query when needs_retrieval is True")

    @model_validator(mode="after")
    def require_query_for_retrieval(self) -> "QueryIntent":
        if self.needs_retrieval and not (self.search_query and self.search_query.strip()):
            raise ValueError("search_query must be non-empty when needs_retrieval is True")
        return self


def route_with_intent(intent: QueryIntent, retriever):
    if not intent.needs_retrieval:
        return []
    return retriever.invoke(intent.search_query)
```
</details>

---

## Quick Revision Summary

- Define schemas with **Pydantic v2** (`BaseModel`, `Field`, `Literal`, `@field_validator`, `@model_validator`) and clear field descriptions.
- Prefer **`model.with_structured_output(Schema, include_raw=True)`** over deprecated `PydanticOutputParser`.
- In OpenAI SDK: `client.responses.parse(..., text_format=Schema)` → `.output_parsed`, and `client.beta.chat.completions.parse(..., response_format=Schema)` → `.parsed` (check `.refusal`!).
- Build tools with `@tool`, clean type hints, and docstrings; protect internal runtime arguments using `Annotated[T, InjectedToolArg]`.
- Use **`from langchain.agents import create_agent`** for modern tool-calling agents (replaces deprecated `AgentExecutor` and `create_react_agent`).
- Always guard against provider refusals and run bounded validation retries feeding the error message back to the model.

## Related Notes

- [langgraph_basics.md](langgraph_basics.md) — Custom `StateGraph`, `ToolNode`, interrupts, and checkpointers
- [rag_pipeline.md](rag_pipeline.md) — Structured cited answers inside LCEL RAG pipelines
- [retrievers.md](retrievers.md) — Using structured outputs for multi-query expansion
- [vector_databases.md](vector_databases.md) — Backing RAG tools with vector stores
- [llm_api_patterns.md](llm_api_patterns.md) — OpenAI SDK calls, retries, and error handling
- [langchain_basics.md](langchain_basics.md) — `AIMessage`, `ToolMessage`, and LCEL composition
- [embeddings.md](embeddings.md) — Embedding models powering retrieval tools
- [document_loaders.md](document_loaders.md) — Loading documents into RAG tools
- [text_splitters.md](text_splitters.md) — Splitting text before indexing
- [rag_implementation_exercises.md](../09_Practice/rag_implementation_exercises.md) — Practical RAG + tool exercises
- [typing.md](../07_Python_Utilities/typing.md) — `Annotated`, `Literal`, `TypeVar`, and Pydantic typing patterns
