# LLM API Patterns

> **Topic Introduction**
>
> Calling Large Language Models reliably in production requires more than sending a prompt string. Modern SDKs expose structured **Responses APIs**, streaming event loops, async concurrency, retry/backoff strategies, timeouts, token accounting, and clean provider abstractions so applications stay resilient, fast, and cost-aware.
>
> **Package & Version Compatibility (Modern Stack)**
> - `openai >= 1.66` (supports both the recommended **Responses API** `client.responses.*` and **Chat Completions API** `client.chat.completions.*`)
> - `pydantic >= 2.7`, `tenacity >= 9.0`, `python-dotenv >= 1.0`, `tiktoken >= 0.8`
> - Optional contrast providers: `anthropic >= 0.49`, `google-genai >= 1.0`
> - Install: `pip install openai pydantic tenacity python-dotenv tiktoken`

---

## Current vs Deprecated APIs

| Feature | ❌ Deprecated / Legacy | ✅ Modern Recommended API |
|---|---|---|
| OpenAI client call | `openai.ChatCompletion.create(...)` (v0.x global) | `OpenAI().responses.create(...)` or `OpenAI().chat.completions.create(...)` |
| OpenAI primary text & tool API | Chat Completions for all new projects | **Responses API** (`client.responses.create(...)`) — recommended by OpenAI; Chat Completions remains widely supported |
| OpenAI structured parsing | `client.beta.chat.completions.parse(...)` | `client.responses.parse(..., text_format=MyModel)` (or `client.chat.completions.parse(...)`) |
| Async OpenAI calls | `await openai.ChatCompletion.acreate(...)` | `await AsyncOpenAI().responses.create(...)` |
| Google Gemini SDK | `import google.generativeai as genai` | `from google import genai` (`client = genai.Client()`) |
| Passing API keys | Hardcoding `api_key="sk-..."` in source | `OPENAI_API_KEY` env var via shell / secret manager / `.env` |

---

## Important Syntax

| Task | Modern Syntax | Notes |
|---|---|---|
| Responses API (basic) | `client.responses.create(model="gpt-4.1-mini", instructions="...", input="...")` | Read text from `response.output_text` |
| Responses API (structured) | `client.responses.parse(model="gpt-4.1-mini", input="...", text_format=Schema)` | Read typed Pydantic object from `response.output_parsed` |
| Responses API (streaming) | `with client.responses.stream(model="...", input="...") as stream:` | Filter `event.type == "response.output_text.delta"` |
| Chat Completions (basic) | `client.chat.completions.create(model="gpt-4.1-mini", messages=[...])` | Read text from `response.choices[0].message.content` |
| Chat Completions (stream) | `client.chat.completions.create(..., stream=True)` | Read deltas from `chunk.choices[0].delta.content` |
| Async client | `client = AsyncOpenAI(timeout=30.0, max_retries=3)` | Use `await` inside `async def` |
| Timeouts | `OpenAI(timeout=httpx.Timeout(60.0, connect=5.0))` | Prevents hung workers |
| Env loading | `from dotenv import load_dotenv; load_dotenv()` | Local dev only; never commit `.env` |
| Token counting | `enc = tiktoken.get_encoding("o200k_base"); len(enc.encode(text))` | Pre-call estimate before sending |

---

## Commonly Used Methods & Functions

| SDK / Helper | Key Parameters | Returns | Purpose |
|---|---|---|---|
| `client.responses.create(...)` | `model`, `input`, `instructions`, `temperature`, `max_output_tokens`, `previous_response_id` | `Response` | Recommended unified generation API |
| `client.responses.parse(...)` | `model`, `input`, `text_format=PydanticModel` | `ParsedResponse` | Schema-enforced structured output |
| `client.responses.stream(...)` | `model`, `input`, `instructions` | Context manager | Event-based token streaming |
| `client.chat.completions.create(...)` | `model`, `messages`, `temperature`, `max_completion_tokens`, `stream` | `ChatCompletion` | Multi-provider-familiar messages API |
| `response.usage` (Responses) | `.input_tokens`, `.output_tokens`, `.total_tokens` | `ResponseUsage` | Token accounting for billing/quotas |
| `response.usage` (Chat) | `.prompt_tokens`, `.completion_tokens`, `.total_tokens` | `CompletionUsage` | Token accounting in Chat Completions |
| `tenacity.retry` | `wait=wait_random_exponential(...)`, `stop=stop_after_attempt(4)` | Decorator | Exponential backoff with jitter |
| `asyncio.Semaphore(n)` | `async with sem:` | Context manager | Limits concurrent in-flight API calls |

---

## Syntax Examples with Expected Outputs

> *Note: All API examples require valid provider keys (e.g., `OPENAI_API_KEY`). Outputs are **illustrative**.*

### 1. Environment Variable Setup (`os.environ` & `python-dotenv`)

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # Loads variables from local .env into os.environ (does not overwrite existing)

api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("Missing OPENAI_API_KEY environment variable.")

client = OpenAI(api_key=api_key, timeout=30.0, max_retries=2)
print("OpenAI client initialized successfully.")
```

### 2. Recommended OpenAI **Responses API** vs **Chat Completions API**

```python
from openai import OpenAI
from pydantic import BaseModel

client = OpenAI()

# A) Recommended: Responses API (unstructured text)
resp = client.responses.create(
    model="gpt-4.1-mini",
    instructions="Answer concisely in one sentence.",
    input="What is the difference between a list and a tuple in Python?",
    max_output_tokens=100,
)
print("Responses text:", resp.output_text)
print("Usage:", resp.usage.input_tokens, "in /", resp.usage.output_tokens, "out")

# B) Recommended: Responses API (structured parsing with Pydantic)
class LanguageFact(BaseModel):
    language: str
    is_typed: bool
    summary: str

parsed = client.responses.parse(
    model="gpt-4.1-mini",
    input="Summarize Python's type system in one line.",
    text_format=LanguageFact,
)
fact: LanguageFact = parsed.output_parsed
print("Parsed object:", fact.model_dump())

# C) Widely supported alternative: Chat Completions API
chat = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[
        {"role": "system", "content": "Answer concisely in one sentence."},
        {"role": "user", "content": "What is a Python decorator?"},
    ],
    max_completion_tokens=100,
)
print("Chat text:", chat.choices[0].message.content)
print("Chat usage:", chat.usage.prompt_tokens, "in /", chat.usage.completion_tokens, "out")
```

**Illustrative Output:**
```text
Responses text: A list is mutable while a tuple is immutable.
Usage: 29 in / 11 out
Parsed object: {'language': 'Python', 'is_typed': True, 'summary': 'Python is dynamically and strongly typed with optional static type hints.'}
Chat text: A decorator is a function that wraps another function to extend its behavior without modifying it.
Chat usage: 24 in / 19 out
```

### 3. Streaming Tokens (Both APIs)

```python
from openai import OpenAI

client = OpenAI()

# A) Responses API streaming (recommended)
with client.responses.stream(
    model="gpt-4.1-mini",
    input="Write a 3-word motto for clean code.",
) as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="", flush=True)
    final = stream.get_final_response()
print(f"\n[Tokens: {final.usage.total_tokens}]")

# B) Chat Completions streaming
chat_stream = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[{"role": "user", "content": "Write a 3-word motto for testing."}],
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in chat_stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

**Illustrative Output:**
```text
Simple, readable, tested.
[Tokens: 21]
Verify, trust, ship.
```

### 4. Async Calls with Bounded Concurrency (`AsyncOpenAI`)

```python
import asyncio
from openai import AsyncOpenAI

async def summarize_all(prompts: list[str], concurrency: int = 5) -> list[str]:
    client = AsyncOpenAI(timeout=30.0)
    semaphore = asyncio.Semaphore(concurrency)

    async def call_one(prompt: str) -> str:
        async with semaphore:
            resp = await client.responses.create(
                model="gpt-4.1-mini",
                instructions="Summarize in under 12 words.",
                input=prompt,
            )
            return resp.output_text

    return await asyncio.gather(*(call_one(p) for p in prompts))

# Example invocation
texts = [
    "FastAPI uses Pydantic for automatic request validation and OpenAPI docs.",
    "pytest discovers test functions prefixed with test_ automatically.",
]
summaries = asyncio.run(summarize_all(texts))
for s in summaries:
    print("-", s)
```

**Illustrative Output:**
```text
- FastAPI leverages Pydantic for validation and automatic OpenAPI docs.
- pytest automatically discovers functions whose names start with test_.
```

### 5. Anthropic & Google GenAI Brief Syntax Contrast

| Concept | OpenAI (Responses API) | Anthropic (`anthropic`) | Google (`google-genai`) |
|---|---|---|---|
| Client | `OpenAI()` | `anthropic.Anthropic()` | `genai.Client()` |
| Env Var | `OPENAI_API_KEY` | `ANTHROPIC_API_KEY` | `GEMINI_API_KEY` |
| Call | `client.responses.create(model=..., instructions=..., input=...)` | `client.messages.create(model=..., system=..., max_tokens=..., messages=[...])` | `client.models.generate_content(model=..., contents=...)` |
| Text field | `resp.output_text` | `resp.content[0].text` | `resp.text` |

```python
# Anthropic
import anthropic
ant = anthropic.Anthropic()
msg = ant.messages.create(
    model="claude-sonnet-4-5",
    max_tokens=150,
    system="Be concise.",
    messages=[{"role": "user", "content": "Define idempotency."}],
)
print(msg.content[0].text)

# Google GenAI (new `google-genai` package)
from google import genai
gem = genai.Client()
res = gem.models.generate_content(
    model="gemini-2.5-flash",
    contents="Define idempotency in one sentence.",
)
print(res.text)
```

---

## Practical Real-World Examples

### 1. Resilient Call with Exponential Backoff, Timeouts & Cost Tracking

> *Note: Pricing numbers below are **illustrative** placeholders — always verify current rates on the provider's pricing page.*

```python
import httpx
import tiktoken
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

# Illustrative USD per 1M tokens — check provider docs for live rates
MODEL_PRICES_PER_1M = {
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
}

client = OpenAI(
    timeout=httpx.Timeout(connect=5.0, read=45.0, write=10.0, pool=5.0),
    max_retries=0,  # Disable SDK retries when tenacity owns retry policy
)

def estimate_tokens(text: str, encoding_name: str = "o200k_base") -> int:
    return len(tiktoken.get_encoding(encoding_name).encode(text))

def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    rates = MODEL_PRICES_PER_1M.get(model, {"input": 0.0, "output": 0.0})
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000

@retry(
    retry=retry_if_exception_type(
        (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)
    ),
    wait=wait_random_exponential(multiplier=1, min=1, max=30),
    stop=stop_after_attempt(4),
    reraise=True,
)
def call_llm_with_retry(prompt: str, model: str = "gpt-4.1-mini") -> dict:
    est_in = estimate_tokens(prompt)
    resp = client.responses.create(
        model=model,
        input=prompt,
        max_output_tokens=300,
    )
    in_tok = resp.usage.input_tokens
    out_tok = resp.usage.output_tokens
    return {
        "text": resp.output_text,
        "estimated_input_tokens": est_in,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cost_usd": round(estimate_cost_usd(model, in_tok, out_tok), 6),
    }
```

### 2. Provider-Agnostic Wrapper Pattern (`Protocol`)

Decouples business logic from a specific vendor SDK so switching models or writing unit-test fakes takes one line.

```python
from dataclasses import dataclass
from typing import Protocol
from openai import OpenAI

@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int

class LLMClient(Protocol):
    def generate(self, prompt: str, *, system: str | None = None) -> LLMResult: ...

class OpenAIResponsesClient:
    def __init__(self, model: str = "gpt-4.1-mini", timeout: float = 30.0) -> None:
        self.model = model
        self._client = OpenAI(timeout=timeout)

    def generate(self, prompt: str, *, system: str | None = None) -> LLMResult:
        resp = self._client.responses.create(
            model=self.model,
            instructions=system,
            input=prompt,
        )
        return LLMResult(
            text=resp.output_text,
            model=self.model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )

class FakeLLMClient:
    """Fast deterministic double for unit tests."""
    def generate(self, prompt: str, *, system: str | None = None) -> LLMResult:
        return LLMResult(text=f"[mock] {prompt[:20]}", model="fake", input_tokens=0, output_tokens=0)

def draft_title(article: str, llm: LLMClient) -> str:
    result = llm.generate(article, system="Return a 5-word headline only.")
    return result.text.strip()

print(draft_title("Python 3.13 improves JIT and free-threading.", FakeLLMClient()))
```

**Output:**
```text
[mock] Python 3.13 improves
```

---

## Common Mistakes & Solutions

| Mistake | ❌ Wrong | ✅ Right |
|---|---|---|
| Hardcoding API keys | `client = OpenAI(api_key="sk-proj-...")` | Set `OPENAI_API_KEY` env var and call `OpenAI()` |
| Retrying non-retryable 4xx errors | Retrying `BadRequestError` / `AuthenticationError` | Retry only transient errors (`RateLimitError`, `APITimeoutError`, `APIConnectionError`, `InternalServerError`) |
| Double-retrying loops | SDK `max_retries=2` + `tenacity` `stop_after_attempt(4)` (up to 12 calls!) | Set `max_retries=0` when using `tenacity` |
| Unbounded `asyncio.gather()` | Firing 1,000 concurrent requests at once | Guard with `asyncio.Semaphore(concurrency)` |
| No request timeout | Default or `timeout=None` in web handlers | Always configure explicit `httpx.Timeout(connect=..., read=...)` |
| Wrong usage field name | Reading `resp.usage.prompt_tokens` on Responses API | Responses API uses `input_tokens` / `output_tokens`; Chat uses `prompt_tokens` / `completion_tokens` |
| Parsing JSON with regex | `json.loads(resp.output_text.strip("```"))` | Use `client.responses.parse(..., text_format=PydanticModel)` |

---

## When to Use Each Method

| Scenario | Recommended Pattern | Why |
|---|---|---|
| New OpenAI applications | `client.responses.create()` | OpenAI's primary unified API for text, reasoning, tools, and multi-turn state |
| Strict JSON / typed extraction | `client.responses.parse(..., text_format=Model)` | Guarantees schema adherence and returns a validated Pydantic object |
| Cross-provider code using OpenAI-compatible servers (vLLM, Ollama, Groq) | `client.chat.completions.create()` | Universally implemented across OpenAI-compatible endpoints |
| Interactive chat UI / CLI | Streaming (`responses.stream()` or `stream=True`) | Cuts perceived time-to-first-token (TTFT) dramatically |
| Processing hundreds of documents/prompts | `AsyncOpenAI` + `asyncio.Semaphore` | High throughput without blocking threads or triggering 429 storms |
| Enterprise app needing vendor portability | `Protocol` wrapper (or LangChain `init_chat_model`) | Keeps prompts/workflows decoupled from vendor SDK details |

---

## Practice Exercises

### Easy
1. **Env Guard**: Write a helper `get_required_env(name: str) -> str` that calls `load_dotenv()`, reads the env var, and raises a clear `RuntimeError` if missing or blank.
<details><summary>Solution</summary>

```python
import os
from dotenv import load_dotenv

def get_required_env(name: str) -> str:
    load_dotenv()
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Required environment variable '{name}' is not set.")
    return value
```
</details>

2. **Token Budget Check**: Using `tiktoken`, write `fits_budget(text, max_tokens=2000, encoding="o200k_base") -> bool`.
<details><summary>Solution</summary>

```python
import tiktoken

def fits_budget(text: str, max_tokens: int = 2000, encoding: str = "o200k_base") -> bool:
    enc = tiktoken.get_encoding(encoding)
    return len(enc.encode(text)) <= max_tokens
```
</details>

### Medium
3. **Streaming Collector**: Write a function that streams tokens from `client.responses.stream(...)`, calls a callback `on_token(delta)` for each text chunk, and returns the full concatenated string plus total token count.
<details><summary>Solution</summary>

```python
from collections.abc import Callable
from openai import OpenAI

def stream_text(
    client: OpenAI,
    prompt: str,
    on_token: Callable[[str], None],
    model: str = "gpt-4.1-mini",
) -> tuple[str, int]:
    parts: list[str] = []
    with client.responses.stream(model=model, input=prompt) as stream:
        for event in stream:
            if event.type == "response.output_text.delta":
                parts.append(event.delta)
                on_token(event.delta)
        final = stream.get_final_response()
    return "".join(parts), final.usage.total_tokens
```
</details>

4. **Mockable Wrapper Test**: Implement a `summarize_batch(items, llm)` function accepting the `LLMClient` protocol from this note, then write a simple assertion test using `FakeLLMClient`.
<details><summary>Solution</summary>

```python
def summarize_batch(items: list[str], llm: LLMClient) -> list[str]:
    return [llm.generate(item, system="Summarize briefly.").text for item in items]

fake = FakeLLMClient()
out = summarize_batch(["alpha text", "beta text"], fake)
assert out == ["[mock] alpha text", "[mock] beta text"]
```
</details>

### Advanced
5. **Async Rate-Limited Batch Processor**: Extend `summarize_all` so each item retries up to 3 times on `RateLimitError` / `APITimeoutError` and returns a list of `(prompt, result_or_error)` tuples without letting one failed request crash the entire batch.
<details><summary>Solution</summary>

```python
import asyncio
from openai import APITimeoutError, AsyncOpenAI, RateLimitError

async def process_batch_safe(
    prompts: list[str],
    concurrency: int = 5,
    max_attempts: int = 3,
) -> list[tuple[str, str | Exception]]:
    client = AsyncOpenAI(timeout=30.0, max_retries=0)
    sem = asyncio.Semaphore(concurrency)

    async def worker(prompt: str) -> tuple[str, str | Exception]:
        async with sem:
            for attempt in range(max_attempts):
                try:
                    resp = await client.responses.create(
                        model="gpt-4.1-mini",
                        input=prompt,
                    )
                    return prompt, resp.output_text
                except (RateLimitError, APITimeoutError) as exc:
                    if attempt == max_attempts - 1:
                        return prompt, exc
                    await asyncio.sleep(2 ** attempt)
                except Exception as exc:
                    return prompt, exc
            return prompt, RuntimeError("Exhausted retries")

    return await asyncio.gather(*(worker(p) for p in prompts))
```
</details>

6. **Token Usage Ledger**: Build a small class `UsageLedger` that records every LLM call (`model`, `input_tokens`, `output_tokens`) and exposes `.total_tokens()`, `.total_cost_usd()`, and `.summary_by_model()`.
<details><summary>Solution</summary>

```python
from collections import defaultdict
from dataclasses import dataclass

@dataclass
class UsageRecord:
    model: str
    input_tokens: int
    output_tokens: int

class UsageLedger:
    def __init__(self, prices_per_1m: dict[str, dict[str, float]]) -> None:
        self.prices = prices_per_1m
        self.records: list[UsageRecord] = []

    def record(self, model: str, input_tokens: int, output_tokens: int) -> None:
        self.records.append(UsageRecord(model, input_tokens, output_tokens))

    def total_tokens(self) -> int:
        return sum(r.input_tokens + r.output_tokens for r in self.records)

    def total_cost_usd(self) -> float:
        total = 0.0
        for r in self.records:
            p = self.prices.get(r.model, {"input": 0.0, "output": 0.0})
            total += (r.input_tokens * p["input"] + r.output_tokens * p["output"]) / 1_000_000
        return total

    def summary_by_model(self) -> dict[str, int]:
        totals: dict[str, int] = defaultdict(int)
        for r in self.records:
            totals[r.model] += r.input_tokens + r.output_tokens
        return dict(totals)
```
</details>

---

## Quick Revision Summary

- Prefer OpenAI's **Responses API** (`client.responses.create` / `client.responses.parse`) for new projects; keep `chat.completions.create` for OpenAI-compatible providers.
- Always configure **timeouts** and **exponential backoff with jitter** only on transient errors (avoid double-retrying SDK + `tenacity`).
- Use `AsyncOpenAI` + `asyncio.Semaphore` for parallel workloads.
- Track `input_tokens` / `output_tokens` (Responses API) and estimate prompts with `tiktoken` to control spend.
- Load keys from environment variables (`python-dotenv` locally) — never hardcode secrets.
- Wrap providers behind a minimal `Protocol` for clean testing and easy model swaps.

## Related Notes

- [Embeddings](embeddings.md)
- [LangChain Basics](langchain_basics.md)
- [Structured Outputs & Tools](structured_outputs_and_tools.md)
- [RAG Pipeline](rag_pipeline.md)
- [LangGraph Basics](langgraph_basics.md)
- [RAG Implementation Exercises](../09_Practice/rag_implementation_exercises.md)
