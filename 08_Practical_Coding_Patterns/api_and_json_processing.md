# API and JSON Processing Patterns

Production-ready patterns for calling REST/LLM APIs reliably: connection pooling, cursor/offset pagination, exponential backoff with jitter, HTTP `429` `Retry-After` handling, Pydantic validation of messy payloads, bounded async fan-out, and safe nested JSON extraction.

---

## 1. Important Syntax / Pattern Overview

| Pattern | Core Tool / Idiom | Why It Matters |
| --- | --- | --- |
| Pooled HTTP client | `httpx.Client` / `requests.Session` | Reuses TCP/TLS connections; avoids port exhaustion |
| Pagination (offset / cursor) | Generator yielding items/pages | Streams arbitrarily large endpoints in $O(1)$ RAM |
| Retry + backoff + jitter | `min(cap, base * 2**attempt) * uniform(0.5, 1.0)` | Prevents thundering herd on transient 5xx/network errors |
| Rate-limit handling | HTTP `429` + parse `Retry-After` header | Respects provider quotas (OpenAI, GitHub, Stripe) |
| Schema validation | `pydantic.BaseModel` (`model_validate`) | Fails loud at the API boundary, normalizes messy types |
| Bounded async fan-out | `asyncio.Semaphore` + `asyncio.gather` / `TaskGroup` | High throughput without triggering 429 storms |
| Safe nested JSON lookup | `json_get(payload, path, default)` | Eliminates `KeyError`/`IndexError`/`AttributeError` |

---

## 2. Core Pattern Templates

### 2.1 Reusable Session with Timeouts (`httpx` & `requests`)

```python
import httpx
import requests


def make_httpx_client(base_url: str, api_key: str, timeout_s: float = 15.0) -> httpx.Client:
    """Create a pooled sync httpx client with explicit timeouts and auth header."""
    return httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
        timeout=httpx.Timeout(timeout_s, connect=5.0),
    )


def make_requests_session(api_key: str) -> requests.Session:
    """requests equivalent; always pass timeout=(connect, read) on each request."""
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {api_key}", "Accept": "application/json"})
    return session
```

### 2.2 Pagination Loops (Cursor & Offset)

```python
from collections.abc import Callable, Iterator
from typing import Any


def paginate_cursor(
    fetch_page: Callable[[str | None], dict[str, Any]],
    items_key: str = "data",
    cursor_key: str = "next_cursor",
) -> Iterator[dict[str, Any]]:
    """Stream items across cursor-paginated API endpoints with cycle protection."""
    cursor: str | None = None
    seen_cursors: set[str] = set()

    while True:
        page = fetch_page(cursor)
        yield from page.get(items_key, [])

        next_cursor = page.get(cursor_key)
        if not next_cursor or next_cursor in seen_cursors:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor


def paginate_offset(
    fetch_page: Callable[[int, int], list[dict[str, Any]]],
    page_size: int = 100,
    max_pages: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream items across limit/offset endpoints until a short/empty page."""
    offset = 0
    pages = 0
    while max_pages is None or pages < max_pages:
        batch = fetch_page(offset, page_size)
        if not batch:
            break
        yield from batch
        if len(batch) < page_size:
            break
        offset += len(batch)
        pages += 1
```

### 2.3 Retry with Exponential Backoff, Jitter & `429 Retry-After`

```python
import random
import time
from email.utils import parsedate_to_datetime
import httpx

RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date)."""
    if not header_value:
        return None
    try:
        return max(0.0, float(header_value))
    except ValueError:
        try:
            dt = parsedate_to_datetime(header_value)
            return max(0.0, dt.timestamp() - time.time())
        except (TypeError, ValueError):
            return None


def compute_backoff(attempt: int, base: float = 0.5, cap: float = 30.0) -> float:
    """Full-ish jitter: sleeps in [0.5 * exp, exp] capped at `cap` seconds."""
    exp = min(cap, base * (2 ** attempt))
    return exp * random.uniform(0.5, 1.0)


def request_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    max_retries: int = 4,
    base_delay: float = 0.5,
    **kwargs,
) -> httpx.Response:
    """Send HTTP request, retrying transient errors and honoring 429 Retry-After."""
    for attempt in range(max_retries + 1):
        try:
            resp = client.request(method, url, **kwargs)
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt == max_retries:
                raise
            time.sleep(compute_backoff(attempt, base_delay))
            continue

        if resp.status_code not in RETRYABLE_STATUSES:
            resp.raise_for_status()
            return resp

        if attempt == max_retries:
            resp.raise_for_status()

        retry_after = parse_retry_after(resp.headers.get("Retry-After"))
        delay = retry_after if retry_after is not None else compute_backoff(attempt, base_delay)
        time.sleep(delay)

    raise RuntimeError("Unreachable retry state")
```

### 2.4 Pydantic Validation of Messy API Payloads

```python
from datetime import datetime
from typing import Any
from pydantic import BaseModel, ConfigDict, Field, field_validator


class SearchHit(BaseModel):
    """Validate and normalize inconsistent search/RAG API responses (Pydantic v2)."""
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    doc_id: str = Field(alias="id")
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)
    created_at: datetime | None = None

    @field_validator("doc_id", mode="before")
    @classmethod
    def coerce_id(cls, v: Any) -> str:
        return str(v).strip()

    @field_validator("tags", mode="before")
    @classmethod
    def normalize_tags(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return [t.strip().lower() for t in v.split(",") if t.strip()]
        return [str(t).strip().lower() for t in v]
```

### 2.5 Bounded Async Fan-Out (`asyncio.gather` + `Semaphore`)

```python
import asyncio
from collections.abc import Iterable
from typing import Any
import httpx


async def fetch_all_bounded(
    urls: Iterable[str],
    concurrency: int = 8,
    timeout_s: float = 10.0,
) -> list[tuple[str, dict[str, Any] | Exception]]:
    """Fetch URLs concurrently while capping in-flight requests via Semaphore.

    Python 3.11+ also offers `async with asyncio.TaskGroup() as tg:` for fail-fast groups.
    """
    sem = asyncio.Semaphore(concurrency)

    async def _one(client: httpx.AsyncClient, url: str) -> tuple[str, dict[str, Any] | Exception]:
        async with sem:
            try:
                resp = await client.get(url)
                resp.raise_for_status()
                return url, resp.json()
            except Exception as exc:
                return url, exc

    async with httpx.AsyncClient(timeout=timeout_s) as client:
        return list(await asyncio.gather(*(_one(client, u) for u in urls)))
```

### 2.6 Safe Nested JSON Extraction

```python
from collections.abc import Sequence
from typing import Any


def json_get(payload: Any, path: Sequence[str | int], default: Any = None) -> Any:
    """Safely read nested dicts/lists; handles explicit JSON nulls without crashing."""
    cur = payload
    for key in path:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        elif isinstance(cur, list) and isinstance(key, int) and -len(cur) <= key < len(cur):
            cur = cur[key]
        else:
            return default
    return default if cur is None else cur
```

---

## 3. Examples with Expected Outputs

*(Offline runnable demo simulating pagination, Retry-After parsing, Pydantic normalization, and safe JSON lookup.)*

```python
# 1. Cursor pagination mock
pages = {
    None: {"data": [{"id": 1}, {"id": 2}], "next_cursor": "c2"},
    "c2": {"data": [{"id": 3}], "next_cursor": None},
}
items = list(paginate_cursor(lambda c: pages[c]))
print("paginated:", [x["id"] for x in items])

# 2. Retry-After parsing
print("retry_after numeric:", parse_retry_after("2.5"))
print("retry_after missing:", parse_retry_after(None))

# 3. Pydantic normalization of messy payload
messy = {"id": 42, "score": "0.87", "tags": "RAG, Python , LLM", "unused_junk": True}
hit = SearchHit.model_validate(messy)
print("hit:", hit.model_dump())

# 4. Safe nested JSON extraction (e.g., LLM chat completion response)
resp_json = {"choices": [{"message": {"content": "Hello!"}, "finish_reason": None}]}
print("content:", json_get(resp_json, ("choices", 0, "message", "content")))
print("finish:", json_get(resp_json, ("choices", 0, "finish_reason"), default="unknown"))
print("missing:", json_get(resp_json, ("choices", 2, "message", "content"), default=""))
```

**Expected Output:**
```text
paginated: [1, 2, 3]
retry_after numeric: 2.5
retry_after missing: None
hit: {'doc_id': '42', 'score': 0.87, 'tags': ['rag', 'python', 'llm'], 'created_at': None}
content: Hello!
finish: unknown
missing: 
```

---

## 4. Practical Real-World / Project Use Cases

- **Batch Embedding / LLM Calls:** Use `fetch_all_bounded(concurrency=5)` + `request_with_retry` to embed thousands of RAG chunks quickly without tripping RPM/TPM `429` limits.
- **Syncing External Docs (GitHub / Notion / Jira):** Use `paginate_cursor` + `SearchHit`-style Pydantic models to stream pages cleanly and drop malformed records without breaking ingestion.
- **Unwrapping LLM Tool & JSON Outputs:** LLMs occasionally emit stringified numbers, missing keys, or extra commentary fields; `ConfigDict(extra="ignore")` + `field_validator` keeps downstream pipelines stable.
- **Microservice Resiliency:** Adding `timeout` + exponential backoff with jitter prevents cascading outages when a downstream API briefly blips.

---

## 5. Common Mistakes & Solutions

```python
# ❌ Bad: no timeout! A hung socket freezes your worker forever.
resp = requests.get("https://api.example.com/data")

# ✅ Good: always set connect + read timeout AND check status
resp = session.get("https://api.example.com/data", timeout=(5.0, 15.0))
resp.raise_for_status()
```

```python
# ❌ Bad: retrying non-idempotent errors like 400 Bad Request or 401 Unauthorized
# Wastes quota and hides real client bugs.

# ✅ Good: retry only transient errors (429, 500, 502, 503, 504, timeouts)
if resp.status_code in {429, 500, 502, 503, 504}:
    ...
```

```python
# ❌ Bad: unbounded asyncio.gather on 5,000 URLs (instant 429s + socket exhaustion)
await asyncio.gather(*(client.get(u) for u in five_thousand_urls))

# ✅ Good: gate concurrency with asyncio.Semaphore
sem = asyncio.Semaphore(10)
```

| Mistake | Fix |
| --- | --- |
| `payload.get("a", {}).get("b")` when `"a": None` | Raises `AttributeError`; use `json_get(payload, ("a", "b"))` |
| Deterministic backoff `2 ** attempt` without jitter | All workers retry together; multiply by `random.uniform(0.5, 1.0)` |
| Creating a new `httpx.Client()` inside a loop | Reuse one client/session via `with httpx.Client() as client:` |
| Ignoring `Retry-After` on `429` | Parse header first; fall back to backoff only if absent |

---

## 6. When to Use Which Pattern

| Scenario | Recommended Tool |
| --- | --- |
| Simple sync script / CLI | `requests.Session` or `httpx.Client` |
| High-concurrency I/O (LLM fan-out, scraping) | `httpx.AsyncClient` + `asyncio.Semaphore` |
| Cursor vs offset API | Prefer cursor (safe against concurrent inserts/deletes) |
| Need partial results when 1 task fails | `asyncio.gather` with per-task `try/except` |
| Fail entire batch if any task fails (3.11+) | `asyncio.TaskGroup` |
| Messy third-party / LLM JSON | Pydantic `BaseModel` validation |

---

## 7. Practice Exercises

1. **(Easy) Extract All Error Messages:** Given an API response dict with nested `errors: [{"field": "x", "detail": {"msg": "bad"}}]`, safely extract all `msg` strings ignoring malformed entries.
   <details><summary>Solution</summary>

   ```python
   def extract_error_msgs(payload: dict) -> list[str]:
       msgs: list[str] = []
       for err in json_get(payload, ("errors",), default=[]):
           msg = json_get(err, ("detail", "msg"))
           if isinstance(msg, str) and msg:
               msgs.append(msg)
       return msgs
   ```
   </details>

2. **(Easy) URL Query Builder:** Safely drop `None` query params before calling an API (`{"q": "rag", "cursor": None, "limit": 20}` → `{"q": "rag", "limit": 20}`).
   <details><summary>Solution</summary>

   ```python
   def clean_params(params: dict[str, object]) -> dict[str, object]:
       return {k: v for k, v in params.items() if v is not None}
   ```
   </details>

3. **(Medium) Retry Decorator with Backoff:** Write a reusable `@retry(max_retries=3, exceptions=(TimeoutError,))` decorator using `compute_backoff`.
   <details><summary>Solution</summary>

   ```python
   import functools, time
   from collections.abc import Callable
   from typing import TypeVar

   T = TypeVar("T")

   def retry(max_retries: int = 3, base_delay: float = 0.2, exceptions: tuple[type[Exception], ...] = (Exception,)):
       def decorator(fn: Callable[..., T]) -> Callable[..., T]:
           @functools.wraps(fn)
           def wrapper(*args, **kwargs) -> T:
               for attempt in range(max_retries + 1):
                   try:
                       return fn(*args, **kwargs)
                   except exceptions:
                       if attempt == max_retries:
                           raise
                       time.sleep(compute_backoff(attempt, base=base_delay))
               raise RuntimeError("Unreachable")
           return wrapper
       return decorator
   ```
   </details>

4. **(Medium) Link-Header Pagination Parser:** Parse GitHub-style `Link: <https://api...?page=2>; rel="next"` header to extract the `next` URL.
   <details><summary>Solution</summary>

   ```python
   import re

   NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')

   def get_next_link(link_header: str | None) -> str | None:
       if not link_header:
           return None
       m = NEXT_LINK_RE.search(link_header)
       return m.group(1) if m else None
   ```
   </details>

5. **(Advanced) Async Token-Bucket / Rate-Limited Batcher:** Fetch items concurrently with `Semaphore(5)` AND ensure at least `min_interval` seconds between request starts.
   <details><summary>Solution</summary>

   ```python
   import asyncio, time
   from collections.abc import Awaitable, Callable
   from typing import TypeVar

   T = TypeVar("T")
   R = TypeVar("R")

   async def rate_limited_map(
       items: list[T],
       coro_fn: Callable[[T], Awaitable[R]],
       concurrency: int = 5,
       rps: float = 4.0,
   ) -> list[R]:
       sem = asyncio.Semaphore(concurrency)
       lock = asyncio.Lock()
       min_interval = 1.0 / rps
       last_sent = 0.0

       async def _run(item: T) -> R:
           nonlocal last_sent
           async with sem:
               async with lock:
                   wait = min_interval - (time.monotonic() - last_sent)
                   if wait > 0:
                       await asyncio.sleep(wait)
                   last_sent = time.monotonic()
               return await coro_fn(item)

       return list(await asyncio.gather(*(_run(x) for x in items)))
   ```
   </details>

---

## 8. Quick Revision Summary

- **Always reuse HTTP sessions** and set **explicit timeouts** on every call.
- **Paginate lazily** with generators and guard cursor loops against repeating cursors.
- **Retry only transient failures** (`429`, `5xx`, timeouts) with exponential backoff + jitter + `Retry-After`.
- **Validate at the boundary** using Pydantic v2 (`extra="ignore"` + validators).
- **Bound async fan-out** with `asyncio.Semaphore`.
- **Never chain `.get().get()`** on JSON containing explicit `null` values — use `json_get`.

---

## Related Notes

- [Data Manipulation Patterns](./data_manipulation.md)
- [Dictionary Patterns](./dictionary_patterns.md)
- [File Processing Patterns](./file_processing.md)
- [LLM API Patterns](../06_Generative_AI/llm_api_patterns.md)
- [Structured Outputs & Tools](../06_Generative_AI/structured_outputs_and_tools.md)
- [Exception Handling](../00_Python_Refresher/exception_handling.md)
- [Common Python Mistakes](../10_Quick_Revision/common_python_mistakes.md)
