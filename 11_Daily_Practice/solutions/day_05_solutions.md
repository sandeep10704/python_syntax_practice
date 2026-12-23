# Day 05 Solutions — Mixed Python Core Mini-Sprints

Reference solutions for [Day 05](../day_05.md). All snippets are pure Python 3.11+ standard library (also verified on Python 3.10).

---

### Problem 1: Immutable Evaluation Record with Validation

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class EvalResult:
    model: str
    tp: int
    fp: int
    fn: int

    def __post_init__(self) -> None:
        if self.tp < 0 or self.fp < 0 or self.fn < 0:
            raise ValueError("counts must be non-negative")

    @property
    def f1(self) -> float:
        denom = 2 * self.tp + self.fp + self.fn
        return round((2 * self.tp) / denom, 3) if denom else 0.0


records_raw = [
    ("baseline", 8, 2, 2),
    ("empty", 0, 0, 0),
    ("bad", -1, 0, 2),
]

for model, tp, fp, fn in records_raw:
    try:
        res = EvalResult(model, tp, fp, fn)
        print(f"{res.model}: f1={res.f1}")
    except ValueError as exc:
        print(f"{model}: ValueError: {exc}")
```

**Output:**
```text
baseline: f1=0.8
empty: f1=0.0
bad: ValueError: counts must be non-negative
```

**Explanation:** `@dataclass(frozen=True)` prevents post-construction mutation and generates `__hash__`, while `__post_init__` enforces invariants at creation time.

**Takeaway:** Time $O(1)$ per instance. Use `slots=True` alongside `frozen=True` on Python 3.10+ for smaller memory footprint on large record streams.

---

### Problem 2: Token-Budget-Aware Document Chunker

```python
def chunk_by_words(text: str, max_words: int):
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    buf: list[str] = []
    for word in text.split():
        buf.append(word)
        if len(buf) == max_words:
            yield " ".join(buf)
            buf.clear()
    if buf:
        yield " ".join(buf)


doc = "Large language models process text in chunks during retrieval augmented generation"
print(list(chunk_by_words(doc, 4)))
```

**Output:**
```text
['Large language models process', 'text in chunks during', 'retrieval augmented generation']
```

**Explanation:** Buffering up to `max_words` and yielding each joined string produces chunks lazily without storing all chunks simultaneously.

**Takeaway:** Time $O(W)$, Space $O(\text{max\_words})$. Flushing the remainder buffer after the loop ensures no trailing words are dropped.

---

### Problem 3: Extract & Redact PII from LLM Prompt Logs

```python
import re

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
API_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9]{8,}\b")

prompt = "Contact alice.dev@example.com or bob+ml@corp.org with key sk-AbCd1234EfGh."

redacted, n_emails = EMAIL_RE.subn("<EMAIL>", prompt)
redacted, n_keys = API_KEY_RE.subn("<API_KEY>", redacted)

print(f"redacted: {redacted}")
print(f"count: {n_emails + n_keys}")
```

**Output:**
```text
redacted: Contact <EMAIL> or <EMAIL> with key <API_KEY>.
count: 3
```

**Explanation:** Pre-compiling patterns avoids repeated regex compilation overhead, and `subn` returns both the scrubbed text and exact replacement count.

**Takeaway:** Time $O(L)$ per pattern. Word boundaries `\b` stop trailing sentence punctuation from being swallowed into `<API_KEY>`.

---

### Problem 4: Pattern-Matching Router for LLM Tool Calls

```python
events = [
    {"type": "search", "query": "bm25", "top_k": 5},
    {"type": "search", "query": "bad", "top_k": 0},
    {"type": "calc", "op": "mul", "args": [3, 7]},
    {"type": "error", "code": 429},
    {"type": "ping"},
]


def route_event(event: dict) -> str:
    match event:
        case {"type": "search", "query": str(query), "top_k": int(top_k)} if top_k > 0:
            return f"SEARCH:{query}:{top_k}"
        case {"type": "calc", "op": "add", "args": [a, b]}:
            return f"CALC:{a + b}"
        case {"type": "calc", "op": "mul", "args": [a, b]}:
            return f"CALC:{a * b}"
        case {"type": "error", "code": int(code)}:
            return f"ERR:{code}"
        case _:
            return "UNKNOWN"


print([route_event(ev) for ev in events])
```

**Output:**
```text
['SEARCH:bm25:5', 'UNKNOWN', 'CALC:21', 'ERR:429', 'UNKNOWN']
```

**Explanation:** Structural pattern matching validates dict keys, nested list shapes, and value types declaratively in one `match` block; the `if top_k > 0` guard rejects invalid counts cleanly.

**Takeaway:** Mapping patterns match *subsets* of keys—extra fields on the payload are allowed automatically unless explicitly checked.

---

### Problem 5: Retry Decorator with Exponential Backoff

```python
from functools import wraps

sleep_log: list[float] = []
calls = {"n": 0}


def fake_sleep(seconds: float) -> None:
    sleep_log.append(seconds)


def retry(max_attempts: int, base_delay: float, sleep_fn):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except RuntimeError:
                    if attempt == max_attempts:
                        raise
                    sleep_fn(base_delay * (2 ** (attempt - 1)))
        return wrapper
    return decorator


@retry(max_attempts=3, base_delay=0.5, sleep_fn=fake_sleep)
def flaky_call() -> str:
    calls["n"] += 1
    if calls["n"] < 3:
        raise RuntimeError("transient")
    return f"ok_on_{calls['n']}"


result = flaky_call()
print(f"name: {flaky_call.__name__}")
print(f"result: {result}")
print(f"attempts: {calls['n']}")
print(f"sleeps: {sleep_log}")
```

**Output:**
```text
name: flaky_call
result: ok_on_3
attempts: 3
sleeps: [0.5, 1.0]
```

**Explanation:** Injecting `sleep_fn` makes retry backoff trivially unit-testable without real wall-clock delays, and bare `raise` preserves the original traceback on final failure.

**Takeaway:** Parameterized decorators require 3 nested functions: `factory -> decorator -> wrapper`, always decorated with `@wraps(fn)`.

---

### Problem 6: Robust JSONL Ingestion Pipeline

```python
import json

jsonl_text = """
{"id": "a1", "score": 0.9}
   
{bad json
{"id": "a2", "score": true}
{"id": "a3", "score": 1}
["not", "an", "object"]
{"score": 0.5}
"""

valid: list[tuple[str, float]] = []
errors: list[tuple[int, str]] = []

for line_no, raw in enumerate(jsonl_text.splitlines(), start=1):
    line = raw.strip()
    if not line:
        continue
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        errors.append((line_no, "invalid_json"))
        continue

    if (
        isinstance(obj, dict)
        and isinstance(obj.get("id"), str)
        and isinstance(obj.get("score"), (int, float))
        and not isinstance(obj.get("score"), bool)
    ):
        valid.append((obj["id"], float(obj["score"])))
    else:
        errors.append((line_no, "invalid_schema"))

print(f"valid: {valid}")
print(f"errors: {errors}")
```

**Output:**
```text
valid: [('a1', 0.9), ('a3', 1.0)]
errors: [(4, 'invalid_json'), (5, 'invalid_schema'), (7, 'invalid_schema'), (8, 'invalid_schema')]
```

**Explanation:** Narrowing exception handling to `json.JSONDecodeError` isolates syntax errors from schema errors, and rejecting `bool` prevents JSON `true` from passing as `int(1)`.

**Takeaway:** Time $O(L)$, Space $O(N)$. Always track line numbers in dead-letter error lists for fast dataset debugging.

---

### Problem 7: Parse Structured Logfmt Lines into Typed Dicts

```python
import re

PAIR_RE = re.compile(r'(\w+)=(?:"([^"]*)"|(\S+))')
INT_RE = re.compile(r"-?\d+")
FLOAT_RE = re.compile(r"-?\d+\.\d+")

lines = [
    'level=INFO model="gpt-mini" tokens=128 latency=0.45 cached=true',
    'level=ERROR msg="timeout after 30s" tokens=0 retry=false',
]


def coerce_bare(val: str):
    if val == "true":
        return True
    if val == "false":
        return False
    if INT_RE.fullmatch(val):
        return int(val)
    if FLOAT_RE.fullmatch(val):
        return float(val)
    return val


parsed = [
    {
        m.group(1): m.group(2) if m.group(2) is not None else coerce_bare(m.group(3))
        for m in PAIR_RE.finditer(line)
    }
    for line in lines
]
print(parsed)
```

**Output:**
```text
[{'level': 'INFO', 'model': 'gpt-mini', 'tokens': 128, 'latency': 0.45, 'cached': True}, {'level': 'ERROR', 'msg': 'timeout after 30s', 'tokens': 0, 'retry': False}]
```

**Explanation:** Using two mutually exclusive capture groups keeps quoted values as literal strings while routing unquoted values through explicit, safe coercion rules.

**Takeaway:** Time $O(L)$. Never use `eval()` to cast log fields—`fullmatch` regexes are safe and deterministic.

---

### Problem 8: Cached Token-Cost Estimator with Stats

```python
from functools import lru_cache

PRICING = {
    "mini": (0.00015, 0.00060),
    "pro": (0.00300, 0.01500),
}
requests = [
    ("mini", 1000, 500),
    ("pro", 2000, 1000),
    ("mini", 1000, 500),
    ("mini", 500, 200),
    ("pro", 2000, 1000),
]


@lru_cache(maxsize=64)
def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = PRICING[model]
    return (input_tokens / 1000) * in_rate + (output_tokens / 1000) * out_rate


estimate_cost.cache_clear()
total_cost = round(sum(estimate_cost(*req) for req in requests), 5)
info = estimate_cost.cache_info()

print(f"total_cost: {total_cost}")
print(f"hits: {info.hits}")
print(f"misses: {info.misses}")
```

**Output:**
```text
total_cost: 0.04309
hits: 2
misses: 3
```

**Explanation:** `lru_cache` memoizes calls keyed on all hashable positional arguments, exposing hit/miss telemetry through `.cache_info()`.

**Takeaway:** Cache lookup is $O(1)$ average. Always bound `maxsize` in long-running services to avoid unbounded memory growth.

---

### Problem 9: Composable Generator Pipeline with Context Manager

```python
from contextlib import contextmanager

raw_lines = ["id,score", "r1,0.4", "r2,bad", "r3,0.8", "r4,0.65", "r5,0.92"]
threshold = 0.6
factor = 100.0


def parse_scores(lines):
    for line in lines:
        parts = line.split(",")
        if len(parts) != 2:
            continue
        try:
            yield float(parts[1])
        except ValueError:
            continue


def filter_above(scores, min_val: float):
    for s in scores:
        if s >= min_val:
            yield s


def scale_scores(scores, scale: float):
    for s in scores:
        yield round(s * scale, 2)


@contextmanager
def stage_tracker(stats: dict):
    stats["count"] = 0
    try:
        yield stats
    except Exception:
        stats["status"] = "error"
        raise
    else:
        stats["status"] = "ok"


stats: dict = {}
results = []
with stage_tracker(stats):
    pipeline = scale_scores(filter_above(parse_scores(raw_lines), threshold), factor)
    for val in pipeline:
        results.append(val)
        stats["count"] += 1

print(f"results: {results}")
print(f"stats: {stats}")
```

**Output:**
```text
results: [80.0, 65.0, 92.0]
stats: {'count': 3, 'status': 'ok'}
```

**Explanation:** Chained generators process one item end-to-end at a time ($O(1)$ streaming memory), while the `contextmanager` guarantees `stats["status"]` reflects whether iteration succeeded or raised.

**Takeaway:** Note Python dicts print keys in insertion order (`'count'` was set before `'status'`). Use `else:` inside `@contextmanager` to mark success only when no exception escaped.

---

### Problem 10: Prompt-Routing Filter Rule AST Evaluator

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Eq:
    field: str
    value: object


@dataclass(frozen=True)
class Gt:
    field: str
    value: float


@dataclass(frozen=True)
class And:
    left: object
    right: object


@dataclass(frozen=True)
class Or:
    left: object
    right: object


@dataclass(frozen=True)
class Not:
    expr: object


def eval_rule(rule, ctx: dict) -> bool:
    match rule:
        case Eq(field, value):
            return ctx.get(field) == value
        case Gt(field, threshold):
            actual = ctx.get(field)
            return isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual > threshold
        case And(left, right):
            return eval_rule(left, ctx) and eval_rule(right, ctx)
        case Or(left, right):
            return eval_rule(left, ctx) or eval_rule(right, ctx)
        case Not(expr):
            return not eval_rule(expr, ctx)
        case _:
            raise TypeError(f"Unsupported rule node: {type(rule).__name__}")


rule = Or(And(Eq("tier", "pro"), Gt("tokens", 500)), Not(Eq("cached", True)))
contexts = [
    {"id": "c1", "tier": "pro", "tokens": 800, "cached": True},
    {"id": "c2", "tier": "free", "tokens": 1000, "cached": True},
    {"id": "c3", "tier": "free", "tokens": 100, "cached": False},
]

print([(c["id"], eval_rule(rule, c)) for c in contexts])
```

**Output:**
```text
[('c1', True), ('c2', False), ('c3', True)]
```

**Explanation:** Frozen dataclasses + recursive `match`/`case` implement a tiny, safe domain-specific expression evaluator with zero `eval()` risk and explicit handling for unknown nodes.

**Takeaway:** Time $O(|AST|)$ per record. This pattern is widely used in feature flags, guardrails, and metadata pre-filtering in RAG systems.
