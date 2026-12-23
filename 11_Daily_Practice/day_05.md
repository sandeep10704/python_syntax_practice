# Day 05 — Mixed Python Core Mini-Sprints

Focus: dataclasses, generators, decorators, regex/JSONL ingestion, exception handling, memoization, context managers, and structural pattern matching (`match`/`case`).

> **Rules for Active Recall**
> - Attempt all **10 problems** before opening the solutions.
> - Write each answer in a scratch file or REPL using the **Input** block as-is.
> - Target **Python 3.11+** standard library only (avoid Python 3.12+ features; note examples also run cleanly on Python 3.10).
> - Distribution: **4 Easy · 4 Medium · 2 Advanced**

**Related Notes:** [OOP & Dataclasses](../00_Python_Refresher/oop.md) · [Iterators, Generators & Decorators](../00_Python_Refresher/iterators_generators_decorators.md) · [Exception Handling](../00_Python_Refresher/exception_handling.md) · [Regex](../07_Python_Utilities/regex.md) · [JSON & CSV](../07_Python_Utilities/json_and_csv.md)

---

### Problem 1: Immutable Evaluation Record with Validation
**Difficulty:** Easy | **Topic:** `@dataclass(frozen=True)`

#### Problem Statement
Define a frozen dataclass `EvalResult(model: str, tp: int, fp: int, fn: int)` that validates non-negative counts in `__post_init__` (raising `ValueError` if any count is `< 0`) and exposes an `f1` property rounded to 3 decimal places (`0.0` if `2 * tp + fp + fn == 0`).

#### Input
```python
records_raw = [
    ("baseline", 8, 2, 2),
    ("empty", 0, 0, 0),
    ("bad", -1, 0, 2),
]
```

#### Expected Output
```text
baseline: f1=0.8
empty: f1=0.0
bad: ValueError: counts must be non-negative
```

#### Constraints
- Use `@dataclass(frozen=True)` so instances are immutable and hashable.
- Guard zero-denominator cases cleanly.
- Pure stdlib `dataclasses`.

<details><summary>Hint</summary>
Check <code>if self.tp &lt; 0 or self.fp &lt; 0 or self.fn &lt; 0: raise ValueError("counts must be non-negative")</code> inside <code>__post_init__</code>. Formula: <code>(2 * tp) / (2 * tp + fp + fn)</code>.
</details>

---

### Problem 2: Token-Budget-Aware Document Chunker
**Difficulty:** Easy | **Topic:** Generator

#### Problem Statement
Write a lazy generator `chunk_by_words(text, max_words)` that groups whitespace-separated words into string chunks where each chunk holds at most `max_words` words. Yield no chunks for empty/whitespace-only text.

#### Input
```python
doc = "Large language models process text in chunks during retrieval augmented generation"
max_words = 4
```

#### Expected Output
```text
['Large language models process', 'text in chunks during', 'retrieval augmented generation']
```

#### Constraints
- Implement as a generator function using `yield` (not returning a pre-built list).
- Raise `ValueError` if `max_words < 1`.
- $O(W)$ time, $O(\text{max\_words})$ memory per yielded chunk.

<details><summary>Hint</summary>
Iterate over <code>words = text.split()</code> with a small buffer list; whenever <code>len(buf) == max_words</code>, <code>yield " ".join(buf)</code> and clear <code>buf</code>. After the loop, yield any remaining words if <code>buf</code> is non-empty.
</details>

---

### Problem 3: Extract & Redact PII from LLM Prompt Logs
**Difficulty:** Easy | **Topic:** Regex (`re`)

#### Problem Statement
Before storing user prompts for fine-tuning, redact:
- Email addresses → `<EMAIL>`
- API keys matching `sk-` followed by 8 or more alphanumeric characters → `<API_KEY>`

Return both the redacted string and the total count of redactions performed.

#### Input
```python
prompt = "Contact alice.dev@example.com or bob+ml@corp.org with key sk-AbCd1234EfGh."
```

#### Expected Output
```text
redacted: Contact <EMAIL> or <EMAIL> with key <API_KEY>.
count: 3
```

#### Constraints
- Use `re.subn` (returns `(new_string, replacement_count)`).
- Compile reusable patterns once with `re.compile`.
- Do not over-match the trailing period `.` at the end of the API key or email.

<details><summary>Hint</summary>
Use <code>r"\bsk-[A-Za-z0-9]{8,}\b"</code> for API keys and <code>r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"</code> for emails. Sum the counts returned by each <code>pattern.subn(...)</code> call.
</details>

---

### Problem 4: Pattern-Matching Router for LLM Tool Calls
**Difficulty:** Easy | **Topic:** Structural Pattern Matching (`match`/`case`)

#### Problem Statement
Write `route_event(event)` using Python 3.10+ `match`/`case` to dispatch heterogeneous tool-call dicts:
- `{"type": "search", "query": str, "top_k": int}` (with `top_k > 0`) → `f"SEARCH:{query}:{top_k}"`
- `{"type": "calc", "op": "add" | "mul", "args": [a, b]}` → sum or product string (e.g., `"CALC:9"`)
- `{"type": "error", "code": int}` → `f"ERR:{code}"`
- Anything else → `"UNKNOWN"`

#### Input
```python
events = [
    {"type": "search", "query": "bm25", "top_k": 5},
    {"type": "search", "query": "bad", "top_k": 0},
    {"type": "calc", "op": "mul", "args": [3, 7]},
    {"type": "error", "code": 429},
    {"type": "ping"},
]
```

#### Expected Output
```text
['SEARCH:bm25:5', 'UNKNOWN', 'CALC:21', 'ERR:429', 'UNKNOWN']
```

#### Constraints
- Must use `match`/`case` with mapping patterns, sequence patterns, type capture (`str()`/`int()`), and a guard (`if top_k > 0`).
- Do not use `if/elif` chains checking `event.get("type")`.

<details><summary>Hint</summary>
In <code>case {"type": "search", "query": str(q), "top_k": int(k)} if k &gt; 0:</code>, Python binds <code>q</code> and <code>k</code> only when types match and the guard passes. Add a final wildcard <code>case _: return "UNKNOWN"</code>.
</details>

---

### Problem 5: Retry Decorator with Exponential Backoff
**Difficulty:** Medium | **Topic:** Decorators & `functools.wraps`

#### Problem Statement
Write a parameterized decorator `retry(max_attempts, base_delay, sleep_fn)` that retries a function on `RuntimeError` up to `max_attempts` total calls. Between failed attempts, call `sleep_fn(delay)` where `delay = base_delay * (2 ** (attempt - 1))` (no sleep after the final failed attempt). Preserve the wrapped function's `__name__` with `functools.wraps`.

#### Input
```python
sleep_log: list[float] = []
calls = {"n": 0}


def fake_sleep(seconds: float) -> None:
    sleep_log.append(seconds)


# Decorate a flaky function that fails twice and succeeds on attempt 3
# with max_attempts=3, base_delay=0.5, sleep_fn=fake_sleep
```

#### Expected Output
```text
name: flaky_call
result: ok_on_3
attempts: 3
sleeps: [0.5, 1.0]
```

#### Constraints
- Must preserve `__name__` and `__doc__` using `@functools.wraps(fn)`.
- Must re-raise the last `RuntimeError` if all attempts fail (do not swallow it).
- Do NOT call `time.sleep` — use the injected `sleep_fn` so execution is instant and deterministic.

<details><summary>Hint</summary>
Loop <code>for attempt in range(1, max_attempts + 1):</code>. Catch <code>RuntimeError</code>; if <code>attempt == max_attempts: raise</code>; otherwise call <code>sleep_fn(base_delay * (2 ** (attempt - 1)))</code>.
</details>

---

### Problem 6: Robust JSONL Ingestion Pipeline
**Difficulty:** Medium | **Topic:** `json` & Exception Handling

#### Problem Statement
Parse a multiline JSONL payload line by line (1-indexed line numbers). Skip blank/whitespace lines. Each valid line must decode to a JSON object (`dict`) containing `"id"` (string) and `"score"` (`int` or `float`, **not** `bool`). Collect valid `(id, float(score))` tuples and record malformed lines as `(line_no, reason)` using `reason` values `"invalid_json"` or `"invalid_schema"`.

#### Input
```python
jsonl_text = """
{"id": "a1", "score": 0.9}
   
{bad json
{"id": "a2", "score": true}
{"id": "a3", "score": 1}
["not", "an", "object"]
{"score": 0.5}
"""
```

#### Expected Output
```text
valid: [('a1', 0.9), ('a3', 1.0)]
errors: [(4, 'invalid_json'), (5, 'invalid_schema'), (7, 'invalid_schema'), (8, 'invalid_schema')]
```

#### Constraints
- Catch `json.JSONDecodeError` specifically (never bare `except:`).
- Remember `isinstance(True, int)` is `True` — reject booleans explicitly.
- Pure stdlib `json`.

<details><summary>Hint</summary>
Use <code>enumerate(jsonl_text.splitlines(), start=1)</code>. Check <code>isinstance(obj, dict)</code>, <code>isinstance(obj.get("id"), str)</code>, and <code>isinstance(score, (int, float)) and not isinstance(score, bool)</code>.
</details>

---

### Problem 7: Parse Structured Logfmt Lines into Typed Dicts
**Difficulty:** Medium | **Topic:** Regex Parsing & Type Coercion

#### Problem Statement
Parse structured `key=value` log lines (where values may be unquoted tokens or double-quoted strings containing spaces) into dictionaries. Convert unquoted values as follows: `"true"`/`"false"` → `bool`, integer literals → `int`, decimal literals → `float`, and everything else (including quoted values) → `str`.

#### Input
```python
lines = [
    'level=INFO model="gpt-mini" tokens=128 latency=0.45 cached=true',
    'level=ERROR msg="timeout after 30s" tokens=0 retry=false',
]
```

#### Expected Output
```text
[{'level': 'INFO', 'model': 'gpt-mini', 'tokens': 128, 'latency': 0.45, 'cached': True}, {'level': 'ERROR', 'msg': 'timeout after 30s', 'tokens': 0, 'retry': False}]
```

#### Constraints
- Use a single compiled regex with `finditer` to extract `(key, quoted_val, bare_val)` pairs.
- Do not coerce quoted strings (e.g., `"128"` stays `str`).
- Do not use `eval` or `ast.literal_eval` on raw log lines.

<details><summary>Hint</summary>
Pattern: <code>re.compile(r'(\w+)=(?:"([^"]*)"|(\S+))')</code>. For bare values, check <code>"true"</code>/<code>"false"</code> first, then <code>re.fullmatch(r"-?\d+", v)</code> for <code>int</code>, then <code>re.fullmatch(r"-?\d+\.\d+", v)</code> for <code>float</code>.
</details>

---

### Problem 8: Cached Token-Cost Estimator with Stats
**Difficulty:** Medium | **Topic:** `functools.lru_cache`

#### Problem Statement
Build a memoized estimator `estimate_cost(model, input_tokens, output_tokens)` decorated with `@lru_cache(maxsize=64)` using a pricing table (`per 1K tokens`, rounded to 5 decimal places). Raise `KeyError` for unknown models. Process a batch of requests (with duplicates) and report the total cost plus `hits` and `misses` from `estimate_cost.cache_info()`.

#### Input
```python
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
```

#### Expected Output
```text
total_cost: 0.04309
hits: 2
misses: 3
```

#### Constraints
- Use `functools.lru_cache(maxsize=64)`.
- Call `estimate_cost.cache_clear()` before running the batch so repeated test runs stay deterministic.
- Round final `total_cost` to 5 decimal places.

<details><summary>Hint</summary>
Compute <code>(in_tok / 1000) * in_rate + (out_tok / 1000) * out_rate</code> inside the cached function (keep arguments hashable: <code>str, int, int</code>). Read <code>info = estimate_cost.cache_info()</code> for <code>info.hits</code> and <code>info.misses</code>.
</details>

---

### Problem 9: Composable Generator Pipeline with Context Manager
**Difficulty:** Advanced | **Topic:** Generators + `contextmanager`

#### Problem Statement
Build a streaming evaluation pipeline using 3 chained generator stages and a `@contextmanager` scope `stage_tracker(stats)` that counts how many items pass through the final stage and records `"ok"` / `"error"` status even if an exception occurs:
1. `parse_scores(lines)` — yields `float` values from CSV-like `"id,score"` strings, skipping headers or malformed scores.
2. `filter_above(scores, threshold)` — yields only scores `>= threshold`.
3. `scale_scores(scores, factor)` — yields `round(s * factor, 2)`.

Run the pipeline inside `with stage_tracker(stats):` and print the final outputs and `stats` dict.

#### Input
```python
raw_lines = ["id,score", "r1,0.4", "r2,bad", "r3,0.8", "r4,0.65", "r5,0.92"]
threshold = 0.6
factor = 100.0
```

#### Expected Output
```text
results: [80.0, 65.0, 92.0]
stats: {'count': 3, 'status': 'ok'}
```

#### Constraints
- Each pipeline stage must be a lazy generator (`yield`), NOT building intermediate lists.
- Use `contextlib.contextmanager` with `try / except / finally` (or `else`) so `status` is always populated accurately.
- Pure stdlib.

<details><summary>Hint</summary>
Pass the generator object from stage to stage inside <code>with stage_tracker(stats) as track:</code>; advance and count items using a helper callback or updating <code>stats["count"] += 1</code> as each item is consumed.
</details>

---

### Problem 10: Prompt-Routing Filter Rule AST Evaluator
**Difficulty:** Advanced | **Topic:** Frozen `dataclass` AST + `match`/`case`

#### Problem Statement
Model boolean prompt-routing filter rules as immutable dataclasses:
- `Eq(field, value)` — `ctx.get(field) == value`
- `Gt(field, value)` — `ctx.get(field, 0) > value` (and numeric, not `bool`)
- `And(left, right)` — logical AND
- `Or(left, right)` — logical OR
- `Not(expr)` — logical NOT

Write a recursive `eval_rule(rule, ctx)` using `match`/`case` over those dataclasses, and evaluate a sample rule against 3 request contexts.

#### Input
```python
# Rule: (tier == "pro" AND tokens > 500) OR (NOT cached)
contexts = [
    {"id": "c1", "tier": "pro", "tokens": 800, "cached": True},
    {"id": "c2", "tier": "free", "tokens": 1000, "cached": True},
    {"id": "c3", "tier": "free", "tokens": 100, "cached": False},
]
```

#### Expected Output
```text
[('c1', True), ('c2', False), ('c3', True)]
```

#### Constraints
- Define all 5 AST nodes with `@dataclass(frozen=True)`.
- Dispatch strictly with `match rule:` class patterns (no `isinstance` chains).
- Raise `TypeError` in the wildcard `case _:` branch for unknown node types.

<details><summary>Hint</summary>
Python class patterns match dataclass positional fields automatically in declaration order: <code>case And(left, right): return eval_rule(left, ctx) and eval_rule(right, ctx)</code>. Guard <code>Gt</code> against booleans and missing fields.
</details>

---

[Check Solutions](./solutions/day_05_solutions.md)
