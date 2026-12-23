# Python Syntax & Core Language Exercises

A hands-on practice worksheet covering modern Python syntax, data modeling, functional patterns, error handling, and idiomatic control flow. Work through each problem in order—or jump directly to weak spots—before expanding the reference solution.

> **How to use this worksheet**
> 1. Copy the **Shared Fixture** below into a scratch script or notebook (`practice_syntax.py`).
> 2. Solve each problem without looking at the solution first. Run assertions or print outputs to verify your results.
> 3. Expand `<details>` in the **Solutions** section to compare your approach, complexity, and idioms.
>
> **Version note:** All solutions target **Python 3.11+** (using `match/case`, `ExceptionGroup` / `except*`, walrus operator `:=`, `typing.Protocol`, and modern `list[...]` / `dict[...]` / `X | Y` type annotations).

---

## Shared Fixture

```python
from __future__ import annotations

RAW_LOGS: list[str] = [
    "2026-03-01T09:00:01Z | INFO  | auth    | user=u101 action=login latency_ms=18",
    "2026-03-01T09:00:04Z | WARN  | billing | user=u204 action=retry latency_ms=340",
    "2026-03-01T09:00:07Z | ERROR | billing | user=u204 action=charge latency_ms=910 code=502",
    "2026-03-01T09:00:09Z | INFO  | search  | user=u101 action=query latency_ms=42",
    "2026-03-01T09:00:12Z | ERROR | auth    | user=u309 action=login latency_ms=120 code=401",
    "2026-03-01T09:00:15Z | INFO  | search  | user=u204 action=query latency_ms=38",
    "2026-03-01T09:00:19Z | DEBUG | search  | user=u101 action=cache latency_ms=3",
    "MALFORMED LINE WITHOUT DELIMITERS",
]

EVENTS: list[dict[str, object]] = [
    {"type": "http", "method": "GET", "path": "/health", "status": 200},
    {"type": "http", "method": "POST", "path": "/orders", "status": 201},
    {"type": "http", "method": "POST", "path": "/orders", "status": 503},
    {"type": "metric", "name": "cpu_pct", "value": 92.5},
    {"type": "metric", "name": "cpu_pct", "value": 41.0},
    {"type": "shutdown", "graceful": True},
    {"type": "unknown", "payload": 123},
]

NUMBERS: list[int] = [10, 20, 30, 40, 50, 60, 70, 80, 90]
```

---

## Easy

### Problem 1: Comprehensions for Log Filtering & Indexing
- **Goal:** Parse valid `RAW_LOGS` entries using list, set, and dict comprehensions to extract slow/error summaries without explicit `for` loops.
- **Input:** `RAW_LOGS` (skip any line without `" | "`).
- **Expected Output:**
  - `services`: sorted unique set/list of service names (`["auth", "billing", "search"]`).
  - `slow_pairs`: list of `(service, latency_ms)` tuples where `latency_ms >= 100`: `[("billing", 340), ("billing", 910), ("auth", 120)]`.
  - `error_codes`: dict mapping `user` to `code` for `ERROR` lines: `{"u204": 502, "u309": 401}`.
- **Hints:** Use a helper comprehension to split fields first, and remember dict comprehensions overwrite duplicate keys while set comprehensions deduplicate.

### Problem 2: Slicing, Striding, & Chunking
- **Goal:** Implement `slice_summary(seq: list[int], k: int) -> dict[str, list[int] | list[list[int]]]` using pure Python slicing (no imports).
- **Input:** `NUMBERS = [10, 20, 30, 40, 50, 60, 70, 80, 90]`, `k = 3`.
- **Expected Output:**
  - `"even_indices"`: `[10, 30, 50, 70, 90]`
  - `"reversed_middle"`: `[80, 70, 60, 50, 40, 30, 20]` (exclude first & last, reversed)
  - `"chunks"`: `[[10, 20, 30], [40, 50, 60], [70, 80, 90]]`
  - `"rotated_left_by_k"`: `[40, 50, 60, 70, 80, 90, 10, 20, 30]` (handle `k > len(seq)` via `%`)
- **Hints:** Slicing accepts negative indices and steps (`seq[a:b:s]`); watch out for `seq[-2:0:-1]` vs `seq[1:-1][::-1]`.

### Problem 3: Walrus Operator (`:=`) in Parsing & Filtering
- **Goal:** Use assignment expressions (`:=`) in both a list comprehension and a `while` loop to avoid redundant parsing/function calls.
- **Input:**
  1. `RAW_LOGS` (extract `(level, latency_ms)` only for valid lines where `latency_ms > 50`).
  2. A stateful reader function `pop_chunk(buf, size)` consumed inside a `while (chunk := ...):` loop.
- **Expected Output:**
  - `high_latency`: `[("WARN", 340), ("ERROR", 910), ("ERROR", 120)]` (each line parsed once).
  - `chunks`: `["abc", "def", "gh"]` when reading `"abcdefgh"` with `size = 3`.
- **Hints:** Wrap walrus assignments in parentheses when used inside boolean expressions (`if (m := ...) is not None:`).

### Problem 4: Structural Pattern Matching (`match/case`) for Event Routing
- **Goal:** Write `route_event(event: dict[str, object]) -> str` using `match/case` with dict patterns, literal matches, variable binding, and guard clauses (`if`).
- **Input:** Each dictionary in `EVENTS`.
- **Expected Output:**
  - `{"type": "http", "method": "GET", "path": "/health", "status": 200}` → `"OK: GET /health"`
  - `{"type": "http", "method": "POST", "path": "/orders", "status": 201}` → `"OK: POST /orders"`
  - `{"type": "http", "method": "POST", "path": "/orders", "status": 503}` → `"SERVER_ERROR(503): POST /orders"`
  - `{"type": "metric", "name": "cpu_pct", "value": 92.5}` → `"ALERT: cpu_pct=92.5"` (when `value >= 85`)
  - `{"type": "metric", "name": "cpu_pct", "value": 41.0}` → `"METRIC: cpu_pct=41.0"`
  - `{"type": "shutdown", "graceful": True}` → `"GRACEFUL_SHUTDOWN"`
  - `{"type": "unknown", "payload": 123}` → `"UNHANDLED: unknown"`
- **Hints:** Order more specific patterns (with guards like `if status >= 500`) above general fallback patterns of the same shape.

---

## Medium

### Problem 5: Parameterized Retry Decorator
- **Goal:** Write a decorator factory `@retry(max_attempts=3, exceptions=(RuntimeError,), base_delay=0.05)` that retries failing calls with exponential backoff and preserves the wrapped function's `__name__`, `__doc__`, and signature metadata.
- **Input:** A flaky function that fails twice with `RuntimeError("transient")` and returns `"ok"` on the 3rd attempt; also test a function raising `ValueError` (must **not** be retried).
- **Expected Output:**
  - Flaky function returns `"ok"` after 3 calls with delays `0.05s`, `0.10s`.
  - `ValueError` propagates immediately on attempt 1.
  - `flaky.__name__` remains `"flaky"` and `flaky.__doc__` is preserved.
- **Hints:** Use three nested functions (`retry` → `decorator` → `wrapper`), apply `@functools.wraps(fn)`, and accept an injectable `sleep` function for fast tests.

### Problem 6: Lazy Generator Pipeline (`yield` / `yield from`)
- **Goal:** Build a zero-materialization streaming pipeline of three generators: `iter_valid_lines(lines)`, `parse_records(lines)`, and `filter_level(records, level)`. Add a `flatten_batches(batches)` generator using `yield from`.
- **Input:** `RAW_LOGS` (possibly millions of lines in production) and `level="ERROR"`.
- **Expected Output:**
  - Consuming `list(filter_level(parse_records(iter_valid_lines(RAW_LOGS)), "ERROR"))` yields two dicts: `billing` (910 ms, code 502) and `auth` (120 ms, code 401).
  - None of the stages materialize an intermediate list.
  - `list(flatten_batches([[1, 2], (3,), [4, 5]]))` → `[1, 2, 3, 4, 5]`.
- **Hints:** A generator yields one item at a time; `yield from sub_iter` delegates iteration cleanly without an inner loop.

### Problem 7: Dataclasses with Validation, Immutability, & Custom Ordering
- **Goal:** Define a frozen, ordered `@dataclass(frozen=True, slots=True, order=True)` `LogRecord` representing a parsed log line, plus a `from_raw(cls, line: str)` classmethod factory and validation in `__post_init__`.
- **Input:** Valid and invalid lines (e.g., negative `latency_ms` or empty `service`).
- **Expected Output:**
  - Sorting records orders by `(timestamp, latency_ms)` (or `sort_index` field using `field(init=False, repr=False)`).
  - Attempting `record.latency_ms = 5` raises `FrozenInstanceError`.
  - Negative `latency_ms` raises `ValueError`.
  - Mutable defaults (e.g., `tags: tuple[str, ...] = ()`) stay safe across instances.
- **Hints:** With `frozen=True`, set derived attributes inside `__post_init__` via `object.__setattr__(self, "field", value)`.

### Problem 8: Context Managers (Class-Based & `@contextmanager`)
- **Goal:** Implement:
  1. A class-based context manager `Timer(label)` recording elapsed wall-clock seconds via `time.perf_counter()` (even if the block raises).
  2. A `@contextmanager` helper `atomic_dict_update(target: dict)` that snapshots `target` and rolls back all changes if an exception escapes the `with` block.
- **Input:** A `state = {"balance": 100}` dict mutated inside a `with atomic_dict_update(state):` block that raises `RuntimeError`.
- **Expected Output:**
  - After the caught `RuntimeError`, `state == {"balance": 100}` (rolled back).
  - If no exception occurs, mutations persist.
  - `timer.elapsed` is a non-negative `float`.
- **Hints:** In `@contextmanager`, wrap `yield` in `try ... except: ... raise` and remember to re-raise so you do not swallow errors.

---

## Advanced

### Problem 9: Exception Groups (`except*`) & Exception Chaining
- **Goal:** Write `validate_records(raw_lines: list[str]) -> list[dict[str, object]]` that collects *every* validation error across the batch (malformed syntax, invalid latency, unknown level) and raises a single `ExceptionGroup` (Python 3.11+) when any line fails. Then handle numeric errors and format errors separately using `except*`.
- **Input:** `["2026-03-01T09:00:00Z | INFO | api | latency_ms=abc", "BAD", "2026-03-01T09:00:01Z | BOGUS | api | latency_ms=10"]`.
- **Expected Output:**
  - One `ExceptionGroup("Validation failed", [...])` containing 3 chained exceptions (preserving original causes via `raise ... from exc`).
  - Caller catches `ValueError` errors and `KeyError`/`LookupError` errors in separate `except*` handlers without losing any error.
- **Hints:** Build a `list[Exception]` as you iterate, attach causes with `__cause__` or `try/except ... from exc`, and note that `except*` binds an `ExceptionGroup` (not a single exception).

### Problem 10: Stateful Rate Limiter Closure & Decorator Stacking Order
- **Goal:** Implement `make_rate_limiter(max_calls: int, window_sec: float, clock=time.monotonic)` using a closure (`nonlocal` / mutable deque) and expose a `@limit_calls` decorator that raises `RuntimeError("rate limit exceeded")` when over budget. Demonstrate how stacking `@log_calls` above vs below `@limit_calls` changes observed output.
- **Input:** A fake clock starting at `t = 0.0`, `max_calls=2`, `window_sec=10.0`.
- **Expected Output:**
  - Calls at `t=0.0` and `t=4.0` succeed.
  - Call at `t=5.0` raises `RuntimeError`.
  - Call at `t=10.5` succeeds (first timestamp expired from the window).
  - You can clearly predict which decorator runs first when stacked (`@outer` wraps `@inner`).
- **Hints:** Evict expired timestamps from the left of the history list/deque before checking `len(calls) >= max_calls`.

### Problem 11: Descriptors & Structural Subtyping (`typing.Protocol`)
- **Goal:** Build a reusable descriptor `PositiveFloat` enforcing `value > 0` on any host class, and define a `MetricExporter(Protocol)` accepting any object with `def export(self, name: str, value: float) -> str: ...`—no inheritance required.
- **Input:** A `ServiceBudget(latency_s=0.25, cost_usd=1.5)` class using `PositiveFloat`, plus two unrelated exporter classes passed to `publish(exporter: MetricExporter, ...)`.
- **Expected Output:**
  - `ServiceBudget(latency_s=-1.0, cost_usd=1.5)` raises `ValueError`.
  - Descriptors store values per instance (not shared across instances!).
  - Both unrelated exporter classes satisfy `isinstance(..., MetricExporter)` when decorated with `@runtime_checkable`.
- **Hints:** Implement `__set_name__`, `__get__`, and `__set__` on the descriptor, storing values in `instance.__dict__[self.storage_name]`.

### Problem 12: Recursive `match/case` Expression Evaluator
- **Goal:** Write `eval_ast(node: dict[str, object], env: dict[str, float]) -> float` that evaluates a nested AST dict representing literals, variables, unary ops (`neg`), binary ops (`add`, `sub`, `mul`, `div`), and `let` bindings—with zero `eval()`.
- **Input:** `{"op": "let", "name": "x", "value": {"op": "add", "left": 2, "right": {"var": "a"}}, "body": {"op": "mul", "left": {"var": "x"}, "right": {"op": "neg", "arg": 3}}}` with `env={"a": 5}`.
- **Expected Output:**
  - Returns `-21.0` (`(2 + 5) * (-3)`).
  - Division by zero raises `ZeroDivisionError`; unknown variables raise `KeyError`; invalid AST shapes raise `ValueError`.
  - Outer `env` dict is **not** mutated by `let` bindings.
- **Hints:** Use `match node:` with dict unpacking and recursive calls; pass `env | {name: val}` for lexical scoping in `let`.

---

## Solutions

<details>
<summary>Click to expand Solution #1 (Comprehensions)</summary>

```python
parsed = [
    [part.strip() for part in line.split("|")]
    for line in RAW_LOGS
    if " | " in line
]

# Convert "k=v k2=v2" tail into a dict per record
records = [
    {
        "ts": ts,
        "level": level,
        "service": service,
        **dict(pair.split("=", 1) for pair in kv.split()),
    }
    for ts, level, service, kv in parsed
]

services = sorted({r["service"] for r in records})
slow_pairs = [
    (r["service"], int(r["latency_ms"]))
    for r in records
    if int(r["latency_ms"]) >= 100
]
error_codes = {
    r["user"]: int(r["code"])
    for r in records
    if r["level"] == "ERROR" and "code" in r
}

assert services == ["auth", "billing", "search"]
assert slow_pairs == [("billing", 340), ("billing", 910), ("auth", 120)]
assert error_codes == {"u204": 502, "u309": 401}
```
**Complexity / Takeaway:** `O(n)` time and `O(n)` space. Keep comprehensions readable (1–2 clauses); move nested parsing logic into a small helper if it gets hard to scan.
</details>

<details>
<summary>Click to expand Solution #2 (Slicing & Striding)</summary>

```python
def slice_summary(seq: list[int], k: int) -> dict[str, list[int] | list[list[int]]]:
    n = len(seq)
    shift = k % n if n else 0
    return {
        "even_indices": seq[::2],
        "reversed_middle": seq[1:-1][::-1],
        "chunks": [seq[i : i + k] for i in range(0, n, k)] if k > 0 else [],
        "rotated_left_by_k": seq[shift:] + seq[:shift],
    }

out = slice_summary(NUMBERS, 3)
assert out["even_indices"] == [10, 30, 50, 70, 90]
assert out["reversed_middle"] == [80, 70, 60, 50, 40, 30, 20]
assert out["chunks"] == [[10, 20, 30], [40, 50, 60], [70, 80, 90]]
assert out["rotated_left_by_k"] == [40, 50, 60, 70, 80, 90, 10, 20, 30]
```
**Complexity / Takeaway:** `O(n)` because list slicing creates shallow copies. `seq[1:-1][::-1]` is much safer than `seq[-2:0:-1]` on empty or 1–2 element lists.
</details>

<details>
<summary>Click to expand Solution #3 (Walrus Operator)</summary>

```python
def parse_line(line: str) -> tuple[str, int] | None:
    if " | " not in line:
        return None
    _, level, _, kv = (p.strip() for p in line.split("|"))
    kv_map = dict(item.split("=", 1) for item in kv.split())
    return (level, int(kv_map["latency_ms"]))

high_latency = [
    parsed
    for line in RAW_LOGS
    if (parsed := parse_line(line)) is not None and parsed[1] > 50
]

assert high_latency == [("WARN", 340), ("ERROR", 910), ("ERROR", 120)]

# Streaming reader with while + walrus
buf = list("abcdefgh")

def pop_chunk(buffer: list[str], size: int) -> str:
    chunk = "".join(buffer[:size])
    del buffer[:size]
    return chunk

chunks: list[str] = []
while (chunk := pop_chunk(buf, 3)):
    chunks.append(chunk)

assert chunks == ["abc", "def", "gh"]
```
**Complexity / Takeaway:** `O(n)` total; each log line is parsed exactly once instead of twice. Assignment expressions shine in `while` loops and `if` filters inside comprehensions.
</details>

<details>
<summary>Click to expand Solution #4 (`match/case`)</summary>

```python
def route_event(event: dict[str, object]) -> str:
    match event:
        case {"type": "http", "method": method, "path": path, "status": int(status)} if status >= 500:
            return f"SERVER_ERROR({status}): {method} {path}"
        case {"type": "http", "method": method, "path": path, "status": int(status)} if 200 <= status < 300:
            return f"OK: {method} {path}"
        case {"type": "metric", "name": name, "value": float() | int() as val} if val >= 85:
            return f"ALERT: {name}={val}"
        case {"type": "metric", "name": name, "value": float() | int() as val}:
            return f"METRIC: {name}={val}"
        case {"type": "shutdown", "graceful": True}:
            return "GRACEFUL_SHUTDOWN"
        case {"type": str(event_type)}:
            return f"UNHANDLED: {event_type}"
        case _:
            return "INVALID_EVENT"

results = [route_event(e) for e in EVENTS]
assert results == [
    "OK: GET /health",
    "OK: POST /orders",
    "SERVER_ERROR(503): POST /orders",
    "ALERT: cpu_pct=92.5",
    "METRIC: cpu_pct=41.0",
    "GRACEFUL_SHUTDOWN",
    "UNHANDLED: unknown",
]
```
**Complexity / Takeaway:** Dict patterns in `match/case` allow extra keys (partial matching). Guards (`if ...`) run only after the structural pattern matches.
</details>

<details>
<summary>Click to expand Solution #5 (Parameterized Retry Decorator)</summary>

```python
import functools
import time
from collections.abc import Callable
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

def retry(
    max_attempts: int = 3,
    exceptions: tuple[type[BaseException], ...] = (RuntimeError,),
    base_delay: float = 0.05,
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == max_attempts:
                        raise
                    sleep(base_delay * (2 ** (attempt - 1)))
            raise AssertionError("unreachable")

        return wrapper

    return decorator

delays: list[float] = []
calls = 0

@retry(max_attempts=3, exceptions=(RuntimeError,), base_delay=0.05, sleep=delays.append)
def flaky() -> str:
    """Simulated flaky RPC."""
    global calls
    calls += 1
    if calls < 3:
        raise RuntimeError("transient")
    return "ok"

assert flaky() == "ok"
assert calls == 3
assert delays == [0.05, 0.1]
assert flaky.__name__ == "flaky" and flaky.__doc__ == "Simulated flaky RPC."
```
**Complexity / Takeaway:** Always use `functools.wraps(fn)` to preserve metadata and `ParamSpec`/`TypeVar` for accurate static typing. Injecting `sleep` makes timing logic deterministically unit-testable.
</details>

<details>
<summary>Click to expand Solution #6 (Lazy Generator Pipeline)</summary>

```python
from collections.abc import Iterable, Iterator
from typing import TypeVar

T = TypeVar("T")

def iter_valid_lines(lines: Iterable[str]) -> Iterator[str]:
    for line in lines:
        if " | " in line:
            yield line

def parse_records(lines: Iterable[str]) -> Iterator[dict[str, str]]:
    for line in lines:
        ts, level, service, kv = (p.strip() for p in line.split("|"))
        fields = dict(item.split("=", 1) for item in kv.split())
        yield {"ts": ts, "level": level, "service": service, **fields}

def filter_level(records: Iterable[dict[str, str]], level: str) -> Iterator[dict[str, str]]:
    for rec in records:
        if rec["level"] == level:
            yield rec

def flatten_batches(batches: Iterable[Iterable[T]]) -> Iterator[T]:
    for batch in batches:
        yield from batch

errors = list(filter_level(parse_records(iter_valid_lines(RAW_LOGS)), "ERROR"))
assert len(errors) == 2
assert [e["service"] for e in errors] == ["billing", "auth"]
assert list(flatten_batches([[1, 2], (3,), [4, 5]])) == [1, 2, 3, 4, 5]
```
**Complexity / Takeaway:** `O(1)` auxiliary memory per item regardless of stream length. Generators shine when chaining I/O transformations where you may stop early (e.g., `itertools.islice`).
</details>

<details>
<summary>Click to expand Solution #7 (Dataclasses)</summary>

```python
from dataclasses import FrozenInstanceError, dataclass, field

@dataclass(frozen=True, slots=True, order=True)
class LogRecord:
    timestamp: str
    latency_ms: int
    level: str = field(compare=False)
    service: str = field(compare=False)
    tags: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        if self.latency_ms < 0:
            raise ValueError(f"latency_ms must be >= 0, got {self.latency_ms}")
        if not self.service.strip():
            raise ValueError("service must be non-empty")

    @classmethod
    def from_raw(cls, line: str) -> "LogRecord":
        ts, level, service, kv = (p.strip() for p in line.split("|"))
        fields = dict(item.split("=", 1) for item in kv.split())
        return cls(
            timestamp=ts,
            latency_ms=int(fields["latency_ms"]),
            level=level,
            service=service,
            tags=(fields["user"],) if "user" in fields else (),
        )

r1 = LogRecord.from_raw(RAW_LOGS[0])
r2 = LogRecord.from_raw(RAW_LOGS[2])
assert r1 < r2
try:
    r1.latency_ms = 5  # type: ignore[misc]
except FrozenInstanceError:
    pass
else:
    raise AssertionError("Expected FrozenInstanceError")
```
**Complexity / Takeaway:** `frozen=True` gives immutability and hashability; `slots=True` reduces per-instance memory and speeds attribute access. Use `field(compare=False)` to control ordering cleanly.
</details>

<details>
<summary>Click to expand Solution #8 (Context Managers)</summary>

```python
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

K = TypeVar("K")
V = TypeVar("V")

class Timer:
    def __init__(self, label: str) -> None:
        self.label = label
        self.elapsed: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.elapsed = time.perf_counter() - self._start
        return False  # never suppress exceptions

@contextmanager
def atomic_dict_update(target: dict[K, V]) -> Iterator[dict[K, V]]:
    snapshot = target.copy()
    try:
        yield target
    except BaseException:
        target.clear()
        target.update(snapshot)
        raise

state = {"balance": 100}
with Timer("tx") as t:
    try:
        with atomic_dict_update(state) as s:
            s["balance"] -= 40
            s["pending"] = True
            raise RuntimeError("payment gateway down")
    except RuntimeError:
        pass

assert state == {"balance": 100}
assert t.elapsed >= 0.0
```
**Complexity / Takeaway:** `target.copy()` is shallow—use `copy.deepcopy()` when rolling back nested mutable values. Returning `False` (or `None`) from `__exit__` ensures exceptions propagate normally.
</details>

<details>
<summary>Click to expand Solution #9 (Exception Groups & Chaining)</summary>

```python
VALID_LEVELS = {"DEBUG", "INFO", "WARN", "ERROR"}

def validate_records(raw_lines: list[str]) -> list[dict[str, object]]:
    valid: list[dict[str, object]] = []
    errors: list[Exception] = []

    for idx, line in enumerate(raw_lines):
        try:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) != 4:
                raise ValueError(f"line {idx}: expected 4 '|' fields")
            ts, level, service, kv = parts
            if level not in VALID_LEVELS:
                raise LookupError(f"line {idx}: unknown level {level!r}")
            kv_map = dict(item.split("=", 1) for item in kv.split())
            try:
                latency = int(kv_map["latency_ms"])
            except ValueError as exc:
                raise ValueError(f"line {idx}: invalid latency_ms") from exc
            valid.append({"ts": ts, "level": level, "service": service, "latency_ms": latency})
        except Exception as exc:
            errors.append(exc)

    if errors:
        raise ExceptionGroup("Validation failed", errors)
    return valid

bad = [
    "2026-03-01T09:00:00Z | INFO | api | latency_ms=abc",
    "BAD",
    "2026-03-01T09:00:01Z | BOGUS | api | latency_ms=10",
]
value_errs: list[str] = []
lookup_errs: list[str] = []

try:
    validate_records(bad)
except* ValueError as eg:
    value_errs.extend(str(e) for e in eg.exceptions)
except* LookupError as eg:
    lookup_errs.extend(str(e) for e in eg.exceptions)

assert len(value_errs) == 2
assert len(lookup_errs) == 1
```
**Complexity / Takeaway:** `ExceptionGroup` + `except*` (Python 3.11+) lets batch validators and `asyncio.TaskGroup` report every failure cleanly instead of aborting on the first one.
</details>

<details>
<summary>Click to expand Solution #10 (Rate Limiter Closure & Stacking)</summary>

```python
import functools
import time
from collections import deque
from collections.abc import Callable
from typing import Any

def make_rate_limiter(
    max_calls: int,
    window_sec: float,
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    timestamps: deque[float] = deque()

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            now = clock()
            while timestamps and now - timestamps[0] >= window_sec:
                timestamps.popleft()
            if len(timestamps) >= max_calls:
                raise RuntimeError("rate limit exceeded")
            timestamps.append(now)
            return fn(*args, **kwargs)

        return wrapper

    return decorator

# Demonstration with deterministic clock
now_val = 0.0
trace: list[str] = []

def log_calls(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        trace.append(f"enter:{fn.__name__}")
        return fn(*args, **kwargs)
    return wrapper

@log_calls                                     # outer: runs first (logs even rejected calls!)
@make_rate_limiter(2, 10.0, clock=lambda: now_val)  # inner: enforces limit
def ping() -> str:
    return "pong"

assert ping() == "pong"
now_val = 4.0
assert ping() == "pong"
now_val = 5.0
try:
    ping()
except RuntimeError:
    pass
now_val = 10.5
assert ping() == "pong"
assert len(trace) == 4  # log_calls ran on the rejected call too
```
**Complexity / Takeaway:** Amortized `O(1)` per call with `deque`. Stacking `@A` above `@B` equals `A(B(fn))`: `A`'s wrapper executes *before* `B`'s wrapper on entry and *after* on exit.
</details>

<details>
<summary>Click to expand Solution #11 (Descriptors & `Protocol`)</summary>

```python
from typing import Protocol, runtime_checkable

class PositiveFloat:
    def __set_name__(self, owner: type, name: str) -> None:
        self.storage_name = f"_{name}"

    def __get__(self, instance: object, owner: type | None = None) -> float:
        if instance is None:
            return self  # type: ignore[return-value]
        return getattr(instance, self.storage_name)

    def __set__(self, instance: object, value: float) -> None:
        num = float(value)
        if num <= 0:
            raise ValueError(f"{self.storage_name[1:]} must be > 0, got {value}")
        setattr(instance, self.storage_name, num)

class ServiceBudget:
    latency_s = PositiveFloat()
    cost_usd = PositiveFloat()

    def __init__(self, latency_s: float, cost_usd: float) -> None:
        self.latency_s = latency_s
        self.cost_usd = cost_usd

@runtime_checkable
class MetricExporter(Protocol):
    def export(self, name: str, value: float) -> str: ...

class PrometheusExporter:
    def export(self, name: str, value: float) -> str:
        return f"{name} {value}"

class JsonExporter:
    def export(self, name: str, value: float) -> str:
        return f'{{"metric":"{name}","value":{value}}}'

def publish(exporter: MetricExporter, name: str, value: float) -> str:
    return exporter.export(name, value)

b1 = ServiceBudget(0.25, 1.5)
b2 = ServiceBudget(0.50, 3.0)
assert (b1.latency_s, b2.latency_s) == (0.25, 0.5)
assert isinstance(PrometheusExporter(), MetricExporter)
assert publish(JsonExporter(), "latency_s", b1.latency_s) == '{"metric":"latency_s","value":0.25}'
```
**Complexity / Takeaway:** Storing attributes on `instance` (via `__set_name__`) prevents accidental cross-instance state sharing. `Protocol` enables clean duck-typing checked by `mypy`/`pyright`.
</details>

<details>
<summary>Click to expand Solution #12 (Recursive `match/case` AST Evaluator)</summary>

```python
def eval_ast(node: object, env: dict[str, float]) -> float:
    match node:
        case int() | float() as n if not isinstance(n, bool):
            return float(n)
        case {"var": str(name)}:
            return float(env[name])
        case {"op": "neg", "arg": arg}:
            return -eval_ast(arg, env)
        case {"op": "add", "left": l, "right": r}:
            return eval_ast(l, env) + eval_ast(r, env)
        case {"op": "sub", "left": l, "right": r}:
            return eval_ast(l, env) - eval_ast(r, env)
        case {"op": "mul", "left": l, "right": r}:
            return eval_ast(l, env) * eval_ast(r, env)
        case {"op": "div", "left": l, "right": r}:
            return eval_ast(l, env) / eval_ast(r, env)
        case {"op": "let", "name": str(name), "value": val_node, "body": body}:
            bound = eval_ast(val_node, env)
            return eval_ast(body, env | {name: bound})
        case _:
            raise ValueError(f"Invalid AST node: {node!r}")

expr = {
    "op": "let",
    "name": "x",
    "value": {"op": "add", "left": 2, "right": {"var": "a"}},
    "body": {"op": "mul", "left": {"var": "x"}, "right": {"op": "neg", "arg": 3}},
}
outer_env = {"a": 5.0}
assert eval_ast(expr, outer_env) == -21.0
assert outer_env == {"a": 5.0}  # unmutated
```
**Complexity / Takeaway:** `O(size of AST)`. Notice the explicit `not isinstance(n, bool)` guard—in Python, `bool` is a subclass of `int`! Using `env | {name: bound}` gives pure lexical scoping without mutating parent scopes.
</details>

---

## Self-Assessment Checklist

- [ ] Can write nested comprehensions cleanly and know when to fall back to a loop.
- [ ] Can use slicing, walrus (`:=`), and `match/case` guards without subtle edge-case bugs.
- [ ] Can implement parameterized decorators using `functools.wraps` and closures.
- [ ] Can build memory-bounded generator pipelines and class/`@contextmanager` context managers.
- [ ] Can use `dataclass(frozen=True, slots=True)`, descriptors, and `typing.Protocol`.
- [ ] Can collect and selectively catch batch errors using `ExceptionGroup` and `except*`.

---

## Related Notes

- [Operators & Comprehensions](../00_Python_Refresher/operators_and_comprehensions.md) — comprehensions, slicing, walrus operator
- [Iterators, Generators & Decorators](../00_Python_Refresher/iterators_generators_decorators.md) — `yield`, `yield from`, closures, decorators
- [OOP](../00_Python_Refresher/oop.md) — dataclasses, descriptors, special methods
- [Exception Handling](../00_Python_Refresher/exception_handling.md) — `ExceptionGroup`, `except*`, chaining
- [Typing](../07_Python_Utilities/typing.md) — `Protocol`, `ParamSpec`, `TypeVar`
- [Common Python Mistakes](../10_Quick_Revision/common_python_mistakes.md) — pitfalls & edge cases
