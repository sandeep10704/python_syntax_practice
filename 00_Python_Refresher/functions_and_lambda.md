# Functions and Lambda

Functions in Python are first-class objects supporting closures, flexible parameter contracts (`/` positional-only and `*` keyword-only), decorators, and `functools` utilities. Mastering binding rules—default-arg evaluation time, late-binding closures, LEGB scoping, and caching pitfalls—eliminates a large class of interview traps and production bugs.

> **Python 3.11+ note:** Combine `functools.cache` (3.9+) for unbounded memoization with `/` and `*` parameter markers (3.8+) for crisp SDK signatures, and use `typing.ParamSpec` / `Concatenate` (3.10+) when typing higher-order wrappers (see [../07_Python_Utilities/typing.md](../07_Python_Utilities/typing.md)).

## 1. Important Syntax

| Construct | Syntax | Notes |
| --- | --- | --- |
| Full parameter contract | `def f(a, /, b, c=0, *args, kw, **kwargs):` | Before `/` = positional-only; after `*` = keyword-only |
| Variadic packing | `def f(*args, **kwargs):` | `args` is `tuple`; `kwargs` is `dict` |
| Call-site unpacking | `f(*seq, **mapping)` | Expands positional and keyword arguments |
| Anonymous function | `lambda x, y=1: x + y` | Single expression only; implicitly returns its value |
| Closure / `nonlocal` | `nonlocal count` | Rebinds variable in nearest enclosing non-global scope |
| Module rebind | `global STATE` | Rebinds module-level name (avoid when state can be passed/encapsulated) |
| Type annotations | `def scale(x: float, k: float = 1.0) -> float:` | Metadata in `__annotations__`; not checked at runtime |
| Keyword-only flag | `def load(path, *, strict=True):` | Bare `*` blocks positional mistakes for booleans/options |

**LEGB Lookup Order:** **L**ocal → **E**nclosing → **G**lobal → **B**uiltins.

## 2. Commonly Used Functions & `functools` / `operator` Helpers

| Utility | Signature | Purpose |
| --- | --- | --- |
| `functools.partial` | `partial(fn, *args, **kw)` | Pre-binds arguments to create a specialized callable |
| `functools.lru_cache` | `@lru_cache(maxsize=128)` | Bounded LRU memoization (args must be hashable) |
| `functools.cache` | `@cache` | Unbounded memoization shortcut (`lru_cache(maxsize=None)`) |
| `functools.singledispatch` | `@singledispatch` | Polymorphic function dispatch on first arg's runtime type |
| `functools.reduce` | `reduce(fn, iterable, init)` | Left fold (`sum`/`math.prod`/`any`/`all` are usually clearer) |
| `functools.wraps` | `@wraps(fn)` | Copies `__name__`, `__doc__`, `__wrapped__` onto wrappers |
| `operator.itemgetter` | `itemgetter("score", "id")` | Fast C-level key extractor (beats simple lambdas in `sorted`) |
| `operator.attrgetter` | `attrgetter("loss")` | Fast C-level attribute extractor for objects/dataclasses |
| `callable(obj)` | `callable(fn)` | `True` if object supports `()` (functions, classes, `__call__`) |
| `inspect.signature` | `inspect.signature(fn)` | Introspect parameter names, defaults, and kinds at runtime |

## 3. Syntax Examples with Expected Outputs

### Positional-only (`/`), keyword-only (`*`), and unpacking

```python
def request(url: str, /, *, method: str = "GET", timeout: float = 5.0) -> str:
    return f"{method} {url} ({timeout}s)"

print(request("https://api.local/v1", timeout=2.5))
try:
    request(url="https://api.local/v1")
except TypeError as e:
    print(f"TypeError: {e}")
```

```text
GET https://api.local/v1 (2.5s)
TypeError: request() got some positional-only arguments passed as keyword arguments: 'url'
```

### Closures, `nonlocal`, and the late-binding loop trap

```python
def make_counter(start: int = 0):
    n = start
    def inc(step: int = 1) -> int:
        nonlocal n
        n += step
        return n
    return inc

c = make_counter(10)
print(c(), c(5))

# Late binding trap vs default-arg capture fix
bad = [lambda: i for i in range(3)]
good = [lambda i=i: i for i in range(3)]
print([f() for f in bad], [f() for f in good])
```

```text
11 16
[2, 2, 2] [0, 1, 2]
```

### `functools.lru_cache`, `partial`, and `singledispatch`

```python
from functools import lru_cache, partial, singledispatch

@lru_cache(maxsize=64)
def fib(n: int) -> int:
    return n if n < 2 else fib(n - 1) + fib(n - 2)

print(fib(10), fib.cache_info().hits > 0)

def clip(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))

unit_clip = partial(clip, low=0.0, high=1.0)
print([unit_clip(x) for x in (-0.3, 0.4, 1.8)])

@singledispatch
def serialize(val: object) -> str:
    return str(val)

@serialize.register
def _(val: float) -> str:
    return f"{val:.3f}"

@serialize.register
def _(val: list) -> str:
    return "[" + ",".join(serialize(x) for x in val) + "]"

print(serialize([1, 3.14159, "ok"]))
```

```text
55 True
[0.0, 0.4, 1.0]
[1,3.142,ok]
```

## 4. Practical Real-World Examples

### Top-K RAG Chunk Ranking with `itemgetter` & `lambda` Tie-Break

```python
from operator import itemgetter

chunks = [
    {"id": "c1", "score": 0.82, "tokens": 240},
    {"id": "c2", "score": 0.91, "tokens": 180},
    {"id": "c3", "score": 0.91, "tokens": 95},
]
# Highest score first, then fewest tokens
ranked = sorted(chunks, key=lambda c: (-c["score"], c["tokens"]))
print(list(map(itemgetter("id"), ranked[:2])))
```

```text
['c3', 'c2']
```

### Memoizing Expensive Feature Lookups with Hashable Tuple Keys

```python
from functools import cache

def embed_tokens(tokens: list[str]) -> tuple[float, ...]:
    return _embed_cached(tuple(tokens))

@cache
def _embed_cached(tokens: tuple[str, ...]) -> tuple[float, ...]:
    # Placeholder for expensive tokenizer/encoder call
    return (float(len(tokens)), float(sum(len(t) for t in tokens)))

print(embed_tokens(["llm", "cache"]))
print(embed_tokens(["llm", "cache"]))
print(_embed_cached.cache_info())
```

```text
(2.0, 8.0)
(2.0, 8.0)
CacheInfo(hits=1, misses=1, maxsize=None, currsize=1)
```

### Composable Callback / Pipeline Step Factory

```python
from collections.abc import Callable

def make_threshold_filter(min_score: float) -> Callable[[dict[str, float]], bool]:
    def keep(item: dict[str, float]) -> bool:
        return item["score"] >= min_score
    return keep

preds = [{"id": 1, "score": 0.3}, {"id": 2, "score": 0.8}, {"id": 3, "score": 0.65}]
is_confident = make_threshold_filter(0.65)
print([p["id"] for p in filter(is_confident, preds)])
```

```text
[2, 3]
```

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Fix | Why |
| --- | --- | --- |
| `def add(item, buf=[]):` | `def add(item, buf=None): buf = [] if buf is None else buf` | Default arguments are evaluated **once** at function definition time |
| `[lambda: i for i in range(3)]` | `[lambda i=i: i for i in range(3)]` (or `partial`) | Closures capture the **variable**, not its value at creation |
| `def f(): x += 1` with outer `x` | Add `nonlocal x` (or `global x`) | Assignment inside `f` makes `x` local, triggering `UnboundLocalError` |
| `@lru_cache` on a method taking `self` | Cache a pure helper or use `functools.cached_property` | Cache dict holds strong ref to `self`, leaking instances |
| `@cache` on function taking `list`/`dict` | Convert to `tuple` / `frozenset` before calling | Cache keys must be hashable (`TypeError: unhashable type`) |
| `fn = lambda x: x + 1` assigned to a name | `def fn(x): return x + 1` | Better tracebacks, `__name__`, docstrings, and PEP 8 compliance |
| `def api(a, b, debug=False, dry_run=True)` | `def api(a, b, *, debug=False, dry_run=True)` | Prevents cryptic positional `api(x, y, True, False)` calls |
| `f(*a, **b)` when `b` repeats a positional arg | Keep keys disjoint or accept explicit params | Raises `TypeError: got multiple values for argument` |

## 6. When to Use Each Method

| Situation | Prefer | Avoid |
| --- | --- | --- |
| Short inline sort/filter key | `operator.itemgetter` / `attrgetter` or simple `lambda` | Multi-line logic stuffed into `lambda` |
| Pre-filling config args for callbacks/pools | `functools.partial` | Trivial wrapper `def` or late-binding `lambda` |
| Pure recursive / repeated lookup with bounded RAM | `@lru_cache(maxsize=...)` | Manual global dict cache |
| Fixed small-domain pure memoization | `@cache` | Unbounded `@cache` on arbitrary user inputs (memory leak) |
| Branching logic by first argument's runtime type | `@singledispatch` | Growing `if isinstance(...)` chain across modules |
| Stateful lightweight callback | Closure (`nonlocal`) or callable class (`__call__`) | Module-level `global` variables |
| Public API with boolean flags / strict positional arg | `/` and `*` parameter markers | Everything-accepts-anything signatures |

## 7. Practice Exercises

1. **Easy — Safe Default Accumulator:** Fix `def log_event(evt, log=[]): log.append(evt); return log` so separate calls without `log` do not share state.
   <details><summary>Solution</summary>

   ```python
   def log_event(evt: str, log: list[str] | None = None) -> list[str]:
       if log is None:
           log = []
       log.append(evt)
       return log

   print(log_event("a"), log_event("b"))  # ['a'] ['b']
   ```
   </details>

2. **Easy — Function Pipeline Composition:** Write `compose(*funcs)` so `compose(f, g, h)(x)` computes `f(g(h(x)))`.
   <details><summary>Solution</summary>

   ```python
   def compose(*funcs):
       def run(x):
           for fn in reversed(funcs):
               x = fn(x)
           return x
       return run

   num_pipe = compose(lambda x: x * 2, lambda x: x + 3, int)
   print(num_pipe("7"))  # (7 + 3) * 2 = 20
   ```
   </details>

3. **Medium — Fix Late-Binding Multiplier Factory:** Return a list of 4 functions multiplying their input by `0, 1, 2, 3`.
   <details><summary>Solution</summary>

   ```python
   from functools import partial
   from operator import mul

   mults_default = [lambda x, k=k: x * k for k in range(4)]
   mults_partial = [partial(mul, k) for k in range(4)]
   print([fn(10) for fn in mults_default])  # [0, 10, 20, 30]
   print([fn(10) for fn in mults_partial])  # [0, 10, 20, 30]
   ```
   </details>

4. **Medium — `singledispatch` Pretty-Formatter for Metrics:** Dispatch `dict`, `float`, and `int` so `format_metric({"loss": 0.12345, "step": 5})` outputs `"loss=0.123, step=5"`.
   <details><summary>Solution</summary>

   ```python
   from functools import singledispatch

   @singledispatch
   def format_metric(v: object) -> str:
       return str(v)

   @format_metric.register
   def _(v: float) -> str:
       return f"{v:.3f}"

   @format_metric.register
   def _(v: dict) -> str:
       return ", ".join(f"{k}={format_metric(val)}" for k, val in v.items())

   print(format_metric({"loss": 0.12345, "step": 5}))  # loss=0.123, step=5
   ```
   </details>

5. **Advanced — Keyword-Enforced Retry Config via `partial`:** Build `call_with_timeout(fn, /, *args, timeout=1.0, **kwargs)` and produce a `fast_call` variant via `partial` with `timeout=0.2` that still forwards arbitrary positional & keyword args.
   <details><summary>Solution</summary>

   ```python
   from functools import partial

   def call_with_timeout(fn, /, *args, timeout: float = 1.0, **kwargs):
       return (timeout, fn(*args, **kwargs))

   fast_call = partial(call_with_timeout, timeout=0.2)
   print(fast_call(lambda a, b=0: a + b, 3, b=4))
   # (0.2, 7)
   ```
   </details>

6. **Advanced — Bounded-Arg `dict`-Safe Memoizer:** Write a decorator `json_cache(maxsize=64)` that caches functions accepting unhashable nested `dict`/`list` kwargs by serializing `(args, sorted kwargs)` with `json.dumps(..., sort_keys=True)`.
   <details><summary>Solution</summary>

   ```python
   import json
   from functools import lru_cache, wraps

   def json_cache(maxsize: int = 64):
       def decorator(fn):
           @lru_cache(maxsize=maxsize)
           def cached(key: str):
               args, kwargs = json.loads(key)
               return fn(*args, **kwargs)

           @wraps(fn)
           def wrapper(*args, **kwargs):
               key = json.dumps([args, kwargs], sort_keys=True)
               return cached(key)

           wrapper.cache_info = cached.cache_info
           return wrapper
       return decorator

   calls = 0
   @json_cache(maxsize=32)
   def score(cfg: dict[str, int]) -> int:
       global calls
       calls += 1
       return sum(cfg.values())

   print(score({"b": 2, "a": 1}), score({"a": 1, "b": 2}), calls)
   # 3 3 1
   ```
   </details>

## 8. Quick Revision Summary

- Default arguments bind **once** at `def` time; always use `None` sentinel for mutable defaults.
- Closures capture **variables**, not snapshots—fix loop captures with `k=k` or `functools.partial`.
- Use `/` for positional-only and `*` for keyword-only parameters to lock down clean APIs.
- LEGB governs lookup; assigning anywhere inside a function marks the name local unless declared `nonlocal`/`global`.
- `@lru_cache` / `@cache` require hashable arguments and can leak memory when applied carelessly to methods (`self`) or unbounded inputs.

## Related Notes

- [operators_and_comprehensions.md](./operators_and_comprehensions.md)
- [iterators_generators_decorators.md](./iterators_generators_decorators.md)
- [oop.md](./oop.md)
- [../07_Python_Utilities/typing.md](../07_Python_Utilities/typing.md)
- [../10_Quick_Revision/python_one_page_cheatsheet.md](../10_Quick_Revision/python_one_page_cheatsheet.md)
