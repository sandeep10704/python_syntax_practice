# `functools` — Higher-Order Functions, Caching & Decorators

## 1. Brief Topic Introduction

`functools` provides utilities for working with callables: memoization (`lru_cache`, `cache`), partial application (`partial`), decorator metadata preservation (`wraps`, `update_wrapper`), type-based polymorphism (`singledispatch`), rich comparisons (`total_ordering`, `cmp_to_key`), lazy instance attributes (`cached_property`), and left-folds (`reduce`).

> **Python 3.11+ Compatibility Note:** `functools.cache` was introduced in **Python 3.9** and `cached_property` in **Python 3.8**. All features below work natively in Python 3.11+ without extra dependencies.

---

## 2. Important Syntax

| Utility | Signature / Form | Key Trait |
| --- | --- | --- |
| `@lru_cache(maxsize=128, typed=False)` | Bounded LRU memoization | Args must be **hashable**; exposes `.cache_info()` / `.cache_clear()` |
| `@cache` | Unbounded memoization (`lru_cache(maxsize=None)`) | Faster than bounded `lru_cache`; watch memory in long-running servers |
| `partial(func, /, *args, **keywords)` | Freeze positional/keyword arguments | Returns a callable with `.func`, `.args`, `.keywords` |
| `reduce(func, iterable[, initializer])` | Cumulative fold `func(func(a, b), c)` | Prefer built-ins (`sum`, `math.prod`, `any`) when available |
| `@wraps(wrapped)` | Decorator helper inside decorators | Copies `__name__`, `__doc__`, `__annotations__`, sets `__wrapped__` |
| `update_wrapper(wrapper, wrapped)` | Imperative form of `wraps` | Used in class-based decorators or factories |
| `@singledispatch` | Dispatch on type of **first** argument | Register variants via `@fn.register` (uses type annotations in 3.7+) |
| `cmp_to_key(func)` | Adapt 2-arg comparator (`-1, 0, 1`) to `key=` | Useful for porting custom sort rules to `sorted()` / `.sort()` |
| `@total_ordering` | Derive `<, <=, >, >=` from `__eq__` + one ordering method | Slight runtime overhead vs defining all 4 explicitly |
| `@cached_property` | Compute attribute once per instance, cache in `__dict__` | Non-data descriptor; writable/deletable (`del obj.prop` resets) |

---

## 3. Commonly Used Methods & Functions

| Function / Method | Category | Important Attributes / Methods |
| --- | --- | --- |
| `lru_cache` / `cache` | Memoization | `.cache_info()`, `.cache_clear()`, `.cache_parameters()` *(3.9+)* |
| `partial` | Function adaptation | `.func`, `.args`, `.keywords` |
| `wraps` / `update_wrapper` | Decorators | Preserves `__wrapped__` (used by `inspect.signature`) |
| `singledispatch` | Polymorphism | `.register(cls)`, `.dispatch(cls)`, `.registry` |
| `cached_property` | Lazy evaluation | Clears via `del instance.attr` (not `cache_clear`) |
| `cmp_to_key` | Sorting | Returns key object supporting rich comparisons |
| `total_ordering` | Class decorator | Requires `__eq__` + one of `__lt__`, `__le__`, `__gt__`, `__ge__` |
| `reduce` | Aggregation | Always pass `initializer` when input might be empty |

---

## 4. Syntax Examples with Expected Outputs

### 4.1 `lru_cache` and `cache`

```python
from functools import cache, lru_cache

@lru_cache(maxsize=2)
def normalize(text: str) -> str:
    return text.strip().lower()

print(normalize("  Hello "), normalize("WORLD"), normalize("  Hello "))
print(normalize.cache_info())
normalize.cache_clear()

@cache
def fib(n: int) -> int:
    return n if n < 2 else fib(n - 1) + fib(n - 2)

print(fib(10))
```

**Expected Output:**
```text
hello world hello
CacheInfo(hits=1, misses=2, maxsize=2, currsize=2)
55
```

### 4.2 `partial` and `reduce`

```python
from functools import partial, reduce
import operator

base2 = partial(int, base=2)
print(base2("10110"))
print(base2.func, base2.args, base2.keywords)

# Deep dict merge via reduce
dicts = [{"a": 1, "b": 2}, {"b": 20, "c": 3}, {"d": 4}]
merged = reduce(operator.or_, dicts, {})
print(merged)
```

**Expected Output:**
```text
22
<class 'int'> () {'base': 2}
{'a': 1, 'b': 20, 'c': 3, 'd': 4}
```

### 4.3 `wraps` and `update_wrapper`

```python
from functools import update_wrapper, wraps

def tag(label: str):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            return f"[{label}] {fn(*args, **kwargs)}"
        return wrapper
    return decorator

@tag("EVAL")
def score(x: float) -> str:
    """Format score."""
    return f"{x:.2f}"

print(score(0.913), score.__name__, score.__doc__)

# Equivalent imperative usage with update_wrapper
def raw_fn(x: int) -> int:
    """Double x."""
    return x * 2

w = lambda x: raw_fn(x) + 1
update_wrapper(w, raw_fn)
print(w(3), w.__name__, w.__doc__)
```

**Expected Output:**
```text
[EVAL] 0.91 score Format score.
7 raw_fn Double x.
```

### 4.4 `singledispatch`

```python
from functools import singledispatch

@singledispatch
def token_estimate(obj) -> int:
    raise TypeError(f"Unsupported type: {type(obj).__name__}")

@token_estimate.register
def _(obj: str) -> int:
    return max(1, len(obj) // 4)

@token_estimate.register
def _(obj: list) -> int:
    return sum(token_estimate(item) for item in obj)

@token_estimate.register
def _(obj: dict) -> int:
    return sum(token_estimate(k) + token_estimate(v) for k, v in obj.items())

print(token_estimate("hello world!"))
print(token_estimate(["hello world", {"role": "user"}]))
```

**Expected Output:**
```text
3
4
```

### 4.5 `cmp_to_key` and `total_ordering`

```python
from functools import cmp_to_key, total_ordering

def compare_versions(a: str, b: str) -> int:
    pa, pb = tuple(map(int, a.split("."))), tuple(map(int, b.split(".")))
    return (pa > pb) - (pa < pb)

print(sorted(["1.10.0", "1.2.3", "2.0.0", "1.2.10"], key=cmp_to_key(compare_versions)))

@total_ordering
class Checkpoint:
    def __init__(self, step: int, loss: float):
        self.step = step
        self.loss = loss

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Checkpoint):
            return NotImplemented
        return self.loss == other.loss

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Checkpoint):
            return NotImplemented
        return self.loss < other.loss

c1, c2 = Checkpoint(100, 0.42), Checkpoint(200, 0.31)
print(c2 < c1, c1 >= c2, c1 == Checkpoint(300, 0.42))
```

**Expected Output:**
```text
['1.2.3', '1.2.10', '1.10.0', '2.0.0']
True True True
```

### 4.6 `cached_property`

```python
from functools import cached_property

class Document:
    def __init__(self, text: str):
        self.text = text
        self.compute_count = 0

    @cached_property
    def vocab(self) -> frozenset[str]:
        self.compute_count += 1
        return frozenset(self.text.lower().split())

doc = Document("attention is all you need is all")
print(len(doc.vocab), doc.compute_count)
print(len(doc.vocab), doc.compute_count)
del doc.vocab  # invalidate
print(len(doc.vocab), doc.compute_count)
```

**Expected Output:**
```text
5 1
5 1
5 2
```

---

## 5. Practical Real-World Examples

### 5.1 Partial-Configured Metric / LLM Call Pipeline

```python
from functools import partial

def call_model(prompt: str, *, model: str, temperature: float, max_tokens: int) -> dict:
    return {"model": model, "temp": temperature, "max_tokens": max_tokens, "prompt": prompt}

# Pre-bind shared inference config without wrapper boilerplate
deterministic_gpt = partial(call_model, model="gpt-4o-mini", temperature=0.0, max_tokens=256)
print(deterministic_gpt("Summarize this log."))
print(deterministic_gpt("Classify intent.", temperature=0.2))  # override allowed
```

**Expected Output:**
```text
{'model': 'gpt-4o-mini', 'temp': 0.0, 'max_tokens': 256, 'prompt': 'Summarize this log.'}
{'model': 'gpt-4o-mini', 'temp': 0.2, 'max_tokens': 256, 'prompt': 'Classify intent.'}
```

### 5.2 Multi-Input Preprocessing Dispatcher with `singledispatch`

```python
from functools import singledispatch
from pathlib import Path

@singledispatch
def load_text(source) -> str:
    raise NotImplementedError(f"No loader for {type(source).__name__}")

@load_text.register
def _(source: str) -> str:
    return source.strip()

@load_text.register
def _(source: bytes) -> str:
    return source.decode("utf-8").strip()

@load_text.register
def _(source: Path) -> str:
    return source.read_text(encoding="utf-8").strip()

print(load_text("  prompt  "), load_text(b"  bytes prompt  "))
```

**Expected Output:**
```text
prompt bytes prompt
```

### 5.3 Safe Retry Decorator Preserving Signature (`wraps`)

```python
import time
from functools import wraps

def retry(attempts: int = 3, delay: float = 0.01):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            last_err: Exception | None = None
            for i in range(attempts):
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:
                    last_err = exc
                    if i < attempts - 1:
                        time.sleep(delay)
            raise last_err  # type: ignore[misc]
        return wrapper
    return decorator

calls = 0

@retry(attempts=3, delay=0.0)
def flaky_api(x: int) -> int:
    global calls
    calls += 1
    if calls < 2:
        raise RuntimeError("transient 503")
    return x * 10

print(flaky_api(4), flaky_api.__name__, calls)
```

**Expected Output:**
```text
40 flaky_api 2
```

---

## 6. Common Mistakes & Solutions

| ❌ Mistake | Why It Breaks | ✅ Solution |
| --- | --- | --- |
| `@lru_cache` on a method `def foo(self, x)` | Cache holds a strong reference to `self`, causing memory leaks | Cache a module-level function, use `@cached_property` for zero-arg instance data, or bound lifetime explicitly |
| `@lru_cache` with `list` or `dict` arguments | `TypeError: unhashable type: 'list'` | Convert inputs to `tuple` / `frozenset` or pass immutable keys |
| `@cache` on high-cardinality user inputs (e.g., raw prompts) in a server | Unbounded memory growth (OOM) | Use `@lru_cache(maxsize=...)` or an external TTL cache |
| Decorating without `@wraps(fn)` | Breaks `__name__`, `__doc__`, `inspect.signature`, pytest/FastAPI introspection | Always put `@wraps(fn)` on the inner wrapper |
| Returning mutable objects from `@lru_cache` | Callers mutating the returned list/dict corrupt the cached entry | Return immutable `tuple` / `frozenset`, or copy at boundary |
| Using `functools.singledispatch` for instance methods | First argument is `self`, so it dispatches on the class instead of the payload | Use `@functools.singledispatchmethod` |
| `reduce(lambda a, b: a + b, items)` on empty list | Raises `TypeError: reduce() of empty iterable with no initial value` | Use `sum(items)` or supply an explicit initializer `reduce(fn, items, init)` |
| `@cached_property` on a class with `__slots__` (without `'__dict__'`) | Raises `TypeError: No '__dict__' attribute` | Include `'__dict__'` in `__slots__` or remove `__slots__` |

---

## 7. When to Use Each Method

| Scenario | Best Choice | Avoid |
| --- | --- | --- |
| Pure function with bounded key space in a service | `@lru_cache(maxsize=...)` | `@cache` (unbounded) |
| Script / DP recursion with small finite domain | `@cache` | Manual global dict |
| Expensive zero-arg property computed per object | `@cached_property` | `@lru_cache` on method |
| Fix subset of arguments without defining a lambda | `partial` | `lambda` (less inspectable, unpicklable) |
| Type-based branching without `isinstance` chains | `@singledispatch` | Long `if/elif isinstance(...)` blocks |
| Preserve signature/docstring in custom decorator | `@wraps` | Raw wrapper function |
| Fold sequence using built-in ops (`+`, `*`, `min`) | `sum`, `math.prod`, `min` | `reduce` (slower, less readable) |
| Sort with multi-key criteria | Tuple `key=lambda x: (x.a, -x.b)` | `cmp_to_key` (unless true comparator logic is needed) |

---

## 8. Practice Exercises

1. **(Easy) Partial Logging Helper:** Create `error_log` using `partial` on a generic `log(level, source, msg)` function with `level="ERROR"` and `source="pipeline"`.
   <details><summary>Solution</summary>

   ```python
   from functools import partial

   def log(level: str, source: str, msg: str) -> str:
       return f"[{level}] {source}: {msg}"

   error_log = partial(log, "ERROR", "pipeline")
   print(error_log("timeout"))
   # [ERROR] pipeline: timeout
   ```
   </details>

2. **(Easy) Cache Hit Rate Check:** Wrap a simulated expensive embedding function with `lru_cache(maxsize=4)`, invoke it with repeated queries, and print hit rate from `cache_info()`.
   <details><summary>Solution</summary>

   ```python
   from functools import lru_cache

   @lru_cache(maxsize=4)
   def embed(text: str) -> tuple[float, ...]:
       return (float(len(text)), 0.5)

   for q in ["rag", "llm", "rag", "eval", "rag", "llm"]:
       embed(q)

   info = embed.cache_info()
   print(info.hits / (info.hits + info.misses))
   # 0.5
   ```
   </details>

3. **(Medium) Safe `reduce` Function Composition:** Write `compose(*funcs)` using `reduce` so `compose(f, g, h)(x)` computes `f(g(h(x)))`.
   <details><summary>Solution</summary>

   ```python
   from functools import reduce

   def compose(*funcs):
       return reduce(lambda f, g: lambda *a, **kw: f(g(*a, **kw)), funcs, lambda x: x)

   pipeline = compose(str.strip, str.lower, lambda s: s.replace("_", " "))
   print(pipeline("  HELLO_WORLD  "))
   # hello world
   ```
   </details>

4. **(Medium) Polymorphic Serializer:** Use `@singledispatch` to convert `int`/`float`, `list`, `set`, and `dict` values into canonical hashable strings (sorted keys for dicts, sorted items for sets).
   <details><summary>Solution</summary>

   ```python
   from functools import singledispatch

   @singledispatch
   def canonical(val) -> str:
       return str(val)

   @canonical.register
   def _(val: list) -> str:
       return "[" + ",".join(canonical(x) for x in val) + "]"

   @canonical.register
   def _(val: set) -> str:
       return "{" + ",".join(sorted(canonical(x) for x in val)) + "}"

   @canonical.register
   def _(val: dict) -> str:
       items = sorted((str(k), canonical(v)) for k, v in val.items())
       return "{" + ",".join(f"{k}:{v}" for k, v in items) + "}"

   print(canonical({"b": {2, 1}, "a": [3, 4]}))
   # {a:[3,4],b:{1,2}}
   ```
   </details>

5. **(Advanced) Decorator Preserving Typing with `wraps` + `ParamSpec`:** Implement a call-counting decorator `@count_calls` that attaches a `.calls` attribute and preserves `__name__` and type hints.
   <details><summary>Solution</summary>

   ```python
   from collections.abc import Callable
   from functools import wraps
   from typing import ParamSpec, TypeVar

   P = ParamSpec("P")
   R = TypeVar("R")

   def count_calls(fn: Callable[P, R]) -> Callable[P, R]:
       @wraps(fn)
       def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
           wrapper.calls += 1  # type: ignore[attr-defined]
           return fn(*args, **kwargs)
       wrapper.calls = 0  # type: ignore[attr-defined]
       return wrapper

   @count_calls
   def add(a: int, b: int) -> int:
       return a + b

   print(add(1, 2), add(3, 4), add.calls, add.__name__)  # type: ignore[attr-defined]
   # 3 7 2 add
   ```
   </details>

6. **(Advanced) `cached_property` Invalidation Helper:** Build a `ModelConfig` class where `total_params` is a `@cached_property` computed from `layers` and `width`, and provide a `resize()` method that safely invalidates the cached value.
   <details><summary>Solution</summary>

   ```python
   from functools import cached_property

   class ModelConfig:
       def __init__(self, layers: int, width: int):
           self.layers = layers
           self.width = width

       @cached_property
       def approx_params(self) -> int:
           return self.layers * self.width * self.width * 12

       def resize(self, layers: int, width: int) -> None:
           self.layers = layers
           self.width = width
           self.__dict__.pop("approx_params", None)

   cfg = ModelConfig(12, 768)
   p1 = cfg.approx_params
   cfg.resize(24, 1024)
   p2 = cfg.approx_params
   print(p1, p2)
   # 84934656 301989888
   ```
   </details>

---

## 9. Quick Revision Summary

- Use `@lru_cache(maxsize=...)` in production services; reserve `@cache` for bounded scripts/DP.
- Always avoid `@lru_cache` directly on instance methods (reference cycle / leak).
- Always wrap decorators with `@wraps(fn)` to keep metadata and `__wrapped__` intact.
- Use `partial` for clean argument binding and `@singledispatch` for extensible type-based dispatch.
- Use `@cached_property` for lazy per-instance attributes; invalidate via `del obj.prop` or `obj.__dict__.pop("prop", None)`.
- Prefer `sum`/`math.prod`/`min`/`max` over `reduce`, and tuple keys over `cmp_to_key` when possible.

## Related Notes

- [itertools.md](./itertools.md) — Lazy iterator pipelines frequently composed with `partial` and `reduce`
- [typing.md](./typing.md) — Typing decorators with `ParamSpec`, `TypeVar`, and `Callable`
- [logging.md](./logging.md) — Combining `@wraps` decorators with structured request/latency logging
- [../08_Practical_Coding_Patterns/](../08_Practical_Coding_Patterns/) — Decorator, caching, and functional pipeline patterns
