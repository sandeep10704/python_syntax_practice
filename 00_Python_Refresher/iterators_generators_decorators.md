# Iterators, Generators, and Decorators

Iterators and generators power lazy, constant-memory pipelines for streaming datasets, logs, and LLM tokens; decorators and `contextlib` cleanly factor cross-cutting concerns (timing, retries, logging, resource cleanup) out of core logic.

> **Python 3.11+ note:** `itertools.pairwise` landed in 3.10, while `itertools.batched` arrived in **3.12**—so in Python 3.11 write a 3-line `islice` batcher (shown below). Use `contextlib.ExitStack` for dynamic resource lists and `@functools.wraps` on every decorator so signatures and docstrings survive intact.

## 1. Important Syntax

| Construct | Syntax | Notes |
| --- | --- | --- |
| Iterator protocol | `__iter__` (returns `self`) + `__next__` | Signals completion by raising `StopIteration` |
| Generator function | `def gen(): yield x` | Returns a single-pass iterator; suspends frame between yields |
| Generator delegation | `yield from sub_iter` | Forwards yields, `.send()`, `.throw()`, and return value |
| Generator expression | `(f(x) for x in it if p(x))` | Lazy alternative to list comprehension |
| Two-way generator | `val = yield out` | Driven via `next(g)` first, then `g.send(val)` |
| Function decorator | `@dec` above `def f():` | Syntactic sugar for `f = dec(f)` (evaluated at def time) |
| Parameterized decorator | `@retry(tries=3)` | Outer factory returns the actual decorator |
| Stacking order | `@A` above `@B` above `def f:` | Equivalent to `f = A(B(f))` — `B` wraps first, `A` runs first |
| Generator context manager | `@contextmanager def cm(): try: yield r finally: ...` | Must yield **exactly once** |

## 2. Commonly Used `itertools` & `contextlib` Utilities

| Utility | Signature | Behavior |
| --- | --- | --- |
| `itertools.islice` | `islice(it, start, stop, step)` | Lazy slice of any iterator (no indexing needed) |
| `itertools.chain.from_iterable` | `chain.from_iterable(chunks)` | Lazily flattens one level without unpacking `*` |
| `itertools.pairwise` | `pairwise(seq)` | Overlapping pairs `(a, b), (b, c), ...` (3.10+) |
| `itertools.groupby` | `groupby(sorted_it, key=fn)` | Groups **consecutive** equal keys (sort first!) |
| `itertools.accumulate` | `accumulate(xs, func=operator.add)` | Running prefix sums/reductions |
| `itertools.product` | `product(a, b)` | Cartesian product (replaces nested loops) |
| `itertools.combinations` / `permutations` | `combinations(xs, r)` | Unique subsets / ordered arrangements |
| `itertools.count` / `cycle` / `repeat` | `count(start=0, step=1)` | Infinite iterators (always bound with `islice` / `zip`) |
| `itertools.tee` | `tee(it, n=2)` | Forks iterator (buffers consumed items in RAM) |
| `contextlib.contextmanager` | `@contextmanager` | Turns a `yield` generator into a `with`-compatible CM |
| `contextlib.ExitStack` | `with ExitStack() as stack:` | Enters a dynamic number of context managers safely |
| `contextlib.suppress` | `with suppress(FileNotFoundError):` | Cleanly ignores specified expected exception(s) |
| `contextlib.nullcontext` | `with cm if flag else nullcontext():` | No-op CM (great for conditional `torch.no_grad()` / locks) |

## 3. Syntax Examples with Expected Outputs

### `yield from`, `islice`, `pairwise`, and `groupby`

```python
from itertools import groupby, islice, pairwise

def stream_tokens(docs: list[str]):
    for doc in docs:
        yield from doc.split()

print(list(islice(stream_tokens(["fast python", "lazy pipes"]), 3)))
print(list(pairwise([10, 20, 30, 40])))

# groupby only groups ADJACENT keys -> sort first!
items = [("b", 1), ("a", 2), ("b", 3), ("a", 4)]
grouped = {k: [v for _, v in g] for k, g in groupby(sorted(items), key=lambda t: t[0])}
print(grouped)
```

```text
['fast', 'python', 'lazy']
[(10, 20), (20, 30), (30, 40)]
{'a': [2, 4], 'b': [1, 3]}
```

### Decorator Stacking Order & `@functools.wraps`

```python
from functools import wraps

def trace(label: str):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            print(f"enter {label}")
            res = fn(*args, **kwargs)
            print(f"exit {label}")
            return res
        return wrapper
    return decorator

@trace("outer")
@trace("inner")
def greet(name: str) -> str:
    """Return greeting."""
    return f"hi {name}"

print(greet("sandeep"), greet.__name__, greet.__doc__)
```

```text
enter outer
enter inner
exit inner
exit outer
hi sandeep greet Return greeting.
```

### Two-Way Generator (`send`) for Running Statistics

```python
def running_avg():
    total = 0.0
    count = 0
    avg = 0.0
    while True:
        val = yield avg
        total += val
        count += 1
        avg = total / count

tracker = running_avg()
next(tracker)  # prime generator to first yield
print([tracker.send(x) for x in (10, 20, 30)])
tracker.close()
```

```text
[10.0, 15.0, 20.0]
```

## 4. Practical Real-World Examples

### Python 3.11-Safe Lazy Mini-Batcher (`islice`)

```python
from collections.abc import Iterable, Iterator
from itertools import islice
from typing import TypeVar

T = TypeVar("T")

def batched(iterable: Iterable[T], size: int) -> Iterator[tuple[T, ...]]:
    """Stdlib itertools.batched equivalent for Python < 3.12."""
    if size < 1:
        raise ValueError("size must be >= 1")
    it = iter(iterable)
    while batch := tuple(islice(it, size)):
        yield batch

print(list(batched(range(7), 3)))
```

```text
[(0, 1, 2), (3, 4, 5), (6,)]
```

### Parameterized Retry Decorator with Exponential Backoff

```python
import time
from functools import wraps

def retry(attempts: int = 3, base_delay: float = 0.0, exceptions=(RuntimeError,)):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            for i in range(1, attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if i == attempts:
                        raise
                    if base_delay > 0:
                        time.sleep(base_delay * (2 ** (i - 1)))
        return wrapper
    return decorator

calls = 0

@retry(attempts=3, base_delay=0.0, exceptions=(ConnectionError,))
def flaky_fetch() -> str:
    global calls
    calls += 1
    if calls < 3:
        raise ConnectionError("transient timeout")
    return "200 OK"

print(flaky_fetch(), f"{calls=}")
```

```text
200 OK calls=3
```

### Timing Context Manager + Conditional `nullcontext`

```python
import time
from contextlib import contextmanager, nullcontext

@contextmanager
def timer(label: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        ms = (time.perf_counter() - t0) * 1000
        print(f"{label}: {ms:.3f} ms")

def run_job(profile: bool) -> int:
    cm = timer("work") if profile else nullcontext()
    with cm:
        return sum(range(1000))

print(run_job(profile=False))
```

```text
499500
```

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Fix | Why |
| --- | --- | --- |
| Iterating a generator twice (`sum(g); max(g)`) | Materialize to `list` or recreate generator | Generators are **single-pass**; second loop yields empty |
| `groupby(unsorted, key=...)` | `groupby(sorted(data, key=...), key=...)` | `groupby` only merges **adjacent** identical keys |
| Forgetting `@functools.wraps(fn)` | Always apply `@wraps(fn)` | Preserves `__name__`, `__doc__`, `__wrapped__`, and framework introspection |
| `@retry` when `def retry(tries=3):` expects args | Call `@retry()` or support optional `fn=None` | Factory runs on `fn` and returns an inner decorator instead of a wrapper |
| Cleanup code after `yield` without `try...finally` | Wrap `yield` in `try: ... finally: cleanup()` | If the `with` body raises, code after bare `yield` never runs |
| `g = gen(); g.send(10)` without priming | Call `next(g)` first | New generator must advance to first `yield` before accepting non-`None` |
| `if gen:` expecting `False` when empty | Consume / track explicitly or use a `list` | Generator objects are **always truthy** |
| Using `itertools.batched` on Python 3.11 | Use `islice` helper above | `itertools.batched` was added in Python 3.12 |

## 6. When to Use Each Method

| Need | Prefer | Avoid |
| --- | --- | --- |
| Multi-stage streaming ETL / dataset batching | Generator functions (`yield` / `yield from`) | Building full intermediate lists per stage |
| Simple single-expression lazy transform | Generator expression `(...)` | Function with 1-line `yield` loop |
| Sliding pairs `(prev, curr)` | `itertools.pairwise(seq)` | Manual `zip(seq, seq[1:])` (slices copy) |
| Group items by key in general | `collections.defaultdict(list)` | `sorted` + `groupby` when order isn't needed |
| Open variable count of files/connections | `contextlib.ExitStack` | Deeply nested dynamic `with` hacks |
| Toggle a context manager on/off cleanly | `cm if flag else nullcontext()` | Duplicating the entire `with` body |
| Add reusable timing / logging / auth logic | Decorator with `@wraps` | Copy-pasting `try/finally` into every function |

## 7. Practice Exercises

1. **Easy — Lazy Running Filter + Limit:** Write a generator `first_n_even_squares(nums, n)` that stops scanning `nums` immediately once `n` even squares are yielded.
   <details><summary>Solution</summary>

   ```python
   from itertools import islice

   def first_n_even_squares(nums, n: int):
       evens = (x * x for x in nums if x % 2 == 0)
       return islice(evens, n)

   print(list(first_n_even_squares(range(1_000_000), 4)))  # [0, 4, 16, 36]
   ```
   </details>

2. **Easy — Recursive Flatten with `yield from`:** Flatten arbitrarily nested `list`/`tuple` items while leaving `str`/`bytes` intact.
   <details><summary>Solution</summary>

   ```python
   def flatten(items):
       for x in items:
           if isinstance(x, (list, tuple)):
               yield from flatten(x)
           else:
               yield x

   print(list(flatten([1, [2, ("ab", [3])], 4])))  # [1, 2, 'ab', 3, 4]
   ```
   </details>

3. **Medium — Flexible `@log_calls` / `@log_calls(prefix="DBG")` Decorator:** Support usage both with and without parentheses.
   <details><summary>Solution</summary>

   ```python
   from functools import wraps

   def log_calls(fn=None, *, prefix: str = "CALL"):
       def decorator(f):
           @wraps(f)
           def wrapper(*args, **kwargs):
               print(f"[{prefix}] {f.__name__}{args}")
               return f(*args, **kwargs)
           return wrapper
       return decorator(fn) if fn is not None else decorator

   @log_calls
   def add(a, b): return a + b

   @log_calls(prefix="MATH")
   def mul(a, b): return a * b

   print(add(2, 3), mul(2, 3))
   # [CALL] add(2, 3)
   # [MATH] mul(2, 3)
   # 5 6
   ```
   </details>

4. **Medium — Custom Window Iterator Class:** Implement `Window(seq, size)` supporting `__iter__`, `__next__`, yielding consecutive tuples of length `size` (raising `StopIteration` cleanly).
   <details><summary>Solution</summary>

   ```python
   class Window:
       def __init__(self, seq, size: int) -> None:
           self._seq = list(seq)
           self._size = size
           self._idx = 0

       def __iter__(self):
           return self

       def __next__(self):
           if self._idx + self._size > len(self._seq):
               raise StopIteration
           chunk = tuple(self._seq[self._idx:self._idx + self._size])
           self._idx += 1
           return chunk

   print(list(Window([1, 2, 3, 4, 5], 3)))  # [(1, 2, 3), (2, 3, 4), (3, 4, 5)]
   ```
   </details>

5. **Advanced — Generator Return Value via `yield from`:** Show how a delegating generator captures the `return` value of a sub-generator (e.g., total processed count).
   <details><summary>Solution</summary>

   ```python
   def emit_items(items):
       count = 0
       for x in items:
           count += 1
           yield x
       return count

   def pipeline(groups):
       totals = []
       for g in groups:
           n = yield from emit_items(g)
           totals.append(n)
       print("counts:", totals)

   print("items:", list(pipeline([["a", "b"], ["c"]])))
   # counts: [2, 1]
   # items: ['a', 'b', 'c']
   ```
   </details>

6. **Advanced — `ExitStack` Conditional Cleanup:** Enter a dynamic list of context managers and verify LIFO teardown order even if the body raises.
   <details><summary>Solution</summary>

   ```python
   from contextlib import ExitStack, contextmanager

   @contextmanager
   def resource(name: str):
       print(f"open {name}")
       try:
           yield name
       finally:
           print(f"close {name}")

   try:
       with ExitStack() as stack:
           names = [stack.enter_context(resource(n)) for n in ("db", "cache")]
           print("using", names)
           raise RuntimeError("boom")
   except RuntimeError as e:
       print("caught:", e)
   # open db
   # open cache
   # using ['db', 'cache']
   # close cache
   # close db
   # caught: boom
   ```
   </details>

## 8. Quick Revision Summary

- Iterators are **single-pass** and always truthy; materialize only when re-iteration or indexing is required.
- Use `yield from` to delegate sub-generators cleanly and `islice` to batch/slice lazy streams (Python 3.11 lacks `itertools.batched`).
- Sort before `itertools.groupby`, otherwise equal non-adjacent keys split into multiple groups.
- Decorators stack bottom-to-top (`A(B(f))`) and execute top-to-bottom; always apply `@functools.wraps(fn)`.
- Always guard `yield` inside `@contextmanager` with `try ... finally` and prefer `ExitStack` for dynamic resource lists.

## Related Notes

- [operators_and_comprehensions.md](./operators_and_comprehensions.md)
- [functions_and_lambda.md](./functions_and_lambda.md)
- [file_handling.md](./file_handling.md)
- [exception_handling.md](./exception_handling.md)
- [../10_Quick_Revision/python_one_page_cheatsheet.md](../10_Quick_Revision/python_one_page_cheatsheet.md)
