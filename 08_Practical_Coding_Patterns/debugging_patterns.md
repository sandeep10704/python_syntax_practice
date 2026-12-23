# Debugging Patterns

Fast, systematic debugging techniques for Python scripts, backend services, Pandas pipelines, and PyTorch training loops. Skip random `print("here")` guesswork — use targeted inspection, profiling, reproducibility, and hooks to isolate root causes in minutes.

---

## 1. Important Syntax / Pattern Overview

| Technique | Tool / Syntax | Best For |
| --- | --- | --- |
| Self-documenting prints | `f"{var=}"`, `f"{loss=:.4f}"` | Instant value + variable name inspection |
| Readable nested dumps | `pprint.pprint(obj, sort_dicts=False)` | Inspecting deep JSON/config dicts |
| Capture full traceback | `traceback.format_exc()` | Logging exceptions without crashing workers |
| Interactive debugger | `breakpoint()` (`pdb`) | Stepping through logic & inspecting live state |
| Warning control | `warnings.catch_warnings()` / `filterwarnings` | Turning noisy/hidden warnings into errors |
| Micro-benchmarking | `time.perf_counter()` context manager | Timing code blocks & bottlenecks accurately |
| Memory leak profiling | `tracemalloc` snapshot diffs | Finding retained objects causing OOM |
| Defensive checks | `assert` vs `raise ValueError(...)` | Internal invariants vs runtime input validation |
| Reproducibility | Fixed seeds (`random`, `numpy`, `torch`) | Reproducing flaky ML bugs deterministically |
| ML pipeline probes | PyTorch forward hooks & Pandas `.pipe()` | Catching shape mismatches & NaNs mid-pipeline |

---

## 2. Core Pattern Templates

### 2.1 `f"{var=}"`, `pprint`, and `traceback.format_exc()`

```python
import pprint
import traceback


def inspect_payload(payload: dict, lr: float, step: int) -> None:
    print(f"{step=}, {lr=:.2e}")
    pprint.pprint(payload, width=80, depth=3, sort_dicts=False)


def run_safely(fn, *args, **kwargs):
    """Capture full traceback string for structured logging instead of swallowing silently."""
    try:
        return fn(*args, **kwargs)
    except Exception:
        tb_text = traceback.format_exc()
        print("Captured failure:\n" + tb_text)
        return None
```

### 2.2 Essential `pdb` / `breakpoint()` Commands

Set `breakpoint()` anywhere in Python 3.7+ (disable globally with `PYTHONBREAKPOINT=0` in production).

| Command | Short | Action |
| --- | --- | --- |
| `next` | `n` | Execute current line (step **over** function calls) |
| `step` | `s` | Step **into** function call |
| `return` | `r` | Run until current function returns |
| `continue` | `c` | Resume until next breakpoint or exit |
| `list` | `l` | Show source lines around current frame |
| `where` | `w` | Print call stack (backtrace) |
| `up` / `down` | `u` / `d` | Move up/down the call stack |
| `p expr` / `pp expr` | `p` / `pp` | Evaluate & print (or pretty-print) expression |
| `args` | `a` | Print arguments of current function |
| `until lineno` | `unt` | Run until reaching a line number (great for escaping loops) |
| `quit` | `q` | Abort debugging session |

### 2.3 Warning Control

```python
import warnings


def strict_warnings_demo(fn):
    """Promote warnings to exceptions temporarily to locate their exact origin."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=RuntimeWarning)  # e.g. divide-by-zero in NumPy
        return fn()
```

### 2.4 Timing Context Manager (`time.perf_counter`)

```python
import time
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def timer(label: str) -> Iterator[None]:
    """Wall-clock monotonic high-resolution timer for blocks of code."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"[TIMER] {label}: {elapsed_ms:.2f} ms")
```

### 2.5 Memory Leak Profiling with `tracemalloc`

```python
import tracemalloc
from collections.abc import Callable


def profile_memory_diff(fn: Callable[[], None], top_n: int = 5) -> list[str]:
    """Run fn and report top allocation lines still retained afterward."""
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    try:
        fn()
        snap_after = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()

    stats = snap_after.compare_to(snap_before, "lineno")
    return [str(s) for s in stats[:top_n]]
```

### 2.6 Reproducible Seeds for ML Debugging

```python
import os
import random


def seed_everything(seed: int = 42) -> None:
    """Fix seeds across Python, NumPy, and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
```

### 2.7 PyTorch Shape/NaN Forward Hooks

```python
def attach_nan_shape_hooks(model):
    """Attach forward hooks to every leaf module; prints shapes & raises on NaN/Inf.

    Call `[h.remove() for h in handles]` once debugging finishes.
    """
    import torch

    handles = []

    def _make_hook(name: str):
        def _hook(_module, _inputs, output):
            tensors = output if isinstance(output, tuple) else (output,)
            for idx, t in enumerate(tensors):
                if isinstance(t, torch.Tensor):
                    if not torch.isfinite(t).all():
                        raise FloatingPointError(
                            f"NaN/Inf detected in {name}[{idx}] | shape={tuple(t.shape)}"
                        )
                    print(f"[HOOK] {name}[{idx}]: shape={tuple(t.shape)} dtype={t.dtype}")
        return _hook

    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # leaf layers only
            handles.append(module.register_forward_hook(_make_hook(name)))
    return handles
```

### 2.8 Pandas `.pipe()` Inline Debugging

```python
def log_df(df, label: str = ""):
    """Drop-in .pipe() probe showing shape and null count without breaking chaining."""
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}shape={df.shape}, nulls={int(df.isna().sum().sum())}")
    return df

# Quick one-liner when you don't want a helper function:
# df_clean = (
#     df.dropna(subset=["id"])
#       .pipe(lambda d: (print(d.shape), d)[1])
#       .assign(score_norm=lambda d: d["score"] / d["score"].max())
#       .pipe(log_df, label="after_norm")
# )
```

---

## 3. Examples with Expected Outputs

```python
# 1. Self-documenting f-string
batch_size = 32
loss = 0.41289
print(f"{batch_size=}, {loss=:.4f}")

# 2. Capturing traceback without crashing
def boom():
    return 1 / 0

run_safely(boom)

# 3. timer context manager
with timer("sum_squares"):
    total = sum(i * i for i in range(100))
print(f"{total=}")

# 4. Pandas .pipe() one-liner (simulated minimal DataFrame-like printout)
# df.pipe(lambda d: (print(d.shape), d)[1]) -> prints tuple e.g. (1200, 8) and passes df forward.
```

**Expected Output:**
```text
batch_size=32, loss=0.4129
Captured failure:
Traceback (most recent call last):
  File "<stdin>", line 2, in run_safely
  File "<stdin>", line 2, in boom
ZeroDivisionError: division by zero

[TIMER] sum_squares: 0.01 ms
total=328350
```
*(Exact line numbers and elapsed milliseconds vary by machine/run.)*

---

## 4. Practical Real-World / Project Use Cases

- **Debugging `loss = NaN` in PyTorch:** Turn on `attach_nan_shape_hooks(model)` (or `torch.autograd.set_detect_anomaly(True)` for backward pass) to pinpoint the exact layer producing `NaN`/`Inf`.
- **Chained Pandas ETL Silently Dropping Rows:** Insert `.pipe(lambda d: (print(d.shape), d)[1])` between `.merge()`, `.dropna()`, and `.query()` to catch row explosions or collapses immediately.
- **Finding Slow Memory Growth in FastAPI/RAG Workers:** Run `profile_memory_diff()` across 100 requests to spot unbounded lists/caches keeping embeddings in RAM.
- **Reproducing Flaky Train/Eval Bugs:** Lock everything with `seed_everything(42)` before bisecting which commit changed metrics.

---

## 5. Common Mistakes & Solutions

```python
# ❌ Bad: using assert for user/API input validation
# Running `python -O app.py` COMPLETELY STRIPS all assert statements!
assert user_id > 0, "user_id must be positive"

# ✅ Good: raise explicit exceptions for runtime validation; reserve assert for internal invariants/tests
if user_id <= 0:
    raise ValueError(f"user_id must be positive, got {user_id}")
```

```python
# ❌ Bad: bare except swallows KeyboardInterrupt & hides the real bug
try:
    process(item)
except:
    pass

# ✅ Good: catch specific Exception and preserve traceback context
except Exception:
    logger.exception("Failed processing item %s", item_id)
```

```python
# ❌ Bad: using time.time() for micro-benchmarks (coarse & jumps with NTP)
t0 = time.time()

# ✅ Good: time.perf_counter() is monotonic and highest resolution
t0 = time.perf_counter()
```

| Mistake | Fix |
| --- | --- |
| Leaving `breakpoint()` committed in git | Guard with CI grep or `ruff` rule `T100` |
| Printing a 100,000-row dict with `print()` | Use `pprint.pprint(obj, depth=2)` or slice keys |
| Forgetting to remove PyTorch debug hooks | Store `handles` and call `[h.remove() for h in handles]` |
| Treating `torch.autograd.set_detect_anomaly(True)` as prod default | Use only while debugging (significant slowdown) |

---

## 6. When to Use Which Pattern

| Symptom | First Tool to Reach For |
| --- | --- |
| "What exact value did `x` have?" | `f"{x=}"` or `breakpoint()` |
| "Exception vanished or logged poorly" | `traceback.format_exc()` / `logger.exception()` |
| "Why is this script slow?" | `timer()` first, then `cProfile` |
| "RAM grows on every loop/request" | `tracemalloc` snapshot diff |
| "NumPy gave a silent `nan` warning" | `warnings.simplefilter("error", RuntimeWarning)` |
| "PyTorch loss suddenly became `NaN`" | `attach_nan_shape_hooks` + `seed_everything` |
| "Pandas chain returned 0 rows" | `.pipe(lambda d: (print(d.shape), d)[1])` |

---

## 7. Practice Exercises

1. **(Easy) Debug Print Formatter:** Write a quick helper `dbg(name, value)` that prints `type`, `len` (if sized), and truncated `repr` (max 60 chars).
   <details><summary>Solution</summary>

   ```python
   from collections.abc import Sized

   def dbg(name: str, value: object, max_len: int = 60) -> None:
       size_info = f" len={len(value)}" if isinstance(value, Sized) else ""
       preview = repr(value)
       if len(preview) > max_len:
           preview = preview[: max_len - 3] + "..."
       print(f"{name}: {type(value).__name__}{size_info} = {preview}")
   ```
   </details>

2. **(Easy) Replace Dangerous `assert`s:** Refactor `assert isinstance(k, int) and k > 0` into safe production validation.
   <details><summary>Solution</summary>

   ```python
   def validate_top_k(k: int) -> int:
       if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
           raise ValueError(f"k must be a positive int, got {k!r}")
       return k
   ```
   *(Checking `not isinstance(k, bool)` prevents `True` slipping through since `bool` subclasses `int`!)*
   </details>

3. **(Medium) Function Timing Decorator:** Wrap any function with `@timed` using `time.perf_counter()` and `functools.wraps` so metadata is preserved.
   <details><summary>Solution</summary>

   ```python
   import functools, time
   from collections.abc import Callable
   from typing import TypeVar

   T = TypeVar("T")

   def timed(fn: Callable[..., T]) -> Callable[..., T]:
       @functools.wraps(fn)
       def wrapper(*args, **kwargs) -> T:
           t0 = time.perf_counter()
           try:
               return fn(*args, **kwargs)
           finally:
               print(f"[TIMED] {fn.__qualname__}: {(time.perf_counter() - t0) * 1000:.2f} ms")
       return wrapper
   ```
   </details>

4. **(Medium) Catch Silent NumPy Warning:** Write a context-managed call that turns NumPy `divide` by zero into a caught exception showing where it occurred.
   <details><summary>Solution</summary>

   ```python
   import warnings
   import numpy as np

   with warnings.catch_warnings():
       warnings.simplefilter("error", RuntimeWarning)
       try:
           _ = np.array([1.0, 2.0]) / np.array([1.0, 0.0])
       except RuntimeWarning as exc:
           print("Caught:", exc)
   ```
   </details>

5. **(Advanced) Detect Memory Leak Across Repeated Calls:** Use `tracemalloc` to confirm a growing module-level list retains memory across calls while a local list does not.
   <details><summary>Solution</summary>

   ```python
   import tracemalloc

   _LEAK: list[bytes] = []

   def leaky() -> None:
       _LEAK.append(b"x" * 100_000)

   def clean() -> None:
       _tmp = b"x" * 100_000
       _ = len(_tmp)

   tracemalloc.start()
   s0 = tracemalloc.take_snapshot()
   for _ in range(5):
       leaky()
       clean()
   s1 = tracemalloc.take_snapshot()
   tracemalloc.stop()

   for stat in s1.compare_to(s0, "lineno")[:3]:
       print(stat)
   ```
   </details>

---

## 8. Quick Revision Summary

- **Print fast:** `f"{var=}"` and `pprint.pprint(..., depth=3, sort_dicts=False)`.
- **Step live:** `breakpoint()` with `n` (over), `s` (into), `c` (continue), `w` (stack), `pp` (inspect).
- **Log failures:** `traceback.format_exc()` — never use bare `except: pass`.
- **Measure accurately:** `time.perf_counter()` for latency, `tracemalloc` for retained memory.
- **Validation:** `raise ValueError(...)` for runtime inputs; `assert` only for tests/internal invariants.
- **ML debugging:** `seed_everything()`, PyTorch forward hooks for NaN/shape bugs, Pandas `.pipe()` probes.

---

## Related Notes

- [Data Manipulation Patterns](./data_manipulation.md)
- [API and JSON Processing](./api_and_json_processing.md)
- [Exception Handling](../00_Python_Refresher/exception_handling.md)
- [PyTorch Autograd & Gradients](../05_Deep_Learning/autograd_and_gradients.md)
- [Pandas Series and DataFrames](../03_Pandas/series_and_dataframes.md)
- [Common Python Mistakes](../10_Quick_Revision/common_python_mistakes.md)
