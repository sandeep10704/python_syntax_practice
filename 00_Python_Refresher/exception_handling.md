# Exception Handling

Robust Python code catches **specific** exceptions at the right boundary, preserves root causes via exception chaining, keeps cleanup deterministic with `finally`/context managers, and adds actionable context rather than swallowing failures.

> **Python 3.11+ note:** Python 3.11 introduced **three** major error-handling upgrades:
> 1. **`ExceptionGroup` & `except*` (PEP 654)** for concurrent/batch tasks raising multiple errors at once.
> 2. **`exc.add_note("...")` (PEP 678)** to attach structured debugging context before re-raising without replacing the exception type.
> 3. **Zero-cost `try` blocks** (no runtime overhead when no exception occurs) and fine-grained error carets pointing directly at the failing sub-expression.

## 1. Important Syntax

| Construct | Syntax | Behavior |
| --- | --- | --- |
| Standard block | `try: ... except ValueError as e: ... else: ... finally: ...` | `else` runs **only** if `try` succeeded; `finally` **always** runs |
| Multi-exception catch | `except (KeyError, ValueError) as e:` | Tuple required (no bare comma!) |
| Re-raise preserving trace | `raise` | Inside `except`, keeps original traceback intact |
| Explicit chaining | `raise ConfigError("bad") from err` | Sets `__cause__`; displays both errors clearly |
| Suppress context | `raise NotFoundError(k) from None` | Hides noisy inner traceback (e.g., internal `KeyError`) |
| Exception notes (3.11+) | `err.add_note(f"row={i}")` | Appends context line(s) printed in traceback `__notes__` |
| ExceptionGroup (3.11+) | `ExceptionGroup("batch", [e1, e2])` | Bundles multiple simultaneous exceptions |
| Partial group match (3.11+) | `except* ValueError as eg:` | Handles matching sub-exceptions; **unmatched propagate** |
| Suppress helper | `with contextlib.suppress(FileNotFoundError):` | Cleaner than `try: ... except ...: pass` |

**Hierarchy anchor:** Catch `Exception`, **never** bare `except:` or `BaseException` — `KeyboardInterrupt`, `SystemExit`, and `GeneratorExit` inherit from `BaseException` directly.

## 2. Commonly Used Built-in Exceptions & Methods

| Exception / Method | Typical Cause / Use |
| --- | --- |
| `ValueError` | Right type, invalid value (e.g., `int("abc")`, negative `lr`) |
| `TypeError` | Wrong type or invalid argument count |
| `KeyError` / `IndexError` | Missing dict key / out-of-range sequence index |
| `AttributeError` | Missing attribute or method on object |
| `FileNotFoundError` / `PermissionError` | OS filesystem failures (`OSError` subclasses) |
| `TimeoutError` / `ConnectionError` | Network/IPC failures (`OSError` subclasses) |
| `RuntimeError` | Catch-all invalid runtime state (don't overuse over specific types) |
| `NotImplementedError` | Abstract/unimplemented branch in base class |
| `exc.add_note(msg)` (3.11+) | Attach string note to `exc.__notes__` |
| `eg.split(cond)` / `eg.subgroup(cond)` (3.11+) | Programmatically partition an `ExceptionGroup` |
| `traceback.format_exception(e)` | Format exception + chain + notes for structured logging |
| `warnings.warn(msg, DeprecationWarning)` | Non-fatal deprecation / heuristic alerts |

## 3. Syntax Examples with Expected Outputs

### `try` / `except` / `else` / `finally` + Chaining (`from e` vs `from None`)

```python
def parse_port(cfg: dict[str, str]) -> int:
    try:
        raw = cfg["port"]
    except KeyError:
        raise ValueError("Missing required config key: 'port'") from None

    try:
        port = int(raw)
    except ValueError as err:
        raise ValueError(f"Invalid port value: {raw!r}") from err
    else:
        return port

for sample in ({}, {"port": "abc"}, {"port": "8080"}):
    try:
        print("OK:", parse_port(sample))
    except ValueError as e:
        print(f"ERR: {e} | cause={type(e.__cause__).__name__}")
```

```text
ERR: Missing required config key: 'port' | cause=NoneType
ERR: Invalid port value: 'abc' | cause=ValueError
OK: 8080
```

### `exc.add_note()` (Python 3.11+, PEP 678)

```python
def parse_row(row_idx: int, raw: str) -> float:
    try:
        return float(raw)
    except ValueError as err:
        err.add_note(f"Failed while parsing row_idx={row_idx}")
        err.add_note(f"raw_input={raw!r}")
        raise

try:
    parse_row(42, "N/A")
except ValueError as e:
    print(e)
    print(e.__notes__)
```

```text
could not convert string to float: 'N/A'
['Failed while parsing row_idx=42', "raw_input='N/A'"]
```

### `ExceptionGroup` & `except*` (Python 3.11+, PEP 654)

```python
def run_batch(items: list[str]) -> None:
    errors: list[Exception] = []
    for item in items:
        if item == "bad_val":
            errors.append(ValueError(f"invalid {item}"))
        elif item == "timeout":
            errors.append(TimeoutError("rpc timed out"))
    if errors:
        raise ExceptionGroup("batch failures", errors)

try:
    try:
        run_batch(["ok", "bad_val", "timeout"])
    except* ValueError as eg:
        print("handled ValueErrors:", [str(e) for e in eg.exceptions])
except* TimeoutError as eg:
    print("handled Timeouts:", [str(e) for e in eg.exceptions])
```

```text
handled ValueErrors: ['invalid bad_val']
handled Timeouts: ['rpc timed out']
```

## 4. Practical Real-World Examples

### Domain Exception Hierarchy for an ML / ETL Pipeline

```python
class PipelineError(Exception):
    """Base exception for all pipeline errors."""

class SchemaError(PipelineError):
    """Input record violates expected schema."""

class TransientBackendError(PipelineError):
    """Retryable upstream/network issue."""

def validate_sample(idx: int, rec: dict[str, object]) -> float:
    if "label" not in rec:
        err = SchemaError("Missing 'label' field")
        err.add_note(f"sample_idx={idx}, keys={sorted(rec.keys())}")
        raise err
    try:
        return float(rec["label"])
    except (TypeError, ValueError) as exc:
        err = SchemaError(f"Bad label: {rec['label']!r}")
        err.add_note(f"sample_idx={idx}")
        raise err from exc

try:
    validate_sample(7, {"text": "hello"})
except SchemaError as e:
    print(f"{type(e).__name__}: {e} | notes={e.__notes__}")
```

```text
SchemaError: Missing 'label' field | notes=["sample_idx=7, keys=['text']"]
```

### Collecting Partial Failures in Concurrent/Batch Jobs with `ExceptionGroup`

```python
def process_records(records: list[dict[str, object]]) -> tuple[list[int], ExceptionGroup | None]:
    results: list[int] = []
    errors: list[Exception] = []
    for i, rec in enumerate(records):
        try:
            results.append(int(rec["x"]))
        except (KeyError, ValueError, TypeError) as err:
            err.add_note(f"record_index={i}")
            errors.append(err)
    return results, ExceptionGroup("record parse errors", errors) if errors else None

ok, eg = process_records([{"x": "10"}, {"x": "oops"}, {}, {"x": "3"}])
print("ok:", ok)
if eg:
    print("failed:", [(type(e).__name__, e.__notes__) for e in eg.exceptions])
```

```text
ok: [10, 3]
failed: [('ValueError', ['record_index=1']), ('KeyError', ['record_index=2'])]
```

### Clean Idempotent Cleanup with `contextlib.suppress`

```python
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as td:
    stale = Path(td) / "old.lock"
    with suppress(FileNotFoundError):
        stale.unlink()
    print("cleanup completed without noise")
```

```text
cleanup completed without noise
```

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Fix | Why |
| --- | --- | --- |
| `except:` (bare except) | `except SpecificError:` (or `Exception` at top boundary) | Bare `except:` catches `KeyboardInterrupt` & `SystemExit` |
| `except Exception: pass` | Log/handle explicitly or use `suppress(SpecificErr)` | Silently hides real bugs (`NameError`, `TypeError`, OOM) |
| `except ValueError, TypeError:` | `except (ValueError, TypeError):` | Unparenthesized syntax is a `SyntaxError` in Python 3 |
| Huge `try:` block wrapping unrelated code | Keep `try:` minimal; put success path in `else:` | Avoids accidentally catching exceptions from downstream logic |
| `return val` inside `finally:` | Never `return`/`break` in `finally:` | Silently **discards** any active exception propagating upward |
| `raise CustomErr(str(e))` | `raise CustomErr("msg") from e` | Preserves original exception type & traceback chain |
| `assert user_id > 0` for API validation | `if user_id <= 0: raise ValueError(...)` | `python -O` strips all `assert` statements |
| Mixing `except` and `except*` in one `try` | Use all `except*` or separate nested `try` blocks | Mixing them is a `SyntaxError` in Python 3.11+ |

## 6. When to Use Each Method

| Need | Prefer | Avoid |
| --- | --- | --- |
| Expected missing key / file in simple flow | `d.get()` / `suppress(FileNotFoundError)` | Verbose `try/except: pass` |
| Add row/request context without altering error type | `err.add_note(...)` + bare `raise` (3.11+) | Re-wrapping in `RuntimeError(f"... {err}")` |
| Translate internal error into domain API error | `raise DomainError(...) from err` | Swallowing `__cause__` |
| Hide noisy internal implementation error | `raise DomainError(...) from None` | Exposing raw DB/dict internals |
| Multiple concurrent / batch failures | `ExceptionGroup` + `except*` (3.11+) | Returning only the first error and dropping the rest |
| Validate inputs at runtime / API boundaries | Explicit `if ...: raise ValueError(...)` | `assert` (disabled by `-O`) |
| Guaranteed teardown of files / locks / connections | `with` / `ExitStack` | Manual `try/finally` everywhere |

## 7. Practice Exercises

1. **Easy — Minimal `try`/`else` Division:** Write `safe_div(a, b)` that catches `ZeroDivisionError` (returns `None`), validates numeric types via `TypeError`, and computes `round(a / b, 4)` inside `else:` only when safe.
   <details><summary>Solution</summary>

   ```python
   def safe_div(a: float, b: float) -> float | None:
       try:
           result = a / b
       except ZeroDivisionError:
           return None
       else:
           return round(result, 4)

   print(safe_div(10, 4), safe_div(10, 0))  # 2.5 None
   ```
   </details>

2. **Easy — Why `finally: return` Is Dangerous:** Predict and fix what `def f(): try: 1/0 finally: return "ok"` returns.
   <details><summary>Solution</summary>

   ```python
   # It silently swallows ZeroDivisionError and returns "ok"!
   def bad():
       try:
           1 / 0
       finally:
           return "ok"

   def good():
       try:
           return 1 / 0
       finally:
           pass  # cleanup only, never return

   print(bad())  # ok
   ```
   </details>

3. **Medium — Enrich Exceptions with `add_note`:** Write `load_positive_ints(values: list[str]) -> list[int]` that re-raises `ValueError` after attaching the failing index and value via `add_note`.
   <details><summary>Solution</summary>

   ```python
   def load_positive_ints(values: list[str]) -> list[int]:
       out: list[int] = []
       for i, raw in enumerate(values):
           try:
               n = int(raw)
               if n <= 0:
                   raise ValueError("must be positive")
           except ValueError as err:
               err.add_note(f"index={i}, raw={raw!r}")
               raise
           out.append(n)
       return out

   try:
       load_positive_ints(["5", "-2", "9"])
   except ValueError as e:
       print(e, e.__notes__)  # must be positive ["index=1, raw='-2'"]
   ```
   </details>

4. **Medium — Domain Error Chaining (`from err` vs `from None`):** Wrap a dict lookup + float conversion so missing key hides `KeyError` (`from None`), while bad float preserves `ValueError` (`from err`).
   <details><summary>Solution</summary>

   ```python
   class ConfigError(Exception):
       pass

   def get_float(cfg: dict[str, object], key: str) -> float:
       try:
           val = cfg[key]
       except KeyError:
           raise ConfigError(f"missing {key!r}") from None
       try:
           return float(val)
       except (TypeError, ValueError) as err:
           raise ConfigError(f"invalid float for {key!r}: {val!r}") from err

   for c in ({}, {"lr": "bad"}, {"lr": "0.01"}):
       try:
           print(get_float(c, "lr"))
       except ConfigError as e:
           print("ConfigError:", e, "| cause:", type(e.__cause__).__name__)
   # ConfigError: missing 'lr' | cause: NoneType
   # ConfigError: invalid float for 'lr': 'bad' | cause: ValueError
   # 0.01
   ```
   </details>

5. **Advanced — Partitioning `ExceptionGroup` with `.split()`:** Given an `ExceptionGroup`, separate retryable (`TimeoutError`, `ConnectionError`) errors from fatal errors using `eg.split(...)`.
   <details><summary>Solution</summary>

   ```python
   eg = ExceptionGroup("mixed", [TimeoutError("t1"), ValueError("v1"), ConnectionError("c1")])
   retryable, fatal = eg.split((TimeoutError, ConnectionError))
   print("retryable:", [str(e) for e in retryable.exceptions])
   print("fatal:", [str(e) for e in fatal.exceptions])
   # retryable: ['t1', 'c1']
   # fatal: ['v1']
   ```
   </details>

6. **Advanced — Selective `except*` Re-raising Unmatched Errors:** Write a handler that consumes `KeyError` sub-exceptions from an `ExceptionGroup` while proving unmatched `RuntimeError`s continue propagating.
   <details><summary>Solution</summary>

   ```python
   def run():
       raise ExceptionGroup("jobs", [KeyError("k1"), RuntimeError("boom")])

   try:
       try:
           run()
       except* KeyError as eg:
           print("ignored keys:", [str(e) for e in eg.exceptions])
   except* RuntimeError as eg:
       print("escalated:", [str(e) for e in eg.exceptions])
   # ignored keys: ["'k1'"]
   # escalated: ['boom']
   ```
   </details>

## 8. Quick Revision Summary

- Catch **specific** `Exception` subclasses; never use bare `except:` or `return` inside `finally:`.
- Keep `try:` minimal and move success-only logic into `else:`.
- Use `raise ... from err` to chain causes, `from None` to hide internal noise, and bare `raise` to preserve tracebacks.
- Use Python 3.11+ `err.add_note()` to enrich errors in place and `ExceptionGroup` / `except*` for multi-error batch/async code.
- Never rely on `assert` for production validation (`python -O` strips asserts).

## Related Notes

- [oop.md](./oop.md)
- [iterators_generators_decorators.md](./iterators_generators_decorators.md)
- [file_handling.md](./file_handling.md)
- [../10_Quick_Revision/python_one_page_cheatsheet.md](../10_Quick_Revision/python_one_page_cheatsheet.md)
