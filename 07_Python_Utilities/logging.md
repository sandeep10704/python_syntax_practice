# `logging` — Production Logging, Structured JSON & `dictConfig`

## 1. Brief Topic Introduction

`print()` mixes diagnostics with stdout, lacks severity levels, timestamps, or module context, and cannot be filtered without editing code. Python's `logging` module provides hierarchical loggers, pluggable handlers (console, rotating files), lazy formatting, exception tracebacks, and structured JSON output for ML pipelines and LLM services.

> **Python 3.11+ Compatibility Note:** Standard `logging` and `logging.config.dictConfig` are stable across Python 3.11+. **Library rule:** libraries call `logging.getLogger(__name__)` and optionally attach a `NullHandler` — only the **application entrypoint** configures handlers/levels.

---

## 2. Important Syntax & Levels

| Level | Numeric Value | When to Use |
| --- | --- | --- |
| `DEBUG` | `10` | Detailed diagnostics (prompts, tensor shapes, SQL queries) |
| `INFO` | `20` | Lifecycle milestones (job started, checkpoint saved, batch done) |
| `WARNING` | `30` | Unexpected but recoverable (retry triggered, fallback model used) |
| `ERROR` | `40` | Operation failed (request errored, record dropped) |
| `CRITICAL` | `50` | Process-fatal failure (missing credentials, unrecoverable OOM) |

| Pattern | Purpose |
| --- | --- |
| `logger = logging.getLogger(__name__)` | Module-scoped logger obeying package hierarchy |
| `logger.info("step=%d loss=%.4f", step, loss)` | **Lazy `%` formatting** (skipped if `INFO` is disabled) |
| `logger.exception("Failed batch %s", batch_id)` | Logs at `ERROR` **plus full traceback** inside `except` |
| `logger.error("msg", exc_info=True)` | Equivalent to `logger.exception("msg")` |
| `logger.info("ok", extra={"req_id": "abc"})` | Attach structured metadata fields to `LogRecord` |
| `logging.getLogger("httpx").setLevel(logging.WARNING)` | Silence noisy third-party HTTP/SDK loggers |

---

## 3. Commonly Used Classes & Functions

| Component | Module | Role |
| --- | --- | --- |
| `getLogger(name)` | `logging` | Fetch/create named logger in hierarchy |
| `basicConfig(...)` | `logging` | Quick one-liner setup for scripts (no-op if root already has handlers!) |
| `StreamHandler(stream)` | `logging` | Write logs to `sys.stderr` (default) or `sys.stdout` |
| `FileHandler(path, encoding="utf-8")` | `logging` | Append logs to a single file |
| `RotatingFileHandler(path, maxBytes=..., backupCount=...)` | `logging.handlers` | Rotate log files by size (prevents disk-full crashes) |
| `Formatter(fmt, datefmt=...)` | `logging` | Format `LogRecord` into text or JSON |
| `dictConfig(config)` | `logging.config` | Declarative production logging configuration |

---

## 4. Syntax Examples with Expected Outputs

### 4.1 Quick Script Setup (`basicConfig`) & Lazy Formatting

```python
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
    force=True,  # override any prior root handler in notebooks/tests
)

logger = logging.getLogger("trainer")
logger.debug("skipped at INFO level: %s", "huge tensor")
logger.info("epoch=%d loss=%.3f", 3, 0.2417)
logger.warning("retrying api call (%d/%d)", 1, 3)
```

**Expected Output (timestamp varies):**
```text
12:00:00 | INFO    | trainer | epoch=3 loss=0.242
12:00:00 | WARNING | trainer | retrying api call (1/3)
```

### 4.2 Exception Tracebacks (`logger.exception`)

```python
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s", stream=sys.stdout, force=True)
logger = logging.getLogger(__name__)

def divide(a: int, b: int) -> None:
    try:
        _ = a / b
    except ZeroDivisionError:
        logger.exception("Division failed for a=%d, b=%d", a, b)

divide(10, 0)
```

**Expected Output:**
```text
ERROR | Division failed for a=10, b=0
Traceback (most recent call last):
  ...
ZeroDivisionError: division by zero
```

### 4.3 `RotatingFileHandler`

```python
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import tempfile

with tempfile.TemporaryDirectory() as d:
    log_path = Path(d) / "app.log"
    handler = RotatingFileHandler(log_path, maxBytes=1024, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))

    log = logging.getLogger("rot_demo")
    log.setLevel(logging.INFO)
    log.propagate = False
    log.handlers.clear()
    log.addHandler(handler)

    log.info("service ready")
    handler.close()
    print(log_path.read_text(encoding="utf-8").strip())
```

**Expected Output:**
```text
INFO:rot_demo:service ready
```

---

## 5. Practical Real-World Examples

### 5.1 Structured JSON Formatter (Observability / LLM Inference Services)

```python
from datetime import datetime, timezone
import json
import logging
import sys

_STANDARD_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__)

class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for k, v in record.__dict__.items():
            if k not in _STANDARD_ATTRS and not k.startswith("_"):
                payload[k] = v
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)

handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
svc_log = logging.getLogger("rag.api")
svc_log.setLevel(logging.INFO)
svc_log.propagate = False
svc_log.handlers = [handler]

svc_log.info("llm call done", extra={"req_id": "r-42", "model": "gpt-4o-mini", "tokens": 318})
```

**Expected Output (timestamp varies):**
```text
{"ts": "2026-12-23T06:30:00+00:00", "level": "INFO", "logger": "rag.api", "msg": "llm call done", "req_id": "r-42", "model": "gpt-4o-mini", "tokens": 318}
```

### 5.2 Production `dictConfig` + Silencing Noisy Third-Party Loggers

```python
import logging
import logging.config

def configure_logging(log_file: str = "app.log", level: str = "INFO") -> None:
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "console": {
                    "format": "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                    "datefmt": "%Y-%m-%d %H:%M:%S",
                },
            },
            "handlers": {
                "stdout": {
                    "class": "logging.StreamHandler",
                    "formatter": "console",
                    "stream": "ext://sys.stdout",
                },
                "file": {
                    "class": "logging.handlers.RotatingFileHandler",
                    "formatter": "console",
                    "filename": log_file,
                    "maxBytes": 10 * 1024 * 1024,
                    "backupCount": 5,
                    "encoding": "utf-8",
                },
            },
            "root": {
                "level": level,
                "handlers": ["stdout", "file"],
            },
            "loggers": {
                # Suppress verbose HTTP / SDK debug chatter
                "httpx": {"level": "WARNING"},
                "httpcore": {"level": "WARNING"},
                "urllib3": {"level": "WARNING"},
                "openai": {"level": "WARNING"},
            },
        }
    )

# Usage at app entrypoint only:
# configure_logging(log_file="logs/pipeline.log", level="INFO")
print(logging.getLogger("httpx").name)
```

**Expected Output:**
```text
httpx
```

---

## 6. Common Mistakes & Solutions

| ❌ Mistake | Why It Breaks | ✅ Solution |
| --- | --- | --- |
| `logger.info(f"payload={expensive_dump(x)}")` | Eagerly evaluates `expensive_dump(x)` even when `INFO` is disabled | Use lazy `%`: `logger.info("payload=%s", obj)` or guard `if logger.isEnabledFor(logging.DEBUG):` |
| Using `print()` inside libraries or workers | Cannot filter by level, lacks module/timestamps, breaks JSON log collectors | Use `logger = logging.getLogger(__name__)` |
| Calling `logging.basicConfig()` inside a module | No-op if root already configured, or hijacks host app logging | Only configure logging once at entrypoint via `dictConfig` |
| `except Exception as e: logger.error(str(e))` | Loses the stack trace and line number | Use `logger.exception("Context here")` |
| `disable_existing_loggers: True` (the `dictConfig` default!) | Silently mutes loggers created at import time before `dictConfig` runs | Always set `"disable_existing_loggers": False` |
| Attaching handlers inside a loop without checking | Duplicates every log line N times | Configure handlers once (or set `propagate = False` on isolated loggers) |
| Logging raw prompts, API keys, or PII | Security/compliance leak | Mask secrets/PII (see [regex.md](./regex.md)) before logging |
| Using unbounded `FileHandler` in long-running services | Fills up disk | Use `RotatingFileHandler` or `TimedRotatingFileHandler` |

---

## 7. When to Use Each Level / Handler

| Decision | Choice | Notes |
| --- | --- | --- |
| Print diagnostic in local dev only | `logger.debug(...)` | Off in prod unless debugging |
| Track normal pipeline progress | `logger.info(...)` | Concise, structured key=value or JSON |
| Recoverable retry / degraded mode | `logger.warning(...)` | Actionable but didn't fail the task |
| Failed request / bad record in `except` | `logger.exception(...)` | Captures full traceback automatically |
| Container / Kubernetes / Cloud Run | `StreamHandler` (JSON to stdout/stderr) | Log collector handles rotation |
| Standalone VM / CLI tool | `RotatingFileHandler` | Bounded disk usage |
| App with multiple modules & noisy deps | `dictConfig` (`disable_existing_loggers: False`) | Centralized, auditable config |

---

## 8. Practice Exercises

1. **(Easy) Lazy Guard:** Rewrite `logger.debug(f"tokens={encode(text)}")` so `encode(text)` never executes when `DEBUG` is disabled.
   <details><summary>Solution</summary>

   ```python
   import logging

   logger = logging.getLogger("demo")
   if logger.isEnabledFor(logging.DEBUG):
       logger.debug("tokens=%s", "encoded_value")
   print("checked:", logger.isEnabledFor(logging.DEBUG))
   # checked: False
   ```
   </details>

2. **(Easy) Suppress Noisy Loggers:** Write a 3-line helper `quiet_loggers(names)` that sets each listed logger's level to `logging.WARNING`.
   <details><summary>Solution</summary>

   ```python
   import logging

   def quiet_loggers(names: list[str]) -> None:
       for name in names:
           logging.getLogger(name).setLevel(logging.WARNING)

   quiet_loggers(["httpx", "urllib3"])
   print(logging.getLogger("httpx").level == logging.WARNING)
   # True
   ```
   </details>

3. **(Medium) Redacting Filter:** Write a `logging.Filter` subclass that replaces `sk-[A-Za-z0-9]+` with `sk-***` in every emitted log message.
   <details><summary>Solution</summary>

   ```python
   import logging
   import re

   class SecretFilter(logging.Filter):
       _pat = re.compile(r"sk-[A-Za-z0-9]+")

       def filter(self, record: logging.LogRecord) -> bool:
           record.msg = self._pat.sub("sk-***", record.getMessage())
           record.args = ()
           return True

   rec = logging.LogRecord("app", logging.INFO, "", 0, "key=%s", ("sk-abc123",), None)
   SecretFilter().filter(rec)
   print(rec.getMessage())
   # key=sk-***
   ```
   </details>

4. **(Medium) Logger Hierarchy Check:** Create `"ml"`, `"ml.data"`, and `"ml.train"`, set `"ml"` to `INFO`, and show how child loggers inherit the effective level via `getEffectiveLevel()`.
   <details><summary>Solution</summary>

   ```python
   import logging

   logging.getLogger("ml").setLevel(logging.INFO)
   print(
       logging.getLogger("ml.data").getEffectiveLevel() == logging.INFO,
       logging.getLogger("ml.train").getEffectiveLevel() == logging.INFO,
   )
   # True True
   ```
   </details>

5. **(Advanced) Timing Context Manager:** Write a `@contextmanager` `log_step(logger, name)` that logs `INFO` on completion with elapsed ms, or `ERROR` with traceback (`logger.exception`) on failure before re-raising.
   <details><summary>Solution</summary>

   ```python
   from contextlib import contextmanager
   import logging
   import sys
   import time

   @contextmanager
   def log_step(logger: logging.Logger, name: str):
       t0 = time.perf_counter()
       try:
           yield
       except Exception:
           logger.exception("step=%s status=failed", name)
           raise
       else:
           ms = (time.perf_counter() - t0) * 1000
           logger.info("step=%s status=ok elapsed_ms=%.1f", name, ms)

   logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s", stream=sys.stdout, force=True)
   with log_step(logging.getLogger("pipe"), "embed"):
       _ = sum(range(100))
   # INFO | step=embed status=ok elapsed_ms=...
   ```
   </details>

---

## 9. Quick Revision Summary

- Always instantiate per-module loggers with `logging.getLogger(__name__)`.
- Use lazy `%` formatting (`logger.info("x=%s", x)`), not eager f-strings, on hot paths.
- Use `logger.exception(...)` inside `except` blocks to keep full tracebacks.
- Configure apps once with `logging.config.dictConfig(..., disable_existing_loggers=False)`.
- Use JSON formatters in production services and `RotatingFileHandler` for local files.
- Silence noisy SDKs (`httpx`, `httpcore`, `urllib3`, `openai`) by setting their level to `WARNING`.

## Related Notes

- [pathlib_and_os.md](./pathlib_and_os.md) — Managing log directories and file paths
- [regex.md](./regex.md) — Parsing log files and scrubbing secrets/PII in log filters
- [json_and_csv.md](./json_and_csv.md) — JSON serialization used in structured logging
- [../08_Practical_Coding_Patterns/](../08_Practical_Coding_Patterns/) — Production observability and error-handling patterns
