# `json`, JSONL, `csv`, and `tomllib`

## 1. Brief Topic Introduction

Structured text serialization sits at the heart of ML evaluation reports, API payloads, LLM fine-tuning datasets (JSONL), tabular exports (CSV), and modern Python configs (TOML). Python's stdlib covers all of them cleanly with zero external dependencies.

> **Python 3.11+ Compatibility Note:** `tomllib` was added to the stdlib in **Python 3.11** (PEP 680) for **read-only** TOML parsing (`load` requires binary mode `"rb"`). For writing TOML, use a third-party package such as `tomli-w`.

---

## 2. Important Syntax

| Format | Core API | Key Options |
| --- | --- | --- |
| **JSON (str)** | `json.loads(s)`, `json.dumps(obj, ...)` | `indent=2`, `ensure_ascii=False`, `sort_keys=True`, `default=fn` |
| **JSON (file)** | `json.load(fp)`, `json.dump(obj, fp, ...)` | Always open with `encoding="utf-8"` |
| **JSONL (stream)** | 1 JSON object per line (`"\n"`-delimited) | `ensure_ascii=False`, **no** `indent`, read line-by-line |
| **CSV (lists)** | `csv.reader(fp)`, `csv.writer(fp)` | Always open with `newline=""` |
| **CSV (dicts)** | `csv.DictReader(fp)`, `csv.DictWriter(fp, fieldnames=...)` | `newline=""`, `encoding="utf-8-sig"` for Excel BOM CSVs |
| **TOML** *(3.11+)* | `tomllib.load(bin_fp)`, `tomllib.loads(s)` | File MUST be opened in binary mode `"rb"` |

---

## 3. Commonly Used Methods & Functions

| Function / Class | Return / Purpose | Gotcha |
| --- | --- | --- |
| `json.dumps(..., ensure_ascii=False)` | Preserves Unicode (Hindi, emoji, accents) | Default is `True` (`\uXXXX` escapes) |
| `json.dumps(..., default=serializer)` | Fallback for non-JSON types (`datetime`, `Path`, `dataclass`) | Only called for unsupported types |
| `json.dumps(..., separators=(",", ":"))` | Compact wire/JSONL format (no extra whitespace) | Smaller payloads for LLM logs/Kafka |
| `csv.DictReader(fp)` | Yields `dict[str, str]` per row | All values are strings — cast manually |
| `csv.DictWriter.writeheader()` | Writes column names row | Not called automatically |
| `writer.writerows(rows)` | Bulk-write rows efficiently | `extrasaction="ignore"` drops extra dict keys |
| `tomllib.load(f)` | Parse `pyproject.toml` / config into `dict` | Read-only; binary mode `"rb"` required |

---

## 4. Syntax Examples with Expected Outputs

### 4.1 `json.dumps` / `json.loads` with Formatting Options

```python
import json

payload = {"model": "gpt-4o", "note": "नमस्ते 🚀", "score": 0.91}
text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
print(text)
print(json.loads(text)["model"])
```

**Expected Output:**
```text
{
  "model": "gpt-4o",
  "note": "नमस्ते 🚀",
  "score": 0.91
}
gpt-4o
```

### 4.2 Custom `default=` Serializer (`datetime`, `Path`, `dataclass`, `set`)

```python
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

def json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, set):
        return sorted(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    raise TypeError(f"Type {type(obj).__name__} is not JSON serializable")

@dataclass
class EvalRun:
    name: str
    tags: set[str]
    artifact: Path
    created_at: datetime

run = EvalRun(
    name="rag-v2",
    tags={"prod", "bm25"},
    artifact=Path("runs/rag-v2/report.json"),
    created_at=datetime(2026, 1, 15, 10, 30, tzinfo=timezone.utc),
)
print(json.dumps(run, default=json_default, sort_keys=True))
```

**Expected Output:**
```text
{"artifact": "runs/rag-v2/report.json", "created_at": "2026-01-15T10:30:00+00:00", "name": "rag-v2", "tags": ["bm25", "prod"]}
```

### 4.3 `csv.reader` / `writer` & `DictReader` / `DictWriter` (`utf-8-sig`)

```python
import csv
from pathlib import Path
import tempfile

rows = [
    {"id": 1, "query": "What is RAG?", "score": 0.95},
    {"id": 2, "query": "Hi, \"agent\"!", "score": 0.88},
]

with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "eval.csv"
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "query", "score"])
        writer.writeheader()
        writer.writerows(rows)

    with p.open("r", encoding="utf-8-sig", newline="") as f:
        loaded = list(csv.DictReader(f))
    print(loaded)
```

**Expected Output:**
```text
[{'id': '1', 'query': 'What is RAG?', 'score': '0.95'}, {'id': '2', 'query': 'Hi, "agent"!', 'score': '0.88'}]
```

### 4.4 `tomllib` Quick Note (Python 3.11+ Built-in)

```python
import tomllib

raw_toml = """
[project]
name = "rag-pipeline"
version = "0.2.0"

[inference]
max_tokens = 1024
temperature = 0.0
"""
cfg = tomllib.loads(raw_toml)
print(cfg["project"]["name"], cfg["inference"]["max_tokens"])

# Reading from file requires binary mode:
# with Path("pyproject.toml").open("rb") as f:
#     data = tomllib.load(f)
```

**Expected Output:**
```text
rag-pipeline 1024
```

---

## 5. Practical Real-World Examples

### 5.1 Streaming JSONL Read/Write for LLM Fine-Tuning Datasets

```python
import json
from pathlib import Path
import tempfile
from typing import Any, Iterable, Iterator

def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count

def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                yield json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{lineno}: {exc}") from exc

samples = [
    {"messages": [{"role": "user", "content": "Define LoRA"}]},
    {"messages": [{"role": "user", "content": "Explain FlashAttention"}]},
]
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "train.jsonl"
    n = write_jsonl(p, samples)
    loaded = [r["messages"][0]["content"] for r in read_jsonl(p)]
    print(n, loaded)
```

**Expected Output:**
```text
2 ['Define LoRA', 'Explain FlashAttention']
```

### 5.2 CSV-to-JSONL Streaming Converter

```python
import csv
import json
from pathlib import Path
import tempfile

def csv_to_jsonl(src_csv: Path, dst_jsonl: Path, float_cols: set[str] = frozenset()) -> int:
    count = 0
    with (
        src_csv.open("r", encoding="utf-8-sig", newline="") as fin,
        dst_jsonl.open("w", encoding="utf-8") as fout,
    ):
        for row in csv.DictReader(fin):
            for col in float_cols:
                if col in row and row[col] != "":
                    row[col] = float(row[col])
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count

with tempfile.TemporaryDirectory() as d:
    c, j = Path(d) / "in.csv", Path(d) / "out.jsonl"
    c.write_text("id,score\nq1,0.92\nq2,0.75\n", encoding="utf-8")
    csv_to_jsonl(c, j, float_cols={"score"})
    print(j.read_text(encoding="utf-8").strip())
```

**Expected Output:**
```text
{"id": "q1", "score": 0.92}
{"id": "q2", "score": 0.75}
```

### 5.3 Tolerant LLM JSON Extractor + Persistence

```python
import json

def parse_json_object(raw: str) -> dict:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object, got {type(data).__name__}")
    return data

print(parse_json_object('{"label": "positive", "confidence": 0.97}'))
```

**Expected Output:**
```text
{'label': 'positive', 'confidence': 0.97}
```

---

## 6. Common Mistakes & Solutions

| ❌ Mistake | Why It Breaks | ✅ Solution |
| --- | --- | --- |
| `open("data.csv", "w")` without `newline=""` | Inserts extra blank lines on Windows / corrupts embedded `\n` fields | Always pass `newline=""` for both `csv` reading and writing |
| Reading Excel UTF-8 CSV with `encoding="utf-8"` | First header becomes `"\ufeffid"` (BOM leaks into key name) | Use `encoding="utf-8-sig"` |
| `json.dump(obj, f)` with `Path` or `datetime` | Raises `TypeError: Object of type Path is not JSON serializable` | Pass a `default=` handler function |
| Loading a multi-GB `.jsonl` with `json.load()` | Fails (`Extra data`) or blows up RAM | Stream line-by-line with `read_jsonl()` generator |
| Writing JSONL with `indent=2` | Breaks the 1-record-per-line invariant | Omit `indent`; use `separators=(",", ":")` |
| `tomllib.load(open("pyproject.toml", "r"))` | `TypeError: File must be opened in binary mode` | Open with `"rb"` |
| Relying on `json.dumps` with `NaN`/`Infinity` | Produces non-standard JSON rejected by JS/strict parsers | Pass `allow_nan=False` to catch bad floats early |
| Using `csv` row values without casting | `"0.95" > "1.0"` evaluates lexicographically as `True` | Cast numeric/bool columns explicitly |

---

## 7. When to Use Each Method

| Need | Best Choice | Why |
| --- | --- | --- |
| Config / structured API response (small) | `json.load` / `json.dump` | Universal, human-readable |
| Huge LLM dataset / append-only event log | **JSONL** (streaming) | O(1) memory, crash-resilient, splittable |
| Excel-compatible tabular export | `csv.DictWriter` + `utf-8-sig` | Preserves UTF-8 and headers in Excel |
| App/project config (`pyproject.toml`) | `tomllib` *(3.11+)* | Built-in, supports comments & dates |
| Strictly validated LLM tool/schema outputs | Pydantic / JSON Schema | Stdlib `json` only parses syntax, not schemas |
| Large columnar analytics (100MB+) | Parquet (`pyarrow` / `polars`) | Compression, types, projection pushdown |

---

## 8. Practice Exercises

1. **(Easy) Canonical JSON Hash:** Write a function returning a deterministic SHA-256 hex digest of a JSON-compatible `dict` regardless of key insertion order.
   <details><summary>Solution</summary>

   ```python
   import hashlib
   import json

   def dict_hash(d: dict) -> str:
       raw = json.dumps(d, sort_keys=True, separators=(",", ":")).encode("utf-8")
       return hashlib.sha256(raw).hexdigest()[:12]

   print(dict_hash({"b": 2, "a": 1}) == dict_hash({"a": 1, "b": 2}))
   # True
   ```
   </details>

2. **(Easy) Safe `default=` Handler:** Extend `json_default` to serialize `Decimal` as `float` and `bytes` as Base64 strings.
   <details><summary>Solution</summary>

   ```python
   import base64
   from decimal import Decimal
   import json

   def enc(obj):
       if isinstance(obj, Decimal):
           return float(obj)
       if isinstance(obj, bytes):
           return base64.b64encode(obj).decode("ascii")
       raise TypeError(f"Unsupported: {type(obj).__name__}")

   print(json.dumps({"price": Decimal("9.50"), "raw": b"hi"}, default=enc))
   # {"price": 9.5, "raw": "aGk="}
   ```
   </details>

3. **(Medium) Filter Corrupted JSONL Lines:** Stream a JSONL string/file, skip malformed lines, count skipped lines, and return valid records where `"tokens" <= 1000`.
   <details><summary>Solution</summary>

   ```python
   import json

   raw = '{"id":1,"tokens":200}\n{bad json\n{"id":2,"tokens":1500}\n{"id":3,"tokens":400}\n'
   valid, skipped = [], 0
   for line in raw.splitlines():
       try:
           rec = json.loads(line)
       except json.JSONDecodeError:
           skipped += 1
           continue
       if rec.get("tokens", 0) <= 1000:
           valid.append(rec["id"])
   print(valid, skipped)
   # [1, 3] 1
   ```
   </details>

4. **(Medium) Shard JSONL Dataset:** Split a list of records into `train_00.jsonl`, `train_01.jsonl`, ... with at most `shard_size` records per file using `itertools` + `json`.
   <details><summary>Solution</summary>

   ```python
   from itertools import islice
   import json
   from pathlib import Path
   import tempfile

   def shard_jsonl(records, out_dir: Path, shard_size: int) -> list[str]:
       it = iter(records)
       names = []
       idx = 0
       while chunk := list(islice(it, shard_size)):
           p = out_dir / f"train_{idx:02d}.jsonl"
           p.write_text("".join(json.dumps(r) + "\n" for r in chunk), encoding="utf-8")
           names.append(p.name)
           idx += 1
       return names

   with tempfile.TemporaryDirectory() as d:
       print(shard_jsonl([{"i": i} for i in range(5)], Path(d), shard_size=2))
       # ['train_00.jsonl', 'train_01.jsonl', 'train_02.jsonl']
   ```
   </details>

5. **(Advanced) Strict NaN-Free Metrics Export:** Dump a dict containing `float("nan")`, catch the error with `allow_nan=False`, replace `NaN`/`Inf` recursively with `None`, and serialize cleanly.
   <details><summary>Solution</summary>

   ```python
   import json
   import math

   def sanitize(obj):
       if isinstance(obj, float) and not math.isfinite(obj):
           return None
       if isinstance(obj, dict):
           return {k: sanitize(v) for k, v in obj.items()}
       if isinstance(obj, list):
           return [sanitize(v) for v in obj]
       return obj

   metrics = {"loss": float("nan"), "scores": [0.9, float("inf")]}
   print(json.dumps(sanitize(metrics), allow_nan=False))
   # {"loss": null, "scores": [0.9, null]}
   ```
   </details>

---

## 9. Quick Revision Summary

- Always pass `encoding="utf-8"` for JSON/JSONL and `encoding="utf-8-sig", newline=""` for Excel-safe CSV.
- Stream huge LLM datasets as **JSONL** (1 compact JSON object per line, no `indent`).
- Use `default=` in `json.dumps` for `datetime`, `Path`, `dataclass`, and `set`; add `allow_nan=False` for strict JSON.
- Cast `csv.DictReader` fields explicitly — every value arrives as `str`.
- Use built-in `tomllib` *(Python 3.11+)* in binary mode `"rb"` to read TOML configs.

## Related Notes

- [pathlib_and_os.md](./pathlib_and_os.md) — Atomic checkpoint/JSON writes and `TemporaryDirectory`
- [itertools.md](./itertools.md) — Streaming batching/sharding helpers for JSONL pipelines
- [typing.md](./typing.md) — Typing parsed JSON dicts with `TypedDict`
- [../06_Generative_AI/structured_outputs_and_tools.md](../06_Generative_AI/structured_outputs_and_tools.md) — Validated LLM JSON tool outputs and schemas
