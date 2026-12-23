# File Handling

Modern Python file I/O combines `pathlib.Path`, explicit UTF-8 encoding, context managers (`with`), atomic temp-file replacement, and lazy streaming for large datasets. For filesystem traversal, path manipulation, and `os` utilities, cross-link to [../07_Python_Utilities/pathlib_and_os.md](../07_Python_Utilities/pathlib_and_os.md).

> **Python 3.11+ note:** Python **3.11** added **`tomllib`** in the standard library (read-only TOML parser — open in binary mode `"rb"`!). Also pass `encoding="utf-8"` explicitly on every text `open()` / `read_text()` / `write_text()` call to avoid cross-platform locale bugs.

## 1. Important Syntax

| Construct | Syntax | Notes |
| --- | --- | --- |
| Text read (always UTF-8) | `with path.open("r", encoding="utf-8") as f:` | Auto-closes even on exception |
| Whole-file shortcuts | `path.read_text(encoding="utf-8")` / `write_text(...)` | Great for small configs/prompts only |
| Binary mode | `with path.open("rb") as f:` | Required for images, weights, `pickle`, **`tomllib`** |
| Exclusive create | `path.open("x", encoding="utf-8")` | Fails with `FileExistsError` if file already exists (safe against races) |
| Append mode | `path.open("a", encoding="utf-8")` | Writes always land at EOF (JSONL/logs) |
| CSV safe open | `path.open("w", encoding="utf-8", newline="")` | Required by `csv` module so `\r\n` isn't doubled |
| Lazy line stream | `for line in f:` | Reads incrementally; $O(1)$ RAM even on multi-GB files |
| Fixed-chunk binary read | `while chunk := f.read(65536):` | Standard streaming pattern for hashing / uploads |
| TOML read (3.11+) | `data = tomllib.load(f)` | `f` **must** be opened `"rb"`; read-only (no `dump`) |

## 2. Commonly Used Methods & Stdlib Helpers

| API | Signature | Purpose |
| --- | --- | --- |
| `Path.read_text` / `write_text` | `p.read_text(encoding="utf-8")` | One-shot small text read/write |
| `Path.read_bytes` / `write_bytes` | `p.write_bytes(data)` | One-shot binary read/write |
| `f.read(size=-1)` | `f.read(4096)` | Reads up to `size` chars (text) or bytes (binary) |
| `f.readline()` | `f.readline()` | Single line including `\n` (`""` at EOF) |
| `f.tell()` / `f.seek(offset)` | `f.seek(0)` | Current position / jump cursor |
| `f.flush()` / `os.fsync(f.fileno())` | Flush user buffer → OS page cache → disk | Needed for crash-safe checkpoints |
| `json.load` / `json.dump` | `json.dump(obj, f, indent=2, default=str)` | Stream JSON file; `default=` handles `Path`/`datetime` |
| `json.loads` / `json.dumps` | `json.dumps(rec, ensure_ascii=False)` | Fast string conversion (great for JSONL) |
| `csv.DictReader` / `DictWriter` | `DictWriter(f, fieldnames=cols)` | Header-mapped CSV I/O (remember `newline=""`) |
| `tomllib.load` / `loads` | `tomllib.loads(text)` | Built-in TOML 1.0 parser (**Python 3.11+**) |
| `tempfile.TemporaryDirectory` | `with TemporaryDirectory() as td:` | Auto-cleaned scratch directory |
| `tempfile.NamedTemporaryFile` | `NamedTemporaryFile(dir=p.parent, delete=False)` | Stage atomic writes on same filesystem |
| `Path.replace(target)` | `tmp.replace(dest)` | Atomic rename/overwrite on POSIX & Windows |
| `shutil.copy2` | `shutil.copy2(src, dst)` | Copies file **and** metadata/timestamps |

## 3. Syntax Examples with Expected Outputs

### `Path` + `json` + `tomllib` (Python 3.11+) in a Temp Directory

```python
import json
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as td:
    root = Path(td)

    # 1. Parse TOML (Python 3.11+ stdlib, binary mode required)
    pyproject = root / "pyproject.toml"
    pyproject.write_text('[project]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    with pyproject.open("rb") as f:
        meta = tomllib.load(f)
    print(meta["project"])

    # 2. Write & read JSON with custom serializer fallback
    out = root / "run.json"
    payload = {"name": meta["project"]["name"], "artifact": root / "model.pt"}
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, default=str)

    loaded = json.loads(out.read_text(encoding="utf-8"))
    print(sorted(loaded.keys()), loaded["name"])
```

```text
{'name': 'demo', 'version': '0.1.0'}
['artifact', 'name'] demo
```

### Streaming Chunked SHA-256 Hash (`walrus` + binary read)

```python
import hashlib
import io

data = b"model-weights-" * 500
h_chunked = hashlib.sha256()
buf = io.BytesIO(data)
while chunk := buf.read(1024):
    h_chunked.update(chunk)

digest = h_chunked.hexdigest()
print(len(digest), digest == hashlib.sha256(data).hexdigest())
```

```text
64 True
```

### In-Memory CSV Round-Trip (`newline=""` convention)

```python
import csv
import io

buf = io.StringIO(newline="")
rows = [{"id": "1", "metric": "0.91"}, {"id": "2", "metric": "0.95"}]
writer = csv.DictWriter(buf, fieldnames=["id", "metric"], lineterminator="\n")
writer.writeheader()
writer.writerows(rows)

buf.seek(0)
print(list(csv.DictReader(buf)))
```

```text
[{'id': '1', 'metric': '0.91'}, {'id': '2', 'metric': '0.95'}]
```

## 4. Practical Real-World Examples

### Atomic Write (Never Corrupt Live Configs or Checkpoints on Crash)

```python
import os
import tempfile
from pathlib import Path

def atomic_write_text(dest: Path, content: str, encoding: str = "utf-8") -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        tmp_path.replace(dest)  # atomic on same filesystem
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

with tempfile.TemporaryDirectory() as td:
    cfg = Path(td) / "configs" / "train.json"
    atomic_write_text(cfg, '{"lr": 0.001}\n')
    print(cfg.read_text(encoding="utf-8").strip())
```

```text
{"lr": 0.001}
```

### Lazy JSONL Streaming Filter (Dataset / Eval Pipeline)

```python
import json
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

def iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line := line.strip():
                yield json.loads(line)

def filter_jsonl(src: Path, dst: Path, min_score: float) -> int:
    kept = 0
    with dst.open("w", encoding="utf-8") as out:
        for rec in iter_jsonl(src):
            if rec.get("score", 0.0) >= min_score:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
    return kept

with TemporaryDirectory() as td:
    src = Path(td) / "raw.jsonl"
    dst = Path(td) / "clean.jsonl"
    src.write_text('{"id": 1, "score": 0.4}\n{"id": 2, "score": 0.9}\n', encoding="utf-8")
    n = filter_jsonl(src, dst, min_score=0.7)
    print(n, dst.read_text(encoding="utf-8").strip())
```

```text
1 {"id": 2, "score": 0.9}
```

### Reading `pyproject.toml` Safely (Python 3.11+ `tomllib`)

```python
import tomllib

raw = """
[project]
name = "rag-service"
requires-python = ">=3.11"
dependencies = ["httpx>=0.27"]
"""
cfg = tomllib.loads(raw)
print(cfg["project"]["name"], cfg["project"]["dependencies"])
```

```text
rag-service ['httpx>=0.27']
```

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Fix | Why |
| --- | --- | --- |
| `f = open("a.txt"); data = f.read()` | `with Path("a.txt").open(encoding="utf-8") as f:` | Exceptions skip `f.close()`, leaking file descriptors |
| Omitting `encoding="utf-8"` | Always pass `encoding="utf-8"` | Defaults to OS locale (e.g., `cp1252` on Windows), crashing on Unicode |
| `for line in f.read().splitlines():` on 5 GB file | `for line in f:` | `f.read()` loads the entire file into RAM (OOM) |
| `open("data.csv", "w")` without `newline=""` | `open("data.csv", "w", encoding="utf-8", newline="")` | Causes extra blank rows between records on Windows |
| `tomllib.load(open("pyproject.toml", "r"))` | Open with `"rb"` | `tomllib.load()` requires a **binary** stream |
| `pickle.load(untrusted_file)` | Use `json`, `safetensors`, or `msgpack` | `pickle` executes arbitrary code on load (RCE vulnerability) |
| Overwriting live state with `open(dest, "w")` | Write temp file in same dir → `tmp.replace(dest)` | Crash mid-write truncates and corrupts the live file |
| `json.dumps({"p": Path("x")})` | Pass `default=str` or custom encoder | `Path`, `datetime`, `set` are not JSON-serializable |
| Reading a file right after `f.write()` without `seek(0)` | Call `f.seek(0)` or reopen | Cursor is already at EOF, returning `""` |

## 6. When to Use Each Method

| Need | Best Tool | Avoid |
| --- | --- | --- |
| Small text config / prompt | `Path.read_text(encoding="utf-8")` | Manual `open` + `read` + `close` |
| Multi-GB logs / datasets | `for line in f:` / JSONL generator | `f.read()` or `f.readlines()` |
| Crash-safe config / checkpoint update | Temp file + `fsync` + `Path.replace()` | Direct `mode="w"` overwrite |
| Read `pyproject.toml` / TOML config (3.11+) | `tomllib.load(fp_rb)` | Hand-parsing or third-party dep |
| Tabular text with commas/quotes | `csv.DictReader` / `DictWriter` (`newline=""`) | Naive `line.split(",")` |
| Structured untrusted data interchange | `json` / JSONL | `pickle` (arbitrary code execution) |
| Temporary scratch dirs in tests/ETL | `tempfile.TemporaryDirectory` | Writing to hardcoded `/tmp/foo` |

## 7. Practice Exercises

1. **Easy — Count Non-Empty Lines Lazily:** Write `count_non_empty(path: Path) -> int` without reading the whole file into memory.
   <details><summary>Solution</summary>

   ```python
   from pathlib import Path

   def count_non_empty(path: Path) -> int:
       with path.open("r", encoding="utf-8") as f:
           return sum(1 for line in f if line.strip())
   ```
   </details>

2. **Easy — Safe Create-Once Marker File:** Write `create_lock(path: Path) -> bool` that creates an empty lock file using mode `"x"` and returns `False` if it already exists.
   <details><summary>Solution</summary>

   ```python
   from pathlib import Path

   def create_lock(path: Path) -> bool:
       try:
           with path.open("x", encoding="utf-8") as f:
               f.write("")
           return True
       except FileExistsError:
           return False
   ```
   </details>

3. **Medium — Tail Last `n` Lines Memory-Efficiently:** Return the last `n` lines of a file using `collections.deque(maxlen=n)`.
   <details><summary>Solution</summary>

   ```python
   from collections import deque
   from pathlib import Path

   def tail(path: Path, n: int) -> list[str]:
       with path.open("r", encoding="utf-8") as f:
           return [line.rstrip("\n") for line in deque(f, maxlen=n)]
   ```
   </details>

4. **Medium — JSONL Aggregator:** Given a JSONL file of `{"model": str, "latency_ms": float}`, compute average latency per model in one streaming pass.
   <details><summary>Solution</summary>

   ```python
   import json
   from collections import defaultdict
   from pathlib import Path

   def avg_latency(path: Path) -> dict[str, float]:
       totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
       with path.open("r", encoding="utf-8") as f:
           for line in f:
               if not (line := line.strip()):
                   continue
               rec = json.loads(line)
               acc = totals[rec["model"]]
               acc[0] += rec["latency_ms"]
               acc[1] += 1
       return {m: round(s / c, 2) for m, (s, c) in totals.items()}
   ```
   </details>

5. **Advanced — Atomic JSON Writer Helper:** Implement `atomic_write_json(path: Path, obj: object)` handling `Path`/`set` cleanly via `default=` and rolling back the temp file on any serialization error.
   <details><summary>Solution</summary>

   ```python
   import json
   import os
   import tempfile
   from pathlib import Path

   def _default(o: object):
       if isinstance(o, Path):
           return str(o)
       if isinstance(o, set):
           return sorted(o)
       raise TypeError(f"Not JSON serializable: {type(o).__name__}")

   def atomic_write_json(path: Path, obj: object) -> None:
       path.parent.mkdir(parents=True, exist_ok=True)
       fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
       tmp = Path(tmp_name)
       try:
           with os.fdopen(fd, "w", encoding="utf-8") as f:
               json.dump(obj, f, indent=2, default=_default)
               f.write("\n")
               f.flush()
               os.fsync(f.fileno())
           tmp.replace(path)
       except BaseException:
           tmp.unlink(missing_ok=True)
           raise
   ```
   </details>

6. **Advanced — Streaming File Checksum Verification:** Write `verify_sha256(path: Path, expected_hex: str) -> bool` reading in 64 KiB binary chunks and comparing digests in constant time (`hmac.compare_digest`).
   <details><summary>Solution</summary>

   ```python
   import hashlib
   import hmac
   from pathlib import Path

   def verify_sha256(path: Path, expected_hex: str) -> bool:
       h = hashlib.sha256()
       with path.open("rb") as f:
           while chunk := f.read(65536):
               h.update(chunk)
       return hmac.compare_digest(h.hexdigest(), expected_hex.lower())
   ```
   </details>

## 8. Quick Revision Summary

- Always wrap file handles in `with`, always specify `encoding="utf-8"`, and use `newline=""` for `csv`.
- Use `tomllib` (Python 3.11+ stdlib) in binary mode `"rb"` to read TOML files.
- Stream large files line-by-line or in fixed binary chunks (`while chunk := f.read(65536):`).
- Never overwrite critical files directly with `"w"`; write to a same-directory temp file, `fsync`, and `Path.replace()`.
- Never call `pickle.load()` on untrusted inputs; prefer JSON/JSONL or safe tensor formats.

## Related Notes

- [strings.md](./strings.md)
- [iterators_generators_decorators.md](./iterators_generators_decorators.md)
- [exception_handling.md](./exception_handling.md)
- [../07_Python_Utilities/pathlib_and_os.md](../07_Python_Utilities/pathlib_and_os.md)
- [../10_Quick_Revision/python_one_page_cheatsheet.md](../10_Quick_Revision/python_one_page_cheatsheet.md)
