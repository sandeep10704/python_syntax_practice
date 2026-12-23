# File Processing Patterns

Battle-tested Python 3.11+ patterns for ingesting, hashing, transforming, and atomically saving large files without running out of RAM, corrupting checkpoints, or crashing on bad UTF-8 bytes. Essential for ML datasets, RAG document pipelines, and backend ETL jobs.

---

## 1. Important Syntax / Pattern Overview

| Pattern | Core Tool / Idiom | Key Guarantee | Best For |
| --- | --- | --- | --- |
| Recursive scan | `Path.rglob("*.pdf")` | Cross-platform, lazy iterator | Discovering docs/datasets in nested dirs |
| Line-by-line streaming | `with path.open(...) as f: for line in f:` | $O(1)$ RAM | Multi-GB logs, CSVs, JSONL |
| Atomic file write | `NamedTemporaryFile(dir=...)` + `os.replace()` | No partial/corrupt files on crash | Checkpoints, vector indexes, configs |
| Parallel I/O or CPU | `ThreadPoolExecutor` / `ProcessPoolExecutor` | Bounded concurrency | Downloading/parsing or tokenizing many files |
| JSONL batch I/O | `json.loads` / `json.dumps` line-delimited | Appendable & streamable | LLM fine-tuning data, RAG chunks |
| Content hashing | `hashlib.file_digest` (3.11+) / chunked SHA-256 | Exact byte deduplication | Skipping duplicate docs/images |
| Encoding resilience | `encoding="utf-8"`, `errors="replace"` / fallback | Never dies on stray `\x92` bytes | Scraped web text, legacy CSVs |

---

## 2. Core Pattern Templates

### 2.1 Recursive Directory Scanning with `pathlib.Path.rglob`

```python
from collections.abc import Iterator
from pathlib import Path


def scan_files(
    root: str | Path,
    extensions: set[str] | None = None,
    ignore_dirs: set[str] | None = None,
) -> Iterator[Path]:
    """Lazily yield files under root, filtering by lowercase suffix and skipping dirs."""
    base = Path(root)
    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in (extensions or set())}
    ignored = ignore_dirs or {".git", "__pycache__", ".venv", "node_modules"}

    for path in base.rglob("*"):
        if not path.is_file():
            continue
        if any(part in ignored for part in path.relative_to(base).parts):
            continue
        if exts and path.suffix.lower() not in exts:
            continue
        yield path
```

### 2.2 Streaming Multi-GB Files Line-by-Line

```python
from collections.abc import Callable, Iterator
from pathlib import Path


def stream_lines(
    path: str | Path,
    encoding: str = "utf-8",
    errors: str = "replace",
    strip: bool = True,
) -> Iterator[str]:
    """Read arbitrarily large text files in constant memory."""
    with Path(path).open("r", encoding=encoding, errors=errors) as f:
        for line in f:
            yield line.rstrip("\r\n") if strip else line


def grep_count(path: str | Path, predicate: Callable[[str], bool]) -> int:
    """Count matching lines in a multi-GB file without loading it into memory."""
    return sum(1 for line in stream_lines(path) if predicate(line))
```

### 2.3 Atomic File Writes (Crash-Safe)

```python
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def atomic_write_text(path: str | Path, content: str, encoding: str = "utf-8") -> None:
    """Write via a sibling temp file + fsync + os.replace() for POSIX atomicity."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as tmp_file:
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)  # atomic rename on same filesystem
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: str | Path, data: Any, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(data, indent=indent, ensure_ascii=False))
```

### 2.4 Parallel File Processing (`ThreadPoolExecutor` / `ProcessPoolExecutor`)

```python
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TypeVar

R = TypeVar("R")


def process_files_parallel(
    paths: Iterable[Path],
    worker_fn: Callable[[Path], R],
    max_workers: int = 4,
    mode: str = "thread",
) -> tuple[list[tuple[Path, R]], list[tuple[Path, Exception]]]:
    """Process files concurrently; isolate per-file failures instead of crashing all.

    Use mode='thread' for I/O-bound tasks (reading, hashing, HTTP uploads).
    Use mode='process' for CPU-bound tasks (PDF parsing, tokenization, compression).
    """
    executor_cls = ThreadPoolExecutor if mode == "thread" else ProcessPoolExecutor
    results: list[tuple[Path, R]] = []
    errors: list[tuple[Path, Exception]] = []

    with executor_cls(max_workers=max_workers) as pool:
        future_to_path = {pool.submit(worker_fn, p): p for p in paths}
        for future in as_completed(future_to_path):
            p = future_to_path[future]
            try:
                results.append((p, future.result()))
            except Exception as exc:
                errors.append((p, exc))
    return results, errors
```

### 2.5 Reading & Writing JSONL Batches

```python
import json
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]], mode: str = "w") -> int:
    """Write dicts as newline-delimited JSON; returns record count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open(mode, encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl_batches(
    path: str | Path,
    batch_size: int = 128,
    skip_bad_lines: bool = False,
) -> Iterator[list[dict[str, Any]]]:
    """Stream JSONL records in fixed-size lists."""
    def _records() -> Iterator[dict[str, Any]]:
        for line in stream_lines(path):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if not skip_bad_lines:
                    raise

    it = _records()
    while batch := list(islice(it, batch_size)):
        yield batch
```

### 2.6 Content Hashing & Deduplication (`hashlib`)

```python
import hashlib
from collections.abc import Iterable
from pathlib import Path


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest using constant memory.

    In Python 3.11+, you can also use:
        with open(path, 'rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
    """
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def find_duplicate_files(paths: Iterable[Path]) -> dict[str, list[Path]]:
    """Group duplicate files in two phases: file size first, then SHA-256."""
    by_size: dict[int, list[Path]] = {}
    for p in paths:
        by_size.setdefault(p.stat().st_size, []).append(p)

    by_hash: dict[str, list[Path]] = {}
    for group in by_size.values():
        if len(group) < 2:
            continue  # unique size => cannot be duplicate
        for p in group:
            digest = sha256_file(p)
            by_hash.setdefault(digest, []).append(p)

    return {h: ps for h, ps in by_hash.items() if len(ps) > 1}
```

### 2.7 Encoding Error Handling & Fallback Chain

```python
from pathlib import Path


def read_text_resilient(
    path: str | Path,
    encodings: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin-1"),
) -> tuple[str, str]:
    """Try encodings strictly in order; returns (text, used_encoding).

    'utf-8-sig' strips a UTF-8 BOM if present; 'latin-1' maps all 256 byte values.
    """
    raw = Path(path).read_bytes()
    for enc in encodings:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8(replace)"
```

---

## 3. Examples with Expected Outputs

```python
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "docs").mkdir()
    a = root / "docs" / "a.txt"
    b = root / "docs" / "b.txt"
    c = root / "docs" / "c.txt"
    atomic_write_text(a, "hello rag\n")
    atomic_write_text(b, "hello rag\n")
    atomic_write_text(c, "different content\n")

    # Recursive scan
    found = sorted(p.name for p in scan_files(root, extensions={"txt"}))
    print("found:", found)

    # Deduplication by size + SHA-256
    dups = find_duplicate_files(scan_files(root, extensions={"txt"}))
    print("dup groups:", [sorted(p.name for p in ps) for ps in dups.values()])

    # JSONL batch round-trip
    jl = root / "chunks.jsonl"
    n = write_jsonl(jl, [{"id": i, "text": f"chunk {i}"} for i in range(5)])
    batches = [[r["id"] for r in b] for b in read_jsonl_batches(jl, batch_size=2)]
    print("wrote:", n, "batches:", batches)

    # Encoding fallback on Windows-1252 smart quote byte 0x92
    bad = root / "legacy.txt"
    bad.write_bytes(b"it\x92s working")
    text, enc = read_text_resilient(bad)
    print("decoded:", repr(text), "with:", enc)
```

**Expected Output:**
```text
found: ['a.txt', 'b.txt', 'c.txt']
dup groups: [['a.txt', 'b.txt']]
wrote: 5 batches: [[0, 1], [2, 3], [4]]
decoded: 'it’s working' with: cp1252
```

---

## 4. Practical Real-World / Project Use Cases

- **RAG Document Ingestion:** Combine `scan_files` → `find_duplicate_files` (skip re-embedding identical PDFs!) → `process_files_parallel(..., mode="process")` to extract text → `write_jsonl` chunks.
- **ML Checkpointing & Index Updates:** Use `atomic_write_json` (or temp file + `os.replace` for `.pt`/`.faiss`) so a killed training job never leaves a half-written corrupted checkpoint.
- **Dataset Cleaning on Multi-GB Corpora:** Stream CommonCrawl / SFT JSONL files with `read_jsonl_batches(..., skip_bad_lines=True)` and count/filter without exceeding container RAM.
- **Scraped/Legacy Text Normalization:** `read_text_resilient` handles UTF-8 BOMs and Windows-1252 punctuation cleanly.

---

## 5. Common Mistakes & Solutions

```python
# ❌ Bad: loads entire 10 GB file into RAM before looping
for line in open("huge.log").read().splitlines():
    process(line)

# ✅ Good: context manager closes FD; iterates lazily in O(1) RAM
with Path("huge.log").open("r", encoding="utf-8", errors="replace") as f:
    for line in f:
        process(line.rstrip("\r\n"))
```

```python
# ❌ Bad: creating temp file in /tmp and calling os.replace('/tmp/x', '/data/y')
# Fails with OSError: Invalid cross-device link (EXDEV) if different mounts!

# ✅ Good: put temp file in target.parent (same filesystem => atomic rename)
fd, tmp_name = tempfile.mkstemp(dir=target.parent)
```

```python
# ❌ Bad: passing lambda to ProcessPoolExecutor (fails with PicklingError!)
# with ProcessPoolExecutor() as pool:
#     pool.map(lambda p: p.stat().st_size, paths)

# ✅ Good: define a top-level named function
def file_size(p: Path) -> int:
    return p.stat().st_size
```

| Mistake | Fix |
| --- | --- |
| Hashing every file before checking size | Group by `st_size` first; unique sizes can't match |
| Omitting `encoding="utf-8"` on Windows | Always pass `encoding="utf-8"` explicitly (Windows defaults to `cp1252`) |
| `json.dump` directly to live config path | Write to sibling temp file, `fsync`, then `os.replace` |
| Using `ProcessPoolExecutor` for tiny/I/O tasks | IPC pickling overhead dominates; use `ThreadPoolExecutor` for I/O |

---

## 6. When to Use Which Pattern

| Task | Pattern |
| --- | --- |
| File > 50% of available RAM | `stream_lines` / `read_jsonl_batches` |
| Saving critical state/config/metadata | `atomic_write_text` / `atomic_write_json` |
| Parsing 1,000 PDFs (CPU-heavy) | `ProcessPoolExecutor` (top-level worker fn) |
| Hashing/reading 1,000 files on disk/network | `ThreadPoolExecutor` |
| Deduplicating large binary/text corpus | Size filter → chunked `sha256_file` |
| Incremental training data append | JSONL (`write_jsonl(..., mode="a")`) instead of JSON array |

---

## 7. Practice Exercises

1. **(Easy) Disk Usage Summary by Extension:** Scan a directory and return total bytes per lowercase file extension, sorted descending.
   <details><summary>Solution</summary>

   ```python
   from collections import defaultdict
   from pathlib import Path

   def bytes_by_ext(root: str | Path) -> list[tuple[str, int]]:
       totals: dict[str, int] = defaultdict(int)
       for p in Path(root).rglob("*"):
           if p.is_file():
               totals[p.suffix.lower() or "<no_ext>"] += p.stat().st_size
       return sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
   ```
   </details>

2. **(Easy) Count Unique Non-Empty Lines Across Files:** Stream multiple log files and count distinct stripped non-empty lines.
   <details><summary>Solution</summary>

   ```python
   def count_unique_lines(paths: list[Path]) -> int:
       unique: set[str] = set()
       for p in paths:
           for line in stream_lines(p):
               s = line.strip()
               if s:
                   unique.add(s)
       return len(unique)
   ```
   </details>

3. **(Medium) Filter JSONL Lazily Without Loading All Records:** Copy records matching `predicate` from `src.jsonl` to `dst.jsonl` atomically.
   <details><summary>Solution</summary>

   ```python
   import json, os, tempfile
   from collections.abc import Callable
   from pathlib import Path

   def filter_jsonl_atomic(src: Path, dst: Path, predicate: Callable[[dict], bool]) -> int:
       dst.parent.mkdir(parents=True, exist_ok=True)
       fd, tmp_name = tempfile.mkstemp(dir=dst.parent, suffix=".tmp")
       kept = 0
       try:
           with os.fdopen(fd, "w", encoding="utf-8") as out:
               for line in stream_lines(src):
                   if not line.strip():
                       continue
                   rec = json.loads(line)
                   if predicate(rec):
                       out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                       kept += 1
               out.flush()
               os.fsync(out.fileno())
           os.replace(tmp_name, dst)
       except BaseException:
           Path(tmp_name).unlink(missing_ok=True)
           raise
       return kept
   ```
   </details>

4. **(Medium) Tail Last N Lines:** Return the last `n` lines of a large file in $O(n)$ memory using `collections.deque`.
   <details><summary>Solution</summary>

   ```python
   from collections import deque
   from pathlib import Path

   def tail_lines(path: str | Path, n: int) -> list[str]:
       with Path(path).open("r", encoding="utf-8", errors="replace") as f:
           return [line.rstrip("\r\n") for line in deque(f, maxlen=n)]
   ```
   </details>

5. **(Advanced) Resumable Directory Ingestion Manifest:** Track processed `(rel_path, sha256)` in a JSON manifest and return only new or modified files on re-run, updating the manifest atomically.
   <details><summary>Solution</summary>

   ```python
   import json
   from pathlib import Path

   def pending_files(root: Path, manifest_path: Path) -> tuple[list[Path], dict[str, str]]:
       old: dict[str, str] = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {}
       new_manifest: dict[str, str] = {}
       todo: list[Path] = []
       for p in scan_files(root):
           rel = p.relative_to(root).as_posix()
           digest = sha256_file(p)
           new_manifest[rel] = digest
           if old.get(rel) != digest:
               todo.append(p)
       return todo, new_manifest
   # After processing `todo` successfully: atomic_write_json(manifest_path, new_manifest)
   ```
   </details>

---

## 8. Quick Revision Summary

- **Scan directories:** `Path.rglob("*")` + explicit extension and ignored-dir filtering.
- **Read huge files:** Always stream line-by-line; never call `.read().splitlines()`.
- **Safe writes:** Temp file in `target.parent` + `fsync` + `os.replace()`.
- **Parallelism:** `ThreadPoolExecutor` for I/O, `ProcessPoolExecutor` (top-level fn) for CPU.
- **Deduplication:** Check `st_size` first, then chunked `sha256` (or `hashlib.file_digest` on 3.11+).
- **Encodings:** Always specify `encoding="utf-8"`; use fallback chain for messy legacy text.

---

## Related Notes

- [Data Manipulation Patterns](./data_manipulation.md)
- [API and JSON Processing](./api_and_json_processing.md)
- [Pathlib and OS](../07_Python_Utilities/pathlib_and_os.md)
- [File Handling](../00_Python_Refresher/file_handling.md)
- [Pandas Data Loading & Saving](../03_Pandas/data_loading_and_saving.md)
- [Common Python Mistakes](../10_Quick_Revision/common_python_mistakes.md)
