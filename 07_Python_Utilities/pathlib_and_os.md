# `pathlib`, `os`, `shutil`, and `tempfile`

## 1. Brief Topic Introduction

`pathlib.Path` (PEP 428) replaces string-concatenated `os.path` calls with composable, cross-platform path objects. Pair it with `shutil` for recursive copy/delete operations, `os.environ` for environment configuration, and `tempfile.TemporaryDirectory` for isolated, auto-cleaned scratch workspaces.

> **Python 3.11+ / 3.12+ Compatibility Note:** `Path.walk()` was added in **Python 3.12**; on Python 3.11 use `Path.rglob()` or `os.walk()`. Always pass `encoding="utf-8"` explicitly to `read_text()` / `write_text()` so behavior doesn't depend on the OS locale.

---

## 2. Important Syntax: `Path` vs `os.path`

| Task | `pathlib.Path` (Preferred) | Legacy `os.path` / `os` |
| --- | --- | --- |
| Join paths | `base / "data" / "train.jsonl"` | `os.path.join(base, "data", "train.jsonl")` |
| Current working dir | `Path.cwd()` | `os.getcwd()` |
| User home dir | `Path.home()` | `os.path.expanduser("~")` |
| Absolute normalized path | `p.resolve()` | `os.path.abspath(os.path.realpath(p))` |
| Parent directory | `p.parent` / `p.parents[1]` | `os.path.dirname(p)` |
| Filename with ext | `p.name` | `os.path.basename(p)` |
| Filename without ext | `p.stem` | `os.path.splitext(os.path.basename(p))[0]` |
| File extension | `p.suffix` / `p.suffixes` | `os.path.splitext(p)[1]` |
| Existence / type checks | `p.exists()`, `p.is_file()`, `p.is_dir()` | `os.path.exists(p)`, `os.path.isfile(p)`, `os.path.isdir(p)` |
| Create nested dirs | `p.mkdir(parents=True, exist_ok=True)` | `os.makedirs(p, exist_ok=True)` |
| Recursive glob | `p.rglob("*.py")` | `glob.glob(os.path.join(p, "**", "*.py"), recursive=True)` |
| Read / write text | `p.read_text(encoding="utf-8")` | `with open(p, encoding="utf-8") as f: f.read()` |
| Delete file | `p.unlink(missing_ok=True)` | `if os.path.exists(p): os.remove(p)` |
| Atomic overwrite | `tmp.replace(dst)` | `os.replace(tmp, dst)` |
| Env variable lookup | — | `os.environ.get("API_KEY", "")` |

---

## 3. Commonly Used Methods & Functions

| Module | Method / Property | Behavior |
| --- | --- | --- |
| `pathlib.Path` | `p.parts` | Tuple of path components |
| `pathlib.Path` | `p.with_suffix(".parquet")`, `p.with_name("x.json")` | Return new `Path` with swapped extension / filename |
| `pathlib.Path` | `p.resolve(strict=False)` | Canonical absolute path, resolves symlinks |
| `pathlib.Path` | `p.glob(pat)` / `p.rglob(pat)` | Lazy iterator of matching `Path` objects |
| `pathlib.Path` | `p.read_bytes()` / `p.write_bytes(b)` | Binary I/O (models, images, hashes) |
| `pathlib.Path` | `p.rename(dst)` / `p.replace(dst)` | `replace` atomically overwrites `dst` across POSIX; `rename` fails on Windows if `dst` exists |
| `pathlib.Path` | `p.unlink(missing_ok=True)` | Remove file/symlink without raising `FileNotFoundError` |
| `shutil` | `copy2(src, dst)` | Copy file **preserving timestamps & metadata** |
| `shutil` | `copytree(src, dst, dirs_exist_ok=True)` | Recursively copy directory tree |
| `shutil` | `rmtree(path, ignore_errors=False)` | Recursively delete directory tree |
| `tempfile` | `TemporaryDirectory()` | Context manager creating & auto-deleting scratch directory |
| `os` | `os.environ.get(key, default)` | Read env var safely (`KeyError`-free) |

---

## 4. Syntax Examples with Expected Outputs

### 4.1 Path Anatomy & Joining

```python
from pathlib import Path

p = Path("/data/ml/archive.tar.gz")
print(p.parts)
print(p.parent)
print(p.parents[1])
print(p.name, "|", p.stem, "|", p.suffix, "|", p.suffixes)
print(p.with_suffix(".zip"))
print(Path("models") / "ckpt" / "best.pt")
```

**Expected Output:**
```text
('/', 'data', 'ml', 'archive.tar.gz')
/data/ml
/data
archive.tar.gz | archive.tar | .gz | ['.tar', '.gz']
/data/ml/archive.tar.zip
models/ckpt/best.pt
```

### 4.2 Creating, Writing, Reading, Globbing, Deleting (`TemporaryDirectory`)

```python
from pathlib import Path
import shutil
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    sub = root / "runs" / "exp1"
    sub.mkdir(parents=True, exist_ok=True)

    f = sub / "metrics.txt"
    f.write_text("acc=0.94\n", encoding="utf-8")
    bin_f = sub / "blob.bin"
    bin_f.write_bytes(b"\x00\x01\x02")

    print(f.exists(), f.is_file(), sub.is_dir())
    print(f.read_text(encoding="utf-8").strip())
    print(len(bin_f.read_bytes()))
    print(sorted(p.name for p in root.rglob("*.*")))

    backup = root / "backup"
    shutil.copy2(f, sub / "metrics_copy.txt")
    shutil.copytree(sub, backup, dirs_exist_ok=True)
    print(sorted(p.name for p in backup.glob("*")))

    (sub / "metrics_copy.txt").unlink(missing_ok=True)
    shutil.rmtree(backup)
    print(backup.exists())
```

**Expected Output:**
```text
True True True
acc=0.94
3
['blob.bin', 'metrics.txt']
['blob.bin', 'metrics.txt', 'metrics_copy.txt']
False
```

### 4.3 Environment Variables (`os.environ.get`)

```python
import os

os.environ["MODEL_NAME"] = "llama-3.1-8b"
print(os.environ.get("MODEL_NAME", "default"))
print(os.environ.get("MISSING_VAR", "fallback"))
```

**Expected Output:**
```text
llama-3.1-8b
fallback
```

---

## 5. Practical Real-World Examples

### 5.1 Atomic Write (Prevent Corrupted Checkpoints / Configs)

```python
from pathlib import Path
import tempfile

def atomic_write_text(target: Path, content: str, encoding: str = "utf-8") -> None:
    """Write to a temp file in the same directory, then atomically replace target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding=encoding, dir=target.parent, delete=False, suffix=".tmp"
    ) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    try:
        tmp_path.replace(target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

with tempfile.TemporaryDirectory() as d:
    out = Path(d) / "state" / "checkpoint.json"
    atomic_write_text(out, '{"step": 500}\n')
    print(out.read_text(encoding="utf-8").strip())
```

**Expected Output:**
```text
{"step": 500}
```

### 5.2 Dataset Directory Scanner & Size Report

```python
from pathlib import Path
import tempfile

def scan_dataset(root: Path, exts: set[str]) -> list[tuple[str, int]]:
    rows = [
        (p.relative_to(root).as_posix(), p.stat().st_size)
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    ]
    return sorted(rows)

with tempfile.TemporaryDirectory() as d:
    base = Path(d)
    (base / "train").mkdir()
    (base / "train" / "s1.jsonl").write_text("{}\n", encoding="utf-8")
    (base / "train" / "ignore.tmp").write_text("x", encoding="utf-8")
    (base / "eval.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    print(scan_dataset(base, {".jsonl", ".csv"}))
```

**Expected Output:**
```text
[('eval.csv', 8), ('train/s1.jsonl', 3)]
```

### 5.3 Fail-Fast Environment Config Loader

```python
import os

def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value

def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw is None else int(raw)

os.environ["BATCH_SIZE"] = "32"
print(env_int("BATCH_SIZE", 16), env_int("TIMEOUT_S", 30))
```

**Expected Output:**
```text
32 30
```

---

## 6. Common Mistakes & Solutions

| ❌ Mistake | Why It Breaks | ✅ Solution |
| --- | --- | --- |
| `base / "/etc/passwd"` | A leading `/` discards `base` and returns `/etc/passwd`! | Strip leading `/` (`rel.lstrip("/")`) and verify `resolved.is_relative_to(base.resolve())` |
| `p.read_text()` without `encoding=` | Uses OS default (cp1252 on Windows), breaks UTF-8 files | Always pass `encoding="utf-8"` |
| `p.write_text(...)` when parent dir doesn't exist | Raises `FileNotFoundError` | Call `p.parent.mkdir(parents=True, exist_ok=True)` first |
| `Path("archive.tar.gz").stem` expecting `"archive"` | Only strips the **last** suffix (gives `"archive.tar"`) | Strip `"".join(p.suffixes)` or use `p.name.removesuffix("".join(p.suffixes))` |
| Checking `if p.exists(): p.unlink()` | TOCTOU race condition | Use `p.unlink(missing_ok=True)` |
| Passing `Path` directly to legacy APIs expecting `str` (rare) | Older C extensions may raise `TypeError` | `str(p)` or `os.fspath(p)` (most stdlib accepts `os.PathLike`) |
| `tmp = Path("/tmp/x"); tmp.replace(target_on_other_fs)` | `OSError: Invalid cross-device link` across mounts | Create temp file with `dir=target.parent` |
| Hardcoding secrets or using `os.environ["KEY"]` in optional configs | Leaks secrets or crashes unexpectedly | Use `os.environ.get("KEY", default)` for optional; fail-fast helper for required |

---

## 7. When to Use Each Method

| Need | Recommended API | Notes |
| --- | --- | --- |
| Build/inspect/manipulate paths | `pathlib.Path` | Cross-platform, composable, readable |
| Read/write small config or text file | `Path.read_text` / `write_text` | Loads entire file in RAM; use `open()` for huge files |
| Copy single file keeping mtime | `shutil.copy2` | Prefer over `shutil.copy` when caching depends on timestamps |
| Copy whole directory tree | `shutil.copytree(..., dirs_exist_ok=True)` | Safe re-run on existing destination |
| Delete non-empty directory | `shutil.rmtree` | `Path.rmdir()` only works on empty dirs |
| Overwrite file atomically | `tempfile.NamedTemporaryFile(dir=dst.parent)` + `replace` | Crash-safe updates |
| Ephemeral test / eval workspace | `tempfile.TemporaryDirectory` | Auto-cleans on exit/exception |
| Secrets / runtime flags | `os.environ.get` | Never hardcode tokens in code |

---

## 8. Practice Exercises

1. **(Easy) Strip All Extensions:** Write `base_stem(p: Path) -> str` that turns `Path("weights/model.tar.gz")` into `"model"`.
   <details><summary>Solution</summary>

   ```python
   from pathlib import Path

   def base_stem(p: Path) -> str:
       return p.name.removesuffix("".join(p.suffixes))

   print(base_stem(Path("weights/model.tar.gz")))
   # model
   ```
   </details>

2. **(Easy) Safe Subpath Check:** Write a function preventing path traversal: verify `candidate` resolves inside `base_dir` (use `is_relative_to`).
   <details><summary>Solution</summary>

   ```python
   from pathlib import Path

   def safe_join(base_dir: Path, user_path: str) -> Path:
       base = base_dir.resolve()
       target = (base / user_path).resolve()
       if not target.is_relative_to(base):
           raise ValueError(f"Path traversal blocked: {user_path}")
       return target

   print(safe_join(Path("/tmp/data"), "sub/file.txt").name)
   # file.txt
   ```
   </details>

3. **(Medium) Extension Counter:** Recursively scan a `TemporaryDirectory` with `rglob` and count files per lowercase extension (use `"(no ext)"` when `suffix == ""`).
   <details><summary>Solution</summary>

   ```python
   from collections import Counter
   from pathlib import Path
   import tempfile

   with tempfile.TemporaryDirectory() as d:
       root = Path(d)
       for name in ["a.py", "b.PY", "c.md", "Makefile"]:
           (root / name).write_text("x", encoding="utf-8")
       counts = Counter(p.suffix.lower() or "(no ext)" for p in root.rglob("*") if p.is_file())
       print(dict(sorted(counts.items())))
       # {'(no ext)': 1, '.md': 1, '.py': 2}
   ```
   </details>

4. **(Medium) Backup & Replace:** Write `replace_with_backup(target, new_content)` that copies existing `target` to `target.with_suffix(target.suffix + ".bak")` via `shutil.copy2` before replacing atomically.
   <details><summary>Solution</summary>

   ```python
   from pathlib import Path
   import shutil
   import tempfile

   def replace_with_backup(target: Path, content: str) -> None:
       if target.exists():
           shutil.copy2(target, target.with_suffix(target.suffix + ".bak"))
       with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False) as tf:
           tf.write(content)
           tmp = Path(tf.name)
       tmp.replace(target)

   with tempfile.TemporaryDirectory() as d:
       f = Path(d) / "cfg.json"
       f.write_text('{"v":1}', encoding="utf-8")
       replace_with_backup(f, '{"v":2}')
       print(f.read_text(encoding="utf-8"), (Path(d) / "cfg.json.bak").read_text(encoding="utf-8"))
       # {"v":2} {"v":1}
   ```
   </details>

5. **(Advanced) Retain Latest N Checkpoints:** Given a dir with `ckpt_100.pt`, `ckpt_200.pt`, `ckpt_300.pt`, delete all except the latest `keep=2` by step number using `unlink(missing_ok=True)`.
   <details><summary>Solution</summary>

   ```python
   from pathlib import Path
   import tempfile

   def prune_checkpoints(ckpt_dir: Path, keep: int = 2) -> list[str]:
       files = sorted(
           ckpt_dir.glob("ckpt_*.pt"),
           key=lambda p: int(p.stem.split("_")[1]),
       )
       removed = []
       for old in files[:-keep] if keep > 0 else files:
           old.unlink(missing_ok=True)
           removed.append(old.name)
       return removed

   with tempfile.TemporaryDirectory() as d:
       p = Path(d)
       for step in [50, 100, 200, 1000]:
           (p / f"ckpt_{step}.pt").write_bytes(b"w")
       print(prune_checkpoints(p, keep=2))
       print(sorted(x.name for x in p.glob("*.pt")))
       # ['ckpt_50.pt', 'ckpt_100.pt']
       # ['ckpt_200.pt', 'ckpt_1000.pt']
   ```
   </details>

---

## 9. Quick Revision Summary

- Default to `pathlib.Path` over `os.path`; join with `/` and resolve canonical paths with `.resolve()`.
- Always pass `encoding="utf-8"` to `read_text()` / `write_text()`.
- Create parent directories safely via `mkdir(parents=True, exist_ok=True)` and delete via `unlink(missing_ok=True)`.
- Use `shutil.copy2` / `copytree(..., dirs_exist_ok=True)` / `rmtree` for bulk file/dir operations.
- Write critical files atomically: `NamedTemporaryFile(dir=target.parent)` + `tmp.replace(target)`.
- Guard user-supplied subpaths with `resolved.is_relative_to(base.resolve())`.

## Related Notes

- [json_and_csv.md](./json_and_csv.md) — Reading/writing JSON, JSONL, CSV, and TOML files from `Path` objects
- [logging.md](./logging.md) — Managing rotating log file paths
- [collections.md](./collections.md) — Layering `os.environ` with `ChainMap`
- [../08_Practical_Coding_Patterns/](../08_Practical_Coding_Patterns/) — File-processing and pipeline patterns
