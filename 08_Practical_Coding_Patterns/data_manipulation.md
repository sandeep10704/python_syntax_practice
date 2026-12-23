# Data Manipulation Patterns

Practical, dependency-free Python 3.11+ patterns for transforming, cleaning, streaming, and aggregating structured records (lists of dicts, nested JSON-like payloads, config trees). Use these when Pandas is overkill, inside API/ETL workers, RAG ingestion pipelines, or during SDE/ML coding interviews.

---

## 1. Important Syntax / Pattern Overview

| Pattern | Core Tool / Idiom | Time Complexity | Memory | Best For |
| --- | --- | --- | --- | --- |
| Group & aggregate | `collections.defaultdict`, single-pass dict | $O(N)$ | $O(G)$ | Summing/counting/bucketing plain dicts |
| Pivot (long → wide) | Nested `defaultdict(dict)` | $O(N)$ | $O(R \cdot C)$ | Building feature matrices or cross-tabs |
| Unpivot (wide → long) | Generator yielding `(id, col, val)` | $O(R \cdot C)$ | $O(1)$ | Normalizing tabular exports |
| Flatten nested record | Recursive dict traversal | $O(K)$ per record | $O(D)$ stack | Logging, CSV export, tabular ML features |
| Order-preserving dedup | `dict.fromkeys()` / `seen` `set` + `key` | $O(N)$ | $O(N)$ | Removing duplicate chunks/docs keeping rank |
| Streaming pipeline | Generator functions (`yield`) | $O(N)$ | $O(1)$ | Multi-GB logs, RAG corpora, ETL streams |
| Schema validation | Declarative rules + coercion helper | $O(N \cdot F)$ | $O(N)$ or $O(1)$ | Dirty API/CSV payloads before DB/model |
| Batching iterables | `itertools.islice` (`itertools.batched` in 3.12+) | $O(N)$ | $O(B)$ | Embedding API calls, bulk DB inserts |
| Config merging | `dict \| override` or recursive deep merge | $O(K)$ | $O(K)$ | Layered defaults → file → env → CLI |

*(Notation: $N$ records, $G$ groups, $K$ total keys, $D$ nesting depth, $B$ batch size, $F$ fields.)*

---

## 2. Core Pattern Templates

### 2.1 Grouping & Single-Pass Aggregation

```python
from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any, TypeVar

T = TypeVar("T")
K = TypeVar("K")


def group_by(items: Iterable[T], key_fn: Callable[[T], K]) -> dict[K, list[T]]:
    """Group items into a dict keyed by key_fn(item), preserving insertion order."""
    groups: dict[K, list[T]] = defaultdict(list)
    for item in items:
        groups[key_fn(item)].append(item)
    return dict(groups)


def aggregate_records(
    records: Iterable[dict[str, Any]],
    group_key: str,
    value_key: str,
) -> dict[Any, dict[str, int | float]]:
    """Single-pass count, sum, min, max, and avg per group without storing all rows."""
    stats: dict[Any, dict[str, int | float]] = {}
    for row in records:
        g = row[group_key]
        v = row[value_key]
        if g not in stats:
            stats[g] = {"count": 1, "sum": v, "min": v, "max": v}
        else:
            s = stats[g]
            s["count"] += 1
            s["sum"] += v
            if v < s["min"]:
                s["min"] = v
            if v > s["max"]:
                s["max"] = v

    for s in stats.values():
        s["avg"] = s["sum"] / s["count"]
    return stats
```

### 2.2 Pivoting & Flattening Nested Records

```python
from collections.abc import Iterator
from typing import Any


def pivot_records(
    records: Iterable[dict[str, Any]],
    index_key: str,
    column_key: str,
    value_key: str,
    fill_value: Any = 0,
    agg: str = "sum",
) -> list[dict[str, Any]]:
    """Convert long-format records into wide-format rows."""
    matrix: dict[Any, dict[Any, list[Any]]] = defaultdict(lambda: defaultdict(list))
    all_cols: list[Any] = []
    seen_cols: set[Any] = set()

    for r in records:
        idx, col, val = r[index_key], r[column_key], r[value_key]
        matrix[idx][col].append(val)
        if col not in seen_cols:
            seen_cols.add(col)
            all_cols.append(col)

    def _combine(values: list[Any]) -> Any:
        if agg == "sum":
            return sum(values)
        if agg == "mean":
            return sum(values) / len(values)
        if agg == "last":
            return values[-1]
        if agg == "first":
            return values[0]
        raise ValueError(f"Unsupported agg: {agg!r}")

    wide: list[dict[str, Any]] = []
    for idx, col_map in matrix.items():
        row: dict[str, Any] = {index_key: idx}
        for col in all_cols:
            row[col] = _combine(col_map[col]) if col in col_map else fill_value
        wide.append(row)
    return wide


def unpivot_records(
    rows: Iterable[dict[str, Any]],
    id_key: str,
    var_name: str = "metric",
    value_name: str = "value",
) -> Iterator[dict[str, Any]]:
    """Convert wide-format rows back to long-format records lazily."""
    for row in rows:
        row_id = row[id_key]
        for k, v in row.items():
            if k != id_key:
                yield {id_key: row_id, var_name: k, value_name: v}


def flatten_record(
    data: Any,
    parent_key: str = "",
    sep: str = ".",
    flatten_lists: bool = False,
) -> dict[str, Any]:
    """Flatten nested dicts (and optionally lists) into a single-level dict."""
    out: dict[str, Any] = {}
    if isinstance(data, dict):
        if not data and parent_key:
            out[parent_key] = {}
            return out
        for k, v in data.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
            out.update(flatten_record(v, new_key, sep, flatten_lists))
    elif flatten_lists and isinstance(data, list):
        if not data and parent_key:
            out[parent_key] = []
            return out
        for i, item in enumerate(data):
            new_key = f"{parent_key}{sep}{i}" if parent_key else str(i)
            out.update(flatten_record(item, new_key, sep, flatten_lists))
    else:
        out[parent_key] = data
    return out
```

### 2.3 Order-Preserving Deduplication

```python
from collections.abc import Callable, Hashable, Iterable
from typing import TypeVar

T = TypeVar("T")


def dedup_hashable(items: Iterable[T]) -> list[T]:
    """Deduplicate hashable items while preserving first-seen order."""
    return list(dict.fromkeys(items))


def dedup_by(
    items: Iterable[T],
    key_fn: Callable[[T], Hashable],
) -> Iterator[T]:
    """Yield unique items lazily based on a hashable key function."""
    seen: set[Hashable] = set()
    for item in items:
        key = key_fn(item)
        if key not in seen:
            seen.add(key)
            yield item
```

### 2.4 Streaming Generator Pipeline

```python
from collections.abc import Iterable, Iterator
from typing import Any


def filter_valid(records: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Stage 1: Drop empty or flagged rows lazily."""
    for rec in records:
        if rec.get("text", "").strip() and not rec.get("is_spam", False):
            yield rec


def normalize_text_field(
    records: Iterable[dict[str, Any]],
    field: str = "text",
) -> Iterator[dict[str, Any]]:
    """Stage 2: Return normalized shallow copies without mutating upstream data."""
    for rec in records:
        cleaned = " ".join(rec[field].split()).lower()
        yield {**rec, field: cleaned}


def take(records: Iterable[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Terminal stage: Pull at most n items from the lazy pipeline."""
    from itertools import islice
    return list(islice(records, n))
```

### 2.5 Schema Validation & Normalization

```python
from collections.abc import Callable, Iterable
from typing import Any


def normalize_record(
    raw: dict[str, Any],
    required: set[str],
    coercers: dict[str, Callable[[Any], Any]],
    defaults: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate required fields, apply defaults, and coerce types.

    Returns (clean_record, None) on success or (None, error_message) on failure.
    """
    missing = [f for f in required if f not in raw or raw[f] in (None, "")]
    if missing:
        return None, f"Missing required fields: {sorted(missing)}"

    record = {**(defaults or {}), **raw}
    for field, caster in coercers.items():
        if field in record and record[field] is not None:
            try:
                record[field] = caster(record[field])
            except (TypeError, ValueError) as exc:
                return None, f"Field {field!r} failed conversion ({record[field]!r}): {exc}"

    return record, None


def validate_stream(
    rows: Iterable[dict[str, Any]],
    required: set[str],
    coercers: dict[str, Callable[[Any], Any]],
    defaults: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[int, str]]]:
    """Split input rows into (valid_records, errors) with row indices."""
    valid: list[dict[str, Any]] = []
    errors: list[tuple[int, str]] = []
    for idx, row in enumerate(rows):
        clean, err = normalize_record(row, required, coercers, defaults)
        if err is not None:
            errors.append((idx, err))
        else:
            assert clean is not None
            valid.append(clean)
    return valid, errors
```

### 2.6 Batching Iterables (Python 3.11+)

```python
from collections.abc import Iterable, Iterator
from itertools import islice
from typing import TypeVar

T = TypeVar("T")


def batched(iterable: Iterable[T], size: int) -> Iterator[tuple[T, ...]]:
    """Yield non-overlapping tuples of length <= size.

    Python 3.12+ ships this built-in as `itertools.batched(iterable, n)`.
    """
    if size < 1:
        raise ValueError("size must be at least 1")
    it = iter(iterable)
    while batch := tuple(islice(it, size)):
        yield batch
```

### 2.7 Clean Config Merging (Shallow & Deep)

```python
from copy import deepcopy
from typing import Any


def merge_shallow(*configs: dict[str, Any]) -> dict[str, Any]:
    """Merge flat configs left-to-right; later dicts win. Non-mutating."""
    merged: dict[str, Any] = {}
    for cfg in configs:
        merged |= cfg  # Python 3.9+ union-assign on local copy
    return merged


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two config dicts without mutating either input.

    Nested dicts merge recursively; lists and scalars are replaced by override.
    """
    result = deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = deepcopy(v)
    return result
```

---

## 3. Examples with Expected Outputs

### Grouping, Aggregation & Pivoting

```python
events = [
    {"model": "gpt-4o", "stage": "retrieve", "latency_ms": 40},
    {"model": "gpt-4o", "stage": "generate", "latency_ms": 320},
    {"model": "gpt-4o", "stage": "retrieve", "latency_ms": 60},
    {"model": "llama-3", "stage": "retrieve", "latency_ms": 30},
    {"model": "llama-3", "stage": "generate", "latency_ms": 180},
]

print(aggregate_records(events, "model", "latency_ms"))
print(pivot_records(events, "model", "stage", "latency_ms", fill_value=0, agg="mean"))
```

**Expected Output:**
```text
{'gpt-4o': {'count': 3, 'sum': 420, 'min': 40, 'max': 320, 'avg': 140.0}, 'llama-3': {'count': 2, 'sum': 210, 'min': 30, 'max': 180, 'avg': 105.0}}
[{'model': 'gpt-4o', 'retrieve': 50.0, 'generate': 320.0}, {'model': 'llama-3', 'retrieve': 30.0, 'generate': 180.0}]
```

### Flattening, Deduplication & Batching

```python
payload = {"id": "doc_1", "meta": {"source": "arxiv", "authors": ["A", "B"]}}
print(flatten_record(payload))
print(flatten_record(payload, flatten_lists=True))

chunks = [
    {"id": "c1", "text": "RAG overview"},
    {"id": "c2", "text": "rag  overview"},
    {"id": "c3", "text": "BM25 scoring"},
]
unique_chunks = list(dedup_by(chunks, key_fn=lambda c: " ".join(c["text"].lower().split())))
print([c["id"] for c in unique_chunks])

print(list(batched(range(7), 3)))
```

**Expected Output:**
```text
{'id': 'doc_1', 'meta.source': 'arxiv', 'meta.authors': ['A', 'B']}
{'id': 'doc_1', 'meta.source': 'arxiv', 'meta.authors.0': 'A', 'meta.authors.1': 'B'}
['c1', 'c3']
[(0, 1, 2), (3, 4, 5), (6,)]
```

### Schema Validation & Deep Config Merge

```python
rows = [
    {"doc_id": "101", "score": "0.91"},
    {"doc_id": "", "score": "0.50"},
    {"doc_id": "103", "score": "bad"},
]
valid, errors = validate_stream(
    rows,
    required={"doc_id", "score"},
    coercers={"doc_id": int, "score": float},
    defaults={"source": "web"},
)
print("valid:", valid)
print("errors:", errors)

base = {"model": {"name": "bge-small", "batch_size": 32}, "retries": 3}
prod = {"model": {"batch_size": 128}, "timeout": 10}
print(deep_merge(base, prod))
print(base["model"]["batch_size"])  # unchanged
```

**Expected Output:**
```text
valid: [{'source': 'web', 'doc_id': 101, 'score': 0.91}]
errors: [(1, "Missing required fields: ['doc_id']"), (2, "Field 'score' failed conversion ('bad'): could not convert string to float: 'bad'")]
{'model': {'name': 'bge-small', 'batch_size': 128}, 'retries': 3, 'timeout': 10}
32
```

---

## 4. Practical Real-World / Project Use Cases

- **RAG Ingestion Pipeline:** Chain `stream_jsonl()` → `filter_valid()` → `normalize_text_field()` → `dedup_by(sha256)` → `batched(64)` to embed and upsert chunks into Qdrant/FAISS with constant memory.
- **LLM Evaluation Harness:** Use `aggregate_records()` and `pivot_records()` to compare latency, cost, and accuracy across models and prompt versions without spinning up Pandas.
- **Config Layering in ML Training:** Load `defaults.yaml`, merge `experiment.yaml` via `deep_merge()`, then overlay CLI/env overrides so nested optimizer or LoRA settings stay intact.
- **Backend / Interview Tasks:** Single-pass grouping, order-preserving deduplication, and `batched()` appear frequently in take-home ETL scripts and system-coding rounds.

---

## 5. Common Mistakes & Solutions

| Mistake | Why It Breaks |
| --- | --- |
| Using `list(set(items))` to deduplicate | Destroys original order and crashes on unhashable `dict`s. |
| Mutating upstream dicts inside a generator | Causes surprising side effects if caller holds references. |
| Shallow copy `{**base, **override}` on nested configs | Wipes out sibling keys inside nested dicts (`model.name` lost!). |
| Building full intermediate lists for huge files | Triggers OOM kills during multi-GB preprocessing. |
| Using `int(val)` / `float(val)` without `try/except` | One malformed record aborts an entire batch job. |

```python
# ❌ Bad: destroys order and wipes nested config keys
unique = list(set(["b", "a", "b", "c"]))
cfg = {**{"model": {"name": "a", "lr": 1e-3}}, **{"model": {"lr": 3e-4}}}
# cfg -> {'model': {'lr': 0.0003}}  ('name' silently lost!)

# ✅ Good: preserves order and merges nested dicts safely
unique = list(dict.fromkeys(["b", "a", "b", "c"]))
cfg = deep_merge({"model": {"name": "a", "lr": 1e-3}}, {"model": {"lr": 3e-4}})
# cfg -> {'model': {'name': 'a', 'lr': 0.0003}}
```

```python
# ❌ Bad: materializes entire stream just to check first 10 valid rows
cleaned = [r for r in [normalize(x) for x in huge_source] if r["ok"]][:10]

# ✅ Good: lazy pipeline stops after finding 10 valid rows
cleaned = take(filter_valid(normalize_text_field(huge_source)), 10)
```

---

## 6. When to Use Which Pattern

| Scenario | Use | Avoid |
| --- | --- | --- |
| < 100k dicts, simple sum/group | Plain Python `aggregate_records` | Spinning up Pandas for a 10-line script |
| Columnar math, joins, window stats on 1M rows | Pandas / Polars | Pure Python loops |
| Multi-GB streaming JSONL / logs | Generator pipeline + `batched()` | `[row for row in stream]` |
| Preserving ranking while deduplicating | `dict.fromkeys` / `dedup_by` | `list(set(...))` |
| Nested config overrides | `deep_merge()` | `base \| override` (shallow only) |
| Calling embedding/vector DB APIs | `batched(stream, 64)` | One network request per item |

---

## 7. Practice Exercises

1. **(Easy) Group & Sort Top Category:** Given `orders = [{"cat": "books", "amt": 20}, {"cat": "tech", "amt": 50}, {"cat": "books", "amt": 45}]`, return categories sorted by descending total amount.
   <details><summary>Solution</summary>

   ```python
   from collections import defaultdict

   def totals_desc(orders: list[dict]) -> list[tuple[str, float]]:
       totals: dict[str, float] = defaultdict(float)
       for o in orders:
           totals[o["cat"]] += o["amt"]
       return sorted(totals.items(), key=lambda kv: kv[1], reverse=True)

   # [('books', 65.0), ('tech', 50.0)]
   ```
   </details>

2. **(Easy) Dedup Dicts by Multiple Keys:** Deduplicate user records by `(email.lower(), tenant_id)` keeping the first occurrence.
   <details><summary>Solution</summary>

   ```python
   def dedup_users(users: list[dict]) -> list[dict]:
       seen: set[tuple[str, str]] = set()
       out: list[dict] = []
       for u in users:
           key = (u["email"].strip().lower(), u["tenant_id"])
           if key not in seen:
               seen.add(key)
               out.append(u)
       return out
   ```
   </details>

3. **(Medium) Keep Latest Record Per ID:** Given unsorted events with `id` and integer `version`, return one record per `id` with the highest `version`.
   <details><summary>Solution</summary>

   ```python
   def latest_by_id(events: list[dict]) -> dict[str, dict]:
       latest: dict[str, dict] = {}
       for e in events:
           eid = e["id"]
           if eid not in latest or e["version"] > latest[eid]["version"]:
               latest[eid] = e
       return latest
   ```
   </details>

4. **(Medium) Sliding Batches (Overlapping Chunks):** Write a generator `windowed(items, size, step)` to create overlapping RAG text chunks (e.g., `size=4, step=2`).
   <details><summary>Solution</summary>

   ```python
   from collections import deque
   from collections.abc import Iterable, Iterator
   from typing import TypeVar

   T = TypeVar("T")

   def windowed(items: Iterable[T], size: int, step: int = 1) -> Iterator[tuple[T, ...]]:
       if size < 1 or step < 1:
           raise ValueError("size and step must be >= 1")
       it = iter(items)
       buf: deque[T] = deque(maxlen=size)
       for _ in range(size):
           try:
               buf.append(next(it))
           except StopIteration:
               return
       yield tuple(buf)
       while True:
           for _ in range(step):
               try:
                   buf.append(next(it))
               except StopIteration:
                   return
           yield tuple(buf)
   ```
   </details>

5. **(Advanced) Deep Merge with List Policy:** Extend `deep_merge(base, override, list_mode="replace")` to also support `"append"` and `"unique_append"` for list fields.
   <details><summary>Solution</summary>

   ```python
   from copy import deepcopy
   from typing import Any

   def deep_merge_lists(
       base: dict[str, Any],
       override: dict[str, Any],
       list_mode: str = "replace",
   ) -> dict[str, Any]:
       out = deepcopy(base)
       for k, v in override.items():
           if k in out and isinstance(out[k], dict) and isinstance(v, dict):
               out[k] = deep_merge_lists(out[k], v, list_mode)
           elif k in out and isinstance(out[k], list) and isinstance(v, list):
               if list_mode == "replace":
                   out[k] = deepcopy(v)
               elif list_mode == "append":
                   out[k] = deepcopy(out[k]) + deepcopy(v)
               elif list_mode == "unique_append":
                   combined = deepcopy(out[k])
                   for item in v:
                       if item not in combined:
                           combined.append(deepcopy(item))
                   out[k] = combined
               else:
                   raise ValueError(f"Unknown list_mode: {list_mode!r}")
           else:
               out[k] = deepcopy(v)
       return out
   ```
   </details>

6. **(Advanced) Streaming Group-By Sorted Input:** Like SQL `GROUP BY` on pre-sorted rows, stream `(key, total)` using `itertools.groupby` in $O(1)$ extra memory.
   <details><summary>Solution</summary>

   ```python
   from collections.abc import Iterable, Iterator
   from itertools import groupby

   def stream_group_sum(sorted_rows: Iterable[dict]) -> Iterator[tuple[str, float]]:
       for key, group in groupby(sorted_rows, key=lambda r: r["dept"]):
           yield key, sum(r["salary"] for r in group)
   ```
   *(Remember: `itertools.groupby` only groups **consecutive** equal keys — sort first if input isn't already sorted.)*
   </details>

---

## 8. Quick Revision Summary

- **Group & aggregate:** `defaultdict(list)` for collections; single-pass dict for `count/sum/min/max/avg`.
- **Pivot/Flatten:** Long→wide via nested dict; flatten nested payloads recursively before CSV/tabular export.
- **Dedup preserving order:** `list(dict.fromkeys(xs))` for hashables, `seen` set + `key_fn` for dicts.
- **Stream large data:** Chain `yield` generators; only materialize at the final consumer.
- **Batch:** `islice` loop in Python 3.11; `itertools.batched` in Python 3.12+.
- **Merge configs:** `a | b` only for flat dicts; `deep_merge()` for nested configs without mutating inputs.

---

## Related Notes

- [Dictionary Patterns](./dictionary_patterns.md)
- [File Processing Patterns](./file_processing.md)
- [API and JSON Processing](./api_and_json_processing.md)
- [Collections Module](../01_Python_Collections/collections_module.md)
- [Itertools](../07_Python_Utilities/itertools.md)
- [Pandas GroupBy & Aggregation](../03_Pandas/groupby_and_aggregation.md)
- [Common Python Mistakes](../10_Quick_Revision/common_python_mistakes.md)
