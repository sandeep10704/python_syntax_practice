# Dictionary Patterns

Python `dict` is the single most versatile data structure in both interviews and production ML/backend code ($O(1)$ average lookup, insertion-ordered since Python 3.7). This note covers battle-tested hash map idioms beyond basic CRUD.

---

## 1. Important Syntax / Pattern Overview

| Pattern | Core Tool / Idiom | Time Complexity | Key Benefit |
| --- | --- | --- | --- |
| Frequency counting | `collections.Counter` / `d.get(k, 0) + 1` | $O(N)$ | Histograms, vocab, anagram checks |
| Grouping / bucketing | `collections.defaultdict(list)` | $O(N)$ | Avoids `if k not in d` boilerplate |
| Inverted index | `dict[token, set[doc_id]]` | $O(T)$ build, $O(P)$ query | Fast keyword search / hybrid RAG |
| Memoization / caching | `@functools.cache` / `@lru_cache` | $O(1)$ cache hit | DP & expensive pure computations |
| Safe nested access | `deep_get(d, keys, default)` | $O(D)$ | Zero `KeyError`/`TypeError` cascades |
| Dispatch table | `dict[key, Callable]` | $O(1)$ | Replaces sprawling `if/elif` chains |
| Bijective mapping | Dual `fwd` + `rev` dicts | $O(1)$ both ways | Token ↔ ID vocab, code ↔ label |
| LRU / TTL cache | `OrderedDict` + `time.monotonic()` | $O(1)$ get/put | Rate-limited API & prompt caching |
| Dot-notation flatten/unflatten | Recursive key joining/splitting | $O(K)$ | Configs, MLflow params, JSON logs |

---

## 2. Core Pattern Templates

### 2.1 Frequency Counting & Grouping

```python
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import TypeVar

T = TypeVar("T")


def top_tokens(tokens: Iterable[str], k: int = 5) -> list[tuple[str, int]]:
    """Count token frequencies and return top k (token, count) pairs."""
    return Counter(tokens).most_common(k)


def bucket_anagrams(words: Iterable[str]) -> list[list[str]]:
    """Group words by sorted character signature."""
    buckets: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for word in words:
        buckets[tuple(sorted(word))].append(word)
    return list(buckets.values())
```

### 2.2 Inverted Index for Fast Keyword Search

```python
import re
from collections import defaultdict

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class InvertedIndex:
    """Minimal in-memory inverted index for exact-term AND/OR & TF scoring."""

    def __init__(self) -> None:
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)  # term -> {doc_id: tf}

    def add(self, doc_id: str, text: str) -> None:
        for term, count in Counter(tokenize(text)).items():
            self.postings[term][doc_id] = count

    def search(self, query: str, mode: str = "and", top_k: int = 5) -> list[tuple[str, int]]:
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            return []

        doc_sets = [set(self.postings.get(t, ())) for t in terms]
        if mode == "and":
            matched = set.intersection(*doc_sets) if all(doc_sets) else set()
        elif mode == "or":
            matched = set.union(*doc_sets) if doc_sets else set()
        else:
            raise ValueError(f"mode must be 'and' or 'or', got {mode!r}")

        scores = [
            (doc_id, sum(self.postings[t].get(doc_id, 0) for t in terms))
            for doc_id in matched
        ]
        return sorted(scores, key=lambda x: (-x[1], x[0]))[:top_k]
```

### 2.3 Memoization & Unhashable-Argument Caching

```python
from collections.abc import Callable
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=256)
def edit_distance(a: str, b: str) -> int:
    """Memoized Levenshtein distance (hashable args)."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    if a[0] == b[0]:
        return edit_distance(a[1:], b[1:])
    return 1 + min(
        edit_distance(a[1:], b),
        edit_distance(a, b[1:]),
        edit_distance(a[1:], b[1:]),
    )


def memoize_by(key_fn: Callable[..., Any]):
    """Cache decorator when raw args include unhashable dicts or lists."""
    def decorator(fn: Callable[..., Any]):
        cache: dict[Any, Any] = {}

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            key = key_fn(*args, **kwargs)
            if key not in cache:
                cache[key] = fn(*args, **kwargs)
            return cache[key]

        wrapper.cache = cache  # type: ignore[attr-defined]
        return wrapper
    return decorator
```

### 2.4 Nested Safe Access & Deep Merge

```python
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

_MISSING = object()


def deep_get(data: Any, path: Sequence[str | int], default: Any = None) -> Any:
    """Safely traverse nested dicts/lists; returns default if any step fails."""
    cur = data
    for key in path:
        if isinstance(cur, Mapping) and key in cur:
            cur = cur[key]
        elif isinstance(cur, list) and isinstance(key, int) and -len(cur) <= key < len(cur):
            cur = cur[key]
        else:
            return default
    return cur


def deep_set(data: dict[str, Any], path: Sequence[str], value: Any) -> None:
    """Set a nested key, creating intermediate dicts as needed."""
    cur = data
    for key in path[:-1]:
        nxt = cur.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[key] = nxt
        cur = nxt
    cur[path[-1]] = value


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge dicts without mutating inputs."""
    out = deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out
```

### 2.5 Dispatch Table (Replacing Long `if/elif` Chains)

```python
from collections.abc import Callable
from typing import Any

Handler = Callable[[str], str]

TRANSFORMS: dict[str, Handler] = {
    "lower": str.lower,
    "upper": str.upper,
    "strip": str.strip,
    "collapse_ws": lambda s: " ".join(s.split()),
}


def apply_transform(name: str, text: str) -> str:
    """Dispatch by key with an explicit error on unknown commands."""
    handler = TRANSFORMS.get(name)
    if handler is None:
        raise ValueError(f"Unknown transform {name!r}; expected one of {sorted(TRANSFORMS)}")
    return handler(text)
```

### 2.6 Bijective Mapping (`BiMap`)

```python
from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class BiMap(Generic[K, V]):
    """Strict 1-to-1 dictionary supporting O(1) lookup in both directions."""

    def __init__(self, initial: dict[K, V] | None = None) -> None:
        self.fwd: dict[K, V] = {}
        self.rev: dict[V, K] = {}
        if initial:
            for k, v in initial.items():
                self.put(k, v)

    def put(self, key: K, val: V) -> None:
        if key in self.fwd:
            del self.rev[self.fwd[key]]
        if val in self.rev:
            del self.fwd[self.rev[val]]
        self.fwd[key] = val
        self.rev[val] = key

    def get_by_key(self, key: K, default: V | None = None) -> V | None:
        return self.fwd.get(key, default)

    def get_by_val(self, val: V, default: K | None = None) -> K | None:
        return self.rev.get(val, default)
```

### 2.7 LRU Cache & TTL Cache Sketches

```python
import time
from collections import OrderedDict
from typing import Any


class LRUCache:
    """O(1) get/put Least Recently Used cache backed by OrderedDict."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = capacity
        self._store: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any, default: Any = None) -> Any:
        if key not in self._store:
            return default
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: Any, value: Any) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = value
        if len(self._store) > self.capacity:
            self._store.popitem(last=False)


class TTLCache:
    """Simple bounded TTL cache using monotonic clock (immune to NTP jumps)."""

    def __init__(self, ttl_seconds: float, max_size: int = 1024) -> None:
        self.ttl = ttl_seconds
        self.max_size = max_size
        self._store: OrderedDict[Any, tuple[float, Any]] = OrderedDict()

    def get(self, key: Any, default: Any = None) -> Any:
        entry = self._store.get(key)
        if entry is None:
            return default
        expires_at, value = entry
        if time.monotonic() >= expires_at:
            del self._store[key]
            return default
        self._store.move_to_end(key)
        return value

    def put(self, key: Any, value: Any) -> None:
        self._store[key] = (time.monotonic() + self.ttl, value)
        self._store.move_to_end(key)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)
```

### 2.8 Flattening & Unflattening Dot-Notation Keys

```python
from typing import Any


def flatten_dots(d: dict[str, Any], parent: str = "", sep: str = ".") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        full_key = f"{parent}{sep}{k}" if parent else k
        if isinstance(v, dict) and v:
            out.update(flatten_dots(v, full_key, sep))
        else:
            out[full_key] = v
    return out


def unflatten_dots(flat: dict[str, Any], sep: str = ".") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for compound_key, val in flat.items():
        parts = compound_key.split(sep)
        cur = out
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = val
    return out
```

---

## 3. Examples with Expected Outputs

```python
# Inverted index
idx = InvertedIndex()
idx.add("d1", "Python dicts enable fast lookup and fast caching")
idx.add("d2", "RAG pipelines combine vector search and keyword search")
idx.add("d3", "Fast Python RAG with hybrid search")
print("AND 'python fast':", idx.search("python fast", mode="and"))
print("OR 'vector caching':", idx.search("vector caching", mode="or"))

# Dispatch table
print("transform:", apply_transform("collapse_ws", "  hello   rag\tworld  "))

# BiMap
vocab = BiMap({"<pad>": 0, "<unk>": 1, "token": 2})
print("token->id:", vocab.get_by_key("token"), "id->token:", vocab.get_by_val(1))

# LRU Cache
cache = LRUCache(capacity=2)
cache.put("a", 1)
cache.put("b", 2)
_ = cache.get("a")  # 'a' is now most recently used
cache.put("c", 3)   # evicts 'b'
print("lru:", cache.get("a"), cache.get("b"), cache.get("c"))

# Dot-notation round-trip
nested = {"model": {"name": "bge", "dim": 384}, "seed": 42}
flat = flatten_dots(nested)
print("flat:", flat)
print("round-trip ok:", unflatten_dots(flat) == nested)
```

**Expected Output:**
```text
AND 'python fast': [('d1', 3), ('d3', 2)]
OR 'vector caching': [('d1', 1), ('d2', 1)]
transform: hello rag world
token->id: 2 id->token: <unk>
lru: 1 None 3
flat: {'model.name': 'bge', 'model.dim': 384, 'seed': 42}
round-trip ok: True
```

---

## 4. Practical Real-World / Project Use Cases

- **Hybrid RAG (BM25/Keyword + Dense):** Maintain an `InvertedIndex` alongside FAISS/Qdrant to catch exact part numbers, API names, and acronyms that dense embeddings miss.
- **Tokenizer / Label Encoders:** `BiMap` converts class names ↔ integer IDs in ML training and decoding without desynchronized dicts.
- **LLM Response & Prompt Caching:** `TTLCache` / `LRUCache` cuts API bills during eval loops and repeated user queries.
- **MLflow / W&B Hyperparameter Logging:** `flatten_dots(config)` turns nested YAML configs into flat experiment tracking parameters.
- **Plugin / Tool Calling Routers:** Dispatch tables route LLM tool call names directly to Python functions instead of brittle `if tool_name == ...` chains.

---

## 5. Common Mistakes & Solutions

```python
# ❌ Bad: setdefault evaluates the default object on every call!
groups = {}
for k, v in pairs:
    groups.setdefault(k, []).append(v)  # allocates a throwaway [] even when k exists

# ✅ Good: defaultdict only calls list() on missing keys
groups = defaultdict(list)
for k, v in pairs:
    groups[k].append(v)
```

```python
# ❌ Bad: mutating dict size while iterating
for k, v in scores.items():
    if v < 0:
        del scores[k]  # RuntimeError: dictionary changed size during iteration

# ✅ Good: iterate over a snapshot or rebuild with a dict comprehension
scores = {k: v for k, v in scores.items() if v >= 0}
```

```python
# ❌ Bad: time.time() for TTL (breaks if system clock shifts)
expires = time.time() + 60

# ✅ Good: time.monotonic() always moves forward
expires = time.monotonic() + 60
```

| Mistake | Fix |
| --- | --- |
| Using `if k in d` followed by `d[k]` on hot paths | `val = d.get(k)` (single hash lookup) |
| Using `d["a"]["b"]` on untrusted API dicts | Use `deep_get(d, ("a", "b"))` |
| Leaving `@lru_cache` on methods of short-lived objects | Keeps strong ref to `self` (memory leak!); cache standalone functions or use `weakref` |
| Unflattening keys that literally contain `.` | Choose a safe separator like `"/"` or `"__"` |

---

## 6. When to Use Which Pattern

| Requirement | Pattern |
| --- | --- |
| Count occurrences | `Counter` |
| Group values into lists/sets | `defaultdict(list)` / `defaultdict(set)` |
| Two-way unique ID mapping | `BiMap` |
| Branching on strings/enums to run logic | Dispatch table (`dict[str, Callable]`) |
| Bounded memory cache of pure results | `@lru_cache` / `LRUCache` |
| Expiring cache of external API results | `TTLCache` with `time.monotonic()` |
| Exact keyword lookup over small/medium docs | `InvertedIndex` (use SQLite FTS5 / Tantivy for >100k docs) |

---

## 7. Practice Exercises

1. **(Easy) First Unique Character:** Return the index of the first non-repeating character in a string, or `-1`.
   <details><summary>Solution</summary>

   ```python
   from collections import Counter

   def first_unique_char(s: str) -> int:
       counts = Counter(s)
       for i, ch in enumerate(s):
           if counts[ch] == 1:
               return i
       return -1
   ```
   </details>

2. **(Easy) Invert Non-Unique Dictionary:** Invert `dict[str, str]` where multiple keys may share the same value, producing `dict[str, list[str]]`.
   <details><summary>Solution</summary>

   ```python
   from collections import defaultdict

   def invert_dict(d: dict[str, str]) -> dict[str, list[str]]:
       out: dict[str, list[str]] = defaultdict(list)
       for k, v in d.items():
           out[v].append(k)
       return dict(out)
   ```
   </details>

3. **(Medium) Isomorphic Strings (Bijection Check):** Return `True` if characters in `s` map bijectively to characters in `t`.
   <details><summary>Solution</summary>

   ```python
   def is_isomorphic(s: str, t: str) -> bool:
       if len(s) != len(t):
           return False
       s_to_t: dict[str, str] = {}
       t_to_s: dict[str, str] = {}
       for a, b in zip(s, t, strict=True):
           if s_to_t.get(a, b) != b or t_to_s.get(b, a) != a:
               return False
           s_to_t[a] = b
           t_to_s[b] = a
       return True
   ```
   </details>

4. **(Medium) Deep Diff Two Configs:** Return flat dot-keys where two nested dicts differ as `{key: (old_val, new_val)}`.
   <details><summary>Solution</summary>

   ```python
   def diff_configs(old: dict, new: dict) -> dict[str, tuple]:
       f_old, f_new = flatten_dots(old), flatten_dots(new)
       missing = object()
       diffs = {}
       for k in f_old.keys() | f_new.keys():
           v1, v2 = f_old.get(k, missing), f_new.get(k, missing)
           if v1 != v2:
               diffs[k] = (None if v1 is missing else v1, None if v2 is missing else v2)
       return diffs
   ```
   </details>

5. **(Advanced) Time-Aware Key-Value Store:** Implement `set(key, val, ts)` and `get(key, ts)` returning the value with the largest timestamp `<= ts`.
   <details><summary>Solution</summary>

   ```python
   from bisect import bisect_right
   from collections import defaultdict

   class TimeMap:
       def __init__(self) -> None:
           self.times: dict[str, list[int]] = defaultdict(list)
           self.vals: dict[str, list[str]] = defaultdict(list)

       def set(self, key: str, value: str, timestamp: int) -> None:
           self.times[key].append(timestamp)
           self.vals[key].append(value)

       def get(self, key: str, timestamp: int) -> str:
           ts_list = self.times.get(key)
           if not ts_list:
               return ""
           idx = bisect_right(ts_list, timestamp) - 1
           return self.vals[key][idx] if idx >= 0 else ""
   ```
   </details>

---

## 8. Quick Revision Summary

- **Never write manual counter boilerplate:** use `Counter` or `defaultdict(list)`.
- **Never mutate a dict while iterating** over it; build a new dict or iterate over `list(d.keys())`.
- **Replace `if/elif` chains** with a dispatch dict mapping names → callables.
- **Keep `BiMap` in sync** by removing old reverse/forward links on overwrite.
- **Use `OrderedDict` + `time.monotonic()`** for clean O(1) LRU/TTL caches.
- **Avoid `@lru_cache` on instance methods** unless you intentionally manage object lifetimes.

---

## Related Notes

- [Data Manipulation Patterns](./data_manipulation.md)
- [API and JSON Processing](./api_and_json_processing.md)
- [Dictionaries](../01_Python_Collections/dictionaries.md)
- [Collections Module](../01_Python_Collections/collections_module.md)
- [Sets](../01_Python_Collections/sets.md)
- [Functools](../07_Python_Utilities/functools.md)
- [Common Python Mistakes](../10_Quick_Revision/common_python_mistakes.md)
