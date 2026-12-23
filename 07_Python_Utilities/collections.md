# `collections` Utility Recipes (Cross-Module Cheat Sheet)

## 1. Brief Topic Introduction

This page is **NOT** a duplicate reference of `collections` internals. For full API docs, methods, and behavior of `Counter`, `defaultdict`, `deque`, `OrderedDict`, `ChainMap`, and `namedtuple`, read [../01_Python_Collections/collections_module.md](../01_Python_Collections/collections_module.md).

Here, we treat `collections` as a **composition layer** paired with `heapq`, `bisect`, `itertools`, and `dataclasses` to solve real engineering utilities in a few copy-pasteable lines.

> **Python 3.11+ Compatibility Note:** All recipes use standard Python 3.11+ built-in generics (`dict[...]`, `list[...]`). Prefer `dataclasses.dataclass(slots=True, frozen=True)` when you need typed/defaulted immutable records over `namedtuple`.

---

## 2. Important Syntax (Composition Matrix)

| Utility Pattern | Stdlib Combo | Time / Space |
| --- | --- | --- |
| **Bounded LRU cache** | `OrderedDict` (`.move_to_end` + `.popitem(last=False)`) | O(1) get/put, O(capacity) |
| **Layered config lookup** | `ChainMap(cli, env, file_cfg, defaults)` | O(1) per layer, zero-copy |
| **Sliding log context** | `deque(maxlen=N)` + streaming generator | O(1) append, O(N) memory |
| **Nested aggregation** | `defaultdict(Counter)` | O(1) amortized update |
| **Streaming Top-K** | `Counter` + `heapq.nlargest` / min-heap | O(n log K) vs O(n log n) sort |
| **Latency/quantile bucketing** | `bisect.bisect_left` + `Counter` | O(log B) per sample |
| **Ordered event grouping** | `namedtuple` / `dataclass` + `itertools.groupby` | O(n log n) sort + O(n) pass |

---

## 3. Commonly Used Methods & Functions (Quick Recall)

> Deep dives live in [collections_module.md](../01_Python_Collections/collections_module.md).

| Class / Helper | Key Operations Used in Recipes |
| --- | --- |
| `Counter` | `Counter(it)`, `.update()`, `.most_common(k)`, `c1 + c2` |
| `defaultdict` | `defaultdict(list)`, `defaultdict(Counter)`, `defaultdict(set)` |
| `deque` | `deque(maxlen=n)`, `.append()`, `.appendleft()`, `.popleft()` |
| `OrderedDict` | `.move_to_end(k)`, `.popitem(last=False)` |
| `ChainMap` | `ChainMap(top, mid, base)`, `.new_child(override)`, `.maps` |
| `namedtuple` / `dataclass` | Lightweight structured records for heaps, keys, and logs |
| `heapq` | `heappush`, `heappushpop`, `nlargest`, `nsmallest` |
| `bisect` | `bisect_left`, `bisect_right` |

---

## 4. Syntax Examples with Expected Outputs

### 4.1 Minimal O(1) LRU Cache Sketch (`OrderedDict`)

```python
from collections import OrderedDict
from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")

class LRUCache(Generic[K, V]):
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._store: OrderedDict[K, V] = OrderedDict()

    def get(self, key: K) -> V | None:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: K, value: V) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = value
        if len(self._store) > self.capacity:
            self._store.popitem(last=False)

cache = LRUCache[str, int](2)
cache.put("a", 1)
cache.put("b", 2)
_ = cache.get("a")  # promotes "a"
cache.put("c", 3)   # evicts "b"
print(list(cache._store.items()))
```

**Expected Output:**
```text
[('a', 1), ('c', 3)]
```

### 4.2 Config Layering (`ChainMap`)

```python
from collections import ChainMap

defaults = {"model": "gpt-4o-mini", "timeout": 30, "retries": 3}
env_cfg = {"timeout": 15}
cli_flags = {"model": "gpt-4o"}

# Precedence: CLI > env > defaults (mutations write ONLY to first dict)
cfg = ChainMap(cli_flags, env_cfg, defaults)
print(cfg["model"], cfg["timeout"], cfg["retries"])
print(dict(cfg))
```

**Expected Output:**
```text
gpt-4o 15 3
{'model': 'gpt-4o', 'timeout': 15, 'retries': 3}
```

### 4.3 Multi-Dict Aggregation (`defaultdict(Counter)`)

```python
from collections import Counter, defaultdict

events = [
    ("api", "200"), ("api", "500"), ("api", "200"),
    ("auth", "200"), ("auth", "401"), ("api", "429"),
]

counts: dict[str, Counter[str]] = defaultdict(Counter)
for service, status in events:
    counts[service][status] += 1

print({svc: c.most_common() for svc, c in counts.items()})
```

**Expected Output:**
```text
{'api': [('200', 2), ('500', 1), ('429', 1)], 'auth': [('200', 1), ('401', 1)]}
```

### 4.4 Latency Histogram Bucketing (`bisect` + `Counter`)

```python
from bisect import bisect_left
from collections import Counter

bounds_ms = [50, 100, 250, 500]
labels = ["<=50", "51-100", "101-250", "251-500", ">500"]
latencies = [12, 48, 75, 120, 250, 490, 900, 51]

# bisect_left keeps upper bounds inclusive (e.g. 250 -> "101-250")
hist = Counter(labels[bisect_left(bounds_ms, x)] for x in latencies)
print({lbl: hist[lbl] for lbl in labels})
```

**Expected Output:**
```text
{'<=50': 2, '51-100': 2, '101-250': 2, '251-500': 1, '>500': 1}
```

---

## 5. Practical Real-World Examples

### 5.1 Log Windowing: Capture N Lines Before Every ERROR (`deque(maxlen=N)`)

```python
from collections import deque
from typing import Iterable, Iterator

def errors_with_context(lines: Iterable[str], context: int = 2) -> Iterator[list[str]]:
    prev: deque[str] = deque(maxlen=context)
    for line in lines:
        if "ERROR" in line:
            yield [*prev, line]
            prev.clear()
        else:
            prev.append(line)

logs = [
    "INFO boot",
    "INFO load_model",
    "WARN slow_disk",
    "ERROR oom_killed",
    "INFO restart",
    "INFO ready",
]
print(list(errors_with_context(logs, context=2)))
```

**Expected Output:**
```text
[['INFO load_model', 'WARN slow_disk', 'ERROR oom_killed']]
```

### 5.2 Streaming Top-K Slowest Requests (`heapq` + `dataclass`)

```python
from dataclasses import dataclass
import heapq

@dataclass(order=True, frozen=True, slots=True)
class RequestMetric:
    latency_ms: float
    endpoint: str

def top_k_slowest(stream, k: int = 2) -> list[RequestMetric]:
    heap: list[RequestMetric] = []
    for item in stream:
        if len(heap) < k:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heappushpop(heap, item)
    return sorted(heap, reverse=True)

metrics = [
    RequestMetric(120, "/chat"),
    RequestMetric(950, "/embed"),
    RequestMetric(310, "/rerank"),
    RequestMetric(1420, "/chat"),
]
print(top_k_slowest(metrics, k=2))
```

**Expected Output:**
```text
[RequestMetric(latency_ms=1420, endpoint='/chat'), RequestMetric(latency_ms=950, endpoint='/embed')]
```

### 5.3 Token Budget Window Over Streaming Docs (`deque` + `namedtuple`)

```python
from collections import deque, namedtuple

Doc = namedtuple("Doc", ["id", "tokens"])

def pack_token_window(docs: list[Doc], budget: int) -> list[list[str]]:
    window: deque[Doc] = deque()
    used = 0
    snapshots = []
    for doc in docs:
        while window and used + doc.tokens > budget:
            used -= window.popleft().tokens
        if doc.tokens <= budget:
            window.append(doc)
            used += doc.tokens
        snapshots.append([d.id for d in window])
    return snapshots

print(pack_token_window([Doc("d1", 4), Doc("d2", 5), Doc("d3", 3), Doc("d4", 4)], budget=8))
```

**Expected Output:**
```text
[['d1'], ['d2'], ['d2', 'd3'], ['d3', 'd4']]
```

---

## 6. Common Mistakes & Solutions

| ❌ Mistake | Why It Breaks | ✅ Solution |
| --- | --- | --- |
| Using `list.pop(0)` for sliding windows / queues | O(n) shift on every pop; degrades to O(n²) | Use `collections.deque` with `.popleft()` (O(1)) |
| Writing to `ChainMap` expecting to update the base dict | Mutations always target `maps[0]` | Use `cfg = cfg.new_child(override)` for scoped overrides |
| Forgetting to filter `None` values from CLI dicts before `ChainMap` | `{"timeout": None}` shadows the valid lower-layer default | `{k: v for k, v in cli.items() if v is not None}` |
| Using `sorted(huge_stream, reverse=True)[:k]` | O(n log n) time and O(n) RAM | Use `heapq` bounded min-heap (O(n log k) time, O(k) RAM) |
| Calling `bisect_left`/`bisect_right` on unsorted thresholds | Silently returns wrong bucket index | Keep threshold list strictly sorted ascending |
| Re-implementing `@lru_cache` manually when a decorator suffices | Extra bug surface (thread-safety, stats) | Use `functools.lru_cache` unless you need custom eviction/TTL |

---

## 7. When to Use Each Pattern

| Engineering Problem | Go-To Recipe | Cross-Reference |
| --- | --- | --- |
| Function return memoization | `functools.lru_cache` | [functools.md](./functools.md) |
| Custom cache eviction / TTL / byte-limit | `OrderedDict` + metadata dict | [collections_module.md](../01_Python_Collections/collections_module.md) |
| Defaults < file < env < CLI override | `ChainMap` | [pathlib_and_os.md](./pathlib_and_os.md) |
| Last-N lines / rolling buffer | `deque(maxlen=N)` | [itertools.md](./itertools.md) (`sliding_window`) |
| 2D frequency table (`group -> key -> count`) | `defaultdict(Counter)` | [json_and_csv.md](./json_and_csv.md) |
| Top-K over unbounded stream | `heapq` min-heap | [collections_module.md](../01_Python_Collections/collections_module.md) |
| Numeric range binning / histograms | `bisect_left` + `Counter` | — |

---

## 8. Practice Exercises

1. **(Easy) Scoped Overrides:** Given a `ChainMap` of config defaults, write a helper that temporarily overrides `temperature=0.0` via `.new_child()` without mutating the parent map.
   <details><summary>Solution</summary>

   ```python
   from collections import ChainMap

   base = ChainMap({"temperature": 0.7, "model": "gpt-4o"})
   scoped = base.new_child({"temperature": 0.0})
   print(scoped["temperature"], base["temperature"])
   # 0.0 0.7
   ```
   </details>

2. **(Easy) Rolling Mean Tracker:** Write a `MovingAvg(k)` class backed by `deque(maxlen=k)` that updates in O(1) without recomputing `sum()` each time.
   <details><summary>Solution</summary>

   ```python
   from collections import deque

   class MovingAvg:
       def __init__(self, k: int):
           self.buf: deque[float] = deque(maxlen=k)
           self.total = 0.0

       def add(self, x: float) -> float:
           if len(self.buf) == self.buf.maxlen:
               self.total -= self.buf[0]
           self.buf.append(x)
           self.total += x
           return self.total / len(self.buf)

   ma = MovingAvg(3)
   print([round(ma.add(x), 2) for x in [1, 2, 3, 6]])
   # [1.0, 1.5, 2.0, 3.67]
   ```
   </details>

3. **(Medium) Error Rate by Service:** Given `(service, status_code)` tuples, use `defaultdict(Counter)` to compute each service's 5xx error rate.
   <details><summary>Solution</summary>

   ```python
   from collections import Counter, defaultdict

   data = [("api", 200), ("api", 503), ("api", 200), ("db", 500), ("db", 500)]
   agg = defaultdict(Counter)
   for svc, code in data:
       agg[svc]["5xx" if 500 <= code < 600 else "other"] += 1

   rates = {s: round(c["5xx"] / sum(c.values()), 2) for s, c in agg.items()}
   print(rates)
   # {'api': 0.33, 'db': 1.0}
   ```
   </details>

4. **(Medium) Merge Two Counters + Top-2:** Combine two shard token `Counter`s and extract the top 2 tokens using `heapq.nlargest` without sorting the whole vocab.
   <details><summary>Solution</summary>

   ```python
   from collections import Counter
   import heapq

   c1 = Counter({"the": 10, "rag": 7, "llm": 4})
   c2 = Counter({"rag": 8, "agent": 9, "the": 2})
   merged = c1 + c2
   print(heapq.nlargest(2, merged.items(), key=lambda kv: kv[1]))
   # [('rag', 15), ('the', 12)]
   ```
   </details>

5. **(Advanced) TTL Cache Sketch:** Extend the `OrderedDict` LRU cache so entries expire after `ttl` seconds (pass a clock function for deterministic testing).
   <details><summary>Solution</summary>

   ```python
   from collections import OrderedDict

   class TTLLRUCache:
       def __init__(self, cap: int, ttl: float, clock):
           self.cap, self.ttl, self.clock = cap, ttl, clock
           self.store: OrderedDict[str, tuple[object, float]] = OrderedDict()

       def get(self, k: str):
           if k not in self.store:
               return None
           val, exp = self.store[k]
           if self.clock() >= exp:
               del self.store[k]
               return None
           self.store.move_to_end(k)
           return val

       def put(self, k: str, v: object) -> None:
           self.store[k] = (v, self.clock() + self.ttl)
           self.store.move_to_end(k)
           if len(self.store) > self.cap:
               self.store.popitem(last=False)

   t = [0.0]
   c = TTLLRUCache(2, ttl=5.0, clock=lambda: t[0])
   c.put("k", "v")
   t[0] = 6.0
   print(c.get("k"))
   # None
   ```
   </details>

---

## 9. Quick Revision Summary

- Don't duplicate deep dives — see [../01_Python_Collections/collections_module.md](../01_Python_Collections/collections_module.md) for full `collections` internals.
- `OrderedDict`: clean O(1) LRU / TTL cache backing store.
- `ChainMap`: zero-copy layered configuration (`cli > env > file > defaults`).
- `deque(maxlen=N)`: O(1) rolling buffers and log error context windows.
- `defaultdict(Counter)`: multi-dimensional counting and aggregation.
- Pair `heapq` for streaming Top-K and `bisect` for O(log B) histogram bucketing.

## Related Notes

- [../01_Python_Collections/collections_module.md](../01_Python_Collections/collections_module.md) — **Deep-dive reference** for all `collections` classes
- [itertools.md](./itertools.md) — `sliding_window`, `groupby`, and lazy stream composition
- [functools.md](./functools.md) — Production `@lru_cache` / `@cache` decorators
- [../08_Practical_Coding_Patterns/](../08_Practical_Coding_Patterns/) — Data-structure and algorithmic problem-solving patterns
