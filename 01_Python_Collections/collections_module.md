# `collections`, `heapq`, and `bisect`

Python's standard library extends the built-in containers with specialized, C-accelerated data structures:

- **`collections`**: `Counter`, `defaultdict`, `deque`, `OrderedDict`, `namedtuple`, `ChainMap`
- **`heapq`**: Binary min-heap operations directly on a plain `list` (priority queues, top-$k$, streaming medians)
- **`bisect`**: Binary search & sorted insertion on sorted sequences

*(For lazy combinators, sliding windows, grouping, and prefix sums, also see [itertools.md](../07_Python_Utilities/itertools.md).)*

---

## Important Syntax

| Tool | Import & Constructor | Core Role |
| --- | --- | --- |
| `Counter` | `from collections import Counter`<br>`c = Counter(iterable)` | Hashable frequency counter & multiset |
| `defaultdict` | `from collections import defaultdict`<br>`d = defaultdict(list)` | Dict with lazy default factory on missing key |
| `deque` | `from collections import deque`<br>`q = deque(it, maxlen=None)` | Doubly-ended queue ($O(1)$ both ends) |
| `OrderedDict` | `from collections import OrderedDict`<br>`od = OrderedDict()` | Order-sensitive dict with `move_to_end()` |
| `namedtuple` | `from collections import namedtuple`<br>`Pt = namedtuple("Pt", ["x", "y"])` | Lightweight immutable record (or `typing.NamedTuple`) |
| `ChainMap` | `from collections import ChainMap`<br>`cm = ChainMap(override, defaults)` | Zero-copy layered mapping view |
| `heapq` | `import heapq`<br>`heapq.heapify(arr)` | In-place binary **min-heap** on a `list` |
| `bisect` | `import bisect`<br>`bisect.bisect_left(sorted_a, x)` | Binary search returning insertion index |

---

## Commonly Used Methods & Functions

### `collections`

| Type | Key Methods / Operators | Complexity / Behavior |
| --- | --- | --- |
| `Counter` | `most_common(k)`, `elements()`, `total()` (3.10+), `update()`, `subtract()`, `+`, `-`, `&`, `\|`, `c == d`, `<=` | `most_common(k)` uses `heapq.nlargest` ($O(n \log k)$) when $k \ll n$ |
| `defaultdict` | `defaultdict(factory)`, `d[missing]` calls `factory()` | **Note:** `d.get(k)` does **not** invoke the factory |
| `deque` | `append`, `appendleft`, `pop`, `popleft`, `extend`, `extendleft`, `rotate(k)`, `maxlen` | Ends: $O(1)$; index `q[i]`: $O(n)$ (middle slow!) |
| `OrderedDict` | `move_to_end(k, last=True)`, `popitem(last=True)` | Unlike `dict`, `od1 == od2` **checks order too** |
| `namedtuple` | `_replace(**kw)`, `_asdict()`, `_fields`, `defaults=(...)` | Immutable, low memory (`__slots__`-like), tuple-compatible |
| `ChainMap` | `maps`, `new_child(m)`, `parents` | Reads scan left→right; writes/deletes hit **only `maps[0]`** |

### `heapq` (Min-Heap on `list`)

| Function | Behavior | Time Complexity |
| --- | --- | --- |
| `heapify(x)` | Convert list `x` into a valid min-heap in place | **$O(n)$** (Floyd's bottom-up) |
| `heappush(h, item)` | Push item maintaining heap invariant | $O(\log n)$ |
| `heappop(h)` | Pop & return smallest item (`IndexError` if empty) | $O(\log n)$ |
| `heappushpop(h, item)` | Push then pop smallest (faster than separate calls) | $O(\log n)$ |
| `heapreplace(h, item)` | Pop smallest then push `item` (heap must be non-empty) | $O(\log n)$ |
| `nlargest(k, it, key=...)` | Top-$k$ largest elements descending | $O(n \log k)$ |
| `nsmallest(k, it, key=...)` | Top-$k$ smallest elements ascending | $O(n \log k)$ |
| `merge(*sorted_its, key=...)` | Lazy k-way merge of already-sorted iterables | $O(n \log k)$ total |

> **Max-heap tip:** Python `heapq` is min-heap only. Store negated numbers `(-priority, item)` (or in Python 3.14+ check newer helpers if available; `-val` works everywhere in Python 3.11–3.13).

### `bisect` (Requires **Sorted** Sequence)

| Function | Behavior | Time Complexity |
| --- | --- | --- |
| `bisect_left(a, x, lo=0, hi=len(a), key=...)` | First index `i` where `a[i] >= x` (lower bound) | $O(\log n)$ |
| `bisect_right(a, x, ...)` / `bisect(...)` | First index `i` where `a[i] > x` (upper bound) | $O(\log n)$ |
| `insort_left(a, x, ...)` | Insert `x` keeping sorted order (left of equals) | $O(\log n)$ search + **$O(n)$ shift** |
| `insort_right(a, x, ...)` / `insort(...)` | Insert `x` keeping sorted order (right of equals) | $O(\log n)$ search + **$O(n)$ shift** |

*(Python 3.10+ added `key=` to all `bisect` functions.)*

---

## Syntax Examples with Expected Outputs

### 1. `Counter` Multiset Arithmetic & Missing Keys

```python
from collections import Counter

a = Counter(["cat", "dog", "cat", "bird", "cat"])
b = Counter({"cat": 1, "dog": 2, "fish": 1})

print("top 2:", a.most_common(2))
print("missing:", a["zebra"])          # returns 0 without inserting!
print("total:", a.total())             # Python 3.10+
print("union (max):", a | b)
print("inter (min):", a & b)
print("diff (>0 only):", a - b)        # drops zero & negative counts
```

**Expected Output:**
```text
top 2: [('cat', 3), ('dog', 1)]
missing: 0
total: 5
union (max): Counter({'cat': 3, 'dog': 2, 'bird': 1, 'fish': 1})
inter (min): Counter({'cat': 1, 'dog': 1})
diff (>0 only): Counter({'cat': 2, 'bird': 1})
```

### 2. `defaultdict`, `OrderedDict`, `namedtuple`, and `ChainMap`

```python
from collections import defaultdict, OrderedDict, namedtuple, ChainMap

# defaultdict with nested factory
graph = defaultdict(list)
for u, v in [(0, 1), (0, 2), (1, 2)]:
    graph[u].append(v)
print("graph:", dict(graph))

# OrderedDict: equality respects key order + O(1) move_to_end
od1 = OrderedDict([("a", 1), ("b", 2)])
od2 = OrderedDict([("b", 2), ("a", 1)])
print("od equal?:", od1 == od2, "| plain dict equal?:", dict(od1) == dict(od2))
od1.move_to_end("a")
print("after move_to_end:", list(od1.items()))

# namedtuple with defaults
Token = namedtuple("Token", ["text", "score"], defaults=[1.0])
tok = Token("python")
print(tok, "->", tok._replace(score=0.95)._asdict())

# ChainMap: layered config (CLI > env > defaults)
defaults = {"lr": 1e-3, "batch_size": 32, "device": "cpu"}
env = {"device": "cuda"}
cli = {"batch_size": 64}
cfg = ChainMap(cli, env, defaults)
print("resolved:", cfg["batch_size"], cfg["device"], cfg["lr"])
```

**Expected Output:**
```text
graph: {0: [1, 2], 1: [2]}
od equal?: False | plain dict equal?: True
after move_to_end: [('b', 2), ('a', 1)]
Token(text='python', score=1.0) -> {'text': 'python', 'score': 0.95}
resolved: 64 cuda 0.001
```

### 3. `deque` With Bounded `maxlen` & Rotation

```python
from collections import deque

ring = deque(maxlen=3)
for x in [10, 20, 30, 40]:
    ring.append(x)
print("ring:", list(ring))          # oldest (10) evicted automatically

ring.rotate(1)                      # right shift by 1
print("rotated right:", list(ring))
```

**Expected Output:**
```text
ring: [20, 30, 40]
rotated right: [40, 20, 30]
```

### 4. `heapq` & `bisect`

```python
import heapq
import bisect

# heapify is O(n)
scores = [0.42, 0.91, 0.67, 0.85, 0.33, 0.78]
print("top 3:", heapq.nlargest(3, scores))

h = scores[:]
heapq.heapify(h)
print("smallest 2:", heapq.heappop(h), heapq.heappop(h))

# bisect range lookup (sorted list!)
arr = [10, 20, 20, 20, 30, 40]
lo = bisect.bisect_left(arr, 20)
hi = bisect.bisect_right(arr, 20)
print(f"20 occupies indices [{lo}, {hi}), count={hi - lo}")

# Python 3.10+ key= in bisect
grades = [(60, "D"), (70, "C"), (80, "B"), (90, "A")]
idx = bisect.bisect_right(grades, 85, key=lambda g: g[0])
print("score 85 -> grade:", grades[idx - 1][1])
```

**Expected Output:**
```text
top 3: [0.91, 0.85, 0.78]
smallest 2: 0.33 0.42
20 occupies indices [1, 4), count=3
score 85 -> grade: B
```

---

## Practical Real-World Examples

### 1. ML Dataset Label Counting & Class Weighting (`Counter`)

```python
from collections import Counter

y_train = ["neg", "neg", "neg", "neg", "pos", "pos", "neutral"]
counts = Counter(y_train)
n_samples = counts.total()
n_classes = len(counts)

# Balanced class weights: N / (C * count_c)
weights = {cls: round(n_samples / (n_classes * cnt), 3) for cls, cnt in counts.items()}
print("counts:", dict(counts))
print("class_weights:", weights)
```

**Expected Output:**
```text
counts: {'neg': 4, 'pos': 2, 'neutral': 1}
class_weights: {'neg': 0.583, 'pos': 1.167, 'neutral': 2.333}
```

### 2. Shortest Path in Unweighted Graph via BFS (`deque`)

```python
from collections import deque

def bfs_shortest_path(
    adj: dict[str, list[str]], start: str, goal: str
) -> list[str] | None:
    if start == goal:
        return [start]
    q = deque([start])
    parent: dict[str, str | None] = {start: None}
    while q:
        node = q.popleft()
        for nxt in adj.get(node, []):
            if nxt not in parent:
                parent[nxt] = node
                if nxt == goal:
                    path = [goal]
                    while (prev := parent[path[-1]]) is not None:
                        path.append(prev)
                    return path[::-1]
                q.append(nxt)
    return None

graph = {
    "A": ["B", "C"],
    "B": ["D", "E"],
    "C": ["F"],
    "D": [],
    "E": ["F"],
    "F": [],
}
print("path A->F:", bfs_shortest_path(graph, "A", "F"))
```

**Expected Output:**
```text
path A->F: ['A', 'C', 'F']
```

### 3. Top-K Streaming Retrieval Scores (`heapq`)

Maintain only a min-heap of size $k$ to find the top-$k$ documents across a huge stream in $O(N \log k)$ time and **$O(k)$ memory**.

```python
import heapq
from collections.abc import Iterable

def top_k_docs(stream: Iterable[tuple[float, str]], k: int) -> list[tuple[float, str]]:
    heap: list[tuple[float, str]] = []
    for score, doc_id in stream:
        if len(heap) < k:
            heapq.heappush(heap, (score, doc_id))
        elif score > heap[0][0]:
            heapq.heapreplace(heap, (score, doc_id))
    return sorted(heap, key=lambda x: -x[0])

scores = [(0.12, "d1"), (0.94, "d2"), (0.55, "d3"), (0.88, "d4"), (0.91, "d5")]
print("top 3 docs:", top_k_docs(scores, k=3))
```

**Expected Output:**
```text
top 3 docs: [(0.94, 'd2'), (0.91, 'd5'), (0.88, 'd4')]
```

### 4. Weighted Sampling / CDF Lookup (`bisect`)

```python
import bisect
from itertools import accumulate

probs = [0.1, 0.3, 0.4, 0.2]
labels = ["A", "B", "C", "D"]
cdf = list(accumulate(probs))          # [0.1, 0.4, 0.8, 1.0]

for u in [0.05, 0.25, 0.79, 0.95]:
    idx = bisect.bisect_right(cdf, u)
    print(f"u={u:.2f} -> {labels[idx]}")
```

**Expected Output:**
```text
u=0.05 -> A
u=0.25 -> B
u=0.79 -> C
u=0.95 -> D
```

---

## Common Mistakes & Solutions

### 1. Calling `bisect` on an Unsorted List

```python
import bisect

# ❌ Bad: silently returns garbage index!
arr = [5, 1, 9, 3]
print(bisect.bisect_left(arr, 3))  # 1 (meaningless!)

# ✅ Good: sort first (or maintain sorted invariant via insort)
arr.sort()
print(bisect.bisect_left(arr, 3))  # 1 in [1, 3, 5, 9]
```

### 2. Comparing Uncomparable Tie-Break Objects in `heapq`

When two items share the same priority, `heapq` compares the **second tuple element** — crashing with `TypeError` on dicts or custom objects.

```python
import heapq

# ❌ Bad: crashes when priorities tie!
# heapq.heappush(h, (1, {"id": "a"}))
# heapq.heappush(h, (1, {"id": "b"}))  # TypeError: '<' not supported between 'dict'

# ✅ Good: insert a monotonic tie-breaker counter
h = []
for seq, (prio, payload) in enumerate([(1, {"id": "a"}), (1, {"id": "b"})]):
    heapq.heappush(h, (prio, seq, payload))
print(heapq.heappop(h))  # (1, 0, {'id': 'a'})
```

### 3. `defaultdict` Accidentally Creating Keys on Read

```python
from collections import defaultdict

counts = defaultdict(int)
# ❌ Bad: checking counts["ghost"] == 0 INSERTS "ghost": 0!
_ = counts["ghost"]
print(dict(counts))  # {'ghost': 0}

# ✅ Good: check membership with `in` or use .get()
print("ghost2" in counts, counts.get("ghost2", 0))
print(dict(counts))  # still {'ghost': 0}
```

### 4. `deque.extendleft(iterable)` Reverses Order

```python
from collections import deque

q = deque([3, 4])
q.extendleft([1, 2])
print(list(q))       # ❌ [2, 1, 3, 4] (pushes one by one to left!)

q2 = deque([3, 4])
q2.extendleft(reversed([1, 2]))
print(list(q2))      # ✅ [1, 2, 3, 4]
```

### 5. Mutating a `ChainMap` Expecting It to Update Fallback Dicts

Writes and `del` **only modify `maps[0]`**. Deleting a key that only lives in `maps[1]` raises `KeyError`.

### 6. Indexing Into the Middle of a Large `deque`

`deque` is a doubly-linked list of fixed-size blocks — random access `q[len(q)//2]` is $O(n)$, unlike `list`'s $O(1)$.

### 7. Using `Counter("abc")` When You Meant `Counter(["abc"])`

Strings are iterables of characters, so `Counter("abc")` counts `'a'`, `'b'`, `'c'`. Wrap single strings in a list.

---

## When to Use Each Method / Structure

| Problem Pattern | Best Choice | Complexity Win |
| --- | --- | --- |
| Frequency table / top-$k$ tokens | `Counter` | Cleaner than manual dict + built-in multiset ops |
| Adjacency list / grouping by key | `defaultdict(list)` / `defaultdict(set)` | Skips boilerplate & eager default creation |
| BFS queue / sliding window / bounded log | `deque(maxlen=k)` | $O(1)$ ends vs $O(n)$ `list.pop(0)` |
| Explicit LRU / order-sensitive equality | `OrderedDict` | `move_to_end()` + order-aware `==` |
| Lightweight immutable schema record | `namedtuple` / `typing.NamedTuple` | Lower memory than dict/class + attribute access |
| Layered config (CLI → Env → Defaults) | `ChainMap` | Zero-copy read cascade |
| Dijkstra / event scheduler / streaming Top-$K$ | `heapq` | $O(\log n)$ push/pop, $O(n \log k)$ top-$k$ |
| Binary search / quantile / bucket lookup | `bisect` | $O(\log n)$ search on sorted `list` |

---

## Practice Exercises

### Exercise 1 (Easy): Valid Anagram via `Counter`
Return `True` if strings `s` and `t` are anagrams.

<details><summary>Solution</summary>

```python
from collections import Counter

def is_anagram(s: str, t: str) -> bool:
    return len(s) == len(t) and Counter(s) == Counter(t)

print(is_anagram("listen", "silent"))  # True
```
</details>

### Exercise 2 (Easy): Recent Calls Counter (`deque`)
Implement `RecentCounter.ping(t)` returning the number of pings in `[t - 3000, t]` (strictly increasing `t`).

<details><summary>Solution</summary>

```python
from collections import deque

class RecentCounter:
    def __init__(self) -> None:
        self.q: deque[int] = deque()

    def ping(self, t: int) -> int:
        self.q.append(t)
        while self.q[0] < t - 3000:
            self.q.popleft()
        return len(self.q)

rc = RecentCounter()
print([rc.ping(t) for t in (1, 100, 3001, 3002)])  # [1, 2, 3, 3]
```
</details>

### Exercise 3 (Medium): Sliding Window Maximum (Monotonic `deque`)
Return the maximum of every contiguous subarray of size `k` in $O(n)$ time.

<details><summary>Solution</summary>

```python
from collections import deque

def max_sliding_window(nums: list[int], k: int) -> list[int]:
    dq: deque[int] = deque()  # indices with monotonically decreasing values
    out: list[int] = []
    for i, x in enumerate(nums):
        while dq and dq[0] <= i - k:
            dq.popleft()
        while dq and nums[dq[-1]] <= x:
            dq.pop()
        dq.append(i)
        if i >= k - 1:
            out.append(nums[dq[0]])
    return out

print(max_sliding_window([1, 3, -1, -3, 5, 3, 6, 7], 3))
# [3, 3, 5, 5, 6, 7]
```
</details>

### Exercise 4 (Medium): Merge K Sorted Lists (`heapq`)
Merge `k` sorted integer lists into one sorted list in $O(N \log k)$ time.

<details><summary>Solution</summary>

```python
import heapq

def merge_k_sorted(lists: list[list[int]]) -> list[int]:
    # Stdlib shortcut: return list(heapq.merge(*lists))
    heap: list[tuple[int, int, int]] = []
    for li, arr in enumerate(lists):
        if arr:
            heapq.heappush(heap, (arr[0], li, 0))
    out: list[int] = []
    while heap:
        val, li, idx = heapq.heappop(heap)
        out.append(val)
        if idx + 1 < len(lists[li]):
            heapq.heappush(heap, (lists[li][idx + 1], li, idx + 1))
    return out

print(merge_k_sorted([[1, 4, 5], [1, 3, 4], [2, 6]]))
# [1, 1, 2, 3, 4, 4, 5, 6]
```
</details>

### Exercise 5 (Medium): Time-Based Key-Value Store (`defaultdict` + `bisect`)
Store `(timestamp, value)` per key (timestamps strictly increasing) and query the value at the largest `ts <= query_ts`.

<details><summary>Solution</summary>

```python
import bisect
from collections import defaultdict

class TimeMap:
    def __init__(self) -> None:
        self.store: dict[str, list[tuple[int, str]]] = defaultdict(list)

    def set(self, key: str, value: str, timestamp: int) -> None:
        self.store[key].append((timestamp, value))

    def get(self, key: str, timestamp: int) -> str:
        entries = self.store.get(key)
        if not entries:
            return ""
        idx = bisect.bisect_right(entries, timestamp, key=lambda p: p[0])
        return entries[idx - 1][1] if idx > 0 else ""

tm = TimeMap()
tm.set("model", "v1", 1)
tm.set("model", "v2", 5)
print(tm.get("model", 3), tm.get("model", 5), tm.get("model", 0))
# v1 v2
```
</details>

### Exercise 6 (Advanced): Streaming Median Finder (Two Heaps)
Support `add_num(x)` in $O(\log n)$ and `find_median()` in $O(1)$.

<details><summary>Solution</summary>

```python
import heapq

class MedianFinder:
    def __init__(self) -> None:
        self.lo: list[int] = []  # max-heap (negated values)
        self.hi: list[int] = []  # min-heap

    def add_num(self, num: int) -> None:
        heapq.heappush(self.lo, -num)
        heapq.heappush(self.hi, -heapq.heappop(self.lo))
        if len(self.hi) > len(self.lo):
            heapq.heappush(self.lo, -heapq.heappop(self.hi))

    def find_median(self) -> float:
        if len(self.lo) > len(self.hi):
            return float(-self.lo[0])
        return (-self.lo[0] + self.hi[0]) / 2.0

mf = MedianFinder()
for x in [5, 15, 1, 3]:
    mf.add_num(x)
print(mf.find_median())  # 4.0
```
</details>

---

## Quick Revision Summary

- `Counter`: multiset counts + `most_common(k)` + `+ - & |` arithmetic; missing keys return `0`.
- `defaultdict`: avoids `KeyError` on write; avoid accidental inserts on read.
- `deque`: $O(1)$ ends, bounded `maxlen`, great for BFS & monotonic queues; slow middle indexing.
- `OrderedDict`: order-sensitive `==` and `move_to_end()`; `namedtuple`: compact immutable records; `ChainMap`: layered zero-copy config.
- `heapq`: in-place min-heap (`heapify` is $O(n)$); negate keys for max-heap; add a sequence tie-breaker when payloads aren't comparable.
- `bisect`: $O(\log n)$ binary search on **sorted** sequences (`bisect_left` = lower bound, `bisect_right` = upper bound).

## Related Notes

- [operators_and_comprehensions.md](../00_Python_Refresher/operators_and_comprehensions.md)
- [sorting_and_custom_keys.md](sorting_and_custom_keys.md)
- [time_complexity.md](time_complexity.md)
- [collections.md](../07_Python_Utilities/collections.md)
- [itertools.md](../07_Python_Utilities/itertools.md)
- [dictionary_patterns.md](../08_Practical_Coding_Patterns/dictionary_patterns.md)
- [collections_exercises.md](../09_Practice/collections_exercises.md)
