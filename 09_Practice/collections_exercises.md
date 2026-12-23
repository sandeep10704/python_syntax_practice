# Collections, `itertools`, & Algorithm Exercises

A practical worksheet covering Python built-in containers (`dict`, `set`), the `collections` module (`Counter`, `defaultdict`, `deque`, `OrderedDict`), `heapq`, `bisect`, `itertools`, multi-key sorting, and interview-classic patterns.

> **How to use this worksheet**
> 1. Load the **Shared Fixture** into a script or notebook (`practice_collections.py`).
> 2. Solve each problem targeting optimal time/space complexity (note Big-O goals in hints).
> 3. Compare your solution against the expandable reference implementations at the bottom.
>
> **Version note:** Pure **Python 3.11+** standard library only—no third-party packages required.

---

## Shared Fixture

```python
from __future__ import annotations

ORDERS: list[dict[str, object]] = [
    {"id": "O1", "user": "alice", "category": "books", "amount": 32.0, "ts": 100},
    {"id": "O2", "user": "bob",   "category": "tech",  "amount": 199.0, "ts": 105},
    {"id": "O3", "user": "alice", "category": "tech",  "amount": 85.0, "ts": 112},
    {"id": "O4", "user": "cara",  "category": "books", "amount": 18.0, "ts": 130},
    {"id": "O5", "user": "bob",   "category": "books", "amount": 45.0, "ts": 132},
    {"id": "O6", "user": "alice", "category": "home",  "amount": 60.0, "ts": 140},
    {"id": "O7", "user": "dave",  "category": "tech",  "amount": 199.0, "ts": 155},
]

COHORT_A: list[str] = ["alice", "bob", "cara", "bob", "alice"]
COHORT_B: list[str] = ["bob", "dave", "erin", "cara"]

WORDS: list[str] = ["eat", "tea", "tan", "ate", "nat", "bat"]

STREAM: list[int] = [1, 3, -1, -3, 5, 3, 6, 7]

THRESHOLDS: list[int] = [60, 70, 80, 90]
GRADES: list[str] = ["F", "D", "C", "B", "A"]

DOCS: dict[str, str] = {
    "d1": "python collections deque and counter tutorial",
    "d2": "fast top k queries using heapq in python",
    "d3": "sliding window maximum with monotonic deque",
    "d4": "lru cache implementation using ordered dict in python",
}
```

---

## Easy

### Problem 1: Dict Merging, Safe Nested Access, & `Counter`
- **Goal:** Count orders per category, merge two default/override config dicts (without mutating either), and safely read nested keys.
- **Input:** `ORDERS`, `defaults = {"retries": 3, "timeout": 5.0}`, `override = {"timeout": 2.5, "region": "us-east-1"}`.
- **Expected Output:**
  - `counts`: `Counter({"books": 3, "tech": 3, "home": 1})`.
  - `merged`: `{"retries": 3, "timeout": 2.5, "region": "us-east-1"}` with `defaults` untouched.
  - Safe lookup helper returning `"unknown"` for missing nested paths.
- **Hints:** Use `defaults | override` (Python 3.9+ union operator) and `Counter(o["category"] for o in ORDERS)`.

### Problem 2: Set Operations & Order-Preserving Deduplication
- **Goal:** Compute cohort overlap metrics and deduplicate `COHORT_A` while preserving first-seen order.
- **Input:** `COHORT_A`, `COHORT_B`.
- **Expected Output:**
  - `both`: `{"bob", "cara"}`
  - `only_a`: `{"alice"}`
  - `exactly_one`: `{"alice", "dave", "erin"}` (symmetric difference)
  - `dedup_a`: `["alice", "bob", "cara"]` (order preserved!)
- **Hints:** `list(dict.fromkeys(seq))` deduplicates in `O(n)` while keeping insertion order.

### Problem 3: Grouping with `defaultdict` & Multi-Key Sorting
- **Goal:** Group order amounts by user using `defaultdict(list)`, then sort `ORDERS` by:
  1. `amount` descending,
  2. `ts` ascending (tie-breaker for equal amounts like `199.0`).
- **Input:** `ORDERS`.
- **Expected Output:**
  - `by_user["alice"] == [32.0, 85.0, 60.0]`.
  - First two IDs in sorted order: `["O2", "O7"]` (both `199.0`, `O2` has earlier `ts=105`).
- **Hints:** Pass `key=lambda o: (-float(o["amount"]), int(o["ts"]))` to `sorted()`.

### Problem 4: Group Anagrams (Interview Classic)
- **Goal:** Write `group_anagrams(words: list[str]) -> list[list[str]]` grouping strings that share identical character counts.
- **Input:** `WORDS = ["eat", "tea", "tan", "ate", "nat", "bat"]`.
- **Expected Output:** Groups `[["eat", "tea", "ate"], ["tan", "nat"], ["bat"]]` (group/element order may match insertion).
- **Hints:** Use `tuple(sorted(w))` or a 26-int frequency tuple as the `defaultdict(list)` key (`O(n * L)` with count tuple).

---

## Medium

### Problem 5: Top-K Frequent Elements with Tie-Breaking
- **Goal:** Given `nums: list[int]` and `k: int`, return the `k` most frequent elements. Break frequency ties by **smaller numeric value first**.
- **Input:** `nums = [4, 1, 2, 2, 4, 3, 1, 1, 4, 5]`, `k = 3`.
- **Expected Output:** `[1, 4, 2]` (`1` and `4` both occur 3 times, `1 < 4`; `2` occurs 2 times).
- **Hints:** `heapq.nsmallest(k, freq.items(), key=lambda item: (-item[1], item[0]))` avoids sorting all unique elements.

### Problem 6: Sliding Window Maximum Using `deque` (Interview Classic)
- **Goal:** Implement `sliding_window_max(nums: list[int], k: int) -> list[int]` in **strict `O(n)` time** using a monotonic `collections.deque`.
- **Input:** `STREAM = [1, 3, -1, -3, 5, 3, 6, 7]`, `k = 3`.
- **Expected Output:** `[3, 3, 5, 5, 6, 7]`.
- **Hints:** Store *indices* in the deque ordered so `nums[dq[0]]` is the current maximum; pop expired indices from the left and smaller values from the right.

### Problem 7: `bisect` for Bucketing & Sorted Timestamp Queries
- **Goal:**
  1. Map numeric exam scores to letter grades using `THRESHOLDS = [60, 70, 80, 90]` and `GRADES = ["F", "D", "C", "B", "A"]`.
  2. Write `count_in_range(sorted_ts: list[int], lo: int, hi: int) -> int` returning count of events with `lo <= ts <= hi` in `O(log n)`.
- **Input:** Scores `[59, 60, 79, 80, 95]`; timestamps `[100, 105, 112, 130, 132, 140, 155]` with `lo=105, hi=132`.
- **Expected Output:**
  - Grades: `["F", "D", "C", "B", "A"]`.
  - Range count: `4` (`105, 112, 130, 132`).
- **Hints:** Use `bisect.bisect_right` for inclusive upper bounds and `bisect.bisect_left` for inclusive lower bounds.

### Problem 8: `itertools` Session & Revenue Analytics
- **Goal:** Using `itertools` (`groupby`, `pairwise`, `accumulate`, `islice`), compute:
  1. Per-category order totals (remember `groupby` requires pre-sorting by key!).
  2. Time gaps between consecutive order timestamps (`pairwise`).
  3. Cumulative revenue curve (`accumulate`).
  4. First 2 orders over `$50` lazily (`islice`).
- **Input:** `ORDERS`.
- **Expected Output:**
  - `cat_totals`: `{"books": 95.0, "home": 60.0, "tech": 483.0}`
  - `gaps`: `[5, 7, 18, 2, 8, 15]`
  - `cum_rev`: `[32.0, 231.0, 316.0, 334.0, 379.0, 439.0, 638.0]`
  - `first_two_big`: `["O2", "O3"]`
- **Hints:** `itertools.groupby` only groups *adjacent* matching keys—always `sorted(..., key=...)` first.

---

## Advanced

### Problem 9: LRU Cache from Scratch with `OrderedDict` (Interview Classic)
- **Goal:** Implement `LRUCache(capacity: int)` with `O(1)` `get(key) -> int` (returns `-1` if missing) and `O(1)` `put(key, value) -> None` evicting the least recently used entry when full.
- **Input:** Capacity `2`: `put(1, 10)`, `put(2, 20)`, `get(1)` → `10`, `put(3, 30)` (evicts `2`), `get(2)` → `-1`, `put(1, 99)` (updates in place, refreshes recency), `put(4, 40)` (evicts `3`).
- **Expected Output:** Final cache contains keys `[1, 4]` with values `{1: 99, 4: 40}`.
- **Hints:** Use `OrderedDict.move_to_end(key)` on access/update and `OrderedDict.popitem(last=False)` to evict the oldest entry.

### Problem 10: Merge K Sorted Streams Using `heapq`
- **Goal:** Implement `merge_k_sorted(streams: list[Iterable[tuple[int, str]]]) -> Iterator[tuple[int, str]]` yielding events in ascending timestamp order lazily using a min-heap of size `k`. Handle duplicate timestamps without comparing payloads!
- **Input:** `[[(1, "a"), (5, "b")], [(1, "c"), (4, "d")], [(2, "e"), (6, "f")]]`.
- **Expected Output:** `[(1, "a"), (1, "c"), (2, "e"), (4, "d"), (5, "b"), (6, "f")]`.
- **Hints:** Push `(timestamp, stream_idx, value, iterator)` into the heap; `stream_idx` is unique so Python never compares payloads or iterators.

### Problem 11: Inverted Index & Multi-Term AND/OR Search
- **Goal:** Build `build_index(docs: dict[str, str]) -> dict[str, set[str]]` and `search(index, query: str, mode="and") -> list[str]` supporting normalized lowercase token matching.
- **Input:** `DOCS`; queries `"python deque"` (`mode="and"`) and `"heapq ordered"` (`mode="or"`).
- **Expected Output:**
  - `search(idx, "python deque", "and")` → `["d1"]`
  - `search(idx, "heapq ordered", "or")` → `["d2", "d4"]`
  - Unknown term in `"and"` mode returns `[]`.
- **Hints:** Use `set.intersection(*sets)` for AND and `set.union(*sets)` for OR, guarding against an empty query.

### Problem 12: Minimum Window Substring (Interview Classic)
- **Goal:** Write `min_window(s: str, t: str) -> str` returning the shortest contiguous substring of `s` containing every character of `t` (with multiplicity) in `O(|s| + |t|)` time.
- **Input:** `s = "ADOBECODEBANC"`, `t = "ABC"`.
- **Expected Output:** `"BANC"` (returns `""` if no window exists).
- **Hints:** Track `need = Counter(t)`, `window = defaultdict(int)`, and a `formed` counter comparing exact match counts against `len(need)`—never rescan the dict per step.

---

## Solutions

<details>
<summary>Click to expand Solution #1 (`dict` merge, safe lookup & `Counter`)</summary>

```python
from collections import Counter
from typing import Any

counts = Counter(str(o["category"]) for o in ORDERS)
assert counts == Counter({"books": 3, "tech": 3, "home": 1})

defaults = {"retries": 3, "timeout": 5.0}
override = {"timeout": 2.5, "region": "us-east-1"}
merged = defaults | override
assert merged == {"retries": 3, "timeout": 2.5, "region": "us-east-1"}
assert defaults == {"retries": 3, "timeout": 5.0}

def get_nested(data: dict[str, Any], *keys: str, default: Any = "unknown") -> Any:
    cur: Any = data
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

assert get_nested({"a": {"b": 42}}, "a", "b") == 42
assert get_nested({"a": {}}, "a", "x") == "unknown"
```
**Complexity / Takeaway:** `O(n)` for `Counter`; `d1 | d2` creates a fresh dict without mutating inputs.
</details>

<details>
<summary>Click to expand Solution #2 (Set Ops & Order-Preserving Dedupe)</summary>

```python
set_a, set_b = set(COHORT_A), set(COHORT_B)
both = set_a & set_b
only_a = set_a - set_b
exactly_one = set_a ^ set_b
dedup_a = list(dict.fromkeys(COHORT_A))

assert both == {"bob", "cara"}
assert only_a == {"alice"}
assert exactly_one == {"alice", "dave", "erin"}
assert dedup_a == ["alice", "bob", "cara"]
```
**Complexity / Takeaway:** `O(len(a) + len(b))` average time. `dict.fromkeys()` leverages dict insertion ordering (guaranteed since Python 3.7).
</details>

<details>
<summary>Click to expand Solution #3 (`defaultdict` & Multi-Key Sorting)</summary>

```python
from collections import defaultdict

by_user: dict[str, list[float]] = defaultdict(list)
for order in ORDERS:
    by_user[str(order["user"])].append(float(order["amount"]))

assert by_user["alice"] == [32.0, 85.0, 60.0]

ranked = sorted(ORDERS, key=lambda o: (-float(o["amount"]), int(o["ts"])))
assert [o["id"] for o in ranked[:2]] == ["O2", "O7"]
```
**Complexity / Takeaway:** Grouping is `O(n)`; sorting is `O(n log n)`. Negating numeric sort keys is clean when mixing descending and ascending fields.
</details>

<details>
<summary>Click to expand Solution #4 (Group Anagrams)</summary>

```python
from collections import defaultdict

def group_anagrams(words: list[str]) -> list[list[str]]:
    groups: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for w in words:
        counts = [0] * 26
        for ch in w:
            counts[ord(ch) - ord("a")] += 1
        groups[tuple(counts)].append(w)
    return list(groups.values())

res = group_anagrams(WORDS)
assert res == [["eat", "tea", "ate"], ["tan", "nat"], ["bat"]]
```
**Complexity / Takeaway:** `O(n * L)` time (faster than `O(n * L log L)` sorting per word for long lowercase strings). Use `tuple(sorted(w))` if arbitrary Unicode characters can appear.
</details>

<details>
<summary>Click to expand Solution #5 (Top-K Frequent with Tie-Breaking)</summary>

```python
import heapq
from collections import Counter

def top_k_frequent(nums: list[int], k: int) -> list[int]:
    freq = Counter(nums)
    top = heapq.nsmallest(k, freq.items(), key=lambda item: (-item[1], item[0]))
    return [val for val, _ in top]

assert top_k_frequent([4, 1, 2, 2, 4, 3, 1, 1, 4, 5], 3) == [1, 4, 2]
```
**Complexity / Takeaway:** `O(n + u log k)` where `u` is the number of unique values—strictly better than sorting all `u` entries when `k << u`.
</details>

<details>
<summary>Click to expand Solution #6 (Sliding Window Max with `deque`)</summary>

```python
from collections import deque

def sliding_window_max(nums: list[int], k: int) -> list[int]:
    if not nums or k <= 0:
        return []
    dq: deque[int] = deque()  # indices, strictly decreasing values
    out: list[int] = []
    for i, val in enumerate(nums):
        while dq and dq[0] <= i - k:
            dq.popleft()
        while dq and nums[dq[-1]] <= val:
            dq.pop()
        dq.append(i)
        if i >= k - 1:
            out.append(nums[dq[0]])
    return out

assert sliding_window_max(STREAM, 3) == [3, 3, 5, 5, 6, 7]
```
**Complexity / Takeaway:** `O(n)` time and `O(k)` space—each index is pushed once and popped at most once. Classic monotonic-queue pattern.
</details>

<details>
<summary>Click to expand Solution #7 (`bisect`)</summary>

```python
import bisect

def to_grade(score: int) -> str:
    idx = bisect.bisect_right(THRESHOLDS, score)
    return GRADES[idx]

def count_in_range(sorted_ts: list[int], lo: int, hi: int) -> int:
    if lo > hi:
        return 0
    left = bisect.bisect_left(sorted_ts, lo)
    right = bisect.bisect_right(sorted_ts, hi)
    return right - left

assert [to_grade(s) for s in [59, 60, 79, 80, 95]] == ["F", "D", "C", "B", "A"]
ts_list = [int(o["ts"]) for o in ORDERS]
assert count_in_range(ts_list, 105, 132) == 4
```
**Complexity / Takeaway:** `O(log n)` per query. `bisect_left` gives the first index `>= x`; `bisect_right` gives the first index `> x`.
</details>

<details>
<summary>Click to expand Solution #8 (`itertools`)</summary>

```python
import itertools

by_cat = sorted(ORDERS, key=lambda o: str(o["category"]))
cat_totals = {
    cat: sum(float(o["amount"]) for o in group)
    for cat, group in itertools.groupby(by_cat, key=lambda o: str(o["category"]))
}
timestamps = [int(o["ts"]) for o in ORDERS]
gaps = [b - a for a, b in itertools.pairwise(timestamps)]
cum_rev = list(itertools.accumulate(float(o["amount"]) for o in ORDERS))
first_two_big = list(
    itertools.islice((o["id"] for o in ORDERS if float(o["amount"]) > 50), 2)
)

assert cat_totals == {"books": 95.0, "home": 60.0, "tech": 483.0}
assert gaps == [5, 7, 18, 2, 8, 15]
assert cum_rev == [32.0, 231.0, 316.0, 334.0, 379.0, 439.0, 638.0]
assert first_two_big == ["O2", "O3"]
```
**Complexity / Takeaway:** `itertools` composes lazily with `O(1)` overhead. Forgetting to sort before `groupby` is the #1 bug with `itertools.groupby`.
</details>

<details>
<summary>Click to expand Solution #9 (LRU Cache with `OrderedDict`)</summary>

```python
from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._cache: OrderedDict[int, int] = OrderedDict()

    def get(self, key: int) -> int:
        if key not in self._cache:
            return -1
        self._cache.move_to_end(key)
        return self._cache[key]

    def put(self, key: int, value: int) -> None:
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = value
        if len(self._cache) > self.capacity:
            self._cache.popitem(last=False)

cache = LRUCache(2)
cache.put(1, 10)
cache.put(2, 20)
assert cache.get(1) == 10
cache.put(3, 30)
assert cache.get(2) == -1
cache.put(1, 99)
cache.put(4, 40)
assert list(cache._cache.items()) == [(1, 99), (4, 40)]
```
**Complexity / Takeaway:** `O(1)` time for both `get` and `put`, `O(capacity)` space. `OrderedDict` exposes `move_to_end` and `popitem(last=False)` natively (backed by a doubly linked list + hash table in C).
</details>

<details>
<summary>Click to expand Solution #10 (Merge K Sorted Streams)</summary>

```python
import heapq
from collections.abc import Iterable, Iterator

def merge_k_sorted(
    streams: list[Iterable[tuple[int, str]]],
) -> Iterator[tuple[int, str]]:
    heap: list[tuple[int, int, str, Iterator[tuple[int, str]]]] = []
    for idx, stream in enumerate(streams):
        it = iter(stream)
        if (first := next(it, None)) is not None:
            heapq.heappush(heap, (first[0], idx, first[1], it))

    while heap:
        ts, idx, val, it = heapq.heappop(heap)
        yield (ts, val)
        if (nxt := next(it, None)) is not None:
            heapq.heappush(heap, (nxt[0], idx, nxt[1], it))

streams = [
    [(1, "a"), (5, "b")],
    [(1, "c"), (4, "d")],
    [(2, "e"), (6, "f")],
]
assert list(merge_k_sorted(streams)) == [
    (1, "a"), (1, "c"), (2, "e"), (4, "d"), (5, "b"), (6, "f")
]
```
**Complexity / Takeaway:** `O(N log k)` time and `O(k)` memory (`N` total items, `k` streams). Including `idx` prevents `TypeError` on tie-breaking uncomparable payloads/iterators. (For already-comparable tuples, `heapq.merge(*streams)` is built in!)
</details>

<details>
<summary>Click to expand Solution #11 (Inverted Index & Boolean Search)</summary>

```python
from collections import defaultdict

def build_index(docs: dict[str, str]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    for doc_id, text in docs.items():
        for token in text.lower().split():
            index[token].add(doc_id)
    return index

def search(index: dict[str, set[str]], query: str, mode: str = "and") -> list[str]:
    terms = query.lower().split()
    if not terms:
        return []
    postings = [index.get(t, set()) for t in terms]
    if mode == "and":
        matched = set.intersection(*postings)
    elif mode == "or":
        matched = set.union(*postings)
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return sorted(matched)

idx = build_index(DOCS)
assert search(idx, "python deque", "and") == ["d1"]
assert search(idx, "heapq ordered", "or") == ["d2", "d4"]
assert search(idx, "python nonexistent", "and") == []
```
**Complexity / Takeaway:** Index build is `O(total tokens)`. Set intersections in CPython start from the smallest set automatically, keeping multi-term AND queries fast.
</details>

<details>
<summary>Click to expand Solution #12 (Minimum Window Substring)</summary>

```python
from collections import Counter, defaultdict

def min_window(s: str, t: str) -> str:
    if not s or not t or len(t) > len(s):
        return ""
    need = Counter(t)
    required = len(need)
    window: dict[str, int] = defaultdict(int)
    formed = 0
    left = 0
    best = (float("inf"), 0, 0)

    for right, ch in enumerate(s):
        window[ch] += 1
        if ch in need and window[ch] == need[ch]:
            formed += 1

        while formed == required:
            if (right - left + 1) < best[0]:
                best = (right - left + 1, left, right + 1)
            out_ch = s[left]
            window[out_ch] -= 1
            if out_ch in need and window[out_ch] < need[out_ch]:
                formed -= 1
            left += 1

    return "" if best[0] == float("inf") else s[best[1] : best[2]]

assert min_window("ADOBECODEBANC", "ABC") == "BANC"
assert min_window("a", "aa") == ""
```
**Complexity / Takeaway:** `O(|s| + |t|)` time and `O(|alphabet|)` space. Tracking `formed` avoids an `O(|need|)` comparison inside the loop.
</details>

---

## Self-Assessment Checklist

- [ ] Can choose between `dict`, `set`, `Counter`, `defaultdict`, `deque`, and `OrderedDict` by complexity.
- [ ] Can write multi-key `sorted()` expressions and tie-broken `heapq` queries.
- [ ] Can apply `bisect_left` / `bisect_right` accurately for inclusive/exclusive bounds.
- [ ] Can compose lazy `itertools` pipelines (and sort before `groupby`).
- [ ] Can implement monotonic deque sliding windows, LRU cache, k-way merge, and min-window substring without peeking.

---

## Related Notes

- [Dictionaries](../01_Python_Collections/dictionaries.md) & [Sets](../01_Python_Collections/sets.md) — core mapping and set ops
- [Collections Module](../01_Python_Collections/collections_module.md) — `Counter`, `defaultdict`, `deque`, `OrderedDict`
- [Sorting & Custom Keys](../01_Python_Collections/sorting_and_custom_keys.md) — multi-key sorting & tie-breaking
- [Time Complexity](../01_Python_Collections/time_complexity.md) — Big-O cheat sheet for Python containers
- [itertools](../07_Python_Utilities/itertools.md) — lazy combinatorics & grouping
- [Dictionary Patterns](../08_Practical_Coding_Patterns/dictionary_patterns.md) — grouping, counting, indexing patterns
