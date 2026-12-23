# Tuples (`tuple`)

A Python `tuple` is an **immutable, ordered sequence** of object references. Because its size is fixed at creation, CPython omits over-allocation buffers (smaller memory footprint than `list`), allocates empty tuples as singletons, and caches small tuple structs on a freelist. Conceptually, use tuples for **heterogeneous records** (coordinates, DB rows, `(score, id)` keys, multiple return values) — unlike lists, which usually hold homogeneous collections.

---

## Important Syntax

| Operation | Syntax | Notes |
| --- | --- | --- |
| Literal | `t = (1, "a", 3.5)` or `t = 1, "a", 3.5` | Parentheses optional except for empty/nested/call args |
| Single element | `single = (42,)` or `42,` | **Trailing comma is mandatory**; `(42)` is just `int` |
| Empty tuple | `empty = ()` or `tuple()` | Singleton object in CPython |
| From iterable | `tuple([1, 2, 3])` | $O(n)$ conversion |
| Indexing & slicing | `t[0]`, `t[-1]`, `t[1:3]`, `t[::-1]` | Returns element or new `tuple` |
| Packing / unpacking | `a, b = 10, 20` | Used for swapping: `a, b = b, a` |
| Starred unpacking | `head, *rest, tail = t` | `rest` is always a `list`, even when unpacking a `tuple` |
| Nested unpacking | `(x, y), label = ((3, 4), "pt")` | Matches nested structure |
| Concatenation / repeat | `t1 + t2`, `t * 3` | Always creates a **new** tuple |
| Structural matching (3.10+) | `match pt: case (x, 0): ...` | Clean tuple destructuring |
| Type hints (3.9+) | `tuple[int, str]`, `tuple[float, ...]` | Fixed-arity vs homogeneous variable-length |

---

## Commonly Used Methods & Functions

Tuples expose only **two** non-dunder methods because they are immutable:

| Method / Function | Signature | Behavior | Time Complexity |
| --- | --- | --- | --- |
| `count` | `t.count(x)` | Number of elements equal to `x` | $O(n)$ |
| `index` | `t.index(x[, start[, stop]])` | Index of first occurrence (`ValueError` if missing) | $O(n)$ |
| `len(t)` | `len(t)` | Length | $O(1)$ |
| `x in t` | Membership test | Linear scan | $O(n)$ |
| `hash(t)` | `hash(t)` | Succeeds **only if every element is hashable** | $O(n)$ |
| `sorted(t)` | `sorted(t, key=..., reverse=...)` | Returns a **new `list`** (not a tuple) | $O(n \log n)$ |
| `min` / `max` / `sum` | Reductions | Standard built-in reductions | $O(n)$ |
| `zip(*pairs)` | Unzipping idiom | Transposes list of tuples into column tuples | $O(n)$ |

> **Named fields?** When a tuple has more than 2–3 fields, prefer `collections.namedtuple` or `typing.NamedTuple` (see [collections_module.md](collections_module.md)) or `@dataclass(frozen=True)`.

---

## Syntax Examples with Expected Outputs

### 1. Single-Element Gotcha, Packing, Swapping & Starred Unpacking

```python
not_a_tuple = (42)
is_a_tuple = (42,)
print(type(not_a_tuple).__name__, type(is_a_tuple).__name__)

# Swap without temp variable
a, b = 10, 20
a, b = b, a
print(f"a={a}, b={b}")

# Nested + starred unpacking
record = ("gpt-4o", (2024, 5), 0.1, 0.2, 0.3)
model, (year, month), *scores = record
print(model, year, month, scores, type(scores).__name__)
```

**Expected Output:**
```text
int tuple
a=20, b=10
gpt-4o 2024 5 [0.1, 0.2, 0.3] list
```

### 2. Immutability Nuance: Mutable Element Inside a Tuple & Hashability

```python
t = (1, [2, 3])
t[1].append(4)          # Allowed! Reference in slot 1 didn't change
print("mutated inner:", t)

try:
    hash(t)
except TypeError as e:
    print("hash failed:", e)

# Fully hashable tuple -> valid dict/set key
key = (28.6139, 77.2090)
coords = {key: "New Delhi"}
print("lookup:", coords[(28.6139, 77.2090)])
```

**Expected Output:**
```text
mutated inner: (1, [2, 3, 4])
hash failed: unhashable type: 'list'
lookup: New Delhi
```

### 3. Unzipping & `match`/`case` Pattern Matching (Python 3.10+)

```python
pairs = [("a", 1), ("b", 2), ("c", 3)]
letters, nums = zip(*pairs, strict=True)
print("letters:", letters)
print("nums:", nums)

def describe_shape(shape: tuple[int, ...]) -> str:
    match shape:
        case (n,):
            return f"1D vector ({n})"
        case (h, w):
            return f"2D matrix ({h}x{w})"
        case (b, c, h, w):
            return f"4D NCHW batch={b}, ch={c}, {h}x{w}"
        case _:
            return f"{len(shape)}D tensor {shape}"

print(describe_shape((32, 3, 224, 224)))
print(describe_shape((128, 64)))
```

**Expected Output:**
```text
letters: ('a', 'b', 'c')
nums: (1, 2, 3)
4D NCHW batch=32, ch=3, 224x224
2D matrix (128x64)
```

### 4. Tuple Memory & Creation Overhead vs List

```python
import sys

t = (1, 2, 3, 4, 5)
lst = [1, 2, 3, 4, 5]
print(f"tuple: {sys.getsizeof(t)} bytes, list: {sys.getsizeof(lst)} bytes")

# Tuple of generators? No — (x for x in range(3)) is a generator expression!
gen = (x * x for x in range(3))
print(type(gen).__name__, tuple(gen))
```

**Sample Output (64-bit CPython 3.11+; `list` byte size depends on build/allocation):**
```text
tuple: 80 bytes, list: 104 bytes
generator (0, 1, 4)
```

---

## Practical Real-World Examples

### 1. Composite Dictionary Keys for Graph Edges & DP Memoization

```python
# Memoized edit distance / grid DP key using immutable tuple
from functools import cache

def shortest_grid_cost(grid: tuple[tuple[int, ...], ...]) -> int:
    rows, cols = len(grid), len(grid[0])

    @cache
    def dp(r: int, c: int) -> int:
        if r == rows - 1 and c == cols - 1:
            return grid[r][c]
        if r >= rows or c >= cols:
            return 10**9
        return grid[r][c] + min(dp(r + 1, c), dp(r, c + 1))

    return dp(0, 0)

cost_grid = (
    (1, 3, 1),
    (1, 5, 1),
    (4, 2, 1),
)
print("min path cost:", shortest_grid_cost(cost_grid))
```

**Expected Output:**
```text
min path cost: 7
```

### 2. Lexicographic Multi-Key Ordering & Tie-Breaking (ML Retrieval / Leaderboard)

```python
# Sort by descending accuracy, then ascending latency, then model name
results = [
    ("llama-8b", 0.89, 120),
    ("qwen-7b", 0.89, 95),
    ("mistral-7b", 0.91, 140),
    ("phi-3", 0.89, 95),
]
ranked = sorted(results, key=lambda r: (-r[1], r[2], r[0]))
for name, acc, ms in ranked:
    print(f"{name:11s} acc={acc:.2f} latency={ms}ms")
```

**Expected Output:**
```text
mistral-7b  acc=0.91 latency=140ms
phi-3       acc=0.89 latency=95ms
qwen-7b     acc=0.89 latency=95ms
llama-8b    acc=0.89 latency=120ms
```

### 3. Typed Multiple Returns with `NamedTuple`

```python
from typing import NamedTuple

class EvalMetrics(NamedTuple):
    precision: float
    recall: float
    f1: float

def binary_metrics(tp: int, fp: int, fn: int) -> EvalMetrics:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return EvalMetrics(round(p, 3), round(r, 3), round(f1, 3))

m = binary_metrics(40, 10, 5)
prec, rec, f1 = m        # still unpackable as a tuple!
print(m)
print(f"m.f1={m.f1}, unpacked={prec}, {rec}, {f1}")
```

**Expected Output:**
```text
EvalMetrics(precision=0.8, recall=0.889, f1=0.842)
m.f1=0.842, unpacked=0.8, 0.889, 0.842
```

---

## Common Mistakes & Solutions

### 1. Forgetting the Trailing Comma for a 1-Element Tuple

```python
# ❌ Bad: evaluates to str, breaks unpacking / iteration semantics
args = ("hello")
print(type(args))       # <class 'str'>

# ✅ Good
args = ("hello",)
print(type(args))       # <class 'tuple'>
```

### 2. Accidental Trailing Comma (Creating a Tuple by Mistake)

```python
# ❌ Bad: common typo when editing dicts/configs
learning_rate = 3e-4,
print(type(learning_rate))  # <class 'tuple'> -> breaks optimizer!

# ✅ Good
learning_rate = 3e-4
```

### 3. Thinking `(x for x in ...)` Is a Tuple Comprehension

There is **no** tuple comprehension in Python; parentheses create a lazy generator.

```python
# ❌ Bad
sq = (x * x for x in range(4))
print(sq)               # <generator object ...>

# ✅ Good
sq = tuple(x * x for x in range(4))
print(sq)               # (0, 1, 4, 9)
```

### 4. `+=` on a Tuple Containing a Mutable List

The inner list mutates **before** Python attempts item reassignment and raises `TypeError`!

```python
# ❌ Bad: raises TypeError AND mutates the list anyway
t = (1, [2, 3])
try:
    t[1] += [4]
except TypeError:
    pass
print(t)                # (1, [2, 3, 4]) — corrupted state!

# ✅ Good: either use list.extend() explicitly or avoid mutables inside tuples
items = (1, (2, 3))
items = (items[0], items[1] + (4,))
print(items)            # (1, (2, 3, 4))
```

### 5. Passing Unhashable Nested Tuples to `dict` / `set` / `@cache`

```python
# ❌ Bad: @cache fails because arg contains a list
# cache_key = ("layer_1", [32, 64])

# ✅ Good: freeze nested sequences to tuples
cache_key = ("layer_1", tuple([32, 64]))
```

---

## When to Use Each Method / Structure

| Scenario | Recommended Choice | Why |
| --- | --- | --- |
| Fixed record returned from function (2–3 items) | `tuple` | Lightweight, unpacks cleanly |
| Fixed record with 4+ fields / public API | `typing.NamedTuple` or `@dataclass(frozen=True)` | Self-documenting field names + typing |
| Dict/set key or `@functools.cache` arg | `tuple` (of hashables) | Hashable, immutable |
| Dynamic homogeneous collection | `list` | Supports `append`, `pop`, `sort` |
| Constant lookup table with frequent `in` | `frozenset` | $O(1)$ average lookup vs $O(n)$ tuple scan |
| Comparing composite keys lexicographically | `tuple` | Element-by-element comparison in C |

---

## Practice Exercises

### Exercise 1 (Easy): Safe Min-Max Normalizer Returning Tuple
Write a function returning `(min_val, max_val, normalized_tuple)` for a non-empty sequence of numbers (handle `min_val == max_val` by returning all `0.0`).

<details><summary>Solution</summary>

```python
def normalize(vals: tuple[float, ...]) -> tuple[float, float, tuple[float, ...]]:
    lo, hi = min(vals), max(vals)
    if lo == hi:
        return lo, hi, tuple(0.0 for _ in vals)
    span = hi - lo
    return lo, hi, tuple(round((v - lo) / span, 3) for v in vals)

print(normalize((10, 20, 30, 50)))  # (10, 50, (0.0, 0.25, 0.5, 1.0))
```
</details>

### Exercise 2 (Easy): Zip/Unzip Matrix Transpose
Given `matrix: tuple[tuple[int, ...], ...]`, return its transpose as a tuple of tuples.

<details><summary>Solution</summary>

```python
def transpose(matrix: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    return tuple(zip(*matrix, strict=True))

print(transpose(((1, 2, 3), (4, 5, 6))))
# ((1, 4), (2, 5), (3, 6))
```
</details>

### Exercise 3 (Medium): Deduplicate Tuples Ignoring Order
Given pairs of undirected graph edges like `[(1, 2), (2, 1), (3, 4), (4, 3)]`, deduplicate undirected edges preserving first-seen canonical form `(min, max)`.

<details><summary>Solution</summary>

```python
edges = [(1, 2), (2, 1), (3, 4), (1, 2), (4, 3)]
canonical = list(dict.fromkeys((min(u, v), max(u, v)) for u, v in edges))
print(canonical)  # [(1, 2), (3, 4)]
```
</details>

### Exercise 4 (Medium): Version String Comparator Key
Convert version strings like `"1.10.2"` and `"1.2.9"` into sortable tuples of integers and sort them properly.

<details><summary>Solution</summary>

```python
versions = ["1.10.2", "1.2.9", "2.0.0", "1.2.10", "0.9.1"]
ordered = sorted(versions, key=lambda v: tuple(int(p) for p in v.split(".")))
print(ordered)  # ['0.9.1', '1.2.9', '1.2.10', '1.10.2', '2.0.0']
```
</details>

### Exercise 5 (Medium): Recursive Freeze for Arbitrary JSON-Like Data
Write `freeze(obj)` turning nested `list` → `tuple` and `dict` → sorted tuple of `(key, frozen_val)` so any JSON config becomes hashable for caching.

<details><summary>Solution</summary>

```python
from typing import Any

def freeze(obj: Any) -> Any:
    if isinstance(obj, dict):
        return tuple(sorted((k, freeze(v)) for k, v in obj.items()))
    if isinstance(obj, list):
        return tuple(freeze(x) for x in obj)
    if isinstance(obj, set):
        return frozenset(freeze(x) for x in obj)
    return obj

cfg = {"lr": 1e-3, "layers": [64, 128]}
print(hash(freeze(cfg)) == hash(freeze({"layers": [64, 128], "lr": 1e-3})))
# True
```
</details>

### Exercise 6 (Advanced): Lexicographically Smallest Pair Sum Keys
Given two sorted lists `a` and `b`, return the `k` pairs `(a[i], b[j])` with the smallest sums using tuples inside a min-heap (without pushing duplicate index pairs).

<details><summary>Solution</summary>

```python
import heapq

def k_smallest_pairs(a: list[int], b: list[int], k: int) -> list[tuple[int, int]]:
    if not a or not b or k <= 0:
        return []
    heap = [(a[0] + b[0], 0, 0)]
    seen = {(0, 0)}
    out: list[tuple[int, int]] = []
    while heap and len(out) < k:
        _, i, j = heapq.heappop(heap)
        out.append((a[i], b[j]))
        for ni, nj in ((i + 1, j), (i, j + 1)):
            if ni < len(a) and nj < len(b) and (ni, nj) not in seen:
                seen.add((ni, nj))
                heapq.heappush(heap, (a[ni] + b[nj], ni, nj))
    return out

print(k_smallest_pairs([1, 7, 11], [2, 4, 6], 3))
# [(1, 2), (1, 4), (1, 6)]
```
</details>

---

## Quick Revision Summary

- Tuples are **immutable sequences** of object references: lower memory than lists, valid as dict keys and `@cache` args when all elements are hashable.
- Single-element tuples require a trailing comma: `(x,)`. `(x for x in ...)` is a **generator**, not a tuple.
- Tuple immutability is **shallow**: a list inside a tuple can still mutate (and breaks hashability).
- Starred unpacking (`a, *mid, b = t`) always produces a `list` for `mid`.
- For named fields, use `typing.NamedTuple` / `collections.namedtuple` or `@dataclass(frozen=True)`.

## Related Notes

- [operators_and_comprehensions.md](../00_Python_Refresher/operators_and_comprehensions.md)
- [collections_module.md](collections_module.md)
- [sorting_and_custom_keys.md](sorting_and_custom_keys.md)
- [time_complexity.md](time_complexity.md)
- [collections.md](../07_Python_Utilities/collections.md)
- [itertools.md](../07_Python_Utilities/itertools.md)
- [dictionary_patterns.md](../08_Practical_Coding_Patterns/dictionary_patterns.md)
- [collections_exercises.md](../09_Practice/collections_exercises.md)
