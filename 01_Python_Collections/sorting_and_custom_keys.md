# Sorting and Custom Keys

Python sorts using **Timsort** — an adaptive, **stable** hybrid of merge sort and insertion sort written in C. Key properties:
- **Worst / avg time:** $O(n \log n)$
- **Best time (already / nearly sorted):** **$O(n)$**
- **Stability:** Equal-key items preserve their original relative order (crucial for multi-pass sorting and tie-breaking).
- **`key=` is evaluated once per element** (Decorate-Sort-Undecorate), NOT per comparison — far faster than custom comparators.

---

## Important Syntax

| Operation | Syntax | Notes |
| --- | --- | --- |
| In-place sort (`list` only) | `arr.sort(key=..., reverse=False)` | Mutates `arr`; returns **`None`** |
| Out-of-place sort (any iterable) | `sorted(it, key=..., reverse=False)` | Always returns a **new `list`** |
| Reverse order | `reverse=True` | Still **stable** (equal keys stay in original order!) |
| Tuple multi-key | `key=lambda x: (x.a, -x.b)` | Negate numeric field for descending |
| Fast field/index key | `operator.itemgetter(1, 0)` | Runs in C; faster than `lambda` |
| Fast attribute key | `operator.attrgetter("score", "name")` | Runs in C; supports dotted paths (`"meta.ts"`) |
| Legacy comparator bridge | `functools.cmp_to_key(cmp)` | Use **only** when order isn't reducible to a key |
| Sort dict by value | `sorted(d.items(), key=itemgetter(1))` | Wrap in `dict(...)` to keep ordered dict |
| Top-$k$ without full sort | `heapq.nlargest(k, it, key=...)` | $O(n \log k)$ when $k \ll n$ |
| Bottom-$k$ without full sort | `heapq.nsmallest(k, it, key=...)` | $O(n \log k)$ when $k \ll n$ |
| Reverse comparator helper | `class _Rev: ...` or multi-pass sort | For descending **non-numeric** keys (strings, dates) |

---

## Commonly Used Methods & Helpers

| Helper | Module | Best For | Overhead |
| --- | --- | --- | --- |
| `list.sort()` | built-in | In-place sort on owned list | Zero extra list copy (Timsort uses up to $O(n/2)$ temp buffer) |
| `sorted()` | built-in | Any iterable (`dict`, `set`, `tuple`, generator) | Allocates new `list` |
| `itemgetter(k)` / `itemgetter(i, j)` | `operator` | Sorting lists of tuples/dicts by index/key | Faster than `lambda` (no Python frame call per item) |
| `attrgetter("a", "b")` | `operator` | Sorting dataclasses / custom objects | Faster than `lambda`; supports nested attrs |
| `methodcaller("lower")` | `operator` | Calling a zero/fixed-arg method as `key=` | Clean C-level dispatch |
| `cmp_to_key(fn)` | `functools` | Non-keyable pairwise rules (e.g., Largest Number concat) | Slowest (~$O(n \log n)$ Python comparator calls) |
| `nlargest` / `nsmallest` | `heapq` | Top-$k$ / bottom-$k$ with $k \ll n$ | $O(n \log k)$ vs $O(n \log n)$ full sort |
| `bisect.insort` | `bisect` | Maintaining sorted list on occasional inserts | $O(n)$ per insert |

---

## Syntax Examples with Expected Outputs

### 1. Stability & Mixed Ascending / Descending Multi-Key Sorting

```python
from operator import itemgetter

rows = [
    ("alice", "ml", 92),
    ("bob", "nlp", 88),
    ("carol", "ml", 92),
    ("dave", "nlp", 95),
    ("eve", "ml", 85),
]

# Single-pass: dept asc, score desc, name asc
r1 = sorted(rows, key=lambda r: (r[1], -r[2], r[0]))
print("single-pass:", r1)

# Multi-pass exploiting Timsort stability (works for NON-numeric desc too!):
# Sort from LEAST significant key to MOST significant key
r2 = sorted(rows, key=itemgetter(0))                  # tie-break: name asc
r2.sort(key=itemgetter(2), reverse=True)              # secondary: score desc
r2.sort(key=itemgetter(1))                            # primary: dept asc
print("multi-pass match?:", r1 == r2)

# Verify stability with reverse=True: alice stays BEFORE carol
ml_only = [r for r in rows if r[1] == "ml"]
print("reverse stable:", sorted(ml_only, key=itemgetter(2), reverse=True))
```

**Expected Output:**
```text
single-pass: [('alice', 'ml', 92), ('carol', 'ml', 92), ('eve', 'ml', 85), ('dave', 'nlp', 95), ('bob', 'nlp', 88)]
multi-pass match?: True
reverse stable: [('alice', 'ml', 92), ('carol', 'ml', 92), ('eve', 'ml', 85)]
```

### 2. `operator.itemgetter`, `attrgetter`, and `methodcaller`

```python
from dataclasses import dataclass
from operator import attrgetter, itemgetter, methodcaller

@dataclass
class Run:
    name: str
    f1: float
    latency_ms: int

runs = [Run("bert", 0.87, 45), Run("deberta", 0.91, 90), Run("distil", 0.87, 22)]
print("by f1, latency:", sorted(runs, key=attrgetter("f1", "latency_ms")))

# Sorting dicts by key
models = [{"id": "b", "loss": 0.4}, {"id": "a", "loss": 0.2}, {"id": "c", "loss": 0.3}]
print("dicts by loss:", sorted(models, key=itemgetter("loss")))

# Case-insensitive string sort
words = ["Zebra", "apple", "Mango"]
print("ci sort:", sorted(words, key=methodcaller("casefold")))
```

**Expected Output:**
```text
by f1, latency: [Run(name='distil', f1=0.87, latency_ms=22), Run(name='bert', f1=0.87, latency_ms=45), Run(name='deberta', f1=0.91, latency_ms=90)]
dicts by loss: [{'id': 'a', 'loss': 0.2}, {'id': 'c', 'loss': 0.3}, {'id': 'b', 'loss': 0.4}]
ci sort: ['apple', 'Mango', 'Zebra']
```

### 3. `functools.cmp_to_key` (Pairwise Comparator)

Classic use case: arrange non-negative integers to form the largest possible concatenated number.

```python
from functools import cmp_to_key

def largest_number(nums: list[int]) -> str:
    strs = [str(x) for x in nums]
    def compare(a: str, b: str) -> int:
        if a + b > b + a:
            return -1    # a comes BEFORE b
        if a + b < b + a:
            return 1
        return 0
    strs.sort(key=cmp_to_key(compare))
    return "0" if strs[0] == "0" else "".join(strs)

print(largest_number([3, 30, 34, 5, 9]))  # 9534330
print(largest_number([0, 0]))             # 0
```

**Expected Output:**
```text
9534330
0
```

### 4. Sorting Dictionaries by Value / Key & `heapq.nlargest`

```python
import heapq
from operator import itemgetter

metrics = {"rouge1": 0.42, "bleu": 0.31, "meteor": 0.38, "bertscore": 0.89}
by_val_desc = dict(sorted(metrics.items(), key=itemgetter(1), reverse=True))
print("dict sorted:", by_val_desc)

# Top-2 keys without sorting the entire dict
top2_keys = heapq.nlargest(2, metrics, key=metrics.__getitem__)
print("top 2 keys:", top2_keys)
```

**Expected Output:**
```text
dict sorted: {'bertscore': 0.89, 'rouge1': 0.42, 'meteor': 0.38, 'bleu': 0.31}
top 2 keys: ['bertscore', 'rouge1']
```

---

## Practical Real-World Examples

### 1. Re-Ranking RAG Retrieval Results (Score Desc, Recency Desc, Doc ID Asc)

```python
from dataclasses import dataclass

@dataclass
class Chunk:
    doc_id: str
    score: float
    timestamp: str   # ISO-8601 string: lexicographic order == chronological order!

chunks = [
    Chunk("doc_b", 0.91, "2026-01-10"),
    Chunk("doc_c", 0.91, "2026-05-02"),
    Chunk("doc_a", 0.91, "2026-05-02"),
    Chunk("doc_d", 0.84, "2026-06-01"),
]

# Multi-pass handles descending ISO date strings cleanly without negation!
ranked = sorted(chunks, key=lambda c: c.doc_id)                      # 3. doc_id asc
ranked.sort(key=lambda c: c.timestamp, reverse=True)                 # 2. recency desc
ranked.sort(key=lambda c: c.score, reverse=True)                     # 1. score desc

for c in ranked:
    print(f"{c.doc_id} score={c.score} ts={c.timestamp}")
```

**Expected Output:**
```text
doc_a score=0.91 ts=2026-05-02
doc_c score=0.91 ts=2026-05-02
doc_b score=0.91 ts=2026-01-10
doc_d score=0.84 ts=2026-06-01
```

### 2. Handling `None` Values Cleanly When Sorting

```python
records = [
    {"id": "exp1", "val_loss": 0.45},
    {"id": "exp2", "val_loss": None},
    {"id": "exp3", "val_loss": 0.22},
]

# Push None to the END using a boolean tuple prefix (False < True)
ordered = sorted(records, key=lambda r: (r["val_loss"] is None, r["val_loss"] or 0.0))
print([r["id"] for r in ordered])
```

**Expected Output:**
```text
['exp3', 'exp1', 'exp2']
```

### 3. Natural Sorting (Alphanumeric Filenames like `"epoch_2.pt"` < `"epoch_10.pt"`)

```python
import re

def natural_key(s: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", s)]

ckpts = ["epoch_10.pt", "epoch_2.pt", "epoch_1.pt", "epoch_20.pt"]
print("lex:", sorted(ckpts))
print("nat:", sorted(ckpts, key=natural_key))
```

**Expected Output:**
```text
lex: ['epoch_1.pt', 'epoch_10.pt', 'epoch_2.pt', 'epoch_20.pt']
nat: ['epoch_1.pt', 'epoch_2.pt', 'epoch_10.pt', 'epoch_20.pt']
```

---

## Common Mistakes & Solutions

### 1. Assigning the Result of `list.sort()`

```python
nums = [3, 1, 2]
# ❌ Bad
nums = nums.sort()      # nums is now None!

# ✅ Good
nums = [3, 1, 2]
nums.sort()             # in place
# OR
ordered = sorted(nums)  # returns new list
```

### 2. Trying to Negate a String Key (`-x.name`)

```python
# ❌ Bad: TypeError: bad operand type for unary -: 'str'
# sorted(users, key=lambda u: (u.role, -u.name))

# ✅ Good: two-pass stable sort (least significant first!)
users = [("admin", "alice"), ("admin", "zara"), ("dev", "bob")]
res = sorted(users, key=lambda u: u[1], reverse=True)  # name desc
res.sort(key=lambda u: u[0])                           # role asc
print(res)  # [('admin', 'zara'), ('admin', 'alice'), ('dev', 'bob')]
```

### 3. Expecting `sorted(d)` to Sort a Dict by Values

`sorted(d)` iterates over **keys only** and returns a `list` of keys.

```python
d = {"a": 3, "b": 1, "c": 2}
print(sorted(d))                                  # ['a', 'b', 'c']
print(sorted(d.items(), key=lambda kv: kv[1]))    # [('b', 1), ('c', 2), ('a', 3)]
```

### 4. Recomputing `sorted()` Inside a Loop or Using `cmp_to_key` Unnecessarily

- Calling `cmp_to_key` when a `key=` function works is **5–10× slower**.
- Calling `sorted(arr)[-k:]` repeatedly inside a stream is $O(n \log n)$ each time → use `heapq`.

### 5. NaN Values Breaking Total Order in Floats

`float('nan')` compares `False` to everything (`<`, `>`, `==`), silently scrambling Timsort output!

```python
import math

vals = [3.0, float("nan"), 1.0, 2.0]
# ✅ Put NaNs at the end deterministically
clean = sorted(vals, key=lambda x: (math.isnan(x), 0.0 if math.isnan(x) else x))
print(clean)  # [1.0, 2.0, 3.0, nan]
```

---

## When to Use Each Approach

| Scenario | Recommended Tool | Why |
| --- | --- | --- |
| Full sort, caller owns list | `arr.sort()` | In-place, avoids copying output list |
| Full sort of non-list or keep original | `sorted(it)` | Works on any iterable |
| Sort by tuple index / dict key | `operator.itemgetter` | C-speed, no Python lambda overhead |
| Sort by object/dataclass field | `operator.attrgetter` | C-speed, clean |
| Mixed asc/desc including strings/dates | Multi-pass Timsort (least→most significant) | Preserves stability, handles non-numeric desc |
| Pairwise order can't be mapped to a key | `functools.cmp_to_key` | Last resort when key extraction is impossible |
| Top-$k$ / bottom-$k$ ($k \ll n$) | `heapq.nlargest` / `nsmallest` | $O(n \log k)$ vs $O(n \log n)$ |
| Top-$k$ over huge/unbounded stream | Fixed-size `heapq` min-heap | $O(k)$ memory |
| Numeric arrays (100k+ floats) | `numpy.sort` / `np.argpartition` | $O(n)$ `argpartition` for top-$k$ in C |

---

## Practice Exercises

### Exercise 1 (Easy): Sort Words by Length, Then Alphabetically
<details><summary>Solution</summary>

```python
words = ["pear", "fig", "apple", "kiwi", "banana", "ant"]
print(sorted(words, key=lambda w: (len(w), w)))
# ['ant', 'fig', 'kiwi', 'pear', 'apple', 'banana']
```
</details>

### Exercise 2 (Easy): Sort Dict by Value Descending, Key Ascending
<details><summary>Solution</summary>

```python
scores = {"b": 90, "a": 90, "c": 75, "d": 95}
ordered = dict(sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])))
print(ordered)  # {'d': 95, 'a': 90, 'b': 90, 'c': 75}
```
</details>

### Exercise 3 (Medium): Reorder Log Files (Letter Logs vs Digit Logs)
Sort letter logs before digit logs; letter logs ordered by content then identifier; digit logs keep original order.

<details><summary>Solution</summary>

```python
def reorder_logs(logs: list[str]) -> list[str]:
    def key_fn(log: str) -> tuple[int, str, str]:
        ident, rest = log.split(" ", 1)
        if rest[0].isalpha():
            return (0, rest, ident)
        return (1, "", "")   # stability preserves digit-log order!
    return sorted(logs, key=key_fn)

logs = ["dig1 8 1", "let1 art can", "dig2 3 6", "let2 own kit", "let3 art zero"]
print(reorder_logs(logs))
# ['let1 art can', 'let3 art zero', 'let2 own kit', 'dig1 8 1', 'dig2 3 6']
```
</details>

### Exercise 4 (Medium): Sort Characters by Frequency (Using `Counter` + Tie-Break)
Return string sorted by character frequency descending, then ASCII ascending.

<details><summary>Solution</summary>

```python
from collections import Counter

def freq_sort(s: str) -> str:
    cnt = Counter(s)
    return "".join(ch * n for ch, n in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])))

print(freq_sort("tree"))  # eert
```
</details>

### Exercise 5 (Medium): K Closest Points to Origin ($O(n \log k)$)
Return the `k` points closest to `(0, 0)` without taking square roots and without full sorting.

<details><summary>Solution</summary>

```python
import heapq

def k_closest(points: list[tuple[int, int]], k: int) -> list[tuple[int, int]]:
    return heapq.nsmallest(k, points, key=lambda p: p[0] * p[0] + p[1] * p[1])

print(k_closest([(3, 3), (5, -1), (-2, 4)], 2))  # [(3, 3), (-2, 4)]
```
</details>

### Exercise 6 (Advanced): Custom Version Pre-Release Ordering (`cmp_to_key` or Key Wrapper)
Sort semantic versions so `"1.0.0-alpha" < "1.0.0-beta" < "1.0.0" < "1.0.1"`.

<details><summary>Solution</summary>

```python
def semver_key(v: str) -> tuple[tuple[int, ...], int, str]:
    core, sep, pre = v.partition("-")
    nums = tuple(int(p) for p in core.split("."))
    # No pre-release (sep == "") ranks HIGHER (1) than pre-release (0)
    return (nums, 0 if sep else 1, pre)

vs = ["1.0.0", "1.0.0-beta", "1.0.1", "1.0.0-alpha", "0.9.9"]
print(sorted(vs, key=semver_key))
# ['0.9.9', '1.0.0-alpha', '1.0.0-beta', '1.0.0', '1.0.1']
```
</details>

---

## Quick Revision Summary

- Timsort is **stable**, $O(n \log n)$ worst-case, **$O(n)$** on nearly-sorted inputs.
- `key=` runs **once per element**; prefer `operator.itemgetter` / `attrgetter` over `lambda` on hot paths.
- Mixed asc/desc with non-numeric keys → sort in multiple passes from **least significant to most significant** key.
- `list.sort()` returns `None`; `sorted(it)` returns a new `list`.
- Use `cmp_to_key` only when pairwise ordering cannot be expressed as a single key.
- Use `heapq.nlargest` / `nsmallest` (or fixed-size heap) for top-$k$ when $k \ll n$.
- Watch out for `None` and `NaN` keys — prefix with `(is_bad, val)`.

## Related Notes

- [operators_and_comprehensions.md](../00_Python_Refresher/operators_and_comprehensions.md)
- [collections_module.md](collections_module.md)
- [time_complexity.md](time_complexity.md)
- [collections.md](../07_Python_Utilities/collections.md)
- [itertools.md](../07_Python_Utilities/itertools.md)
- [dictionary_patterns.md](../08_Practical_Coding_Patterns/dictionary_patterns.md)
- [collections_exercises.md](../09_Practice/collections_exercises.md)
