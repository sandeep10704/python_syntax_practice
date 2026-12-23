# `itertools` — Lazy Iteration & Combinatorics

## 1. Brief Topic Introduction

`itertools` is Python's C-implemented toolkit for building memory-efficient, lazy iterator pipelines. Instead of materializing intermediate lists for batching, flattening, windowing, or hyperparameter grids, it yields items on demand in O(1) extra memory (with a few exceptions like `groupby` sorting or `tee`).

> **Python 3.11+ / 3.12+ Compatibility Note:** `itertools.batched(iterable, n)` was added in **Python 3.12** (and gained the `strict=` parameter in **Python 3.13**). On Python 3.11, use the `islice`-based recipe provided below. `itertools.pairwise` requires **Python 3.10+**.

---

## 2. Important Syntax

| Pattern | Meaning / Behavior | Lazy? |
| --- | --- | --- |
| `chain(a, b, ...)` | Yield all elements from `a`, then `b`, etc. | Yes |
| `chain.from_iterable(it)` | Flatten one level of nested iterables (argument itself evaluated lazily) | Yes |
| `islice(it, stop)` / `islice(it, start, stop, step)` | Slice any iterator without indexing or negative indices | Yes |
| `batched(it, n)` *(3.12+)* | Yield non-overlapping tuples of length up to `n` | Yes |
| `groupby(it, key=fn)` | Group **consecutive** items sharing the same `key` | Yes (groups invalidate on advance!) |
| `product(*its, repeat=1)` | Cartesian product (nested loops as a flat iterator) | Yes |
| `permutations(it, r=None)` | Ordered `r`-length arrangements, no repeated elements | Yes |
| `combinations(it, r)` | Unordered `r`-length subsets, no repeats | Yes |
| `combinations_with_replacement(it, r)` | Unordered `r`-length multisets, repeats allowed | Yes |
| `accumulate(it, func=operator.add, initial=None)` | Running totals / prefix reductions | Yes |
| `compress(data, selectors)` | Filter `data` where corresponding selector is truthy | Yes |
| `dropwhile(pred, it)` / `takewhile(pred, it)` | Skip/take prefix while `pred(x)` is true, then stop checking | Yes |
| `zip_longest(*its, fillvalue=None)` | Zip until the **longest** iterable ends | Yes |
| `pairwise(it)` | Yield overlapping `(it[i], it[i+1])` pairs | Yes |
| `count(start=0, step=1)` | Infinite arithmetic progression | Yes (infinite) |
| `cycle(it)` | Infinite repetition of `it` (caches `it` in memory!) | Yes (infinite) |
| `repeat(obj, times=None)` | Yield `obj` repeatedly (`times` times or forever) | Yes |

---

## 3. Commonly Used Methods & Functions

| Category | Functions | Primary Use Case |
| --- | --- | --- |
| **Flattening / Joining** | `chain`, `chain.from_iterable`, `zip_longest` | Merge streams, flatten jagged batches, align unequal sequences |
| **Slicing / Batching** | `islice`, `batched` *(3.12+)*, `pairwise` | Preview streams, mini-batching, consecutive diffs / bigrams |
| **Filtering / Prefix** | `compress`, `dropwhile`, `takewhile` | Boolean-mask filtering, skipping headers, early cutoff |
| **Grouping / Prefix Agg** | `groupby`, `accumulate` | Run-length / sorted grouping, cumulative sums / running max |
| **Combinatorics** | `product`, `permutations`, `combinations`, `combinations_with_replacement` | Grid search, pair evaluation, ordering experiments |
| **Infinite Generators** | `count`, `cycle`, `repeat` | ID sequences, round-robin workers, constant args for `map` |

---

## 4. Syntax Examples with Expected Outputs

### 4.1 Chaining, Flattening, and Slicing

```python
from itertools import chain, islice

batches = [[1, 2], [3, 4, 5], [6]]
flat = list(chain.from_iterable(batches))
print(flat)

gen = (x * x for x in range(100))
print(list(islice(gen, 2, 10, 2)))
```

**Expected Output:**
```text
[1, 2, 3, 4, 5, 6]
[4, 16, 36, 64]
```

### 4.2 Batching (Python 3.12+ vs Python 3.11 Recipe)

```python
from itertools import islice
from typing import Iterable, Iterator, TypeVar

T = TypeVar("T")

def batched_311(iterable: Iterable[T], n: int) -> Iterator[tuple[T, ...]]:
    """Python 3.11-compatible equivalent of itertools.batched (3.12+)."""
    if n < 1:
        raise ValueError("n must be at least one")
    it = iter(iterable)
    while batch := tuple(islice(it, n)):
        yield batch

print(list(batched_311(range(7), 3)))

# On Python 3.12+:
# from itertools import batched
# print(list(batched(range(7), 3)))
```

**Expected Output:**
```text
[(0, 1, 2), (3, 4, 5), (6,)]
```

### 4.3 `groupby` (Always Sort First!)

```python
from itertools import groupby
from operator import itemgetter

rows = [
    {"model": "gpt-4o", "latency": 1.2},
    {"model": "claude", "latency": 0.9},
    {"model": "gpt-4o", "latency": 1.5},
]

key_fn = itemgetter("model")
sorted_rows = sorted(rows, key=key_fn)
grouped = {k: [r["latency"] for r in g] for k, g in groupby(sorted_rows, key=key_fn)}
print(grouped)
```

**Expected Output:**
```text
{'claude': [0.9], 'gpt-4o': [1.2, 1.5]}
```

### 4.4 Combinatorics

```python
from itertools import combinations, combinations_with_replacement, permutations, product

print(list(product(["a", "b"], [1, 2])))
print(list(permutations("AB", 2)))
print(list(combinations("ABC", 2)))
print(list(combinations_with_replacement("AB", 2)))
```

**Expected Output:**
```text
[('a', 1), ('a', 2), ('b', 1), ('b', 2)]
[('A', 'B'), ('B', 'A')]
[('A', 'B'), ('A', 'C'), ('B', 'C')]
[('A', 'A'), ('A', 'B'), ('B', 'B')]
```

### 4.5 `accumulate`, `compress`, `dropwhile`/`takewhile`, `zip_longest`, `pairwise`

```python
import operator
from itertools import accumulate, compress, dropwhile, pairwise, takewhile, zip_longest

print(list(accumulate([3, 1, 4, 1, 5])))
print(list(accumulate([3, 1, 4, 1, 5], max)))
print(list(compress(["a", "b", "c", "d"], [1, 0, True, False])))
print(list(dropwhile(lambda x: x < 3, [1, 2, 5, 1, 4])))
print(list(takewhile(lambda x: x < 3, [1, 2, 5, 1, 4])))
print(list(zip_longest(["x", "y"], [1, 2, 3], fillvalue=0)))
print(list(pairwise([10, 20, 35, 50])))
```

**Expected Output:**
```text
[3, 4, 8, 9, 14]
[3, 3, 4, 4, 5]
['a', 'c']
[5, 1, 4]
[1, 2]
[('x', 1), ('y', 2), (0, 3)]
[(10, 20), (20, 35), (35, 50)]
```

### 4.6 Infinite Iterators (`count`, `cycle`, `repeat`)

```python
from itertools import count, cycle, islice, repeat

print(list(islice(count(10, 5), 4)))
print(list(islice(cycle(["gpu0", "gpu1"]), 5)))
print(list(map(pow, [2, 3, 4], repeat(3))))
```

**Expected Output:**
```text
[10, 15, 20, 25]
['gpu0', 'gpu1', 'gpu0', 'gpu1', 'gpu0']
[8, 27, 64]
```

### 4.7 Generic Sliding Window Recipe

```python
from collections import deque
from itertools import islice
from typing import Iterable, Iterator, TypeVar

T = TypeVar("T")

def sliding_window(iterable: Iterable[T], n: int) -> Iterator[tuple[T, ...]]:
    """Yield overlapping n-sized windows (canonical itertools recipe)."""
    iterator = iter(iterable)
    window = deque(islice(iterator, n - 1), maxlen=n)
    for x in iterator:
        window.append(x)
        yield tuple(window)

print(list(sliding_window("ABCDE", 3)))
```

**Expected Output:**
```text
[('A', 'B', 'C'), ('B', 'C', 'D'), ('C', 'D', 'E')]
```

---

## 5. Practical Real-World Examples

### 5.1 Hyperparameter Grid Search Expansion

```python
from itertools import product

grid = {
    "lr": [1e-4, 3e-4],
    "batch_size": [16, 32],
    "dropout": [0.1, 0.2],
}

configs = [dict(zip(grid.keys(), vals)) for vals in product(*grid.values())]
print(f"Total runs: {len(configs)}")
print(configs[0], "...", configs[-1])
```

**Expected Output:**
```text
Total runs: 8
{'lr': 0.0001, 'batch_size': 16, 'dropout': 0.1} ... {'lr': 0.0003, 'batch_size': 32, 'dropout': 0.2}
```

### 5.2 Streaming LLM Embedding Mini-Batch Pipeline

```python
from itertools import chain, islice
from typing import Iterable, Iterator

def batch_iter(items: Iterable[str], size: int) -> Iterator[list[str]]:
    it = iter(items)
    while chunk := list(islice(it, size)):
        yield chunk

def fake_embed_batch(texts: list[str]) -> list[tuple[str, int]]:
    return [(t, len(t)) for t in texts]

# Flatten sharded doc generators without loading corpus into RAM
shards = (["doc_a", "doc_b", "doc_c"], ["doc_d", "doc_e"])
docs = chain.from_iterable(shards)
embeddings = chain.from_iterable(fake_embed_batch(b) for b in batch_iter(docs, 2))
print(list(embeddings))
```

**Expected Output:**
```text
[('doc_a', 5), ('doc_b', 5), ('doc_c', 5), ('doc_d', 5), ('doc_e', 5)]
```

### 5.3 Token-Boundary / Context-Window Chunking with `pairwise`

```python
from itertools import pairwise

# Paragraph character offsets -> chunk spans with overlap check
boundaries = [0, 120, 260, 410, 500]
spans = [(start, end, end - start) for start, end in pairwise(boundaries)]
print(spans)
```

**Expected Output:**
```text
[(0, 120, 120), (120, 260, 140), (260, 410, 150), (410, 500, 90)]
```

---

## 6. Common Mistakes & Solutions

| ❌ Mistake | Why It Breaks | ✅ Solution |
| --- | --- | --- |
| `groupby(unsorted_items, key=fn)` | Only groups **adjacent** equal keys, splitting duplicates | Sort first with the **exact same `key`**, or use `collections.defaultdict(list)` |
| `groups = [(k, g) for k, g in groupby(...)]` | Advancing the outer iterator exhausts previous group iterators `g` | Materialize immediately: `[(k, list(g)) for k, g in groupby(...)]` |
| `islice(gen, -5, None)` | `islice` does not support negative start/stop/step | Use `collections.deque(gen, maxlen=5)` |
| `chain(*huge_generator)` | `*` eagerly unpacks the entire outer iterable into a tuple | Use `chain.from_iterable(huge_generator)` |
| `list(cycle(items))` or unguarded `for x in count()` | Infinite loop / OOM | Always bound with `islice(...)`, `zip(...)`, or `takewhile(...)` |
| `filter` confusion with `dropwhile`/`takewhile` | `dropwhile`/`takewhile` stop testing once the predicate turns `False` | Use generator comprehension `(x for x in it if pred(x))` for global filtering |
| `batched(it, 3)` on Python 3.11 | `ImportError: cannot import name 'batched'` | Use the `islice` `batched_311` recipe (or guard with `sys.version_info >= (3, 12)`) |

---

## 7. When to Use Each Method

| Need | Best Tool | Alternative |
| --- | --- | --- |
| Flatten 1 level of nested iterables | `chain.from_iterable` | Nested generator comp `(x for sub in it for x in sub)` |
| Fixed-size non-overlapping chunks | `batched` *(3.12+)* / `islice` recipe | NumPy/PyTorch tensor batching for arrays |
| Overlapping fixed-size windows (`n=2`) | `pairwise` | `sliding_window` recipe for `n >= 3` |
| Group all items by key (order irrelevant) | `defaultdict(list)` | `sorted` + `groupby` (if you already need sorted output) |
| Run-length encoding / consecutive runs | `groupby` (no sort!) | Manual state loop |
| Cartesian product of parameter lists | `product(*lists)` | Nested `for` loops (only for 2 fixed dimensions) |
| All unordered pairs `(i, j)` with `i < j` | `combinations(items, 2)` | Nested loop with index slicing |
| Pair items of unequal length | `zip_longest` | `zip(..., strict=True)` *(3.10+)* when mismatch is a bug |
| Running sum / cumulative max / prefix op | `accumulate` | `numpy.cumsum` for numeric arrays |

---

## 8. Practice Exercises

1. **(Easy) Consecutive Duplicates:** Write a function using `groupby` that collapses consecutive duplicate tokens (e.g., `["a", "a", "b", "b", "b", "a"] -> ["a", "b", "a"]`).
   <details><summary>Solution</summary>

   ```python
   from itertools import groupby

   def collapse_consecutive(tokens: list[str]) -> list[str]:
       return [key for key, _ in groupby(tokens)]

   print(collapse_consecutive(["a", "a", "b", "b", "b", "a"]))
   # ['a', 'b', 'a']
   ```
   </details>

2. **(Easy) First N Non-Comment Lines:** Given an iterator of config lines, use `dropwhile` and `islice` to skip leading `#` comments and blank lines, then return the first 3 active lines.
   <details><summary>Solution</summary>

   ```python
   from itertools import dropwhile, islice

   lines = ["# header", "  ", "# v2", "lr=1e-4", "bs=32", "epochs=5", "seed=42"]
   active = dropwhile(lambda s: not s.strip() or s.lstrip().startswith("#"), lines)
   print(list(islice(active, 3)))
   # ['lr=1e-4', 'bs=32', 'epochs=5']
   ```
   </details>

3. **(Medium) N-gram Generator:** Implement `ngrams(tokens, n)` using `sliding_window` and return a `Counter` of bigrams and trigrams.
   <details><summary>Solution</summary>

   ```python
   from collections import Counter, deque
   from itertools import islice

   def ngrams(tokens: list[str], n: int):
       it = iter(tokens)
       win = deque(islice(it, n - 1), maxlen=n)
       for tok in it:
           win.append(tok)
           yield tuple(win)

   print(Counter(ngrams("the cat sat on the cat".split(), 2)))
   # Counter({('the', 'cat'): 2, ('cat', 'sat'): 1, ('sat', 'on'): 1, ('on', 'the'): 1})
   ```
   </details>

4. **(Medium) Round-Robin Scheduler:** Interleave tasks from multiple unequal queues (`roundrobin("ABC", "D", "EF") -> ["A", "D", "E", "B", "F", "C"]`) using `zip_longest` and a sentinel.
   <details><summary>Solution</summary>

   ```python
   from itertools import chain, zip_longest

   def roundrobin(*iterables):
       sentinel = object()
       transposed = zip_longest(*iterables, fillvalue=sentinel)
       return [x for x in chain.from_iterable(transposed) if x is not sentinel]

   print(roundrobin("ABC", "D", "EF"))
   # ['A', 'D', 'E', 'B', 'F', 'C']
   ```
   </details>

5. **(Advanced) Streaming Sessionizer:** Given timestamp-sorted `(user_id, ts)` events, group events per user into sessions where a gap `> 30` seconds starts a new session using `groupby` and `accumulate`/`pairwise`.
   <details><summary>Solution</summary>

   ```python
   from itertools import accumulate, groupby, pairwise
   from operator import itemgetter

   events = [("u1", 0), ("u1", 10), ("u1", 50), ("u1", 65), ("u2", 5), ("u2", 40)]

   def sessionize(evts: list[tuple[str, int]], gap: int = 30):
       result = {}
       for user, grp in groupby(sorted(evts, key=itemgetter(0)), key=itemgetter(0)):
           items = list(grp)
           breaks = [int(b[1] - a[1] > gap) for a, b in pairwise(items)]
           sids = list(accumulate(breaks, initial=0))
           result[user] = [
               [e[1] for _, e in sgrp]
               for _, sgrp in groupby(zip(sids, items), key=itemgetter(0))
           ]
       return result

   print(sessionize(events))
   # {'u1': [[0, 10], [50, 65]], 'u2': [[5], [40]]}
   ```
   </details>

6. **(Advanced) Filtered Evaluation Pairs:** Given model names and a boolean flag per model indicating readiness, use `compress` + `combinations` to generate all unique A/B comparison pairs of ready models.
   <details><summary>Solution</summary>

   ```python
   from itertools import combinations, compress

   models = ["llama3", "mistral", "gpt4o", "qwen"]
   ready = [True, False, True, True]
   print(list(combinations(compress(models, ready), 2)))
   # [('llama3', 'gpt4o'), ('llama3', 'qwen'), ('gpt4o', 'qwen')]
   ```
   </details>

---

## 9. Quick Revision Summary

- Prefer `itertools` for **lazy, zero-copy pipelines** over intermediate lists.
- `batched` is **3.12+**; keep the 5-line `islice` helper for 3.11 codebases.
- `groupby` only groups **consecutive** matching keys — sort first (or use `defaultdict`).
- Always materialize a `groupby` group (`list(g)`) before the outer loop advances.
- Use `chain.from_iterable` instead of `chain(*gen)` to stay lazy.
- Bound infinite iterators (`count`, `cycle`, `repeat`) with `islice`, `zip`, or `takewhile`.

## Related Notes

- [collections.md](./collections.md) — Recipe cheat sheet combining `itertools` with `deque`, `Counter`, `defaultdict`, `heapq`
- [functools.md](./functools.md) — `reduce`, `partial`, and caching functions used inside iterator pipelines
- [../01_Python_Collections/collections_module.md](../01_Python_Collections/collections_module.md) — Deep dive into `collections` data structures
- [../08_Practical_Coding_Patterns/](../08_Practical_Coding_Patterns/) — Higher-level streaming, batching, and algorithmic patterns
