# Time & Space Complexity Reference

Comprehensive Big-O cheat sheet for CPython 3.11+ built-in and standard-library collections. Average-case complexities assume typical hash distribution (Python uses SipHash-1-3 with randomized `PYTHONHASHSEED` for strings/bytes). For hash-based containers, adversarial worst cases are $O(n)$, though rarely hit in practice.

---

## Important Syntax & Notation

| Notation | Meaning in CPython |
| --- | --- |
| $n$ | Number of elements in primary container |
| $k$ / $m$ | Slice length, operand container size, or top-$k$ parameter |
| Amortized $O(1)$ | Occasional resize ($O(n)$) averaged across many operations stays $O(1)$ |
| Average $O(1)$ | Hash table lookup/insert assuming bounded load factor ($\le 2/3$) |
| $O(1)$ view | Lazy view/iterator creation (`d.keys()`, `reversed(a)`) without copying |

---

## Comprehensive Big-O Reference Table

### 1. Sequence Types: `list`, `tuple`, `str`, `deque`

| Operation | `list` | `tuple` | `deque` |
| --- | --- | --- | --- |
| Index `a[i]` | $O(1)$ | $O(1)$ | $O(n)$ ($O(1)$ near ends) |
| Assign `a[i] = x` | $O(1)$ | N/A (immutable) | $O(n)$ ($O(1)$ near ends) |
| `len(a)` | $O(1)$ | $O(1)$ | $O(1)$ |
| `append(x)` (right) | $O(1)$ amort. | N/A | $O(1)$ |
| `appendleft(x)` (left) | $O(n)$ (`insert(0, x)`) | N/A | $O(1)$ |
| `pop()` (right) | $O(1)$ | N/A | $O(1)$ |
| `popleft()` (left) | $O(n)$ (`pop(0)`) | N/A | $O(1)$ |
| `insert(i, x)` / `pop(i)` | $O(n)$ | N/A | $O(n)$ |
| `extend(it)` (len $k$) | $O(k)$ amort. | N/A | $O(k)$ |
| `remove(x)` | $O(n)$ | N/A | $O(n)$ |
| Slice `a[i:j]` (len $k$) | $O(k)$ | $O(k)$ | Not supported |
| Delete slice `del a[i:j]` | $O(n)$ | N/A | N/A |
| Concat `a + b` | $O(n + m)$ | $O(n + m)$ | $O(n + m)$ |
| `x in a` | $O(n)$ | $O(n)$ | $O(n)$ |
| `count(x)` / `index(x)` | $O(n)$ | $O(n)$ | $O(n)$ |
| `copy()` | $O(n)$ | $O(1)$ (returns self) | $O(n)$ |
| `reverse()` | $O(n)$ in place | N/A | $O(n)$ in place |
| `rotate(k)` | N/A | N/A | $O(k)$ |
| `sort()` (Timsort) | $O(n \log n)$ worst, $O(n)$ best | N/A | N/A |
| `min` / `max` / `sum` | $O(n)$ | $O(n)$ | $O(n)$ |

> **`str` note:** Strings are immutable; repeated `s += chunk` inside a loop can degrade to $O(n^2)$ if references prevent CPython's refcount-1 in-place optimization. Always prefer `"".join(chunks)` ($O(n)$ total).

### 2. Hash-Based Types: `dict`, `set`, `frozenset`, `Counter`, `defaultdict`, `OrderedDict`

| Operation | Average | Worst Case | Notes |
| --- | --- | --- | --- |
| Lookup `d[k]` / `d.get(k)` | $O(1)$ | $O(n)$ | Same for `defaultdict`, `Counter`, `OrderedDict` |
| Insert / Update `d[k] = v` | $O(1)$ amort. | $O(n)$ | Resizes around load factor $2/3$ |
| Delete `del d[k]` / `d.pop(k)` | $O(1)$ | $O(n)$ | Tombstone/dummy slot cleaned on resize |
| `popitem()` | $O(1)$ | $O(1)$ | LIFO in `dict` (3.7+); FIFO or LIFO in `OrderedDict` |
| `move_to_end(k)` (`OrderedDict`) | $O(1)$ | $O(n)$ | Doubly-linked list node relink |
| `k in d` / `x in s` | $O(1)$ | $O(n)$ | Hash lookup |
| `s.add(x)` / `s.remove(x)` / `s.discard(x)` | $O(1)$ | $O(n)$ | Same for `set` |
| `s.pop()` | $O(1)$ | $O(n)$ | Scans from table cursor; amortized $O(1)$ |
| `s \| t` (union) | $O(n + m)$ | $O(n \cdot m)$ | Creates new set |
| `s & t` (intersection) | $O(\min(n, m))$ | $O(n \cdot m)$ | Iterates smaller set |
| `s - t` (difference) | $O(n)$ | $O(n \cdot m)$ | Iterates `s`, probes `t` |
| `s ^ t` (symmetric diff) | $O(n + m)$ | $O(n \cdot m)$ | Creates new set |
| `s <= t` (subset) | $O(n)$ | $O(n \cdot m)$ | Early-exits on `len(s) > len(t)` |
| `s.isdisjoint(t)` | $O(\min(n, m))$ | $O(n \cdot m)$ | Early-exits on first common element |
| `d1 \| d2` (merge) | $O(n + m)$ | $O(n \cdot m)$ | Creates new dict |
| `d.copy()` / `s.copy()` | $O(n)$ | $O(n)$ | Shallow copy |
| `Counter.most_common(k)` | $O(n \log k)$ | — | Uses `heapq.nlargest`; $O(n \log n)$ if `k=None` |
| `ChainMap[k]` ($L$ layers) | $O(L)$ | $O(L \cdot n)$ | Scans `maps[0]` … `maps[L-1]` |

### 3. Ordered Algorithms: `heapq` and `bisect`

| Operation | Time Complexity | Extra Space | Notes |
| --- | --- | --- | --- |
| `heapq.heapify(a)` | **$O(n)$** | $O(1)$ | In-place bottom-up heap construction |
| `heapq.heappush(h, x)` | $O(\log n)$ | $O(1)$ amort. | Appends & sifts up |
| `heapq.heappop(h)` | $O(\log n)$ | $O(1)$ | Swaps root with tail & sifts down |
| `heapq.heappushpop` / `heapreplace` | $O(\log n)$ | $O(1)$ | Single sift instead of two |
| `heapq.nlargest(k, it)` / `nsmallest` | $O(n \log k)$ | $O(k)$ | Falls back to full sort if $k$ close to $n$ |
| `heapq.merge(*sorted_its)` ($m$ lists) | $O(N \log m)$ | $O(m)$ | Lazy generator |
| `bisect_left` / `bisect_right` | $O(\log n)$ | $O(1)$ | Requires **sorted** random-access sequence |
| `insort_left` / `insort_right` | **$O(n)$** | $O(1)$ amort. | $O(\log n)$ search + $O(n)$ pointer shift! |

### 4. Space Complexity Summary (Approximate CPython Overhead)

| Structure | Per-Container Base | Memory Characteristics |
| --- | --- | --- |
| `tuple` | ~40 bytes + 8B/ptr | Tightest sequence; no over-allocation buffer |
| `list` | ~56 bytes + 8B/ptr | Over-allocates ~12.5% extra slots when growing |
| `deque` | ~640 bytes (block) | Fixed-size blocks of 64 pointers |
| `dict` | ~64+ bytes | Dense entries table + sparse index array (saves RAM since 3.6) |
| `set` | ~216+ bytes | Hash table with dummy/empty slots (~2–3× pointers vs list) |
| `NamedTuple` | Same as `tuple` | No per-instance `__dict__` |
| Regular class instance | High | Per-instance `__dict__` (use `__slots__` or `@dataclass(slots=True)`) |

---

## Syntax Examples with Expected Outputs

### 1. Micro-Benchmarking With `timeit` (Exact Timing Ratios)

```python
import timeit

setup_n = 20_000
lst = list(range(setup_n))
st = set(range(setup_n))

# 1. Membership: list O(n) vs set O(1)
t_list = timeit.timeit(lambda: (setup_n - 1) in lst, number=200)
t_set = timeit.timeit(lambda: (setup_n - 1) in st, number=200)
print(f"membership speedup (set vs list): {t_list / t_set:.1f}x")

# 2. Front pop: list.pop(0) O(n) vs deque.popleft() O(1)
from collections import deque

def pop_front_list() -> None:
    a = list(range(5_000))
    while a:
        a.pop(0)

def pop_front_deque() -> None:
    q = deque(range(5_000))
    while q:
        q.popleft()

t_pl = timeit.timeit(pop_front_list, number=20)
t_pd = timeit.timeit(pop_front_deque, number=20)
print(f"pop-front speedup (deque vs list): {t_pl / t_pd:.1f}x")
```

**Sample Output (hardware-dependent; relative ratio is the takeaway):**
```text
membership speedup (set vs list): ~1000x+
pop-front speedup (deque vs list): ~10x+
```

### 2. `sys.getsizeof` Comparison (Shallow Container Overhead Only)

```python
import sys
from collections import deque

n = 100
items = list(range(n))
print("tuple:", sys.getsizeof(tuple(items)))
print("list :", sys.getsizeof(items))
print("deque:", sys.getsizeof(deque(items)))
print("dict :", sys.getsizeof({i: i for i in range(n)}))
print("set  :", sys.getsizeof(set(items)))
```

**Sample Output (64-bit CPython 3.11+; exact byte counts vary slightly across builds):**
```text
tuple: 840
list : 856
deque: 1304
dict : 3592
set  : 8408
```
*(Remember: `sys.getsizeof()` is **shallow** — it measures the container structure itself, not the `int` objects pointed to.)*

---

## Practical Performance Tips (CPython & ML/DSA)

1. **Hoist invariant conversions out of loops:** Convert `allowed_ids` from `list` to `set` **once** before filtering 100k rows ($O(N + M)$ instead of $O(N \cdot M)$).
2. **Avoid `list.pop(0)` / `list.insert(0, x)`:** Switch to `deque` ($O(1)$ ends) or reverse + `append()` + `reverse()` ($O(n)$ total instead of $O(n^2)$).
3. **Prefer `heapq.heapify()` over repeated `heappush()`:** Building a heap from an existing list is **$O(n)$** vs $O(n \log n)$ via loop.
4. **Top-$k$ shortcut:** Use `heapq.nlargest(k, ...)` (or NumPy `np.argpartition`) instead of sorting millions of items just to keep top 10.
5. **String building:** Collect fragments in a `list` and call `"".join(parts)` once ($O(n)$).
6. **Avoid `bisect.insort` in tight loops:** Binary search is $O(\log n)$, but shifting the list costs $O(n)$ — total $O(n^2)$ for $n$ inserts. Collect and call `sort()` once ($O(n \log n)$), or use `heapq` / `sortedcontainers.SortedList` (3rd-party).
7. **Comprehensions & built-ins beat Python loops:** `[x * 2 for x in a]` and `sum(gen)` execute more work inside C bytecode/loops.
8. **Use `@dataclass(slots=True)` (3.10+) or `NamedTuple`** when storing millions of records in memory (cuts per-object RAM ~40–60%).
9. **For heavy numeric/tensor work:** Pure Python lists store 28-byte `PyObject` ints + 8-byte pointers (~36B/int vs 4B/int in `np.int32`). Move numerical loops to **NumPy / PyTorch** vectorization.

---

## Common Mistakes & Solutions

### 1. Assuming `x in list` Is Fast Because It's Small Right Now

Code that works on 100 rows turns into a 10-second bottleneck at 100,000 rows.

```python
# ❌ Bad: O(n * m)
# filtered = [x for x in big_stream if x in blacklist_list]

# ✅ Good: O(n + m)
blacklist = set(blacklist_list)
filtered = [x for x in big_stream if x not in blacklist]
```

### 2. Assuming `bisect.insort()` Gives $O(n \log n)$ Dynamic Sorting

Search is $O(\log n)$, **list shift is $O(n)$**.

```python
# ❌ Bad: O(n^2) total when inserting n items
import bisect
s = []
for x in range(1000, 0, -1):
    bisect.insort(s, x)

# ✅ Good: append O(1) + sort once O(n log n)
s = list(range(1000, 0, -1))
s.sort()
```

### 3. Assuming `d.keys()` / `d.values()` Copies the Dictionary

Creating views is $O(1)$ and holds zero extra element storage — but mutating the dict while iterating those views raises `RuntimeError`.

### 4. Calling `len(list(gen))` or `sorted(arr)[0]`

```python
# ❌ Bad: O(n log n) sort + O(n) copy just for minimum
# smallest = sorted(arr)[0]

# ✅ Good: O(n) time, O(1) extra space
# smallest = min(arr)
```

### 5. Checking `not bool(d)` vs `len(d) == 0`

Both are $O(1)$ — `if not d:` is idiomatic. **Watch out** for NumPy arrays / Pandas DataFrames where `if arr:` raises `ValueError: ambiguous truth value` (use `arr.size == 0` or `df.empty`).

### 6. Calling `list.index()` or `list.count()` Inside a Loop

If you need positions or counts for many elements, precompute a `dict` (`{v: i for ...}`) or `Counter` once in $O(n)$.

---

## When to Use Each Structure (Complexity Decision Table)

| Dominant Workload | Structure | Key Big-O Advantage |
| --- | --- | --- |
| Random index read/write + tail push/pop | `list` | $O(1)$ index, $O(1)$ amort. tail |
| FIFO queue / BFS / sliding window | `deque` | $O(1)$ `append`/`popleft` |
| Static immutable record / dict key | `tuple` / `NamedTuple` | Lowest RAM, hashable |
| Key-value map / memo / grouping | `dict` / `defaultdict` | $O(1)$ avg get/set/del |
| Fast deduplication / membership / set math | `set` / `frozenset` | $O(1)$ avg lookup, $O(\min(n,m))$ intersect |
| Repeated min/max extraction or top-$k$ | `heapq` | $O(\log n)$ push/pop, $O(n)$ heapify |
| Static sorted array range/rank queries | `list` + `bisect` | $O(\log n)$ lookup |
| Dense numeric math / ML tensors | `numpy.ndarray` / `torch.Tensor` | Contiguous C buffers, SIMD/GPU |

---

## Practice Exercises

### Exercise 1 (Easy): Spot and Fix the Hidden $O(n^2)$
Why is this function slow on large inputs, and how do you make it $O(n)$?

```python
def unique_preserve(items: list[str]) -> list[str]:
    out = []
    for x in items:
        if x not in out:
            out.append(x)
    return out
```

<details><summary>Solution</summary>

`x not in out` scans `out` linearly each iteration → $O(n^2)$. Fix with a `set` (or `dict.fromkeys`):
```python
def unique_preserve(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))
```
Runs in $O(n)$ average time and $O(n)$ space.
</details>

### Exercise 2 (Easy): Compute Exact Time & Space Complexity
What is the time & space complexity of:
```python
def intersection_all(a: list[int], b: list[int]) -> list[int]:
    return [x for x in set(a) if x in set(b)]
```

<details><summary>Solution</summary>

**Buggy complexity:** `set(b)` is rebuilt on **every** iteration of `set(a)` → **$O(|a| \cdot |b|)$** time!
Fix by hoisting `sb = set(b)` once (or `list(set(a) & set(b))`) for **$O(|a| + |b|)$** average time and $O(|a| + |b|)$ space.
</details>

### Exercise 3 (Medium): Optimize Repeated String Concatenation
Rewrite a loop building an HTML/CSV log of 100,000 rows from $O(n^2)$ risk to guaranteed $O(n)$.

<details><summary>Solution</summary>

```python
rows = [f"{i},val_{i}" for i in range(100_000)]
csv_text = "\n".join(rows)
print(len(csv_text.splitlines()))  # 100000
```
`str.join()` pre-computes total length in one pass, allocates once, and copies each piece once → $O(n)$ total.
</details>

### Exercise 4 (Medium): `k`-th Largest Element in $O(n \log k)$ vs $O(n \log n)$
Implement `kth_largest(nums, k)` using a min-heap of size `k` instead of full sort.

<details><summary>Solution</summary>

```python
import heapq

def kth_largest(nums: list[int], k: int) -> int:
    heap = nums[:k]
    heapq.heapify(heap)               # O(k)
    for x in nums[k:]:                # (n - k) * O(log k)
        if x > heap[0]:
            heapq.heapreplace(heap, x)
    return heap[0]

print(kth_largest([3, 2, 1, 5, 6, 4], 2))  # 5
```
Time: $O(n \log k)$, Extra space: $O(k)$.
</details>

### Exercise 5 (Medium): Optimize Prefix Matching With `bisect`
Given 50k sorted timestamps and 10k query intervals `[lo, hi]`, count events inside each interval in $O((Q + N) \log N)$ instead of $O(Q \cdot N)$.

<details><summary>Solution</summary>

```python
import bisect

def count_in_ranges(timestamps: list[int], queries: list[tuple[int, int]]) -> list[int]:
    ts = sorted(timestamps)
    return [bisect.bisect_right(ts, hi) - bisect.bisect_left(ts, lo) for lo, hi in queries]

print(count_in_ranges([1, 3, 5, 5, 8, 12], [(2, 5), (5, 10)]))  # [3, 3]
```
</details>

### Exercise 6 (Advanced): Choose Data Structure for Exact Constraints
Design a structure supporting: `insert(x)` in $O(1)$ avg, `remove(x)` in $O(1)$ avg, and `get_random()` uniform in $O(1)$.

<details><summary>Solution</summary>

Combine a `list` (for $O(1)$ random index) + `dict` mapping `val -> index` (for $O(1)$ lookup); on removal, swap with the **last** element and `pop()` in $O(1)$!
```python
import random

class RandomizedSet:
    def __init__(self) -> None:
        self.arr: list[int] = []
        self.pos: dict[int, int] = {}

    def insert(self, val: int) -> bool:
        if val in self.pos:
            return False
        self.pos[val] = len(self.arr)
        self.arr.append(val)
        return True

    def remove(self, val: int) -> bool:
        if val not in self.pos:
            return False
        idx = self.pos.pop(val)
        last = self.arr.pop()
        if idx < len(self.arr):
            self.arr[idx] = last
            self.pos[last] = idx
        return True

    def get_random(self) -> int:
        return random.choice(self.arr)

rs = RandomizedSet()
rs.insert(10)
rs.insert(20)
print(rs.remove(10), rs.get_random())  # True 20
```
</details>

---

## Quick Revision Summary

- **Never forget the hidden linear traps:** `x in list`, `list.pop(0)`, `list.insert(0, x)`, `bisect.insort()`, `deque[mid]`, rebuilding `set(b)` inside a loop.
- **`dict` / `set`:** $O(1)$ avg lookup/insert/delete; `dict` uses less RAM per element than `set` when storing pairs and preserves insertion order.
- **`heapq`:** $O(n)$ `heapify`, $O(\log n)$ push/pop, $O(n \log k)$ top-$k$.
- **`bisect`:** $O(\log n)$ search, **$O(n)$** `insort`.
- **String concat:** always `"".join(parts)` for $O(n)$.
- **Measure before micro-optimizing** using `timeit` (algorithmic complexity beats constant factors).

## Related Notes

- [operators_and_comprehensions.md](../00_Python_Refresher/operators_and_comprehensions.md)
- [lists.md](lists.md)
- [dictionaries.md](dictionaries.md)
- [sets.md](sets.md)
- [collections_module.md](collections_module.md)
- [sorting_and_custom_keys.md](sorting_and_custom_keys.md)
- [collections.md](../07_Python_Utilities/collections.md)
- [itertools.md](../07_Python_Utilities/itertools.md)
- [dictionary_patterns.md](../08_Practical_Coding_Patterns/dictionary_patterns.md)
- [collections_exercises.md](../09_Practice/collections_exercises.md)
