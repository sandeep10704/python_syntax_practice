# Lists (`list`)

A Python `list` is a **mutable, ordered dynamic array** storing **references (pointers)** to arbitrary Python objects — not raw contiguous values like a C array or NumPy `ndarray`. In CPython, lists over-allocate capacity (growth factor ~1.125× beyond small sizes) so amortized `append()` stays $O(1)$, while front insertions and arbitrary deletions shift pointers and cost $O(n)$.

---

## Important Syntax

| Operation | Syntax | Result / Notes |
| --- | --- | --- |
| Literal & empty | `a = [1, 2, 3]`, `e = []`, `list(it)` | Creates list; `list()` copies any iterable |
| Indexing | `a[0]`, `a[-1]` | $O(1)$ access; negative index counts from end |
| Slicing | `a[start:stop:step]` | Returns a **shallow copy**; `stop` is exclusive |
| Reverse copy | `a[::-1]` | $O(n)$ new list; use `reversed(a)` for lazy iterator |
| Slice assignment | `a[1:3] = [10, 20, 30]` | Mutates in place; can resize the list |
| Slice deletion | `del a[1:3]` or `a[1:3] = []` | Shifts trailing pointers left |
| Concatenation | `a + b` | $O(n + m)$ **new** list |
| In-place extend | `a += b` | Mutates `a` in place (calls `__iadd__`, like `extend`) |
| Repetition | `[0] * n` | Repeats **references** $n$ times (unsafe for mutable items) |
| Membership | `x in a`, `x not in a` | $O(n)$ linear scan |
| Unpacking | `head, *mid, tail = a` | Starred target always captures a `list` |
| Comprehension | `[expr for x in it if cond]` | Faster than `append()` loop in CPython |
| Conditional expr | `[a if cond else b for x in it]` | Ternary goes **before** `for` |
| Nested comprehension | `[x for row in mat for x in row]` | Outer loop first, inner loop second |
| Walrus in comp | `[y for x in it if (y := f(x)) > 0]` | Avoids recomputing `f(x)` |
| Type hint (3.9+) | `nums: list[int]`, `grid: list[list[float]]` | PEP 585 built-in generic |

---

## Commonly Used Methods & Functions

| Method / Function | Signature | Behavior | Time Complexity |
| --- | --- | --- | --- |
| `append` | `a.append(x)` | Add single element to end | $O(1)$ amortized |
| `extend` | `a.extend(iterable)` | Append all elements from `iterable` | $O(k)$ amortized ($k = \text{len(iterable)}$) |
| `insert` | `a.insert(i, x)` | Insert `x` before index `i` | $O(n)$ |
| `pop` | `a.pop([i])` | Remove & return item at `i` (default `-1`) | $O(1)$ at end, $O(n)$ otherwise |
| `remove` | `a.remove(x)` | Remove **first** occurrence of `x` (`ValueError` if missing) | $O(n)$ |
| `clear` | `a.clear()` | Remove all items in place (keeps list identity) | $O(n)$ |
| `index` | `a.index(x[, start[, stop]])` | Index of first match (`ValueError` if missing) | $O(n)$ |
| `count` | `a.count(x)` | Count occurrences of `x` | $O(n)$ |
| `copy` | `a.copy()` | Shallow copy (same as `a[:]`) | $O(n)$ |
| `reverse` | `a.reverse()` | Reverse **in place**, returns `None` | $O(n)$ |
| `sort` | `a.sort(*, key=None, reverse=False)` | Timsort **in place**, stable, returns `None` | $O(n \log n)$ worst, $O(n)$ nearly sorted |
| `sorted(a)` | `sorted(it, *, key=None, reverse=False)` | Returns a **new** sorted list | $O(n \log n)$ worst |
| `len(a)` | `len(a)` | Number of items (cached in C struct) | $O(1)$ |
| `min` / `max` / `sum` | `min(a, key=...)`, `sum(a, start=0)` | Reductions over iterable | $O(n)$ |
| `enumerate` | `enumerate(a, start=0)` | Yields `(index, value)` pairs | $O(1)$ setup |
| `zip` | `zip(a, b, strict=True)` | Pairs elements (`strict=True` added in 3.10) | $O(1)$ setup |
| `any` / `all` | `any(gen)`, `all(gen)` | Short-circuiting boolean reductions | $O(n)$ worst |

---

## Syntax Examples with Expected Outputs

### 1. Slicing, Slice Assignment & Unpacking

```python
nums = [0, 1, 2, 3, 4, 5, 6]
print(nums[1:5:2])      # start=1, stop=5, step=2
print(nums[::-1])       # reversed copy
print(nums[-3:])        # last 3 elements

# In-place slice replacement (resizes list)
nums[2:4] = [20, 30, 40]
print(nums)

# Starred unpacking
first, *middle, last = nums
print(first, middle, last)

# Shallow slice copy vs alias
alias = nums
copy_ = nums[:]
alias[0] = 99
print(nums[0], copy_[0])
```

**Expected Output:**
```text
[1, 3]
[6, 5, 4, 3, 2, 1, 0]
[4, 5, 6]
[0, 1, 20, 30, 40, 4, 5, 6]
0 [1, 20, 30, 40, 4, 5] 6
99 0
```

### 2. Comprehensions, Nesting & Walrus Operator

```python
# Filtering and ternary mapping
vals = [-3, -1, 0, 2, 5]
relu = [x if x > 0 else 0 for x in vals]
pos_sq = [x * x for x in vals if x > 0]
print("relu:", relu)
print("pos_sq:", pos_sq)

# Flatten 2D matrix & transpose
mat = [[1, 2, 3], [4, 5, 6]]
flat = [x for row in mat for x in row]
transpose = [[row[j] for row in mat] for j in range(len(mat[0]))]
transpose_zip = [list(col) for col in zip(*mat, strict=True)]
print("flat:", flat)
print("transpose:", transpose)
print("transpose_zip:", transpose_zip)

# Walrus operator avoids calling expensive transform twice
raw = ["  12 ", "bad", " 7", "  0 "]
parsed = [n for s in raw if (t := s.strip()).isdigit() and (n := int(t)) > 0]
print("parsed:", parsed)
```

**Expected Output:**
```text
relu: [0, 0, 0, 2, 5]
pos_sq: [4, 25]
flat: [1, 2, 3, 4, 5, 6]
transpose: [[1, 4], [2, 5], [3, 6]]
transpose_zip: [[1, 4], [2, 5], [3, 6]]
parsed: [12, 7]
```

### 3. Shallow vs Deep Copy

```python
import copy

grid = [[1, 2], [3, 4]]
shallow = grid.copy()          # outer list new, inner lists shared
deep = copy.deepcopy(grid)     # inner lists also cloned

grid[0].append(99)
print("shallow:", shallow)
print("deep:", deep)
```

**Expected Output:**
```text
shallow: [[1, 2, 99], [3, 4]]
deep: [[1, 2], [3, 4]]
```

---

## Practical Real-World Examples

### 1. Mini-Batching & Sequence Padding (ML/NLP Data Pipeline)

```python
def make_batches(
    samples: list[list[int]],
    batch_size: int,
    pad_id: int = 0,
) -> list[list[list[int]]]:
    batches: list[list[list[int]]] = []
    for i in range(0, len(samples), batch_size):
        chunk = samples[i : i + batch_size]
        max_len = max(len(seq) for seq in chunk)
        padded = [seq + [pad_id] * (max_len - len(seq)) for seq in chunk]
        batches.append(padded)
    return batches

token_ids = [[101, 2054, 102], [101, 2003, 1996, 3899, 102], [101, 102]]
for idx, batch in enumerate(make_batches(token_ids, batch_size=2)):
    print(f"Batch {idx}: {batch}")
```

**Expected Output:**
```text
Batch 0: [[101, 2054, 102, 0, 0], [101, 2003, 1996, 3899, 102]]
Batch 1: [[101, 102]]
```

### 2. Chunked Rolling Window Over Metrics

```python
def moving_average(values: list[float], window: int) -> list[float]:
    if window <= 0 or window > len(values):
        return []
    win_sum = sum(values[:window])
    result = [round(win_sum / window, 3)]
    for i in range(window, len(values)):
        win_sum += values[i] - values[i - window]
        result.append(round(win_sum / window, 3))
    return result

losses = [2.4, 1.8, 1.5, 1.2, 0.9, 0.7]
print("MA(3):", moving_average(losses, 3))
```

**Expected Output:**
```text
MA(3): [1.9, 1.5, 1.2, 0.933]
```

---

## Common Mistakes & Solutions

### 1. Creating a 2D Grid with `[[0] * n] * m`

All inner rows reference the **exact same list object**.

```python
# ❌ Bad: mutating one row mutates all rows
grid = [[0] * 3] * 2
grid[0][1] = 5
print(grid)  # [[0, 5, 0], [0, 5, 0]]

# ✅ Good: distinct inner list per row
grid = [[0] * 3 for _ in range(2)]
grid[0][1] = 5
print(grid)  # [[0, 5, 0], [0, 0, 0]]
```

### 2. Mutable Default Argument

Default arguments are evaluated **once at function definition time**, not per call.

```python
# ❌ Bad: state leaks across calls
def add_item(x: int, bucket: list[int] = []) -> list[int]:
    bucket.append(x)
    return bucket

# ✅ Good: sentinel None
def add_item(x: int, bucket: list[int] | None = None) -> list[int]:
    if bucket is None:
        bucket = []
    bucket.append(x)
    return bucket
```

### 3. Mutating a List While Iterating Forward

Removing shifts indices left, causing the next element to be skipped.

```python
# ❌ Bad: skips elements (leaves 2 behind!)
nums = [1, 2, 3, 4]
for x in nums:
    if x < 4:
        nums.remove(x)
print(nums)  # [2, 4]

# ✅ Good: build a new list via comprehension (or slice-assign nums[:])
nums = [1, 2, 3, 4]
nums[:] = [x for x in nums if x >= 4]
print(nums)  # [4]
```

### 4. Assigning `list.sort()` or `list.reverse()`

In-place mutators return `None` in Python by design.

```python
# ❌ Bad
data = [3, 1, 2]
data = data.sort()      # None!

# ✅ Good
data = [3, 1, 2]
data.sort()             # mutates in place -> [1, 2, 3]
# OR keep original intact:
new_data = sorted([3, 1, 2])
```

### 5. `append()` vs `extend()` (and `+=` with strings)

```python
# ❌ Bad: nests list or splits string into chars
a = [1, 2]
a.append([3, 4])        # [1, 2, [3, 4]]
b = ["ok"]
b.extend("hi")          # ['ok', 'h', 'i']

# ✅ Good
a = [1, 2]
a.extend([3, 4])        # [1, 2, 3, 4]
b = ["ok"]
b.append("hi")          # ['ok', 'hi']
```

### 6. Using `list` as a Queue or Membership Table

- `list.pop(0)` / `list.insert(0, x)` is $O(n)$ → use `collections.deque` ($O(1)$ ends).
- Repeated `x in my_list` is $O(n)$ → convert to `set` for $O(1)$ average lookup.
- Numeric vectors/matrices in ML → use NumPy `ndarray` or PyTorch `Tensor` (contiguous memory, SIMD).

---

## When to Use Each Method / Structure

| Scenario | Recommended Choice | Why |
| --- | --- | --- |
| Stack (LIFO) | `list.append()` + `list.pop()` | Both $O(1)$ amortized at the tail |
| Queue / BFS / sliding deque | `collections.deque` | $O(1)$ `appendleft()` and `popleft()` |
| Fast membership checks | `set` / `frozenset` | $O(1)$ avg vs $O(n)$ scan |
| Fixed heterogeneous record | `tuple` or `namedtuple` | Immutable, lower memory, hashable |
| Sorted inserts / range queries | `bisect` module on sorted `list` | $O(\log n)$ search (still $O(n)$ insert shift) |
| Priority queue / Top-K | `heapq` | $O(\log n)$ push/pop vs $O(n \log n)$ re-sort |
| In-place sort when caller owns list | `a.sort()` | Avoids allocating a copy |
| Need original order preserved | `sorted(a)` | Returns new list; works on any iterable |
| Large numerical arrays | NumPy `ndarray` | Contiguous C buffers, vectorized ops |

---

## Practice Exercises

### Exercise 1 (Easy): Rotate Right by `k` In-Place
Given `nums` and non-negative integer `k`, rotate `nums` to the right by `k` steps in place using $O(1)$ extra space (handle `k >= len(nums)`).

<details><summary>Solution</summary>

```python
def rotate_right(nums: list[int], k: int) -> None:
    n = len(nums)
    if n == 0:
        return
    k %= n
    def reverse(lo: int, hi: int) -> None:
        while lo < hi:
            nums[lo], nums[hi] = nums[hi], nums[lo]
            lo += 1
            hi -= 1
    reverse(0, n - 1)
    reverse(0, k - 1)
    reverse(k, n - 1)

arr = [1, 2, 3, 4, 5, 6, 7]
rotate_right(arr, 3)
print(arr)  # [5, 6, 7, 1, 2, 3, 4]
```
</details>

### Exercise 2 (Easy): Deduplicate Preserving Order
Remove duplicates from a list while maintaining first-seen order without using a manual `seen` loop.

<details><summary>Solution</summary>

```python
items = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]
unique = list(dict.fromkeys(items))
print(unique)  # [3, 1, 4, 5, 9, 2, 6]
```
Python 3.7+ guarantees dict insertion order, so `dict.fromkeys()` runs in $O(n)$ average time in C.
</details>

### Exercise 3 (Medium): Flatten Arbitrarily Nested Lists
Write `flatten(nested)` that converts `[1, [2, [3, 4], 5], []]` into `[1, 2, 3, 4, 5]`.

<details><summary>Solution</summary>

```python
from typing import Any

def flatten(nested: list[Any]) -> list[Any]:
    out: list[Any] = []
    stack: list[Any] = [iter(nested)]
    while stack:
        try:
            item = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        if isinstance(item, list):
            stack.append(iter(item))
        else:
            out.append(item)
    return out

print(flatten([1, [2, [3, 4], 5], []]))  # [1, 2, 3, 4, 5]
```
Iterative stack avoids Python's recursion limit on deeply nested inputs.
</details>

### Exercise 4 (Medium): Merge Overlapping Intervals
Given a list of `[start, end]` intervals, merge all overlapping intervals.

<details><summary>Solution</summary>

```python
def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: pair[0])
    merged = [ordered[0][:]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged

print(merge_intervals([[1, 3], [2, 6], [8, 10], [9, 12]]))
# [[1, 6], [8, 12]]
```
</details>

### Exercise 5 (Medium): Product Except Self Without Division
Return a list where `out[i]` is the product of all elements of `nums` except `nums[i]` in $O(n)$ time.

<details><summary>Solution</summary>

```python
def product_except_self(nums: list[int]) -> list[int]:
    n = len(nums)
    out = [1] * n
    prefix = 1
    for i in range(n):
        out[i] = prefix
        prefix *= nums[i]
    suffix = 1
    for i in range(n - 1, -1, -1):
        out[i] *= suffix
        suffix *= nums[i]
    return out

print(product_except_self([1, 2, 3, 4]))  # [24, 12, 8, 6]
```
</details>

### Exercise 6 (Advanced): In-Place Dutch National Flag Partition (0s, 1s, 2s)
Sort a list containing only `0`, `1`, and `2` in a single pass with $O(1)$ extra space.

<details><summary>Solution</summary>

```python
def sort_colors(nums: list[int]) -> None:
    lo = mid = 0
    hi = len(nums) - 1
    while mid <= hi:
        if nums[mid] == 0:
            nums[lo], nums[mid] = nums[mid], nums[lo]
            lo += 1
            mid += 1
        elif nums[mid] == 1:
            mid += 1
        else:
            nums[mid], nums[hi] = nums[hi], nums[mid]
            hi -= 1

c = [2, 0, 2, 1, 1, 0]
sort_colors(c)
print(c)  # [0, 0, 1, 1, 2, 2]
```
</details>

---

## Quick Revision Summary

- `list` = mutable dynamic array of object pointers; $O(1)$ index & amortized tail `append`/`pop`, $O(n)$ front ops & membership.
- Slicing (`a[:]`) creates a **shallow copy**; use `copy.deepcopy()` for nested mutables.
- Never write `[[0] * n] * m`, mutable default args `def f(x=[])`, or `a = a.sort()`.
- Use `list` as a **stack**, `deque` as a **queue**, `set` for **membership**, `heapq` for **top-k/priority queue**.
- To preserve identity when filtering, assign to the full slice: `nums[:] = [...]`.
- For binary search on sorted lists, use `bisect` (see [collections_module.md](collections_module.md)).

## Related Notes

- [operators_and_comprehensions.md](../00_Python_Refresher/operators_and_comprehensions.md)
- [collections_module.md](collections_module.md)
- [sorting_and_custom_keys.md](sorting_and_custom_keys.md)
- [time_complexity.md](time_complexity.md)
- [collections.md](../07_Python_Utilities/collections.md)
- [itertools.md](../07_Python_Utilities/itertools.md)
- [dictionary_patterns.md](../08_Practical_Coding_Patterns/dictionary_patterns.md)
- [collections_exercises.md](../09_Practice/collections_exercises.md)
