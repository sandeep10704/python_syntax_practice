# Sets (`set` and `frozenset`)

A Python `set` is an **unordered collection of unique hashable elements**, implemented as a hash table without value slots. It gives **$O(1)$ average** membership testing, insertion, and deletion, plus native mathematical set algebra. `frozenset` is its **immutable, hashable** counterpart — safe as a `dict` key, set element, or constant lookup table.

---

## Important Syntax

| Operation | Syntax | Notes |
| --- | --- | --- |
| Literal | `s = {1, 2, 3}` | Deduplicates automatically |
| Empty set | `s = set()` | **Never `{}`** — that creates an empty `dict` |
| Immutable set | `fs = frozenset([1, 2, 3])` | Hashable; can live inside another `set` / `dict` key |
| Set comprehension | `{expr for x in it if cond}` | Unique transformed items |
| Membership | `x in s`, `x not in s` | $O(1)$ avg (vs $O(n)$ for `list`/`tuple`) |
| Union | `a \| b` or `a.union(b, c)` | Operator requires sets; method accepts any iterable |
| Intersection | `a & b` or `a.intersection(b, c)` | Operator requires sets; method accepts any iterable |
| Difference | `a - b` or `a.difference(b, c)` | Elements in `a` not in `b` |
| Symmetric diff | `a ^ b` or `a.symmetric_difference(b)` | Elements in exactly one set |
| Subset / proper | `a <= b`, `a < b` | `<=` is `issubset()`; `<` is strict subset |
| Superset / proper | `a >= b`, `a > b` | `>=` is `issuperset()`; `>` is strict superset |
| In-place algebra | `a \|= b`, `a &= b`, `a -= b`, `a ^= b` | Mutates `a` in place (also works with `set` right-hand side) |
| Type hints (3.9+) | `seen: set[int]`, `roles: frozenset[str]` | PEP 585 built-in generic |

---

## Commonly Used Methods & Functions

| Method / Function | Signature | Behavior | Time Complexity |
| --- | --- | --- | --- |
| `add` | `s.add(x)` | Add single hashable item | $O(1)$ avg |
| `update` | `s.update(*iterables)` | Union in place from one or more iterables | $O(\sum |it|)$ avg |
| `remove` | `s.remove(x)` | Remove `x`; raises **`KeyError`** if missing | $O(1)$ avg |
| `discard` | `s.discard(x)` | Remove `x` if present; **no error** if missing | $O(1)$ avg |
| `pop` | `s.pop()` | Remove & return an **arbitrary** item (`KeyError` if empty) | $O(1)$ avg |
| `clear` | `s.clear()` | Empty the set in place | $O(n)$ |
| `copy` | `s.copy()` | Shallow copy | $O(n)$ |
| `isdisjoint` | `s.isdisjoint(other)` | `True` if intersection is empty (early-exits) | $O(\min(|s|, |other|))$ avg |
| `issubset` | `s.issubset(other)` | `True` if every item of `s` is in `other` | $O(|s|)$ avg |
| `issuperset` | `s.issuperset(other)` | `True` if every item of `other` is in `s` | $O(|other|)$ avg |
| `intersection_update` | `s.intersection_update(*its)` | Keep only common items (same as `&=`) | $O(|s|)$ avg |
| `difference_update` | `s.difference_update(*its)` | Remove items found in `its` (same as `-=`) | $O(\sum |it|)$ avg |
| `len(s)` | `len(s)` | Cardinality | $O(1)$ |

> Note: `frozenset` supports all non-mutating methods and operators (`|`, `&`, `-`, `^`, `<=`, `issubset`, `isdisjoint`, etc.), and omits `add`, `remove`, `discard`, `pop`, `update`, `clear`.

---

## Syntax Examples with Expected Outputs

### 1. Set Algebra: Operators vs Methods

```python
a = {1, 2, 3, 4}
b = {3, 4, 5, 6}

print("union:", sorted(a | b))
print("intersection:", sorted(a & b))
print("difference a-b:", sorted(a - b))
print("symmetric diff:", sorted(a ^ b))
print("disjoint?:", a.isdisjoint({7, 8}))
print("subset?:", {2, 3} <= a, {2, 3} < a, a < a)

# Method accepts any iterable (list, tuple, generator), operator requires sets
print("inter w/ list:", sorted(a.intersection([2, 4, 9])))
```

**Expected Output:**
```text
union: [1, 2, 3, 4, 5, 6]
intersection: [3, 4]
difference a-b: [1, 2]
symmetric diff: [1, 2, 5, 6]
disjoint?: True
subset?: True True False
inter w/ list: [2, 4]
```

### 2. `remove()` vs `discard()` and Set Comprehensions

```python
tags = {"ml", "dl", "nlp"}
tags.discard("cv")          # safe no-op
tags.add("genai")
tags.remove("dl")           # raises KeyError if absent
print("tags:", sorted(tags))

# Comprehension: unique normalized tokens
raw = ["Python", "python ", "PY", " ml", "ML"]
norm = {s.strip().lower() for s in raw if len(s.strip()) > 2}
print("norm:", sorted(norm))
```

**Expected Output:**
```text
tags: ['genai', 'ml', 'nlp']
norm: ['ml', 'python']
```

### 3. `frozenset` as Dictionary Keys & Set Elements

```python
# Model hyperparam groups / undirected edge sets as dict keys
pair_scores = {
    frozenset({"retriever", "reranker"}): 0.87,
    frozenset({"bm25", "dense"}): 0.91,
}
print(pair_scores[frozenset(["dense", "bm25"])])

# Set of sets requires frozenset
subsets = {frozenset({1, 2}), frozenset({2, 1}), frozenset({3})}
print("unique subsets:", len(subsets))
```

**Expected Output:**
```text
0.91
unique subsets: 2
```

---

## Practical Real-World Examples

### 1. Train / Val / Test Data Leakage Verification (ML Pipeline)

```python
train_ids = {"u1", "u2", "u3", "u4"}
val_ids = {"u5", "u6", "u2"}
test_ids = {"u7", "u8"}

def check_splits(train: set[str], val: set[str], test: set[str]) -> None:
    leaks = {
        "train∩val": train & val,
        "train∩test": train & test,
        "val∩test": val & test,
    }
    for name, overlap in leaks.items():
        status = f"LEAK: {sorted(overlap)}" if overlap else "OK"
        print(f"{name:11s} -> {status}")

check_splits(train_ids, val_ids, test_ids)
```

**Expected Output:**
```text
train∩val   -> LEAK: ['u2']
train∩test  -> OK
val∩test    -> OK
```

### 2. Jaccard Similarity for Document / Retrieval Deduplication

```python
def jaccard(doc_a: str, doc_b: str) -> float:
    toks_a = set(doc_a.lower().split())
    toks_b = set(doc_b.lower().split())
    if not toks_a and not toks_b:
        return 1.0
    return len(toks_a & toks_b) / len(toks_a | toks_b)

s1 = "python hash table lookup is fast"
s2 = "python dict lookup uses hash table"
print(f"jaccard={jaccard(s1, s2):.3f}")
```

**Expected Output:**
```text
jaccard=0.500
```

### 3. RBAC Permission Check

```python
ADMIN_PERMS = frozenset({"read", "write", "delete", "deploy"})
DEV_PERMS = frozenset({"read", "write", "deploy"})
REQUIRED = frozenset({"read", "deploy"})

print("dev allowed?:", REQUIRED <= DEV_PERMS)
print("missing for dev:", sorted(ADMIN_PERMS - DEV_PERMS))
```

**Expected Output:**
```text
dev allowed?: True
missing for dev: ['delete']
```

---

## Common Mistakes & Solutions

### 1. Creating an Empty Set with `{}`

```python
# ❌ Bad: creates a dict, crashes on .add()
s = {}
print(type(s).__name__)  # dict

# ✅ Good
s = set()
print(type(s).__name__)  # set
```

### 2. Expecting Order Preservation or Indexing

Sets are unordered — iteration order depends on hash values and `PYTHONHASHSEED` (randomized across runs for strings!).

```python
# ❌ Bad: s[0] raises TypeError; relying on set order is a bug
# unique = list(set(items))   # loses order!

# ✅ Good: preserve first-seen order using dict.fromkeys
items = ["b", "a", "b", "c", "a"]
unique_ordered = list(dict.fromkeys(items))
print(unique_ordered)  # ['b', 'a', 'c']
```

### 3. Putting Unhashable Objects in a Set

```python
# ❌ Bad: list/dict/set are mutable -> unhashable
# s = {[1, 2], [3, 4]}  # TypeError: unhashable type: 'list'

# ✅ Good: use tuple or frozenset
s = {(1, 2), (3, 4)}
```

### 4. Mutating a Custom Object After Inserting into a Set

If `__hash__` depends on mutable fields, changing them **strands** the object in the wrong hash bucket — `obj in s` returns `False` even though it is stored in `s`. Always make hashed keys immutable (`@dataclass(frozen=True)`).

### 5. Using `remove()` When Absence Is Normal

```python
# ❌ Bad: noisy try/except
seen = {"a"}
try:
    seen.remove("b")
except KeyError:
    pass

# ✅ Good
seen.discard("b")
```

### 6. `a |= iterable` vs `a | iterable`

```python
s = {1, 2}
# s | [2, 3]       # ❌ TypeError (operator requires set/frozenset)
s.union([2, 3])    # ✅ {1, 2, 3}
```

---

## When to Use Each Method / Structure

| Scenario | Recommended Choice | Why |
| --- | --- | --- |
| Fast `x in container` inside loops | `set` / `frozenset` | $O(1)$ avg vs $O(n)$ `list` scan |
| Unique items, order irrelevant | `set` | Lowest overhead deduplication |
| Unique items, preserve first-seen order | `dict.fromkeys(items)` | $O(n)$, ordered since Python 3.7 |
| Set as a `dict` key or inside another set | `frozenset` | Immutable and hashable |
| Need multiplicity (counts, not just presence) | `collections.Counter` | Tracks frequencies + multiset ops |
| Delete item safely if present | `s.discard(x)` | Avoids `KeyError` & `try/except` |
| Check "any overlap?" | `a.isdisjoint(b)` | Stops on first match (no temp set) |
| Need sorted output | `sorted(s)` | Returns a new sorted `list` |

---

## Practice Exercises

### Exercise 1 (Easy): First Duplicate Character / Item
Return the first element in `seq` that appears a second time, or `None` if all elements are unique.

<details><summary>Solution</summary>

```python
def first_duplicate(seq: list[int]) -> int | None:
    seen: set[int] = set()
    for x in seq:
        if x in seen:
            return x
        seen.add(x)
    return None

print(first_duplicate([2, 5, 1, 2, 3, 5]))  # 2
```
</details>

### Exercise 2 (Easy): Find All Missing Numbers in `1..n`
Given a list of length `n` with integers in `1..n`, return all missing integers sorted.

<details><summary>Solution</summary>

```python
def find_missing(nums: list[int]) -> list[int]:
    return sorted(set(range(1, len(nums) + 1)) - set(nums))

print(find_missing([4, 3, 2, 7, 8, 2, 3, 1]))  # [5, 6]
```
</details>

### Exercise 3 (Medium): Longest Consecutive Sequence ($O(n)$)
Find the length of the longest run of consecutive integers in an unsorted list in $O(n)$ average time.

<details><summary>Solution</summary>

```python
def longest_consecutive(nums: list[int]) -> int:
    s = set(nums)
    best = 0
    for x in s:
        if x - 1 not in s:           # start of a streak only!
            y = x + 1
            while y in s:
                y += 1
            best = max(best, y - x)
    return best

print(longest_consecutive([100, 4, 200, 1, 3, 2]))  # 4
```
Each element is visited at most twice → linear average time.
</details>

### Exercise 4 (Medium): Valid Sudoku Checker
Check whether a 9×9 Sudoku board (with `"."` for empty cells) has no duplicate digits in any row, column, or 3×3 box.

<details><summary>Solution</summary>

```python
def is_valid_sudoku(board: list[list[str]]) -> bool:
    seen: set[tuple[str, int, str]] = set()
    for r in range(9):
        for c in range(9):
            ch = board[r][c]
            if ch == ".":
                continue
            keys = [
                ("row", r, ch),
                ("col", c, ch),
                ("box", (r // 3) * 3 + c // 3, ch),
            ]
            if any(k in seen for k in keys):
                return False
            seen.update(keys)
    return True

print(is_valid_sudoku([["."] * 9 for _ in range(9)]))  # True
```
</details>

### Exercise 5 (Medium): Graph Connected Components Using Visited Set
Given an undirected edge list and node count `n`, count connected components.

<details><summary>Solution</summary>

```python
from collections import defaultdict

def count_components(n: int, edges: list[tuple[int, int]]) -> int:
    adj: dict[int, list[int]] = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    visited: set[int] = set()
    comps = 0
    for start in range(n):
        if start in visited:
            continue
        comps += 1
        stack = [start]
        visited.add(start)
        while stack:
            node = stack.pop()
            for nxt in adj[node]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
    return comps

print(count_components(5, [(0, 1), (1, 2), (3, 4)]))  # 2
```
</details>

### Exercise 6 (Advanced): Word Ladder Shortest Transformation Length (BFS + Set)
Find the shortest number of words from `begin` to `end` changing one letter at a time using only words in `word_list`.

<details><summary>Solution</summary>

```python
from collections import deque
import string

def word_ladder(begin: str, end: str, word_list: list[str]) -> int:
    vocab = set(word_list)
    if end not in vocab:
        return 0
    q = deque([(begin, 1)])
    vocab.discard(begin)
    while q:
        word, dist = q.popleft()
        if word == end:
            return dist
        for i in range(len(word)):
            prefix, suffix = word[:i], word[i + 1 :]
            for ch in string.ascii_lowercase:
                cand = prefix + ch + suffix
                if cand in vocab:
                    vocab.remove(cand)   # mark visited on enqueue
                    q.append((cand, dist + 1))
    return 0

print(word_ladder("hit", "cog", ["hot", "dot", "dog", "lot", "log", "cog"]))  # 5
```
</details>

---

## Quick Revision Summary

- `set` = unordered unique hashable elements; $O(1)$ avg add/remove/lookup.
- Empty set is `set()`, **never `{}`**.
- Operators (`|`, `&`, `-`, `^`) require sets; methods (`.union()`, `.intersection()`, etc.) accept **any iterable**.
- Use `discard()` instead of `remove()` when absence isn't an error; use `isdisjoint()` to test zero overlap cheaply.
- Use `frozenset` when a set itself must be hashed (dict key, nested set).
- `set(items)` destroys order; use `dict.fromkeys(items)` to deduplicate in order.

## Related Notes

- [operators_and_comprehensions.md](../00_Python_Refresher/operators_and_comprehensions.md)
- [dictionaries.md](dictionaries.md)
- [collections_module.md](collections_module.md)
- [time_complexity.md](time_complexity.md)
- [collections.md](../07_Python_Utilities/collections.md)
- [itertools.md](../07_Python_Utilities/itertools.md)
- [dictionary_patterns.md](../08_Practical_Coding_Patterns/dictionary_patterns.md)
- [collections_exercises.md](../09_Practice/collections_exercises.md)
