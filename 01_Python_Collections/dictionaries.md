# Dictionaries (`dict`)

A Python `dict` is a **hash-table mapping** from **hashable keys** to arbitrary values. Since Python 3.7 (guaranteed by the language spec), dicts **preserve insertion order** using a compact split-table layout (indices array + dense entries array) introduced in CPython 3.6. Lookup, insertion, and deletion are **$O(1)$ average** ($O(n)$ pathological worst case on hash collisions).

---

## Important Syntax

| Operation | Syntax | Notes |
| --- | --- | --- |
| Literal & empty | `d = {"a": 1}`, `e = {}`, `dict(a=1)` | `{}` is an empty `dict`, **not** a `set` |
| From pairs | `dict([("a", 1), ("b", 2)])` | Also accepts mapping + keyword args |
| Access / assign | `d["a"]`, `d["b"] = 2` | `d["missing"]` raises `KeyError` |
| Delete key | `del d["a"]` | Raises `KeyError` if missing |
| Membership | `"a" in d`, `"a" not in d` | Checks **keys** in $O(1)$ average |
| Comprehension | `{k: v for k, v in pairs if cond}` | Duplicate keys: last write wins |
| Invert mapping | `{v: k for k, v in d.items()}` | Assumes values are hashable & unique |
| Merge (new dict, 3.9+) | `d3 = d1 \| d2` | PEP 584; right side wins on conflicts |
| In-place merge (3.9+) | `d1 \|= d2` | Equivalent to `d1.update(d2)` (also accepts pairs) |
| Dict unpacking merge | `{**d1, **d2, "c": 3}` | Works in Python 3.5+; creates new dict |
| Pattern matching (3.10+) | `match msg: case {"role": r, **rest}: ...` | Extra keys ignored unless captured with `**rest` |
| Type hint (3.9+) | `scores: dict[str, float]` | PEP 585 built-in generic |

---

## Commonly Used Methods & Functions

| Method / Function | Signature | Behavior | Time Complexity |
| --- | --- | --- | --- |
| `get` | `d.get(k, default=None)` | Return value or `default` **without mutating** `d` | $O(1)$ avg |
| `keys` | `d.keys()` | Dynamic **view** (`dict_keys`); supports set ops `& \| - ^` | $O(1)$ creation |
| `values` | `d.values()` | Dynamic **view** (`dict_values`); not set-like | $O(1)$ creation |
| `items` | `d.items()` | Dynamic **view** (`dict_items`) of `(k, v)` pairs; set-like if values hashable | $O(1)$ creation |
| `update` | `d.update(other, **kw)` | Insert/overwrite from mapping, iterable of pairs, or kwargs | $O(m)$ avg |
| `setdefault` | `d.setdefault(k, default=None)` | If `k` missing, insert `d[k] = default`; return `d[k]` | $O(1)$ avg |
| `pop` | `d.pop(k[, default])` | Remove & return `d[k]`; raises `KeyError` if missing & no default | $O(1)$ avg |
| `popitem` | `d.popitem()` | Remove & return **last inserted** `(k, v)` pair (LIFO since 3.7) | $O(1)$ avg |
| `copy` | `d.copy()` | Shallow copy | $O(n)$ |
| `clear` | `d.clear()` | Remove all entries in place | $O(n)$ |
| `fromkeys` | `dict.fromkeys(keys, val=None)` | Build dict assigning the **same `val` object** to all keys | $O(n)$ |
| `reversed(d)` | `reversed(d)` | Iterates keys in reverse insertion order (3.8+) | $O(1)$ setup |
| `len(d)` | `len(d)` | Entry count | $O(1)$ |
| `\|` / `\|=` | `d1 \| d2`, `d1 \|= d2` | Merge returning new dict / merge in place (3.9+) | $O(n + m)$ / $O(m)$ |

---

## Syntax Examples with Expected Outputs

### 1. Core Methods: `get`, `setdefault`, `update`, `pop`, `popitem`, `keys/values/items`

```python
cfg = {"model": "bert", "lr": 1e-4}

# Safe read without inserting
print("epochs:", cfg.get("epochs", 10))
print("after get:", cfg)

# setdefault inserts only if key is absent
tags = cfg.setdefault("tags", [])
tags.append("nlp")
print("after setdefault:", cfg)

# update & merge operator (PEP 584)
overrides = {"lr": 3e-5, "batch_size": 32}
merged = cfg | overrides
print("merged:", merged)
cfg |= {"seed": 42}

# pop & popitem (LIFO order guaranteed since 3.7)
bs = merged.pop("batch_size", 16)
last_kv = cfg.popitem()
print(f"popped bs={bs}, popitem={last_kv}")

# Views reflect mutations dynamically
keys_view = cfg.keys()
cfg["device"] = "cuda"
print("live keys:", list(keys_view))
print("items:", list(cfg.items()))
print("values:", list(cfg.values()))
```

**Expected Output:**
```text
epochs: 10
after get: {'model': 'bert', 'lr': 1e-4}
after setdefault: {'model': 'bert', 'lr': 1e-4, 'tags': ['nlp']}
merged: {'model': 'bert', 'lr': 3e-05, 'tags': ['nlp'], 'batch_size': 32}
popped bs=32, popitem=('seed', 42)
live keys: ['model', 'lr', 'tags', 'device']
items: [('model', 'bert'), ('lr', 0.0001), ('tags', ['nlp']), ('device', 'cuda')]
values: ['bert', 0.0001, ['nlp'], 'cuda']
```

### 2. Dictionary View Set Operations & Comprehensions

```python
a = {"loss": 0.4, "acc": 0.88, "f1": 0.85}
b = {"loss": 0.3, "acc": 0.88, "auc": 0.92}

print("common keys:", sorted(a.keys() & b.keys()))
print("only in a:", a.keys() - b.keys())
print("identical pairs:", a.items() & b.items())

# Comprehension: filter & transform
high = {k: round(v * 100, 1) for k, v in a.items() if v >= 0.8}
print("high %:", high)

# Invert dict
id2tok = {0: "<pad>", 1: "<unk>", 2: "hello"}
tok2id = {v: k for k, v in id2tok.items()}
print("tok2id:", tok2id)
```

**Expected Output:**
```text
common keys: ['acc', 'loss']
only in a: {'f1'}
identical pairs: {('acc', 0.88)}
high %: {'acc': 88.0, 'f1': 85.0}
tok2id: {'<pad>': 0, '<unk>': 1, 'hello': 2}
```

### 3. `|=`, `update()` With Iterable of Pairs & `reversed()`

```python
d = {"a": 1, "b": 2}
d |= [("b", 20), ("c", 30)]   # |= accepts iterable of pairs; | requires dict!
print("d:", d)
print("reversed keys:", list(reversed(d)))
```

**Expected Output:**
```text
d: {'a': 1, 'b': 20, 'c': 30}
reversed keys: ['c', 'b', 'a']
```

---

## Practical Real-World Examples

### 1. Safely Traversing & Flattening Nested JSON / LLM API Responses

```python
from typing import Any

payload = {
    "id": "chatcmpl-9x",
    "model": "gemini-2.5",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello!"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 18, "completion_tokens": 4, "total_tokens": 22},
}

# Safe chained lookup with defaults
content = (
    payload.get("choices", [{}])[0]
    .get("message", {})
    .get("content", "")
)
total_tokens = payload.get("usage", {}).get("total_tokens", 0)
print(f"reply={content!r}, tokens={total_tokens}")

# Flatten nested dict keys into dot-notation paths
def flatten_dict(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        path = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten_dict(v, path))
        else:
            out[path] = v
    return out

print(flatten_dict({"usage": payload["usage"], "model": payload["model"]}))
```

**Expected Output:**
```text
reply='Hello!', tokens=22
{'usage.prompt_tokens': 18, 'usage.completion_tokens': 4, 'usage.total_tokens': 22, 'model': 'gemini-2.5'}
```

### 2. Deep Merge of Default + User Config Dicts

```python
from typing import Any

def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = base.copy()
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result

defaults = {"opt": {"name": "adamw", "lr": 1e-3, "wd": 0.01}, "epochs": 10}
user_cfg = {"opt": {"lr": 3e-4}, "amp": True}
print(deep_merge(defaults, user_cfg))
```

**Expected Output:**
```text
{'opt': {'name': 'adamw', 'lr': 0.0003, 'wd': 0.01}, 'epochs': 10, 'amp': True}
```

### 3. Frequency Counting & Grouping Without Extra Imports

```python
labels = ["cat", "dog", "cat", "bird", "cat", "dog"]

counts: dict[str, int] = {}
for label in labels:
    counts[label] = counts.get(label, 0) + 1

# Group records by key
records = [("train", 0.21), ("val", 0.34), ("train", 0.18), ("val", 0.29)]
grouped: dict[str, list[float]] = {}
for split, loss in records:
    grouped.setdefault(split, []).append(loss)

print("counts:", counts)
print("grouped:", grouped)
```

**Expected Output:**
```text
counts: {'cat': 3, 'dog': 2, 'bird': 1}
grouped: {'train': [0.21, 0.18], 'val': [0.34, 0.29]}
```

*(For cleaner code in production, prefer `collections.Counter` and `collections.defaultdict` — see [collections_module.md](collections_module.md).)*

---

## Common Mistakes & Solutions

### 1. `dict.get(k, default)` vs `dict.setdefault(k, default)`

- `get()` **does not insert** the key and only returns the default.
- `setdefault()` **mutates** the dict by inserting `default` when absent — AND **always evaluates** the `default` argument even if the key already exists!

```python
# ❌ Bad: wastes allocation & does NOT store the list in d
d = {}
d.get("items", []).append("x")   # appends to throwaway list!
print(d)                         # {}

# ✅ Good: setdefault inserts & returns the stored list (or use defaultdict(list))
d = {}
d.setdefault("items", []).append("x")
print(d)                         # {'items': ['x']}
```

### 2. `dict.fromkeys(keys, [])` Shares One Mutable Object

```python
# ❌ Bad: every key points to the exact same list!
buckets = dict.fromkeys(["a", "b", "c"], [])
buckets["a"].append(1)
print(buckets)  # {'a': [1], 'b': [1], 'c': [1]}

# ✅ Good: dict comprehension creates distinct lists
buckets = {k: [] for k in ["a", "b", "c"]}
buckets["a"].append(1)
print(buckets)  # {'a': [1], 'b': [], 'c': []}
```

### 3. Mutating Dict Size While Iterating

Raises `RuntimeError: dictionary changed size during iteration`.

```python
# ❌ Bad
scores = {"a": 0.2, "b": 0.9, "c": 0.1}
# for k, v in scores.items():
#     if v < 0.5:
#         del scores[k]  # RuntimeError!

# ✅ Good: iterate over a snapshot list(scores) or rebuild via comprehension
scores = {k: v for k, v in scores.items() if v >= 0.5}
print(scores)  # {'b': 0.9}
```

### 4. `True == 1 == 1.0` and `False == 0 == 0.0` Key Collisions

In Python, equal keys with matching hashes occupy the **same slot** (original key object stays, value updates).

```python
# ❌ Confusing behavior
d = {1: "int", True: "bool", 1.0: "float"}
print(d)  # {1: 'float'}

# ✅ Good: keep dictionary key types consistent (e.g., all str or all int)
```

### 5. `d.get(k, default)` When the Stored Value Is `None` or `0`

`get()` only returns `default` when the key is **absent**, NOT when `d[k]` is `None` or falsy.

```python
cfg = {"timeout": None}
print(cfg.get("timeout", 30))            # None (key IS present!)
val = cfg.get("timeout")
timeout = 30 if val is None else val     # ✅ 30
print(timeout)
```

### 6. Using `|` vs `|=` With Non-Dict Mappings

```python
d = {"a": 1}
# d | [("b", 2)]   # ❌ TypeError: unsupported operand type(s) for |
d |= [("b", 2)]    # ✅ works (calls __ior__, behaves like update())
```

---

## When to Use Each Method / Structure

| Need | Recommended Tool | Why |
| --- | --- | --- |
| Read with fallback, no mutation | `d.get(k, default)` | Safe, zero side effects |
| Insert mutable default once | `defaultdict(list)` / `setdefault` | Avoids `KeyError`; `defaultdict` skips eager default eval |
| Counting hashable items | `collections.Counter` | Built-in `most_common()`, multiset arithmetic |
| Shallow merge returning new dict | `d1 \| d2` (3.9+) | Readable, non-mutating |
| Nested config merge | Recursive helper (`deep_merge`) | `\|` and `update()` are shallow only |
| Layered scope/config lookup without copying | `collections.ChainMap` | Zero-copy fallback chain |
| Remove key safely if present | `d.pop(k, None)` | Avoids `if k in d: del d[k]` double lookup |
| Fixed schema object with attribute access | `@dataclass` / `TypedDict` | Better IDE/type-checker support than raw `dict` |

---

## Practice Exercises

### Exercise 1 (Easy): Group Anagrams
Given a list of lowercase words, group anagrams together using a dict.

<details><summary>Solution</summary>

```python
def group_anagrams(words: list[str]) -> list[list[str]]:
    groups: dict[tuple[int, ...], list[str]] = {}
    for w in words:
        key = [0] * 26
        for ch in w:
            key[ord(ch) - ord("a")] += 1
        groups.setdefault(tuple(key), []).append(w)
    return list(groups.values())

print(group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"]))
# [['eat', 'tea', 'ate'], ['tan', 'nat'], ['bat']]
```
Using a 26-count tuple key is $O(n \cdot L)$ instead of $O(n \cdot L \log L)$ with `sorted(w)`.
</details>

### Exercise 2 (Easy): Two Sum (Indices)
Return the indices `(i, j)` of two numbers adding up to `target` in $O(n)$ time.

<details><summary>Solution</summary>

```python
def two_sum(nums: list[int], target: int) -> tuple[int, int] | None:
    seen: dict[int, int] = {}
    for i, x in enumerate(nums):
        comp = target - x
        if comp in seen:
            return (seen[comp], i)
        seen[x] = i
    return None

print(two_sum([2, 7, 11, 15], 9))  # (0, 1)
```
</details>

### Exercise 3 (Medium): Build NLP Vocabulary (`tok2id` / `id2tok`) with Frequency Cutoff
Given tokenized sentences and `min_freq`, build `tok2id` starting with `{"<pad>": 0, "<unk>": 1}`.

<details><summary>Solution</summary>

```python
def build_vocab(sentences: list[list[str]], min_freq: int = 2) -> dict[str, int]:
    freqs: dict[str, int] = {}
    for sent in sentences:
        for tok in sent:
            freqs[tok] = freqs.get(tok, 0) + 1
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, cnt in sorted(freqs.items(), key=lambda kv: (-kv[1], kv[0])):
        if cnt >= min_freq:
            vocab[tok] = len(vocab)
    return vocab

sents = [["the", "cat", "sat"], ["the", "dog", "sat"], ["a", "cat"]]
print(build_vocab(sents, min_freq=2))
# {'<pad>': 0, '<unk>': 1, 'cat': 2, 'sat': 3, 'the': 4}
```
</details>

### Exercise 4 (Medium): Diff Two Config Dicts
Return `{"added": ..., "removed": ..., "changed": {k: (old, new)}}` comparing two flat dicts using `dict_keys` set ops.

<details><summary>Solution</summary>

```python
from typing import Any

def diff_dicts(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    ok, nk = old.keys(), new.keys()
    return {
        "added": {k: new[k] for k in nk - ok},
        "removed": {k: old[k] for k in ok - nk},
        "changed": {k: (old[k], new[k]) for k in ok & nk if old[k] != new[k]},
    }

print(diff_dicts({"a": 1, "b": 2}, {"b": 20, "c": 3}))
# {'added': {'c': 3}, 'removed': {'a': 1}, 'changed': {'b': (2, 20)}}
```
</details>

### Exercise 5 (Medium): Subarray Sum Equals `k`
Count contiguous subarrays whose sum equals `k` (negatives allowed) in $O(n)$ time.

<details><summary>Solution</summary>

```python
def subarray_sum(nums: list[int], k: int) -> int:
    prefix_counts = {0: 1}
    cur = total = 0
    for x in nums:
        cur += x
        total += prefix_counts.get(cur - k, 0)
        prefix_counts[cur] = prefix_counts.get(cur, 0) + 1
    return total

print(subarray_sum([1, 2, 3, -2, 5], 3))  # 3 ([1, 2], [3], [2, 3, -2])
```
</details>

### Exercise 6 (Advanced): Minimal LRU Cache Using Plain `dict` (Python 3.7+ Order)
Implement `get` and `put` in $O(1)$ using insertion order (`pop` + reinsert, `next(iter(d))` to evict oldest).

<details><summary>Solution</summary>

```python
class LRUCache:
    def __init__(self, capacity: int) -> None:
        self.cap = capacity
        self.data: dict[int, int] = {}

    def get(self, key: int) -> int:
        if key not in self.data:
            return -1
        val = self.data.pop(key)
        self.data[key] = val          # move to most-recent end
        return val

    def put(self, key: int, value: int) -> None:
        if key in self.data:
            self.data.pop(key)
        elif len(self.data) >= self.cap:
            oldest = next(iter(self.data))
            del self.data[oldest]
        self.data[key] = value

cache = LRUCache(2)
cache.put(1, 10)
cache.put(2, 20)
print(cache.get(1))   # 10 (1 is now most recent)
cache.put(3, 30)      # evicts 2
print(cache.get(2))   # -1
```
*(In real code, `OrderedDict.move_to_end()` communicates intent even more clearly — see [collections_module.md](collections_module.md).)*
</details>

---

## Quick Revision Summary

- `dict` is an **insertion-ordered** hash map (guaranteed since Python 3.7) with $O(1)$ average lookup/insert/delete.
- Keys must be **hashable** (immutable primitives, tuples of hashables, `frozenset`).
- `get()` reads without inserting; `setdefault()` inserts & mutates (and eagerly evaluates its default!).
- `d1 | d2` returns a new merged dict; `d1 |= d2` mutates in place (and also accepts iterables of pairs).
- `d.keys()` and `d.items()` are live views supporting set operators (`&`, `|`, `-`, `^`).
- Never use `dict.fromkeys(keys, [])` or mutate dict keys while iterating over it directly.

## Related Notes

- [operators_and_comprehensions.md](../00_Python_Refresher/operators_and_comprehensions.md)
- [collections_module.md](collections_module.md)
- [sets.md](sets.md)
- [time_complexity.md](time_complexity.md)
- [collections.md](../07_Python_Utilities/collections.md)
- [itertools.md](../07_Python_Utilities/itertools.md)
- [dictionary_patterns.md](../08_Practical_Coding_Patterns/dictionary_patterns.md)
- [collections_exercises.md](../09_Practice/collections_exercises.md)
