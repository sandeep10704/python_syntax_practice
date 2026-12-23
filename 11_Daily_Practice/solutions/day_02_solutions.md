# Day 02 Solutions — Dictionaries, Sets & Nested JSON/API Records

Reference solutions for [Day 02](../day_02.md). All snippets are pure Python 3.11+ standard library (also verified on Python 3.10).

---

### Problem 1: Layer Model Hyperparameter Configs

```python
defaults = {"lr": 1e-3, "batch_size": 32, "epochs": 10, "fp16": False}
profile = {"lr": 3e-4, "fp16": True}
cli_override = {"epochs": 3, "seed": 42}

merged = defaults | profile | cli_override

print(f"merged: {merged}")
print(f"defaults_intact: {defaults}")
```

**Output:**
```text
merged: {'lr': 0.0003, 'batch_size': 32, 'epochs': 3, 'fp16': True, 'seed': 42}
defaults_intact: {'lr': 0.001, 'batch_size': 32, 'epochs': 10, 'fp16': False}
```

**Explanation:** The `|` operator builds a brand-new dict from left to right where later keys overwrite earlier ones, leaving all source dicts untouched.

**Takeaway:** Time $O(K)$, Space $O(K)$. Note `|` performs a *shallow* merge—see Problem 9 for nested configs.

---

### Problem 2: Vocabulary Drift & Coverage Check

```python
train_tokens = ["model", "layer", "loss", "grad", "adam", "token", "model"]
eval_tokens = ["model", "token", "lora", "loss", "quant"]

train_set = set(train_tokens)
eval_set = set(eval_tokens)

shared = sorted(train_set & eval_set)
oov = sorted(eval_set - train_set)
coverage = round(len(shared) / len(eval_set), 2) if eval_set else 0.0

print(f"shared: {shared}")
print(f"oov: {oov}")
print(f"coverage: {coverage}")
```

**Output:**
```text
shared: ['loss', 'model', 'token']
oov: ['lora', 'quant']
coverage: 0.6
```

**Explanation:** Converting to sets removes duplicate tokens in $O(n)$ and enables mathematical intersection (`&`) and difference (`-`).

**Takeaway:** Set ops take $O(\min(|T|, |E|))$ for `&` and $O(|E|)$ for `-`; sorting dominates only the final output.

---

### Problem 3: Order-Preserving RAG Chunk Deduplication

```python
chunk_ids = ["c12", "c05", "c12", "c08", "c05", "c19", "c08", "c01"]

unique = list(dict.fromkeys(chunk_ids))
removed = len(chunk_ids) - len(unique)

print(f"unique: {unique}")
print(f"removed: {removed}")
```

**Output:**
```text
unique: ['c12', 'c05', 'c08', 'c19', 'c01']
removed: 3
```

**Explanation:** `dict.fromkeys()` inserts each key once in C while preserving first-seen insertion order.

**Takeaway:** Time $O(n)$, Space $O(n)$. Idiomatic Python alternative to manually maintaining both a `seen` set and an output list.

---

### Problem 4: Invert Token-to-ID Vocabulary & Check Bijection

```python
vocab_clean = {"<pad>": 0, "<unk>": 1, "hello": 2, "world": 3}
vocab_dirty = {"<pad>": 0, "<unk>": 1, "hi": 2, "hello": 2}

clean_inv = {v: k for k, v in vocab_clean.items()}
clean_bijection = len(clean_inv) == len(vocab_clean)

dirty_inv = {v: k for k, v in vocab_dirty.items()}
dirty_bijection = len(dirty_inv) == len(vocab_dirty)

print(f"clean_inv: {clean_inv} is_bijection: {clean_bijection}")
print(f"dirty_is_bijection: {dirty_bijection}")
```

**Output:**
```text
clean_inv: {0: '<pad>', 1: '<unk>', 2: 'hello', 3: 'world'} is_bijection: True
dirty_is_bijection: False
```

**Explanation:** If two distinct tokens share the same ID, the dict comprehension collapses them into one entry, shrinking `len(inv)` strictly below `len(vocab)`.

**Takeaway:** Time $O(V)$, Space $O(V)$. Always check for collisions when inverting external tokenizers or label maps.

---

### Problem 5: Safe Nested Extraction from LLM API Responses

```python
responses = [
    {"id": "r1", "choices": [{"message": {"tool_calls": [{"function": {"name": "search_docs"}}]}}]},
    {"id": "r2", "choices": [{"message": {"tool_calls": None}}]},
    {"id": "r3", "choices": []},
    {"id": "r4", "error": "rate_limit"},
]


def get_path(obj, path, default=None):
    curr = obj
    for step in path:
        if isinstance(curr, dict) and step in curr:
            curr = curr[step]
        elif isinstance(curr, list) and isinstance(step, int) and 0 <= step < len(curr):
            curr = curr[step]
        else:
            return default
    return curr


path = ("choices", 0, "message", "tool_calls", 0, "function", "name")
result = [(r["id"], get_path(r, path, "none")) for r in responses]
print(result)
```

**Output:**
```text
[('r1', 'search_docs'), ('r2', 'none'), ('r3', 'none'), ('r4', 'none')]
```

**Explanation:** Explicit type and bounds checks cleanly short-circuit on `None`, empty lists, and missing keys without masking unrelated bugs via broad `except`.

**Takeaway:** Time $O(D)$ per record ($D = \text{len}(\text{path})$), Space $O(1)$. Note `isinstance(True, int)` is `True` in Python—add `not isinstance(step, bool)` if keys can be untrusted.

---

### Problem 6: Per-Provider Latency & Error Rate Summary

```python
calls = [
    {"provider": "openai", "status": 200, "ms": 420},
    {"provider": "anthropic", "status": 200, "ms": 380},
    {"provider": "openai", "status": 429, "ms": 95},
    {"provider": "openai", "status": 200, "ms": 500},
    {"provider": "anthropic", "status": 500, "ms": 1200},
    {"provider": "local", "status": 503, "ms": 40},
]

stats: dict[str, dict[str, int]] = {}
for call in calls:
    bucket = stats.setdefault(
        call["provider"], {"count": 0, "errors": 0, "ok_ms": 0, "ok_count": 0}
    )
    bucket["count"] += 1
    if call["status"] >= 400:
        bucket["errors"] += 1
    else:
        bucket["ok_ms"] += call["ms"]
        bucket["ok_count"] += 1

summary = {
    provider: {
        "count": b["count"],
        "errors": b["errors"],
        "error_rate": round(b["errors"] / b["count"], 2),
        "avg_ms": round(b["ok_ms"] / b["ok_count"], 1) if b["ok_count"] else 0.0,
    }
    for provider, b in sorted(stats.items())
}
print(summary)
```

**Output:**
```text
{'anthropic': {'count': 2, 'errors': 1, 'error_rate': 0.5, 'avg_ms': 380.0}, 'local': {'count': 1, 'errors': 1, 'error_rate': 1.0, 'avg_ms': 0.0}, 'openai': {'count': 3, 'errors': 1, 'error_rate': 0.33, 'avg_ms': 460.0}}
```

**Explanation:** Grouping into scalar accumulators avoids keeping raw latency lists in memory, and guarding `b["ok_count"]` prevents division by zero on all-error providers.

**Takeaway:** Time $O(n + P \log P)$, Space $O(P)$ where $P$ is distinct providers.

---

### Problem 7: Shallow API Payload Schema Diff

```python
v1 = {"model": "gpt-mini", "tokens": 128, "stream": False, "latency": 0.42, "deprecated": True}
v2 = {"model": "gpt-mini", "tokens": "128", "stream": 1, "latency": 0.38, "cache_hit": True}

added = sorted(v2.keys() - v1.keys())
removed = sorted(v1.keys() - v2.keys())
type_changed = sorted(k for k in (v1.keys() & v2.keys()) if type(v1[k]) is not type(v2[k]))

print(f"added: {added}")
print(f"removed: {removed}")
print(f"type_changed: {type_changed}")
```

**Output:**
```text
added: ['cache_hit']
removed: ['deprecated']
type_changed: ['stream', 'tokens']
```

**Explanation:** Dict key views natively support `-` and `&` set algebra. Comparing `type(a) is not type(b)` properly distinguishes `bool` (`False`) from `int` (`1`).

**Takeaway:** Time $O(K + C \log C)$, Space $O(K)$. Never rely on `isinstance` alone to distinguish `bool` from `int`.

---

### Problem 8: Flatten Nested Config JSON into Dot-Notation Keys

```python
config = {
    "model": {"name": "resnet50", "pretrained": True},
    "optim": {"lr": 1e-3, "betas": [0.9, 0.999], "scheduler": {"type": "cosine", "warmup": 5}},
    "tags": {},
}


def flatten(mapping: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in mapping.items():
        full_key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict) and v:
            out.update(flatten(v, full_key))
        else:
            out[full_key] = v
    return out


print(flatten(config))
```

**Output:**
```text
{'model.name': 'resnet50', 'model.pretrained': True, 'optim.lr': 0.001, 'optim.betas': [0.9, 0.999], 'optim.scheduler.type': 'cosine', 'optim.scheduler.warmup': 5, 'tags': {}}
```

**Explanation:** Checking `isinstance(v, dict) and v` recurses only into non-empty dicts so empty mappings like `"tags": {}` are preserved rather than silently dropped.

**Takeaway:** Time $O(N)$, Space $O(N)$ where $N$ is total keys/leaves. Recursion depth matches config nesting depth.

---

### Problem 9: Recursive Non-Mutating Deep Merge

```python
import copy

base_cfg = {
    "agent": {"model": "small", "limits": {"max_steps": 5, "timeout": 30}},
    "tools": ["search"],
    "debug": {"verbose": True, "log_path": "out.log"},
}
override_cfg = {
    "agent": {"limits": {"timeout": 60, "retries": 2}},
    "tools": ["search", "calc"],
    "debug": None,
}


def deep_merge(base: dict, override: dict) -> dict:
    result = {}
    for k, b_val in base.items():
        if k in override:
            o_val = override[k]
            if isinstance(b_val, dict) and isinstance(o_val, dict):
                result[k] = deep_merge(b_val, o_val)
            else:
                result[k] = copy.deepcopy(o_val)
        else:
            result[k] = copy.deepcopy(b_val)
    for k, o_val in override.items():
        if k not in base:
            result[k] = copy.deepcopy(o_val)
    return result


merged = deep_merge(base_cfg, override_cfg)
test_copy = copy.deepcopy(merged)
test_copy["tools"].append("code")
base_unchanged = base_cfg["tools"] == ["search"] and base_cfg["agent"]["limits"]["timeout"] == 30
print(f"merged: {merged}")
print(f"base_unchanged: {base_unchanged}")
```

**Output:**
```text
merged: {'agent': {'model': 'small', 'limits': {'max_steps': 5, 'timeout': 60, 'retries': 2}}, 'tools': ['search', 'calc'], 'debug': None}
base_unchanged: True
```

**Explanation:** Recursing only when *both* values are dicts lets overrides replace dicts with `None` or scalars cleanly, while `copy.deepcopy` isolates lists and nested subtrees from the inputs.

**Takeaway:** Time $O(N)$, Space $O(N)$. Unlike `dict | dict`, recursive merging preserves sibling nested keys such as `max_steps` and `model`.

---

### Problem 10: Unflatten Dot-Keys with Conflict Detection

```python
valid_flat = {
    "model.name": "llama",
    "model.params.temp": 0.2,
    "model.params.top_p": 0.9,
    "seed": 7,
}
conflict_flat = {
    "model": "llama",
    "model.temp": 0.2,
}


def unflatten(flat: dict) -> dict:
    root: dict = {}
    for full_key, value in flat.items():
        parts = full_key.split(".")
        curr = root
        for part in parts[:-1]:
            if part not in curr:
                curr[part] = {}
            elif not isinstance(curr[part], dict):
                raise ValueError(f"Key conflict at '{full_key}'")
            curr = curr[part]
        leaf = parts[-1]
        if leaf in curr and isinstance(curr[leaf], dict):
            raise ValueError(f"Key conflict at '{full_key}'")
        curr[leaf] = value
    return root


print(f"valid: {unflatten(valid_flat)}")
try:
    unflatten(conflict_flat)
except ValueError as exc:
    print(f"conflict_error: ValueError: {exc}")
```

**Output:**
```text
valid: {'model': {'name': 'llama', 'params': {'temp': 0.2, 'top_p': 0.9}}, 'seed': 7}
conflict_error: ValueError: Key conflict at 'model.temp'
```

**Explanation:** Checking intermediate nodes are dicts catches scalar-then-dict conflicts, and checking the leaf isn't already a dict catches dict-then-scalar conflicts regardless of key order.

**Takeaway:** Time $O(\sum \text{depth}(k))$, Space $O(N)$. Always validate tree invariants when deserializing flat key-value pairs into nested configs.
