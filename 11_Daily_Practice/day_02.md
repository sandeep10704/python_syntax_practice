# Day 02 — Dictionaries, Sets & Nested JSON/API Records

Focus: configuration merging, vocabulary checks, deduplication, safe nested access, schema diffing, and recursive tree transforms.

> **Rules for Active Recall**
> - Attempt all **10 problems** before opening the solutions.
> - Write each answer in a scratch file or REPL using the **Input** block as-is.
> - Target **Python 3.11+** standard library only (avoid Python 3.12+ features).
> - Distribution: **4 Easy · 4 Medium · 2 Advanced**

**Related Notes:** [Dictionaries](../01_Python_Collections/dictionaries.md) · [Sets](../01_Python_Collections/sets.md) · [Dictionary Patterns](../08_Practical_Coding_Patterns/dictionary_patterns.md) · [API & JSON Processing](../08_Practical_Coding_Patterns/api_and_json_processing.md)

---

### Problem 1: Layer Model Hyperparameter Configs
**Difficulty:** Easy | **Topic:** Dict Merge Operator (`|`)

#### Problem Statement
Combine three flat hyperparameter dicts with precedence `defaults < profile < cli_override`. Return the merged dictionary without mutating any of the input dicts.

#### Input
```python
defaults = {"lr": 1e-3, "batch_size": 32, "epochs": 10, "fp16": False}
profile = {"lr": 3e-4, "fp16": True}
cli_override = {"epochs": 3, "seed": 42}
```

#### Expected Output
```text
merged: {'lr': 0.0003, 'batch_size': 32, 'epochs': 3, 'fp16': True, 'seed': 42}
defaults_intact: {'lr': 0.001, 'batch_size': 32, 'epochs': 10, 'fp16': False}
```

#### Constraints
- Use the Python 3.9+ dict union operator `|`.
- Do not mutate `defaults`, `profile`, or `cli_override`.
- $O(K)$ time and space where $K$ is total keys across the dicts.

<details><summary>Hint</summary>
Chain the union operator: <code>defaults | profile | cli_override</code>. Right-hand values win on key collisions.
</details>

---

### Problem 2: Vocabulary Drift & Coverage Check
**Difficulty:** Easy | **Topic:** Set Operations

#### Problem Statement
Compare the training vocabulary and evaluation vocabulary of a tokenizer. Compute: (a) sorted shared tokens, (b) sorted out-of-vocabulary (OOV) tokens appearing only in eval, and (c) eval token coverage ratio rounded to 2 decimal places (`|shared| / |eval|`).

#### Input
```python
train_tokens = ["model", "layer", "loss", "grad", "adam", "token", "model"]
eval_tokens = ["model", "token", "lora", "loss", "quant"]
```

#### Expected Output
```text
shared: ['loss', 'model', 'token']
oov: ['lora', 'quant']
coverage: 0.6
```

#### Constraints
- Use set intersection (`&`) and set difference (`-`).
- Return deterministic sorted lists for `shared` and `oov`.
- $O(|T| + |E|)$ set construction (plus sorting output).

<details><summary>Hint</summary>
Convert both lists to sets first: <code>train_set = set(train_tokens)</code>, <code>eval_set = set(eval_tokens)</code>. Guard division by zero if <code>eval_set</code> could be empty.
</details>

---

### Problem 3: Order-Preserving RAG Chunk Deduplication
**Difficulty:** Easy | **Topic:** `dict.fromkeys` / Set Seen Pattern

#### Problem Statement
Hybrid retrieval (BM25 + dense search) returned duplicate chunk IDs. Deduplicate `chunk_ids` while keeping the **first** occurrence (highest original rank). Also report how many duplicates were removed.

#### Input
```python
chunk_ids = ["c12", "c05", "c12", "c08", "c05", "c19", "c08", "c01"]
```

#### Expected Output
```text
unique: ['c12', 'c05', 'c08', 'c19', 'c01']
removed: 3
```

#### Constraints
- Do not use `list(set(chunk_ids))` because it destroys rank order.
- $O(n)$ time and $O(n)$ space.

<details><summary>Hint</summary>
<code>list(dict.fromkeys(chunk_ids))</code> leverages dict insertion-order preservation (guaranteed since Python 3.7) in a single C-speed pass.
</details>

---

### Problem 4: Invert Token-to-ID Vocabulary & Check Bijection
**Difficulty:** Easy | **Topic:** Dict Comprehension

#### Problem Statement
Given a `token_to_id` mapping, build its inverse `id_to_token` dict using a dictionary comprehension and verify whether the mapping is a bijection (no two tokens share the same ID).

#### Input
```python
vocab_clean = {"<pad>": 0, "<unk>": 1, "hello": 2, "world": 3}
vocab_dirty = {"<pad>": 0, "<unk>": 1, "hi": 2, "hello": 2}
```

#### Expected Output
```text
clean_inv: {0: '<pad>', 1: '<unk>', 2: 'hello', 3: 'world'} is_bijection: True
dirty_is_bijection: False
```

#### Constraints
- Do not overwrite colliding keys silently without detecting them.
- Build the inverse with a dict comprehension.
- $O(V)$ time and space.

<details><summary>Hint</summary>
A mapping is bijective (one-to-one onto its values) iff <code>len(set(d.values())) == len(d)</code>—equivalently <code>len(inv) == len(d)</code> after inverting.
</details>

---

### Problem 5: Safe Nested Extraction from LLM API Responses
**Difficulty:** Medium | **Topic:** Nested JSON Safe Traversal

#### Problem Statement
LLM providers sometimes omit optional fields or return `null` (`None`) mid-path. Write a helper `get_path(obj, path, default=None)` that safely traverses dicts (by key) and lists (by integer index) along a sequence of keys/indices, returning `default` if any step is missing, out of range, or encounters a non-container. Use it to extract the first tool-call name from each response.

#### Input
```python
responses = [
    {"id": "r1", "choices": [{"message": {"tool_calls": [{"function": {"name": "search_docs"}}]}}]},
    {"id": "r2", "choices": [{"message": {"tool_calls": None}}]},
    {"id": "r3", "choices": []},
    {"id": "r4", "error": "rate_limit"},
]
```

#### Expected Output
```text
[('r1', 'search_docs'), ('r2', 'none'), ('r3', 'none'), ('r4', 'none')]
```

#### Constraints
- Must NOT use bare `except Exception`. Check types/bounds explicitly (`isinstance(..., dict)`, `isinstance(..., list)`).
- Return `"none"` as the default when extracting.
- $O(D)$ per lookup where $D$ is path length.

<details><summary>Hint</summary>
Loop over each step in <code>path</code>. If <code>isinstance(curr, dict) and step in curr</code>, descend with <code>curr[step]</code>; elif <code>isinstance(curr, list) and isinstance(step, int) and 0 &lt;= step &lt; len(curr)</code>, index into it; otherwise return <code>default</code>.
</details>

---

### Problem 6: Per-Provider Latency & Error Rate Summary
**Difficulty:** Medium | **Topic:** Dictionary Grouping & Aggregation

#### Problem Statement
Aggregate LLM gateway call logs into a summary dict keyed by provider (sorted alphabetically). For each provider compute: `count`, `errors` (status >= 400), `error_rate` (rounded to 2 decimals), and `avg_ms` over **successful calls only** (rounded to 1 decimal, or `0.0` if no successes).

#### Input
```python
calls = [
    {"provider": "openai", "status": 200, "ms": 420},
    {"provider": "anthropic", "status": 200, "ms": 380},
    {"provider": "openai", "status": 429, "ms": 95},
    {"provider": "openai", "status": 200, "ms": 500},
    {"provider": "anthropic", "status": 500, "ms": 1200},
    {"provider": "local", "status": 503, "ms": 40},
]
```

#### Expected Output
```text
{'anthropic': {'count': 2, 'errors': 1, 'error_rate': 0.5, 'avg_ms': 380.0}, 'local': {'count': 1, 'errors': 1, 'error_rate': 1.0, 'avg_ms': 0.0}, 'openai': {'count': 3, 'errors': 1, 'error_rate': 0.33, 'avg_ms': 460.0}}
```

#### Constraints
- Single pass grouping using plain `dict` (no `pandas`, no `defaultdict` required).
- Handle providers with zero successful calls cleanly without `ZeroDivisionError`.
- Output outer keys sorted alphabetically.

<details><summary>Hint</summary>
Track accumulators per provider using <code>buckets.setdefault(p, {"count": 0, "errors": 0, "ok_ms": 0, "ok_count": 0})</code>, then build the final summary dict iterating over <code>sorted(buckets)</code>.
</details>

---

### Problem 7: Shallow API Payload Schema Diff
**Difficulty:** Medium | **Topic:** Set + Dict Comparison

#### Problem Statement
Compare two versions of a model-serving JSON response schema represented as flat dicts (`field -> sample_value`). Report sorted lists of `added` keys, `removed` keys, and `type_changed` keys (where the exact `type()` differs, treating `bool` and `int` as **distinct** types).

#### Input
```python
v1 = {"model": "gpt-mini", "tokens": 128, "stream": False, "latency": 0.42, "deprecated": True}
v2 = {"model": "gpt-mini", "tokens": "128", "stream": 1, "latency": 0.38, "cache_hit": True}
```

#### Expected Output
```text
added: ['cache_hit']
removed: ['deprecated']
type_changed: ['stream', 'tokens']
```

#### Constraints
- Remember in Python `isinstance(True, int)` is `True` — compare `type(v1[k]) is not type(v2[k])`.
- Use dict key-view set operations (`v2.keys() - v1.keys()`, `v1.keys() & v2.keys()`).
- $O(K)$ plus sorting of changed keys.

<details><summary>Hint</summary>
Dict views <code>d.keys()</code> support set operators directly without converting to a <code>set</code> first: <code>added = sorted(v2.keys() - v1.keys())</code>, <code>removed = sorted(v1.keys() - v2.keys())</code>.
</details>

---

### Problem 8: Flatten Nested Config JSON into Dot-Notation Keys
**Difficulty:** Medium | **Topic:** Recursion & Dict Transform

#### Problem Statement
Before logging an experiment config to a flat tracker table, recursively flatten nested dictionaries using `"."` as a separator. Non-dict values (including lists and empty dicts `{}`) should be kept as leaf values without further expansion.

#### Input
```python
config = {
    "model": {"name": "resnet50", "pretrained": True},
    "optim": {"lr": 1e-3, "betas": [0.9, 0.999], "scheduler": {"type": "cosine", "warmup": 5}},
    "tags": {},
}
```

#### Expected Output
```text
{'model.name': 'resnet50', 'model.pretrained': True, 'optim.lr': 0.001, 'optim.betas': [0.9, 0.999], 'optim.scheduler.type': 'cosine', 'optim.scheduler.warmup': 5, 'tags': {}}
```

#### Constraints
- Treat non-empty dicts as nested nodes; treat empty dicts `{}` and lists as leaves.
- Do not mutate `config`.
- Pure recursion with no global mutable state.

<details><summary>Hint</summary>
Write <code>flatten(d, prefix="")</code>: for each <code>k, v</code>, compute <code>full_key = f"{prefix}.{k}" if prefix else k</code>. Recurse only when <code>isinstance(v, dict) and v</code>.
</details>

---

### Problem 9: Recursive Non-Mutating Deep Merge
**Difficulty:** Advanced | **Topic:** Recursive Tree Merge

#### Problem Statement
Write `deep_merge(base, override)` for nested agent configuration trees:
- If both `base[k]` and `override[k]` are `dict` instances, merge them recursively.
- Otherwise, `override[k]` replaces `base[k]` (even if one is a dict and the other is a scalar/list/`None`).
- **Neither** `base` nor `override` (nor any nested dict inside them) may be mutated, and mutating the returned dict must not mutate inputs.

#### Input
```python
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
```

#### Expected Output
```text
merged: {'agent': {'model': 'small', 'limits': {'max_steps': 5, 'timeout': 60, 'retries': 2}}, 'tools': ['search', 'calc'], 'debug': None}
base_unchanged: True
```

#### Constraints
- Use `copy.deepcopy` for leaf/unmerged branches so nested containers are isolated from input dicts.
- Never mutate `base_cfg` or `override_cfg`.
- $O(N)$ time and space in total nodes.

<details><summary>Hint</summary>
Iterate over <code>base.keys() | override.keys()</code> (or copy <code>base</code> keys first). When a key exists in both and both values satisfy <code>isinstance(..., dict)</code>, assign <code>deep_merge(b_val, o_val)</code>; else assign <code>copy.deepcopy(...)</code>.
</details>

---

### Problem 10: Unflatten Dot-Keys with Conflict Detection
**Difficulty:** Advanced | **Topic:** Nested Reconstruction & Validation

#### Problem Statement
Reconstruct a nested dictionary from flat dot-notation keys. If two keys conflict (e.g., `"a"` is set to a scalar `1` and `"a.b"` tries to treat `"a"` as a dict, or vice versa), raise a `ValueError` with a clear message mentioning the conflicting key.

#### Input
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
```

#### Expected Output
```text
valid: {'model': {'name': 'llama', 'params': {'temp': 0.2, 'top_p': 0.9}}, 'seed': 7}
conflict_error: ValueError: Key conflict at 'model.temp'
```

#### Constraints
- Validate both directions of conflict (scalar-then-dict AND dict-then-scalar).
- Raise `ValueError` with `Key conflict at '<key>'`.
- Pure stdlib, no mutation of inputs.

<details><summary>Hint</summary>
Walk <code>parts = full_key.split(".")</code>. For intermediate parts, use <code>curr.setdefault(part, {})</code> and verify the existing value is a <code>dict</code>. At the final part, verify the key isn't already holding a <code>dict</code>.
</details>

---

[Check Solutions](./solutions/day_02_solutions.md)
