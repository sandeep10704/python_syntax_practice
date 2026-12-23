# Day 01 Solutions — Lists, Tuples, Slicing & Comprehensions

Reference solutions for [Day 01](../day_01.md). All snippets are pure Python 3.11+ standard library (also verified on Python 3.10).

---

### Problem 1: Deterministic Train / Val / Test Split

```python
sample_ids = [f"img_{i:02d}" for i in range(1, 21)]
train_ratio = 0.70
val_ratio = 0.15

train_end = int(len(sample_ids) * train_ratio)
val_end = train_end + int(len(sample_ids) * val_ratio)

train = sample_ids[:train_end]
val = sample_ids[train_end:val_end]
test = sample_ids[val_end:]

print(f"train: {len(train)} {train}")
print(f"val: {len(val)} {val}")
print(f"test: {len(test)} {test}")
```

**Output:**
```text
train: 14 ['img_01', 'img_02', 'img_03', 'img_04', 'img_05', 'img_06', 'img_07', 'img_08', 'img_09', 'img_10', 'img_11', 'img_12', 'img_13', 'img_14']
val: 3 ['img_15', 'img_16', 'img_17']
test: 3 ['img_18', 'img_19', 'img_20']
```

**Explanation:** Computing `val_end` relative to `train_end` and leaving the final slice open (`[val_end:]`) guarantees every element appears in exactly one split without rounding gaps.

**Takeaway:** Time $O(n)$, Space $O(n)$. List slicing returns shallow copies and never mutates the source list.

---

### Problem 2: Filter & Normalize Prompt Queries

```python
raw_prompts = [
    "  Explain   Attention  ",
    "",
    "Hi",
    "What is LoRA fine-tuning?",
    "   ",
    "  RAG vs Fine-Tuning  ",
    "Thanks!",
]
min_words = 2

cleaned = [
    " ".join(words).lower()
    for p in raw_prompts
    if len(words := p.split()) >= min_words
]
print(cleaned)
```

**Output:**
```text
['explain attention', 'what is lora fine-tuning?', 'rag vs fine-tuning']
```

**Explanation:** `p.split()` strips whitespace and splits on arbitrary whitespace runs in one pass; binding it via `:=` lets the condition check word count and the output expression join the same tokens.

**Takeaway:** Time $O(L)$, Space $O(L)$ where $L$ is total characters. Walrus operator `:=` prevents redundant `.split()` calls.

---

### Problem 3: Parse Bounding-Box Records with Starred Unpacking

```python
detections = [
    ("person", 10, 20, 50, 100, 0.96, "track_7"),
    ("car", 100, 40, 220, 130, 0.88),
    ("dog", 5, 5, 25, 35),
]

summary = [
    (label, (x2 - x1) * (y2 - y1), len(meta))
    for label, x1, y1, x2, y2, *meta in detections
]
print(summary)
```

**Output:**
```text
[('person', 3200, 2), ('car', 10800, 1), ('dog', 600, 0)]
```

**Explanation:** Starred unpacking directly names the fixed bounding-box coordinates and gathers all trailing optional metadata into a `list` (`meta`).

**Takeaway:** Time $O(n)$, Space $O(n)$. Prefer named unpacking over positional indexing for self-documenting tuple transforms.

---

### Problem 4: Reverse & Subsample Sensor Readings

```python
temps_c = [21.0, 21.5, 22.1, 22.8, 23.4, 24.0, 24.7, 25.2]

latest_3_desc = temps_c[-1:-4:-1]
odd_indexed = temps_c[1::2]

print(f"latest_3_desc: {latest_3_desc}")
print(f"odd_indexed: {odd_indexed}")
```

**Output:**
```text
latest_3_desc: [25.2, 24.7, 24.0]
odd_indexed: [21.5, 22.8, 24.0, 25.2]
```

**Explanation:** Negative step slices move right-to-left (`stop` is exclusive, so `-4` stops right before index `-4` to yield 3 items). `temps_c[1::2]` starts at index `1` with stride `2`.

**Takeaway:** Time $O(k)$, Space $O(k)$ where $k$ is slice length. Alternatively `temps_c[-3:][::-1]` is often easier to read when `k` is a variable.

---

### Problem 5: Flatten Multi-Turn Chat Batches

```python
conversations = [
    (
        "c1",
        [
            ("system", "You are concise."),
            ("user", "Define softmax."),
            ("assistant", "It maps logits to probabilities."),
        ],
    ),
    (
        "c2",
        [
            ("user", "What is recall?"),
            ("assistant", "TP divided by TP plus FN."),
            ("user", "Give a short tip."),
        ],
    ),
]
allowed_roles = ("user", "assistant")

flat_turns = [
    (conv_id, role, content)
    for conv_id, turns in conversations
    for role, content in turns
    if role in allowed_roles
]
print(flat_turns)
```

**Output:**
```text
[('c1', 'user', 'Define softmax.'), ('c1', 'assistant', 'It maps logits to probabilities.'), ('c2', 'user', 'What is recall?'), ('c2', 'assistant', 'TP divided by TP plus FN.'), ('c2', 'user', 'Give a short tip.')]
```

**Explanation:** Comprehension clauses execute left-to-right in the exact same nesting order as imperative `for` loops, filtering each turn inline.

**Takeaway:** Time $O(M)$, Space $O(M)$ where $M$ is total messages. For large `allowed_roles`, store it as a `set` for $O(1)$ membership tests.

---

### Problem 6: Transpose Columnar Metrics & Compute Epoch Means

```python
metric_names = ("accuracy", "f1", "auc")
metric_columns = [
    [0.72, 0.78, 0.81, 0.84],
    [0.68, 0.75, 0.79, 0.83],
    [0.80, 0.85, 0.88, 0.91],
]

epoch_rows = list(zip(*metric_columns))
metric_means = [
    (name, round(sum(vals) / len(vals), 3))
    for name, vals in zip(metric_names, metric_columns)
]

print(f"epoch_rows: {epoch_rows}")
print(f"metric_means: {metric_means}")
```

**Output:**
```text
epoch_rows: [(0.72, 0.68, 0.8), (0.78, 0.75, 0.85), (0.81, 0.79, 0.88), (0.84, 0.83, 0.91)]
metric_means: [('accuracy', 0.787), ('f1', 0.763), ('auc', 0.86)]
```

**Explanation:** `zip(*metric_columns)` unpacks columns as positional arguments to `zip`, pairing elements across epochs into row tuples.

**Takeaway:** Time $O(R \cdot C)$, Space $O(R \cdot C)$. Note Python's `round()` uses round-half-to-even (binary float representation makes `(0.72+0.78+0.81+0.84)/4` round to `0.787`).

---

### Problem 7: Build Autoregressive `(input_window, target)` Pairs

```python
token_ids = [101, 2054, 2003, 1037, 6251, 1029, 102]
ctx_len = 3

pairs = [
    (tuple(token_ids[i : i + ctx_len]), token_ids[i + ctx_len])
    for i in range(max(0, len(token_ids) - ctx_len))
]
print(pairs)
```

**Output:**
```text
[((101, 2054, 2003), 1037), ((2054, 2003, 1037), 6251), ((2003, 1037, 6251), 1029), ((1037, 6251, 1029), 102)]
```

**Explanation:** Stopping at `len(token_ids) - ctx_len` ensures `i + ctx_len` stays in bounds; converting the slice to a `tuple` keeps each training window hashable and immutable.

**Takeaway:** Time $O(n \cdot \text{ctx\_len})$, Space $O(n \cdot \text{ctx\_len})$. `max(0, ...)` prevents negative `range` issues (though `range(negative)` is already empty).

---

### Problem 8: Pad & Reshape Token IDs into Equal Micro-Batches

```python
stream = [11, 24, 37, 42, 58, 63, 79, 81, 95, 104]
batch_size = 4
pad_id = 0

batches = []
masks = []
for start in range(0, len(stream), batch_size):
    chunk = stream[start : start + batch_size]
    pad_len = batch_size - len(chunk)
    batches.append(chunk + [pad_id] * pad_len)
    masks.append([1] * len(chunk) + [0] * pad_len)

print(f"batches: {batches}")
print(f"masks: {masks}")
```

**Output:**
```text
batches: [[11, 24, 37, 42], [58, 63, 79, 81], [95, 104, 0, 0]]
masks: [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 0]]
```

**Explanation:** Stepping `range` by `batch_size` naturally stops at the exact end of `stream` without creating an empty trailing batch, and `pad_len` is `0` for every full chunk.

**Takeaway:** Time $O(n)$, Space $O(n)$. Creating new lists via `chunk + [pad_id] * pad_len` avoids mutating `stream` or aliasing rows.

---

### Problem 9: Rotate a 2D Feature Patch 90° Clockwise

```python
patch = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
]

rotated = [list(col) for col in zip(*patch[::-1])]
print(rotated)
```

**Output:**
```text
[[9, 5, 1], [10, 6, 2], [11, 7, 3], [12, 8, 4]]
```

**Explanation:** Reversing rows puts the bottom row first; transposing via `zip(*...)` then maps bottom-to-top columns into left-to-right rows—an exact 90° clockwise rotation for any $R \times C$ matrix.

**Takeaway:** Time $O(R \cdot C)$, Space $O(R \cdot C)$. For 90° counter-clockwise, reverse each row after transposing or transpose first and reverse the result: `[list(col) for col in zip(*patch)][::-1]`.

---

### Problem 10: Stratified Round-Robin Mini-Batch Builder

```python
labels = ["pos", "pos", "pos", "neg", "neu", "pos", "neg", "neg"]

buckets: dict[str, list[tuple[int, str]]] = {}
for idx, label in enumerate(labels):
    buckets.setdefault(label, []).append((idx, label))

max_len = max((len(b) for b in buckets.values()), default=0)
interleaved = [
    bucket[pos]
    for pos in range(max_len)
    for bucket in buckets.values()
    if pos < len(bucket)
]
print(interleaved)
```

**Output:**
```text
[(0, 'pos'), (3, 'neg'), (4, 'neu'), (1, 'pos'), (6, 'neg'), (2, 'pos'), (7, 'neg'), (5, 'pos')]
```

**Explanation:** Grouping into a dict preserves first-seen label order and arrival order within each class. Iterating column-by-column (`pos`) across buckets skips exhausted classes automatically without padding.

**Takeaway:** Time $O(n)$, Space $O(n)$ (actually $O(C \cdot \max_c |B_c|)$ iterations, which can be larger than $n$ if classes are heavily imbalanced—for extreme skew, use a `deque` of bucket iterators).
