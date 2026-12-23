# Day 01 — Lists, Tuples, Slicing & Comprehensions

Focus: dataset splits, batching, label transforms, unpacking, and matrix manipulation using pure Python sequences and comprehensions.

> **Rules for Active Recall**
> - Attempt all **10 problems** before opening the solutions.
> - Write each answer in a scratch file or REPL using the **Input** block as-is.
> - Target **Python 3.11+** standard library only (avoid Python 3.12+ features such as `itertools.batched` or PEP 695 type syntax).
> - Distribution: **4 Easy · 4 Medium · 2 Advanced**

**Related Notes:** [Lists](../01_Python_Collections/lists.md) · [Tuples](../01_Python_Collections/tuples.md) · [Operators & Comprehensions](../00_Python_Refresher/operators_and_comprehensions.md) · [Array & Matrix Patterns](../08_Practical_Coding_Patterns/array_and_matrix_patterns.md)

---

### Problem 1: Deterministic Train / Val / Test Split
**Difficulty:** Easy | **Topic:** List Slicing

#### Problem Statement
You are preparing an ordered list of image sample IDs for a quick smoke-test training run. Split `sample_ids` contiguously into `train` (first 70%), `val` (next 15%), and `test` (remaining samples) without mutating the original list. Use integer truncation (`int(n * ratio)`) for split boundaries.

#### Input
```python
sample_ids = [f"img_{i:02d}" for i in range(1, 21)]
train_ratio = 0.70
val_ratio = 0.15
```

#### Expected Output
```text
train: 14 ['img_01', 'img_02', 'img_03', 'img_04', 'img_05', 'img_06', 'img_07', 'img_08', 'img_09', 'img_10', 'img_11', 'img_12', 'img_13', 'img_14']
val: 3 ['img_15', 'img_16', 'img_17']
test: 3 ['img_18', 'img_19', 'img_20']
```

#### Constraints
- Do not mutate `sample_ids`.
- `train + val + test == sample_ids` must hold for any input length.
- $O(n)$ time and $O(n)$ space using slicing only (no third-party libraries).

<details><summary>Hint</summary>
Compute two cut indices: <code>train_end = int(len(sample_ids) * train_ratio)</code> and <code>val_end = train_end + int(len(sample_ids) * val_ratio)</code>, then slice <code>[:train_end]</code>, <code>[train_end:val_end]</code>, and <code>[val_end:]</code>.
</details>

---

### Problem 2: Filter & Normalize Prompt Queries
**Difficulty:** Easy | **Topic:** List Comprehension

#### Problem Statement
Before batch-embedding user queries, clean a raw list of prompts: strip surrounding whitespace, lowercase the text, drop empty strings and prompts with fewer than `min_words` whitespace-separated words, and preserve original order.

#### Input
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
```

#### Expected Output
```text
['explain attention', 'what is lora fine-tuning?', 'rag vs fine-tuning']
```

#### Constraints
- Collapse internal runs of whitespace to a single space.
- Solve using a single list comprehension (or one expression with walrus operator `:=`).
- Do not mutate `raw_prompts`. $O(L)$ time where $L$ is total characters.

<details><summary>Hint</summary>
<code>" ".join(p.split()).lower()</code> strips ends and collapses internal spaces in one step. Pair it with <code>:=</code> inside a list comprehension to avoid computing it twice.
</details>

---

### Problem 3: Parse Bounding-Box Records with Starred Unpacking
**Difficulty:** Easy | **Topic:** Tuple Unpacking

#### Problem Statement
An object detector emits variable-length tuples `(class_label, x1, y1, x2, y2, *optional_meta)` where `optional_meta` may contain confidence scores, tracker IDs, or tags. Compute `(label, area, meta_count)` for each detection where `area = (x2 - x1) * (y2 - y1)`.

#### Input
```python
detections = [
    ("person", 10, 20, 50, 100, 0.96, "track_7"),
    ("car", 100, 40, 220, 130, 0.88),
    ("dog", 5, 5, 25, 35),
]
```

#### Expected Output
```text
[('person', 3200, 2), ('car', 10800, 1), ('dog', 600, 0)]
```

#### Constraints
- Use starred tuple unpacking (`*meta`) inside a loop or comprehension.
- Do not index elements by magic integer positions like `d[1]`, `d[2]`.
- $O(n)$ time and $O(n)$ space.

<details><summary>Hint</summary>
Write <code>for label, x1, y1, x2, y2, *meta in detections</code>. Note that <code>*meta</code> always binds to a <code>list</code> (even when empty).
</details>

---

### Problem 4: Reverse & Subsample Sensor Readings
**Difficulty:** Easy | **Topic:** Slicing with Stride

#### Problem Statement
An edge telemetry buffer stores temperature readings from oldest to newest. Produce: (a) the **3 most recent** readings in newest-first order, and (b) every **2nd** reading starting from index `1` in oldest-to-newest order.

#### Input
```python
temps_c = [21.0, 21.5, 22.1, 22.8, 23.4, 24.0, 24.7, 25.2]
```

#### Expected Output
```text
latest_3_desc: [25.2, 24.7, 24.0]
odd_indexed: [21.5, 22.8, 24.0, 25.2]
```

#### Constraints
- Use slice notation only (no loops, no `reversed()`, no `.reverse()`).
- Do not mutate `temps_c`.
- $O(k)$ time and space for the slice outputs.

<details><summary>Hint</summary>
For the last 3 elements reversed, be careful with stop indices when using step <code>-1</code>: <code>temps_c[-1:-4:-1]</code> (or slice the tail <code>temps_c[-3:]</code> and reverse it with <code>[::-1]</code>).
</details>

---

### Problem 5: Flatten Multi-Turn Chat Batches
**Difficulty:** Medium | **Topic:** Nested Comprehension

#### Problem Statement
An SFT dataset groups messages by conversation. Flatten `conversations` into a list of `(conv_id, role, content)` tuples, keeping only `"user"` and `"assistant"` messages (dropping `"system"` messages) and preserving conversation and turn order.

#### Input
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
```

#### Expected Output
```text
[('c1', 'user', 'Define softmax.'), ('c1', 'assistant', 'It maps logits to probabilities.'), ('c2', 'user', 'What is recall?'), ('c2', 'assistant', 'TP divided by TP plus FN.'), ('c2', 'user', 'Give a short tip.')]
```

#### Constraints
- Solve with a **single nested list comprehension**.
- Do not mutate `conversations`.
- $O(M)$ time and space where $M$ is total number of messages.

<details><summary>Hint</summary>
In nested comprehensions, clauses read left-to-right just like nested <code>for</code> loops: outer <code>for conv_id, turns in conversations</code>, inner <code>for role, text in turns if role in allowed_roles</code>.
</details>

---

### Problem 6: Transpose Columnar Metrics & Compute Epoch Means
**Difficulty:** Medium | **Topic:** `zip` & Matrix Transposition

#### Problem Statement
An evaluation logger records validation metrics per column (one list per metric across 4 epochs). Convert these columns into a list of per-epoch tuples, and compute each metric's mean rounded to 3 decimal places.

#### Input
```python
metric_names = ("accuracy", "f1", "auc")
metric_columns = [
    [0.72, 0.78, 0.81, 0.84],
    [0.68, 0.75, 0.79, 0.83],
    [0.80, 0.85, 0.88, 0.91],
]
```

#### Expected Output
```text
epoch_rows: [(0.72, 0.68, 0.8), (0.78, 0.75, 0.85), (0.81, 0.79, 0.88), (0.84, 0.83, 0.91)]
metric_means: [('accuracy', 0.787), ('f1', 0.763), ('auc', 0.86)]
```

#### Constraints
- Use `zip(*...)` for transposing (no manual index loops).
- Use `zip(metric_names, metric_columns)` with `round(..., 3)` (Python banker's rounding applies).
- Do not mutate inputs. $O(R \cdot C)$ time.

<details><summary>Hint</summary>
<code>list(zip(*metric_columns))</code> transposes columns into row tuples. For means, iterate over <code>zip(metric_names, metric_columns)</code> and compute <code>round(sum(vals) / len(vals), 3)</code>.
</details>

---

### Problem 7: Build Autoregressive `(input_window, target)` Pairs
**Difficulty:** Medium | **Topic:** Sliding Window Slicing

#### Problem Statement
Given a sequence of token IDs and a context window size `ctx_len`, construct all training pairs `(window, next_token)` where `window` is a **tuple** of length `ctx_len` and `next_token` is the immediately following token ID.

#### Input
```python
token_ids = [101, 2054, 2003, 1037, 6251, 1029, 102]
ctx_len = 3
```

#### Expected Output
```text
[((101, 2054, 2003), 1037), ((2054, 2003, 1037), 6251), ((2003, 1037, 6251), 1029), ((1037, 6251, 1029), 102)]
```

#### Constraints
- Each `window` must be an immutable `tuple`.
- Return an empty list if `len(token_ids) <= ctx_len`.
- $O(n \cdot \text{ctx\_len})$ time and space. Pure Python stdlib.

<details><summary>Hint</summary>
Loop <code>i</code> over <code>range(len(token_ids) - ctx_len)</code> and pair <code>tuple(token_ids[i : i + ctx_len])</code> with <code>token_ids[i + ctx_len]</code>.
</details>

---

### Problem 8: Pad & Reshape Token IDs into Equal Micro-Batches
**Difficulty:** Medium | **Topic:** List Padding & Chunking

#### Problem Statement
Pack a flat stream of token IDs into fixed-size micro-batches of length `batch_size`. If the final batch is shorter than `batch_size`, right-pad it with `pad_id` (default `0`). Return both the padded batches and the matching binary attention mask (`1` for real tokens, `0` for padding).

#### Input
```python
stream = [11, 24, 37, 42, 58, 63, 79, 81, 95, 104]
batch_size = 4
pad_id = 0
```

#### Expected Output
```text
batches: [[11, 24, 37, 42], [58, 63, 79, 81], [95, 104, 0, 0]]
masks: [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 0]]
```

#### Constraints
- Do not mutate `stream`.
- Must also handle the case where `len(stream)` is already an exact multiple of `batch_size` (no extra all-pad batch).
- Do not use `itertools.batched` (Python 3.12+ only). $O(n)$ time and space.

<details><summary>Hint</summary>
Slice chunks with <code>range(0, len(stream), batch_size)</code>. For each chunk of length <code>k = len(chunk)</code>, compute <code>pad_len = batch_size - k</code> and build <code>chunk + [pad_id] * pad_len</code> and <code>[1] * k + [0] * pad_len</code>.
</details>

---

### Problem 9: Rotate a 2D Feature Patch 90° Clockwise
**Difficulty:** Advanced | **Topic:** Matrix Transformation

#### Problem Statement
As part of a deterministic image-augmentation pipeline, rotate a rectangular 2D feature patch (list of lists) **90° clockwise** without mutating the original matrix. Return a new list of lists.

#### Input
```python
patch = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
]
```

#### Expected Output
```text
[[9, 5, 1], [10, 6, 2], [11, 7, 3], [12, 8, 4]]
```

#### Constraints
- Must work for non-square ($R \times C$) matrices, producing a $C \times R$ result.
- Must not mutate `patch`, and no row lists may share references.
- Single expression using `zip` and slicing. $O(R \cdot C)$ time and space.

<details><summary>Hint</summary>
Rotating 90° clockwise is equivalent to reversing the row order first (<code>patch[::-1]</code>) and then transposing with <code>zip(*...)</code>. Convert each column tuple to a <code>list</code>.
</details>

---

### Problem 10: Stratified Round-Robin Mini-Batch Builder
**Difficulty:** Advanced | **Topic:** Multi-Sequence Interleaving & Indexing

#### Problem Statement
You have labeled examples grouped in order by arrival time, and you want balanced mini-batches where classes alternate round-robin (`pos`, `neg`, `neu`, `pos`, `neg`, `neu`, ...). First bucket indices by label in the order labels first appear, then interleave items across buckets round-robin until all buckets are exhausted (skipping exhausted buckets), and return the interleaved `(index, label)` sequence.

#### Input
```python
labels = ["pos", "pos", "pos", "neg", "neu", "pos", "neg", "neg"]
```

#### Expected Output
```text
[(0, 'pos'), (3, 'neg'), (4, 'neu'), (1, 'pos'), (6, 'neg'), (2, 'pos'), (7, 'neg'), (5, 'pos')]
```

#### Constraints
- Preserve relative order within each class bucket.
- Handle unequal class sizes cleanly without padding or dropping any sample.
- Use only core lists/tuples/dicts (no `itertools` required). $O(n)$ time and $O(n)$ space.

<details><summary>Hint</summary>
Collect <code>buckets[label].append((idx, label))</code> (Python dicts preserve first-seen key order). Then compute <code>max_len = max(len(b) for b in buckets.values())</code> and iterate <code>pos</code> from <code>0</code> to <code>max_len - 1</code>, appending <code>b[pos]</code> whenever <code>pos &lt; len(b)</code>.
</details>

---

[Check Solutions](./solutions/day_01_solutions.md)
