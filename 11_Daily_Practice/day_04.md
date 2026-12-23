# Day 04 — `heapq`, `bisect`, Custom Sorting & `itertools`

Focus: leaderboards, top-k retrieval, CDF sampling, lazy batching, run-length encoding, k-way merges, streaming medians, and greedy heap scheduling.

> **Rules for Active Recall**
> - Attempt all **10 problems** before opening the solutions.
> - Write each answer in a scratch file or REPL using the **Input** block as-is.
> - Target **Python 3.11+** standard library only (**do NOT use** Python 3.12's `itertools.batched`).
> - Distribution: **4 Easy · 4 Medium · 2 Advanced**

**Related Notes:** [Sorting & Custom Keys](../01_Python_Collections/sorting_and_custom_keys.md) · [`itertools` Guide](../07_Python_Utilities/itertools.md) · [Time Complexity](../01_Python_Collections/time_complexity.md)

---

### Problem 1: Multi-Key Model Evaluation Leaderboard
**Difficulty:** Easy | **Topic:** Custom Sorting

#### Problem Statement
Sort model evaluation runs by: (1) highest `f1` first, (2) lowest `latency_ms` first on `f1` ties, and (3) alphabetical `name` on ties of both. Output the ordered list of model names.

#### Input
```python
runs = [
    {"name": "model_c", "f1": 0.91, "latency_ms": 42},
    {"name": "model_a", "f1": 0.91, "latency_ms": 35},
    {"name": "model_d", "f1": 0.94, "latency_ms": 80},
    {"name": "model_b", "f1": 0.91, "latency_ms": 35},
    {"name": "model_e", "f1": 0.88, "latency_ms": 12},
]
```

#### Expected Output
```text
['model_d', 'model_a', 'model_b', 'model_c', 'model_e']
```

#### Constraints
- Do not mutate `runs`.
- Use a single `sorted(..., key=...)` call with a tuple key (no chained sorts needed).
- $O(n \log n)$ time.

<details><summary>Hint</summary>
Negate numeric fields that should sort descending: <code>key=lambda r: (-r["f1"], r["latency_ms"], r["name"])</code>.
</details>

---

### Problem 2: Top-K RAG Document Retrieval
**Difficulty:** Easy | **Topic:** `heapq.nlargest`

#### Problem Statement
Given a collection of `(doc_id, score)` similarity results, retrieve the top `k = 3` highest-scoring documents. When two documents tie on score, prefer the lexicographically smaller `doc_id`.

#### Input
```python
scored_docs = [
    ("doc_4", 0.72),
    ("doc_2", 0.91),
    ("doc_7", 0.84),
    ("doc_1", 0.91),
    ("doc_5", 0.65),
    ("doc_3", 0.84),
]
k = 3
```

#### Expected Output
```text
[('doc_1', 0.91), ('doc_2', 0.91), ('doc_3', 0.84)]
```

#### Constraints
- Use `heapq.nlargest` (or a bounded heap) so you avoid sorting all $N$ documents when $k \ll N$.
- Break score ties by ascending `doc_id`.
- $O(n \log k)$ time.

<details><summary>Hint</summary>
<code>heapq.nlargest</code> picks the *largest* key values. To break ties toward smaller <code>doc_id</code>, use <code>heapq.nsmallest(k, scored_docs, key=lambda d: (-d[1], d[0]))</code>!
</details>

---

### Problem 3: Bucket Confidence Scores into Calibration Bins
**Difficulty:** Easy | **Topic:** `bisect_right`

#### Problem Statement
Map each predicted confidence probability into a calibration bin label using sorted cutpoints `bins = [0.25, 0.5, 0.75]`:
- `[0.0, 0.25)` → `"very_low"`
- `[0.25, 0.5)` → `"low"`
- `[0.5, 0.75)` → `"medium"`
- `[0.75, 1.0]` → `"high"`

#### Input
```python
bins = [0.25, 0.5, 0.75]
labels = ["very_low", "low", "medium", "high"]
probs = [0.10, 0.25, 0.49, 0.50, 0.75, 0.99]
```

#### Expected Output
```text
['very_low', 'low', 'low', 'medium', 'high', 'high']
```

#### Constraints
- Use `bisect.bisect_right` (no `if/elif` ladder).
- Note boundary values (`0.25`, `0.50`, `0.75`) fall into the **upper** bin.
- $O(m \log b)$ time.

<details><summary>Hint</summary>
<code>labels[bisect_right(bins, p)]</code> returns the exact right-closed bin index because <code>bisect_right([0.25, 0.5, 0.75], 0.25) == 1</code>.
</details>

---

### Problem 4: Lazy Fixed-Size Batch Generator
**Difficulty:** Easy | **Topic:** `itertools.islice`

#### Problem Statement
Implement a Python 3.11-compatible generator `batched_iter(iterable, size)` that yields consecutive `tuple` batches of length `size` (with the final batch possibly shorter). It must work on **any iterator/generator** (not just lists) and raise `ValueError` if `size < 1`.

#### Input
```python
def gen_ids():
    for i in range(1, 8):
        yield f"s{i}"

batch_size = 3
```

#### Expected Output
```text
[('s1', 's2', 's3'), ('s4', 's5', 's6'), ('s7',)]
```

#### Constraints
- **Do NOT** use `itertools.batched` (introduced in Python 3.12).
- Use `itertools.islice` so the generator runs in $O(\text{size})$ memory.
- Must work cleanly on one-shot generators without materializing the full input.

<details><summary>Hint</summary>
Obtain <code>it = iter(iterable)</code>, then loop with the walrus operator: <code>while batch := tuple(islice(it, size)): yield batch</code>.
</details>

---

### Problem 5: Run-Length Encode Consecutive Token Labels
**Difficulty:** Medium | **Topic:** `itertools.groupby`

#### Problem Statement
Compress a sequence of BIO-style token tags into `(tag, start_idx, count)` spans describing each contiguous run of identical tags.

#### Input
```python
tags = ["O", "O", "B-PER", "I-PER", "I-PER", "O", "B-ORG", "B-ORG"]
```

#### Expected Output
```text
[('O', 0, 2), ('B-PER', 2, 1), ('I-PER', 3, 2), ('O', 5, 1), ('B-ORG', 6, 2)]
```

#### Constraints
- Use `itertools.groupby` (do NOT sort `tags` first — preserve contiguous runs).
- $O(n)$ time and $O(R)$ output space where $R$ is number of runs.

<details><summary>Hint</summary>
Walk <code>for tag, group in groupby(tags):</code>, compute <code>count = sum(1 for _ in group)</code>, emit <code>(tag, idx, count)</code>, and increment <code>idx += count</code>.
</details>

---

### Problem 6: Deterministic Discrete CDF Sampling
**Difficulty:** Medium | **Topic:** `itertools.accumulate` + `bisect_right`

#### Problem Statement
Given a vocabulary and corresponding unnormalized token weights, build a normalized cumulative distribution function (CDF) with `itertools.accumulate`, and map each uniform random draw `u in [0.0, 1.0)` to its sampled token using `bisect_right`.

#### Input
```python
tokens = ["<eos>", "the", "a", "model"]
weights = [1.0, 4.0, 3.0, 2.0]
draws = [0.0, 0.09, 0.10, 0.49, 0.50, 0.85]
```

#### Expected Output
```text
cdf: [0.1, 0.5, 0.8, 1.0]
sampled: ['<eos>', '<eos>', 'the', 'the', 'a', 'model']
```

#### Constraints
- Use `itertools.accumulate` to compute prefix sums and `bisect.bisect_right` for $O(\log V)$ sampling per draw.
- Do not use `random.choices` (we want exact deterministic CDF lookup against `draws`).
- Handle boundary draws (`0.10`, `0.50`) cleanly via `bisect_right`.

<details><summary>Hint</summary>
<code>total = sum(weights)</code>, then <code>cdf = [w / total for w in accumulate(weights)]</code>. Index with <code>tokens[min(bisect_right(cdf, u), len(tokens) - 1)]</code>.
</details>

---

### Problem 7: Filtered Hyperparameter Grid Builder
**Difficulty:** Medium | **Topic:** `itertools.product`

#### Problem Statement
Generate the Cartesian product of hyperparameter options for a sweep, ordered lexicographically as provided in the input lists. Exclude invalid combinations where `model == "tiny"` and `batch_size > 32`, OR where `fp16 is True` and `lr >= 1e-2`.

#### Input
```python
models = ["tiny", "base"]
batch_sizes = [16, 64]
lrs = [1e-3, 1e-2]
fp16_opts = [False, True]
```

#### Expected Output
```text
count: 9
first_3: [('tiny', 16, 0.001, False), ('tiny', 16, 0.001, True), ('tiny', 16, 0.01, False)]
last_2: [('base', 64, 0.001, True), ('base', 64, 0.01, False)]
```

#### Constraints
- Use `itertools.product` (no 4 nested `for` loops).
- Pure stdlib, lazy filtering.

<details><summary>Hint</summary>
Iterate <code>for model, bs, lr, fp16 in product(models, batch_sizes, lrs, fp16_opts)</code> and skip combos matching either exclusion rule.
</details>

---

### Problem 8: K-Way Merge of Vector Search Shards
**Difficulty:** Medium | **Topic:** `heapq.merge`

#### Problem Statement
Three vector-database shards each return pre-sorted `(distance, doc_id)` results (ascending distance = closest first). Merge all shards lazily into a single ascending stream, **deduplicating by `doc_id`** (keeping the smallest distance seen for each `doc_id`), and return the top `limit = 5` unique results.

#### Input
```python
shard_a = [(0.12, "d1"), (0.25, "d4"), (0.40, "d7")]
shard_b = [(0.10, "d2"), (0.18, "d1"), (0.31, "d5")]
shard_c = [(0.15, "d3"), (0.25, "d4"), (0.28, "d6")]
limit = 5
```

#### Expected Output
```text
[(0.1, 'd2'), (0.12, 'd1'), (0.15, 'd3'), (0.25, 'd4'), (0.28, 'd6')]
```

#### Constraints
- Use `heapq.merge` — do NOT concatenate and re-sort all shards.
- Stop iterating as soon as `limit` unique documents are collected.
- $O(k \log S)$ where $S$ is number of shards and $k$ is items pulled.

<details><summary>Hint</summary>
Because <code>heapq.merge(shard_a, shard_b, shard_c)</code> yields pairs in ascending distance order, the first time you see any <code>doc_id</code> is guaranteed to have its minimum distance. Track <code>seen: set[str]</code> and <code>break</code> when <code>len(out) == limit</code>.
</details>

---

### Problem 9: Running Median Latency (Two-Heap Streaming)
**Difficulty:** Advanced | **Topic:** Two-Heap Algorithm (`heapq`)

#### Problem Statement
Compute the exact **running median** after every incoming inference latency reading. For an even number of readings seen so far, return the average of the two middle values as a `float`; for an odd count, return the middle value as a `float`.

#### Input
```python
stream = [12, 4, 5, 3, 8, 7, 15]
```

#### Expected Output
```text
[12.0, 8.0, 5.0, 4.5, 5.0, 6.0, 7.0]
```

#### Constraints
- Must run in **$O(n \log n)$** total time ($O(\log n)$ per arrival) — do NOT re-sort on every element.
- Maintain a max-heap `low` (stored negated) for the lower half and a min-heap `high` for the upper half, keeping `len(low) == len(high)` or `len(low) == len(high) + 1`.
- Pure stdlib `heapq`.

<details><summary>Hint</summary>
Push <code>-x</code> to <code>low</code>, move <code>-heappop(low)</code> to <code>high</code>, and if <code>len(high) &gt; len(low)</code> move <code>heappop(high)</code> back to <code>low</code>. Median is <code>float(-low[0])</code> if <code>len(low) &gt; len(high)</code> else <code>(-low[0] + high[0]) / 2.0</code>.
</details>

---

### Problem 10: Greedy Load-Balanced Prompt Router
**Difficulty:** Advanced | **Topic:** Min-Heap Scheduling

#### Problem Statement
You have `num_workers = 3` inference workers (`worker_id` `0`, `1`, `2`), each starting idle at load `0`. Assign incoming prompts (with estimated compute cost in ms) **in arrival order** to the worker with the **smallest current total load** (breaking ties by lowest `worker_id`). Return the `(prompt_idx, worker_id, finish_time)` assignments and the final makespan (max worker load).

#### Input
```python
costs_ms = [120, 90, 60, 50, 40, 80, 30]
num_workers = 3
```

#### Expected Output
```text
assignments: [(0, 0, 120), (1, 1, 90), (2, 2, 60), (3, 2, 110), (4, 1, 130), (5, 2, 190), (6, 0, 150)]
makespan: 190
```

#### Constraints
- Use a min-heap of `(current_load, worker_id)` tuples so selecting and updating a worker takes $O(\log W)$.
- Do not scan all workers linearly per prompt.
- $O(n \log W)$ time, $O(W)$ heap space.

<details><summary>Hint</summary>
Initialize <code>heap = [(0, w) for w in range(num_workers)]</code>. For each <code>(idx, cost)</code>: pop <code>(load, wid) = heappop(heap)</code>, compute <code>finish = load + cost</code>, push <code>(finish, wid)</code> back, and record <code>(idx, wid, finish)</code>. Makespan is <code>max(load for load, _ in heap)</code>.
</details>

---

[Check Solutions](./solutions/day_04_solutions.md)
