# Day 04 Solutions — `heapq`, `bisect`, Custom Sorting & `itertools`

Reference solutions for [Day 04](../day_04.md). All snippets are pure Python 3.11+ standard library (also verified on Python 3.10).

---

### Problem 1: Multi-Key Model Evaluation Leaderboard

```python
runs = [
    {"name": "model_c", "f1": 0.91, "latency_ms": 42},
    {"name": "model_a", "f1": 0.91, "latency_ms": 35},
    {"name": "model_d", "f1": 0.94, "latency_ms": 80},
    {"name": "model_b", "f1": 0.91, "latency_ms": 35},
    {"name": "model_e", "f1": 0.88, "latency_ms": 12},
]

ranked = [r["name"] for r in sorted(runs, key=lambda r: (-r["f1"], r["latency_ms"], r["name"]))]
print(ranked)
```

**Output:**
```text
['model_d', 'model_a', 'model_b', 'model_c', 'model_e']
```

**Explanation:** Tuple keys compare element-by-element; negating `f1` sorts it descending while leaving `latency_ms` and `name` ascending in a single pass.

**Takeaway:** Time $O(n \log n)$, Space $O(n)$. `sorted()` returns a new list and leaves `runs` untouched.

---

### Problem 2: Top-K RAG Document Retrieval

```python
import heapq

scored_docs = [
    ("doc_4", 0.72),
    ("doc_2", 0.91),
    ("doc_7", 0.84),
    ("doc_1", 0.91),
    ("doc_5", 0.65),
    ("doc_3", 0.84),
]
k = 3

top_k = heapq.nsmallest(k, scored_docs, key=lambda d: (-d[1], d[0]))
print(top_k)
```

**Output:**
```text
[('doc_1', 0.91), ('doc_2', 0.91), ('doc_3', 0.84)]
```

**Explanation:** Using `heapq.nsmallest` with `(-score, doc_id)` naturally yields highest score first and breaks ties toward the lexicographically smaller `doc_id`.

**Takeaway:** Time $O(n \log k)$, Space $O(k)$. Prefer `nsmallest`/`nlargest` over full sorting when $k \ll n$.

---

### Problem 3: Bucket Confidence Scores into Calibration Bins

```python
from bisect import bisect_right

bins = [0.25, 0.5, 0.75]
labels = ["very_low", "low", "medium", "high"]
probs = [0.10, 0.25, 0.49, 0.50, 0.75, 0.99]

buckets = [labels[bisect_right(bins, p)] for p in probs]
print(buckets)
```

**Output:**
```text
['very_low', 'low', 'low', 'medium', 'high', 'high']
```

**Explanation:** `bisect_right` places values equal to a boundary to its *right*, cleanly matching left-closed/right-open intervals `[a, b)`.

**Takeaway:** Time $O(m \log b)$, Space $O(m)$. Use `bisect_left` instead if boundaries should belong to the lower bin.

---

### Problem 4: Lazy Fixed-Size Batch Generator

```python
from itertools import islice


def batched_iter(iterable, size: int):
    if size < 1:
        raise ValueError("size must be at least 1")
    it = iter(iterable)
    while batch := tuple(islice(it, size)):
        yield batch


def gen_ids():
    for i in range(1, 8):
        yield f"s{i}"


print(list(batched_iter(gen_ids(), 3)))
```

**Output:**
```text
[('s1', 's2', 's3'), ('s4', 's5', 's6'), ('s7',)]
```

**Explanation:** `islice` pulls at most `size` items at a time from the shared iterator `it`, and stops cleanly once `tuple(...)` is empty.

**Takeaway:** Time $O(n)$, Space $O(\text{size})$. Exact Python 3.10/3.11 equivalent of Python 3.12's `itertools.batched`.

---

### Problem 5: Run-Length Encode Consecutive Token Labels

```python
from itertools import groupby

tags = ["O", "O", "B-PER", "I-PER", "I-PER", "O", "B-ORG", "B-ORG"]

runs = []
idx = 0
for tag, group in groupby(tags):
    count = sum(1 for _ in group)
    runs.append((tag, idx, count))
    idx += count

print(runs)
```

**Output:**
```text
[('O', 0, 2), ('B-PER', 2, 1), ('I-PER', 3, 2), ('O', 5, 1), ('B-ORG', 6, 2)]
```

**Explanation:** `groupby` groups only *consecutive* equal items, so tracking a running `idx` produces exact `(tag, start_idx, length)` spans in one linear pass.

**Takeaway:** Time $O(n)$, Space $O(R)$. Consume each `group` iterator immediately—advancing `groupby` exhausts the previous group.

---

### Problem 6: Deterministic Discrete CDF Sampling

```python
from bisect import bisect_right
from itertools import accumulate

tokens = ["<eos>", "the", "a", "model"]
weights = [1.0, 4.0, 3.0, 2.0]
draws = [0.0, 0.09, 0.10, 0.49, 0.50, 0.85]

total = sum(weights)
cdf = [round(w / total, 10) for w in accumulate(weights)]
sampled = [tokens[min(bisect_right(cdf, u), len(tokens) - 1)] for u in draws]

print(f"cdf: {cdf}")
print(f"sampled: {sampled}")
```

**Output:**
```text
cdf: [0.1, 0.5, 0.8, 1.0]
sampled: ['<eos>', '<eos>', 'the', 'the', 'a', 'model']
```

**Explanation:** `accumulate` computes the prefix sums in $O(V)$, and `bisect_right` maps each uniform draw `u` into the matching CDF interval in $O(\log V)$.

**Takeaway:** Build $O(V)$, Sample $O(\log V)$ per draw. Clamping with `min(..., len(tokens) - 1)` guards against floating-point draws equal to `1.0`.

---

### Problem 7: Filtered Hyperparameter Grid Builder

```python
from itertools import product

models = ["tiny", "base"]
batch_sizes = [16, 64]
lrs = [1e-3, 1e-2]
fp16_opts = [False, True]

combos = [
    (m, bs, lr, fp16)
    for m, bs, lr, fp16 in product(models, batch_sizes, lrs, fp16_opts)
    if not (m == "tiny" and bs > 32) and not (fp16 and lr >= 1e-2)
]

print(f"count: {len(combos)}")
print(f"first_3: {combos[:3]}")
print(f"last_2: {combos[-2:]}")
```

**Output:**
```text
count: 9
first_3: [('tiny', 16, 0.001, False), ('tiny', 16, 0.001, True), ('tiny', 16, 0.01, False)]
last_2: [('base', 64, 0.001, True), ('base', 64, 0.01, False)]
```

**Explanation:** `itertools.product` lazily enumerates all combinations without deep loop nesting, applying compatibility constraints inline.

**Takeaway:** Time $O(\prod |D_i|)$, Space $O(1)$ lazy (or $O(\text{valid})$ materialized). Keep filters as early predicates in search pipelines.

---

### Problem 8: K-Way Merge of Vector Search Shards

```python
import heapq

shard_a = [(0.12, "d1"), (0.25, "d4"), (0.40, "d7")]
shard_b = [(0.10, "d2"), (0.18, "d1"), (0.31, "d5")]
shard_c = [(0.15, "d3"), (0.25, "d4"), (0.28, "d6")]
limit = 5

seen: set[str] = set()
merged: list[tuple[float, str]] = []

for dist, doc_id in heapq.merge(shard_a, shard_b, shard_c):
    if doc_id in seen:
        continue
    seen.add(doc_id)
    merged.append((dist, doc_id))
    if len(merged) == limit:
        break

print(merged)
```

**Output:**
```text
[(0.1, 'd2'), (0.12, 'd1'), (0.15, 'd3'), (0.25, 'd4'), (0.28, 'd6')]
```

**Explanation:** `heapq.merge` maintains a min-heap of size $S$ (number of shards) and emits tuples lazily in sorted order, so the first time any `doc_id` appears it holds its smallest distance.

**Takeaway:** Time $O(k \log S)$, Space $O(S + k)$. Crucial pattern for distributed ANN / sharded search fan-in.

---

### Problem 9: Running Median Latency (Two-Heap Streaming)

```python
import heapq

stream = [12, 4, 5, 3, 8, 7, 15]

low: list[int] = []   # max-heap via negation
high: list[int] = []  # min-heap
medians: list[float] = []

for x in stream:
    heapq.heappush(low, -x)
    heapq.heappush(high, -heapq.heappop(low))
    if len(high) > len(low):
        heapq.heappush(low, -heapq.heappop(high))

    if len(low) > len(high):
        medians.append(float(-low[0]))
    else:
        medians.append((-low[0] + high[0]) / 2.0)

print(medians)
```

**Output:**
```text
[12.0, 8.0, 5.0, 4.5, 5.0, 6.0, 7.0]
```

**Explanation:** Pushing through `low` then `high` preserves ordering (`max(low) <= min(high)`), and rebalancing keeps `len(low)` equal to `len(high)` or `len(high) + 1`.

**Takeaway:** Time $O(n \log n)$ ($O(\log n)$ per arrival), Space $O(n)$. Exact streaming quantile alternative to sorting on every update.

---

### Problem 10: Greedy Load-Balanced Prompt Router

```python
import heapq

costs_ms = [120, 90, 60, 50, 40, 80, 30]
num_workers = 3

heap = [(0, wid) for wid in range(num_workers)]
heapq.heapify(heap)

assignments = []
for idx, cost in enumerate(costs_ms):
    load, wid = heapq.heappop(heap)
    finish = load + cost
    heapq.heappush(heap, (finish, wid))
    assignments.append((idx, wid, finish))

makespan = max(load for load, _ in heap)
print(f"assignments: {assignments}")
print(f"makespan: {makespan}")
```

**Output:**
```text
assignments: [(0, 0, 120), (1, 1, 90), (2, 2, 60), (3, 2, 110), (4, 1, 130), (5, 2, 190), (6, 0, 150)]
makespan: 190
```

**Explanation:** Python compares `(load, worker_id)` tuples lexicographically, so `heappop` always selects the least-loaded worker and breaks ties by lowest `worker_id` in $O(\log W)$.

**Takeaway:** Time $O(n \log W)$, Space $O(W)$. Classic list-scheduling approximation for minimizing parallel completion time.
