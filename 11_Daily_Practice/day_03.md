# Day 03 — `Counter`, `defaultdict` & `deque`

Focus: NLP n-grams, inverted indices, bounded log buffers, streaming sliding windows, rate limiting, and dependency-graph BFS using the `collections` module.

> **Rules for Active Recall**
> - Attempt all **10 problems** before opening the solutions.
> - Write each answer in a scratch file or REPL using the **Input** block as-is.
> - Target **Python 3.11+** standard library only (avoid Python 3.12+ features).
> - Distribution: **4 Easy · 4 Medium · 2 Advanced**

**Related Notes:** [Collections Module](../01_Python_Collections/collections_module.md) · [`collections` Utility Guide](../07_Python_Utilities/collections.md) · [Dictionary Patterns](../08_Practical_Coding_Patterns/dictionary_patterns.md)

---

### Problem 1: Top-N Word Bigrams from Support Tickets
**Difficulty:** Easy | **Topic:** `Counter`

#### Problem Statement
Extract consecutive lowercase word bigrams `(w1, w2)` from a list of support ticket messages and return the top `3` most frequent bigrams. Break frequency ties alphabetically by bigram tuple.

#### Input
```python
tickets = [
    "Model timeout on GPU node",
    "GPU node ran out of memory",
    "Timeout on GPU node again",
    "Out of memory during batch inference",
]
top_n = 3
```

#### Expected Output
```text
[(('gpu', 'node'), 3), (('of', 'memory'), 2), (('on', 'gpu'), 2)]
```

#### Constraints
- Use `collections.Counter`.
- Deterministic tie-breaking: sort by `(-count, bigram)` before slicing `[:top_n]`.
- $O(W + U \log U)$ time where $W$ is total tokens and $U$ is unique bigrams.

<details><summary>Hint</summary>
Split each lowercased ticket with <code>words = t.lower().split()</code>, generate bigrams via <code>zip(words, words[1:])</code>, feed them into <code>Counter</code>, and sort <code>counts.items()</code> with <code>key=lambda kv: (-kv[1], kv[0])</code>.
</details>

---

### Problem 2: Prompt Token Frequency Diff
**Difficulty:** Easy | **Topic:** `Counter` Multiset Arithmetic

#### Problem Statement
Compare token occurrences between a baseline system prompt and a candidate prompt (whitespace-split, lowercased). Report the sorted tokens that were **added** (higher count in candidate) with their net increase, and sorted tokens that were **removed** (higher count in baseline) with their net decrease.

#### Input
```python
baseline = "be concise and clear and accurate"
candidate = "be concise and accurate and safe and fast"
```

#### Expected Output
```text
added: [('and', 1), ('fast', 1), ('safe', 1)]
removed: [('clear', 1)]
```

#### Constraints
- Use `Counter` subtraction (`c1 - c2`), which automatically drops zero and negative counts.
- Do not modify inputs manually with count loops.
- $O(W + U \log U)$ time.

<details><summary>Hint</summary>
<code>cand_c = Counter(candidate.lower().split())</code> and <code>base_c = Counter(baseline.lower().split())</code>. Then <code>sorted((cand_c - base_c).items())</code> gives net additions and <code>sorted((base_c - cand_c).items())</code> gives net removals.
</details>

---

### Problem 3: Build an Inverted Index
**Difficulty:** Easy | **Topic:** `defaultdict(set)`

#### Problem Statement
For a minimal keyword retriever, build an inverted index mapping each lowercased token to a **sorted list of unique document IDs** containing that token. Return the index with keys sorted alphabetically.

#### Input
```python
docs = {
    "d3": "vector search with python",
    "d1": "python collections and vector math",
    "d2": "fast search using inverted index",
}
```

#### Expected Output
```text
{'and': ['d1'], 'collections': ['d1'], 'fast': ['d2'], 'index': ['d2'], 'inverted': ['d2'], 'math': ['d1'], 'python': ['d1', 'd3'], 'search': ['d2', 'd3'], 'using': ['d2'], 'vector': ['d1', 'd3'], 'with': ['d3']}
```

#### Constraints
- Use `collections.defaultdict(set)` during indexing so duplicate tokens inside the same document don't duplicate doc IDs.
- Sort both outer token keys and each token's doc ID list.
- $O(W + V \log V)$ time.

<details><summary>Hint</summary>
Populate <code>index[tok].add(doc_id)</code> in a loop over <code>docs.items()</code>, then return <code>{tok: sorted(ids) for tok, ids in sorted(index.items())}</code>.
</details>

---

### Problem 4: Bounded Rolling Error Log Buffer
**Difficulty:** Easy | **Topic:** `deque(maxlen=k)`

#### Problem Statement
An inference worker retains only the **last `k = 4`** log events in memory. Stream the events into a bounded `deque`, then report the retained buffer (oldest to newest) and how many of those retained events have level `"ERROR"`.

#### Input
```python
events = [
    ("INFO", "boot"),
    ("ERROR", "timeout_1"),
    ("INFO", "retry_ok"),
    ("WARNING", "high_mem"),
    ("ERROR", "oom_kill"),
    ("INFO", "restarted"),
]
k = 4
```

#### Expected Output
```text
recent: [('INFO', 'retry_ok'), ('WARNING', 'high_mem'), ('ERROR', 'oom_kill'), ('INFO', 'restarted')]
error_count: 1
```

#### Constraints
- Use `collections.deque(maxlen=k)` — do not manually slice a list after every append.
- $O(n)$ total time, $O(k)$ memory.

<details><summary>Hint</summary>
<code>buf = deque(events, maxlen=k)</code> keeps only the final <code>k</code> items in $O(k)$ space. Count errors with <code>sum(1 for level, _ in buf if level == "ERROR")</code>.
</details>

---

### Problem 5: Per-Service Severity Histogram
**Difficulty:** Medium | **Topic:** `defaultdict(Counter)`

#### Problem Statement
Parse a list of `(service, level)` log pairs into a nested mapping of `service -> {level: count}` for services sorted alphabetically. Inside each service dict, order keys strictly as `"INFO"`, `"WARNING"`, `"ERROR"`, omitting any level with zero occurrences.

#### Input
```python
logs = [
    ("auth", "INFO"),
    ("embed", "ERROR"),
    ("auth", "ERROR"),
    ("auth", "INFO"),
    ("router", "WARNING"),
    ("embed", "ERROR"),
    ("embed", "INFO"),
]
level_order = ("INFO", "WARNING", "ERROR")
```

#### Expected Output
```text
{'auth': {'INFO': 2, 'ERROR': 1}, 'embed': {'INFO': 1, 'ERROR': 2}, 'router': {'WARNING': 1}}
```

#### Constraints
- Use `defaultdict(Counter)`.
- Output plain `dict`s (not `defaultdict` or `Counter` reprs) with keys in the specified order.
- $O(n + S \log S)$ time.

<details><summary>Hint</summary>
Loop <code>for svc, lvl in logs: hist[svc][lvl] += 1</code>, then construct <code>{svc: {lvl: hist[svc][lvl] for lvl in level_order if hist[svc][lvl]} for svc in sorted(hist)}</code>.
</details>

---

### Problem 6: Streaming Moving Average of GPU Utilization
**Difficulty:** Medium | **Topic:** `deque` Sliding Window

#### Problem Statement
Compute the trailing moving average over a stream of GPU utilization percentages using window size `w = 3`. Once the window holds `w` samples, emit `round(avg, 2)`. Ignore warm-up positions where fewer than `w` samples have arrived.

#### Input
```python
gpu_util = [40, 60, 80, 70, 90, 60, 30]
w = 3
```

#### Expected Output
```text
[60.0, 70.0, 80.0, 73.33, 60.0]
```

#### Constraints
- Maintain a running sum so each step is **$O(1)$** (do NOT call `sum(window)` inside the loop).
- Use `collections.deque` for the window.
- $O(n)$ total time, $O(w)$ space.

<details><summary>Hint</summary>
On each value <code>x</code>: append <code>x</code> to <code>win</code> and add <code>x</code> to <code>total</code>; if <code>len(win) &gt; w</code>, subtract <code>win.popleft()</code> from <code>total</code>; if <code>len(win) == w</code>, append <code>round(total / w, 2)</code>.
</details>

---

### Problem 7: Group Near-Duplicate Queries by Token Bag
**Difficulty:** Medium | **Topic:** `defaultdict` + Canonical Signature

#### Problem Statement
Group queries that contain the exact same multiset of lowercased words (regardless of word order or extra spaces). Keep queries inside each group in original order, keep groups ordered by first appearance, and return only groups with **at least 2** queries.

#### Input
```python
queries = [
    "rag chunk size guide",
    "python dict merge",
    "guide  rag size chunk",
    "merge python dict",
    "unique query here",
    "chunk guide rag size",
]
```

#### Expected Output
```text
[['rag chunk size guide', 'guide  rag size chunk', 'chunk guide rag size'], ['python dict merge', 'merge python dict']]
```

#### Constraints
- Build a hashable canonical key per query (e.g., `tuple(sorted(q.lower().split()))` or `frozenset(Counter(...).items())`).
- Preserve original query strings verbatim (do not overwrite with cleaned strings).
- $O(N \cdot K \log K)$ time where $K$ is words per query (or $O(N \cdot K)$ with `Counter`).

<details><summary>Hint</summary>
Use <code>sig = frozenset(Counter(q.lower().split()).items())</code> (an $O(K)$ hashable bag signature!) or <code>tuple(sorted(q.lower().split()))</code> as the key in <code>defaultdict(list)</code>.
</details>

---

### Problem 8: Sliding-Window API Rate Limiter
**Difficulty:** Medium | **Topic:** `deque` Per-Key Timestamps

#### Problem Statement
Enforce a sliding-window rate limit of at most **`limit = 2` requests per `window_s = 10` seconds** per user. A timestamp `t` conflicts with a prior accepted timestamp `prev` if `t - prev < window_s`. For each incoming `(user, timestamp)` event (already sorted by non-decreasing timestamp), output `(user, timestamp, allowed)` where `allowed` is `True` if accepted and `False` if rate-limited (rejected requests do **not** consume quota).

#### Input
```python
requests = [
    ("alice", 1),
    ("alice", 4),
    ("alice", 8),
    ("bob", 9),
    ("alice", 11),
    ("alice", 12),
    ("alice", 15),
]
limit = 2
window_s = 10
```

#### Expected Output
```text
[('alice', 1, True), ('alice', 4, True), ('alice', 8, False), ('bob', 9, True), ('alice', 11, True), ('alice', 12, False), ('alice', 15, True)]
```

#### Constraints
- Use `defaultdict(deque)` storing accepted timestamps per user.
- Evict expired timestamps (`q[0] <= ts - window_s`) from the left before checking `len(q) < limit`.
- Amortized $O(1)$ per request, $O(R)$ total time.

<details><summary>Hint</summary>
Before checking quota for <code>(user, ts)</code>: <code>while q and ts - q[0] &gt;= window_s: q.popleft()</code>. Only append <code>ts</code> when <code>len(q) &lt; limit</code>.
</details>

---

### Problem 9: Sliding Window Maximum Inference Latency
**Difficulty:** Advanced | **Topic:** Monotonic `deque`

#### Problem Statement
Given a stream of per-request inference latencies (ms) and a sliding window size `k = 3`, compute the **maximum** latency in every contiguous window of length `k`.

#### Input
```python
latencies = [120, 310, 95, 80, 450, 290, 510, 480]
k = 3
```

#### Expected Output
```text
[310, 310, 450, 450, 510, 510]
```

#### Constraints
- Must run in **$O(n)$** total time (do NOT call `max(window)` inside the loop, which is $O(n \cdot k)$).
- Store indices in a decreasing monotonic `deque`.
- $O(k)$ auxiliary space.

<details><summary>Hint</summary>
Maintain a <code>deque</code> of indices whose values are strictly decreasing. Before pushing <code>i</code>: (1) pop expired front indices <code>dq[0] &lt;= i - k</code>; (2) pop smaller/equal back indices <code>latencies[dq[-1]] &lt;= latencies[i]</code>. Once <code>i &gt;= k - 1</code>, the window maximum is <code>latencies[dq[0]]</code>.
</details>

---

### Problem 10: Shortest Pipeline Dependency Path (BFS)
**Difficulty:** Advanced | **Topic:** `deque` Breadth-First Search

#### Problem Statement
You have a directed ML pipeline graph mapping each stage to its downstream stages. Using BFS with `deque`, find the **shortest path** (fewest hops) from `start` to `goal`. When multiple neighbors exist, visit them in the order listed so the result is deterministic. Return `[]` if unreachable.

#### Input
```python
graph = {
    "ingest": ["clean", "raw_backup"],
    "clean": ["tokenize", "dedup"],
    "dedup": ["tokenize"],
    "tokenize": ["embed", "bm25"],
    "bm25": ["rerank"],
    "embed": ["vector_db"],
    "vector_db": ["rerank"],
    "rerank": ["eval"],
    "raw_backup": ["archive"],
}
start = "ingest"
goal = "eval"
```

#### Expected Output
```text
['ingest', 'clean', 'tokenize', 'bm25', 'rerank', 'eval']
```

#### Constraints
- Use `collections.deque` (FIFO queue) and a `visited` set so cycles never loop infinitely.
- Do not use DFS or recursion (DFS is not guaranteed shortest-path in unweighted graphs).
- $O(V + E)$ time and $O(V)$ space.

<details><summary>Hint</summary>
Queue nodes with a <code>parent</code> dict (<code>parent = {start: None}</code>) instead of copying full path lists into the queue. When <code>node == goal</code>, backtrack through <code>parent</code> and reverse.
</details>

---

[Check Solutions](./solutions/day_03_solutions.md)
