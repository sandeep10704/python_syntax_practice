# Day 03 Solutions — `Counter`, `defaultdict` & `deque`

Reference solutions for [Day 03](../day_03.md). All snippets are pure Python 3.11+ standard library (also verified on Python 3.10).

---

### Problem 1: Top-N Word Bigrams from Support Tickets

```python
from collections import Counter

tickets = [
    "Model timeout on GPU node",
    "GPU node ran out of memory",
    "Timeout on GPU node again",
    "Out of memory during batch inference",
]
top_n = 3

counts: Counter[tuple[str, str]] = Counter()
for ticket in tickets:
    words = ticket.lower().split()
    counts.update(zip(words, words[1:]))

top_bigrams = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
print(top_bigrams)
```

**Output:**
```text
[(('gpu', 'node'), 3), (('of', 'memory'), 2), (('on', 'gpu'), 2)]
```

**Explanation:** `zip(words, words[1:])` pairs adjacent words into hashable bigram tuples. Sorting by `(-count, bigram)` breaks ties alphabetically instead of relying on insertion order.

**Takeaway:** Time $O(W + U \log U)$, Space $O(U)$. `Counter.most_common()` does *not* sort tied items alphabetically, so use an explicit key when determinism matters.

---

### Problem 2: Prompt Token Frequency Diff

```python
from collections import Counter

baseline = "be concise and clear and accurate"
candidate = "be concise and accurate and safe and fast"

base_c = Counter(baseline.lower().split())
cand_c = Counter(candidate.lower().split())

added = sorted((cand_c - base_c).items())
removed = sorted((base_c - cand_c).items())

print(f"added: {added}")
print(f"removed: {removed}")
```

**Output:**
```text
added: [('and', 1), ('fast', 1), ('safe', 1)]
removed: [('clear', 1)]
```

**Explanation:** `Counter` subtraction computes positive multiset differences and strips counts $\le 0$ automatically, cleanly isolating both token additions and removals.

**Takeaway:** Time $O(W + U \log U)$, Space $O(U)$. Remember `c1 - c2` drops zeros/negatives, whereas `c1.subtract(c2)` mutates in place and *keeps* negative counts.

---

### Problem 3: Build an Inverted Index

```python
from collections import defaultdict

docs = {
    "d3": "vector search with python",
    "d1": "python collections and vector math",
    "d2": "fast search using inverted index",
}

raw_index: dict[str, set[str]] = defaultdict(set)
for doc_id, text in docs.items():
    for token in text.lower().split():
        raw_index[token].add(doc_id)

index = {token: sorted(doc_ids) for token, doc_ids in sorted(raw_index.items())}
print(index)
```

**Output:**
```text
{'and': ['d1'], 'collections': ['d1'], 'fast': ['d2'], 'index': ['d2'], 'inverted': ['d2'], 'math': ['d1'], 'python': ['d1', 'd3'], 'search': ['d2', 'd3'], 'using': ['d2'], 'vector': ['d1', 'd3'], 'with': ['d3']}
```

**Explanation:** Using a `set` as the `defaultdict` factory deduplicates repeated terms within the same document automatically in $O(1)$ average time.

**Takeaway:** Time $O(W + V \log V)$, Space $O(W)$. This is the core data structure behind BM25 and keyword search filters.

---

### Problem 4: Bounded Rolling Error Log Buffer

```python
from collections import deque

events = [
    ("INFO", "boot"),
    ("ERROR", "timeout_1"),
    ("INFO", "retry_ok"),
    ("WARNING", "high_mem"),
    ("ERROR", "oom_kill"),
    ("INFO", "restarted"),
]
k = 4

buf = deque(maxlen=k)
for event in events:
    buf.append(event)

error_count = sum(1 for level, _ in buf if level == "ERROR")
print(f"recent: {list(buf)}")
print(f"error_count: {error_count}")
```

**Output:**
```text
recent: [('INFO', 'retry_ok'), ('WARNING', 'high_mem'), ('ERROR', 'oom_kill'), ('INFO', 'restarted')]
error_count: 1
```

**Explanation:** A `deque` with `maxlen=k` evicts the oldest entry automatically when full, giving constant-memory ring-buffer behavior.

**Takeaway:** Time $O(n)$, Space $O(k)$. Ideal for telemetry tails and keeping the last $k$ conversation turns.

---

### Problem 5: Per-Service Severity Histogram

```python
from collections import Counter, defaultdict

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

hist: dict[str, Counter[str]] = defaultdict(Counter)
for service, level in logs:
    hist[service][level] += 1

summary = {
    service: {lvl: hist[service][lvl] for lvl in level_order if hist[service][lvl]}
    for service in sorted(hist)
}
print(summary)
```

**Output:**
```text
{'auth': {'INFO': 2, 'ERROR': 1}, 'embed': {'INFO': 1, 'ERROR': 2}, 'router': {'WARNING': 1}}
```

**Explanation:** Composing `defaultdict(Counter)` cleanly builds a 2-level frequency matrix in one pass; the comprehension converts it back to regular dicts with deterministic key ordering.

**Takeaway:** Time $O(n + S \log S)$, Space $O(S \cdot L)$. Converting away from `defaultdict` at API boundaries prevents accidental key creation on lookup.

---

### Problem 6: Streaming Moving Average of GPU Utilization

```python
from collections import deque

gpu_util = [40, 60, 80, 70, 90, 60, 30]
w = 3

window: deque[int] = deque()
running_sum = 0
averages = []

for val in gpu_util:
    window.append(val)
    running_sum += val
    if len(window) > w:
        running_sum -= window.popleft()
    if len(window) == w:
        averages.append(round(running_sum / w, 2))

print(averages)
```

**Output:**
```text
[60.0, 70.0, 80.0, 73.33, 60.0]
```

**Explanation:** Maintaining `running_sum` alongside the `deque` keeps every incoming sample strictly $O(1)$ regardless of window size `w`.

**Takeaway:** Time $O(n)$, Space $O(w)$. For floating-point streams over millions of items, periodically recompute the sum to avoid drift.

---

### Problem 7: Group Near-Duplicate Queries by Token Bag

```python
from collections import Counter, defaultdict

queries = [
    "rag chunk size guide",
    "python dict merge",
    "guide  rag size chunk",
    "merge python dict",
    "unique query here",
    "chunk guide rag size",
]

groups: dict[frozenset[tuple[str, int]], list[str]] = defaultdict(list)
for q in queries:
    sig = frozenset(Counter(q.lower().split()).items())
    groups[sig].append(q)

duplicates = [g for g in groups.values() if len(g) >= 2]
print(duplicates)
```

**Output:**
```text
[['rag chunk size guide', 'guide  rag size chunk', 'chunk guide rag size'], ['python dict merge', 'merge python dict']]
```

**Explanation:** `frozenset(Counter(tokens).items())` produces an order-independent, hashable multiset signature in $O(K)$ time without sorting tokens.

**Takeaway:** Time $O(N \cdot K)$, Space $O(N \cdot K)$. Beats `tuple(sorted(tokens))` ($O(K \log K)$) for long texts.

---

### Problem 8: Sliding-Window API Rate Limiter

```python
from collections import defaultdict, deque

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

accepted: dict[str, deque[int]] = defaultdict(deque)
decisions = []

for user, ts in requests:
    q = accepted[user]
    while q and ts - q[0] >= window_s:
        q.popleft()
    if len(q) < limit:
        q.append(ts)
        decisions.append((user, ts, True))
    else:
        decisions.append((user, ts, False))

print(decisions)
```

**Output:**
```text
[('alice', 1, True), ('alice', 4, True), ('alice', 8, False), ('bob', 9, True), ('alice', 11, True), ('alice', 12, False), ('alice', 15, True)]
```

**Explanation:** Each timestamp is appended and evicted at most once across the entire stream, and rejected requests are never pushed into `q` so they don't consume user quota.

**Takeaway:** Amortized $O(1)$ per request, Space $O(U \cdot \text{limit})$. Production distributed rate limiters mirror this logic using Redis sorted sets.

---

### Problem 9: Sliding Window Maximum Inference Latency

```python
from collections import deque

latencies = [120, 310, 95, 80, 450, 290, 510, 480]
k = 3

dq: deque[int] = deque()  # indices with strictly decreasing latency values
maxima = []

for i, val in enumerate(latencies):
    while dq and dq[0] <= i - k:
        dq.popleft()
    while dq and latencies[dq[-1]] <= val:
        dq.pop()
    dq.append(i)
    if i >= k - 1:
        maxima.append(latencies[dq[0]])

print(maxima)
```

**Output:**
```text
[310, 310, 450, 450, 510, 510]
```

**Explanation:** Any older index with latency `<= val` can never become the maximum of the current or any future window, so popping it preserves a strictly decreasing invariant with the maximum always at `dq[0]`.

**Takeaway:** Time $O(n)$ (each index pushed/popped at most once), Space $O(k)$. Classic monotonic-queue pattern.

---

### Problem 10: Shortest Pipeline Dependency Path (BFS)

```python
from collections import deque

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


def shortest_path(adj: dict[str, list[str]], src: str, dst: str) -> list[str]:
    if src == dst:
        return [src]
    queue: deque[str] = deque([src])
    parent: dict[str, str | None] = {src: None}

    while queue:
        node = queue.popleft()
        for nxt in adj.get(node, ()):
            if nxt in parent:
                continue
            parent[nxt] = node
            if nxt == dst:
                path = [nxt]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                return path[::-1]
            queue.append(nxt)
    return []


print(shortest_path(graph, start, goal))
```

**Output:**
```text
['ingest', 'clean', 'tokenize', 'bm25', 'rerank', 'eval']
```

**Explanation:** Storing a `parent` map serves as both the `visited` set and back-pointer table, guaranteeing BFS finds the fewest-hop path (`bm25`, 5 edges) without copying path lists onto the queue.

**Takeaway:** Time $O(V + E)$, Space $O(V)$. Always prefer `deque.popleft()` ($O(1)$) over `list.pop(0)` ($O(n)$) for BFS.
