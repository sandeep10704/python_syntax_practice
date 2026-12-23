# Day 30 — Capstone Mixed Active Recall (End-to-End Engineering Sprints)

> **Focus:** Full-stack active recall tying together Python collections, NumPy broadcasting, Pandas `groupby`/`merge`/`transform`, leakage-free ML pipelines, PyTorch dynamic padding & attention masks, offline hybrid RAG + evaluation, streaming anomaly monitoring, a LangGraph-style state machine router, and a production RAG release gate.  
> **Difficulty Split:** 2 Easy · 5 Medium · 3 Advanced (10 problems)  
> **Runtime:** 100% offline · Pure Python stdlib for Problems 1, 2, 7, 8, 9, 10; Problems 3–6 use `numpy`, `pandas`, `scikit-learn`, and `torch` (zero API keys/downloads)  
> **Target Time:** 75–90 min capstone sprint  
> **Related Notes:** [Collections](../01_Python_Collections/collections_module.md) · [Broadcasting](../02_NumPy/broadcasting.md) · [GroupBy](../03_Pandas/groupby_and_aggregation.md) · [Scikit-Learn Pipeline](../04_Machine_Learning/scikit_learn_pipeline.md) · [Datasets & DataLoaders](../05_Deep_Learning/datasets_and_dataloaders.md) · [LangGraph Basics](../06_Generative_AI/langgraph_basics.md)

---

## Easy

### Problem 1: Telemetry Log Rollup & Latency Percentiles (Collections)

**Problem Statement**  
Given raw API request logs `[(service, route, status_code, latency_ms), ...]`, write `summarize_latencies(events: list[tuple[str, str, int, int]]) -> dict` grouping by `(service, route)` and returning `count`, `error_rate` (`status_code >= 500`, rounded to 2 decimals), `p50_ms`, and `p95_ms` using nearest-rank percentile (`sorted_vals[math.ceil(p * n) - 1]`).

**Input**
```python
events = [
    ("rag", "/query", 200, 120),
    ("rag", "/query", 200, 150),
    ("rag", "/query", 500, 480),
    ("rag", "/query", 200, 180),
    ("rag", "/query", 200, 140),
    ("ingest", "/upload", 200, 90),
    ("ingest", "/upload", 502, 310),
]
summary = summarize_latencies(events)
```

**Expected Output**
```text
('ingest', '/upload'): count=2 error_rate=0.5 p50=90 p95=310
('rag', '/query'): count=5 error_rate=0.2 p50=150 p95=480
```

**Constraints**
- Pure Python stdlib (`collections.defaultdict`, `math`).
- Sort output keys alphabetically by `(service, route)`.
- Nearest-rank index: `max(0, math.ceil(p * n) - 1)`.

<details><summary>Hint</summary>

Store latencies and error counts per `(service, route)` key in `defaultdict`. Sort each latency list once and compute `p50` (`p=0.50`) and `p95` (`p=0.95`).

</details>

---

### Problem 2: Stopword-Filtered Inverted Index (`AND` / `OR` Queries)

**Problem Statement**  
Build a minimal `InvertedIndex` class that indexes `[{"doc_id": str, "text": str}]`, lowercases alphanumeric tokens, strips stopwords `{"the", "a", "an", "of", "to", "in", "is", "for", "and"}`, and supports `search(query: str, mode: str = "AND") -> list[str]` returning sorted matching `doc_id`s.

**Input**
```python
docs = [
    {"doc_id": "d1", "text": "The index for fast vector search is HNSW."},
    {"doc_id": "d2", "text": "Vector databases store embeddings and metadata."},
    {"doc_id": "d3", "text": "Fast lexical search uses an inverted index."},
]
idx = InvertedIndex(docs)
```

**Expected Output**
```text
AND 'the vector search': ['d1']
OR 'hnsw inverted': ['d1', 'd3']
AND 'missing': []
```

**Constraints**
- Pure Python stdlib (`collections.defaultdict`, `re`).
- Filter stopwords from the query as well; if no query terms remain after filtering, return `[]`.
- Raise `ValueError` for modes other than `"AND"` or `"OR"`.

<details><summary>Hint</summary>

For `"AND"`, start with `set.intersection(*posting_sets)`; for `"OR"`, use `set.union(*posting_sets)`. If any query term is absent in `"AND"` mode, return `[]` immediately.

</details>

---

## Medium

### Problem 3: Numerically Stable Row-Wise Masked Softmax (`numpy`)

**Problem Statement**  
Attention layers compute softmax over variable-length padded sequences. Write `masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray` using NumPy broadcasting where `mask` is boolean (`True` = valid token, `False` = padding). Subtract row max over **valid** entries only for numerical stability, zero out masked positions, and safely output all `0.0` for any completely masked row (never `NaN`!).

**Input**
```python
import numpy as np

logits = np.array([
    [1000.0, 1001.0, 9999.0],  # huge values + masked outlier!
    [1.0, 2.0, 3.0],
], dtype=float)
mask = np.array([
    [True, True, False],
    [False, False, False],     # fully masked row
])
probs = masked_softmax(logits, mask)
```

**Expected Output**
```text
row 0: [0.2689, 0.7311, 0.0]
row 1: [0.0, 0.0, 0.0]
```

**Constraints**
- **Requires:** `numpy` (100% offline).
- Zero Python loops — use `np.where`, `keepdims=True`, and broadcasting only.
- Fully masked rows must produce `[0.0, 0.0, 0.0]`, never `NaN` or `inf`.
- Masked outliers (`9999.0`) must NOT affect the row max of valid tokens!

<details><summary>Hint</summary>

Replace masked entries with `-np.inf` before taking `row_max = np.max(masked_logits, axis=1, keepdims=True)`. Replace `-np.inf` row maxes with `0.0` before subtracting, compute `exp = np.where(mask, np.exp(logits - safe_max), 0.0)`, and divide by `np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)`.

</details>

---

### Problem 4: Pandas Feature Table (`merge` + `groupby.transform` + Risk Flags)

**Problem Statement**  
Given `accounts` and `orders` DataFrames, write `build_feature_table(accounts: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame` that:
1. Left-joins `orders` onto `accounts` on `account_id` (filling missing order counts/spend with `0.0`).
2. Aggregates `order_count` and `total_spend` per account.
3. Computes each account's `tier_avg_spend` and `spend_vs_tier_ratio` (`total_spend / tier_avg_spend`, safe against division by zero) using `groupby("tier")["total_spend"].transform("mean")`.
4. Flags `at_risk = (order_count == 0) | (spend_vs_tier_ratio < 0.5)`.
Return sorted by `account_id`.

**Input**
```python
import pandas as pd

accounts = pd.DataFrame([
    {"account_id": "A1", "tier": "pro"},
    {"account_id": "A2", "tier": "pro"},
    {"account_id": "A3", "tier": "free"},
    {"account_id": "A4", "tier": "pro"},
])
orders = pd.DataFrame([
    {"order_id": 1, "account_id": "A1", "amount": 200.0},
    {"order_id": 2, "account_id": "A1", "amount": 100.0},
    {"order_id": 3, "account_id": "A2", "amount": 100.0},
    {"order_id": 4, "account_id": "A3", "amount": 40.0},
])
```

**Expected Output**
```text
A1 | tier=pro  | orders=2 | spend=300.0 | ratio=2.25 | at_risk=False
A2 | tier=pro  | orders=1 | spend=100.0 | ratio=0.75 | at_risk=False
A3 | tier=free | orders=1 | spend=40.0  | ratio=1.00 | at_risk=False
A4 | tier=pro  | orders=0 | spend=0.0   | ratio=0.00 | at_risk=True
```

**Constraints**
- **Requires:** `pandas` (100% offline).
- No chained assignment (`df["col"][mask] = ...`).
- Use `groupby(...).transform("mean")` (not a redundant manual merge).

<details><summary>Hint</summary>

Aggregate `orders` first with `orders.groupby("account_id").agg(order_count=("order_id", "count"), total_spend=("amount", "sum"))`, left-merge onto `accounts`, fillna `0`, then compute `tier_avg_spend` with `.groupby("tier")["total_spend"].transform("mean")`.

</details>

---

### Problem 5: Leakage-Free Chronological ML Pipeline (`scikit-learn`)

**Problem Statement**  
Build `train_leak_free_model(df: pd.DataFrame) -> dict` predicting binary `churned`:
1. Sort chronologically by `event_date` and split **strictly** the first 75% into train and last 25% into test (no random shuffle leakage!).
2. Build a `ColumnTransformer` preprocessing numeric features (`SimpleImputer(strategy="median")` + `StandardScaler()`) and categorical features (`SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`).
3. Wrap preprocessing + `LogisticRegression(max_iter=500, random_state=42)` in a single `sklearn.pipeline.Pipeline` fit **only** on `X_train, y_train`.
4. Return `train_size`, `test_size`, `test_accuracy`, `unseen_category_safe=True`, and `feature_count`.

**Input**
```python
import pandas as pd

rows = [
    ("2026-01-01", 10.0, "us", 0),
    ("2026-01-02", 80.0, "eu", 1),
    ("2026-01-03", None, "us", 0),
    ("2026-01-04", 95.0, "eu", 1),
    ("2026-01-05", 12.0, "us", 0),
    ("2026-01-06", 70.0, "apac", 1),
    ("2026-01-07", 15.0, "latam", 0),  # unseen category in test!
    ("2026-01-08", 85.0, "eu", 1),
]
df = pd.DataFrame(rows, columns=["event_date", "tickets", "region", "churned"])
```

**Expected Output**
```text
train_size: 6
test_size: 2
test_accuracy: 1.0
unseen_category_safe: True
feature_count: 4
```

**Constraints**
- **Requires:** `pandas` + `scikit-learn` (100% offline).
- Never call `fit_transform` on the full dataset before splitting.
- `OneHotEncoder(handle_unknown="ignore")` must handle `"latam"` in test without raising.

<details><summary>Hint</summary>

`df = df.sort_values("event_date").reset_index(drop=True)`. Split at `cut = int(len(df) * 0.75)`. Inside `Pipeline`, combine `("prep", ColumnTransformer(...))` and `("clf", LogisticRegression(...))`.

</details>

---

### Problem 6: Dynamic Padding `collate_fn` & Causal Labels (`torch`)

**Problem Statement**  
Implement a PyTorch DataLoader `collate_token_batch(sequences: list[list[int]], pad_id: int = 0) -> dict[str, torch.Tensor]` that pads variable-length token ID lists to the batch maximum length `T` (NOT a wasteful global max length) and returns:
- `input_ids`: `(B, T)` `torch.long`
- `attention_mask`: `(B, T)` `torch.long` (`1` for real tokens, `0` for padding)
- `labels`: `(B, T)` `torch.long` (copy of `input_ids` with padding positions replaced by `-100`, PyTorch `CrossEntropyLoss`'s `ignore_index`).

**Input**
```python
sequences = [[11, 12, 13, 14], [21, 22]]
batch = collate_token_batch(sequences, pad_id=0)
```

**Expected Output**
```text
shape: (2, 4)
input_ids: [[11, 12, 13, 14], [21, 22, 0, 0]]
attention_mask: [[1, 1, 1, 1], [1, 1, 0, 0]]
labels: [[11, 12, 13, 14], [21, 22, -100, -100]]
```

**Constraints**
- **Requires:** `torch` (100% offline).
- Raise `ValueError` on empty `sequences`.
- Allocate tensors directly with `torch.full` so no slow Python cell-by-cell fill loops are needed.

<details><summary>Hint</summary>

Compute `max_len = max(len(seq) for seq in sequences)`. Initialize `input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)`, `attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)`, and `labels = torch.full((bsz, max_len), -100, dtype=torch.long)`. Copy each `seq` into `[:len(seq)]`.

</details>

---

### Problem 7: End-to-End Offline Mini Hybrid RAG + Evaluation Sprint

**Problem Statement**  
Combine Day 29 skills into one self-contained pure-Python pipeline `run_mini_rag_eval(corpus, queries, k=2) -> dict`:
1. Rank corpus with **BM25-lite** (term overlap count / sqrt(doc_len)) AND **dense cosine similarity** (precomputed vectors).
2. Fuse rankings via **Reciprocal Rank Fusion (RRF, `k=60`)**.
3. Format top-`k` chunks with `[doc_id:c0]` citations and validate a deterministic mock answer's citations.
4. Report macro `hit_at_2`, `mrr`, and `hallucinated_citations`.

**Input**
```python
corpus = [
    {"doc_id": "auth", "text": "OAuth access tokens expire after 60 minutes.", "vec": [0.95, 0.05]},
    {"doc_id": "cache", "text": "Redis cache TTL defaults to 300 seconds.", "vec": [0.10, 0.99]},
    {"doc_id": "rate", "text": "Default API rate limit is 100 requests per second.", "vec": [0.55, 0.83]},
]
eval_queries = [
    {"q": "oauth token expiry", "vec": [0.98, 0.02], "relevant": {"auth"}, "mock_answer": "60 minutes [auth:c0]."},
    {"q": "redis ttl", "vec": [0.05, 0.99], "relevant": {"cache"}, "mock_answer": "300 seconds [cache:c0] [ghost:c9]."},
]
```

**Expected Output**
```text
hit_at_2: 1.0
mrr: 1.0
hallucinated_citations: 1
per_query_top2: [['auth', 'cache'], ['cache', 'auth']]
```

**Constraints**
- Pure Python stdlib (`collections.defaultdict`, `math`, `re`).
- Zero external APIs or dependencies.
- Reuse regex `\[([A-Za-z0-9_-]+:[A-Za-z0-9_-]+)\]` for citation validation.

<details><summary>Hint</summary>

For each query: build `sparse_rank` and `dense_rank`, fuse with RRF, slice `top2`, compute `hit`/`rr` against `relevant`, build `valid_tags = {f"{d}:c0" for d in top2}`, and count `len(cited - valid_tags)`.

</details>

---

## Advanced

### Problem 8: Bounded Min-Heap Streaming Error-Rate Monitor

**Problem Statement**  
Implement `TopKErrorMonitor(window_size: int, min_samples: int, error_threshold: float, top_k: int)` that processes an unbounded stream of `(endpoint, is_error)` events using a bounded `collections.deque(maxlen=window_size)` sliding window while maintaining exact `O(1)` incremental counters (`total`, `errors`) per endpoint. Implement `top_alerts() -> list[tuple[str, float]]` using `heapq.nlargest` returning up to `top_k` endpoints with `total >= min_samples` and `error_rate >= error_threshold` (tie-break endpoint ascending).

**Input**
```python
mon = TopKErrorMonitor(window_size=6, min_samples=2, error_threshold=0.5, top_k=2)
stream = [
    ("/a", True), ("/a", True),     # evicted later!
    ("/b", True), ("/b", False),
    ("/c", True), ("/c", True),
    ("/b", True), ("/d", True),     # pushes /a out of window
]
for ep, is_err in stream:
    mon.record(ep, is_err)
alerts = mon.top_alerts()
```

**Expected Output**
```text
window_len: 6
alerts: [('/c', 1.0), ('/b', 0.6667)]
evicted_a_count: 0
```

**Constraints**
- Pure Python stdlib (`collections.Counter`, `collections.deque`, `heapq`).
- On eviction, decrement counts and delete zero-count keys so memory stays bounded to the active window!
- Break ties alphabetically by `endpoint` ascending.

<details><summary>Hint</summary>

Before appending to a full `deque` (`len(self.window) == self.window.maxlen`), pop the leftmost `(old_ep, old_err)` and decrement `self.totals[old_ep]` (and `self.errors[old_ep]` if `old_err`), popping keys that hit `0`. Use `heapq.nsmallest(top_k, candidates, key=lambda item: (-item[1], item[0]))`.

</details>

---

### Problem 9: LangGraph-Style Deterministic Corrective-RAG State Machine

**Problem Statement**  
Mirror LangGraph's `StateGraph` execution model in pure Python (zero dependencies) using a state dict + node functions + conditional edge routers. Implement `run_corrective_rag(initial_query: str, max_retries: int = 1) -> dict` with nodes:
- `retrieve`: calls offline lookup using `state["query"]` -> populates `state["docs"]`
- `grade_docs`: sets `state["docs_relevant"] = any("oauth" in d.lower() for d in state["docs"])`
- `rewrite_query`: increments `state["retries"]`, appends `" oauth"` to `state["query"]`, loops back to `retrieve`
- `generate_cited`: emits grounded cited answer and ends
- `abstain_fallback`: emits safe refusal when retries exhausted and ends.

Record exact execution order in `state["trace"]`.

**Input**
```python
res_ok = run_corrective_rag("token expiry", max_retries=1)
res_abstain = run_corrective_rag("token expiry", max_retries=0)
```

**Expected Output**
```text
retry_ok trace: ['retrieve', 'grade_docs', 'rewrite_query', 'retrieve', 'grade_docs', 'generate_cited']
retry_ok status: answered | retries=1
abstain trace: ['retrieve', 'grade_docs', 'abstain_fallback']
abstain status: abstained | retries=0
```

**Constraints**
- Pure Python stdlib (`typing.Callable`, `typing.TypedDict`).
- Use a real conditional-edge dispatch loop (`current_node = router(state)` until `END`) — not hard-coded `if/else` calls!
- Offline retriever returns `["Generic cache note."]` unless `"oauth"` appears in query, in which case it returns `["OAuth tokens expire in 60 min [auth:c1]."]`.

<details><summary>Hint</summary>

Model the graph as two dicts: `nodes: dict[str, Callable[[RAGState], RAGState]]` and `edges: dict[str, Callable[[RAGState], str]]` with sentinel `END = "__end__"`. Loop `while node != END: state["trace"].append(node); state = nodes[node](state); node = edges[node](state)`.

</details>

---

### Problem 10: Production RAG Release Gate Checker

**Problem Statement**  
Before promoting a new chunker/embedding index to production, run a deterministic CI release gate. Write `check_release_gate(baseline: dict, candidate: dict) -> dict` verifying:
- **Hard floors/ceilings** on `candidate`:
  - `recall_at_3 >= 0.80`
  - `mrr >= 0.65`
  - `p95_latency_ms <= 250`
  - `hallucination_rate <= 0.02`
- **Regression tolerances** vs `baseline`:
  - `recall_at_3` drop `<= 0.02`
  - `mrr` drop `<= 0.03`
  - `p95_latency_ms` increase `<= 25` ms
  - `hallucination_rate` increase `<= 0.005`

Return `{"decision": "PASS" | "BLOCK", "failed_rules": list[str]}` (sorted).

**Input**
```python
baseline = {"recall_at_3": 0.88, "mrr": 0.72, "p95_latency_ms": 180, "hallucination_rate": 0.01}
cand_pass = {"recall_at_3": 0.87, "mrr": 0.74, "p95_latency_ms": 195, "hallucination_rate": 0.012}
cand_fail = {"recall_at_3": 0.84, "mrr": 0.70, "p95_latency_ms": 220, "hallucination_rate": 0.025}
```

**Expected Output**
```text
cand_pass: decision=PASS failed=[]
cand_fail: decision=BLOCK failed=['hallucination_rate_ceiling', 'hallucination_rate_regression', 'latency_regression', 'recall_regression']
```

**Constraints**
- Pure Python stdlib.
- Use a tiny floating-point tolerance (`1e-9`) when comparing regressions (so `0.88 - 0.86 = 0.020000000000000018` doesn't falsely fail!).
- Check **both** absolute thresholds and relative regressions independently.

<details><summary>Hint</summary>

Check all 8 rules explicitly and append descriptive rule IDs (`"recall_floor"`, `"recall_regression"`, `"mrr_floor"`, `"mrr_regression"`, `"latency_ceiling"`, `"latency_regression"`, `"hallucination_rate_ceiling"`, `"hallucination_rate_regression"`). Set `decision = "PASS" if not failed else "BLOCK"`.

</details>

---

← [Day 29](./day_29.md) | [Check Solutions](./solutions/day_30_solutions.md) | **End of 30-Day Sprint!**
