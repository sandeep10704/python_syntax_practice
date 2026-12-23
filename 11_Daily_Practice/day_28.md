# Day 28 — Embeddings, Dense Retrieval & Vector Store Mechanics

> **Focus:** Mastering vector-search internals from scratch — L2 normalization, cosine similarity matrices, thresholding, quantization memory math, MMR diversity, pre- vs post-filtering, idempotent upserts, token-aware embedding batching, IVF bucketing, near-duplicate clustering, and a mini vector store class.  
> **Difficulty Split:** 3 Easy · 4 Medium · 3 Advanced (10 problems)  
> **Runtime:** 100% offline · Pure Python stdlib (Problem 1 uses `numpy` — zero API keys/downloads)  
> **Target Time:** 55–70 min active recall  
> **Related Notes:** [Embeddings](../06_Generative_AI/embeddings.md) · [Vector Databases](../06_Generative_AI/vector_databases.md) · [Retrievers](../06_Generative_AI/retrievers.md)

---

## Easy

### Problem 1: L2 Normalization & Cosine Similarity Matrix (`numpy`)

**Problem Statement**  
Given a query matrix `Q` of shape `(m, d)` and a corpus matrix `C` of shape `(n, d)`, write `cosine_sim_matrix(Q: np.ndarray, C: np.ndarray, eps: float = 1e-12) -> np.ndarray` returning the `(m, n)` matrix of pairwise cosine similarities without dividing by zero on all-zero vectors.

**Input**
```python
import numpy as np

Q = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float)
C = np.array([[2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
S = cosine_sim_matrix(Q, C)
```

**Expected Output**
```text
[[1.0, 0.7071, 0.0], [0.0, 0.0, 0.0]]
```

**Constraints**
- **Requires:** `numpy` (100% offline, zero downloads).
- Vectorized matrix multiplication only (`Q_norm @ C_norm.T`) — no nested Python loops.
- Guard zero-norm rows via `np.maximum(norms, eps)` so zero vectors produce `0.0`, never `NaN`.
- Round displayed values to 4 decimal places.

<details><summary>Hint</summary>

`norm = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), eps)`, then return `norm(Q) @ norm(C).T`.

</details>

---

### Problem 2: Top-`k` Retrieval with Score Threshold & Deterministic Tie-Break

**Problem Statement**  
Write `top_k_search(scores: dict[str, float], k: int, score_threshold: float | None = None) -> list[tuple[str, float]]` that drops candidates strictly below `score_threshold` (if provided), sorts descending by score with deterministic tie-breaking by `doc_id` ascending, and returns at most `k` tuples.

**Input**
```python
scores = {"d3": 0.82, "d1": 0.91, "d2": 0.82, "d4": 0.45, "d5": 0.70}
res = top_k_search(scores, k=3, score_threshold=0.70)
```

**Expected Output**
```text
[('d1', 0.91), ('d2', 0.82), ('d3', 0.82)]
```

**Constraints**
- Pure Python stdlib.
- Threshold check is inclusive (`score >= score_threshold`).
- If `k <= 0`, return `[]`.
- Tie-break equal scores alphabetically by `doc_id` ascending.

<details><summary>Hint</summary>

Filter first (`if score_threshold is None or s >= score_threshold`), sort with `key=lambda item: (-item[1], item[0])`, and slice `[:k]`.

</details>

---

### Problem 3: Vector Index Memory & Quantization Estimator

**Problem Statement**  
Before provisioning a vector database node, estimate RAM usage across quantization schemes. Write `estimate_index_memory(num_vectors: int, dim: int, hnsw_m: int = 16) -> dict` computing raw vector MiB (`bytes / 1024**2`) for:
- `fp32`: `4` bytes/dim
- `fp16`: `2` bytes/dim
- `int8`: `1` byte/dim + `8` bytes/vector (`scale` float32 + `offset` float32)
- `binary`: `ceil(dim / 8)` bytes/vector
Plus `hnsw_graph_mib` using `hnsw_m * 2 * 4` bytes/vector (bidirectional uint32 neighbor pointers) and `int8_savings_vs_fp32` ratio (`1 - int8 / fp32`).

**Input**
```python
mem = estimate_index_memory(num_vectors=1_000_000, dim=768, hnsw_m=16)
```

**Expected Output**
```text
fp32_mib: 2929.69
fp16_mib: 1464.84
int8_mib: 740.05
binary_mib: 91.55
hnsw_graph_mib: 122.07
int8_savings_vs_fp32: 0.7474
```

**Constraints**
- Pure Python stdlib (`math`).
- Divide by `1024 ** 2` (binary MiB, not decimal MB).
- Round MiB values to 2 decimals and `int8_savings_vs_fp32` to 4 decimals.

<details><summary>Hint</summary>

For `binary`, bytes per vector is `math.ceil(dim / 8)`. Total bytes for `int8` is `num_vectors * (dim * 1 + 8)`. Compute savings ratio on unrounded values before rounding.

</details>

---

## Medium

### Problem 4: Maximal Marginal Relevance (MMR) Diversity Selection

**Problem Statement**  
Top-`k` cosine search often returns `k` near-identical paraphrases. Implement `mmr_select(query_vec: list[float], candidates: list[dict], k: int, lambda_mult: float = 0.5) -> list[str]` using pure Python cosine similarity. At each step pick the unselected candidate maximizing:

$$\text{MMR}(d) = \lambda \cdot \text{sim}(d, q) - (1 - \lambda) \cdot \max_{s \in S} \text{sim}(d, s)$$

On step 1 (when `S` is empty), pick the candidate with highest `sim(d, q)`. Tie-break by `id` ascending.

**Input**
```python
query_vec = [1.0, 0.0, 0.0]
candidates = [
    {"id": "c1", "vec": [0.99, 0.10, 0.00]},
    {"id": "c2", "vec": [0.98, 0.12, 0.00]},  # near-dup of c1
    {"id": "c3", "vec": [0.75, 0.00, 0.66]},  # diverse & relevant
    {"id": "c4", "vec": [0.10, 0.99, 0.00]},  # unrelated
]
picked = mmr_select(query_vec, candidates, k=2, lambda_mult=0.5)
```

**Expected Output**
```text
mmr_0.5: ['c1', 'c3']
mmr_1.0: ['c1', 'c2']
```

**Constraints**
- Pure Python stdlib (`math`).
- `lambda_mult=1.0` must reduce to pure relevance ranking (`['c1', 'c2']`).
- Guard zero-norm vectors when computing cosine similarity.
- Return at most `min(k, len(candidates))` IDs.

<details><summary>Hint</summary>

Precompute `rel[i] = cosine(query_vec, c["vec"])`. Loop `while len(selected) < target`: score each remaining candidate by `lambda_mult * rel[i] - (1 - lambda_mult) * (max(cosine(c_i, c_s) for s in selected) if selected else 0.0)`.

</details>

---

### Problem 5: Metadata Pre-Filtering vs Post-Filtering Recall Check

**Problem Statement**  
Post-filtering (`search top-k globally, then apply metadata filter`) silently drops results when a tenant owns only a small slice of the index. Write `compare_pre_vs_post_filter(corpus: list[dict], query_vec: list[float], tenant: str, k: int = 2) -> dict` returning:
- `post_ids`: top-`k` globally filtered afterwards to `tenant`
- `pre_ids`: filtered to `tenant` first, then top-`k`
- `post_recall`: `len(post_ids) / len(pre_ids)` (or `1.0` if `pre_ids` is empty)
- `wasted_slots`: `k - len(post_ids)`

**Input**
```python
query_vec = [1.0, 0.0]
corpus = [
    {"id": "a1", "tenant": "acme", "vec": [0.99, 0.01]},
    {"id": "a2", "tenant": "acme", "vec": [0.95, 0.05]},
    {"id": "b1", "tenant": "beta", "vec": [0.90, 0.10]},
    {"id": "b2", "tenant": "beta", "vec": [0.85, 0.15]},
]
report = compare_pre_vs_post_filter(corpus, query_vec, tenant="beta", k=2)
```

**Expected Output**
```text
post_ids: []
pre_ids: ['b1', 'b2']
post_recall: 0.0
wasted_slots: 2
```

**Constraints**
- Pure Python stdlib (`math`).
- Sort ties by `(-score, doc["id"])`.
- Use cosine similarity for scoring.

<details><summary>Hint</summary>

Compute `(score, doc)` for every item, sort descending. `post_ids` slices `[:k]` *before* checking `doc["tenant"] == tenant`; `pre_ids` checks `tenant` *before* slicing `[:k]`.

</details>

---

### Problem 6: Idempotent Vector Upsert & Stale Chunk Deletion

**Problem Statement**  
Simulate a vector store sync engine that minimizes wasted embedding calls. Write `sync_document_chunks(store: dict[str, dict], doc_id: str, new_chunks: list[dict]) -> dict` where `store` maps `chunk_id -> {"doc_id": str, "content_hash": str, "vector": list[float]}` and each entry in `new_chunks` has `{"chunk_id": str, "content_hash": str, "vector": list[float]}`:
- If `chunk_id` already exists with the **same** `content_hash`, skip writing (`skipped`).
- Otherwise insert/overwrite (`upserted`).
- Any existing chunk in `store` belonging to `doc_id` whose `chunk_id` is absent from `new_chunks` must be deleted (`deleted`).

Return sorted ID lists for `upserted`, `skipped`, and `deleted` (mutating `store` in place).

**Input**
```python
store = {
    "d1::c0": {"doc_id": "d1", "content_hash": "aaa", "vector": [1.0, 0.0]},
    "d1::c1": {"doc_id": "d1", "content_hash": "bbb", "vector": [0.0, 1.0]},
    "d1::c2": {"doc_id": "d1", "content_hash": "ccc", "vector": [0.5, 0.5]},
    "d2::c0": {"doc_id": "d2", "content_hash": "zzz", "vector": [0.2, 0.8]},
}
new_chunks = [
    {"chunk_id": "d1::c0", "content_hash": "aaa", "vector": [1.0, 0.0]},  # unchanged
    {"chunk_id": "d1::c1", "content_hash": "BBB_NEW", "vector": [0.1, 0.9]},  # changed
    {"chunk_id": "d1::c3", "content_hash": "ddd", "vector": [0.7, 0.7]},  # new
]
```

**Expected Output**
```text
upserted: ['d1::c1', 'd1::c3']
skipped: ['d1::c0']
deleted: ['d1::c2']
remaining_store_ids: ['d1::c0', 'd1::c1', 'd1::c3', 'd2::c0']
```

**Constraints**
- Pure Python stdlib.
- Never touch chunks belonging to other `doc_id`s (`d2::c0` must survive!).
- Deleting a document is simply calling `sync_document_chunks(store, doc_id, [])`.

<details><summary>Hint</summary>

Track `incoming_ids = {c["chunk_id"] for c in new_chunks}`. First classify each incoming chunk into `skipped` vs `upserted`. Then find `[cid for cid, rec in store.items() if rec["doc_id"] == doc_id and cid not in incoming_ids]` and delete them.

</details>

---

### Problem 7: Token-Aware Batch Embedding Scheduler

**Problem Statement**  
Embedding APIs enforce both a **max items per batch** limit and a **max total tokens per batch** limit. Write `plan_embedding_batches(items: list[dict], max_batch_size: int, max_batch_tokens: int) -> list[list[dict]]` that greedily packs items in input order (preserving `orig_idx` on each item) so no batch exceeds either limit. Raise `ValueError` if any single item exceeds `max_batch_tokens`.

**Input**
```python
items = [
    {"id": "c0", "tokens": 40},
    {"id": "c1", "tokens": 50},
    {"id": "c2", "tokens": 30},
    {"id": "c3", "tokens": 20},
    {"id": "c4", "tokens": 10},
    {"id": "c5", "tokens": 80},
]
batches = plan_embedding_batches(items, max_batch_size=3, max_batch_tokens=100)
```

**Expected Output**
```text
batch 0: ids=['c0', 'c1'] tokens=90
batch 1: ids=['c2', 'c3', 'c4'] tokens=60
batch 2: ids=['c5'] tokens=80
```

**Constraints**
- Pure Python stdlib.
- Do not mutate input dicts; attach `"orig_idx": i` on copied dicts inside batches.
- Respect both `len(cur) < max_batch_size` and `cur_tokens + item["tokens"] <= max_batch_tokens`.

<details><summary>Hint</summary>

Track `cur_batch`, `cur_tokens`. If `item["tokens"] > max_batch_tokens`, raise `ValueError`. If adding `item` would exceed either cap, flush `cur_batch` and start a new one.

</details>

---

## Advanced

### Problem 8: IVF-Style Centroid Bucketed Search

**Problem Statement**  
Brute-force search scans all `N` vectors. Implement a tiny Inverted File (IVF) index:
`ivf_search(query: list[float], corpus: list[dict], centroids: dict[str, list[float]], nprobe: int = 1, k: int = 2) -> dict`
1. Assign each corpus vector to its nearest centroid by cosine similarity (tie-break centroid ID ascending).
2. Given `query`, probe only the `nprobe` closest centroids.
3. Return `top_k` results from probed buckets, `candidates_scanned`, and `recall_vs_exact` (overlap fraction with brute-force top-`k`).

**Input**
```python
centroids = {"K0": [1.0, 0.0], "K1": [0.0, 1.0]}
corpus = [
    {"id": "v1", "vec": [0.95, 0.31]},
    {"id": "v2", "vec": [0.80, 0.60]},
    {"id": "v3", "vec": [0.60, 0.80]},
    {"id": "v4", "vec": [0.10, 0.99]},
]
query = [0.71, 0.70]
```

**Expected Output**
```text
nprobe=1 -> probed=['K0'] scanned=2 top=['v2', 'v1'] recall=0.5
nprobe=2 -> probed=['K0', 'K1'] scanned=4 top=['v2', 'v3'] recall=1.0
```

**Constraints**
- Pure Python stdlib (`collections.defaultdict`, `math`).
- Show how `nprobe=1` misses a true neighbor (`v3`) sitting across the Voronoi boundary!
- Sort ties deterministically by `(-score, id)`.

<details><summary>Hint</summary>

Build `buckets: dict[str, list[dict]]`. Rank centroids against `query`, pick `probed = [cid for cid, _ in ranked_centroids[:nprobe]]`, union their buckets, score only those candidates, and compare `top_k` IDs against brute-force `top_k` IDs.

</details>

---

### Problem 9: Near-Duplicate Chunk Clustering via Union-Find

**Problem Statement**  
Near-duplicate chunks (differing only by a typo or footer date) waste index space and crowd MMR. Write `find_near_duplicates(chunks: list[dict], threshold: float = 0.95) -> list[dict]` that finds all pairs with cosine similarity `>= threshold`, clusters transitively connected chunks with Union-Find (disjoint set), ignores singleton clusters, and for each duplicate cluster picks one canonical chunk (longest `text`, tie-break smallest `chunk_id`).

**Input**
```python
chunks = [
    {"chunk_id": "a", "text": "Reset password via SSO portal.", "vec": [1.0, 0.0, 0.0]},
    {"chunk_id": "b", "text": "Reset your password via the SSO portal.", "vec": [0.99, 0.14, 0.0]},
    {"chunk_id": "c", "text": "Reset password via SSO.", "vec": [0.96, 0.28, 0.0]},
    {"chunk_id": "d", "text": "Billing invoices generate monthly.", "vec": [0.0, 0.0, 1.0]},
]
clusters = find_near_duplicates(chunks, threshold=0.95)
```

**Expected Output**
```text
num_dup_clusters: 1
cluster 0: canonical=b members=['a', 'b', 'c'] drop=['a', 'c']
```

**Constraints**
- Pure Python stdlib (`collections.defaultdict`, `math`).
- Only check upper-triangular pairs `i < j`.
- Implement path-compressed `find(x)` and `union(x, y)`.
- Sort cluster `members` and `drop` alphabetically; sort clusters by `canonical`.

<details><summary>Hint</summary>

Check `cosine(chunks[i]["vec"], chunks[j]["vec"]) >= threshold` for `0 <= i < j < n`. Group indices by `find(i)`. Keep groups with `len(g) > 1`, pick `canonical = min(g, key=lambda idx: (-len(chunks[idx]["text"]), chunks[idx]["chunk_id"]))`.

</details>

---

### Problem 10: Mini In-Memory Vector Store Class (`MiniVectorStore`)

**Problem Statement**  
Assemble everything from Day 28 into a clean, serializable `MiniVectorStore` class supporting:
- `upsert(records: list[dict]) -> int` (each record has `id`, `doc_id`, `text`, `vector`, `metadata`)
- `delete_by_doc(doc_id: str) -> int` (returns deleted count)
- `search(query_vec: list[float], k: int = 3, filter_meta: dict | None = None, score_threshold: float | None = None, use_mmr: bool = False, lambda_mult: float = 0.5) -> list[dict]`
- `stats() -> dict` (`num_vectors`, `num_docs`, `dim`)
- `to_dict()` / `from_dict(data)` round-trip snapshot persistence via JSON.

**Input**
```python
store = MiniVectorStore()
store.upsert([
    {"id": "c1", "doc_id": "d1", "text": "HNSW graphs", "vector": [1.0, 0.0, 0.0], "metadata": {"team": "search"}},
    {"id": "c2", "doc_id": "d1", "text": "HNSW index", "vector": [0.99, 0.1, 0.0], "metadata": {"team": "search"}},
    {"id": "c3", "doc_id": "d2", "text": "Cosine metric", "vector": [0.8, 0.0, 0.6], "metadata": {"team": "search"}},
    {"id": "c4", "doc_id": "d3", "text": "Payroll FAQ", "vector": [0.95, 0.0, 0.05], "metadata": {"team": "hr"}},
])
hits = store.search([1.0, 0.0, 0.0], k=2, filter_meta={"team": "search"}, use_mmr=True, lambda_mult=0.3)
deleted = store.delete_by_doc("d3")
reloaded = MiniVectorStore.from_dict(store.to_dict())
```

**Expected Output**
```text
hits: ['c1', 'c3']
deleted_d3: 1
reloaded_stats: {'num_vectors': 3, 'num_docs': 2, 'dim': 3}
```

**Constraints**
- Pure Python stdlib (`copy`, `json`, `math`).
- Validate vector dimension consistency on `upsert` (raise `ValueError` on mismatch).
- `filter_meta` uses exact key-value matching applied as **pre-filtering**.
- `to_dict()` must be JSON-serializable via `json.dumps`.

<details><summary>Hint</summary>

Store records in `self._records: dict[str, dict]`. Implement `search` cleanly as: pre-filter -> compute cosine similarities -> apply `score_threshold` -> either take top-`k` or run greedy MMR selection -> return shallow copies with `"score"` attached.

</details>

---

← [Day 27](./day_27.md) | [Check Solutions](./solutions/day_28_solutions.md) | [Day 29](./day_29.md) →
