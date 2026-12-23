# Day 28 Solutions — Embeddings, Dense Retrieval & Vector Store Mechanics

> Back to problems: [day_28.md](../day_28.md) · Prev: [day_27.md](../day_27.md) · Next: [day_29.md](../day_29.md)  
> **Problems 2–10 are pure Python stdlib (directly executed); Problem 1 uses `numpy` (syntax & math verified).**

---

### Solution 1: L2 Normalization & Cosine Similarity Matrix (`numpy`)

```python
import numpy as np


def _l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)


def cosine_sim_matrix(Q: np.ndarray, C: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return _l2_normalize(Q, eps) @ _l2_normalize(C, eps).T


Q = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float)
C = np.array([[2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
S = cosine_sim_matrix(Q, C)
print(np.round(S, 4).tolist())
```

**Output**
```text
[[1.0, 0.7071, 0.0], [0.0, 0.0, 0.0]]
```

**Takeaway:** L2-normalizing corpus vectors once at index time turns every cosine query into a single BLAS dot product (`Q @ C.T`).

---

### Solution 2: Top-`k` Retrieval with Score Threshold & Deterministic Tie-Break

```python
def top_k_search(
    scores: dict[str, float], k: int, score_threshold: float | None = None
) -> list[tuple[str, float]]:
    if k <= 0:
        return []
    eligible = [
        (doc_id, score)
        for doc_id, score in scores.items()
        if score_threshold is None or score >= score_threshold
    ]
    eligible.sort(key=lambda item: (-item[1], item[0]))
    return eligible[:k]


scores = {"d3": 0.82, "d1": 0.91, "d2": 0.82, "d4": 0.45, "d5": 0.70}
print(top_k_search(scores, k=3, score_threshold=0.70))
```

**Output**
```text
[('d1', 0.91), ('d2', 0.82), ('d3', 0.82)]
```

**Takeaway:** Always include a secondary sort key (`doc_id`) — non-deterministic ties cause flaky retrieval evaluation metrics across Python runs or sharded nodes.

---

### Solution 3: Vector Index Memory & Quantization Estimator

```python
import math

MIB = 1024**2


def estimate_index_memory(num_vectors: int, dim: int, hnsw_m: int = 16) -> dict:
    fp32 = num_vectors * dim * 4
    fp16 = num_vectors * dim * 2
    int8 = num_vectors * (dim * 1 + 8)
    binary = num_vectors * math.ceil(dim / 8)
    hnsw_graph = num_vectors * hnsw_m * 2 * 4
    return {
        "fp32_mib": round(fp32 / MIB, 2),
        "fp16_mib": round(fp16 / MIB, 2),
        "int8_mib": round(int8 / MIB, 2),
        "binary_mib": round(binary / MIB, 2),
        "hnsw_graph_mib": round(hnsw_graph / MIB, 2),
        "int8_savings_vs_fp32": round(1.0 - (int8 / fp32), 4),
    }


for k, v in estimate_index_memory(num_vectors=1_000_000, dim=768, hnsw_m=16).items():
    print(f"{k}: {v}")
```

**Output**
```text
fp32_mib: 2929.69
fp16_mib: 1464.84
int8_mib: 740.05
binary_mib: 91.55
hnsw_graph_mib: 122.07
int8_savings_vs_fp32: 0.7474
```

**Takeaway:** Moving 1M 768-d vectors from `fp32` to `int8` drops RAM from ~2.9 GiB to ~0.74 GiB (~75% savings) — usually with <1% recall loss when paired with rescoring.

---

### Solution 4: Maximal Marginal Relevance (MMR) Diversity Selection

```python
import math


def cosine_sim(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def mmr_select(
    query_vec: list[float], candidates: list[dict], k: int, lambda_mult: float = 0.5
) -> list[str]:
    if k <= 0 or not candidates:
        return []
    target = min(k, len(candidates))
    rel = {c["id"]: cosine_sim(query_vec, c["vec"]) for c in candidates}
    by_id = {c["id"]: c["vec"] for c in candidates}
    remaining = [c["id"] for c in candidates]
    selected: list[str] = []

    while len(selected) < target:
        best_id = None
        best_score = -float("inf")
        for cid in remaining:
            redundancy = (
                max(cosine_sim(by_id[cid], by_id[sid]) for sid in selected) if selected else 0.0
            )
            mmr = lambda_mult * rel[cid] - (1.0 - lambda_mult) * redundancy
            if mmr > best_score + 1e-12 or (abs(mmr - best_score) <= 1e-12 and (best_id is None or cid < best_id)):
                best_score = mmr
                best_id = cid
        assert best_id is not None
        selected.append(best_id)
        remaining.remove(best_id)
    return selected


query_vec = [1.0, 0.0, 0.0]
candidates = [
    {"id": "c1", "vec": [0.99, 0.10, 0.00]},
    {"id": "c2", "vec": [0.98, 0.12, 0.00]},
    {"id": "c3", "vec": [0.75, 0.00, 0.66]},
    {"id": "c4", "vec": [0.10, 0.99, 0.00]},
]
print("mmr_0.5:", mmr_select(query_vec, candidates, k=2, lambda_mult=0.5))
print("mmr_1.0:", mmr_select(query_vec, candidates, k=2, lambda_mult=1.0))
```

**Output**
```text
mmr_0.5: ['c1', 'c3']
mmr_1.0: ['c1', 'c2']
```

**Takeaway:** In production RAG, fetch `fetch_k=20` candidates and apply MMR down to `k=5` — it dramatically expands topic coverage without dropping relevance.

---

### Solution 5: Metadata Pre-Filtering vs Post-Filtering Recall Check

```python
import math


def cosine_sim(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return 0.0 if (na == 0.0 or nb == 0.0) else sum(x * y for x, y in zip(a, b)) / (na * nb)


def compare_pre_vs_post_filter(
    corpus: list[dict], query_vec: list[float], tenant: str, k: int = 2
) -> dict:
    scored = sorted(
        [(cosine_sim(query_vec, d["vec"]), d) for d in corpus],
        key=lambda pair: (-pair[0], pair[1]["id"]),
    )
    post_ids = [d["id"] for _, d in scored[:k] if d["tenant"] == tenant]
    pre_ids = [d["id"] for _, d in scored if d["tenant"] == tenant][:k]
    recall = 1.0 if not pre_ids else round(len(post_ids) / len(pre_ids), 4)
    return {
        "post_ids": post_ids,
        "pre_ids": pre_ids,
        "post_recall": recall,
        "wasted_slots": k - len(post_ids),
    }


query_vec = [1.0, 0.0]
corpus = [
    {"id": "a1", "tenant": "acme", "vec": [0.99, 0.01]},
    {"id": "a2", "tenant": "acme", "vec": [0.95, 0.05]},
    {"id": "b1", "tenant": "beta", "vec": [0.90, 0.10]},
    {"id": "b2", "tenant": "beta", "vec": [0.85, 0.15]},
]
for k, v in compare_pre_vs_post_filter(corpus, query_vec, tenant="beta", k=2).items():
    print(f"{k}: {v}")
```

**Output**
```text
post_ids: []
pre_ids: ['b1', 'b2']
post_recall: 0.0
wasted_slots: 2
```

**Takeaway:** For multi-tenant SaaS RAG, always use **pre-filtering** (or dedicated tenant namespaces) — post-filtering fails catastrophically on small tenants.

---

### Solution 6: Idempotent Vector Upsert & Stale Chunk Deletion

```python
def sync_document_chunks(
    store: dict[str, dict], doc_id: str, new_chunks: list[dict]
) -> dict:
    incoming_ids = {c["chunk_id"] for c in new_chunks}
    upserted: list[str] = []
    skipped: list[str] = []

    for ch in new_chunks:
        cid = ch["chunk_id"]
        existing = store.get(cid)
        if existing is not None and existing["content_hash"] == ch["content_hash"]:
            skipped.append(cid)
            continue
        store[cid] = {
            "doc_id": doc_id,
            "content_hash": ch["content_hash"],
            "vector": list(ch["vector"]),
        }
        upserted.append(cid)

    deleted = sorted(
        cid for cid, rec in store.items() if rec["doc_id"] == doc_id and cid not in incoming_ids
    )
    for cid in deleted:
        del store[cid]

    return {"upserted": sorted(upserted), "skipped": sorted(skipped), "deleted": deleted}


store = {
    "d1::c0": {"doc_id": "d1", "content_hash": "aaa", "vector": [1.0, 0.0]},
    "d1::c1": {"doc_id": "d1", "content_hash": "bbb", "vector": [0.0, 1.0]},
    "d1::c2": {"doc_id": "d1", "content_hash": "ccc", "vector": [0.5, 0.5]},
    "d2::c0": {"doc_id": "d2", "content_hash": "zzz", "vector": [0.2, 0.8]},
}
new_chunks = [
    {"chunk_id": "d1::c0", "content_hash": "aaa", "vector": [1.0, 0.0]},
    {"chunk_id": "d1::c1", "content_hash": "BBB_NEW", "vector": [0.1, 0.9]},
    {"chunk_id": "d1::c3", "content_hash": "ddd", "vector": [0.7, 0.7]},
]
res = sync_document_chunks(store, "d1", new_chunks)
for k, v in res.items():
    print(f"{k}: {v}")
print("remaining_store_ids:", sorted(store))
```

**Output**
```text
upserted: ['d1::c1', 'd1::c3']
skipped: ['d1::c0']
deleted: ['d1::c2']
remaining_store_ids: ['d1::c0', 'd1::c1', 'd1::c3', 'd2::c0']
```

**Takeaway:** Always delete stale orphan chunks when a document shrinks — otherwise deleted policy paragraphs haunt search results indefinitely.

---

### Solution 7: Token-Aware Batch Embedding Scheduler

```python
def plan_embedding_batches(
    items: list[dict], max_batch_size: int, max_batch_tokens: int
) -> list[list[dict]]:
    if max_batch_size <= 0 or max_batch_tokens <= 0:
        raise ValueError("Batch limits must be > 0")

    batches: list[list[dict]] = []
    cur_batch: list[dict] = []
    cur_tokens = 0

    for idx, item in enumerate(items):
        tok = item["tokens"]
        if tok > max_batch_tokens:
            raise ValueError(f"Item {item['id']} ({tok} tokens) exceeds max_batch_tokens={max_batch_tokens}")

        if cur_batch and (len(cur_batch) >= max_batch_size or cur_tokens + tok > max_batch_tokens):
            batches.append(cur_batch)
            cur_batch = []
            cur_tokens = 0

        copied = dict(item)
        copied["orig_idx"] = idx
        cur_batch.append(copied)
        cur_tokens += tok

    if cur_batch:
        batches.append(cur_batch)
    return batches


items = [
    {"id": "c0", "tokens": 40},
    {"id": "c1", "tokens": 50},
    {"id": "c2", "tokens": 30},
    {"id": "c3", "tokens": 20},
    {"id": "c4", "tokens": 10},
    {"id": "c5", "tokens": 80},
]
for i, b in enumerate(plan_embedding_batches(items, max_batch_size=3, max_batch_tokens=100)):
    print(f"batch {i}: ids={[x['id'] for x in b]} tokens={sum(x['tokens'] for x in b)}")
```

**Output**
```text
batch 0: ids=['c0', 'c1'] tokens=90
batch 1: ids=['c2', 'c3', 'c4'] tokens=60
batch 2: ids=['c5'] tokens=80
```

**Takeaway:** Batching purely by item count causes `400 Bad Request` spikes whenever a batch happens to contain several long chunks — always enforce both item and token caps.

---

### Solution 8: IVF-Style Centroid Bucketed Search

```python
from collections import defaultdict
import math


def cosine_sim(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return 0.0 if (na == 0.0 or nb == 0.0) else sum(x * y for x, y in zip(a, b)) / (na * nb)


def ivf_search(
    query: list[float],
    corpus: list[dict],
    centroids: dict[str, list[float]],
    nprobe: int = 1,
    k: int = 2,
) -> dict:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for item in corpus:
        best_c = min(
            centroids,
            key=lambda cid: (-cosine_sim(item["vec"], centroids[cid]), cid),
        )
        buckets[best_c].append(item)

    ranked_centroids = sorted(
        centroids,
        key=lambda cid: (-cosine_sim(query, centroids[cid]), cid),
    )
    probed = ranked_centroids[:nprobe]
    candidates = [item for cid in probed for item in buckets[cid]]

    top = sorted(
        candidates,
        key=lambda item: (-cosine_sim(query, item["vec"]), item["id"]),
    )[:k]
    exact = sorted(
        corpus,
        key=lambda item: (-cosine_sim(query, item["vec"]), item["id"]),
    )[:k]
    exact_ids = {x["id"] for x in exact}
    top_ids = [x["id"] for x in top]
    recall = len(set(top_ids) & exact_ids) / len(exact_ids) if exact_ids else 1.0
    return {
        "probed": probed,
        "scanned": len(candidates),
        "top": top_ids,
        "recall": round(recall, 4),
    }


centroids = {"K0": [1.0, 0.0], "K1": [0.0, 1.0]}
corpus = [
    {"id": "v1", "vec": [0.95, 0.31]},
    {"id": "v2", "vec": [0.80, 0.60]},
    {"id": "v3", "vec": [0.60, 0.80]},
    {"id": "v4", "vec": [0.10, 0.99]},
]
query = [0.71, 0.70]
for np_val in (1, 2):
    r = ivf_search(query, corpus, centroids, nprobe=np_val, k=2)
    print(f"nprobe={np_val} -> probed={r['probed']} scanned={r['scanned']} top={r['top']} recall={r['recall']}")
```

**Output**
```text
nprobe=1 -> probed=['K0'] scanned=2 top=['v2', 'v1'] recall=0.5
nprobe=2 -> probed=['K0', 'K1'] scanned=4 top=['v2', 'v3'] recall=1.0
```

**Takeaway:** Raising `nprobe` directly trades latency (more scanned vectors) for recall — the core tuning knob in FAISS IVF and pgvector `ivfflat`.

---

### Solution 9: Near-Duplicate Chunk Clustering via Union-Find

```python
from collections import defaultdict
import math


def cosine_sim(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return 0.0 if (na == 0.0 or nb == 0.0) else sum(x * y for x, y in zip(a, b)) / (na * nb)


def find_near_duplicates(chunks: list[dict], threshold: float = 0.95) -> list[dict]:
    n = len(chunks)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(n):
        for j in range(i + 1, n):
            if cosine_sim(chunks[i]["vec"], chunks[j]["vec"]) >= threshold:
                union(i, j)

    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)

    clusters: list[dict] = []
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        canonical_idx = min(
            idxs,
            key=lambda i: (-len(chunks[i]["text"]), chunks[i]["chunk_id"]),
        )
        canonical_id = chunks[canonical_idx]["chunk_id"]
        members = sorted(chunks[i]["chunk_id"] for i in idxs)
        clusters.append(
            {
                "canonical": canonical_id,
                "members": members,
                "drop": [m for m in members if m != canonical_id],
            }
        )
    clusters.sort(key=lambda c: c["canonical"])
    return clusters


chunks = [
    {"chunk_id": "a", "text": "Reset password via SSO portal.", "vec": [1.0, 0.0, 0.0]},
    {"chunk_id": "b", "text": "Reset your password via the SSO portal.", "vec": [0.99, 0.14, 0.0]},
    {"chunk_id": "c", "text": "Reset password via SSO.", "vec": [0.96, 0.28, 0.0]},
    {"chunk_id": "d", "text": "Billing invoices generate monthly.", "vec": [0.0, 0.0, 1.0]},
]
clusters = find_near_duplicates(chunks, threshold=0.95)
print("num_dup_clusters:", len(clusters))
for i, c in enumerate(clusters):
    print(f"cluster {i}: canonical={c['canonical']} members={c['members']} drop={c['drop']}")
```

**Output**
```text
num_dup_clusters: 1
cluster 0: canonical=b members=['a', 'b', 'c'] drop=['a', 'c']
```

**Takeaway:** Union-Find turns pairwise similarity thresholds into clean transitive equivalence classes — ideal for semantic deduplication of scraped docs.

---

### Solution 10: Mini In-Memory Vector Store Class (`MiniVectorStore`)

```python
import copy
import math


def _cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return 0.0 if (na == 0.0 or nb == 0.0) else sum(x * y for x, y in zip(a, b)) / (na * nb)


class MiniVectorStore:
    def __init__(self) -> None:
        self._records: dict[str, dict] = {}
        self._dim: int | None = None

    def upsert(self, records: list[dict]) -> int:
        for rec in records:
            vec = rec["vector"]
            if self._dim is None:
                self._dim = len(vec)
            elif len(vec) != self._dim:
                raise ValueError(f"Expected dim={self._dim}, got {len(vec)}")
            self._records[rec["id"]] = copy.deepcopy(rec)
        return len(records)

    def delete_by_doc(self, doc_id: str) -> int:
        to_delete = [rid for rid, rec in self._records.items() if rec["doc_id"] == doc_id]
        for rid in to_delete:
            del self._records[rid]
        if not self._records:
            self._dim = None
        return len(to_delete)

    def search(
        self,
        query_vec: list[float],
        k: int = 3,
        filter_meta: dict | None = None,
        score_threshold: float | None = None,
        use_mmr: bool = False,
        lambda_mult: float = 0.5,
    ) -> list[dict]:
        if k <= 0 or not self._records:
            return []
        if self._dim is not None and len(query_vec) != self._dim:
            raise ValueError(f"Query dim {len(query_vec)} != store dim {self._dim}")

        # Pre-filter + score
        candidates: list[tuple[str, float, dict]] = []
        for rid, rec in self._records.items():
            if filter_meta and not all(rec["metadata"].get(fk) == fv for fk, fv in filter_meta.items()):
                continue
            sim = _cosine(query_vec, rec["vector"])
            if score_threshold is not None and sim < score_threshold:
                continue
            candidates.append((rid, sim, rec))

        candidates.sort(key=lambda t: (-t[1], t[0]))
        if not use_mmr:
            out = []
            for rid, sim, rec in candidates[:k]:
                item = copy.deepcopy(rec)
                item["score"] = round(sim, 4)
                out.append(item)
            return out

        selected: list[tuple[str, float, dict]] = []
        remaining = list(candidates)
        target = min(k, len(remaining))
        while len(selected) < target:
            best_idx = 0
            best_mmr = -float("inf")
            for idx, (rid, sim, rec) in enumerate(remaining):
                red = max(_cosine(rec["vector"], s[2]["vector"]) for s in selected) if selected else 0.0
                mmr = lambda_mult * sim - (1.0 - lambda_mult) * red
                if mmr > best_mmr + 1e-12 or (abs(mmr - best_mmr) <= 1e-12 and rid < remaining[best_idx][0]):
                    best_mmr = mmr
                    best_idx = idx
            selected.append(remaining.pop(best_idx))

        return [{**copy.deepcopy(rec), "score": round(sim, 4)} for _, sim, rec in selected]

    def stats(self) -> dict:
        return {
            "num_vectors": len(self._records),
            "num_docs": len({r["doc_id"] for r in self._records.values()}),
            "dim": self._dim,
        }

    def to_dict(self) -> dict:
        return {"dim": self._dim, "records": copy.deepcopy(self._records)}

    @classmethod
    def from_dict(cls, data: dict) -> "MiniVectorStore":
        store = cls()
        store._dim = data["dim"]
        store._records = copy.deepcopy(data["records"])
        return store


store = MiniVectorStore()
store.upsert(
    [
        {"id": "c1", "doc_id": "d1", "text": "HNSW graphs", "vector": [1.0, 0.0, 0.0], "metadata": {"team": "search"}},
        {"id": "c2", "doc_id": "d1", "text": "HNSW index", "vector": [0.99, 0.1, 0.0], "metadata": {"team": "search"}},
        {"id": "c3", "doc_id": "d2", "text": "Cosine metric", "vector": [0.8, 0.0, 0.6], "metadata": {"team": "search"}},
        {"id": "c4", "doc_id": "d3", "text": "Payroll FAQ", "vector": [0.95, 0.0, 0.05], "metadata": {"team": "hr"}},
    ]
)
hits = store.search([1.0, 0.0, 0.0], k=2, filter_meta={"team": "search"}, use_mmr=True, lambda_mult=0.3)
deleted = store.delete_by_doc("d3")
reloaded = MiniVectorStore.from_dict(store.to_dict())
print("hits:", [h["id"] for h in hits])
print("deleted_d3:", deleted)
print("reloaded_stats:", reloaded.stats())
```

**Output**
```text
hits: ['c1', 'c3']
deleted_d3: 1
reloaded_stats: {'num_vectors': 3, 'num_docs': 2, 'dim': 3}
```

**Takeaway:** Building a 70-line vector store demystifies Chroma/Qdrant/Pinecone — pre-filtering, MMR, dimension checks, and upsert/delete semantics all become second nature.
