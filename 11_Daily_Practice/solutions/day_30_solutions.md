# Day 30 Solutions — Capstone Mixed Active Recall

> Back to problems: [day_30.md](../day_30.md) · Prev: [day_29.md](../day_29.md)  
> **Problems 1, 2, 7, 8, 9, 10 are pure Python stdlib (directly executed); Problems 3–6 use `numpy`, `pandas`, `scikit-learn`, and `torch` (syntax & math verified).**

---

### Solution 1: Telemetry Log Rollup & Latency Percentiles (Collections)

```python
from collections import defaultdict
import math


def _percentile(sorted_vals: list[int], p: float) -> int:
    idx = max(0, math.ceil(p * len(sorted_vals)) - 1)
    return sorted_vals[idx]


def summarize_latencies(events: list[tuple[str, str, int, int]]) -> dict:
    latencies: dict[tuple[str, str], list[int]] = defaultdict(list)
    errors: dict[tuple[str, str], int] = defaultdict(int)

    for service, route, status_code, latency_ms in events:
        key = (service, route)
        latencies[key].append(latency_ms)
        if status_code >= 500:
            errors[key] += 1

    summary: dict[tuple[str, str], dict] = {}
    for key in sorted(latencies):
        vals = sorted(latencies[key])
        count = len(vals)
        summary[key] = {
            "count": count,
            "error_rate": round(errors[key] / count, 2),
            "p50_ms": _percentile(vals, 0.50),
            "p95_ms": _percentile(vals, 0.95),
        }
    return summary


events = [
    ("rag", "/query", 200, 120),
    ("rag", "/query", 200, 150),
    ("rag", "/query", 500, 480),
    ("rag", "/query", 200, 180),
    ("rag", "/query", 200, 140),
    ("ingest", "/upload", 200, 90),
    ("ingest", "/upload", 502, 310),
]
for k, v in summarize_latencies(events).items():
    print(f"{k}: count={v['count']} error_rate={v['error_rate']} p50={v['p50_ms']} p95={v['p95_ms']}")
```

**Output**
```text
('ingest', '/upload'): count=2 error_rate=0.5 p50=90 p95=310
('rag', '/query'): count=5 error_rate=0.2 p50=150 p95=480
```

**Takeaway:** Tuple keys like `(service, route)` are hashable and cleanly eliminate nested `dict[service][route]` boilerplate.

---

### Solution 2: Stopword-Filtered Inverted Index (`AND` / `OR` Queries)

```python
from collections import defaultdict
import re

STOPWORDS = {"the", "a", "an", "of", "to", "in", "is", "for", "and"}


def _tokenize(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if tok not in STOPWORDS]


class InvertedIndex:
    def __init__(self, docs: list[dict]) -> None:
        self._postings: dict[str, set[str]] = defaultdict(set)
        for doc in docs:
            for tok in _tokenize(doc["text"]):
                self._postings[tok].add(doc["doc_id"])

    def search(self, query: str, mode: str = "AND") -> list[str]:
        if mode not in ("AND", "OR"):
            raise ValueError(f"Unsupported mode: {mode}")
        terms = _tokenize(query)
        if not terms:
            return []
        sets = [self._postings.get(t, set()) for t in terms]
        matched = set.intersection(*sets) if mode == "AND" else set.union(*sets)
        return sorted(matched)


docs = [
    {"doc_id": "d1", "text": "The index for fast vector search is HNSW."},
    {"doc_id": "d2", "text": "Vector databases store embeddings and metadata."},
    {"doc_id": "d3", "text": "Fast lexical search uses an inverted index."},
]
idx = InvertedIndex(docs)
print("AND 'the vector search':", idx.search("the vector search", mode="AND"))
print("OR 'hnsw inverted':", idx.search("hnsw inverted", mode="OR"))
print("AND 'missing':", idx.search("missing", mode="AND"))
```

**Output**
```text
AND 'the vector search': ['d1']
OR 'hnsw inverted': ['d1', 'd3']
AND 'missing': []
```

**Takeaway:** An inverted index turns `O(N)` full-corpus scans into `O(postings)` set intersections — the exact data structure backing Elasticsearch and OpenSearch.

---

### Solution 3: Numerically Stable Row-Wise Masked Softmax (`numpy`)

```python
import numpy as np


def masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    masked_logits = np.where(mask, logits, -np.inf)
    row_max = np.max(masked_logits, axis=1, keepdims=True)
    safe_max = np.where(np.isfinite(row_max), row_max, 0.0)
    shifted = np.where(mask, logits - safe_max, 0.0)
    exp = np.where(mask, np.exp(shifted), 0.0)
    denom = np.sum(exp, axis=1, keepdims=True)
    return np.where(denom > 0.0, exp / np.maximum(denom, 1e-12), 0.0)


logits = np.array(
    [
        [1000.0, 1001.0, 9999.0],
        [1.0, 2.0, 3.0],
    ],
    dtype=float,
)
mask = np.array(
    [
        [True, True, False],
        [False, False, False],
    ]
)
probs = masked_softmax(logits, mask)
for i, row in enumerate(probs):
    print(f"row {i}: {np.round(row, 4).tolist()}")
```

**Output**
```text
row 0: [0.2689, 0.7311, 0.0]
row 1: [0.0, 0.0, 0.0]
```

**Takeaway:** Masking *before* `np.max` prevents padded outliers from poisoning the shift, and guarding `np.isfinite(row_max)` eliminates `NaN` gradients on empty/all-padded rows.

---

### Solution 4: Pandas Feature Table (`merge` + `groupby.transform` + Risk Flags)

```python
import pandas as pd


def build_feature_table(accounts: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    agg = (
        orders.groupby("account_id", as_index=False)
        .agg(order_count=("order_id", "count"), total_spend=("amount", "sum"))
    )
    df = accounts.merge(agg, on="account_id", how="left")
    df["order_count"] = df["order_count"].fillna(0).astype(int)
    df["total_spend"] = df["total_spend"].fillna(0.0)
    df["tier_avg_spend"] = df.groupby("tier")["total_spend"].transform("mean")
    df["spend_vs_tier_ratio"] = (
        df["total_spend"] / df["tier_avg_spend"].replace(0.0, pd.NA)
    ).fillna(0.0)
    df["at_risk"] = (df["order_count"] == 0) | (df["spend_vs_tier_ratio"] < 0.5)
    return df.sort_values("account_id").reset_index(drop=True)


accounts = pd.DataFrame(
    [
        {"account_id": "A1", "tier": "pro"},
        {"account_id": "A2", "tier": "pro"},
        {"account_id": "A3", "tier": "free"},
        {"account_id": "A4", "tier": "pro"},
    ]
)
orders = pd.DataFrame(
    [
        {"order_id": 1, "account_id": "A1", "amount": 200.0},
        {"order_id": 2, "account_id": "A1", "amount": 100.0},
        {"order_id": 3, "account_id": "A2", "amount": 100.0},
        {"order_id": 4, "account_id": "A3", "amount": 40.0},
    ]
)
ft = build_feature_table(accounts, orders)
for _, r in ft.iterrows():
    print(
        f"{r['account_id']} | tier={r['tier']:<4} | orders={r['order_count']} "
        f"| spend={r['total_spend']:<5} | ratio={r['spend_vs_tier_ratio']:.2f} | at_risk={r['at_risk']}"
    )
```

**Output**
```text
A1 | tier=pro  | orders=2 | spend=300.0 | ratio=2.25 | at_risk=False
A2 | tier=pro  | orders=1 | spend=100.0 | ratio=0.75 | at_risk=False
A3 | tier=free | orders=1 | spend=40.0  | ratio=1.00 | at_risk=False
A4 | tier=pro  | orders=0 | spend=0.0   | ratio=0.00 | at_risk=True
```

**Takeaway:** `groupby().transform()` broadcasts group statistics back to row level cleanly without losing rows or triggering extra merges.

---

### Solution 5: Leakage-Free Chronological ML Pipeline (`scikit-learn`)

```python
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def train_leak_free_model(df: pd.DataFrame) -> dict:
    ordered = df.sort_values("event_date").reset_index(drop=True)
    cut = int(len(ordered) * 0.75)
    train_df = ordered.iloc[:cut]
    test_df = ordered.iloc[cut:]

    num_cols = ["tickets"]
    cat_cols = ["region"]
    X_train = train_df[num_cols + cat_cols]
    y_train = train_df["churned"]
    X_test = test_df[num_cols + cat_cols]
    y_test = test_df["churned"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    model = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    feature_count = len(model.named_steps["prep"].get_feature_names_out())
    return {
        "train_size": len(train_df),
        "test_size": len(test_df),
        "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "unseen_category_safe": True,
        "feature_count": int(feature_count),
    }


rows = [
    ("2026-01-01", 10.0, "us", 0),
    ("2026-01-02", 80.0, "eu", 1),
    ("2026-01-03", None, "us", 0),
    ("2026-01-04", 95.0, "eu", 1),
    ("2026-01-05", 12.0, "us", 0),
    ("2026-01-06", 70.0, "apac", 1),
    ("2026-01-07", 15.0, "latam", 0),
    ("2026-01-08", 85.0, "eu", 1),
]
df = pd.DataFrame(rows, columns=["event_date", "tickets", "region", "churned"])
for k, v in train_leak_free_model(df).items():
    print(f"{k}: {v}")
```

**Output**
```text
train_size: 6
test_size: 2
test_accuracy: 1.0
unseen_category_safe: True
feature_count: 4
```

**Takeaway:** Putting imputers, scalers, and encoders *inside* `Pipeline` guarantees zero train/test leakage and makes serving identical to training.

---

### Solution 6: Dynamic Padding `collate_fn` & Causal Labels (`torch`)

```python
import torch


def collate_token_batch(
    sequences: list[list[int]], pad_id: int = 0
) -> dict[str, torch.Tensor]:
    if not sequences:
        raise ValueError("sequences must be non-empty")
    bsz = len(sequences)
    max_len = max(len(seq) for seq in sequences)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for row, seq in enumerate(sequences):
        n = len(seq)
        t_seq = torch.tensor(seq, dtype=torch.long)
        input_ids[row, :n] = t_seq
        attention_mask[row, :n] = 1
        labels[row, :n] = t_seq

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


sequences = [[11, 12, 13, 14], [21, 22]]
batch = collate_token_batch(sequences, pad_id=0)
print("shape:", tuple(batch["input_ids"].shape))
print("input_ids:", batch["input_ids"].tolist())
print("attention_mask:", batch["attention_mask"].tolist())
print("labels:", batch["labels"].tolist())
```

**Output**
```text
shape: (2, 4)
input_ids: [[11, 12, 13, 14], [21, 22, 0, 0]]
attention_mask: [[1, 1, 1, 1], [1, 1, 0, 0]]
labels: [[11, 12, 13, 14], [21, 22, -100, -100]]
```

**Takeaway:** Setting padding labels to `-100` prevents `CrossEntropyLoss` from rewarding the model for predicting pad tokens and skewing batch loss averages.

---

### Solution 7: End-to-End Offline Mini Hybrid RAG + Evaluation Sprint

```python
from collections import defaultdict
import math
import re

TAG_RE = re.compile(r"\[([A-Za-z0-9_-]+:[A-Za-z0-9_-]+)\]")


def _toks(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _cos(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return 0.0 if (na == 0.0 or nb == 0.0) else sum(x * y for x, y in zip(a, b)) / (na * nb)


def _rrf(ranked_lists: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for lst in ranked_lists:
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda t: (-t[1], t[0]))]


def run_mini_rag_eval(corpus: list[dict], queries: list[dict], k: int = 2) -> dict:
    hits = rrs = 0.0
    hallucinated = 0
    per_query_top: list[list[str]] = []

    for row in queries:
        q_toks = _toks(row["q"])
        sparse = sorted(
            corpus,
            key=lambda d: (
                -(len(q_toks & _toks(d["text"])) / max(1.0, math.sqrt(len(_toks(d["text"]))))),
                d["doc_id"],
            ),
        )
        dense = sorted(
            corpus,
            key=lambda d: (-_cos(row["vec"], d["vec"]), d["doc_id"]),
        )
        fused = _rrf([[d["doc_id"] for d in sparse], [d["doc_id"] for d in dense]], k=60)[:k]
        per_query_top.append(fused)

        rel = row["relevant"]
        hits += 1.0 if set(fused) & rel else 0.0
        rrs += next((1.0 / (i + 1) for i, did in enumerate(fused) if did in rel), 0.0)

        valid_tags = {f"{did}:c0" for did in fused}
        cited = set(TAG_RE.findall(row["mock_answer"]))
        hallucinated += len(cited - valid_tags)

    n = len(queries)
    return {
        "hit_at_2": round(hits / n, 4) if n else 0.0,
        "mrr": round(rrs / n, 4) if n else 0.0,
        "hallucinated_citations": hallucinated,
        "per_query_top2": per_query_top,
    }


corpus = [
    {"doc_id": "auth", "text": "OAuth access tokens expire after 60 minutes.", "vec": [0.95, 0.05]},
    {"doc_id": "cache", "text": "Redis cache TTL defaults to 300 seconds.", "vec": [0.10, 0.99]},
    {"doc_id": "rate", "text": "Default API rate limit is 100 requests per second.", "vec": [0.55, 0.83]},
]
eval_queries = [
    {"q": "oauth token expiry", "vec": [0.98, 0.02], "relevant": {"auth"}, "mock_answer": "60 minutes [auth:c0]."},
    {"q": "redis ttl", "vec": [0.05, 0.99], "relevant": {"cache"}, "mock_answer": "300 seconds [cache:c0] [ghost:c9]."},
]
for k, v in run_mini_rag_eval(corpus, eval_queries, k=2).items():
    print(f"{k}: {v}")
```

**Output**
```text
hit_at_2: 1.0
mrr: 1.0
hallucinated_citations: 1
per_query_top2: [['auth', 'cache'], ['cache', 'auth']]
```

**Takeaway:** A 40-line offline harness lets you test hybrid fusion, ranking quality, AND citation hallucination rate on every commit without spending a cent on tokens.

---

### Solution 8: Bounded Min-Heap Streaming Error-Rate Monitor

```python
from collections import Counter, deque
import heapq


class TopKErrorMonitor:
    def __init__(
        self, window_size: int, min_samples: int, error_threshold: float, top_k: int
    ) -> None:
        self.window: deque[tuple[str, bool]] = deque(maxlen=window_size)
        self.min_samples = min_samples
        self.error_threshold = error_threshold
        self.top_k = top_k
        self.totals: Counter[str] = Counter()
        self.errors: Counter[str] = Counter()

    def record(self, endpoint: str, is_error: bool) -> None:
        if self.window.maxlen is not None and len(self.window) == self.window.maxlen:
            old_ep, old_err = self.window.popleft()
            self.totals[old_ep] -= 1
            if self.totals[old_ep] == 0:
                del self.totals[old_ep]
            if old_err:
                self.errors[old_ep] -= 1
                if self.errors[old_ep] == 0:
                    del self.errors[old_ep]

        self.window.append((endpoint, is_error))
        self.totals[endpoint] += 1
        if is_error:
            self.errors[endpoint] += 1

    def top_alerts(self) -> list[tuple[str, float]]:
        candidates: list[tuple[str, float]] = []
        for ep, total in self.totals.items():
            if total < self.min_samples:
                continue
            rate = self.errors.get(ep, 0) / total
            if rate >= self.error_threshold:
                candidates.append((ep, round(rate, 4)))
        return heapq.nsmallest(self.top_k, candidates, key=lambda item: (-item[1], item[0]))


mon = TopKErrorMonitor(window_size=6, min_samples=2, error_threshold=0.5, top_k=2)
stream = [
    ("/a", True), ("/a", True),
    ("/b", True), ("/b", False),
    ("/c", True), ("/c", True),
    ("/b", True), ("/d", True),
]
for ep, is_err in stream:
    mon.record(ep, is_err)
print("window_len:", len(mon.window))
print("alerts:", mon.top_alerts())
print("evicted_a_count:", mon.totals.get("/a", 0))
```

**Output**
```text
window_len: 6
alerts: [('/c', 1.0), ('/b', 0.6667)]
evicted_a_count: 0
```

**Takeaway:** Deleting zero-count keys on eviction prevents unbounded memory growth when high-cardinality endpoints or transient 404 paths hit production.

---

### Solution 9: LangGraph-Style Deterministic Corrective-RAG State Machine

```python
from typing import Callable, TypedDict

END = "__end__"


class RAGState(TypedDict):
    query: str
    docs: list[str]
    docs_relevant: bool
    retries: int
    max_retries: int
    status: str
    answer: str
    trace: list[str]


def offline_retriever(query: str) -> list[str]:
    if "oauth" in query.lower():
        return ["OAuth tokens expire in 60 min [auth:c1]."]
    return ["Generic cache note."]


def node_retrieve(state: RAGState) -> RAGState:
    return {**state, "docs": offline_retriever(state["query"])}


def node_grade_docs(state: RAGState) -> RAGState:
    return {**state, "docs_relevant": any("oauth" in d.lower() for d in state["docs"])}


def node_rewrite_query(state: RAGState) -> RAGState:
    return {**state, "query": f"{state['query']} oauth", "retries": state["retries"] + 1}


def node_generate_cited(state: RAGState) -> RAGState:
    return {**state, "status": "answered", "answer": f"Grounded answer: {state['docs'][0]}"}


def node_abstain_fallback(state: RAGState) -> RAGState:
    return {**state, "status": "abstained", "answer": "Insufficient grounded evidence."}


def route_after_grade(state: RAGState) -> str:
    if state["docs_relevant"]:
        return "generate_cited"
    if state["retries"] < state["max_retries"]:
        return "rewrite_query"
    return "abstain_fallback"


def run_corrective_rag(initial_query: str, max_retries: int = 1) -> RAGState:
    nodes: dict[str, Callable[[RAGState], RAGState]] = {
        "retrieve": node_retrieve,
        "grade_docs": node_grade_docs,
        "rewrite_query": node_rewrite_query,
        "generate_cited": node_generate_cited,
        "abstain_fallback": node_abstain_fallback,
    }
    edges: dict[str, Callable[[RAGState], str]] = {
        "retrieve": lambda _s: "grade_docs",
        "grade_docs": route_after_grade,
        "rewrite_query": lambda _s: "retrieve",
        "generate_cited": lambda _s: END,
        "abstain_fallback": lambda _s: END,
    }
    state: RAGState = {
        "query": initial_query,
        "docs": [],
        "docs_relevant": False,
        "retries": 0,
        "max_retries": max_retries,
        "status": "running",
        "answer": "",
        "trace": [],
    }
    current = "retrieve"
    while current != END:
        state["trace"].append(current)
        state = nodes[current](state)
        current = edges[current](state)
    return state


res_ok = run_corrective_rag("token expiry", max_retries=1)
res_abstain = run_corrective_rag("token expiry", max_retries=0)
print("retry_ok trace:", res_ok["trace"])
print(f"retry_ok status: {res_ok['status']} | retries={res_ok['retries']}")
print("abstain trace:", res_abstain["trace"])
print(f"abstain status: {res_abstain['status']} | retries={res_abstain['retries']}")
```

**Output**
```text
retry_ok trace: ['retrieve', 'grade_docs', 'rewrite_query', 'retrieve', 'grade_docs', 'generate_cited']
retry_ok status: answered | retries=1
abstain trace: ['retrieve', 'grade_docs', 'abstain_fallback']
abstain status: abstained | retries=0
```

**Takeaway:** A real LangGraph `StateGraph` is literally this exact pattern plus checkpointing, streaming, and parallel fan-out — bounded retry caps (`max_retries`) keep agent loops from burning infinite tokens!

---

### Solution 10: Production RAG Release Gate Checker

```python
EPS = 1e-9


def check_release_gate(baseline: dict, candidate: dict) -> dict:
    failed: list[str] = []

    if candidate["recall_at_3"] < 0.80 - EPS:
        failed.append("recall_floor")
    if candidate["mrr"] < 0.65 - EPS:
        failed.append("mrr_floor")
    if candidate["p95_latency_ms"] > 250 + EPS:
        failed.append("latency_ceiling")
    if candidate["hallucination_rate"] > 0.02 + EPS:
        failed.append("hallucination_rate_ceiling")

    if baseline["recall_at_3"] - candidate["recall_at_3"] > 0.02 + EPS:
        failed.append("recall_regression")
    if baseline["mrr"] - candidate["mrr"] > 0.03 + EPS:
        failed.append("mrr_regression")
    if candidate["p95_latency_ms"] - baseline["p95_latency_ms"] > 25 + EPS:
        failed.append("latency_regression")
    if candidate["hallucination_rate"] - baseline["hallucination_rate"] > 0.005 + EPS:
        failed.append("hallucination_rate_regression")

    failed.sort()
    return {"decision": "PASS" if not failed else "BLOCK", "failed_rules": failed}


baseline = {"recall_at_3": 0.88, "mrr": 0.72, "p95_latency_ms": 180, "hallucination_rate": 0.01}
cand_pass = {"recall_at_3": 0.87, "mrr": 0.74, "p95_latency_ms": 195, "hallucination_rate": 0.012}
cand_fail = {"recall_at_3": 0.84, "mrr": 0.70, "p95_latency_ms": 220, "hallucination_rate": 0.025}

for name, cand in (("cand_pass", cand_pass), ("cand_fail", cand_fail)):
    res = check_release_gate(baseline, cand)
    print(f"{name}: decision={res['decision']} failed={res['failed_rules']}")
```

**Output**
```text
cand_pass: decision=PASS failed=[]
cand_fail: decision=BLOCK failed=['hallucination_rate_ceiling', 'hallucination_rate_regression', 'latency_regression', 'recall_regression']
```

**Takeaway:** Shipping RAG changes without automated regression gates turns prompt/chunker tweaks into silent quality rollbacks — pair absolute floors with relative delta limits in CI!
