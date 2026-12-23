# Day 29 Solutions — Hybrid Retrieval, Reranking, Citations & Structured Outputs

> Back to problems: [day_29.md](../day_29.md) · Prev: [day_28.md](../day_28.md) · Next: [day_30.md](../day_30.md)  
> **Problems 1–5, 7, 9, 10 are pure Python stdlib (directly executed); Problem 6 uses `pydantic` v2; Problem 8 uses modern `langchain-core` v1.0+ + `pydantic` v2 (offline stub, syntax & contract verified).**

---

### Solution 1: Weighted Hybrid Score Normalization (Min-Max Fusion)

```python
def _minmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo = min(scores.values())
    hi = max(scores.values())
    if hi == lo:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def fuse_weighted_scores(
    dense: dict[str, float], sparse: dict[str, float], alpha: float = 0.6
) -> list[tuple[str, float]]:
    nd = _minmax(dense)
    ns = _minmax(sparse)
    all_ids = set(nd) | set(ns)
    fused = [
        (cid, round(alpha * nd.get(cid, 0.0) + (1.0 - alpha) * ns.get(cid, 0.0), 4))
        for cid in all_ids
    ]
    fused.sort(key=lambda t: (-t[1], t[0]))
    return fused


dense = {"c1": 0.90, "c2": 0.70, "c3": 0.50}
sparse = {"c2": 8.0, "c3": 4.0, "c4": 12.0}
print(fuse_weighted_scores(dense, sparse, alpha=0.6))
```

**Output**
```text
[('c1', 0.6), ('c2', 0.5), ('c4', 0.4), ('c3', 0.0)]
```

**Takeaway:** Guarding `hi == lo` prevents `ZeroDivisionError` when a query matches only one document or returns identical cosine scores.

---

### Solution 2: Reciprocal Rank Fusion (RRF)

```python
from collections import defaultdict


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for lst in ranked_lists:
        seen: set[str] = set()
        for rank, doc_id in enumerate(lst, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] += 1.0 / (k + rank)
    out = [(doc_id, round(score, 6)) for doc_id, score in scores.items()]
    out.sort(key=lambda t: (-t[1], t[0]))
    return out


bm25_rank = ["c2", "c4", "c1"]
dense_rank = ["c1", "c2", "c3"]
title_rank = ["c1", "c3"]
print(reciprocal_rank_fusion([bm25_rank, dense_rank, title_rank], k=60))
```

**Output**
```text
[('c1', 0.04866), ('c2', 0.032522), ('c3', 0.032002), ('c4', 0.016129)]
```

**Takeaway:** RRF needs zero score calibration across modalities — it is the default production starting point for hybrid search (BM25 + dense + title).

---

### Solution 3: Retrieval Evaluation Metrics (`Hit@k`, `Recall@k`, `MRR`)

```python
def evaluate_retrieval(eval_rows: list[dict], k: int = 3) -> dict:
    hits = recalls = rrs = 0.0
    evaluated = 0
    for row in eval_rows:
        relevant: set[str] = row["relevant"]
        if not relevant:
            continue
        evaluated += 1
        top = row["retrieved"][:k]
        matched = set(top) & relevant
        hits += 1.0 if matched else 0.0
        recalls += len(matched) / len(relevant)
        rrs += next((1.0 / (i + 1) for i, cid in enumerate(top) if cid in relevant), 0.0)

    if evaluated == 0:
        return {"evaluated_queries": 0, "hit_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0}
    return {
        "evaluated_queries": evaluated,
        "hit_at_k": round(hits / evaluated, 4),
        "recall_at_k": round(recalls / evaluated, 4),
        "mrr": round(rrs / evaluated, 4),
    }


eval_rows = [
    {"query": "q1", "retrieved": ["c1", "c2", "c3"], "relevant": {"c2"}},
    {"query": "q2", "retrieved": ["c4", "c5", "c6"], "relevant": {"c4", "c9"}},
    {"query": "q3", "retrieved": ["c7", "c8", "c1"], "relevant": {"c99"}},
]
for k, v in evaluate_retrieval(eval_rows, k=3).items():
    print(f"{k}: {v}")
```

**Output**
```text
evaluated_queries: 3
hit_at_k: 0.6667
recall_at_k: 0.5
mrr: 0.5
```

**Takeaway:** `Hit@k` tells you if *any* answer made it into the prompt; `Recall@k` measures multi-hop completeness; `MRR` rewards putting the best chunk at rank 1.

---

### Solution 4: Okapi BM25 Lexical Index from Scratch

```python
from collections import Counter
import math
import re


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_ids = [d["doc_id"] for d in docs]
        self.tfs = [Counter(_tokenize(d["text"])) for d in docs]
        self.doc_lens = [sum(tf.values()) for tf in self.tfs]
        self.n_docs = len(docs)
        self.avgdl = sum(self.doc_lens) / self.n_docs if self.n_docs else 0.0

        df: Counter[str] = Counter()
        for tf in self.tfs:
            for term in tf:
                df[term] += 1
        self.idf = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def search(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        if self.n_docs == 0 or self.avgdl == 0.0:
            return []
        q_terms = _tokenize(query)
        scored: list[tuple[str, float]] = []
        for idx, tf in enumerate(self.tfs):
            dl = self.doc_lens[idx]
            score = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0 or term not in self.idf:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += self.idf[term] * (f * (self.k1 + 1.0) / denom)
            if score > 0.0:
                scored.append((self.doc_ids[idx], round(score, 4)))
        scored.sort(key=lambda t: (-t[1], t[0]))
        return scored[:k]


docs = [
    {"doc_id": "d1", "text": "OAuth access tokens expire after one hour."},
    {"doc_id": "d2", "text": "Rotate API keys and OAuth refresh tokens quarterly."},
    {"doc_id": "d3", "text": "HNSW vector graphs enable fast cosine search."},
]
index = BM25Index(docs)
print(index.search("oauth tokens", k=2))
```

**Output**
```text
[('d1', 0.9596), ('d2', 0.9031)]
```

**Takeaway:** BM25 beats dense embeddings on exact identifiers, error codes (`ERR_4092`), product SKUs, and acronyms — always pair both!

---

### Solution 5: `[doc_id:chunk_id]` Citation Builder & Hallucination Validator

```python
import re

TAG_RE = re.compile(r"\[([A-Za-z0-9_-]+:[A-Za-z0-9_-]+)\]")


def format_cited_context(chunks: list[dict]) -> tuple[str, set[str]]:
    lines: list[str] = []
    valid_tags: set[str] = set()
    for ch in chunks:
        tag = f"{ch['doc_id']}:{ch['chunk_id']}"
        valid_tags.add(tag)
        lines.append(f"[{tag}] {ch['text']}")
    return "\n".join(lines), valid_tags


def validate_citations(answer: str, valid_tags: set[str]) -> dict:
    cited_set = set(TAG_RE.findall(answer))
    hallucinated = sorted(cited_set - valid_tags)
    unused = sorted(valid_tags - cited_set)
    valid_cited = cited_set & valid_tags
    ratio = 1.0 if not cited_set else round(len(valid_cited) / len(cited_set), 4)
    return {
        "cited": sorted(cited_set),
        "hallucinated": hallucinated,
        "unused": unused,
        "grounded_ratio": ratio,
    }


chunks = [
    {"doc_id": "auth", "chunk_id": "c1", "text": "Access tokens live 60 minutes."},
    {"doc_id": "auth", "chunk_id": "c2", "text": "Refresh tokens rotate on use."},
]
ctx, valid_tags = format_cited_context(chunks)
answer = "Access tokens expire in 1 hour [auth:c1]. MFA is mandatory [sec:c99]."
report = validate_citations(answer, valid_tags)
print("context:")
print(ctx)
for k, v in report.items():
    print(f"{k}: {v}")
```

**Output**
```text
context:
[auth:c1] Access tokens live 60 minutes.
[auth:c2] Refresh tokens rotate on use.
cited: ['auth:c1', 'sec:c99']
hallucinated: ['sec:c99']
unused: ['auth:c2']
grounded_ratio: 0.5
```

**Takeaway:** Deterministic citation validation catches fabricated `[doc:chunk]` tags in microseconds — run it inline on every RAG response before returning to users.

---

### Solution 6: Pydantic v2 Extraction Schema + Bounded Retry Loop

```python
from typing import Callable, Literal
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator


class IncidentReport(BaseModel):
    service: str = Field(min_length=2)
    severity: Literal["sev1", "sev2", "sev3"]
    root_cause: str = Field(min_length=10)
    impacted_users: int = Field(ge=0)

    @field_validator("service")
    @classmethod
    def normalize_service(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if len(cleaned) < 2:
            raise ValueError("service must be at least 2 characters after trimming")
        return cleaned

    @model_validator(mode="after")
    def check_sev1_impact(self) -> "IncidentReport":
        if self.severity == "sev1" and self.impacted_users == 0:
            raise ValueError("sev1 incidents must report impacted_users > 0")
        return self


def extract_with_retry(
    llm_fn: Callable[[str, str | None], str], prompt: str, max_attempts: int = 3
) -> tuple[IncidentReport, int]:
    feedback: str | None = None
    last_error: ValidationError | None = None
    for attempt in range(1, max_attempts + 1):
        raw = llm_fn(prompt, feedback)
        try:
            return IncidentReport.model_validate_json(raw), attempt
        except ValidationError as exc:
            last_error = exc
            feedback = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'model'}: {err['msg']}"
                for err in exc.errors()
            )
    assert last_error is not None
    raise last_error


def stub_llm(prompt: str, error_feedback: str | None) -> str:
    if error_feedback is None:
        return '{"service": " Auth-API ", "severity": "sev1", "root_cause": "Redis pool exhausted", "impacted_users": 0}'
    return '{"service": " Auth-API ", "severity": "sev1", "root_cause": "Redis pool exhausted", "impacted_users": 420}'


report, attempts = extract_with_retry(stub_llm, "Extract incident JSON", max_attempts=3)
print("attempts:", attempts)
print("service:", report.service)
print("severity:", report.severity)
print("impacted_users:", report.impacted_users)
```

**Output**
```text
attempts: 2
service: auth-api
severity: sev1
impacted_users: 420
```

**Takeaway:** Passing concise field-level Pydantic error messages back into a bounded retry loop fixes most schema/cross-field errors on attempt 2 without hard-coding fragile regex repair.

---

### Solution 7: Safe Tool-Call Dispatcher & Strict Argument Validator

```python
from typing import Callable


class ToolDispatcher:
    def __init__(self) -> None:
        self._registry: dict[str, tuple[Callable, dict]] = {}

    def register(self, name: str, fn: Callable, schema: dict) -> None:
        self._registry[name] = (fn, schema)

    def dispatch(self, tool_call: dict) -> dict:
        name = tool_call.get("name", "<missing>")
        args = tool_call.get("args", {})
        if name not in self._registry:
            return {"ok": False, "tool": name, "error": f"unknown_tool:{name}"}
        if not isinstance(args, dict):
            return {"ok": False, "tool": name, "error": "args_must_be_dict"}

        fn, schema = self._registry[name]
        extra = sorted(set(args) - set(schema))
        if extra:
            return {"ok": False, "tool": name, "error": f"unexpected_args:{','.join(extra)}"}

        for arg_name, rules in schema.items():
            if rules.get("required") and arg_name not in args:
                return {"ok": False, "tool": name, "error": f"missing_arg:{arg_name}"}
            if arg_name not in args:
                continue
            val = args[arg_name]
            expected_type = rules["type"]
            if expected_type in (int, float) and isinstance(val, bool):
                return {"ok": False, "tool": name, "error": f"invalid_type:{arg_name}"}
            if not isinstance(val, expected_type):
                return {"ok": False, "tool": name, "error": f"invalid_type:{arg_name}"}
            if "enum" in rules and val not in rules["enum"]:
                return {"ok": False, "tool": name, "error": f"invalid_enum:{arg_name}"}
            if "min" in rules and val < rules["min"]:
                return {"ok": False, "tool": name, "error": f"below_min:{arg_name}"}
            if "max" in rules and val > rules["max"]:
                return {"ok": False, "tool": name, "error": f"above_max:{arg_name}"}

        return {"ok": True, "tool": name, "result": fn(**args)}


dispatcher = ToolDispatcher()
dispatcher.register(
    "search_docs",
    lambda query, top_k=3, env="prod": f"{env}:{query}:{top_k}",
    {
        "query": {"type": str, "required": True},
        "top_k": {"type": int, "required": False, "min": 1, "max": 10},
        "env": {"type": str, "required": False, "enum": {"prod", "staging"}},
    },
)
calls = [
    {"name": "search_docs", "args": {"query": "timeouts", "top_k": 5}},
    {"name": "search_docs", "args": {"query": "timeouts", "top_k": True}},
    {"name": "search_docs", "args": {"query": "timeouts", "extra": 1}},
    {"name": "drop_db", "args": {}},
]
for i, call in enumerate(calls):
    res = dispatcher.dispatch(call)
    detail = f"result={res['result']!r}" if res["ok"] else f"error={res['error']!r}"
    print(f"{i}: ok={res['ok']} {detail}")
```

**Output**
```text
0: ok=True result='prod:timeouts:5'
1: ok=False error='invalid_type:top_k'
2: ok=False error='unexpected_args:extra'
3: ok=False error='unknown_tool:drop_db'
```

**Takeaway:** Guarding `isinstance(val, bool)` is a classic Python safety catch — `True` silently passes `isinstance(True, int)` and becomes `top_k=1` if you forget!

---

### Solution 8: Modern LangChain v1.0+ LCEL + `with_structured_output` (Offline Stub)

```python
import json
from pydantic import BaseModel, Field, ValidationError
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda


class GroundedAnswer(BaseModel):
    answer: str = Field(description="Concise answer grounded in retrieved context")
    citations: list[str] = Field(description="List of doc_id:chunk_id citations")
    confidence: float = Field(ge=0.0, le=1.0)


class OfflineStubChatModel:
    """Offline drop-in mirroring ChatModel.with_structured_output(..., include_raw=True)."""

    def __init__(self, payload: dict) -> None:
        self._payload_json = json.dumps(payload)

    def with_structured_output(self, schema: type[BaseModel], include_raw: bool = False):
        def _invoke(_prompt_value) -> dict | BaseModel:
            raw = AIMessage(content=self._payload_json)
            parsed = None
            parsing_error = None
            try:
                parsed = schema.model_validate_json(self._payload_json)
            except ValidationError as exc:
                parsing_error = exc
            if include_raw:
                return {"raw": raw, "parsed": parsed, "parsing_error": parsing_error}
            if parsing_error is not None:
                raise parsing_error
            return parsed

        return RunnableLambda(_invoke)


def retrieve_and_format(query: str) -> dict:
    return {
        "question": query,
        "context": "[auth:c1] Access tokens expire in 60 minutes.",
    }


prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Answer strictly using the context and cite [doc_id:chunk_id]."),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)
stub_model = OfflineStubChatModel(
    {
        "answer": "Access tokens expire in 60 minutes.",
        "citations": ["auth:c1"],
        "confidence": 0.92,
    }
)
chain = RunnableLambda(retrieve_and_format) | prompt | stub_model.with_structured_output(
    GroundedAnswer, include_raw=True
)
result = chain.invoke("When do access tokens expire?")
print("parsed_answer:", result["parsed"].answer)
print("citations:", result["parsed"].citations)
print("confidence:", result["parsed"].confidence)
print("has_parsing_error:", result["parsing_error"] is not None)
print("raw_type:", type(result["raw"]).__name__)
```

**Output**
```text
parsed_answer: Access tokens expire in 60 minutes.
citations: ['auth:c1']
confidence: 0.92
has_parsing_error: False
raw_type: AIMessage
```

**Takeaway:** Swapping `OfflineStubChatModel` for a real provider (`init_chat_model(...)`) requires changing **one line** — keeping unit tests fast, free, and 100% deterministic in CI. Note the strict use of `include_raw=True` so token usage and parse errors remain observable in production.

---

### Solution 9: Heuristic Cross-Feature Reranker

```python
from datetime import date
import re


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def rerank_candidates(
    query: str,
    candidates: list[dict],
    as_of: str,
    half_life_days: float = 180.0,
) -> list[dict]:
    q_phrase = re.sub(r"\s+", " ", query.strip()).lower()
    q_terms = _terms(query)
    ref_date = date.fromisoformat(as_of)

    ranked: list[dict] = []
    for c in candidates:
        base = c["score"]
        phrase_bonus = 0.25 if (q_phrase and q_phrase in c["text"].lower()) else 0.0
        title_bonus = (
            0.20 * (len(q_terms & _terms(c["title"])) / len(q_terms)) if q_terms else 0.0
        )
        age_days = max(0, (ref_date - date.fromisoformat(c["updated_at"])).days)
        recency = 0.5 ** (age_days / half_life_days)
        final = (base + phrase_bonus + title_bonus) * (0.8 + 0.2 * recency)
        ranked.append(
            {
                "id": c["id"],
                "final": round(final, 4),
                "base": round(base, 4),
                "phrase": round(phrase_bonus, 4),
                "title": round(title_bonus, 4),
                "recency": round(recency, 4),
            }
        )
    ranked.sort(key=lambda r: (-r["final"], r["id"]))
    return ranked


query = "rate limit"
as_of = "2026-10-01"
candidates = [
    {"id": "c1", "title": "API Overview", "text": "Throttling applies to bursts.", "updated_at": "2026-09-01", "score": 0.85},
    {"id": "c2", "title": "Rate Limit Guide", "text": "Default rate limit is 100 rps.", "updated_at": "2026-09-01", "score": 0.72},
    {"id": "c3", "title": "Rate Limit Legacy", "text": "Old rate limit notes.", "updated_at": "2024-10-01", "score": 0.72},
]
for i, r in enumerate(rerank_candidates(query, candidates, as_of)):
    print(f"{i}: {r['id']} final={r['final']} (base={r['base']}, phrase={r['phrase']}, title={r['title']}, recency={r['recency']})")
```

**Output**
```text
0: c2 final=1.1445 (base=0.72, phrase=0.25, title=0.2, recency=0.8909)
1: c3 final=0.9501 (base=0.72, phrase=0.25, title=0.2, recency=0.0601)
2: c1 final=0.8315 (base=0.85, phrase=0.0, title=0.0, recency=0.8909)
```

**Takeaway:** Returning per-feature score breakdowns makes ranking regressions instantly debuggable — and serves as an inexpensive baseline before adding a cross-encoder.

---

### Solution 10: Token-Budgeted & Diverse Context-Window Evidence Packer

```python
from collections import Counter


def pack_evidence(
    candidates: list[dict],
    max_tokens: int,
    reserve_tokens: int = 20,
    max_per_doc: int = 1,
) -> dict:
    if reserve_tokens >= max_tokens:
        raise ValueError("reserve_tokens must be < max_tokens")
    available = max_tokens - reserve_tokens
    doc_counts: Counter[str] = Counter()
    packed_lines: list[str] = []
    packed_ids: list[str] = []
    skipped_budget: list[str] = []
    skipped_diversity: list[str] = []
    tokens_used = 0

    for c in candidates:
        tag = f"{c['doc_id']}:{c['chunk_id']}"
        if doc_counts[c["doc_id"]] >= max_per_doc:
            skipped_diversity.append(tag)
            continue
        if tokens_used + c["tokens"] > available:
            skipped_budget.append(tag)
            continue
        doc_counts[c["doc_id"]] += 1
        tokens_used += c["tokens"]
        packed_ids.append(tag)
        packed_lines.append(f"[{tag}] {c['text']}")

    return {
        "packed_ids": packed_ids,
        "tokens_used": tokens_used,
        "tokens_available": available,
        "skipped_budget": skipped_budget,
        "skipped_diversity": skipped_diversity,
        "context": "\n".join(packed_lines),
    }


candidates = [
    {"doc_id": "d1", "chunk_id": "c1", "tokens": 35, "text": "Primary SLA is 99.9%."},
    {"doc_id": "d1", "chunk_id": "c2", "tokens": 20, "text": "Second chunk same doc."},
    {"doc_id": "d2", "chunk_id": "c1", "tokens": 55, "text": "Huge chunk exceeding remaining budget."},
    {"doc_id": "d3", "chunk_id": "c1", "tokens": 25, "text": "Retries use jittered backoff."},
    {"doc_id": "d4", "chunk_id": "c1", "tokens": 15, "text": "Healthcheck is /healthz."},
]
res = pack_evidence(candidates, max_tokens=100, reserve_tokens=20, max_per_doc=1)
for k in ("packed_ids", "tokens_used", "tokens_available", "skipped_budget", "skipped_diversity"):
    print(f"{k}: {res[k]}")
```

**Output**
```text
packed_ids: ['d1:c1', 'd3:c1', 'd4:c1']
tokens_used: 75
tokens_available: 80
skipped_budget: ['d2:c1']
skipped_diversity: ['d1:c2']
```

**Takeaway:** Scanning past an oversized chunk lets compact, high-signal snippets use the remaining window cleanly while `max_per_doc` stops a single verbose doc from monopolizing context.
