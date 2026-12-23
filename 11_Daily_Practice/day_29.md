# Day 29 — Hybrid Retrieval, Reranking, Citations & Structured Outputs

> **Focus:** Combining lexical BM25 + dense vectors via normalization and RRF, evaluating retrieval (`Hit@k`, `Recall@k`, `MRR`), validating `[doc_id:chunk_id]` citations, building Pydantic v2 retry loops, safe tool dispatching, modern LangChain v1.0+ LCEL `with_structured_output`, reranking, and token-budgeted context packing.  
> **Difficulty Split:** 3 Easy · 4 Medium · 3 Advanced (10 problems)  
> **Runtime:** 100% offline · Pure Python stdlib for Problems 1–5, 7, 9, 10; Problem 6 uses `pydantic` v2; Problem 8 uses `langchain-core` v1.0+ + `pydantic` v2 with a deterministic stub chat model (zero API keys/downloads)  
> **Target Time:** 60–75 min active recall  
> **Related Notes:** [Retrievers](../06_Generative_AI/retrievers.md) · [Structured Outputs & Tools](../06_Generative_AI/structured_outputs_and_tools.md) · [LangChain Basics](../06_Generative_AI/langchain_basics.md) · [RAG Pipeline](../06_Generative_AI/rag_pipeline.md)

---

## Easy

### Problem 1: Weighted Hybrid Score Normalization (Min-Max Fusion)

**Problem Statement**  
BM25 scores (unbounded, e.g., `0.0` to `12.4`) cannot be directly added to cosine scores (`0.0` to `1.0`). Write `fuse_weighted_scores(dense: dict[str, float], sparse: dict[str, float], alpha: float = 0.6) -> list[tuple[str, float]]` that independently min-max normalizes each dict over its own present keys (if `max == min`, normalize every present key to `1.0`; absent keys default to `0.0`), fuses with `alpha * norm_dense + (1 - alpha) * norm_sparse`, and returns sorted `(chunk_id, round(score, 4))` tuples.

**Input**
```python
dense = {"c1": 0.90, "c2": 0.70, "c3": 0.50}
sparse = {"c2": 8.0, "c3": 4.0, "c4": 12.0}
fused = fuse_weighted_scores(dense, sparse, alpha=0.6)
```

**Expected Output**
```text
[('c1', 0.6), ('c2', 0.5), ('c4', 0.4), ('c3', 0.0)]
```

**Constraints**
- Pure Python stdlib.
- Handle empty dicts safely (missing modality contributes `0.0`).
- Tie-break equal scores by `chunk_id` ascending.

<details><summary>Hint</summary>

Write `_minmax(scores)`: if empty return `{}`; if `hi == lo` return `{k: 1.0 for k in scores}`; else `{k: (v - lo) / (hi - lo) for k, v in scores.items()}`. Iterate over `set(dense) | set(sparse)`.

</details>

---

### Problem 2: Reciprocal Rank Fusion (RRF)

**Problem Statement**  
When score scales are incomparable or miscalibrated, rank-based fusion beats linear mixing. Write `reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]` computing:

$$\text{RRF}(d) = \sum_{L \in \text{ranked\_lists}} \frac{1}{k + \text{rank}_L(d)}$$

using 1-based ranks (`index + 1`). Return sorted `(doc_id, round(score, 6))` tuples (tie-break `doc_id` ascending).

**Input**
```python
bm25_rank = ["c2", "c4", "c1"]
dense_rank = ["c1", "c2", "c3"]
title_rank = ["c1", "c3"]
fused = reciprocal_rank_fusion([bm25_rank, dense_rank, title_rank], k=60)
```

**Expected Output**
```text
[('c1', 0.04866), ('c2', 0.032522), ('c3', 0.032002), ('c4', 0.016129)]
```

**Constraints**
- Pure Python stdlib (`collections.defaultdict`).
- Deduplicate within a single ranked list if a buggy retriever emits the same ID twice (count its first/best rank only).
- Handle empty lists cleanly.

<details><summary>Hint</summary>

For each list, track `seen = set()` and `for rank, doc_id in enumerate(lst, start=1):` skip if already seen in this list, else add `1.0 / (k + rank)` to `scores[doc_id]`.

</details>

---

### Problem 3: Retrieval Evaluation Metrics (`Hit@k`, `Recall@k`, `MRR`)

**Problem Statement**  
Before tweaking prompts, measure whether your retriever finds the right chunks. Write `evaluate_retrieval(eval_rows: list[dict], k: int = 3) -> dict` where each row has `{"query": str, "retrieved": list[str], "relevant": set[str]}`. Compute macro-averaged `hit_at_k`, `recall_at_k`, and `mrr` over rows with non-empty `relevant` sets (using only `retrieved[:k]`).

**Input**
```python
eval_rows = [
    {"query": "q1", "retrieved": ["c1", "c2", "c3"], "relevant": {"c2"}},
    {"query": "q2", "retrieved": ["c4", "c5", "c6"], "relevant": {"c4", "c9"}},
    {"query": "q3", "retrieved": ["c7", "c8", "c1"], "relevant": {"c99"}},
]
metrics = evaluate_retrieval(eval_rows, k=3)
```

**Expected Output**
```text
evaluated_queries: 3
hit_at_k: 0.6667
recall_at_k: 0.5
mrr: 0.5
```

**Constraints**
- Pure Python stdlib.
- Skip rows whose `relevant` set is empty to avoid division by zero.
- Round metrics to 4 decimals.
- `MRR` uses `1 / rank` of the **first** relevant hit within `retrieved[:k]` (or `0.0` if none).

<details><summary>Hint</summary>

For each query, `top = row["retrieved"][:k]`, `rel = row["relevant"]`. `hit = 1.0 if set(top) & rel else 0.0`, `recall = len(set(top) & rel) / len(rel)`, and `rr = next((1.0 / (i + 1) for i, cid in enumerate(top) if cid in rel), 0.0)`.

</details>

---

## Medium

### Problem 4: Okapi BM25 Lexical Index from Scratch

**Problem Statement**  
Build a minimal pure-Python `BM25Index` class (`k1=1.5, b=0.75`) with:
- Tokenization via `re.findall(r"[a-z0-9]+", text.lower())`
- Smoothed IDF: `math.log((N - df + 0.5) / (df + 0.5) + 1.0)`
- Standard BM25 TF saturation + document-length normalization
- `search(query: str, k: int = 3) -> list[tuple[str, float]]` (only returning docs with `score > 0`, tie-break `doc_id` ascending).

**Input**
```python
docs = [
    {"doc_id": "d1", "text": "OAuth access tokens expire after one hour."},
    {"doc_id": "d2", "text": "Rotate API keys and OAuth refresh tokens quarterly."},
    {"doc_id": "d3", "text": "HNSW vector graphs enable fast cosine search."},
]
index = BM25Index(docs)
hits = index.search("oauth tokens", k=2)
```

**Expected Output**
```text
[('d1', 0.9596), ('d2', 0.9031)]
```

**Constraints**
- Pure Python stdlib (`collections.Counter`, `math`, `re`).
- Guard `avgdl == 0` for empty corpora.
- Round displayed scores to 4 decimal places.

<details><summary>Hint</summary>

For each query term `t` present in doc `d`: `tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))` multiplied by `idf[t]`. Notice `d1` slightly beats `d2` on `"oauth tokens"` because `d1` is shorter (length normalization!).

</details>

---

### Problem 5: `[doc_id:chunk_id]` Citation Builder & Hallucination Validator

**Problem Statement**  
LLMs routinely invent plausible-looking citation tags that were never retrieved. Write:
1. `format_cited_context(chunks: list[dict]) -> tuple[str, set[str]]` — formats each chunk as `f"[{doc_id}:{chunk_id}] {text}"` separated by `\n`, returning `(context_text, valid_tag_set)`.
2. `validate_citations(answer: str, valid_tags: set[str]) -> dict` — extracts all bracket tags matching `\[([A-Za-z0-9_-]+:[A-Za-z0-9_-]+)\]` from `answer` and returns:
   - `cited`: sorted unique cited tags
   - `hallucinated`: sorted cited tags NOT in `valid_tags`
   - `unused`: sorted `valid_tags` NOT cited in `answer`
   - `grounded_ratio`: `len(cited_valid) / len(cited)` (or `1.0` if no citations)

**Input**
```python
chunks = [
    {"doc_id": "auth", "chunk_id": "c1", "text": "Access tokens live 60 minutes."},
    {"doc_id": "auth", "chunk_id": "c2", "text": "Refresh tokens rotate on use."},
]
ctx, valid_tags = format_cited_context(chunks)
answer = "Access tokens expire in 1 hour [auth:c1]. MFA is mandatory [sec:c99]."
report = validate_citations(answer, valid_tags)
```

**Expected Output**
```text
context:
[auth:c1] Access tokens live 60 minutes.
[auth:c2] Refresh tokens rotate on use.
cited: ['auth:c1', 'sec:c99']
hallucinated: ['sec:c99']
unused: ['auth:c2']
grounded_ratio: 0.5
```

**Constraints**
- Pure Python stdlib (`re`).
- Deduplicate repeated citations when computing `cited`, `hallucinated`, and `grounded_ratio`.
- Round `grounded_ratio` to 4 decimals.

<details><summary>Hint</summary>

Extract with `cited_set = set(re.findall(r"\[([A-Za-z0-9_-]+:[A-Za-z0-9_-]+)\]", answer))`. Use set difference (`cited_set - valid_tags` for hallucinated, `valid_tags - cited_set` for unused) and intersection (`cited_set & valid_tags`).

</details>

---

### Problem 6: Pydantic v2 Extraction Schema + Bounded Retry Loop

**Problem Statement**  
Define a Pydantic v2 schema `IncidentReport(BaseModel)` with:
- `service: str` (`min_length=2`)
- `severity: Literal["sev1", "sev2", "sev3"]`
- `root_cause: str` (`min_length=10`)
- `impacted_users: int` (`ge=0`)
- `@field_validator("service")` stripping whitespace & lowercasing
- `@model_validator(mode="after")` rejecting `"sev1"` with `impacted_users == 0`.

Write `extract_with_retry(llm_fn, prompt: str, max_attempts: int = 3) -> tuple[IncidentReport, int]` that validates each raw JSON dict/string returned by `llm_fn(prompt, error_feedback)` and feeds concise `ValidationError` feedback into the next attempt.

**Input**
```python
# Deterministic offline stub LLM: fails validation on attempt 1, fixes on attempt 2
def stub_llm(prompt: str, error_feedback: str | None) -> str:
    if error_feedback is None:
        return '{"service": " Auth-API ", "severity": "sev1", "root_cause": "Redis pool exhausted", "impacted_users": 0}'
    return '{"service": " Auth-API ", "severity": "sev1", "root_cause": "Redis pool exhausted", "impacted_users": 420}'
```

**Expected Output**
```text
attempts: 2
service: auth-api
severity: sev1
impacted_users: 420
```

**Constraints**
- **Requires:** `pydantic` v2 (100% offline, deterministic stub — zero API calls).
- Use Pydantic v2 APIs only (`model_validate_json`, `field_validator`, `model_validator`) — never v1 `@validator`.
- Raise the final `ValidationError` if all `max_attempts` fail.

<details><summary>Hint</summary>

Call `IncidentReport.model_validate_json(raw)` inside `try/except ValidationError as exc:`. Format feedback concisely from `exc.errors()` (location + message) and pass it into the next call to `llm_fn`.

</details>

---

### Problem 7: Safe Tool-Call Dispatcher & Strict Argument Validator

**Problem Statement**  
Before executing an LLM-emitted tool call (`{"name": ..., "args": {...}}`), validate it strictly against a registered tool schema. Write `ToolDispatcher` with:
- `register(name, fn, schema)` where `schema` maps arg names to `{"type": type, "required": bool, "min": num|None, "max": num|None, "enum": set|None}`
- `dispatch(tool_call: dict) -> dict` returning `{"ok": True, "tool": name, "result": ...}` or `{"ok": False, "tool": name, "error": "..."}` rejecting: unknown tools, unexpected extra args, missing required args, wrong types (**note:** reject `bool` when `int` is expected!), out-of-range numbers, and invalid enum values.

**Input**
```python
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
```

**Expected Output**
```text
0: ok=True result='prod:timeouts:5'
1: ok=False error='invalid_type:top_k'
2: ok=False error='unexpected_args:extra'
3: ok=False error='unknown_tool:drop_db'
```

**Constraints**
- Pure Python stdlib.
- Remember in Python `isinstance(True, int)` is `True`! Explicitly reject `isinstance(val, bool)` when expected type is `int` or `float`.
- Never allow exceptions from invalid LLM arguments to crash the orchestrator loop.

<details><summary>Hint</summary>

Check in order: tool exists -> no unknown keys (`set(args) - set(schema)`) -> all required keys present -> per-arg type check (with `bool` guard) -> `enum` check -> `min`/`max` bounds -> invoke `fn(**args)`.

</details>

---

## Advanced

### Problem 8: Modern LangChain v1.0+ LCEL + `with_structured_output` (Offline Stub)

**Problem Statement**  
Build a **modern LangChain v1.0+** structured RAG chain — using **zero deprecated APIs** (no `LLMChain`, `RetrievalQA`, `AgentExecutor`, or `PydanticOutputParser`) — powered by an offline deterministic stub chat model implementing `.with_structured_output(GroundedAnswer, include_raw=True)`. Compose:

`chain = RunnableLambda(retrieve_and_format) | prompt | stub_model.with_structured_output(GroundedAnswer, include_raw=True)`

Return the standard LangChain `include_raw=True` envelope: `{"raw": AIMessage, "parsed": GroundedAnswer | None, "parsing_error": Exception | None}`.

**Input**
```python
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

class GroundedAnswer(BaseModel):
    answer: str = Field(description="Concise answer grounded in retrieved context")
    citations: list[str] = Field(description="List of doc_id:chunk_id citations")
    confidence: float = Field(ge=0.0, le=1.0)
```

**Expected Output**
```text
parsed_answer: Access tokens expire in 60 minutes.
citations: ['auth:c1']
confidence: 0.92
has_parsing_error: False
raw_type: AIMessage
```

**Constraints**
- **Requires:** `langchain-core` (v1.0+ compatible) and `pydantic` v2 — 100% offline stub model, zero API keys/network.
- Strictly use LCEL (`|`), `ChatPromptTemplate`, `RunnableLambda`, `AIMessage`, and `with_structured_output(Schema, include_raw=True)`.
- Do **not** import `LLMChain`, `RetrievalQA`, `AgentExecutor`, or `PydanticOutputParser`.

<details><summary>Hint</summary>

Wrap the stub structured response inside a `RunnableLambda` attached via a tiny `OfflineStubChatModel` class exposing `with_structured_output(schema, include_raw=True)` that constructs `AIMessage(content=payload_json)`, validates with `schema.model_validate_json(payload_json)`, and catches validation errors into `"parsing_error"`.

</details>

---

### Problem 9: Heuristic Cross-Feature Reranker

**Problem Statement**  
After fast hybrid retrieval pulls the top 20 chunks, a second-stage reranker promotes exact matches, title hits, and fresher documents. Write `rerank_candidates(query: str, candidates: list[dict], as_of: str, half_life_days: float = 180.0) -> list[dict]` computing:
- `base`: candidate's initial retrieval score
- `phrase_bonus`: `0.25` if lowercased query phrase appears verbatim in lowercased `text`, else `0.0`
- `title_bonus`: `0.20 * (query_terms_in_title / len(query_terms))`
- `recency_factor`: `0.5 ** (age_days / half_life_days)` (where `age_days = max(0, (as_of - updated_at).days)`)
- `final_score`: `(base + phrase_bonus + title_bonus) * (0.8 + 0.2 * recency_factor)`

Return candidates sorted descending by `final_score` (tie-break `id` ascending) with rounded breakdowns.

**Input**
```python
query = "rate limit"
as_of = "2026-10-01"
candidates = [
    {"id": "c1", "title": "API Overview", "text": "Throttling applies to bursts.", "updated_at": "2026-09-01", "score": 0.85},
    {"id": "c2", "title": "Rate Limit Guide", "text": "Default rate limit is 100 rps.", "updated_at": "2026-09-01", "score": 0.72},
    {"id": "c3", "title": "Rate Limit Legacy", "text": "Old rate limit notes.", "updated_at": "2024-10-01", "score": 0.72},
]
```

**Expected Output**
```text
0: c2 final=1.1445 (base=0.72, phrase=0.25, title=0.2, recency=0.8909)
1: c3 final=0.9501 (base=0.72, phrase=0.25, title=0.2, recency=0.0601)
2: c1 final=0.8315 (base=0.85, phrase=0.0, title=0.0, recency=0.8909)
```

**Constraints**
- Pure Python stdlib (`datetime.date`, `re`).
- Guard empty query term sets (`title_bonus = 0.0`).
- Multiply by `(0.8 + 0.2 * recency_factor)` so stale evergreen docs are gently demoted rather than zeroed out.

<details><summary>Hint</summary>

Use `date.fromisoformat` for `age_days`. Note `c2` overtakes `c1` despite lower initial score `0.72 < 0.85` because both its title and exact phrase match!

</details>

---

### Problem 10: Token-Budgeted & Diverse Context-Window Evidence Packer

**Problem Statement**  
Prompts have strict token budgets. Write `pack_evidence(candidates: list[dict], max_tokens: int, reserve_tokens: int = 20, max_per_doc: int = 1) -> dict` that iterates candidates in ranked order and packs as many as fit within `available = max_tokens - reserve_tokens`, skipping any chunk that:
- exceeds the remaining token budget (`continue` so a smaller lower-ranked chunk can still fit!)
- exceeds `max_per_doc` already packed from the same `doc_id`.

Return `packed_ids`, `tokens_used`, `tokens_available`, `skipped_budget`, `skipped_diversity`, and `context` (formatted `[doc_id:chunk_id] text` joined by `\n`).

**Input**
```python
candidates = [
    {"doc_id": "d1", "chunk_id": "c1", "tokens": 35, "text": "Primary SLA is 99.9%."},
    {"doc_id": "d1", "chunk_id": "c2", "tokens": 20, "text": "Second chunk same doc."},
    {"doc_id": "d2", "chunk_id": "c1", "tokens": 55, "text": "Huge chunk exceeding remaining budget."},
    {"doc_id": "d3", "chunk_id": "c1", "tokens": 25, "text": "Retries use jittered backoff."},
    {"doc_id": "d4", "chunk_id": "c1", "tokens": 15, "text": "Healthcheck is /healthz."},
]
packed = pack_evidence(candidates, max_tokens=100, reserve_tokens=20, max_per_doc=1)
```

**Expected Output**
```text
packed_ids: ['d1:c1', 'd3:c1', 'd4:c1']
tokens_used: 75
tokens_available: 80
skipped_budget: ['d2:c1']
skipped_diversity: ['d1:c2']
```

**Constraints**
- Pure Python stdlib (`collections.Counter`).
- Raise `ValueError` if `reserve_tokens >= max_tokens`.
- Never stop on the first oversized chunk — keep scanning so smaller relevant chunks fill remaining budget.

<details><summary>Hint</summary>

Check `doc_counts[doc_id] >= max_per_doc` first (append to `skipped_diversity`), then check `tokens_used + tokens > available` (append to `skipped_budget`), else accept the chunk and update both counters.

</details>

---

← [Day 28](./day_28.md) | [Check Solutions](./solutions/day_29_solutions.md) | [Day 30](./day_30.md) →
