# RAG, LangChain v1.0+, & LangGraph Implementation Exercises

Hands-on exercises covering the full modern RAG & agentic workflow stack: recursive chunking with metadata, pure-NumPy dense retrieval, hybrid BM25 + dense RRF fusion, modern LCEL chains, Pydantic structured outputs, groundedness/citation verification, LangGraph `StateGraph` tool-calling agents, and human-in-the-loop `interrupt()` / `Command` flows.

> **How to use this worksheet**
> 1. Load the **Shared Fixture** below (`practice_rag.py`). Every problem works **offline without an API key** using deterministic fake embeddings / mock runnables—real provider drop-ins (`init_chat_model`, `OpenAIEmbeddings`) are noted in comments.
> 2. Solve problems 1–3 before tackling hybrid retrieval and LangGraph orchestration.
> 3. Expand `<details>` in **Solutions** to compare your implementation and design tradeoffs.
>
> **Version note:** Written for **Python 3.11+**, **NumPy 2.x**, **Pydantic v2**, **LangChain v1.0+** (`langchain_core` LCEL + `with_structured_output`), and **LangGraph** (`StateGraph`, `ToolNode`, `tools_condition`, `InMemorySaver`, `interrupt`, `Command`).

---

## Shared Fixture

```python
from __future__ import annotations

import numpy as np

RAW_DOCS: list[dict[str, object]] = [
    {
        "doc_id": "refund-policy",
        "source": "policies/refunds.md",
        "updated": "2026-01-15",
        "text": (
            "Customers may request a full refund within 30 days of purchase for unused items. "
            "Digital subscriptions are refundable within 7 days of the initial billing date.\n\n"
            "Refunds are issued to the original payment method within 5 business days after "
            "warehouse inspection. Opened hardware incurs a 15% restocking fee unless defective."
        ),
    },
    {
        "doc_id": "shipping-sla",
        "source": "policies/shipping.md",
        "updated": "2026-02-01",
        "text": (
            "Standard shipping delivers within 3 to 5 business days across the continental US. "
            "Express overnight shipping is available for orders placed before 2 PM EST.\n\n"
            "International shipments may require customs clearance adding 2 to 7 extra days. "
            "Free shipping applies automatically to orders totaling $75 or more."
        ),
    },
    {
        "doc_id": "warranty-terms",
        "source": "policies/warranty.md",
        "updated": "2026-02-10",
        "text": (
            "All hardware includes a 2-year limited warranty covering manufacturing defects. "
            "Accidental damage and liquid spills are excluded unless CarePlus is purchased.\n\n"
            "To file a claim, provide the order ID, serial number, and a short fault description. "
            "Defective replacements ship via express courier at no additional charge."
        ),
    },
]

# Deterministic bag-of-keywords embedding helper (offline stand-in for real embedding APIs)
VOCAB = [
    "refund", "days", "subscription", "restocking", "fee", "payment",
    "shipping", "express", "free", "international", "customs", "business",
    "warranty", "hardware", "defect", "claim", "careplus", "replacement",
    "order", "purchase",
]

def fake_embed(texts: list[str]) -> np.ndarray:
    mat = np.zeros((len(texts), len(VOCAB)), dtype=np.float32)
    for i, text in enumerate(texts):
        tokens = text.lower().replace(".", "").replace(",", "").split()
        for tok in tokens:
            if tok in VOCAB:
                mat[i, VOCAB.index(tok)] += 1.0
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
    return mat / norms
```

---

## Easy

### Problem 1: Recursive Character Chunking with Overlap & Metadata
- **Goal:** Implement `recursive_chunk(text, chunk_size=140, overlap=30, separators=("\n\n", "\n", ". ", " ", "")) -> list[str]` and wrap `RAW_DOCS` into chunk dicts carrying `chunk_id`, `doc_id`, `source`, `updated`, and `char_start` / `char_len`.
- **Input:** `RAW_DOCS`, `chunk_size=140`, `overlap=30`.
- **Expected Output:**
  - Every chunk has `len(text) <= 140`.
  - Consecutive chunks share trailing/leading context when overlap applies.
  - Every chunk retains its parent document metadata (`source`, `doc_id`, `updated`).
- **Hints:** Split on the coarsest separator first; only recurse to the next separator for pieces that still exceed `chunk_size`, then greedily merge adjacent pieces up to `chunk_size` with overlap carry-over.

### Problem 2: Dense Cosine Similarity Retriever in Pure NumPy
- **Goal:** Build `DenseRetriever(chunks, embed_fn=fake_embed)` with a `.search(query: str, k: int = 3, source_filter: str | None = None)` method that pre-normalizes chunk vectors once at index time and supports optional metadata pre-filtering.
- **Input:** Chunks from Problem 1; query `"express shipping customs delay"`.
- **Expected Output:**
  - Returns top `k` dicts with `"score"` (float cosine similarity in `[-1, 1]`) ordered descending.
  - Top hit comes from `policies/shipping.md`.
  - Passing `source_filter="policies/warranty.md"` returns only warranty chunks.
- **Hints:** With L2-normalized vectors, cosine similarity is simply a single matrix-vector product `self.embs @ q_vec`.

### Problem 3: Grounded Context & Citation Formatter
- **Goal:** Write `format_context(hits: list[dict]) -> tuple[str, list[dict]]` that formats retrieved chunks into numbered blocks `[1] (policies/refunds.md) ...` and returns a clean citation table mapping citation index → `{doc_id, source, chunk_id}`.
- **Input:** Top-3 retrieved hits from Problem 2.
- **Expected Output:**
  - `context_str`: newline-separated blocks starting with `[1]`, `[2]`, `[3]`.
  - `citations`: list of 3 dicts aligned 1-indexed with `[1]..[3]`.
- **Hints:** Keep the citation IDs explicit and short (`[1]`, `[2]`)—LLMs cite integers far more reliably than long UUIDs.

---

## Medium

### Problem 4: Hybrid BM25 + Dense Retrieval with Reciprocal Rank Fusion (RRF)
- **Goal:** Implement a compact pure-Python `BM25Index` (`k1=1.5, b=0.75`), then combine BM25 ranking and `DenseRetriever` ranking using **Reciprocal Rank Fusion**:
  $$\text{RRF}(d) = \sum_{r \in \text{rankers}} \frac{1}{k_{\text{rrf}} + \text{rank}_r(d)}$$
- **Input:** Chunks from Problem 1, query `"15% restocking fee opened hardware"` (contains exact lexical tokens like `15%` and `opened` not in `VOCAB`!), `k_rrf = 60`, `top_k = 3`.
- **Expected Output:**
  - Refund policy chunk containing `15% restocking fee` ranks #1 after RRF fusion even though dense `VOCAB` misses `"15%"` and `"opened"`.
  - Scores are deterministic floats ordered descending.
- **Hints:** RRF operates purely on **ranks** (1-indexed), so you never need to normalize incompatible BM25 vs cosine score scales!

### Problem 5: Modern LCEL RAG Chain (`Runnable | Prompt | LLM | Parser`)
- **Goal:** Wire a runnable RAG chain using **LangChain v1.0+ LCEL**:
  `{"context": retrieve_runnable, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()`
  Use `FakeListChatModel` (or a tiny `RunnableLambda` fallback if `langchain_core` isn't installed) so the chain runs end-to-end offline.
- **Input:** Question `"How long do I have to refund a digital subscription?"`.
- **Expected Output:**
  - Invoking `chain.invoke(question)` executes retrieval → prompt formatting → LLM → string output parser in a single composable pipeline.
  - Print or inspect the rendered prompt confirming retrieved context was injected.
- **Hints:** Use `ChatPromptTemplate.from_messages([("system", ...), ("human", ...)])` and compose via `|` (LCEL pipe operator).

### Problem 6: Structured Output Extraction (`with_structured_output` + Pydantic v2)
- **Goal:** Define a Pydantic v2 schema `RagAnswer` with fields:
  - `answer: str`
  - `citation_ids: list[int]`
  - `confidence: float` (`0.0 <= c <= 1.0`)
  - `abstained: bool`
  Demonstrate both the modern LangChain `model.with_structured_output(RagAnswer)` call pattern and offline validation of structured JSON output via `RagAnswer.model_validate_json(...)`.
- **Input:** Sample valid JSON response and an invalid JSON response (`confidence=1.5`).
- **Expected Output:**
  - Valid payload parses into a typed `RagAnswer` instance.
  - Invalid payload (`confidence=1.5`) raises `pydantic.ValidationError`.
- **Hints:** Use `Field(ge=0.0, le=1.0)` for bounds validation and instruct the model to set `abstained=True` when context is insufficient.

### Problem 7: Deterministic Groundedness & Citation Coverage Checker
- **Goal:** Implement `check_groundedness(answer: RagAnswer, num_chunks: int, context_text: str) -> dict[str, object]` verifying:
  1. Every cited ID is in `1..num_chunks` (no hallucinated `[9]` citations!),
  2. Non-abstained answers have at least 1 citation,
  3. Numeric claims (`30`, `7`, `15%`, etc.) in `answer.answer` actually appear in `context_text`.
- **Input:** Test one grounded answer (`"Digital subscriptions are refundable within 7 days [1]."`) and one hallucinated answer (`"Refunds take 90 days [4]."`).
- **Expected Output:**
  - Grounded answer returns `{"ok": True, "invalid_citations": [], "unsupported_numbers": []}`.
  - Hallucinated answer returns `ok=False`, flagging `[4]` and `"90"`.
- **Hints:** Extract numeric tokens with `re.findall(r"\b\d+(?:\.\d+)?%?", text)` and compare normalized sets.

---

## Advanced

### Problem 8: LangGraph `StateGraph` RAG Agent (`ToolNode` + `tools_condition`)
- **Goal:** Build a LangGraph `StateGraph(MessagesState)` that lets an agent decide whether to call a `@tool def search_policies(query: str) -> str:` tool, routes via `tools_condition`, executes tools via `ToolNode`, and loops back to the agent node until a final answer is produced (or stops cleanly). Include a mock bound model so the graph compiles and runs offline when no API key is set.
- **Input:** User message `"Does standard warranty cover liquid spills?"`.
- **Expected Output:**
  - Trace shows: `START -> agent -> tools (search_policies) -> agent -> END`.
  - Final AI message references CarePlus / exclusion of liquid spills from `policies/warranty.md`.
- **Hints:** Use `graph.add_conditional_edges("agent", tools_condition)` and `graph.add_edge("tools", "agent")`; pass `config={"recursion_limit": 6}` to bound loops.

### Problem 9: Human-in-the-Loop Approval with `interrupt()` & `Command`
- **Goal:** Build a LangGraph workflow for a high-risk customer action (e.g., issuing a refund above `$200`) that:
  1. Drafts the refund decision in node `"draft"`,
  2. Pauses in node `"human_review"` using `interrupt({"amount": ..., "reason": ...})`,
  3. Resumes via `Command(resume={"approved": True | False})` backed by `InMemorySaver()`,
  4. Executes `"issue_refund"` if approved or `"reject_refund"` otherwise.
- **Input:** `{"order_id": "O9", "amount": 490.0, "reason": "defective unit"}` on thread `"t-1"`.
- **Expected Output:**
  - First `graph.invoke(...)` pauses and returns `"__interrupt__"` payload containing `amount: 490.0`.
  - Second `graph.invoke(Command(resume={"approved": True}), config=cfg)` resumes cleanly and sets `status="ISSUED"`.
  - Resuming with `{"approved": False}` on a fresh thread sets `status="REJECTED"`.
- **Hints:** `interrupt()` **requires** a checkpointer (e.g. `InMemorySaver()`) and a stable `thread_id` in `config={"configurable": {"thread_id": "..."}}`.

### Problem 10: Mini RAG Retrieval Evaluation Harness (`Recall@K`, `MRR`, Precision)
- **Goal:** Implement `evaluate_retriever(retriever, eval_set, k=2) -> dict[str, float]` computing **Recall@K**, **Hit Rate@K**, and **Mean Reciprocal Rank (MRR)** plus average query latency in milliseconds. Compare `DenseRetriever` vs `HybridRRFRetriever` on a 4-query golden set!
- **Input:** Queries paired with expected `doc_id`s:
  - `("7 day digital subscription refund", {"refund-policy"})`
  - `("15% restocking fee opened hardware", {"refund-policy"})`
  - `("free shipping $75 threshold", {"shipping-sla"})`
  - `("liquid spills excluded accidental damage", {"warranty-terms"})`
- **Expected Output:**
  - Summary dict with `recall_at_k`, `hit_rate_at_k`, `mrr`, and `avg_ms` for both retrievers.
  - Hybrid RRF equals or beats pure dense retrieval (especially on exact-term queries).
- **Hints:** For each query, find the first 1-indexed rank whose `doc_id` is in `relevant`; reciprocal rank is `1 / rank` (or `0.0` if absent).

---

## Solutions

<details>
<summary>Click to expand Solution #1 (Recursive Chunking with Overlap & Metadata)</summary>

```python
def _split_recursive(text: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    if len(text) <= chunk_size or not separators:
        return [text] if text else []
    sep, rest = separators[0], separators[1:]
    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    if sep not in text:
        return _split_recursive(text, chunk_size, rest)
    parts = [p for p in text.split(sep) if p]
    out: list[str] = []
    for p in parts:
        piece = p if sep == "\n\n" else p
        if len(piece) <= chunk_size:
            out.append(piece)
        else:
            out.extend(_split_recursive(piece, chunk_size, rest))
    return out

def recursive_chunk(
    text: str,
    chunk_size: int = 140,
    overlap: int = 30,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ", ""),
) -> list[str]:
    pieces = _split_recursive(text, chunk_size, separators)
    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        candidate = f"{buf} {piece}".strip() if buf else piece
        if len(candidate) <= chunk_size:
            buf = candidate
        else:
            if buf:
                chunks.append(buf)
            tail = buf[-overlap:].lstrip() if overlap > 0 and buf else ""
            if tail and len(tail) + 1 + len(piece) <= chunk_size:
                buf = f"{tail} {piece}"
            else:
                buf = piece[:chunk_size]
    if buf:
        chunks.append(buf)
    return chunks

def chunk_documents(docs: list[dict[str, object]], chunk_size: int = 140, overlap: int = 30) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for doc in docs:
        pieces = recursive_chunk(str(doc["text"]), chunk_size=chunk_size, overlap=overlap)
        for idx, text in enumerate(pieces):
            out.append({
                "chunk_id": f"{doc['doc_id']}#{idx}",
                "doc_id": doc["doc_id"],
                "source": doc["source"],
                "updated": doc["updated"],
                "text": text,
                "char_len": len(text),
            })
    return out

CHUNKS = chunk_documents(RAW_DOCS, chunk_size=140, overlap=30)
assert len(CHUNKS) >= 6
assert all(len(c["text"]) <= 140 for c in CHUNKS)
assert all({"chunk_id", "doc_id", "source", "updated"} <= c.keys() for c in CHUNKS)
```
**Key Takeaway:** Always preserve `doc_id`, `source`, and timestamp metadata on every chunk—you need them for filtering, citations, and incremental re-indexing.
</details>

<details>
<summary>Click to expand Solution #2 (Pure-NumPy Dense Cosine Retriever)</summary>

```python
class DenseRetriever:
    def __init__(self, chunks: list[dict[str, object]], embed_fn=fake_embed) -> None:
        self.chunks = chunks
        self.embed_fn = embed_fn
        raw = np.asarray(embed_fn([str(c["text"]) for c in chunks]), dtype=np.float32)
        norms = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        self.embs = raw / norms

    def search(self, query: str, k: int = 3, source_filter: str | None = None) -> list[dict[str, object]]:
        q = np.asarray(self.embed_fn([query]), dtype=np.float32)[0]
        q /= max(float(np.linalg.norm(q)), 1e-12)
        scores = self.embs @ q

        if source_filter is not None:
            idxs = [i for i, c in enumerate(self.chunks) if c["source"] == source_filter]
        else:
            idxs = list(range(len(self.chunks)))

        ranked = sorted(idxs, key=lambda i: float(scores[i]), reverse=True)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in ranked]

dense = DenseRetriever(CHUNKS)
hits = dense.search("express shipping customs delay", k=3)
assert hits[0]["source"] == "policies/shipping.md"
w_hits = dense.search("express shipping", k=2, source_filter="policies/warranty.md")
assert all(h["source"] == "policies/warranty.md" for h in w_hits)
```
**Key Takeaway:** Pre-normalizing chunk embeddings reduces every query to a single BLAS dot product (`O(N * D)`). For `>100k` chunks, swap the flat scan for FAISS/HNSW or a vector database.
</details>

<details>
<summary>Click to expand Solution #3 (Context & Citation Formatter)</summary>

```python
def format_context(hits: list[dict[str, object]]) -> tuple[str, list[dict[str, object]]]:
    lines: list[str] = []
    citations: list[dict[str, object]] = []
    for idx, hit in enumerate(hits, start=1):
        lines.append(f"[{idx}] ({hit['source']}) {hit['text']}")
        citations.append({
            "id": idx,
            "doc_id": hit["doc_id"],
            "source": hit["source"],
            "chunk_id": hit["chunk_id"],
        })
    return "\n\n".join(lines), citations

ctx, cits = format_context(hits)
assert ctx.startswith("[1] (policies/shipping.md)")
assert len(cits) == 3 and cits[0]["id"] == 1
```
**Key Takeaway:** Numbered `[1]`, `[2]` markers make downstream regex/LLM citation checks trivial and human-readable.
</details>

<details>
<summary>Click to expand Solution #4 (Hybrid BM25 + Dense RRF Fusion)</summary>

```python
import math
import re
from collections import Counter

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9%$]+", text.lower())

class BM25Index:
    def __init__(self, chunks: list[dict[str, object]], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [tokenize(str(c["text"])) for c in chunks]
        self.tfs = [Counter(d) for d in self.docs]
        self.lens = [len(d) for d in self.docs]
        self.avgdl = sum(self.lens) / max(len(self.lens), 1)
        self.df: Counter[str] = Counter()
        for tf in self.tfs:
            for term in tf:
                self.df[term] += 1

    def search(self, query: str, k: int = 5) -> list[dict[str, object]]:
        q_terms = tokenize(query)
        n = len(self.docs)
        scores = np.zeros(n, dtype=np.float64)
        for i, (tf, dl) in enumerate(zip(self.tfs, self.lens)):
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                df = self.df[term]
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-12))
                scores[i] += idf * (f * (self.k1 + 1.0)) / denom
        ranked = np.argsort(scores)[::-1][:k]
        return [{**self.chunks[int(i)], "score": float(scores[int(i)])} for i in ranked]

class HybridRRFRetriever:
    def __init__(self, chunks: list[dict[str, object]], k_rrf: int = 60) -> None:
        self.dense = DenseRetriever(chunks)
        self.bm25 = BM25Index(chunks)
        self.by_id = {str(c["chunk_id"]): c for c in chunks}
        self.k_rrf = k_rrf

    def search(self, query: str, k: int = 3, pool: int = 10) -> list[dict[str, object]]:
        rrf_scores: dict[str, float] = {}
        for results in (self.dense.search(query, k=pool), self.bm25.search(query, k=pool)):
            for rank, hit in enumerate(results, start=1):
                cid = str(hit["chunk_id"])
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.k_rrf + rank)
        top_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:k]
        return [{**self.by_id[cid], "score": rrf_scores[cid]} for cid in top_ids]

hybrid = HybridRRFRetriever(CHUNKS)
h_hits = hybrid.search("15% restocking fee opened hardware", k=3)
assert "15%" in str(h_hits[0]["text"])
```
**Key Takeaway:** RRF is the production default for hybrid search because it fuses lexical exact matches (SKUs, percentages, error codes) with semantic matches without brittle score calibration.
</details>

<details>
<summary>Click to expand Solution #5 (Modern LCEL RAG Chain)</summary>

```python
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY using the numbered context. Cite sources like [1].\n\n{context}"),
    ("human", "{question}"),
])

# Swap FakeListChatModel for init_chat_model("gpt-4.1-mini") or ChatGoogleGenerativeAI(...) in production
llm = FakeListChatModel(
    responses=["Digital subscriptions are refundable within 7 days of billing [1]."]
)

def retrieve_context(q: str) -> str:
    ctx_str, _ = format_context(hybrid.search(q, k=2))
    return ctx_str

rag_chain = (
    {"context": RunnableLambda(retrieve_context), "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

answer_text = rag_chain.invoke("How long do I have to refund a digital subscription?")
assert "[1]" in answer_text and "7 days" in answer_text
```
**Key Takeaway:** Modern LCEL pipelines compose runnables with `|`, gaining streaming (`.stream()`), batching (`.batch()`), and async (`.ainvoke()`) out of the box.
</details>

<details>
<summary>Click to expand Solution #6 (Structured Output with Pydantic v2)</summary>

```python
from pydantic import BaseModel, Field, ValidationError

class RagAnswer(BaseModel):
    answer: str
    citation_ids: list[int] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    abstained: bool = False

# Production usage with a real chat model:
# structured_llm = llm.with_structured_output(RagAnswer)
# result: RagAnswer = (prompt | structured_llm).invoke({"context": ctx, "question": q})

valid_json = '{"answer":"Digital subscriptions are refundable within 7 days [1].","citation_ids":[1],"confidence":0.94,"abstained":false}'
parsed = RagAnswer.model_validate_json(valid_json)
assert parsed.citation_ids == [1] and parsed.confidence == 0.94

bad_json = '{"answer":"Sure!","citation_ids":[1],"confidence":1.5,"abstained":false}'
try:
    RagAnswer.model_validate_json(bad_json)
except ValidationError:
    pass
else:
    raise AssertionError("Expected ValidationError for confidence > 1.0")
```
**Key Takeaway:** `with_structured_output(Schema)` delegates JSON/tool-schema enforcement directly to the provider API, replacing brittle manual regex JSON scraping.
</details>

<details>
<summary>Click to expand Solution #7 (Deterministic Groundedness Checker)</summary>

```python
def check_groundedness(answer: RagAnswer, num_chunks: int, context_text: str) -> dict[str, object]:
    invalid_citations = [cid for cid in answer.citation_ids if not (1 <= cid <= num_chunks)]
    needs_citation = (not answer.abstained) and len(answer.citation_ids) == 0

    ctx_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?", context_text))
    # Strip bracketed citation markers [1] before extracting numeric claims
    ans_clean = re.sub(r"\[\d+\]", "", answer.answer)
    ans_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?", ans_clean))
    unsupported_numbers = sorted(ans_nums - ctx_nums)

    ok = (not invalid_citations) and (not needs_citation) and (not unsupported_numbers)
    return {
        "ok": ok,
        "invalid_citations": invalid_citations,
        "missing_citation": needs_citation,
        "unsupported_numbers": unsupported_numbers,
    }

sample_ctx = "Digital subscriptions are refundable within 7 days of the initial billing date."
good = RagAnswer(answer="Digital subscriptions are refundable within 7 days [1].", citation_ids=[1], confidence=0.95)
bad = RagAnswer(answer="Refunds take 90 days [4].", citation_ids=[4], confidence=0.9)

assert check_groundedness(good, 2, sample_ctx)["ok"] is True
res_bad = check_groundedness(bad, 2, sample_ctx)
assert res_bad["ok"] is False
assert res_bad["invalid_citations"] == [4]
assert res_bad["unsupported_numbers"] == ["90"]
```
**Key Takeaway:** Cheap deterministic guardrails catch hallucinated citation IDs and altered numbers in `<1 ms` before falling back to an expensive LLM-as-a-judge pass.
</details>

<details>
<summary>Click to expand Solution #8 (LangGraph `StateGraph` + `ToolNode`)</summary>

```python
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

@tool
def search_policies(query: str) -> str:
    """Search company policy documents for shipping, refunds, and warranties."""
    ctx_str, _ = format_context(hybrid.search(query, k=2))
    return ctx_str

def agent_node(state: MessagesState) -> dict[str, list]:
    """Offline mock agent; in production call `llm.bind_tools([search_policies]).invoke(state['messages'])`."""
    last = state["messages"][-1]
    if isinstance(last, ToolMessage):
        return {
            "messages": [
                AIMessage(
                    content=f"Based on policy search: {last.content.splitlines()[0]} "
                            "Accidental damage and liquid spills are excluded unless CarePlus is purchased."
                )
            ]
        }
    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_policies",
                    "args": {"query": str(last.content)},
                    "id": "call_1",
                }],
            )
        ]
    }

builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode([search_policies]))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")
graph = builder.compile()

final_state = graph.invoke(
    {"messages": [HumanMessage(content="Does standard warranty cover liquid spills?")]},
    config={"recursion_limit": 6},
)
assert any(isinstance(m, ToolMessage) for m in final_state["messages"])
assert "CarePlus" in final_state["messages"][-1].content
```
**Key Takeaway:** `tools_condition` inspects the latest `AIMessage.tool_calls` automatically—routing to `"tools"` when calls exist or `END` otherwise. Always cap `recursion_limit` in production.
</details>

<details>
<summary>Click to expand Solution #9 (Human-in-the-Loop `interrupt` / `Command`)</summary>

```python
from typing import TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

class RefundState(TypedDict, total=False):
    order_id: str
    amount: float
    reason: str
    approved: bool
    status: str

def draft_node(state: RefundState) -> RefundState:
    return {"status": "PENDING_REVIEW"}

def human_review_node(state: RefundState) -> Command:
    decision = interrupt({
        "order_id": state["order_id"],
        "amount": state["amount"],
        "reason": state["reason"],
    })
    approved = bool(decision.get("approved", False))
    goto = "issue_refund" if approved else "reject_refund"
    return Command(goto=goto, update={"approved": approved})

def issue_refund_node(state: RefundState) -> RefundState:
    return {"status": "ISSUED"}

def reject_refund_node(state: RefundState) -> RefundState:
    return {"status": "REJECTED"}

b = StateGraph(RefundState)
b.add_node("draft", draft_node)
b.add_node("human_review", human_review_node)
b.add_node("issue_refund", issue_refund_node)
b.add_node("reject_refund", reject_refund_node)
b.add_edge(START, "draft")
b.add_edge("draft", "human_review")
b.add_edge("issue_refund", END)
b.add_edge("reject_refund", END)

hitl_graph = b.compile(checkpointer=InMemorySaver())

cfg1 = {"configurable": {"thread_id": "t-1"}}
paused = hitl_graph.invoke({"order_id": "O9", "amount": 490.0, "reason": "defective unit"}, config=cfg1)
assert "__interrupt__" in paused
resumed = hitl_graph.invoke(Command(resume={"approved": True}), config=cfg1)
assert resumed["status"] == "ISSUED"

cfg2 = {"configurable": {"thread_id": "t-2"}}
hitl_graph.invoke({"order_id": "O9", "amount": 490.0, "reason": "changed mind"}, config=cfg2)
rejected = hitl_graph.invoke(Command(resume={"approved": False}), config=cfg2)
assert rejected["status"] == "REJECTED"
```
**Key Takeaway:** `interrupt()` checkpoints exact graph state and suspends without blocking a worker thread. In production, swap `InMemorySaver` for Postgres/SQLite checkpointer so approvals survive restarts.
</details>

<details>
<summary>Click to expand Solution #10 (Retrieval Evaluation Harness)</summary>

```python
import time

EVAL_SET: list[tuple[str, set[str]]] = [
    ("7 day digital subscription refund", {"refund-policy"}),
    ("15% restocking fee opened hardware", {"refund-policy"}),
    ("free shipping $75 threshold", {"shipping-sla"}),
    ("liquid spills excluded accidental damage", {"warranty-terms"}),
]

def evaluate_retriever(retriever, eval_set: list[tuple[str, set[str]]], k: int = 2) -> dict[str, float]:
    recalls, hits, rrs, times_ms = [], [], [], []
    for query, relevant in eval_set:
        t0 = time.perf_counter()
        results = retriever.search(query, k=k)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        retrieved_docs = [str(r["doc_id"]) for r in results]
        unique_rel_found = relevant & set(retrieved_docs)
        recalls.append(len(unique_rel_found) / len(relevant))
        hits.append(1.0 if unique_rel_found else 0.0)
        rr = 0.0
        for rank, doc_id in enumerate(retrieved_docs, start=1):
            if doc_id in relevant:
                rr = 1.0 / rank
                break
        rrs.append(rr)
    return {
        "recall_at_k": float(np.mean(recalls)),
        "hit_rate_at_k": float(np.mean(hits)),
        "mrr": float(np.mean(rrs)),
        "avg_ms": float(np.mean(times_ms)),
    }

dense_metrics = evaluate_retriever(dense, EVAL_SET, k=2)
hybrid_metrics = evaluate_retriever(hybrid, EVAL_SET, k=2)
assert hybrid_metrics["hit_rate_at_k"] >= dense_metrics["hit_rate_at_k"]
assert hybrid_metrics["mrr"] >= dense_metrics["mrr"]
```
**Key Takeaway:** Always measure retrieval (`Recall@K`, `MRR`) *independently* from generation—most "bad RAG answers" are actually retrieval misses.
</details>

---

## Self-Assessment Checklist

- [ ] Can chunk documents recursively with overlap while keeping full provenance metadata.
- [ ] Can build both pure-NumPy dense search and hybrid BM25 + RRF fusion.
- [ ] Can compose modern LCEL chains and enforce typed outputs with Pydantic v2 + `with_structured_output`.
- [ ] Can verify citation IDs and numeric claims deterministically before serving answers.
- [ ] Can build a LangGraph `StateGraph` agent (`ToolNode` + `tools_condition`) and a checkpointed HITL `interrupt()` / `Command` workflow.

---

## Related Notes

- [Text Splitters](../06_Generative_AI/text_splitters.md) & [Embeddings](../06_Generative_AI/embeddings.md) — recursive chunking, vector normalization
- [Retrievers](../06_Generative_AI/retrievers.md) & [RAG Pipeline](../06_Generative_AI/rag_pipeline.md) — dense, BM25, RRF hybrid search, evaluation
- [LangChain Basics](../06_Generative_AI/langchain_basics.md) & [Structured Outputs & Tools](../06_Generative_AI/structured_outputs_and_tools.md) — LCEL, Pydantic v2, `with_structured_output`
- [LangGraph Basics](../06_Generative_AI/langgraph_basics.md) — `StateGraph`, `ToolNode`, `interrupt()` / `Command` HITL flows
- [Linear Algebra](../02_NumPy/linear_algebra.md) — cosine similarity & dot-product retrieval math
