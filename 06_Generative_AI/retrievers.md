# Retrievers

A **retriever** is a standardized interface that takes a natural-language query string and returns a ranked `list[Document]`. Unlike a raw vector store (which exposes backend-specific search methods and stores/deletes vectors), a retriever implements LangChain's `Runnable` protocol (`.invoke()`, `.batch()`, `.ainvoke()`), making it directly composable in LCEL pipelines.

> **Package & Version Compatibility (LangChain v1.0+)**
> - Core interface: `from langchain_core.retrievers import BaseRetriever` (`langchain-core`)
> - Vector store wrapper: `vector_store.as_retriever(...)` (built into `langchain-core`)
> - Optional BM25 dependency for hybrid search: `rank-bm25` (`pip install rank-bm25`)
> - Optional local reranker: `sentence-transformers` (`CrossEncoder`) or API rerankers like `cohere`
> - **Legacy helpers moved to `langchain-classic`:** `MultiQueryRetriever`, `ContextualCompressionRetriever`, `EnsembleRetriever`, `ParentDocumentRetriever`, and `SelfQueryRetriever` moved out of core `langchain` into **`langchain-classic`** in LangChain v1.0+. Prefer writing transparent LCEL functions or custom `BaseRetriever` subclasses instead of depending on legacy abstractions.

---

## Important Syntax

| Syntax / Import | Purpose |
| :--- | :--- |
| `from langchain_core.retrievers import BaseRetriever` | Abstract base class implementing `.invoke()`, `.batch()`, `.ainvoke()` |
| `from langchain_core.callbacks import CallbackManagerForRetrieverRun` | Typed callback manager passed into `_get_relevant_documents` |
| `retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": 4})` | Top-`k` semantic similarity retriever |
| `retriever = store.as_retriever(search_type="mmr", search_kwargs={"k": 4, "fetch_k": 20, "lambda_mult": 0.5})` | Diverse MMR retriever to suppress near-duplicate chunks |
| `retriever = store.as_retriever(search_type="similarity_score_threshold", search_kwargs={"k": 4, "score_threshold": 0.7})` | Drops low-relevance chunks below normalized relevance threshold |
| `retriever.invoke("query")` | Synchronous retrieval returning `list[Document]` |
| `retriever.batch(["q1", "q2"])` | Batch retrieval returning `list[list[Document]]` |
| `await retriever.ainvoke("query")` | Async retrieval for FastAPI / concurrent pipelines |
| `def _get_relevant_documents(self, query: str, *, run_manager: ...) -> list[Document]:` | Required method when subclassing `BaseRetriever` |
| `async def _aget_relevant_documents(self, query: str, *, run_manager: ...) -> list[Document]:` | Optional async override for custom `BaseRetriever` subclasses |

---

## Commonly Used Methods & Functions

| Retriever / Pattern | Key Parameters | How It Works |
| :--- | :--- | :--- |
| `as_retriever("similarity")` | `k`, `filter` | Standard nearest-neighbor dense lookup |
| `as_retriever("mmr")` | `k`, `fetch_k`, `lambda_mult`, `filter` | Balances relevance vs. diversity among candidates |
| `as_retriever("similarity_score_threshold")` | `k`, `score_threshold`, `filter` | Filters out irrelevant noise (returns fewer than `k` or `[]`) |
| **Hybrid (BM25 + Dense + RRF)** | `rrf_k=60`, `weights` | Combines exact lexical matching with semantic vectors via Reciprocal Rank Fusion |
| **Cross-Encoder / API Reranking** | `top_n`, `fetch_k` | Fast bi-encoder recall followed by accurate pairwise `(query, doc)` scoring |
| **Multi-Query Expansion (LCEL)** | `num_queries=3` | Uses an LLM to rewrite the query from several angles, retrieves for each, deduplicates |
| **Custom `BaseRetriever`** | Pydantic fields + `_get_relevant_documents` | Plug any SQL/API/hybrid/rerank logic straight into LCEL chains |

> **RRF Formula (Reciprocal Rank Fusion):**
> $$\text{RRF}(d) = \sum_{r \in \text{rankings}} \frac{w_r}{k + \text{rank}_r(d)}$$
> where $\text{rank}_r(d)$ is the 1-based position of document $d$ in retriever $r$ and $k$ (typically `60`) dampens the impact of extreme top ranks. RRF needs **no score normalization** because it operates strictly on rank positions!

---

## Syntax Examples with Expected Outputs

### 1. Vector Store Retrievers (`similarity`, `mmr`, `similarity_score_threshold`)

```python
import hashlib
import math
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore


class HashEmbeddings(Embeddings):
    """Offline deterministic embeddings for runnable examples."""

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * 16
        for tok in text.lower().split():
            vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 16] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


docs = [
    Document(id="1", page_content="LCEL connects runnables using the pipe operator.", metadata={"src": "lcel.md"}),
    Document(id="2", page_content="BM25 ranks exact keyword matches using TF-IDF weighting.", metadata={"src": "bm25.md"}),
    Document(id="3", page_content="RRF merges dense and sparse rankings without score calibration.", metadata={"src": "rrf.md"}),
    Document(id="4", page_content="RRF merges vector and BM25 rankings cleanly.", metadata={"src": "rrf2.md"}),
]

store = InMemoryVectorStore.from_documents(docs, embedding=HashEmbeddings())

sim_retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": 2})
mmr_retriever = store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 2, "fetch_k": 4, "lambda_mult": 0.4},
)
thresh_retriever = store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 4, "score_threshold": 0.35},
)

print("Similarity:", [d.id for d in sim_retriever.invoke("RRF merges BM25 rankings")])
print("MMR:", [d.id for d in mmr_retriever.invoke("RRF merges BM25 rankings")])
print("Threshold:", [d.id for d in thresh_retriever.invoke("RRF merges BM25 rankings")])
print("Batch:", [[d.id for d in res] for res in sim_retriever.batch(["LCEL pipe", "BM25 keyword"])])
```

**Expected Output (deterministic):**
```text
Similarity: ['4', '3']
MMR: ['4', '2']
Threshold: ['4', '3', '2']
Batch: [['1', '2'], ['2', '4']]
```

---

### 2. Custom `BaseRetriever` Subclass (Sync + Async Ready)

`BaseRetriever` inherits from Pydantic `BaseModel`, so declare fields with type annotations (use `ConfigDict(arbitrary_types_allowed=True)` if storing non-Pydantic objects like clients or functions).

```python
from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class KeywordBoostRetriever(BaseRetriever):
    """Example custom retriever filtering by required keyword and limit."""

    documents: list[Document]
    k: int = 3

    def _score(self, query: str, doc: Document) -> int:
        query_terms = set(query.lower().split())
        doc_terms = set(doc.page_content.lower().split())
        return len(query_terms & doc_terms)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        scored = [
            (self._score(query, doc), doc)
            for doc in self.documents
        ]
        scored = [(s, d) for s, d in scored if s > 0]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [doc for _, doc in scored[: self.k]]

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun,
    ) -> list[Document]:
        # Delegate to sync logic here; in production, call async I/O clients directly.
        return self._get_relevant_documents(query, run_manager=run_manager.get_sync())


retriever = KeywordBoostRetriever(documents=docs, k=2)
hits = retriever.invoke("BM25 rankings")
print([(d.id, d.metadata["src"]) for d in hits])
```

**Expected Output:**
```text
[('2', 'bm25.md'), ('4', 'rrf2.md')]
```

---

### 3. Multi-Query Expansion Pattern with Pure LCEL (Replaces Legacy `MultiQueryRetriever`)

> Legacy `MultiQueryRetriever` moved to `langchain-classic`. This 25-line LCEL version is transparent, debuggable, and works directly with `with_structured_output`.

```python
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI


class ExpandedQueries(BaseModel):
    queries: list[str] = Field(
        description="3 distinct search queries covering synonyms and sub-aspects."
    )


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Generate 3 concise alternative search queries for the user question "
        "to improve document retrieval recall.",
    ),
    ("human", "{question}"),
])

query_generator = prompt | llm.with_structured_output(ExpandedQueries)


def deduplicate_docs(doc_lists: list[list[Document]]) -> list[Document]:
    seen: set[str] = set()
    unique: list[Document] = []
    for docs in doc_lists:
        for doc in docs:
            key = doc.id or doc.page_content
            if key not in seen:
                seen.add(key)
                unique.append(doc)
    return unique


# Compose: original question -> generate 3 variants -> retrieve in batch -> deduplicate
multi_query_retriever = (
    query_generator
    | RunnableLambda(lambda out: out.queries)
    | sim_retriever.map()
    | RunnableLambda(deduplicate_docs)
)

# docs_found = multi_query_retriever.invoke("How do I combine keyword and semantic search?")
```

**Expected Output (illustrative — requires `OPENAI_API_KEY`):**
```text
Generated queries:
1. "hybrid search BM25 dense vector retrieval"
2. "reciprocal rank fusion combining keyword semantic results"
3. "merge sparse and dense retriever scores RAG"
Deduplicated docs: ['3', '4', '2']
```

---

## Practical Real-World Examples

### Hybrid Search: BM25 + Dense Vector + Reciprocal Rank Fusion (RRF)

Pure dense search often misses **exact error codes, SKUs, acronyms, or function names** (like `ERR_CONN_RESET` or `gpt-4o-mini`). Pure keyword search misses **paraphrases**. Hybrid search with RRF solves both cleanly without requiring `langchain-classic`'s `EnsembleRetriever`.

```python
import math
import re
from collections import Counter
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore
from pydantic import ConfigDict


def tokenize(text: str) -> list[str]:
    """Simple alphanumeric tokenizer preserving underscores and error codes."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def bm25_rank(
    query: str,
    documents: list[Document],
    k1: float = 1.5,
    b: float = 0.75,
    top_k: int = 10,
) -> list[Document]:
    """Minimal dependency-free BM25 scorer (swap with `rank_bm25.BM25Okapi` for large corpora)."""
    if not documents:
        return []
    tokenized_docs = [tokenize(d.page_content) for d in documents]
    doc_lens = [len(t) for t in tokenized_docs]
    avgdl = sum(doc_lens) / len(doc_lens) or 1.0
    n_docs = len(documents)

    df: Counter[str] = Counter()
    for tokens in tokenized_docs:
        for term in set(tokens):
            df[term] += 1

    query_terms = tokenize(query)
    scored: list[tuple[float, int]] = []
    for idx, tokens in enumerate(tokenized_docs):
        tf = Counter(tokens)
        score = 0.0
        for term in query_terms:
            if term not in tf:
                continue
            idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            denom = tf[term] + k1 * (1.0 - b + b * (doc_lens[idx] / avgdl))
            score += idf * (tf[term] * (k1 + 1.0)) / denom
        if score > 0:
            scored.append((score, idx))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [documents[idx] for _, idx in scored[:top_k]]


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    weights: list[float] | None = None,
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[Document]:
    """Fuse multiple ranked Document lists using weighted RRF."""
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for weight, doc_list in zip(weights, ranked_lists):
        for rank, doc in enumerate(doc_list, start=1):
            key = doc.id or doc.page_content
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + weight / (rrf_k + rank)

    ordered_keys = sorted(scores, key=lambda k: scores[k], reverse=True)
    return [doc_map[k] for k in ordered_keys[:top_k]]


class HybridRRFRetriever(BaseRetriever):
    """Combines dense vector search and lexical BM25 using Reciprocal Rank Fusion."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_store: VectorStore
    corpus: list[Document]
    dense_k: int = 10
    sparse_k: int = 10
    final_k: int = 4
    dense_weight: float = 0.6
    sparse_weight: float = 0.4
    rrf_k: int = 60

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        dense_hits = self.vector_store.similarity_search(query, k=self.dense_k)
        sparse_hits = bm25_rank(query, self.corpus, top_k=self.sparse_k)
        return reciprocal_rank_fusion(
            ranked_lists=[dense_hits, sparse_hits],
            weights=[self.dense_weight, self.sparse_weight],
            rrf_k=self.rrf_k,
            top_k=self.final_k,
        )


# Demo (offline with HashEmbeddings)
corpus = [
    Document(id="e1", page_content="Error ERR_4029 indicates an expired TLS client certificate."),
    Document(id="e2", page_content="Renew expired SSL/TLS certificates with certbot renew."),
    Document(id="e3", page_content="Configure connection pool timeouts in SQLAlchemy."),
    Document(id="e4", page_content="Use exponential backoff when HTTP 429 rate limits occur."),
]
hybrid_store = InMemoryVectorStore.from_documents(corpus, embedding=HashEmbeddings())
hybrid = HybridRRFRetriever(vector_store=hybrid_store, corpus=corpus, final_k=2)

results = hybrid.invoke("ERR_4029 TLS certificate")
for d in results:
    print(f"{d.id}: {d.page_content}")
```

**Expected Output (deterministic):**
```text
e1: Error ERR_4029 indicates an expired TLS client certificate.
e2: Renew expired SSL/TLS certificates with certbot renew.
```

---

### Two-Stage Reranking Pattern (Cross-Encoder or Cohere-Style API)

Dense bi-encoders compress query and document separately, which is fast but loses fine-grained word interaction. A **reranker** reads `(query, document)` pairs jointly and dramatically improves precision in the final top-3 to top-5 chunks sent to the LLM.

```python
from typing import Protocol
from langchain_core.documents import Document


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[Document], top_n: int) -> list[Document]: ...


# Option A: Local Cross-Encoder (`pip install sentence-transformers`)
class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, documents: list[Document], top_n: int = 4) -> list[Document]:
        if not documents:
            return []
        pairs = [(query, d.page_content) for d in documents]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(scores, documents), key=lambda x: float(x[0]), reverse=True)
        out: list[Document] = []
        for score, doc in ranked[:top_n]:
            out.append(
                Document(
                    id=doc.id,
                    page_content=doc.page_content,
                    metadata={**doc.metadata, "rerank_score": round(float(score), 4)},
                )
            )
        return out


# Option B: Cohere-style API reranker (`pip install cohere`)
class CohereStyleReranker:
    def __init__(self, client, model: str = "rerank-v3.5") -> None:
        self.client = client
        self.model = model

    def rerank(self, query: str, documents: list[Document], top_n: int = 4) -> list[Document]:
        if not documents:
            return []
        response = self.client.rerank(
            model=self.model,
            query=query,
            documents=[d.page_content for d in documents],
            top_n=min(top_n, len(documents)),
        )
        return [
            Document(
                id=documents[r.index].id,
                page_content=documents[r.index].page_content,
                metadata={**documents[r.index].metadata, "rerank_score": r.relevance_score},
            )
            for r in response.results
        ]


# Two-stage retrieval pipeline: wide recall (k=20) -> precise rerank (top_n=4)
def retrieve_and_rerank(
    query: str,
    base_retriever: BaseRetriever,
    reranker: Reranker,
    top_n: int = 4,
) -> list[Document]:
    candidates = base_retriever.invoke(query)
    return reranker.rerank(query, candidates, top_n=top_n)
```

---

## Common Mistakes & Solutions

| Mistake | Why It Breaks / Hurts | Fix |
| :--- | :--- | :--- |
| ❌ Importing `MultiQueryRetriever` or `ContextualCompressionRetriever` from `langchain.retrievers` | Moved to **`langchain-classic`** in LangChain v1.0+ | ✅ Write a concise LCEL chain / `BaseRetriever` subclass (or explicitly install `langchain-classic` for legacy code) |
| ❌ Setting `k=2` in the first stage before reranking | Reranker can never rescue a relevant chunk that wasn't fetched | ✅ Over-fetch (`k=15`–`30`), then rerank down to `top_n=3`–`5` |
| ❌ Averaging raw BM25 scores and cosine similarity scores directly | BM25 is unbounded `[0, ∞)` while cosine is `[-1, 1]`; BM25 dominates | ✅ Fuse via **RRF** (rank-based) or normalize scores carefully |
| ❌ Deduplicating retrieved docs only by Python object identity `id(doc)` | Two retrievers return distinct `Document` instances for the same chunk | ✅ Deduplicate by `doc.id` or a content hash |
| ❌ Using `similarity_score_threshold` with an uncalibrated threshold like `0.9` | Silently returns `[]` for most queries and causes LLM hallucinations or refusals | ✅ Inspect actual relevance score distributions on a golden eval set first |
| ❌ Forgetting `model_config = ConfigDict(arbitrary_types_allowed=True)` in custom `BaseRetriever` | Pydantic v2 raises `PydanticSchemaGenerationError` for non-Pydantic attributes | ✅ Add `ConfigDict(arbitrary_types_allowed=True)` on the subclass |

---

## When to Use Each Method

| Need | Best Retriever Strategy |
| :--- | :--- |
| Simple semantic QA on clean prose | `as_retriever(search_type="similarity", search_kwargs={"k": 4})` |
| Chunks overlap heavily or contain repeated boilerplate | `as_retriever(search_type="mmr", search_kwargs={"k": 4, "fetch_k": 20, "lambda_mult": 0.5})` |
| Must abstain when nothing relevant exists in corpus | `similarity_score_threshold` (calibrated on eval queries) |
| Users search exact IDs, SKUs, error codes, or acronyms | **Hybrid BM25 + Dense + RRF** |
| High-precision RAG where top-3 context quality is critical | Wide recall (`k=20`) + **Cross-Encoder / Cohere reranker** (`top_n=4`) |
| Vague or multi-faceted user questions | **Multi-Query expansion** with LCEL + deduplication |
| Querying custom SQL, REST search API, or Elasticsearch | Custom `BaseRetriever` subclass |

---

## Practice Exercises

### Easy
1. **Configure MMR Retriever:** Wrap an `InMemoryVectorStore` with `.as_retriever(search_type="mmr", ...)` and verify that changing `lambda_mult` from `1.0` (pure relevance) to `0.0` (max diversity) changes which documents appear.

<details><summary>Solution</summary>

```python
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

docs = [
    Document(id="1", page_content="alpha beta gamma delta"),
    Document(id="2", page_content="alpha beta gamma delta"),
    Document(id="3", page_content="alpha epsilon zeta eta"),
    Document(id="4", page_content="theta iota kappa lambda"),
]
store = InMemoryVectorStore.from_documents(docs, embedding=HashEmbeddings())

pure_rel = store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 2, "fetch_k": 4, "lambda_mult": 1.0},
)
max_div = store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 2, "fetch_k": 4, "lambda_mult": 0.0},
)

print("lambda=1.0:", [d.id for d in pure_rel.invoke("alpha beta gamma")])
print("lambda=0.0:", [d.id for d in max_div.invoke("alpha beta gamma")])
```
</details>

### Easy
2. **Metadata-Scoped Retriever:** Build a retriever from `InMemoryVectorStore` that only returns documents where `doc.metadata["lang"] == "python"` using `search_kwargs={"k": 3, "filter": ...}`.

<details><summary>Solution</summary>

```python
python_retriever = store.as_retriever(
    search_kwargs={
        "k": 3,
        "filter": lambda doc: doc.metadata.get("lang") == "python",
    }
)
# hits = python_retriever.invoke("async web frameworks")
```
</details>

### Medium
3. **Weighted RRF Unit Check:** Given two ranked lists where `doc_a` is #1 in BM25 and #3 in dense, and `doc_b` is #1 in dense and #2 in BM25, write a call to `reciprocal_rank_fusion` with `rrf_k=60` and compare equal weights `[1.0, 1.0]` vs. dense-favored `[0.8, 0.2]`.

<details><summary>Solution</summary>

```python
from langchain_core.documents import Document

a = Document(id="a", page_content="Doc A")
b = Document(id="b", page_content="Doc B")
c = Document(id="c", page_content="Doc C")

bm25_list = [a, b, c]
dense_list = [b, c, a]

equal = reciprocal_rank_fusion([dense_list, bm25_list], weights=[1.0, 1.0], rrf_k=60, top_k=3)
dense_heavy = reciprocal_rank_fusion([dense_list, bm25_list], weights=[0.8, 0.2], rrf_k=60, top_k=3)

print("Equal:", [d.id for d in equal])          # ['b', 'a', 'c']
print("Dense heavy:", [d.id for d in dense_heavy])  # ['b', 'c', 'a']
```
</details>

### Medium
4. **Add Source Deduplication to `BaseRetriever`:** Wrap any existing `BaseRetriever` in a custom `DeduplicatingRetriever(BaseRetriever)` that removes duplicate chunks (by normalized whitespace content) while preserving order and limiting output to `max_docs`.

<details><summary>Solution</summary>

```python
import re
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class DeduplicatingRetriever(BaseRetriever):
    base_retriever: BaseRetriever
    max_docs: int = 4

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        raw_docs = self.base_retriever.invoke(query)
        seen: set[str] = set()
        unique: list[Document] = []
        for doc in raw_docs:
            norm = re.sub(r"\s+", " ", doc.page_content.strip().lower())
            if norm not in seen:
                seen.add(norm)
                unique.append(doc)
            if len(unique) >= self.max_docs:
                break
        return unique
```
</details>

### Advanced
5. **Fallback Chain Retriever:** Implement a `FallbackRetriever(BaseRetriever)` that tries a strict `primary` retriever (e.g., high `score_threshold` or tenant-specific filter) and falls back to a broader `secondary` retriever only when `primary` returns fewer than `min_docs`.

<details><summary>Solution</summary>

```python
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class FallbackRetriever(BaseRetriever):
    primary: BaseRetriever
    secondary: BaseRetriever
    min_docs: int = 2
    max_docs: int = 4

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        docs = self.primary.invoke(query)
        if len(docs) >= self.min_docs:
            return docs[: self.max_docs]

        seen = {d.id or d.page_content for d in docs}
        for d in self.secondary.invoke(query):
            key = d.id or d.page_content
            if key not in seen:
                seen.add(key)
                docs.append(d)
            if len(docs) >= self.max_docs:
                break
        return docs
```
</details>

### Advanced
6. **Reranking `BaseRetriever` Integration:** Wrap a `base_retriever` and any `Reranker` protocol object inside a `RerankingRetriever(BaseRetriever)` so it drops straight into an LCEL RAG chain (`{"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm`).

<details><summary>Solution</summary>

```python
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict


class RerankingRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    base_retriever: BaseRetriever
    reranker: Reranker
    top_n: int = 4

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        candidates = self.base_retriever.invoke(query)
        return self.reranker.rerank(query, candidates, top_n=self.top_n)
```
</details>

---

## Quick Revision Summary

- Retrievers conform to `Runnable` (`.invoke()`, `.batch()`, `.ainvoke()`), returning `list[Document]`.
- `vector_store.as_retriever()` supports `"similarity"`, `"mmr"`, and `"similarity_score_threshold"`.
- Legacy helpers (`MultiQueryRetriever`, `ContextualCompressionRetriever`, `EnsembleRetriever`) moved to **`langchain-classic`** in LangChain v1.0+ — write simple, inspectable LCEL or `BaseRetriever` classes instead.
- Use **Hybrid BM25 + Dense + RRF** whenever exact terms (IDs, error codes, names) matter alongside semantics.
- Use **two-stage retrieval** (over-fetch `k=15..30`, then rerank to `top_n=3..5`) for maximum precision.

## Related Notes

- [vector_databases.md](vector_databases.md) — Storing, filtering, and persisting document embeddings
- [embeddings.md](embeddings.md) — Dense vector models powering semantic retrievers
- [rag_pipeline.md](rag_pipeline.md) — Composing retrievers into full LCEL RAG chains
- [langgraph_basics.md](langgraph_basics.md) — Adaptive / self-correcting retrieval graphs
- [langchain_basics.md](langchain_basics.md) — LCEL pipe syntax, `RunnableLambda`, and `.batch()`/`.map()`
- [document_loaders.md](document_loaders.md) — Loading raw files into `Document` lists
- [text_splitters.md](text_splitters.md) — Chunking strategies that directly impact retrieval quality
- [llm_api_patterns.md](llm_api_patterns.md) — API call patterns for LLM query expansion
- [rag_implementation_exercises.md](../09_Practice/rag_implementation_exercises.md) — Practical RAG exercises
- [typing.md](../07_Python_Utilities/typing.md) — Protocols, generics, and annotations used in retrievers
