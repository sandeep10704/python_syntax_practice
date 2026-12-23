# Vector Databases

A **vector database** (or vector store) stores dense numerical embeddings alongside their source text and metadata, enabling fast **semantic similarity search** using approximate nearest neighbor (ANN) algorithms (such as HNSW or IVF) instead of exact keyword matching. In a RAG pipeline, the vector store is the persistent index created after loading, splitting, and embedding your documents.

> **Package & Version Compatibility (LangChain v1.0+)**
> - Core in-memory store: `langchain-core` (`pip install langchain-core`)
> - Chroma integration: `langchain-chroma` (`pip install langchain-chroma`) — **do NOT** import `Chroma` from `langchain.vectorstores` (legacy) or `langchain_community.vectorstores` (deprecated path)
> - FAISS integration: `langchain-community` + `faiss-cpu` (`pip install langchain-community faiss-cpu`)
> - Embeddings example: `langchain-openai` (`pip install langchain-openai`) or `langchain-huggingface` (`pip install langchain-huggingface`)
> - Deprecated note: `Chroma.persist()` was removed in modern Chroma / `langchain-chroma`; persistence is automatic when `persist_directory` is provided.

---

## Important Syntax

| Syntax / Import | Purpose |
| :--- | :--- |
| `from langchain_core.vectorstores import InMemoryVectorStore` | Lightweight, zero-dependency in-memory vector store for tests and prototypes |
| `from langchain_chroma import Chroma` | Modern Chroma vector database integration with local persistence or client/server mode |
| `from langchain_community.vectorstores import FAISS` | Facebook AI Similarity Search index for fast local dense retrieval |
| `from langchain_core.documents import Document` | Standard unit storing `page_content`, `metadata`, and optional `id` |
| `Chroma(collection_name=..., embedding_function=..., persist_directory=...)` | Open or create a persistent Chroma collection (auto-persists on writes) |
| `FAISS.from_documents(documents, embedding)` | Build an in-memory FAISS index directly from `Document` objects |
| `vector_store.save_local(folder_path)` | Save FAISS index and pickled docstore to disk |
| `FAISS.load_local(folder_path, embeddings, allow_dangerous_deserialization=True)` | Reload a trusted local FAISS index from disk |
| `vector_store.add_documents(documents=docs, ids=ids)` | Insert or upsert documents with explicit stable IDs |
| `vector_store.delete(ids=[...])` | Remove specific documents by ID |
| `vector_store.similarity_search(query, k=4, filter={...})` | Return top-`k` semantically similar `Document` objects |
| `vector_store.similarity_search_with_score(query, k=4, filter={...})` | Return `(Document, score)` tuples (check whether score is distance or similarity!) |
| `vector_store.max_marginal_relevance_search(query, k=4, fetch_k=20, lambda_mult=0.5)` | Diversified retrieval balancing relevance (`lambda_mult=1`) and diversity (`0`) |
| `vector_store.get_by_ids(ids)` | Fetch stored documents directly by ID (supported by `InMemoryVectorStore`, `Chroma`, etc.) |

---

## Commonly Used Methods & Functions

| Method / Feature | Signature / Pattern | Score Meaning / Behavior |
| :--- | :--- | :--- |
| `InMemoryVectorStore` | `InMemoryVectorStore(embedding=emb)` | Exact cosine similarity; lost on process exit |
| `InMemoryVectorStore.from_documents` | `.from_documents(docs, embedding=emb)` | Convenience factory for quick prototyping |
| `Chroma.from_documents` | `.from_documents(docs, emb, persist_directory="./db", ids=ids)` | Creates/appends persistent collection on disk |
| `FAISS.from_texts` | `.from_texts(texts, emb, metadatas=[...], ids=[...])` | Build FAISS index from raw strings + metadata |
| `add_documents` | `.add_documents(docs, ids=[...])` | Returns list of stored IDs; enables idempotent upserts |
| `similarity_search` | `.similarity_search(query, k=4, filter=None)` | Returns `list[Document]` |
| `similarity_search_with_score` | `.similarity_search_with_score(query, k=4, filter=None)` | **Chroma/FAISS**: lower L2 distance = better; **InMemory**: higher cosine = better |
| `similarity_search_with_relevance_scores` | `.similarity_search_with_relevance_scores(query, k=4)` | Normalized to `[0, 1]` where higher = more relevant |
| `max_marginal_relevance_search` | `.max_marginal_relevance_search(query, k=4, fetch_k=20, lambda_mult=0.5)` | Fetches `fetch_k` candidates, iteratively picks diverse top `k` |
| `delete` | `.delete(ids=["id-1", "id-2"])` | Removes vectors & documents by ID (also supports `where=` in Chroma via collection) |
| `as_retriever` | `.as_retriever(search_type="...", search_kwargs={...})` | Wraps store as a `BaseRetriever` Runnable for LCEL (see [retrievers.md](retrievers.md)) |

### Quick Comparison: Production Vector Databases

| Backend | Deployment | Filtering & Hybrid | Strengths | Best Fit |
| :--- | :--- | :--- | :--- | :--- |
| **InMemoryVectorStore** | In-process RAM | Python predicate `filter=lambda doc: ...` | Zero setup, deterministic tests | Unit tests, small demos (<10k chunks) |
| **Chroma** (`langchain-chroma`) | Local disk or Docker server | Rich dict metadata filters (`$eq`, `$in`, `$and`) | Easy local persistence, simple API | Local RAG apps, prototypes, small-to-medium teams |
| **FAISS** (`langchain-community`) | Local file (`save_local`) | Basic dict / callable filtering | Extremely fast C++ ANN search | Offline read-heavy indexes, research benchmarks |
| **Qdrant** (`langchain-qdrant`) | Docker, cloud, or embedded | Payload indexes + native sparse/dense hybrid | Strong filtering speed, Rust core | Production self-hosted or cloud RAG with rich filters |
| **pgvector** (`langchain-postgres`) | PostgreSQL extension | Full SQL `WHERE`, JOINs, ACID | Single database for relational + vectors | Teams already running Postgres needing transactions |
| **Pinecone** (`langchain-pinecone`) | Fully managed SaaS | Metadata filtering + serverless indexes | Zero ops, elastic scaling, namespaces | Managed cloud scale without infra management |

---

## Syntax Examples with Expected Outputs

### 1. Zero-Dependency Setup with `InMemoryVectorStore` (Deterministic Fake Embeddings for Testing)

Using a lightweight fake embedding class lets you verify vector store mechanics locally with **no API key**.

```python
import hashlib
import math
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore


class HashEmbeddings(Embeddings):
    """Deterministic toy embeddings for offline demos/unit tests only."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in text.lower().split():
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


docs = [
    Document(
        id="doc-1",
        page_content="Python dataclasses reduce boilerplate for data containers.",
        metadata={"topic": "python", "level": "beginner"},
    ),
    Document(
        id="doc-2",
        page_content="Chroma persists vector embeddings to disk automatically.",
        metadata={"topic": "rag", "level": "intermediate"},
    ),
    Document(
        id="doc-3",
        page_content="FAISS enables fast approximate nearest neighbor vector search.",
        metadata={"topic": "rag", "level": "advanced"},
    ),
]

store = InMemoryVectorStore(embedding=HashEmbeddings())
added_ids = store.add_documents(docs)
print("Added IDs:", added_ids)

results = store.similarity_search_with_score(
    "vector embeddings search",
    k=2,
    filter=lambda doc: doc.metadata["topic"] == "rag",
)
for doc, score in results:
    print(f"{doc.id} | score={score:.3f} | {doc.page_content}")
```

**Expected Output (deterministic):**
```text
Added IDs: ['doc-1', 'doc-2', 'doc-3']
doc-2 | score=0.408 | Chroma persists vector embeddings to disk automatically.
doc-3 | score=0.354 | FAISS enables fast approximate nearest neighbor vector search.
```

---

### 2. Persistent Local Storage with `Chroma` (`langchain-chroma`)

> **Note:** Outputs below are **illustrative** because real semantic scores depend on the embedding model (`OPENAI_API_KEY` required for `OpenAIEmbeddings`).

```python
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Auto-persists whenever documents are added or deleted
vector_store = Chroma(
    collection_name="engineering_handbook",
    embedding_function=embeddings,
    persist_directory="./chroma_handbook_db",
)

docs = [
    Document(
        page_content="Use `uv` or `pip` with a lockfile for reproducible Python builds.",
        metadata={"source": "devops.md", "team": "platform", "year": 2025},
    ),
    Document(
        page_content="Always pass `persist_directory` to Chroma for disk persistence.",
        metadata={"source": "rag.md", "team": "ai", "year": 2026},
    ),
]

# Stable IDs prevent duplicates across re-indexing runs
ids = ["devops-001", "rag-001"]
vector_store.add_documents(documents=docs, ids=ids)

# Metadata filtering uses Chroma's dict filter syntax
matches = vector_store.similarity_search_with_score(
    "How do I save embeddings locally?",
    k=2,
    filter={"$and": [{"team": "ai"}, {"year": {"$gte": 2025}}]},
)
for doc, distance in matches:
    print(f"dist={distance:.4f} | source={doc.metadata['source']} | {doc.page_content}")
```

**Expected Output (illustrative):**
```text
dist=0.5124 | source=rag.md | Always pass `persist_directory` to Chroma for disk persistence.
```

> **Tip:** To reopen the same database in a new Python process, initialize `Chroma(collection_name="engineering_handbook", embedding_function=embeddings, persist_directory="./chroma_handbook_db")` with the **exact same embedding model**. Never call `.persist()` — it is deprecated/removed in modern `langchain-chroma`.

---

### 3. Saving and Loading a Local `FAISS` Index

```python
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
docs = [
    Document(page_content="FastAPI validates request bodies with Pydantic v2.", metadata={"tag": "web"}),
    Document(page_content="pytest fixtures manage reusable test setup and teardown.", metadata={"tag": "testing"}),
    Document(page_content="Ruff replaces flake8, isort, and black in one fast tool.", metadata={"tag": "tooling"}),
]

# Build and persist to a directory (creates index.faiss + index.pkl)
index = FAISS.from_documents(docs, embedding=embeddings)
index.save_local("./faiss_python_index")

# Reload later — ONLY set allow_dangerous_deserialization=True for files you trust
reloaded = FAISS.load_local(
    "./faiss_python_index",
    embeddings=embeddings,
    allow_dangerous_deserialization=True,
)

# MMR reduces near-duplicate results when chunks overlap heavily
diverse_docs = reloaded.max_marginal_relevance_search(
    "Python developer tools",
    k=2,
    fetch_k=3,
    lambda_mult=0.5,
)
for d in diverse_docs:
    print(f"[{d.metadata['tag']}] {d.page_content}")
```

**Expected Output (illustrative):**
```text
[tooling] Ruff replaces flake8, isort, and black in one fast tool.
[testing] pytest fixtures manage reusable test setup and teardown.
```

---

### 4. Metadata Filtering Syntax Comparison

```python
# InMemoryVectorStore: Python callable filter (full Python expressiveness)
# store.similarity_search(query, filter=lambda d: d.metadata.get("year", 0) >= 2025)

# Chroma: structured Mongo-style dict operators ($eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $and, $or)
chroma_filter = {
    "$and": [
        {"department": {"$in": ["engineering", "security"]}},
        {"archived": {"$eq": False}},
    ]
}

# FAISS: simple dict equality match (or callable in langchain-community)
faiss_filter = {"tag": "tooling"}
```

---

## Practical Real-World Examples

### Idempotent Document Ingestion & Sync Pipeline (Upsert + Prune Deleted Chunks)

When source Markdown files are edited or deleted in a knowledge base, naive `add_documents()` creates **duplicate stale chunks**. The pattern below computes deterministic content-based chunk IDs and syncs a Chroma collection cleanly so re-running the job is 100% idempotent.

```python
import hashlib
from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def make_chunk_id(source: str, chunk_index: int) -> str:
    """Stable ID tied to file path + chunk position."""
    digest = hashlib.sha256(f"{source}::{chunk_index}".encode()).hexdigest()[:16]
    return f"chunk-{digest}"


def sync_markdown_directory(
    directory: str | Path,
    vector_store: Chroma,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> dict[str, int]:
    """Idempotently upsert all chunks and remove stale chunks from modified/deleted files."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    all_docs: list[Document] = []
    all_ids: list[str] = []
    active_ids_by_source: dict[str, set[str]] = {}

    for path in sorted(Path(directory).rglob("*.md")):
        source = str(path)
        text = path.read_text(encoding="utf-8")
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        chunks = splitter.create_documents(
            texts=[text],
            metadatas=[{"source": source, "content_hash": content_hash}],
        )
        source_ids: set[str] = set()
        for idx, chunk in enumerate(chunks):
            cid = make_chunk_id(source, idx)
            chunk.metadata["chunk_index"] = idx
            all_docs.append(chunk)
            all_ids.append(cid)
            source_ids.add(cid)
        active_ids_by_source[source] = source_ids

    # Upsert current chunks (Chroma updates existing IDs in place)
    if all_docs:
        vector_store.add_documents(documents=all_docs, ids=all_ids)

    # Prune stale chunk IDs whose source was deleted or shrunk
    existing = vector_store.get(include=["metadatas"])
    stale_ids: list[str] = []
    for existing_id, meta in zip(existing["ids"], existing["metadatas"]):
        src = (meta or {}).get("source", "")
        if existing_id not in active_ids_by_source.get(src, set()):
            stale_ids.append(existing_id)

    if stale_ids:
        vector_store.delete(ids=stale_ids)

    return {"upserted": len(all_docs), "deleted": len(stale_ids)}


# Usage example:
# embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
# store = Chroma(collection_name="docs", embedding_function=embeddings, persist_directory="./chroma_db")
# stats = sync_markdown_directory("./docs", store)
# print(stats)  # e.g. {'upserted': 42, 'deleted': 3}
```

### Multi-Tenant Isolation Pattern

Never rely solely on prompt instructions to hide another customer's documents. Enforce tenant scoping in the **metadata filter** at retrieval time (or separate namespaces/collections):

```python
def search_for_tenant(
    vector_store: Chroma,
    query: str,
    tenant_id: str,
    k: int = 4,
) -> list[Document]:
    if not tenant_id or not tenant_id.strip():
        raise ValueError("tenant_id must be a non-empty string")
    return vector_store.similarity_search(
        query,
        k=k,
        filter={"tenant_id": {"$eq": tenant_id}},
    )
```

---

## Common Mistakes & Solutions

| Mistake | Why It Breaks / Hurts | Fix |
| :--- | :--- | :--- |
| ❌ `from langchain.vectorstores import Chroma` | Legacy deprecated import path removed/moved in LangChain v1.0+ | ✅ `from langchain_chroma import Chroma` |
| ❌ Calling `vector_store.persist()` on `Chroma` | Removed in modern Chroma (`AttributeError`); persistence is automatic | ✅ Pass `persist_directory="./db"` when initializing `Chroma` |
| ❌ Indexing with `text-embedding-3-small` and querying with a different model | Vectors live in incompatible spaces; search returns garbage or dimension mismatch errors | ✅ Always store embedding model name in collection metadata and load the same model |
| ❌ Calling `add_documents(docs)` without `ids=` on re-runs | Creates duplicate chunks that flood top-`k` results | ✅ Pass deterministic `ids=[...]` derived from source path + chunk index |
| ❌ Treating `similarity_search_with_score` as "higher is always better" | Chroma and FAISS default to **L2 distance** (lower = better), while `InMemoryVectorStore` returns **cosine similarity** (higher = better) | ✅ Use `similarity_search_with_relevance_scores` or verify your store's metric explicitly |
| ❌ Loading untrusted `.pkl` files with `FAISS.load_local(..., allow_dangerous_deserialization=True)` | Python `pickle` can execute arbitrary code during deserialization | ✅ Only enable for indexes generated by your own trusted pipeline; use Qdrant/Chroma/pgvector for shared services |
| ❌ Passing nested Python dicts or `list` values into Chroma metadata | Chroma metadata values only allow scalars (`str`, `int`, `float`, `bool`) | ✅ Flatten nested metadata or serialize tags as comma-separated strings (or use Qdrant/pgvector) |

---

## When to Use Each Method

| Scenario | Recommended Tool / Method |
| :--- | :--- |
| Unit tests, CI pipelines, <5k documents | `InMemoryVectorStore` with fake or cached embeddings |
| Local persistent RAG assistant / MVP | `Chroma(persist_directory=...)` from `langchain_chroma` |
| Fast read-only offline index built in batch | `FAISS.from_documents()` + `save_local()` / `load_local()` |
| Production app already using PostgreSQL | `pgvector` (`langchain-postgres`) for transactional consistency |
| Heavy metadata filtering + hybrid dense/sparse search | `Qdrant` (`langchain-qdrant`) |
| Managed serverless scale with minimal ops | `Pinecone` (`langchain-pinecone`) |
| Top chunks are near-duplicates from overlapping splits | `max_marginal_relevance_search(query, k=4, fetch_k=20, lambda_mult=0.5)` |
| Need confidence score for thresholding / debugging | `similarity_search_with_score()` or `similarity_search_with_relevance_scores()` |
| Updating edited source files cleanly | `add_documents(docs, ids=stable_ids)` + `delete(ids=stale_ids)` |

---

## Practice Exercises

### Easy
1. **In-Memory Semantic Lookup:** Create an `InMemoryVectorStore` with 5 `Document` objects covering different Python topics (e.g., `list`, `dict`, `asyncio`, `pytest`, `pydantic`). Store `{"category": ...}` metadata, run `similarity_search` with `k=2`, and filter to only `"testing"` documents.

<details><summary>Solution</summary>

```python
import hashlib, math
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore


class SimpleHashEmbeddings(Embeddings):
    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * 16
        for tok in text.lower().split():
            idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % 16
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


docs = [
    Document(page_content="Python list supports indexing and slicing", metadata={"category": "basics"}),
    Document(page_content="dict maps hashable keys to values", metadata={"category": "basics"}),
    Document(page_content="asyncio runs concurrent coroutines", metadata={"category": "concurrency"}),
    Document(page_content="pytest runs unit tests with fixtures", metadata={"category": "testing"}),
    Document(page_content="pydantic validates typed data models", metadata={"category": "validation"}),
]

store = InMemoryVectorStore.from_documents(docs, embedding=SimpleHashEmbeddings())
top_two = store.similarity_search("unit tests fixtures", k=2)
testing_only = store.similarity_search(
    "unit tests fixtures",
    k=2,
    filter=lambda d: d.metadata["category"] == "testing",
)
print("Top 2:", [d.metadata["category"] for d in top_two])
print("Filtered:", [d.page_content for d in testing_only])
```
</details>

### Easy
2. **Idempotent Upsert Verification:** Using `InMemoryVectorStore` with explicit `ids=["a", "b"]`, add two documents, then update document `"a"` with new text using the same ID. Verify via `get_by_ids(["a"])` that the content was replaced rather than duplicated.

<details><summary>Solution</summary>

```python
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

store = InMemoryVectorStore(embedding=SimpleHashEmbeddings())
store.add_documents(
    [
        Document(page_content="v1 policy: 10 days PTO", metadata={"ver": 1}),
        Document(page_content="Expense limit is $50", metadata={"ver": 1}),
    ],
    ids=["a", "b"],
)

# Upsert same ID "a"
store.add_documents(
    [Document(page_content="v2 policy: 20 days PTO", metadata={"ver": 2})],
    ids=["a"],
)

fetched = store.get_by_ids(["a", "b"])
for doc in fetched:
    print(doc.id, doc.metadata, doc.page_content)
# Output:
# a {'ver': 2} v2 policy: 20 days PTO
# b {'ver': 1} Expense limit is $50
```
</details>

### Medium
3. **MMR vs. Standard Similarity:** Add 4 near-identical chunks about "Python virtual environments" and 1 distinct chunk about "Docker containers". Compare `similarity_search(q, k=2)` vs `max_marginal_relevance_search(q, k=2, fetch_k=5, lambda_mult=0.3)` and observe how MMR increases topical diversity.

<details><summary>Solution</summary>

```python
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

docs = [
    Document(id="1", page_content="Python virtual environments isolate project packages cleanly."),
    Document(id="2", page_content="Python virtual environments isolate project dependencies cleanly."),
    Document(id="3", page_content="Use python venv for virtual environments and isolated packages."),
    Document(id="4", page_content="Docker containers package isolated Python apps and system libraries."),
]

store = InMemoryVectorStore.from_documents(docs, embedding=SimpleHashEmbeddings())
q = "isolated Python packages"

std = store.similarity_search(q, k=2)
mmr = store.max_marginal_relevance_search(q, k=2, fetch_k=4, lambda_mult=0.3)

print("Standard:", [d.id for d in std])
print("MMR (diverse):", [d.id for d in mmr])
```
</details>

### Medium
4. **Chroma Persistence Round-Trip:** Write a function `build_and_query_chroma(persist_dir: str, docs: list[Document], query: str)` that writes documents using `Chroma` (`langchain_chroma`), discards the Python variable, reopens the collection from `persist_dir`, and confirms the stored document count matches `len(docs)`.

<details><summary>Solution</summary>

```python
import tempfile
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def build_and_query_chroma(
    persist_dir: str,
    embeddings: Embeddings,
    docs: list[Document],
    query: str,
) -> tuple[int, list[Document]]:
    writer = Chroma(
        collection_name="roundtrip_test",
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
    ids = [f"doc-{i}" for i in range(len(docs))]
    writer.add_documents(docs, ids=ids)
    del writer  # simulate new process

    reader = Chroma(
        collection_name="roundtrip_test",
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
    count = reader._collection.count()
    hits = reader.similarity_search(query, k=2)
    return count, hits


# With a temp folder (works offline with SimpleHashEmbeddings):
# with tempfile.TemporaryDirectory() as tmp:
#     count, hits = build_and_query_chroma(tmp, SimpleHashEmbeddings(), docs, "Chroma")
#     assert count == len(docs)
```
</details>

### Advanced
5. **Safe Deletion by Metadata Filter:** Write a helper `delete_by_source(store: Chroma, source: str) -> int` that queries Chroma for all chunk IDs belonging to `metadata["source"] == source`, deletes them if any exist, and returns the exact number of deleted chunks.

<details><summary>Solution</summary>

```python
from langchain_chroma import Chroma


def delete_by_source(store: Chroma, source: str) -> int:
    result = store.get(where={"source": {"$eq": source}}, include=[])
    ids = result.get("ids", [])
    if ids:
        store.delete(ids=ids)
    return len(ids)
```
</details>

### Advanced
6. **Multi-Tenant Filter Guard Decorator/Wrapper:** Write a `TenantVectorStore` wrapper around `Chroma` whose `search(query, tenant_id, extra_filter=None, k=4)` always combines `{"tenant_id": {"$eq": tenant_id}}` with any `extra_filter` using `$and`, rejecting empty `tenant_id` values so callers can never accidentally query across tenants.

<details><summary>Solution</summary>

```python
from typing import Any
from langchain_chroma import Chroma
from langchain_core.documents import Document


class TenantVectorStore:
    def __init__(self, store: Chroma) -> None:
        self._store = store

    def search(
        self,
        query: str,
        tenant_id: str,
        extra_filter: dict[str, Any] | None = None,
        k: int = 4,
    ) -> list[Document]:
        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id is required for tenant-scoped search")
        tenant_clause: dict[str, Any] = {"tenant_id": {"$eq": tenant_id}}
        combined_filter: dict[str, Any] = (
            {"$and": [tenant_clause, extra_filter]} if extra_filter else tenant_clause
        )
        return self._store.similarity_search(query, k=k, filter=combined_filter)
```
</details>

---

## Quick Revision Summary

- Use `InMemoryVectorStore` (`langchain_core.vectorstores`) for tests and small prototypes; `Chroma` (`langchain_chroma`) for local persistent apps; `FAISS` (`langchain_community.vectorstores`) for fast offline indexes.
- **Never** import `Chroma` from `langchain.vectorstores` or call `.persist()` — persistence is automatic with `persist_directory`.
- Always verify **score direction** (Chroma/FAISS return distance where lower = better; cosine similarity means higher = better).
- Always pass deterministic `ids=` to `add_documents()` and prune stale IDs so re-indexing stays idempotent.
- Enforce tenant and permission checks via metadata `filter=` at retrieval time, never via prompts alone.
- Only use `allow_dangerous_deserialization=True` in `FAISS.load_local()` for index files you personally generated and trust.

## Related Notes

- [embeddings.md](embeddings.md) — Generating dense vectors and choosing embedding models
- [document_loaders.md](document_loaders.md) — Loading PDF, Markdown, web, and CSV sources into `Document` objects
- [text_splitters.md](text_splitters.md) — Chunking documents before embedding and indexing
- [retrievers.md](retrievers.md) — Turning vector stores into retrievers, hybrid BM25 + dense RRF, and reranking
- [rag_pipeline.md](rag_pipeline.md) — End-to-end LCEL RAG pipeline with citations and evaluation
- [llm_api_patterns.md](llm_api_patterns.md) — Core LLM API patterns, retries, and streaming
- [langchain_basics.md](langchain_basics.md) — LCEL runnables, prompts, and message formatting
- [rag_implementation_exercises.md](../09_Practice/rag_implementation_exercises.md) — Hands-on RAG implementation drills
- [typing.md](../07_Python_Utilities/typing.md) — Python type hints used across vector store wrappers
