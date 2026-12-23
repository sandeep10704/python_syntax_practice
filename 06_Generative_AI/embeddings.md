# Embeddings

> **Topic Introduction**
>
> Text embeddings convert words, sentences, or entire documents into dense numeric vectors (`list[float]` or `np.ndarray`) such that semantically similar texts lie close together in vector space. They power semantic search, Retrieval-Augmented Generation (RAG), clustering, deduplication, and anomaly detection.
>
> **Package & Version Compatibility (Modern Stack)**
> - `openai >= 1.60` (OpenAI Python SDK v1+/v2+ — uses `OpenAI().embeddings.create(...)`)
> - `sentence-transformers >= 3.0` (local/open-weight embedding models on CPU/GPU/MPS)
> - `langchain-core >= 1.0`, `langchain-openai >= 1.0`, `langchain-huggingface >= 1.0`
> - `numpy >= 1.26`
> - Install: `pip install openai sentence-transformers langchain-openai langchain-huggingface numpy`

---

## Current vs Deprecated Imports

| Feature | ❌ Deprecated (v0.x) | ✅ Current (LangChain v1.0+ / Modern SDK) |
|---|---|---|
| OpenAI SDK embeddings | `openai.Embedding.create(input=..., engine=...)` | `client.embeddings.create(model="text-embedding-3-small", input=...)` |
| LangChain OpenAI embeddings | `from langchain.embeddings import OpenAIEmbeddings` | `from langchain_openai import OpenAIEmbeddings` |
| LangChain OpenAI (community) | `from langchain_community.embeddings import OpenAIEmbeddings` | `from langchain_openai import OpenAIEmbeddings` |
| LangChain HuggingFace embeddings | `from langchain.embeddings import HuggingFaceEmbeddings` | `from langchain_huggingface import HuggingFaceEmbeddings` |
| LangChain HF (community) | `from langchain_community.embeddings import HuggingFaceEmbeddings` | `from langchain_huggingface import HuggingFaceEmbeddings` |
| Legacy Ada model | `model="text-embedding-ada-002"` | `model="text-embedding-3-small"` (or `text-embedding-3-large`) |

---

## Important Syntax

| Task | Modern Syntax | Notes |
|---|---|---|
| OpenAI single/batch embed | `client.embeddings.create(model="text-embedding-3-small", input=texts)` | `input` accepts `str` or `list[str]` |
| OpenAI dimension reduction | `client.embeddings.create(model="text-embedding-3-small", input=texts, dimensions=512)` | Matryoshka shortening (supported on `text-embedding-3-*`) |
| Local SentenceTransformer | `SentenceTransformer("all-MiniLM-L6-v2").encode(texts, normalize_embeddings=True)` | Returns `np.ndarray` of shape `(n, dim)` |
| LangChain OpenAI wrapper | `OpenAIEmbeddings(model="text-embedding-3-small", dimensions=512)` | Unified `.embed_query()` / `.embed_documents()` |
| LangChain HF wrapper | `HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5", encode_kwargs={"normalize_embeddings": True})` | Runs locally; no API key required |
| L2 normalization (NumPy) | `v / np.linalg.norm(v)` | Converts vector to unit length (`‖v‖₂ = 1`) |
| Matrix L2 normalization | `M / np.linalg.norm(M, axis=1, keepdims=True)` | Safe vectorized row normalization |
| Cosine similarity (pair) | `np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))` | Range `[-1, 1]` |
| Cosine similarity (batch) | `query_unit @ docs_unit.T` | Fast when both are L2-normalized |

---

## Commonly Used Methods & Functions

| Class / Function | Key Method / Parameter | Returns | Purpose |
|---|---|---|---|
| `OpenAI().embeddings.create(...)` | `model`, `input`, `dimensions`, `encoding_format` | `CreateEmbeddingResponse` | Calls OpenAI embeddings API; vectors in `resp.data[i].embedding` |
| `SentenceTransformer(name)` | `.encode(sentences, batch_size=32, normalize_embeddings=True, show_progress_bar=False)` | `np.ndarray` | Encodes text locally into dense vectors |
| `OpenAIEmbeddings` | `.embed_query(text)` | `list[float]` | Embeds a single search query |
| `OpenAIEmbeddings` | `.embed_documents(texts)` | `list[list[float]]` | Embeds a batch of document chunks (auto-batches internally) |
| `OpenAIEmbeddings` | `chunk_size=1000`, `dimensions=...` | Instance | Controls batch size per API request and vector size |
| `HuggingFaceEmbeddings` | `model_kwargs={"device": "cpu"}`, `encode_kwargs={"normalize_embeddings": True}` | Instance | Configures device (`cpu`, `cuda`, `mps`) and encoding options |
| `np.linalg.norm(x, axis=...)` | `axis=1, keepdims=True` | `float` / `np.ndarray` | Computes L2 (Euclidean) vector norm |
| `np.argsort(scores)[::-1][:k]` | — | `np.ndarray` | Returns indices of top-`k` highest similarity scores |

### Distance Metrics Reference Table

| Metric | Formula | Range | Better Score | When Equivalent to Cosine |
|---|---|---|---|---|
| **Cosine Similarity** | `(a · b) / (‖a‖₂ ‖b‖₂)` | `[-1, 1]` | Higher (`→ 1`) | Native (scale-invariant) |
| **Cosine Distance** | `1 - cos_sim(a, b)` | `[0, 2]` | Lower (`→ 0`) | Direct complement |
| **Dot Product (Inner Product)** | `a · b` | `(-∞, ∞)` | Higher | Equal to cosine when `‖a‖₂ = ‖b‖₂ = 1` |
| **Euclidean Distance (L2)** | `√Σ(aᵢ - bᵢ)²` | `[0, ∞)` | Lower (`→ 0`) | `d_L2² = 2(1 - cos_sim)` on unit vectors |
| **Squared L2 Distance** | `Σ(aᵢ - bᵢ)²` | `[0, ∞)` | Lower (`→ 0`) | Monotonic with cosine distance on unit vectors |
| **Manhattan Distance (L1)** | `Σ|aᵢ - bᵢ|` | `[0, ∞)` | Lower (`→ 0`) | Not equivalent (axis-aligned sensitivity) |

---

## Syntax Examples with Expected Outputs

### 1. OpenAI Embeddings API (Single, Batch & Dimension Reduction)

> *Note: Requires `OPENAI_API_KEY` set in the environment. Outputs below are **illustrative**.*

```python
from openai import OpenAI
import numpy as np

client = OpenAI()  # Reads OPENAI_API_KEY from environment

texts = [
    "Python uses indentation to define code blocks.",
    "Whitespace controls block scoping in Python.",
    "Sourdough bread requires a fermented flour starter.",
]

response = client.embeddings.create(
    model="text-embedding-3-small",
    input=texts,
    dimensions=512,  # Optional: shorten from default 1536 dims
)

vectors = np.array([item.embedding for item in response.data], dtype=np.float32)
norms = np.linalg.norm(vectors, axis=1)

print("Shape:", vectors.shape)
print("Tokens used:", response.usage.total_tokens)
print("L2 norms:", np.round(norms, 4))
```

**Illustrative Output:**
```text
Shape: (3, 512)
Tokens used: 24
L2 norms: [1. 1. 1.]
```

> **Tip:** OpenAI `text-embedding-3-*` vectors are already L2-normalized to unit length (`1.0`). Even after requesting a smaller `dimensions=` value, the API re-normalizes each returned vector. Still verify norms when storing in vector indexes that assume unit vectors.

### 2. Local Embeddings with `sentence-transformers`

> *Note: First run downloads the model weights (~90 MB for `all-MiniLM-L6-v2`). Runs offline afterward with no API key.*

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")  # 384 dimensions

docs = [
    "FastAPI builds high-performance async APIs in Python.",
    "Flask is a lightweight micro web framework for Python.",
    "Espresso extraction takes about 25 to 30 seconds.",
]

embeddings = model.encode(docs, normalize_embeddings=True, batch_size=32)
print("Dtype:", embeddings.dtype, "| Shape:", embeddings.shape)
print("First vector L2 norm:", round(float(np.linalg.norm(embeddings[0])), 4))

# With normalized vectors, matrix multiplication == cosine similarity
sim_matrix = embeddings @ embeddings.T
print("Similarity matrix:\n", np.round(sim_matrix, 3))
```

**Illustrative Output:**
```text
Dtype: float32 | Shape: (3, 384)
First vector L2 norm: 1.0
Similarity matrix:
 [[1.    0.584 0.042]
  [0.584 1.    0.031]
  [0.042 0.031 1.   ]]
```

### 3. LangChain Embedding Wrappers (`langchain-openai` & `langchain-huggingface`)

> *Note: OpenAI snippet requires `OPENAI_API_KEY`. Outputs below are **illustrative**.*

```python
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Option A: OpenAI (cloud)
openai_emb = OpenAIEmbeddings(
    model="text-embedding-3-small",
    dimensions=512,
)
doc_vecs = openai_emb.embed_documents(["Doc one", "Doc two"])
query_vec = openai_emb.embed_query("Find document one")
print(f"OpenAI -> {len(doc_vecs)} docs, dim={len(query_vec)}")

# Option B: HuggingFace / sentence-transformers (local)
hf_emb = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},  # or "cuda" / "mps"
    encode_kwargs={"normalize_embeddings": True},
)
local_vec = hf_emb.embed_query("Find document one")
print(f"HuggingFace -> dim={len(local_vec)}")
```

**Illustrative Output:**
```text
OpenAI -> 2 docs, dim=512
HuggingFace -> dim=384
```

### 4. Cosine Similarity, Safe L2 Normalization & Norm Checks in NumPy

```python
import numpy as np

def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize a 1D vector or 2D matrix of row vectors to unit L2 norm."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, eps)

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    a_unit = l2_normalize(np.asarray(a, dtype=np.float64))
    b_unit = l2_normalize(np.asarray(b, dtype=np.float64))
    return float(np.dot(a_unit, b_unit))

v1 = np.array([3.0, 4.0, 0.0])
v2 = np.array([6.0, 8.0, 0.0])   # Same direction, 2x magnitude
v3 = np.array([0.0, 0.0, 5.0])   # Orthogonal

print("v1 norm:", np.linalg.norm(v1))
print("cos(v1, v2):", round(cosine_similarity(v1, v2), 4))
print("cos(v1, v3):", round(cosine_similarity(v1, v3), 4))
print("Unit check:", np.allclose(np.linalg.norm(l2_normalize(v1)), 1.0))

# Verify relationship on unit vectors: ||a - b||^2 == 2 * (1 - cos(a, b))
u1, u2 = l2_normalize(v1), l2_normalize(v3)
l2_sq = float(np.sum((u1 - u2) ** 2))
print("Squared L2 vs 2*(1-cos):", round(l2_sq, 4), "==", round(2 * (1 - np.dot(u1, u2)), 4))
```

**Output:**
```text
v1 norm: 5.0
cos(v1, v2): 1.0
cos(v1, v3): 0.0
Unit check: True
Squared L2 vs 2*(1-cos): 2.0 == 2.0
```

---

## Practical Real-World Examples

### 1. Batched Embedding Pipeline with Dimension Reduction & Validation

Handles large corpora without hitting API per-request limits, strips empty inputs, checks L2 norms, and returns a clean `float32` matrix suitable for vector databases.

```python
from collections.abc import Iterable
import numpy as np
from openai import OpenAI

def iter_batches(items: list[str], batch_size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]

def embed_texts_batched(
    texts: list[str],
    client: OpenAI,
    model: str = "text-embedding-3-small",
    dimensions: int = 512,
    batch_size: int = 128,
) -> tuple[np.ndarray, int]:
    """Embed texts in batches and return (normalized_matrix, total_tokens)."""
    cleaned = [t.replace("\n", " ").strip() for t in texts]
    if any(not t for t in cleaned):
        raise ValueError("Empty text found in batch; filter blanks before embedding.")

    all_vectors: list[list[float]] = []
    total_tokens = 0

    for batch in iter_batches(cleaned, batch_size):
        response = client.embeddings.create(
            model=model,
            input=batch,
            dimensions=dimensions,
        )
        # Preserve input order explicitly via item.index
        ordered = sorted(response.data, key=lambda item: item.index)
        all_vectors.extend(item.embedding for item in ordered)
        total_tokens += response.usage.total_tokens

    matrix = np.asarray(all_vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.allclose(norms, 1.0, atol=1e-3):
        matrix = matrix / np.maximum(norms, 1e-12)

    return matrix, total_tokens

# Example usage (illustrative; requires OPENAI_API_KEY)
# client = OpenAI()
# vecs, tokens = embed_texts_batched(["chunk 1", "chunk 2", "chunk 3"], client)
```

### 2. In-Memory Top-K Semantic Search Engine

```python
from dataclasses import dataclass
import numpy as np
from sentence_transformers import SentenceTransformer

@dataclass(frozen=True)
class SearchResult:
    index: int
    score: float
    text: str

class LocalSemanticIndex:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)
        self.texts: list[str] = []
        self.matrix: np.ndarray | None = None

    def add(self, texts: list[str], batch_size: int = 64) -> None:
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        self.texts.extend(texts)
        self.matrix = vecs if self.matrix is None else np.vstack([self.matrix, vecs])

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        if self.matrix is None or not self.texts:
            return []
        q_vec = self.model.encode(
            query, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)
        scores = self.matrix @ q_vec
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(index=int(i), score=float(scores[i]), text=self.texts[i])
            for i in top_idx
        ]

# Usage
index = LocalSemanticIndex()
index.add([
    "Reset your password from Account Settings > Security.",
    "Invoices are emailed on the 1st of each billing cycle.",
    "Enable 2FA using an authenticator app for stronger security.",
    "Export workspace data to CSV from the Admin panel.",
])
for hit in index.search("how do I protect my login?", top_k=2):
    print(f"{hit.score:.3f} | {hit.text}")
```

**Illustrative Output:**
```text
0.612 | Enable 2FA using an authenticator app for stronger security.
0.541 | Reset your password from Account Settings > Security.
```

---

## Common Mistakes & Solutions

| Mistake | ❌ Wrong | ✅ Right |
|---|---|---|
| Deprecated LangChain import | `from langchain.embeddings import OpenAIEmbeddings` | `from langchain_openai import OpenAIEmbeddings` |
| Mixing embedding models | Indexing docs with `text-embedding-3-small` and querying with `all-MiniLM-L6-v2` | Always use the **exact same model and `dimensions`** for indexing and querying |
| Using dot product on unnormalized vectors | `scores = docs @ query` (long/high-norm vectors dominate) | L2-normalize both first (`normalize_embeddings=True` or `v / np.linalg.norm(v)`) |
| Sending empty strings to OpenAI | `input=["hello", "", "world"]` (triggers `400 BadRequestError`) | Filter blank/whitespace-only chunks before calling `.embeddings.create()` |
| Truncating vectors without re-normalizing | `short = np.array(vec)[:512]` | Pass `dimensions=512` to the API, or manually L2-normalize after slicing |
| Division-by-zero on zero vectors | `v / np.linalg.norm(v)` | `v / np.maximum(np.linalg.norm(v), 1e-12)` |
| Embedding huge lists in one call | `client.embeddings.create(input=50_000_docs, ...)` | Batch in chunks (e.g., 64–512 texts per request) respecting token limits |

---

## When to Use Each Method

| Scenario | Recommended Choice | Why |
|---|---|---|
| High accuracy, minimal ops, small-to-medium budget | `OpenAIEmbeddings("text-embedding-3-small")` | Low cost, 1536 dims (reducible to 512/256), strong retrieval quality |
| Maximum English/multilingual retrieval quality (cloud) | `OpenAIEmbeddings("text-embedding-3-large")` | 3072 dims (or Matryoshka-reduced 1024/1536), higher benchmark accuracy |
| Data privacy / offline / zero per-token cost | `SentenceTransformer("BAAI/bge-small-en-v1.5")` or `"all-MiniLM-L6-v2"` | Runs locally on CPU/GPU/MPS with predictable latency |
| Storage/RAM-constrained vector DB | `text-embedding-3-small` with `dimensions=512` (or `256`) | Cuts memory and index cost by 3x–6x with small quality loss |
| Building a LangChain / RAG pipeline | `langchain_openai.OpenAIEmbeddings` or `langchain_huggingface.HuggingFaceEmbeddings` | Plugs directly into vector stores (`Chroma`, `FAISS`, `PGVector`) |
| Custom batching, telemetry, or non-LangChain app | Direct `openai.OpenAI().embeddings.create()` or `SentenceTransformer` | Fewer dependencies and full control over retries and token tracking |

---

## Practice Exercises

### Easy
1. **Unit Vector Verifier**: Write a function `is_unit_vector(vec, tol=1e-4)` using NumPy that checks whether a vector has an L2 norm close to `1.0`. Test it on `[3, 4]` and its normalized version.
<details><summary>Solution</summary>

```python
import numpy as np

def is_unit_vector(vec: np.ndarray, tol: float = 1e-4) -> bool:
    return bool(np.isclose(np.linalg.norm(vec), 1.0, atol=tol))

v = np.array([3.0, 4.0])
v_norm = v / np.linalg.norm(v)
print(is_unit_vector(v))       # False
print(is_unit_vector(v_norm))  # True
```
</details>

2. **Cosine vs Euclidean on Normalized Vectors**: Generate two random 128-D vectors, L2-normalize them, and verify programmatically that `‖a - b‖₂² ≈ 2 * (1 - cos_sim(a, b))`.
<details><summary>Solution</summary>

```python
import numpy as np

rng = np.random.default_rng(42)
a = rng.normal(size=128)
b = rng.normal(size=128)
a /= np.linalg.norm(a)
b /= np.linalg.norm(b)

cos_sim = float(np.dot(a, b))
l2_sq = float(np.sum((a - b) ** 2))
print(np.isclose(l2_sq, 2 * (1 - cos_sim)))  # True
```
</details>

### Medium
3. **Pairwise Similarity Matrix**: Given a matrix `X` of shape `(N, D)` representing unnormalized document embeddings, write a vectorized function `pairwise_cosine_matrix(X)` (no Python loops) that returns the `(N, N)` cosine similarity matrix and handles zero rows safely.
<details><summary>Solution</summary>

```python
import numpy as np

def pairwise_cosine_matrix(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_unit = X / np.maximum(norms, eps)
    return X_unit @ X_unit.T

X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
print(np.round(pairwise_cosine_matrix(X), 3))
```
</details>

4. **Deduplication Filter**: Write a function `deduplicate_by_similarity(texts, vectors, threshold=0.92)` that keeps the first occurrence of near-duplicate texts based on cosine similarity.
<details><summary>Solution</summary>

```python
import numpy as np

def deduplicate_by_similarity(
    texts: list[str],
    vectors: np.ndarray,
    threshold: float = 0.92,
) -> list[str]:
    norms = np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    unit = vectors / norms
    kept_indices: list[int] = []
    for i in range(len(texts)):
        if not kept_indices:
            kept_indices.append(i)
            continue
        sims = unit[kept_indices] @ unit[i]
        if float(np.max(sims)) < threshold:
            kept_indices.append(i)
    return [texts[i] for i in kept_indices]
```
</details>

### Advanced
5. **Dimension Reduction Quality Benchmark**: Using a real corpus of 20+ short sentences and `text-embedding-3-small`, compare top-3 nearest-neighbor overlap between `dimensions=1536`, `512`, and `256` across 5 queries. Compute mean Recall@3 relative to the 1536-D baseline.
<details><summary>Solution</summary>

```python
import numpy as np
from openai import OpenAI

def top_k_ids(vecs: np.ndarray, q_vec: np.ndarray, k: int = 3) -> set[int]:
    scores = vecs @ q_vec
    return set(np.argsort(scores)[::-1][:k].tolist())

def recall_at_k(corpus: list[str], queries: list[str], k: int = 3) -> dict[int, float]:
    client = OpenAI()
    results: dict[int, list[set[int]]] = {}
    for dims in (1536, 512, 256):
        c_resp = client.embeddings.create(model="text-embedding-3-small", input=corpus, dimensions=dims)
        q_resp = client.embeddings.create(model="text-embedding-3-small", input=queries, dimensions=dims)
        c_mat = np.array([d.embedding for d in c_resp.data], dtype=np.float32)
        q_mat = np.array([d.embedding for d in q_resp.data], dtype=np.float32)
        results[dims] = [top_k_ids(c_mat, q_mat[i], k) for i in range(len(queries))]

    baseline = results[1536]
    return {
        dims: sum(len(pred & gold) / k for pred, gold in zip(sets, baseline)) / len(queries)
        for dims, sets in results.items()
    }
```
</details>

6. **Caching Embedding Wrapper**: Build a lightweight SQLite-backed or dict+JSON-backed wrapper around any LangChain `Embeddings` object that hashes each text (`sha256` + model name) to avoid re-paying for duplicate embeddings across pipeline runs.
<details><summary>Solution</summary>

```python
import hashlib
import json
from pathlib import Path
from langchain_core.embeddings import Embeddings

class CachedEmbeddings(Embeddings):
    def __init__(self, inner: Embeddings, cache_path: str, namespace: str) -> None:
        self.inner = inner
        self.path = Path(cache_path)
        self.namespace = namespace
        self.cache: dict[str, list[float]] = (
            json.loads(self.path.read_text()) if self.path.exists() else {}
        )

    def _key(self, text: str) -> str:
        digest = hashlib.sha256(f"{self.namespace}:{text}".encode("utf-8")).hexdigest()
        return digest

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.cache))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        keys = [self._key(t) for t in texts]
        missing = [(i, t, k) for i, (t, k) in enumerate(zip(texts, keys)) if k not in self.cache]
        if missing:
            new_vecs = self.inner.embed_documents([t for _, t, _ in missing])
            for (_, _, k), vec in zip(missing, new_vecs):
                self.cache[k] = vec
            self._save()
        return [self.cache[k] for k in keys]

    def embed_query(self, text: str) -> list[float]:
        key = self._key(text)
        if key not in self.cache:
            self.cache[key] = self.inner.embed_query(text)
            self._save()
        return self.cache[key]
```
</details>

---

## Quick Revision Summary

- **Same model always**: indexing and querying must use identical embedding models and `dimensions`.
- **Unit normalize** vectors before using dot product (`a · b`) as cosine similarity (`‖v‖₂ = 1`).
- **OpenAI v1+**: `client.embeddings.create(model="text-embedding-3-small", input=..., dimensions=512)`.
- **Local free option**: `SentenceTransformer("all-MiniLM-L6-v2").encode(texts, normalize_embeddings=True)`.
- **LangChain v1.0+ imports**: `langchain_openai.OpenAIEmbeddings` and `langchain_huggingface.HuggingFaceEmbeddings` (never `langchain.embeddings`).
- **Production hygiene**: strip empty strings, batch requests, preserve `item.index` order, verify L2 norms, and cache repeated chunks.

## Related Notes

- [Vector Databases](vector_databases.md)
- [Retrievers](retrievers.md)
- [RAG Pipeline](rag_pipeline.md)
- [LLM API Patterns](llm_api_patterns.md)
- [Document Loaders](document_loaders.md)
- [Text Splitters](text_splitters.md)
- [NumPy Linear Algebra](../02_NumPy/linear_algebra.md)
- [RAG Implementation Exercises](../09_Practice/rag_implementation_exercises.md)
