# Text Splitters

> **Topic Introduction**
>
> Embedding models have finite token limits, and retrieving an entire 40-page PDF floods the LLM context window with irrelevant text. Text splitters divide `Document` objects into semantically coherent, overlapping chunks sized for accurate vector search and grounded RAG answers while preserving source metadata.
>
> **Package & Version Compatibility (Verified LangChain v1.0+)**
> - Standalone package: `langchain-text-splitters` (decoupled from `langchain` monolith)
> - Core `Document`: `langchain-core >= 1.0`
> - Optional: `tiktoken` (for token-accurate splitting)
> - Install: `pip install langchain-text-splitters langchain-core tiktoken`

---

## Current vs Deprecated Imports

| Feature | ❌ Deprecated (v0.x) | ✅ Current (LangChain v1.0+) |
|---|---|---|
| All text splitters | `from langchain.text_splitter import RecursiveCharacterTextSplitter` | `from langchain_text_splitters import RecursiveCharacterTextSplitter` |
| Markdown/HTML splitters | `from langchain.text_splitter import MarkdownHeaderTextSplitter` | `from langchain_text_splitters import MarkdownHeaderTextSplitter` |
| Code language enum | `from langchain.text_splitter import Language` | `from langchain_text_splitters import Language` |
| Token counting for modern models | Relying blindly on `len()` (chars) or outdated `model_name` | `from_tiktoken_encoder(encoding_name="cl100k_base" \| "o200k_base")` |

---

## Important Syntax

| Task | Modern Syntax | Notes |
|---|---|---|
| Default general splitter | `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)` | Tries `["\n\n", "\n", " ", ""]` in order |
| Single-separator splitter | `CharacterTextSplitter(separator="\n\n", chunk_size=1000, chunk_overlap=100)` | Warns if a single block exceeds `chunk_size` |
| Pure token splitter | `TokenTextSplitter(encoding_name="cl100k_base", chunk_size=300, chunk_overlap=50)` | Splits purely by tokens (may split mid-sentence) |
| Recursive **by tokens** | `RecursiveCharacterTextSplitter.from_tiktoken_encoder(encoding_name="cl100k_base", chunk_size=300, chunk_overlap=50)` | Best practice: structure-aware + token-exact |
| Markdown header split | `MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "h1"), ("##", "h2")])` | Stores headings in `doc.metadata` |
| HTML header split | `HTMLHeaderTextSplitter(headers_to_split_on=[("h1", "h1"), ("h2", "h2")])` | Works on HTML strings or URLs |
| JSON split | `RecursiveJsonSplitter(max_chunk_size=500)` | Preserves valid JSON chunks via `.split_json()` / `.create_documents()` |
| Code-aware split | `RecursiveCharacterTextSplitter.from_language(Language.PYTHON, chunk_size=800, chunk_overlap=100)` | Splits along `class`/`def` boundaries |
| Track char offset | `add_start_index=True` | Adds `metadata["start_index"]` to each chunk |

---

## Commonly Used Methods & Functions

| Class / Method | Key Parameters | Returns | Purpose |
|---|---|---|---|
| `RecursiveCharacterTextSplitter` | `chunk_size`, `chunk_overlap`, `separators`, `length_function`, `add_start_index` | Splitter instance | Default workhorse for prose & mixed text |
| `.split_text(text)` | `text: str` | `list[str]` | Splits a raw string into chunk strings |
| `.split_documents(docs)` | `docs: list[Document]` | `list[Document]` | Splits docs while copying metadata to each chunk |
| `.create_documents(texts, metadatas=...)` | `texts`, `metadatas` | `list[Document]` | Splits raw strings and attaches metadata dicts |
| `.from_tiktoken_encoder(...)` | `encoding_name`, `model_name`, `chunk_size`, `chunk_overlap` | Splitter instance | Measures `chunk_size` in tokens instead of characters |
| `.from_language(language, ...)` | `Language.PYTHON` / `JS` / `TS` / `MARKDOWN` / etc. | Splitter instance | Uses language-specific structural separators |
| `MarkdownHeaderTextSplitter` | `headers_to_split_on`, `strip_headers=False`, `return_each_line=False` | Splitter instance | Splits Markdown into sections with heading metadata |
| `HTMLHeaderTextSplitter` | `headers_to_split_on`, `return_each_element=False` | Splitter instance | Splits HTML into sections with heading metadata |
| `RecursiveJsonSplitter` | `max_chunk_size=2000`, `min_chunk_size=None` | Splitter instance | Splits nested dicts/JSON without breaking structure |

---

## Choosing `chunk_size` & `chunk_overlap` Guide

> **Rule of thumb:** `1 token ≈ 4 English characters` (so `500 tokens ≈ 2,000 chars`). Always start with **10–20% overlap** and tune empirically with retrieval evaluation (Recall@k / MRR).

| Content Type | Recommended Splitter | `chunk_size` | `chunk_overlap` | Rationale |
|---|---|---|---|---|
| FAQs / short support snippets | `RecursiveCharacterTextSplitter` | 300–500 chars (~80–125 tok) | 0–50 chars | Answers are self-contained; avoids diluting embeddings |
| General docs / wikis / blogs | `RecursiveCharacterTextSplitter.from_tiktoken_encoder` | 300–500 tokens (~1,200–2,000 chars) | 50–80 tokens (~15%) | Strong balance of precision and surrounding context |
| Technical / Markdown docs | `MarkdownHeaderTextSplitter` → Recursive | 350–600 tokens | 50–100 tokens | Keeps heading hierarchy attached as metadata |
| Legal / policy / contracts | `RecursiveCharacterTextSplitter` | 500–800 tokens | 100–150 tokens (~20%) | Cross-references require broader paragraph context |
| Source code | `from_language(Language.PYTHON, ...)` | 400–800 tokens | 50–100 tokens | Keeps functions/methods intact when possible |
| JSON API payloads / configs | `RecursiveJsonSplitter` | `max_chunk_size=500–1000` chars | N/A | Keeps valid nested key-value paths together |

---

## Syntax Examples with Expected Outputs

### 1. `RecursiveCharacterTextSplitter` vs `CharacterTextSplitter`

```python
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)

text = (
    "Paragraph one introduces vector search and dense embeddings.\n\n"
    "Paragraph two explains chunk overlap and why it prevents losing "
    "context at chunk boundaries.\n\n"
    "Paragraph three wraps up with metadata preservation."
)

rec = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
    add_start_index=True,
)
chunks = rec.create_documents([text], metadatas=[{"source": "guide.md"}])

for i, c in enumerate(chunks):
    print(f"Chunk {i} | len={len(c.page_content)} | meta={c.metadata}")
    print(" ", repr(c.page_content))

# Compare single-separator CharacterTextSplitter
char_splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=100,
    chunk_overlap=0,
)
print("CharacterTextSplitter count:", len(char_splitter.split_text(text)))
```

**Output:**
```text
Chunk 0 | len=60 | meta={'source': 'guide.md', 'start_index': 0}
  'Paragraph one introduces vector search and dense embeddings.'
Chunk 1 | len=92 | meta={'source': 'guide.md', 'start_index': 62}
  'Paragraph two explains chunk overlap and why it prevents losing context at chunk boundaries.'
Chunk 2 | len=52 | meta={'source': 'guide.md', 'start_index': 156}
  'Paragraph three wraps up with metadata preservation.'
CharacterTextSplitter count: 3
```

### 2. Token-Aware Splitting (`TokenTextSplitter` & `.from_tiktoken_encoder`)

```python
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)

sample = (
    "Embeddings map text to dense vectors. "
    "Recursive token splitting preserves sentence boundaries while respecting token budgets.\n\n"
    "Pure TokenTextSplitter slices strictly by token count."
)

# Preferred: recursive structure + exact token length
rec_tok = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=20,
    chunk_overlap=4,
)
print("Recursive tiktoken chunks:")
for ch in rec_tok.split_text(sample):
    print(" ->", repr(ch))

# Strict token slicing
pure_tok = TokenTextSplitter(
    encoding_name="cl100k_base",
    chunk_size=20,
    chunk_overlap=4,
)
print("Pure TokenTextSplitter chunks:", len(pure_tok.split_text(sample)))
```

**Output:**
```text
Recursive tiktoken chunks:
 -> 'Embeddings map text to dense vectors. Recursive token splitting preserves sentence boundaries while respecting token budgets.'
 -> 'Pure TokenTextSplitter slices strictly by token count.'
Pure TokenTextSplitter chunks: 2
```

### 3. `MarkdownHeaderTextSplitter` (Preserving Heading Hierarchy)

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

md_text = """# RAG Architecture
Introductory overview of retrieval-augmented generation.

## Ingestion
Load documents and normalize noisy whitespace.

### Splitting
Break long sections into overlapping chunks.
"""

md_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ],
    strip_headers=False,  # Keep heading text inside chunk for stronger embeddings
)
md_docs = md_splitter.split_text(md_text)
for d in md_docs:
    print(d.metadata, "|", repr(d.page_content[:45]))
```

**Output:**
```text
{'h1': 'RAG Architecture'} | '# RAG Architecture  \nIntroductory overview of'
{'h1': 'RAG Architecture', 'h2': 'Ingestion'} | '## Ingestion  \nLoad documents and normalize n'
{'h1': 'RAG Architecture', 'h2': 'Ingestion', 'h3': 'Splitting'} | '### Splitting  \nBreak long sections into over'
```

### 4. `HTMLHeaderTextSplitter`, `RecursiveJsonSplitter`, & `Language`-Aware Code Splitting

```python
from langchain_text_splitters import (
    HTMLHeaderTextSplitter,
    Language,
    RecursiveCharacterTextSplitter,
    RecursiveJsonSplitter,
)

# A) HTML headers
html = "<h1>Docs</h1><p>Welcome.</p><h2>Auth</h2><p>Use Bearer tokens.</p>"
html_splitter = HTMLHeaderTextSplitter(
    headers_to_split_on=[("h1", "h1"), ("h2", "h2")]
)
html_docs = html_splitter.split_text(html)
print("HTML chunks:", [(d.metadata, d.page_content) for d in html_docs])

# B) JSON
payload = {
    "service": "billing",
    "plans": {"free": "0 USD", "pro": "29 USD", "enterprise": "custom"},
    "limits": {"api_rpm": 120, "storage_gb": 500},
}
json_splitter = RecursiveJsonSplitter(max_chunk_size=80)
print("JSON chunks:", json_splitter.split_json(payload))

# C) Python code-aware splitting
code = '''
def add(a: int, b: int) -> int:
    return a + b

class Greeter:
    def hello(self, name: str) -> str:
        return f"Hello, {name}!"
'''
py_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=100,
    chunk_overlap=0,
)
print("Python chunks:", len(py_splitter.split_text(code)))
```

**Output:**
```text
HTML chunks: [({'h1': 'Docs'}, 'Welcome.'), ({'h1': 'Docs', 'h2': 'Auth'}, 'Use Bearer tokens.')]
JSON chunks: [{'service': 'billing', 'plans': {'free': '0 USD', 'pro': '29 USD'}}, {'plans': {'enterprise': 'custom'}}, {'limits': {'api_rpm': 120, 'storage_gb': 500}}]
Python chunks: 2
```

---

## Practical Real-World Examples

### 1. Two-Stage Markdown Splitting with Metadata Enrichment (Production RAG)

Stage 1 splits semantically by Markdown headings so each section inherits `h1`/`h2`/`h3`. Stage 2 enforces a strict token budget using `RecursiveCharacterTextSplitter.from_tiktoken_encoder`, preserving **all** original source/page/heading metadata and attaching `chunk_index`, `total_chunks`, and a stable `chunk_id`.

```python
import hashlib
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

def split_markdown_with_metadata(
    doc: Document,
    *,
    chunk_size_tokens: int = 400,
    chunk_overlap_tokens: int = 60,
) -> list[Document]:
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,
    )
    sections = header_splitter.split_text(doc.page_content)

    # Carry forward parent document metadata (source, page, dataset, etc.)
    merged_sections = [
        Document(
            page_content=sec.page_content,
            metadata={**doc.metadata, **sec.metadata},
        )
        for sec in sections
    ]

    token_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=chunk_size_tokens,
        chunk_overlap=chunk_overlap_tokens,
        add_start_index=True,
    )
    chunks = token_splitter.split_documents(merged_sections)

    total = len(chunks)
    enriched: list[Document] = []
    for idx, ch in enumerate(chunks):
        raw_id = f"{ch.metadata.get('source', 'unknown')}:{idx}:{ch.page_content[:80]}"
        chunk_id = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:16]
        enriched.append(
            Document(
                id=chunk_id,
                page_content=ch.page_content,
                metadata={
                    **ch.metadata,
                    "chunk_id": chunk_id,
                    "chunk_index": idx,
                    "total_chunks": total,
                },
            )
        )
    return enriched

# Test
source_doc = Document(
    page_content="# API Guide\n\n## Rate Limits\nFree tier allows 60 req/min.\n\n## Auth\nSend Bearer token in Authorization header.",
    metadata={"source": "api.md", "version": "v2"},
)
result = split_markdown_with_metadata(source_doc, chunk_size_tokens=50, chunk_overlap_tokens=10)
for r in result:
    print(r.metadata["chunk_index"], r.metadata.get("h2"), "|", r.metadata["source"], "|", r.metadata["version"])
```

**Output:**
```text
0 Rate Limits | api.md | v2
1 Auth | api.md | v2
```

### 2. Preparing a Multi-Page PDF Stream with Page Citations

```python
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_paged_documents(
    docs: list[Document],
    chunk_size: int = 1200,
    chunk_overlap: int = 180,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    for i, ch in enumerate(chunks):
        src = ch.metadata.get("source", "doc")
        page = ch.metadata.get("page", 0)
        ch.metadata["citation"] = f"{src} (p.{page + 1})"
        ch.metadata["chunk_index"] = i
    return chunks

pages = [
    Document(page_content="Page one content. " * 20, metadata={"source": "policy.pdf", "page": 0}),
    Document(page_content="Page two content. " * 20, metadata={"source": "policy.pdf", "page": 1}),
]
for c in chunk_paged_documents(pages, chunk_size=250, chunk_overlap=40)[:3]:
    print(c.metadata["citation"], "| start:", c.metadata["start_index"], "| len:", len(c.page_content))
```

**Output:**
```text
policy.pdf (p.1) | start: 0 | len: 233
policy.pdf (p.1) | start: 198 | len: 161
policy.pdf (p.2) | start: 0 | len: 233
```

---

## Common Mistakes & Solutions

| Mistake | ❌ Wrong | ✅ Right |
|---|---|---|
| Deprecated import | `from langchain.text_splitter import RecursiveCharacterTextSplitter` | `from langchain_text_splitters import RecursiveCharacterTextSplitter` |
| Zero overlap everywhere | `chunk_overlap=0` on narrative prose | Use ~10–20% overlap (`chunk_overlap=150` for `chunk_size=1000`) |
| `chunk_overlap >= chunk_size` | `chunk_size=500, chunk_overlap=500` (raises `ValueError`) | Keep `chunk_overlap < chunk_size` (typically 10–20%) |
| Stripping Markdown headers permanently | `strip_headers=True` without prepending them at embed time | Use `strip_headers=False` (or prepend heading breadcrumbs) |
| Losing parent metadata after `MarkdownHeaderTextSplitter` | Passing `md_splitter.split_text(doc.page_content)` straight to vector DB | Merge `{**doc.metadata, **sec.metadata}` onto every section |
| Using `TokenTextSplitter` on structured Markdown/code | Cuts mid-line and mid-function | Use `from_tiktoken_encoder` or `from_language(...)` |
| Blindly splitting before cleaning PDFs | Huge garbage chunks full of page headers/hyphens | Clean text first (see [Document Loaders](document_loaders.md)) |

---

## When to Use Each Method

| Scenario | Recommended Splitter | Why |
|---|---|---|
| General prose, articles, PDFs | `RecursiveCharacterTextSplitter` (or `.from_tiktoken_encoder`) | Best general balance of natural boundaries and size limits |
| Strict LLM/embedding token limits | `RecursiveCharacterTextSplitter.from_tiktoken_encoder` | Guarantees token-exact sizing while keeping paragraph breaks |
| Well-structured Markdown / docs | `MarkdownHeaderTextSplitter` + recursive splitter | Preserves `h1`/`h2`/`h3` hierarchy in metadata |
| HTML pages / scraped docs | `HTMLHeaderTextSplitter` + recursive splitter | Preserves section headings cleanly |
| API payloads / config JSON | `RecursiveJsonSplitter` | Keeps valid nested JSON objects intact |
| Source code repositories | `RecursiveCharacterTextSplitter.from_language(...)` | Respects language syntax boundaries (`def`, `class`, etc.) |
| Pre-delimited records (`---`) | `CharacterTextSplitter(separator="---")` | Explicit single-delimiter splitting |

---

## Practice Exercises

### Easy
1. **Overlap Ratio Check**: Split a 1,500-character text with `RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)` and print the count, min length, and max length of resulting chunks.
<details><summary>Solution</summary>

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = ("Vector search improves recall in RAG systems. " * 35).strip()
splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)
chunks = splitter.split_text(text)
lengths = [len(c) for c in chunks]
print(f"count={len(chunks)}, min={min(lengths)}, max={max(lengths)}")
```
</details>

2. **Code Splitter**: Split a multi-function Python script using `RecursiveCharacterTextSplitter.from_language(Language.PYTHON, chunk_size=120, chunk_overlap=20)` and print each chunk.
<details><summary>Solution</summary>

```python
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

code = "def f1():\n    return 1\n\ndef f2():\n    return 2\n\ndef f3():\n    return 3\n"
splitter = RecursiveCharacterTextSplitter.from_language(
    Language.PYTHON, chunk_size=60, chunk_overlap=0
)
for i, ch in enumerate(splitter.split_text(code)):
    print(f"--- Chunk {i} ---\n{ch}")
```
</details>

### Medium
3. **Breadcrumb Context Prefix**: Given chunks produced by `MarkdownHeaderTextSplitter`, write a function that prepends `"[h1 > h2 > h3]\n"` to each chunk's `page_content` so embeddings capture section context.
<details><summary>Solution</summary>

```python
from langchain_core.documents import Document

def add_heading_breadcrumbs(docs: list[Document]) -> list[Document]:
    out: list[Document] = []
    for d in docs:
        parts = [d.metadata[k] for k in ("h1", "h2", "h3") if k in d.metadata]
        prefix = f"[{' > '.join(parts)}]\n" if parts else ""
        out.append(Document(page_content=prefix + d.page_content, metadata=dict(d.metadata)))
    return out
```
</details>

4. **Token Verification**: Use `tiktoken.get_encoding("cl100k_base")` to assert that every chunk returned by `RecursiveCharacterTextSplitter.from_tiktoken_encoder(encoding_name="cl100k_base", chunk_size=50, chunk_overlap=10)` has `<= 50` tokens.
<details><summary>Solution</summary>

```python
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

enc = tiktoken.get_encoding("cl100k_base")
splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base", chunk_size=50, chunk_overlap=10
)
text = "Chunking balances precision and recall for retrieval systems. " * 25
chunks = splitter.split_text(text)
assert all(len(enc.encode(c)) <= 50 for c in chunks)
print(f"All {len(chunks)} chunks within 50 tokens.")
```
</details>

### Advanced
5. **Streaming Chunk Generator**: Write a generator `stream_chunks(doc_iter, splitter)` that takes a lazy iterator of `Document` objects from `loader.lazy_load()` and yields chunks one document at a time with `chunk_index` metadata so memory stays bounded.
<details><summary>Solution</summary>

```python
from collections.abc import Iterator
from langchain_core.documents import Document
from langchain_text_splitters import TextSplitter

def stream_chunks(doc_iter: Iterator[Document], splitter: TextSplitter) -> Iterator[Document]:
    for doc in doc_iter:
        for idx, chunk in enumerate(splitter.split_documents([doc])):
            yield Document(
                page_content=chunk.page_content,
                metadata={**chunk.metadata, "chunk_index": idx},
            )
```
</details>

6. **Dynamic Splitter Router**: Build `route_and_split(doc)` that selects the right splitter based on file extension in `doc.metadata["source"]`: `.md` → two-stage Markdown + recursive, `.py` → `Language.PYTHON`, `.json` → `RecursiveJsonSplitter`, fallback → `RecursiveCharacterTextSplitter.from_tiktoken_encoder`.
<details><summary>Solution</summary>

```python
import json
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import (
    Language,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
    RecursiveJsonSplitter,
)

def route_and_split(doc: Document) -> list[Document]:
    ext = Path(str(doc.metadata.get("source", ""))).suffix.lower()
    if ext == ".md":
        md = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2")], strip_headers=False)
        sections = [
            Document(page_content=s.page_content, metadata={**doc.metadata, **s.metadata})
            for s in md.split_text(doc.page_content)
        ]
        rec = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base", chunk_size=400, chunk_overlap=60
        )
        return rec.split_documents(sections)
    if ext == ".py":
        py = RecursiveCharacterTextSplitter.from_language(
            Language.PYTHON, chunk_size=800, chunk_overlap=100
        )
        return py.split_documents([doc])
    if ext == ".json":
        data = json.loads(doc.page_content)
        js = RecursiveJsonSplitter(max_chunk_size=600)
        return [
            Document(page_content=c, metadata=dict(doc.metadata))
            for c in js.split_text(data)
        ]
    fallback = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base", chunk_size=400, chunk_overlap=60
    )
    return fallback.split_documents([doc])
```
</details>

---

## Quick Revision Summary

- Always import from standalone **`langchain_text_splitters`** (never `langchain.text_splitter`).
- Default workhorse: `RecursiveCharacterTextSplitter`; for strict token budgets use `.from_tiktoken_encoder(encoding_name="cl100k_base")`.
- Start with **10–20% overlap** (`chunk_size` 300–500 tokens for typical RAG docs) and tune with retrieval metrics.
- Use **two-stage splitting** for Markdown/HTML so heading hierarchy lands in `metadata` alongside `source` and `page`.
- Use `Language`-aware splitting for code and `RecursiveJsonSplitter` for JSON payloads.

## Related Notes

- [Document Loaders](document_loaders.md)
- [Embeddings](embeddings.md)
- [LangChain Basics](langchain_basics.md)
- [Vector Databases](vector_databases.md)
- [Retrievers](retrievers.md)
- [RAG Pipeline](rag_pipeline.md)
- [RAG Implementation Exercises](../09_Practice/rag_implementation_exercises.md)
