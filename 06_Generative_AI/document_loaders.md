# Document Loaders

> **Topic Introduction**
>
> Document loaders ingest raw files, databases, or web pages and normalize them into LangChain `Document` objects containing text (`page_content`) and structured attributes (`metadata`). Clean loading, lazy streaming, and disciplined metadata enrichment directly determine downstream RAG retrieval accuracy and citation quality.
>
> **Package & Version Compatibility (Verified LangChain v1.0+)**
> - Core `Document` & `BaseLoader`: `langchain-core >= 1.0`
> - Standard loaders (`TextLoader`, `DirectoryLoader`, `PyPDFLoader`, `CSVLoader`, `JSONLoader`, `WebBaseLoader`): `langchain-community`
> - Format dependencies: `pypdf` (PDF), `jq` (JSON), `beautifulsoup4` + `lxml` (Web)
> - Install: `pip install langchain-core langchain-community pypdf beautifulsoup4` *(add `jq` when using `JSONLoader`)*

---

## Current vs Deprecated Imports

| Feature | ❌ Deprecated (v0.x) | ✅ Current (LangChain v1.0+) |
|---|---|---|
| `Document` class | `from langchain.schema import Document` | `from langchain_core.documents import Document` |
| `BaseLoader` base class | `from langchain.document_loaders.base import BaseLoader` | `from langchain_core.document_loaders import BaseLoader` |
| File/web loaders | `from langchain.document_loaders import PyPDFLoader` | `from langchain_community.document_loaders import PyPDFLoader` |
| Loading huge directories | `docs = loader.load()` (loads all into RAM) | `for doc in loader.lazy_load(): ...` (streaming generator) |

---

## Important Syntax

| Task | Modern Syntax | Notes |
|---|---|---|
| Create a `Document` | `Document(page_content="...", metadata={"source": "a.md"})` | Optional `id="..."` field supported |
| Load plain text / Markdown | `TextLoader("notes.md", encoding="utf-8")` | Always specify UTF-8 or `autodetect_encoding=True` |
| Load directory of files | `DirectoryLoader("./docs", glob="**/*.md", loader_cls=TextLoader)` | Pair with `silent_errors=True` for mixed dirs |
| Load PDF page-by-page | `PyPDFLoader("report.pdf", mode="page")` | `mode="single"` merges all pages into one `Document` |
| Load CSV rows | `CSVLoader("data.csv", source_column="url", metadata_columns=["category"])` | Each row becomes one `Document` |
| Load JSON via `jq` | `JSONLoader("items.json", jq_schema=".items[]", content_key="body")` | Requires `jq` package |
| Load web pages | `WebBaseLoader(web_paths=["https://..."], bs_kwargs={...})` | Use `SoupStrainer` to strip nav/footer noise |
| Memory-efficient loading | `for doc in loader.lazy_load():` | Generator; yields one `Document` at a time |
| Custom loader | Subclass `BaseLoader` and implement `lazy_load(self)` | `.load()` works automatically from `lazy_load()` |

---

## Commonly Used Methods & Functions

| Loader / Class | Key Parameters | Metadata Populated | Extra Dependency |
|---|---|---|---|
| `Document` | `page_content`, `metadata`, `id` | User-supplied dict | None (`langchain-core`) |
| `TextLoader` | `file_path`, `encoding="utf-8"`, `autodetect_encoding=False` | `{"source": path}` | None |
| `DirectoryLoader` | `path`, `glob`, `loader_cls`, `loader_kwargs`, `use_multithreading`, `silent_errors` | Delegated to `loader_cls` | Optional `tqdm` (`show_progress`) |
| `PyPDFLoader` | `file_path`, `mode="page"`, `extraction_mode="plain"` | `source`, `page`, `page_label`, `total_pages` | `pypdf` |
| `CSVLoader` | `file_path`, `source_column`, `metadata_columns`, `csv_args` | `source`, `row`, + `metadata_columns` | stdlib `csv` |
| `JSONLoader` | `file_path`, `jq_schema`, `content_key`, `metadata_func`, `text_content` | `source`, `seq_num`, + custom | `jq` |
| `WebBaseLoader` | `web_paths`, `bs_kwargs`, `header_template` | `source`, `title`, `description`, `language` | `beautifulsoup4` |
| `BaseLoader` | Override `lazy_load(self) -> Iterator[Document]` | Whatever you attach | None (`langchain-core`) |

---

## Syntax Examples with Expected Outputs

### 1. Working with `Document` Objects (Runnable Offline)

```python
from langchain_core.documents import Document

doc = Document(
    id="doc-001",
    page_content="Python 3.12 introduced improved f-string parsing.",
    metadata={
        "source": "release_notes.md",
        "page": 1,
        "topic": "python",
    },
)

print("ID:", doc.id)
print("Text:", doc.page_content)
print("Meta:", doc.metadata)
```

**Output:**
```text
ID: doc-001
Text: Python 3.12 introduced improved f-string parsing.
Meta: {'source': 'release_notes.md', 'page': 1, 'topic': 'python'}
```

### 2. `TextLoader`, `DirectoryLoader`, & `lazy_load()`

```python
from langchain_community.document_loaders import DirectoryLoader, TextLoader

# Single file
single_loader = TextLoader("notes/overview.md", encoding="utf-8")
docs = single_loader.load()
print(f"Loaded {len(docs)} file(s), source={docs[0].metadata['source']}")

# Whole directory (streaming lazily to keep RAM flat)
dir_loader = DirectoryLoader(
    path="./docs",
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8", "autodetect_encoding": True},
    use_multithreading=True,
    silent_errors=True,
)

count = 0
for doc in dir_loader.lazy_load():
    count += 1
    # Process/split/embed one document at a time
print("Streamed documents:", count)
```

**Illustrative Output:**
```text
Loaded 1 file(s), source=notes/overview.md
Streamed documents: 42
```

### 3. `PyPDFLoader` (Page Mode vs Single Mode)

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("handbook.pdf", mode="page")
for page_doc in loader.lazy_load():
    print(
        f"page={page_doc.metadata.get('page')} "
        f"| chars={len(page_doc.page_content)} "
        f"| source={page_doc.metadata.get('source')}"
    )
```

**Illustrative Output:**
```text
page=0 | chars=1420 | source=handbook.pdf
page=1 | chars=1895 | source=handbook.pdf
page=2 | chars=932 | source=handbook.pdf
```

### 4. `CSVLoader` & `JSONLoader`

```python
from langchain_community.document_loaders import CSVLoader, JSONLoader

# CSVLoader: keep selected columns as filterable metadata
csv_loader = CSVLoader(
    file_path="tickets.csv",
    source_column="ticket_id",
    metadata_columns=["priority", "team"],
    encoding="utf-8",
)
ticket_docs = csv_loader.load()
print(ticket_docs[0].metadata)

# JSONLoader: requires `pip install jq`
def extract_json_meta(record: dict, metadata: dict) -> dict:
    metadata["author"] = record.get("author", "unknown")
    metadata["category"] = record.get("category", "general")
    return metadata

json_loader = JSONLoader(
    file_path="articles.json",
    jq_schema=".articles[]",
    content_key="body",
    metadata_func=extract_json_meta,
)
article_docs = json_loader.load()
print(article_docs[0].metadata)
```

**Illustrative Output:**
```text
{'source': 'T-1042', 'row': 0, 'priority': 'high', 'team': 'billing'}
{'source': 'articles.json', 'seq_num': 1, 'author': 'Ada', 'category': 'engineering'}
```

### 5. `WebBaseLoader` with `SoupStrainer`

```python
import bs4
from langchain_community.document_loaders import WebBaseLoader

# Note: set USER_AGENT env var or pass header_template to avoid HTTP 403 blocks
loader = WebBaseLoader(
    web_paths=("https://docs.python.org/3/whatsnew/3.12.html",),
    bs_kwargs={
        "parse_only": bs4.SoupStrainer(class_=("body", "document"))
    },
    header_template={"User-Agent": "MyRAGDocsBot/1.0"},
)
web_docs = loader.load()
print(web_docs[0].metadata.get("source"), "| chars:", len(web_docs[0].page_content))
```

**Illustrative Output:**
```text
https://docs.python.org/3/whatsnew/3.12.html | chars: 48210
```

---

## Practical Real-World Examples

### 1. Cleaning Noisy PDF Text & Enriching Metadata

PDFs routinely contain broken line-end hyphens, repeated blank lines, stray page headers/footers, and ligature characters (`ﬁ`, `ﬂ`). Cleaning **before** splitting dramatically improves chunk coherence and embeddings.

```python
from datetime import datetime, timezone
import hashlib
import re
import unicodedata
from collections.abc import Iterator
from langchain_core.documents import Document

def clean_pdf_text(text: str) -> str:
    """Normalize Unicode, fix line-break hyphens, and collapse noisy whitespace."""
    text = unicodedata.normalize("NFKC", text)
    # Remove common standalone page numbers like "Page 3 of 12" or "- 3 -"
    text = re.sub(r"(?im)^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|-\s*\d+\s*-)\s*$", "", text)
    # Rejoin hyphenated words split across line breaks: "trans-\nformer" -> "transformer"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Replace single line breaks inside paragraphs with spaces, keep paragraph breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    # Collapse excess spaces and blank lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def enrich_documents(
    docs: Iterator[Document],
    *,
    dataset: str,
    min_chars: int = 50,
) -> Iterator[Document]:
    """Clean, filter empty pages, and attach stable citation & dedup metadata."""
    ingested_at = datetime.now(timezone.utc).isoformat()
    for idx, doc in enumerate(docs):
        cleaned = clean_pdf_text(doc.page_content)
        if len(cleaned) < min_chars:
            continue
        content_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
        source = str(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page", idx)
        yield Document(
            id=f"{content_hash}-{page}",
            page_content=cleaned,
            metadata={
                **doc.metadata,
                "source": source,
                "page": page,
                "chunk_id": f"{dataset}:{content_hash}:p{page}",
                "dataset": dataset,
                "content_hash": content_hash,
                "ingested_at": ingested_at,
            },
        )

# Runnable test
raw = [
    Document(
        page_content="Page 1 of 10\n\nRetrie-\nval quality\ndepends on clean data.\n\n\n  End.",
        metadata={"source": "rag_guide.pdf", "page": 0},
    )
]
processed = list(enrich_documents(iter(raw), dataset="internal-kb", min_chars=10))
print(processed[0].page_content)
print(processed[0].metadata)
```

**Output:**
```text
Retrieval quality depends on clean data.

End.
{'source': 'rag_guide.pdf', 'page': 0, 'chunk_id': 'internal-kb:...', 'dataset': 'internal-kb', 'content_hash': '...', 'ingested_at': '2026-...+00:00'}
```

*(Note: `content_hash` and `ingested_at` vary with timestamp/content.)*

### 2. Custom `BaseLoader` for JSONL Support Tickets (Streaming)

```python
import json
from collections.abc import Iterator
from pathlib import Path
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

class JSONLTicketLoader(BaseLoader):
    """Lazily load support tickets from a JSON Lines file."""

    def __init__(self, file_path: str | Path, min_length: int = 10) -> None:
        self.file_path = Path(file_path)
        self.min_length = min_length

    def lazy_load(self) -> Iterator[Document]:
        with self.file_path.open("r", encoding="utf-8") as fh:
            for line_num, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                body = f"Subject: {record.get('subject', '')}\n\n{record.get('body', '')}".strip()
                if len(body) < self.min_length:
                    continue
                yield Document(
                    id=str(record.get("id", f"line-{line_num}")),
                    page_content=body,
                    metadata={
                        "source": str(self.file_path),
                        "line_number": line_num,
                        "ticket_id": record.get("id"),
                        "product": record.get("product", "unknown"),
                        "created_at": record.get("created_at"),
                    },
                )

# Usage:
# loader = JSONLTicketLoader("tickets.jsonl")
# for doc in loader.lazy_load():
#     ...
```

> **Note:** Implementing `lazy_load()` automatically enables `loader.load()`, which simply wraps `list(self.lazy_load())`.

---

## Common Mistakes & Solutions

| Mistake | ❌ Wrong | ✅ Right |
|---|---|---|
| Deprecated imports | `from langchain.document_loaders import TextLoader` | `from langchain_community.document_loaders import TextLoader` |
| Omitting encoding on Windows/mixed files | `TextLoader("data.txt")` (`UnicodeDecodeError`) | `TextLoader("data.txt", encoding="utf-8", autodetect_encoding=True)` |
| Using `.load()` on gigabytes of files | `all_docs = dir_loader.load()` (OOM risk) | Iterate with `dir_loader.lazy_load()` |
| Indexing raw uncleaned PDF text | Embedding `"trans-\nformer\n\nPage 4 of 20"` | Clean line breaks, ligatures, headers/footers first |
| Dropping metadata on rebuild | Creating `Document(page_content=cleaned)` without `metadata=doc.metadata` | Preserve and enrich `{**doc.metadata, ...}` |
| Scraping whole web pages blindly | `WebBaseLoader(url)` including navbars & cookie banners | Pass `bs_kwargs={"parse_only": bs4.SoupStrainer(...)}` |
| Implementing `load()` instead of `lazy_load()` | Custom `BaseLoader` buffers everything in a list | Implement `lazy_load()` generator; `load()` is inherited |

---

## When to Use Each Method

| Source Type | Recommended Loader | Key Configuration |
|---|---|---|
| Plain `.txt`, `.md`, source files | `TextLoader` | `encoding="utf-8"`, `autodetect_encoding=True` |
| Folder tree of uniform files | `DirectoryLoader` | `glob`, `loader_cls`, `silent_errors=True`, `lazy_load()` |
| Standard digital PDFs | `PyPDFLoader` | `mode="page"` for citations + custom text cleaner |
| Tabular exports / structured records | `CSVLoader` | `source_column` + `metadata_columns` for filtering |
| Nested JSON documents | `JSONLoader` (or custom `BaseLoader`) | `jq_schema` + `metadata_func` |
| Documentation / article web pages | `WebBaseLoader` | `SoupStrainer` + custom `User-Agent` |
| Proprietary APIs, SQL, JSONL, internal formats | Custom `BaseLoader` | Implement `lazy_load()` yielding enriched `Document`s |

---

## Practice Exercises

### Easy
1. **Create & Enrich**: Write a function `tag_documents(docs, env="prod")` that returns new `Document` instances adding `"env": env` to metadata without mutating the original documents' metadata dicts.
<details><summary>Solution</summary>

```python
from langchain_core.documents import Document

def tag_documents(docs: list[Document], env: str = "prod") -> list[Document]:
    return [
        Document(
            id=d.id,
            page_content=d.page_content,
            metadata={**d.metadata, "env": env},
        )
        for d in docs
    ]
```
</details>

2. **Safe TextLoader**: Load a `.txt` file created in `tmp_path` using `TextLoader` with UTF-8 encoding and print its `source` metadata and character length.
<details><summary>Solution</summary>

```python
from pathlib import Path
from langchain_community.document_loaders import TextLoader

p = Path("sample.txt")
p.write_text("Hello RAG world!", encoding="utf-8")
docs = TextLoader(str(p), encoding="utf-8").load()
print(docs[0].metadata["source"], len(docs[0].page_content))
```
</details>

### Medium
3. **PDF Noise Cleaner**: Extend `clean_pdf_text` to also strip a caller-supplied recurring header/footer string (e.g., `"CONFIDENTIAL - ACME CORP"`) case-insensitively.
<details><summary>Solution</summary>

```python
import re

def strip_boilerplate(text: str, phrases: list[str]) -> str:
    for phrase in phrases:
        text = re.sub(rf"(?im)^\s*{re.escape(phrase)}\s*$", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
```
</details>

4. **Idempotent Deduplication**: Write a generator `dedup_documents(docs)` that tracks SHA-256 hashes of normalized `page_content` and skips exact duplicates while streaming lazily.
<details><summary>Solution</summary>

```python
import hashlib
from collections.abc import Iterator
from langchain_core.documents import Document

def dedup_documents(docs: Iterator[Document]) -> Iterator[Document]:
    seen: set[str] = set()
    for doc in docs:
        norm = " ".join(doc.page_content.split()).lower()
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        yield doc
```
</details>

### Advanced
5. **Custom Markdown Frontmatter Loader**: Subclass `BaseLoader` to load a `.md` file that optionally starts with `---\nkey: value\n---` YAML-style frontmatter, placing parsed key/value pairs in `metadata` and the body (without frontmatter) in `page_content`.
<details><summary>Solution</summary>

```python
from collections.abc import Iterator
from pathlib import Path
import re
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

class FrontmatterMarkdownLoader(BaseLoader):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def lazy_load(self) -> Iterator[Document]:
        raw = self.path.read_text(encoding="utf-8")
        meta: dict[str, str] = {"source": str(self.path)}
        body = raw
        match = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, flags=re.DOTALL)
        if match:
            header, body = match.group(1), match.group(2)
            for line in header.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
        yield Document(page_content=body.strip(), metadata=meta)
```
</details>

6. **Streaming Ingestion Stats**: Write a wrapper function `summarize_loader(loader)` that consumes `loader.lazy_load()` in constant memory and returns `{"doc_count": int, "total_chars": int, "unique_sources": int, "empty_docs": int}`.
<details><summary>Solution</summary>

```python
from langchain_core.document_loaders import BaseLoader

def summarize_loader(loader: BaseLoader) -> dict[str, int]:
    doc_count = 0
    total_chars = 0
    empty_docs = 0
    sources: set[str] = set()
    for doc in loader.lazy_load():
        doc_count += 1
        length = len(doc.page_content.strip())
        total_chars += length
        if length == 0:
            empty_docs += 1
        sources.add(str(doc.metadata.get("source", "unknown")))
    return {
        "doc_count": doc_count,
        "total_chars": total_chars,
        "unique_sources": len(sources),
        "empty_docs": empty_docs,
    }
```
</details>

---

## Quick Revision Summary

- Import `Document` and `BaseLoader` from `langchain_core`; standard loaders from `langchain_community.document_loaders`.
- Prefer `lazy_load()` over `load()` to avoid memory spikes on large corpora.
- Clean noisy PDF text (Unicode normalization, broken hyphens, headers/footers, whitespace) **before** chunking.
- Enrich metadata with `source`, `page`, `chunk_id`, `content_hash`, and ISO 8601 `ingested_at` timestamp for citations and idempotent re-indexing.
- Subclass `BaseLoader` and implement `lazy_load()` for custom formats — `.load()` comes free.

## Related Notes

- [Text Splitters](text_splitters.md)
- [Embeddings](embeddings.md)
- [LangChain Basics](langchain_basics.md)
- [Vector Databases](vector_databases.md)
- [Retrievers](retrievers.md)
- [RAG Pipeline](rag_pipeline.md)
- [RAG Implementation Exercises](../09_Practice/rag_implementation_exercises.md)
