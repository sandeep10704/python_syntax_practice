# Day 27 Solutions — Text Splitting & Chunking Algorithms

> Back to problems: [day_27.md](../day_27.md) · Prev: [day_26.md](../day_26.md) · Next: [day_28.md](../day_28.md)  
> **Problems 1–7, 9, 10 are pure Python stdlib (directly executed); Problem 8 uses `numpy` (syntax & math verified).**

---

### Solution 1: Fixed-Window Character Splitter with Offset Tracking

```python
def fixed_window_split(text: str, chunk_size: int, chunk_overlap: int = 0) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if not (0 <= chunk_overlap < chunk_size):
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
    if not text:
        return []

    step = chunk_size - chunk_overlap
    chunks: list[dict] = []
    for start in range(0, len(text), step):
        end = min(start + chunk_size, len(text))
        chunks.append({"start_char": start, "end_char": end, "text": text[start:end]})
        if end == len(text):
            break
    return chunks


text = "ABCDEFGHIJKL"
for c in fixed_window_split(text, chunk_size=5, chunk_overlap=2):
    print(f"({c['start_char']}, {c['end_char']}): {c['text']!r}")
```

**Output**
```text
(0, 5): 'ABCDE'
(3, 8): 'DEFGH'
(6, 11): 'GHIJK'
(9, 12): 'JKL'
```

**Takeaway:** Breaking as soon as `end == len(text)` avoids emitting a useless trailing chunk strictly contained in the previous window.

---

### Solution 2: Abbreviation-Safe Sentence-Boundary Packer

```python
import re

ABBREVIATIONS = {"dr.", "mr.", "ms.", "e.g.", "i.e."}


def _split_sentences(text: str) -> list[str]:
    raw_parts = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences: list[str] = []
    for part in raw_parts:
        if not part:
            continue
        if sentences and sentences[-1].split()[-1].lower() in ABBREVIATIONS:
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences


def pack_sentences(text: str, max_chars: int) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0")
    if not text.strip():
        return []

    chunks: list[str] = []
    current = ""
    for sent in _split_sentences(text):
        candidate = sent if not current else f"{current} {sent}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


text = (
    "Dr. Patel approved v2.1 yesterday. "
    "Use caching, e.g. Redis, for hot reads. "
    "Latency fell sharply! "
    "Monitor p99 daily."
)
for i, ch in enumerate(pack_sentences(text, max_chars=75)):
    print(f"{i}: {ch}")
```

**Output**
```text
0: Dr. Patel approved v2.1 yesterday. Use caching, e.g. Redis, for hot reads.
1: Latency fell sharply! Monitor p99 daily.
```

**Takeaway:** Even a 5-line abbreviation guard dramatically outperforms naive `text.split(". ")` on legal, medical, and technical corpora.

---

### Solution 3: Token-Budget Chunker with Overlap

```python
import re


def token_budget_split(text: str, max_tokens: int, token_overlap: int = 0) -> list[dict]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be > 0")
    if not (0 <= token_overlap < max_tokens):
        raise ValueError("token_overlap must satisfy 0 <= token_overlap < max_tokens")

    tokens = re.findall(r"\w+|[^\w\s]", text)
    if not tokens:
        return []

    step = max_tokens - token_overlap
    chunks: list[dict] = []
    for start in range(0, len(tokens), step):
        end = min(start + max_tokens, len(tokens))
        window = tokens[start:end]
        chunks.append(
            {
                "text": " ".join(window),
                "token_count": len(window),
                "token_span": (start, end),
            }
        )
        if end == len(tokens):
            break
    return chunks


sample = "RAG grounds LLM answers, cutting hallucinations sharply!"
for c in token_budget_split(sample, max_tokens=5, token_overlap=2):
    print(f"{c['token_span']} [{c['token_count']}]: {c['text']}")
```

**Output**
```text
(0, 5) [5]: RAG grounds LLM answers ,
(3, 8) [5]: answers , cutting hallucinations sharply
(6, 9) [3]: hallucinations sharply !
```

**Takeaway:** Character estimates drift wildly on code and CJK text; swap the regex tokenizer for `tiktoken` in production with zero architectural change.

---

### Solution 4: Recursive Separator Splitter from Scratch

```python
DEFAULT_SEPS = ["\n\n", "\n", ". ", " ", ""]


def _merge_pieces(pieces: list[str], sep: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    merged: list[str] = []
    cur = ""
    for piece in pieces:
        candidate = piece if not cur else f"{cur}{sep}{piece}"
        if len(candidate) <= chunk_size:
            cur = candidate
        else:
            if cur:
                merged.append(cur)
                if chunk_overlap > 0:
                    tail = cur[-chunk_overlap:]
                    cur = f"{tail}{sep}{piece}" if len(tail) + len(sep) + len(piece) <= chunk_size else piece
                else:
                    cur = piece
            else:
                merged.append(piece)
                cur = ""
    if cur:
        merged.append(cur)
    return merged


def recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int = 0,
    separators: list[str] | None = None,
) -> list[str]:
    seps = DEFAULT_SEPS if separators is None else separators
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    sep = seps[-1]
    remaining: list[str] = []
    for idx, candidate in enumerate(seps):
        if candidate == "" or candidate in text:
            sep = candidate
            remaining = seps[idx + 1 :]
            break

    if sep == "":
        step = max(1, chunk_size - chunk_overlap)
        out = []
        for i in range(0, len(text), step):
            out.append(text[i : i + chunk_size])
            if i + chunk_size >= len(text):
                break
        return out

    raw_parts = [p.strip() for p in text.split(sep) if p.strip()]
    # Keep period attached when splitting on ". "
    if sep == ". ":
        raw_parts = [
            p if p.endswith(".") or i == len(raw_parts) - 1 else p + "."
            for i, p in enumerate(raw_parts)
        ]
        join_sep = " "
    else:
        join_sep = sep

    chunks: list[str] = []
    good: list[str] = []
    for part in raw_parts:
        if len(part) <= chunk_size:
            good.append(part)
        else:
            if good:
                chunks.extend(_merge_pieces(good, join_sep, chunk_size, chunk_overlap))
                good = []
            chunks.extend(recursive_split(part, chunk_size, chunk_overlap, remaining))
    if good:
        chunks.extend(_merge_pieces(good, join_sep, chunk_size, chunk_overlap))
    return chunks


doc = (
    "Paragraph one introduces indexing.\n\n"
    "Paragraph two is longer. It explains HNSW graphs. It also explains recall.\n\n"
    "Supercalifragilisticexpialidocious"
)
for i, ch in enumerate(recursive_split(doc, chunk_size=40, chunk_overlap=0)):
    print(f"{i} ({len(ch)}): {ch!r}")
```

**Output**
```text
0 (34): 'Paragraph one introduces indexing.'
1 (24): 'Paragraph two is longer.'
2 (24): 'It explains HNSW graphs.'
3 (24): 'It also explains recall.'
4 (34): 'Supercalifragilisticexpialidocious'
```

**Takeaway:** Recursive splitting preserves semantic boundaries (paragraphs -> lines -> sentences -> words) and only falls back to hard character slicing on pathological long tokens.

---

### Solution 5: Markdown Header-Hierarchy Splitter with Breadcrumbs

````python
import re

HEADER_RE = re.compile(r"^(#{1,3})\s+(.*)$")


def split_markdown_by_headers(md_text: str) -> list[dict]:
    stack: dict[int, str] = {}
    buffer: list[str] = []
    sections: list[dict] = []
    in_code = False

    def flush() -> None:
        content = "\n".join(buffer).strip()
        buffer.clear()
        if not content:
            return
        header_path = [stack[lvl] for lvl in sorted(stack)]
        sections.append(
            {
                "header_path": header_path,
                "breadcrumb": " > ".join(header_path),
                "content": content,
            }
        )

    for line in md_text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            buffer.append(line)
            continue

        match = None if in_code else HEADER_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            stack = {k: v for k, v in stack.items() if k < level}
            stack[level] = title
        else:
            buffer.append(line)

    flush()
    return sections


md = """# API Guide
Intro text.

## Auth
Use bearer tokens.
```python
# not a heading
token = "abc"
```

### Scopes
Read and write.

## Limits
100 req/s.
"""
for s in split_markdown_by_headers(md):
    lines = s["content"].splitlines()
    summary = lines[0] if len(lines) == 1 else f"{lines[0]} | lines={len(lines)}"
    print(f"[{s['breadcrumb']}] -> {summary}")
````

**Output**
```text
[API Guide] -> Intro text.
[API Guide > Auth] -> Use bearer tokens. | lines=5
[API Guide > Auth > Scopes] -> Read and write.
[API Guide > Limits] -> 100 req/s.
```

**Takeaway:** Tracking fenced code state prevents Python/Shell `# comments` from spawning bogus headings that destroy your breadcrumb metadata.

---

### Solution 6: Python Code-Aware Splitter (Decorator-Safe)

```python
import re

SYMBOL_RE = re.compile(r"^(async\s+def|def|class)\s+(\w+)")


def split_python_code(source: str, max_chars: int = 200) -> list[dict]:
    lines = source.splitlines()
    chunks: list[dict] = []
    cur_kind, cur_name = "module", "<preamble>"
    cur_lines: list[str] = []
    pending_decorators: list[str] = []

    def flush() -> None:
        while cur_lines and not cur_lines[-1].strip():
            cur_lines.pop()
        if not cur_lines:
            return
        content = "\n".join(cur_lines)
        chunks.append(
            {
                "symbol_kind": cur_kind,
                "symbol_name": cur_name,
                "content": content,
                "line_count": len(cur_lines),
                "oversized": len(content) > max_chars,
            }
        )
        cur_lines.clear()

    for line in lines:
        if line.startswith("@"):
            pending_decorators.append(line)
            continue

        match = SYMBOL_RE.match(line)
        if match:
            flush()
            raw_kind, cur_name = match.group(1), match.group(2)
            cur_kind = (
                "async_function"
                if raw_kind.startswith("async")
                else ("class" if raw_kind == "class" else "function")
            )
            cur_lines.extend(pending_decorators)
            pending_decorators.clear()
            cur_lines.append(line)
        else:
            if pending_decorators:
                cur_lines.extend(pending_decorators)
                pending_decorators.clear()
            cur_lines.append(line)

    if pending_decorators:
        cur_lines.extend(pending_decorators)
    flush()
    return chunks


code = """import math

@lru_cache(maxsize=None)
def norm(vec):
    return math.sqrt(sum(x * x for x in vec))

async def fetch_doc(doc_id):
    return {"id": doc_id}

class Retriever:
    def score(self, q, d):
        return 1.0
"""
for ch in split_python_code(code):
    print(f"{ch['symbol_kind']} | {ch['symbol_name']} | lines={ch['line_count']}")
```

**Output**
```text
module | <preamble> | lines=1
function | norm | lines=3
async_function | fetch_doc | lines=2
class | Retriever | lines=3
```

**Takeaway:** Keeping decorators attached to their `def`/`class` prevents retrieval from returning `@app.get("/users")` detached from its handler.

---

### Solution 7: Parent-Child Chunk Mapper & Expansion

```python
def _slice(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)] if text else []


def build_parent_child_index(
    docs: list[dict], parent_size: int, child_size: int
) -> tuple[dict[str, dict], list[dict]]:
    parents: dict[str, dict] = {}
    children: list[dict] = []

    for doc in docs:
        doc_id = doc["doc_id"]
        for p_idx, p_text in enumerate(_slice(doc["text"], parent_size)):
            parent_id = f"{doc_id}::p{p_idx}"
            parents[parent_id] = {"parent_id": parent_id, "doc_id": doc_id, "text": p_text}
            for c_idx, c_text in enumerate(_slice(p_text, child_size)):
                child_id = f"{parent_id}::c{c_idx}"
                children.append(
                    {
                        "child_id": child_id,
                        "parent_id": parent_id,
                        "doc_id": doc_id,
                        "text": c_text,
                    }
                )
    return parents, children


def expand_to_parents(
    child_ids: list[str], children: list[dict], parents_by_id: dict[str, dict]
) -> list[dict]:
    child_to_parent = {c["child_id"]: c["parent_id"] for c in children}
    seen: set[str] = set()
    result: list[dict] = []
    for cid in child_ids:
        pid = child_to_parent.get(cid)
        if pid is None or pid in seen:
            continue
        seen.add(pid)
        result.append(parents_by_id[pid])
    return result


docs = [{"doc_id": "d1", "text": "0123456789abcdefghij"}]
parents, children = build_parent_child_index(docs, parent_size=10, child_size=4)
retrieved_child_ids = ["d1::p0::c2", "d1::p1::c0", "d1::p0::c0"]
expanded = expand_to_parents(retrieved_child_ids, children, parents)
print("num_parents:", len(parents))
print("num_children:", len(children))
print("expanded_ids:", [p["parent_id"] for p in expanded])
print("expanded_texts:", [p["text"] for p in expanded])
```

**Output**
```text
num_parents: 2
num_children: 6
expanded_ids: ['d1::p0', 'd1::p1']
expanded_texts: ['0123456789', 'abcdefghij']
```

**Takeaway:** Decoupling retrieval granularity (small children) from generation context (large parents) solves the classic chunk-size precision-vs-context trade-off.

---

### Solution 8: Semantic-Breakpoint Splitter Using NumPy Cosine Drops

```python
import numpy as np


def semantic_split(
    sentences: list[str],
    embeddings: np.ndarray,
    percentile: float = 25.0,
    min_sentences: int = 1,
) -> list[dict]:
    if not sentences:
        return []
    if len(sentences) == 1:
        return [{"sentences": sentences[:], "text": sentences[0]}]

    norms = np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    normed = embeddings / norms
    sims = (normed[:-1] * normed[1:]).sum(axis=1)
    cutoff = float(np.percentile(sims, percentile))

    chunks: list[dict] = []
    cur: list[str] = [sentences[0]]
    for i, sim in enumerate(sims):
        if sim <= cutoff and len(cur) >= min_sentences:
            chunks.append({"sentences": cur, "text": " ".join(cur)})
            cur = [sentences[i + 1]]
        else:
            cur.append(sentences[i + 1])
    if cur:
        chunks.append({"sentences": cur, "text": " ".join(cur)})
    return chunks


sentences = [
    "HNSW builds a navigable graph.",
    "Graph traversal gives sub-ms search.",
    "OAuth tokens expire every hour.",
    "Refresh tokens rotate securely.",
    "Backups run nightly at 02:00 UTC.",
]
embeddings = np.array(
    [
        [1.00, 0.05, 0.00],
        [0.98, 0.12, 0.00],
        [0.05, 0.99, 0.04],
        [0.08, 0.97, 0.10],
        [0.00, 0.05, 1.00],
    ],
    dtype=float,
)
norms = np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
normed = embeddings / norms
sims = (normed[:-1] * normed[1:]).sum(axis=1)
print("adj_sims:", [round(float(x), 4) for x in sims])
print("cutoff:", round(float(np.percentile(sims, 40.0)), 4))
for idx, ch in enumerate(semantic_split(sentences, embeddings, percentile=40.0)):
    print(f"chunk {idx} ({len(ch['sentences'])}): {ch['text']}")
```

**Output**
```text
adj_sims: [0.9974, 0.1713, 0.9976, 0.1516]
cutoff: 0.3365
chunk 0 (2): HNSW builds a navigable graph. Graph traversal gives sub-ms search.
chunk 1 (2): OAuth tokens expire every hour. Refresh tokens rotate securely.
chunk 2 (1): Backups run nightly at 02:00 UTC.
```

**Takeaway:** Percentile thresholds adapt automatically to each embedding model's cosine distribution — far more portable than hard-coded cutoffs like `0.75`.

---

### Solution 9: Overlapping Chunk Span Reconciler

```python
from collections import defaultdict


def stitch_overlapping_chunks(chunks: list[dict]) -> list[dict]:
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for ch in chunks:
        by_doc[ch["doc_id"]].append(ch)

    stitched: list[dict] = []
    for doc_id in sorted(by_doc):
        spans = sorted(by_doc[doc_id], key=lambda c: (c["start_char"], c["end_char"]))
        cur = {
            "doc_id": doc_id,
            "start_char": spans[0]["start_char"],
            "end_char": spans[0]["end_char"],
            "text": spans[0]["text"],
            "merged_count": 1,
        }
        for sp in spans[1:]:
            if sp["start_char"] <= cur["end_char"]:
                if sp["end_char"] > cur["end_char"]:
                    overlap = cur["end_char"] - sp["start_char"]
                    cur["text"] += sp["text"][overlap:]
                    cur["end_char"] = sp["end_char"]
                cur["merged_count"] += 1
            else:
                stitched.append(cur)
                cur = {
                    "doc_id": doc_id,
                    "start_char": sp["start_char"],
                    "end_char": sp["end_char"],
                    "text": sp["text"],
                    "merged_count": 1,
                }
        stitched.append(cur)
    return stitched


retrieved = [
    {"doc_id": "d1", "start_char": 6, "end_char": 14, "text": "GHJKLMNO"},
    {"doc_id": "d2", "start_char": 0, "end_char": 4, "text": "WXYZ"},
    {"doc_id": "d1", "start_char": 0, "end_char": 9, "text": "ABCDEFGHJ"},
    {"doc_id": "d1", "start_char": 20, "end_char": 25, "text": "12345"},
]
for s in stitch_overlapping_chunks(retrieved):
    print(f"{s['doc_id']} [{s['start_char']}:{s['end_char']}] merged={s['merged_count']}: {s['text']}")
```

**Output**
```text
d1 [0:14] merged=2: ABCDEFGHJKLMNO
d1 [20:25] merged=1: 12345
d2 [0:4] merged=1: WXYZ
```

**Takeaway:** Merging overlapping chunks restores contiguous prose flow for the LLM while trimming duplicated overlap tokens from your context budget.

---

### Solution 10: Chunk Quality Auditor

```python
import hashlib
import re


def audit_chunks(chunks: list[dict], min_chars: int = 20, max_chars: int = 120) -> dict:
    too_short: list[str] = []
    too_long: list[str] = []
    mid_sentence_end: list[str] = []
    duplicate_ids: list[str] = []
    low_lexical_diversity: list[str] = []
    seen_hashes: set[str] = set()

    for ch in chunks:
        cid = ch["chunk_id"]
        text = ch["text"].strip()
        if len(text) < min_chars:
            too_short.append(cid)
        if len(text) > max_chars:
            too_long.append(cid)
        if text and text[-1] not in ".!?`":
            mid_sentence_end.append(cid)

        canonical = re.sub(r"\s+", " ", text).lower()
        h = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            duplicate_ids.append(cid)
        else:
            seen_hashes.add(h)

        words = re.findall(r"[a-z0-9']+", text.lower())
        if len(words) >= 4 and (len(set(words)) / len(words)) < 0.5:
            low_lexical_diversity.append(cid)

    issue_lists = [too_short, too_long, mid_sentence_end, duplicate_ids, low_lexical_diversity]
    return {
        "total": len(chunks),
        "too_short": too_short,
        "too_long": too_long,
        "mid_sentence_end": mid_sentence_end,
        "duplicate_ids": duplicate_ids,
        "low_lexical_diversity": low_lexical_diversity,
        "passed_all": not any(issue_lists),
    }


chunks = [
    {"chunk_id": "c1", "text": "OK."},
    {"chunk_id": "c2", "text": "Vector indexes accelerate nearest-neighbor search."},
    {"chunk_id": "c3", "text": "vector indexes accelerate nearest-neighbor search."},
    {"chunk_id": "c4", "text": "This chunk stops right in the middle"},
    {"chunk_id": "c5", "text": "test test test test test test ok."},
]
report = audit_chunks(chunks)
for k, v in report.items():
    print(f"{k}: {v}")
```

**Output**
```text
total: 5
too_short: ['c1']
too_long: []
mid_sentence_end: ['c4']
duplicate_ids: ['c3']
low_lexical_diversity: ['c5']
passed_all: False
```

**Takeaway:** Running a cheap deterministic chunk audit in CI catches broken parsers, empty OCR pages, and runaway duplicates before you pay to embed them.
