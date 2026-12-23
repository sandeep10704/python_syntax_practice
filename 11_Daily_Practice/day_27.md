# Day 27 — Text Splitting & Chunking Algorithms

> **Focus:** Designing retrieval-friendly chunkers — fixed windows, sentence/token packers, recursive separators, Markdown hierarchy breadcrumbs, code-aware boundaries, parent-child mapping, semantic cosine drops, and overlap stitching.  
> **Difficulty Split:** 3 Easy · 4 Medium · 3 Advanced (10 problems)  
> **Runtime:** 100% offline · Pure Python stdlib (Problem 8 uses `numpy` — zero API keys/downloads)  
> **Target Time:** 50–65 min active recall  
> **Related Notes:** [Text Splitters](../06_Generative_AI/text_splitters.md) · [Embeddings](../06_Generative_AI/embeddings.md) · [Retrievers](../06_Generative_AI/retrievers.md)

---

## Easy

### Problem 1: Fixed-Window Character Splitter with Offset Tracking

**Problem Statement**  
Implement `fixed_window_split(text: str, chunk_size: int, chunk_overlap: int = 0) -> list[dict]` returning overlapping character windows with exact `[start_char, end_char)` spans so downstream citations can highlight the exact substring in the source document.

**Input**
```python
text = "ABCDEFGHIJKL"
chunks = fixed_window_split(text, chunk_size=5, chunk_overlap=2)
```

**Expected Output**
```text
(0, 5): 'ABCDE'
(3, 8): 'DEFGH'
(6, 11): 'GHIJK'
(9, 12): 'JKL'
```

**Constraints**
- Pure Python stdlib; Python 3.11+ style (compatible with 3.10+).
- Raise `ValueError` if `chunk_size <= 0` or not `0 <= chunk_overlap < chunk_size`.
- Return `[]` for empty `text`.
- Stop advancing once `end == len(text)` (avoid tiny redundant trailing slices that are already fully covered by the previous chunk!).

<details><summary>Hint</summary>

Step size is `step = chunk_size - chunk_overlap`. Advance `start += step`, set `end = min(start + chunk_size, len(text))`, append the chunk, and `break` immediately if `end == len(text)`.

</details>

---

### Problem 2: Abbreviation-Safe Sentence-Boundary Packer

**Problem Statement**  
Splitting naively on `"."` shreds `"Dr. Smith"`, `"e.g. caching"`, and `"v2.1"`. Write `pack_sentences(text: str, max_chars: int) -> list[str]` that splits on sentence endings (`.`, `!`, `?` followed by whitespace) while skipping common abbreviations (`Dr.`, `Mr.`, `Ms.`, `e.g.`, `i.e.`) and decimal versions (`v2.1`), then greedily packs sentences separated by a single space without exceeding `max_chars` (unless a single sentence exceeds `max_chars`, in which case keep it intact as its own chunk).

**Input**
```python
text = (
    "Dr. Patel approved v2.1 yesterday. "
    "Use caching, e.g. Redis, for hot reads. "
    "Latency fell sharply! "
    "Monitor p99 daily."
)
chunks = pack_sentences(text, max_chars=75)
```

**Expected Output**
```text
0: Dr. Patel approved v2.1 yesterday. Use caching, e.g. Redis, for hot reads.
1: Latency fell sharply! Monitor p99 daily.
```

**Constraints**
- Pure Python stdlib (`re`).
- Check abbreviations case-insensitively before accepting a sentence boundary.
- Do not break inside `"v2.1"` because `"."` is not followed by whitespace.

<details><summary>Hint</summary>

Split tentatively with `re.split(r"(?<=[.!?])\s+", text.strip())`, then merge adjacent fragments whenever the previous fragment ends with an abbreviation token in `{"dr.", "mr.", "ms.", "e.g.", "i.e."}`. Finally greedily pack merged sentences with `" "`.

</details>

---

### Problem 3: Token-Budget Chunker with Overlap

**Problem Statement**  
Embedding models enforce hard **token** caps (e.g., 512 tokens), not character caps. Write `token_budget_split(text: str, max_tokens: int, token_overlap: int = 0) -> list[dict]` using a deterministic regex tokenizer (`re.findall(r"\w+|[^\w\s]", text)`) that emits dicts with `text`, `token_count`, and `token_span` `(start_tok, end_tok)`.

**Input**
```python
sample = "RAG grounds LLM answers, cutting hallucinations sharply!"
chunks = token_budget_split(sample, max_tokens=5, token_overlap=2)
```

**Expected Output**
```text
(0, 5) [5]: RAG grounds LLM answers ,
(3, 8) [5]: answers , cutting hallucinations sharply
(6, 9) [3]: hallucinations sharply !
```

**Constraints**
- Pure Python stdlib (`re`).
- Raise `ValueError` if `max_tokens <= 0` or not `0 <= token_overlap < max_tokens`.
- Join window tokens with `" "` for deterministic inspection.
- Stop when `end == len(tokens)`.

<details><summary>Hint</summary>

Identical sliding-window mechanics to Problem 1, applied to the `tokens` list instead of characters.

</details>

---

## Medium

### Problem 4: Recursive Separator Splitter from Scratch

**Problem Statement**  
Re-implement the core algorithm of LangChain's `RecursiveCharacterTextSplitter`: `recursive_split(text: str, chunk_size: int, chunk_overlap: int = 0, separators: list[str] | None = None) -> list[str]`. Default separators are `["\n\n", "\n", ". ", " ", ""]`. Recursively split using the coarsest separator that keeps pieces `<= chunk_size`, fall back to finer separators only for oversized pieces, and merge adjacent small pieces with up to `chunk_overlap` characters of tail overlap.

**Input**
```python
doc = (
    "Paragraph one introduces indexing.\n\n"
    "Paragraph two is longer. It explains HNSW graphs. It also explains recall.\n\n"
    "Supercalifragilisticexpialidocious"
)
chunks = recursive_split(doc, chunk_size=40, chunk_overlap=0)
```

**Expected Output**
```text
0 (34): 'Paragraph one introduces indexing.'
1 (24): 'Paragraph two is longer.'
2 (24): 'It explains HNSW graphs.'
3 (24): 'It also explains recall.'
4 (34): 'Supercalifragilisticexpialidocious'
```

**Constraints**
- Pure Python stdlib.
- Preserve natural order of text without losing characters (whitespace trimming on chunk edges is allowed).
- Never exceed `chunk_size` when splitting with the final `""` character fallback.

<details><summary>Hint</summary>

Pick the first separator present in `text`. Split `text` on it (stripping empties). Any piece `<= chunk_size` goes to a `good` buffer; oversized pieces flush `good` via `_merge_pieces(...)` and recurse on `remaining_seps`.

</details>

---

### Problem 5: Markdown Header-Hierarchy Splitter with Breadcrumbs

**Problem Statement**  
Splitting Markdown strictly by character count strips section context (`"Retries"` loses `"# Deployment Guide > ## API Client"`). Write `split_markdown_by_headers(md_text: str) -> list[dict]` that tracks an active `#` / `##` / `###` header stack (clearing deeper levels whenever a header of level `L` appears), ignores `#` comments inside fenced code blocks (```` ``` ````), and emits non-empty sections with `header_path` (list of titles), `breadcrumb` (`" > ".join(header_path)`), and `content`.

**Input**
````python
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
````

**Expected Output**
```text
[API Guide] -> Intro text.
[API Guide > Auth] -> Use bearer tokens. | lines=5
[API Guide > Auth > Scopes] -> Read and write.
[API Guide > Limits] -> 100 req/s.
```

**Constraints**
- Pure Python stdlib (`re`).
- Toggle an `in_code` flag when encountering lines starting with ```` ``` ````.
- Reset stack to `stack[:level - 1] + [title]` (pad with `""` only if levels skip, or truncate safely).
- Drop sections with empty/whitespace-only content.

<details><summary>Hint</summary>

Buffer lines under the current header stack. Whenever you see a header line (`^(#{1,3})\s+(.*)$`) *outside* a code fence, flush the current buffer if non-empty, then update the header stack dict `{level: title}` deleting all keys `> level`.

</details>

---

### Problem 6: Python Code-Aware Splitter (Decorator-Safe)

**Problem Statement**  
Generic text splitters slice right through function bodies. Write `split_python_code(source: str, max_chars: int = 200) -> list[dict]` that splits Python source code at **top-level** `def`, `async def`, and `class` boundaries (column 0), keeping preceding `@decorator` lines attached to the function/class they decorate and emitting any module preamble (imports/constants) as `symbol_kind="module"`.

**Input**
```python
code = '''import math

@lru_cache(maxsize=None)
def norm(vec):
    return math.sqrt(sum(x * x for x in vec))

async def fetch_doc(doc_id):
    return {"id": doc_id}

class Retriever:
    def score(self, q, d):
        return 1.0
'''
```

**Expected Output**
```text
module | <preamble> | lines=1
function | norm | lines=3
async_function | fetch_doc | lines=2
class | Retriever | lines=3
```

**Constraints**
- Pure Python stdlib (`re`).
- Keep `@decorator` lines immediately above a top-level `def`/`async def`/`class` attached to that symbol (not stranded in the previous chunk).
- Do not split on indented methods like `    def score(...)`.
- For each chunk emit `symbol_kind`, `symbol_name`, `content`, and `line_count` (trailing blank lines stripped).

<details><summary>Hint</summary>

Walk lines tracking a `pending_decorators` list for column-0 `@...` lines. When hitting column-0 `^(async\s+def|def|class)\s+(\w+)`, flush everything before the decorators, then start a new block seeded with `pending_decorators + [line]`.

</details>

---

### Problem 7: Parent-Child Chunk Mapper & Expansion

**Problem Statement**  
Small chunks embed sharply for retrieval, while larger parent windows give the LLM enough surrounding context to answer accurately. Write:
1. `build_parent_child_index(docs: list[dict], parent_size: int, child_size: int) -> tuple[dict[str, dict], list[dict]]` — returns `(parents_by_id, children)` where each child links via `parent_id` and inherits `doc_id`.
2. `expand_to_parents(child_ids: list[str], children: list[dict], parents_by_id: dict[str, dict]) -> list[dict]` — maps ranked retrieved child IDs back to unique parent chunks **preserving first-seen rank order**.

**Input**
```python
docs = [{"doc_id": "d1", "text": "0123456789abcdefghij"}]
parents, children = build_parent_child_index(docs, parent_size=10, child_size=4)
retrieved_child_ids = ["d1::p0::c2", "d1::p1::c0", "d1::p0::c0"]
expanded = expand_to_parents(retrieved_child_ids, children, parents)
```

**Expected Output**
```text
num_parents: 2
num_children: 6
expanded_ids: ['d1::p0', 'd1::p1']
expanded_texts: ['0123456789', 'abcdefghij']
```

**Constraints**
- Pure Python stdlib.
- Use non-overlapping windows inside each level (`parent_size` slices doc; `child_size` slices each parent).
- Parent ID format: `f"{doc_id}::p{p_idx}"`; child ID format: `f"{parent_id}::c{c_idx}"`.
- Ignore unknown child IDs cleanly or raise `KeyError` (document choice; solutions ignore unknown gracefully).

<details><summary>Hint</summary>

Slice each doc into chunks of `parent_size`. For each parent, slice its text into chunks of `child_size`. In `expand_to_parents`, track `seen: set[str]` so duplicate hits under the same parent only emit that parent once.

</details>

---

## Advanced

### Problem 8: Semantic-Breakpoint Splitter Using NumPy Cosine Drops

**Problem Statement**  
Semantic chunking groups consecutive sentences while their embedding vectors stay aligned, splitting where topic similarity drops sharply. Write `semantic_split(sentences: list[str], embeddings: np.ndarray, percentile: float = 25.0, min_sentences: int = 1) -> list[dict]` that computes adjacent cosine similarities in vectorized NumPy, sets `cutoff = np.percentile(sims, percentile)`, splits at every index `i` where `sims[i] <= cutoff` (respecting `min_sentences` per chunk), and returns chunks with `sentences` and `text`.

**Input**
```python
import numpy as np

sentences = [
    "HNSW builds a navigable graph.",
    "Graph traversal gives sub-ms search.",
    "OAuth tokens expire every hour.",
    "Refresh tokens rotate securely.",
    "Backups run nightly at 02:00 UTC.",
]
embeddings = np.array([
    [1.00, 0.05, 0.00],
    [0.98, 0.12, 0.00],
    [0.05, 0.99, 0.04],
    [0.08, 0.97, 0.10],
    [0.00, 0.05, 1.00],
], dtype=float)
chunks = semantic_split(sentences, embeddings, percentile=40.0, min_sentences=1)
```

**Expected Output**
```text
adj_sims: [0.9974, 0.1713, 0.9976, 0.1516]
cutoff: 0.3365
chunk 0 (2): HNSW builds a navigable graph. Graph traversal gives sub-ms search.
chunk 1 (2): OAuth tokens expire every hour. Refresh tokens rotate securely.
chunk 2 (1): Backups run nightly at 02:00 UTC.
```

**Constraints**
- **Requires:** `numpy` (100% offline, deterministic fixture).
- Guard zero-norm vectors with `np.maximum(norms, 1e-12)`.
- Compute adjacent cosine similarities vectorized via `(normed[:-1] * normed[1:]).sum(axis=1)` — no Python loop over sentences for dot products!
- If `len(sentences) <= 1`, return a single chunk.

<details><summary>Hint</summary>

Normalize rows: `normed = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)`. Adjacent similarities are `(normed[:-1] * normed[1:]).sum(axis=1)`. Walk `i` from `0` to `len(sims) - 1`; flush the current chunk when `sims[i] <= cutoff and len(current) >= min_sentences`.

</details>

---

### Problem 9: Overlapping Chunk Span Reconciler

**Problem Statement**  
When adjacent overlapping chunks from the same document are both retrieved, sending them verbatim repeats boundary sentences and wastes prompt tokens. Write `stitch_overlapping_chunks(chunks: list[dict]) -> list[dict]` that groups chunks by `doc_id`, sorts by `(start_char, end_char)`, and merges overlapping or contiguous spans (`next.start_char <= cur.end_char`) by appending only the non-overlapping suffix `chunk["text"][cur_end - chunk["start_char"]:]`.

**Input**
```python
retrieved = [
    {"doc_id": "d1", "start_char": 6, "end_char": 14, "text": "GHJKLMNO"},
    {"doc_id": "d2", "start_char": 0, "end_char": 4, "text": "WXYZ"},
    {"doc_id": "d1", "start_char": 0, "end_char": 9, "text": "ABCDEFGHJ"},
    {"doc_id": "d1", "start_char": 20, "end_char": 25, "text": "12345"},
]
stitched = stitch_overlapping_chunks(retrieved)
```

**Expected Output**
```text
d1 [0:14] merged=2: ABCDEFGHJKLMNO
d1 [20:25] merged=1: 12345
d2 [0:4] merged=1: WXYZ
```

**Constraints**
- Pure Python stdlib (`collections.defaultdict`).
- Handle completely contained chunks (`next.end_char <= cur.end_char`) without shortening `cur`.
- Sort final output by `(doc_id, start_char)`.
- Track `merged_count` for each stitched span.

<details><summary>Hint</summary>

For each `doc_id`, sort spans by `(c["start_char"], c["end_char"])`. If `c["start_char"] <= cur["end_char"]`: only append `c["text"][cur["end_char"] - c["start_char"]:]` when `c["end_char"] > cur["end_char"]`, update `cur["end_char"]`, and increment `cur["merged_count"]`.

</details>

---

### Problem 10: Chunk Quality Auditor

**Problem Statement**  
Before pushing a new chunking config to production, run automated diagnostics. Write `audit_chunks(chunks: list[dict], min_chars: int = 20, max_chars: int = 120) -> dict` returning counts and offending `chunk_id` lists for:
- `too_short`: `len(text) < min_chars`
- `too_long`: `len(text) > max_chars`
- `mid_sentence_end`: stripped text doesn't end with `.`, `!`, `?`, or `` ` ``
- `duplicate_ids`: `chunk_id`s whose canonical text matches an earlier chunk
- `low_lexical_diversity`: chunks with `>= 4` words where `unique_words / total_words < 0.5`

**Input**
```python
chunks = [
    {"chunk_id": "c1", "text": "OK."},
    {"chunk_id": "c2", "text": "Vector indexes accelerate nearest-neighbor search."},
    {"chunk_id": "c3", "text": "vector indexes accelerate nearest-neighbor search."},
    {"chunk_id": "c4", "text": "This chunk stops right in the middle"},
    {"chunk_id": "c5", "text": "test test test test test test ok."},
]
```

**Expected Output**
```text
total: 5
too_short: ['c1']
too_long: []
mid_sentence_end: ['c4']
duplicate_ids: ['c3']
low_lexical_diversity: ['c5']
passed_all: False
```

**Constraints**
- Pure Python stdlib (`hashlib`, `re`).
- Canonical text for duplicate detection: strip, collapse whitespace, lowercase.
- Tokenize words for lexical diversity via `re.findall(r"[a-z0-9']+", text.lower())`.
- `passed_all` is `True` iff all 5 issue lists are empty.

<details><summary>Hint</summary>

Loop once over `chunks`, updating a `seen_hashes: set[str]` for duplicates and appending `chunk_id` to each triggered issue list. Compute `passed_all = not any(report[k] for k in issue_keys)`.

</details>

---

← [Day 26](./day_26.md) | [Check Solutions](./solutions/day_27_solutions.md) | [Day 28](./day_28.md) →
