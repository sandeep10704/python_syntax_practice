# Day 26 — RAG Document Loading, Cleaning & Metadata Pipelines

> **Focus:** Turning messy raw PDFs, Unicode exports, Markdown tables, and JSONL streams into clean, deduplicated, metadata-rich, incrementally synced records ready for chunking.  
> **Difficulty Split:** 3 Easy · 4 Medium · 3 Advanced (10 problems)  
> **Runtime:** 100% offline · Pure Python stdlib (zero API keys, zero external packages)  
> **Target Time:** 45–60 min active recall (no peeking at hints until you've tried for 3 minutes!)  
> **Related Notes:** [Document Loaders](../06_Generative_AI/document_loaders.md) · [RAG Pipeline](../06_Generative_AI/rag_pipeline.md) · [Regex](../07_Python_Utilities/regex.md) · [JSON & CSV](../07_Python_Utilities/json_and_csv.md)

---

## Easy

### Problem 1: PDF Hyphenation & Whitespace Cleanup

**Problem Statement**  
Extracted PDF text frequently contains soft hyphens (`\u00ad`), hyphenated line breaks (`architec-\nture`), stray single newlines inside wrapped prose, and multiple consecutive spaces/tabs. Write `clean_pdf_text(raw: str) -> str` to repair wrapped words, collapse intra-line whitespace, unwrap single newlines inside paragraphs, and preserve intentional paragraph breaks (`\n\n`).

**Input**
```python
raw_pdf = (
    "Retrieval-aug\u00admented   generation improves\n"
    "factual  architec-\n"
    "ture across   large\tcorpora.\n"
    "\n\n"
    "Second  para-\n"
    "graph stays\n"
    "separate.   \n"
)
```

**Expected Output**
```text
Retrieval-augmented generation improves factual architecture across large corpora.

Second paragraph stays separate.
```

**Constraints**
- Pure Python stdlib (`re` recommended); Python 3.11+ style (compatible with 3.10+).
- Strip leading/trailing whitespace from the final output and from each paragraph.
- Do **not** merge separate paragraphs separated by one or more blank lines.
- Remove invisible soft hyphens (`\u00ad`) before joining hyphenated line breaks.

<details><summary>Hint</summary>

Normalize `\r\n` to `\n`, strip `\u00ad`, rejoin `([A-Za-z])-\n([A-Za-z])` into `\1\2`, split on blank lines (`\n\s*\n`), then collapse all whitespace inside each paragraph with `re.sub(r"\s+", " ", p).strip()`.

</details>

---

### Problem 2: Encoding Normalization & Control-Character Scrubbing

**Problem Statement**  
Documents exported from Word, Notion, and legacy CMS tools mix full-width characters, smart quotes, em-dashes, non-breaking spaces (`\u00a0`), and invisible control characters (`\x00`, `\x07`, `\x0c`). Write `normalize_document_text(text: str) -> str` that applies NFKC normalization, maps common smart punctuation to ASCII equivalents, strips control characters (keeping `\n` and `\t`), and converts `\u00a0` / `\u200b` cleanly.

**Input**
```python
dirty = "“LLM\u00a0evals” — aren\u2019t optional\u200b!\x00\x07\n\tＦｏｏ\u00a0bar\r\n"
```

**Expected Output**
```text
'"LLM evals" - aren\'t optional!\n\tFoo bar\n'
```

**Constraints**
- Pure Python stdlib (`unicodedata` recommended).
- Preserve `\n` and `\t`; normalize `\r\n` and `\r` to `\n`.
- Remove zero-width space `\u200b` and any character with Unicode category starting with `"C"` except `\n` and `\t`.
- Print with `repr(...)` to inspect control chars and whitespace accurately.

<details><summary>Hint</summary>

Convert `\r\n`/`\r` to `\n` first, apply `unicodedata.normalize("NFKC", text)`, translate smart quotes/dashes/non-breaking spaces/zero-width space with `str.translate`, then filter out `unicodedata.category(ch).startswith("C") and ch not in ("\n", "\t")`.

</details>

---

### Problem 3: Deterministic Content-Hash & `chunk_id` Generator

**Problem Statement**  
RAG pipelines need stable, idempotent chunk IDs so re-ingesting an unchanged document updates in place instead of creating duplicate vectors. Write `make_chunk_id(doc_id: str, text: str, chunk_idx: int, version: int = 1) -> str` that canonicalizes whitespace/case before computing SHA-256 and returns:

`f"{doc_id}::v{version}::c{chunk_idx:04d}::{hash8}"`

**Input**
```python
id_a = make_chunk_id("runbook-01", "  Reset   API keys\nweekly. ", chunk_idx=3, version=2)
id_b = make_chunk_id("runbook-01", "reset api keys weekly.", chunk_idx=3, version=2)
id_c = make_chunk_id("runbook-01", "Reset API keys daily.", chunk_idx=3, version=2)
```

**Expected Output**
```text
same_after_ws: True
diff_on_edit: True
id_a: runbook-01::v2::c0003::0c770871
id_c: runbook-01::v2::c0003::cc046606
```

**Constraints**
- Pure Python stdlib (`hashlib`, `re`).
- Canonicalization: strip, collapse any whitespace run to a single space, lowercase, UTF-8 encode.
- Use the first 8 lowercase hex characters of SHA-256.
- Validate `chunk_idx >= 0` and `version >= 1` (raise `ValueError` otherwise).

<details><summary>Hint</summary>

`canonical = re.sub(r"\s+", " ", text.strip()).lower()`, then `hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]`.

</details>

---

## Medium

### Problem 4: Repeated Running Header & Footer Stripper

**Problem Statement**  
Multi-page PDFs repeat headers (e.g., `"Acme Internal Spec"`) and page-numbered footers (e.g., `"Page 1 of 4"`) on almost every page. Leaving them in pollutes embeddings and wastes tokens. Write `strip_running_headers_footers(pages: list[str], min_ratio: float = 0.6) -> list[str]` that detects lines appearing as the **first** or **last** non-empty line on at least `min_ratio` of pages (normalizing digit sequences to `#` when matching) and removes them.

**Input**
```python
pages = [
    "Acme Internal Spec\nIntroduction to sharding.\nKeys hash to slots.\nPage 1 of 4",
    "Acme Internal Spec\nRebalancing moves hot keys.\nPage 2 of 4",
    "Acme Internal Spec\nRead replicas serve GETs.\nPage 3 of 4",
    "Appendix\nCLI flags summary.\nPage 4 of 4",
]
```

**Expected Output**
```text
Page 1: Introduction to sharding.\nKeys hash to slots.
Page 2: Rebalancing moves hot keys.
Page 3: Read replicas serve GETs.
Page 4: Appendix\nCLI flags summary.
```

**Constraints**
- Pure Python stdlib (`collections.Counter`, `re`).
- Do **not** strip repeated body lines that are never the first or last non-empty line.
- Handle pages with fewer than 2 non-empty lines safely (do not crash or double-count the same line).
- Compare normalized templates (`re.sub(r"\d+", "#", line.strip())`) against `min_ratio * len(pages)`.

<details><summary>Hint</summary>

Track `edge_counts = Counter()` across pages: for each page, extract non-empty stripped lines, take `first_norm` and (if `len(lines) > 1`) `last_norm`, and increment each unique edge template once per page. Strip matching first/last lines in a second pass.

</details>

---

### Problem 5: Exact Content-Hash Deduplication with Provenance Merge

**Problem Statement**  
When ingesting docs from Confluence, Git, and Slack exports, identical runbooks appear under multiple URLs. Write `deduplicate_documents(docs: list[dict]) -> tuple[list[dict], dict]` that deduplicates by canonical SHA-256 hash of `text`. When duplicates collide, keep the record with the highest `trust_score` (tie-break: lexicographically smallest `doc_id`) and merge all `source` values into a sorted `sources` list and duplicate `doc_id`s into `aliases`.

**Input**
```python
docs = [
    {"doc_id": "slack-9", "source": "slack", "trust_score": 0.4, "text": "Rotate  JWT secrets every 90 days."},
    {"doc_id": "git-2", "source": "git", "trust_score": 0.9, "text": "rotate jwt secrets every 90 days."},
    {"doc_id": "wiki-5", "source": "confluence", "trust_score": 0.9, "text": "Rotate JWT secrets every 90 days.\n"},
    {"doc_id": "git-7", "source": "git", "trust_score": 0.8, "text": "Enable TLS 1.3 on all ingress hosts."},
]
```

**Expected Output**
```text
kept: 2 dropped: 2
git-2 | sources=['confluence', 'git', 'slack'] | aliases=['slack-9', 'wiki-5']
git-7 | sources=['git'] | aliases=[]
```

**Constraints**
- Pure Python stdlib (`hashlib`, `re`).
- Do not mutate the input `docs` dicts.
- Preserve deterministic output order sorted by kept `doc_id`.
- Return `(kept_docs, {"input_count": ..., "kept_count": ..., "dropped_count": ...})`.

<details><summary>Hint</summary>

Group records by canonical SHA-256 hash. Inside each group, sort by `(-d["trust_score"], d["doc_id"])` so index `0` is the winner. Build a shallow copy with `sources = sorted({d["source"] for d in group})` and `aliases = sorted(d["doc_id"] for d in group[1:])`.

</details>

---

### Problem 6: Markdown Table Preservation During Prose Cleaning

**Problem Statement**  
Blindly collapsing whitespace destroys Markdown pipe tables that RAG models rely on for pricing/SLA lookups. Write `clean_preserving_tables(md_text: str) -> str` that cleans prose blocks (de-hyphenating line breaks and unwrapping single newlines) while keeping contiguous Markdown table blocks (`|`-delimited rows) intact line-by-line with single-space normalized cells.

**Input**
```python
md_doc = (
    "Latency targets are docu-\n"
    "mented in the   table below.\n"
    "\n"
    "|  Tier  |   P99   |  SLA   |\n"
    "| :---   |  ---:   |  :---: |\n"
    "| Free   |  800ms  |  99.0% |\n"
    "| Pro    |  120ms  |  99.9% |\n"
    "\n"
    "Exceeding  limits triggers\n"
    "an alert.\n"
)
```

**Expected Output**
```text
Latency targets are documented in the table below.

| Tier | P99 | SLA |
| :--- | ---: | :---: |
| Free | 800ms | 99.0% |
| Pro | 120ms | 99.9% |

Exceeding limits triggers an alert.
```

**Constraints**
- Pure Python stdlib (`re`).
- Split the document on blank lines (`\n\s*\n`).
- Treat a block as a table when every non-empty line starts with `|` and ends with `|`.
- Normalize each table cell with `cell.strip()` joined by `" | "`, keeping outer pipes `| ... |`.

<details><summary>Hint</summary>

Write two tiny helpers: `_clean_table_block(lines)` that splits each line on `|` (stripping the leading/trailing empty segments) and rejoins trimmed cells, and `_clean_prose_block(text)` reusing your Day 26 Problem 1 cleanup.

</details>

---

### Problem 7: Streaming JSONL Document Loader & Quarantine

**Problem Statement**  
Production ingestion jobs must stream large JSONL files line-by-line and isolate bad records in a dead-letter/quarantine list rather than crashing halfway through a million-row dump. Write `stream_jsonl_docs(lines: Iterable[str], quarantine: list[dict])` as a **generator** yielding clean normalized dicts (`{"doc_id": str, "text": str, "metadata": dict}`) while appending malformed JSON, non-object rows, missing/empty `doc_id` or `text`, or non-dict `metadata` to `quarantine` with `{"line_no": int, "reason": str, "raw": str}`.

**Input**
```python
jsonl_lines = [
    '{"doc_id": "d1", "text": "  Vector search uses cosine similarity. ", "metadata": {"team": "search"}}',
    '',
    '{bad json',
    '["not", "an", "object"]',
    '{"doc_id": "", "text": "Missing id"}',
    '{"doc_id": "d2", "text": "   "}',
    '{"doc_id": "d3", "text": "BM25 scores lexical overlap.", "metadata": "bad"}',
    '{"doc_id": "d4", "text": "Hybrid retrieval combines both."}',
]
```

**Expected Output**
```text
valid_ids: ['d1', 'd4']
d1 meta: {'team': 'search'}
d4 meta: {}
quarantine:
  line 3: invalid_json
  line 4: not_a_dict
  line 5: invalid_doc_id
  line 6: empty_text
  line 7: invalid_metadata
```

**Constraints**
- Pure Python stdlib (`json`, `typing.Iterable`, `typing.Iterator`).
- Must be a true generator (`yield`), skipping blank/whitespace-only lines without quarantining them.
- Default missing `metadata` to `{}`.
- Strip `doc_id` and `text`; reject if either becomes empty or is not a `str`.

<details><summary>Hint</summary>

Iterate with `enumerate(lines, start=1)`. Skip `if not raw.strip(): continue`. Wrap `json.loads(raw)` in `try/except json.JSONDecodeError`, then validate type and non-emptiness in order, appending to `quarantine` and using `continue` on any failure before yielding.

</details>

---

## Advanced

### Problem 8: Metadata Enrichment Pipeline (Freshness, Tokens & Sensitivity)

**Problem Statement**  
Before indexing, enrich raw document records with derived fields used for RBAC filtering, token budgeting, and stale-doc warnings. Write `enrich_metadata(doc: dict, as_of: str, stale_days: int = 180) -> dict` returning a **new** record whose `metadata` adds:
- `word_count`: whitespace-delimited word count
- `est_tokens`: `math.ceil(word_count * 1.3)`
- `content_type`: `"code"` if `"```"` in text, `"table"` if `"\n|"` in text and `"---"` in text, else `"prose"`
- `is_stale`: `True` if `(as_of - updated_at).days > stale_days`, else `False` (missing `updated_at` -> `True`)
- `sensitivity`: `"restricted"` if `text` contains `"SSN"` / `"API_KEY"` / `"SECRET"` (case-insensitive) or source path includes `/private/`, else `"internal"`
- `tags`: sorted, unique, lowercased, stripped tags

**Input**
```python
raw_doc = {
    "doc_id": "sec-11",
    "path": "/docs/private/auth_rotation.md",
    "text": "Rotate API_KEY quarterly.\n```bash\nrotate --env prod\n```",
    "metadata": {
        "updated_at": "2026-01-15",
        "tags": [" Security ", "Auth", "security", ""],
    },
}
as_of = "2026-10-01"
```

**Expected Output**
```text
doc_id: sec-11
word_count: 8
est_tokens: 11
content_type: code
is_stale: True
sensitivity: restricted
tags: ['auth', 'security']
orig_tags_unchanged: [' Security ', 'Auth', 'security', '']
```

**Constraints**
- Pure Python stdlib (`datetime.date`, `math`, `copy`).
- Do **not** mutate `doc` or `doc["metadata"]` or `doc["metadata"]["tags"]`.
- Parse ISO dates using `date.fromisoformat`.

<details><summary>Hint</summary>

Check `"```" in text` before checking for Markdown tables. Copy existing metadata via `dict(doc.get("metadata", {}))`, compute `days_old = (date.fromisoformat(as_of) - date.fromisoformat(updated)).days`, and normalize tags with a set comprehension filtering `if t.strip()`.

</details>

---

### Problem 9: Composable Metadata Filter Compiler (`$eq`, `$in`, `$gte`, `$lte`, `$and`, `$or`)

**Problem Statement**  
Vector databases compile declarative metadata filter dicts into fast predicates executed against chunk metadata. Write `compile_filter(spec: dict)` returning a predicate `Callable[[dict], bool]` that supports:
- Direct equality shorthand: `{"team": "ml"}`
- Operators inside a field dict: `$eq`, `$in`, `$gte`, `$lte`
- Logical combinators: `$and` (list of sub-specs), `$or` (list of sub-specs)
- Safe missing-key behavior (missing keys evaluate to `False`, never `KeyError`/`TypeError`).

Then implement `filter_docs(docs: list[dict], spec: dict) -> list[dict]` returning matching `doc_id`s in original order.

**Input**
```python
docs = [
    {"doc_id": "a", "metadata": {"team": "ml", "year": 2026, "tier": "public"}},
    {"doc_id": "b", "metadata": {"team": "infra", "year": 2025, "tier": "internal"}},
    {"doc_id": "c", "metadata": {"team": "ml", "year": 2024, "tier": "restricted"}},
    {"doc_id": "d", "metadata": {"team": "search", "year": 2026, "tier": "internal"}},
    {"doc_id": "e", "metadata": {"team": "ml"}},  # missing year & tier
]
spec = {
    "$and": [
        {"tier": {"$in": ["public", "internal"]}},
        {"$or": [{"team": "ml"}, {"year": {"$gte": 2026}}]},
    ]
}
```

**Expected Output**
```text
matched: ['a', 'd']
empty_filter_all: ['a', 'b', 'c', 'd', 'e']
range_check: ['b', 'a', 'd']
```
*(where `range_check` filters `{"year": {"$gte": 2025, "$lte": 2026}}` sorted by `(year, doc_id)`.)*

**Constraints**
- Pure Python stdlib.
- An empty filter `{}` matches every document.
- Raise `ValueError` for unknown operators (e.g., `{"$regex": ".*"}`).
- Guard `$gte`/`$lte` when field value is `None` or missing.

<details><summary>Hint</summary>

Recursively compile `spec` into closures: if key is `"$and"`/`"$or"`, compile every child spec and combine with `all(...)`/`any(...)`. For field specs, if the condition is a `dict`, iterate each `(op, target)` pair and verify all pass; otherwise test equality `meta.get(field) == cond`.

</details>

---

### Problem 10: Incremental Ingestion Sync with Change Detection

**Problem Statement**  
Re-embedding your entire corpus on every CI run wastes compute and money. Write `ingest_batch(incoming: list[dict], manifest: dict[str, str], prune_deleted: bool = True) -> dict` comparing canonical SHA-256 hashes of `incoming` documents against an existing `manifest` (`doc_id -> content_hash`). Classify every document as:
- `inserted`: new `doc_id` not in `manifest`
- `updated`: existing `doc_id` whose canonical hash changed
- `unchanged`: existing `doc_id` with identical canonical hash
- `deleted`: `doc_id` in `manifest` missing from `incoming` (only when `prune_deleted=True`)

Return a summary dict with sorted ID lists for each action, `to_embed` (`inserted + updated`), and `new_manifest`.

**Input**
```python
manifest = {
    "doc-1": make_hash("Auth uses OIDC."),
    "doc-2": make_hash("Legacy SOAP endpoint."),
    "doc-3": make_hash("Cache TTL is 60s."),
}
incoming = [
    {"doc_id": "doc-1", "text": "  auth uses   OIDC.\n"},
    {"doc_id": "doc-3", "text": "Cache TTL is 120s."},
    {"doc_id": "doc-4", "text": "New rate-limit policy."},
]
```

**Expected Output**
```text
inserted: ['doc-4']
updated: ['doc-3']
unchanged: ['doc-1']
deleted: ['doc-2']
to_embed: ['doc-3', 'doc-4']
manifest_keys: ['doc-1', 'doc-3', 'doc-4']
```

**Constraints**
- Pure Python stdlib (`hashlib`, `re`).
- Do **not** mutate the input `manifest`.
- Raise `ValueError` if `incoming` contains duplicate `doc_id`s.
- Keep `deleted` as `[]` and preserve deleted keys in `new_manifest` when `prune_deleted=False`.

<details><summary>Hint</summary>

First validate uniqueness of `doc_id` in `incoming`, compute `{d["doc_id"]: make_hash(d["text"]) for d in incoming}`, then classify each `doc_id` into `inserted`, `updated`, or `unchanged`. Compute `deleted = sorted(set(manifest) - set(incoming_hashes))` if `prune_deleted` else `[]`.

</details>

---

[Check Solutions](./solutions/day_26_solutions.md) | Day 27 → ([day_27.md](./day_27.md))
