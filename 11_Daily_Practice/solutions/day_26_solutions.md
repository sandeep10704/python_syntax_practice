# Day 26 Solutions — RAG Document Loading, Cleaning & Metadata Pipelines

> Back to problems: [day_26.md](../day_26.md) · Next: [day_27.md](../day_27.md)  
> **All 10 solutions are 100% pure Python stdlib and verified directly offline.**

---

### Solution 1: PDF Hyphenation & Whitespace Cleanup

```python
import re


def clean_pdf_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")
    # Rejoin words hyphenated across a line break: "architec-\nture" -> "architecture"
    text = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", text)
    paragraphs = re.split(r"\n\s*\n", text.strip())
    cleaned = [re.sub(r"\s+", " ", p).strip() for p in paragraphs if p.strip()]
    return "\n\n".join(cleaned)


raw_pdf = (
    "Retrieval-aug\u00admented   generation improves\n"
    "factual  architec-\n"
    "ture across   large\tcorpora.\n"
    "\n\n"
    "Second  para-\n"
    "graph stays\n"
    "separate.   \n"
)
print(clean_pdf_text(raw_pdf))
```

**Output**
```text
Retrieval-augmented generation improves factual architecture across large corpora.

Second paragraph stays separate.
```

**Takeaway:** Always strip soft hyphens (`\u00ad`) before rejoining line-break hyphens — otherwise embeddings split `"retrieval-augmented"` into broken subword tokens.

---

### Solution 2: Encoding Normalization & Control-Character Scrubbing

```python
import unicodedata

PUNCT_MAP = str.maketrans(
    {
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u200b": "",
    }
)


def normalize_document_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(PUNCT_MAP)
    return "".join(
        ch for ch in text if not (unicodedata.category(ch).startswith("C") and ch not in ("\n", "\t"))
    )


dirty = "“LLM\u00a0evals” — aren\u2019t optional\u200b!\x00\x07\n\tＦｏｏ\u00a0bar\r\n"
print(repr(normalize_document_text(dirty)))
```

**Output**
```text
'"LLM evals" - aren\'t optional!\n\tFoo bar\n'
```

**Takeaway:** NFKC folds full-width glyphs and ligatures (`ﬁ` -> `fi`) so BM25 lexical matching and content hashes stay consistent across PDF engines.

---

### Solution 3: Deterministic Content-Hash & `chunk_id` Generator

```python
import hashlib
import re


def canonical_hash(text: str) -> str:
    canonical = re.sub(r"\s+", " ", text.strip()).lower()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_chunk_id(doc_id: str, text: str, chunk_idx: int, version: int = 1) -> str:
    if chunk_idx < 0:
        raise ValueError("chunk_idx must be >= 0")
    if version < 1:
        raise ValueError("version must be >= 1")
    hash8 = canonical_hash(text)[:8]
    return f"{doc_id}::v{version}::c{chunk_idx:04d}::{hash8}"


id_a = make_chunk_id("runbook-01", "  Reset   API keys\nweekly. ", chunk_idx=3, version=2)
id_b = make_chunk_id("runbook-01", "reset api keys weekly.", chunk_idx=3, version=2)
id_c = make_chunk_id("runbook-01", "Reset API keys daily.", chunk_idx=3, version=2)
print("same_after_ws:", id_a == id_b)
print("diff_on_edit:", id_a != id_c)
print("id_a:", id_a)
print("id_c:", id_c)
```

**Output**
```text
same_after_ws: True
diff_on_edit: True
id_a: runbook-01::v2::c0003::0c770871
id_c: runbook-01::v2::c0003::cc046606
```

**Takeaway:** Never use Python's built-in `hash()` for IDs — it is randomized per process (`PYTHONHASHSEED`). Always use cryptographic SHA-256.

---

### Solution 4: Repeated Running Header & Footer Stripper

```python
from collections import Counter
import math
import re


def _norm_line(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())


def strip_running_headers_footers(pages: list[str], min_ratio: float = 0.6) -> list[str]:
    if not pages:
        return []
    threshold = math.ceil(len(pages) * min_ratio)
    edge_counts: Counter[str] = Counter()
    split_pages: list[list[str]] = []

    for page in pages:
        lines = [ln.strip() for ln in page.splitlines() if ln.strip()]
        split_pages.append(lines)
        if not lines:
            continue
        seen_edges = {_norm_line(lines[0])}
        if len(lines) > 1:
            seen_edges.add(_norm_line(lines[-1]))
        edge_counts.update(seen_edges)

    boilerplate = {tmpl for tmpl, cnt in edge_counts.items() if cnt >= threshold}

    cleaned_pages: list[str] = []
    for lines in split_pages:
        if lines and _norm_line(lines[0]) in boilerplate:
            lines = lines[1:]
        if lines and _norm_line(lines[-1]) in boilerplate:
            lines = lines[:-1]
        cleaned_pages.append("\n".join(lines))
    return cleaned_pages


pages = [
    "Acme Internal Spec\nIntroduction to sharding.\nKeys hash to slots.\nPage 1 of 4",
    "Acme Internal Spec\nRebalancing moves hot keys.\nPage 2 of 4",
    "Acme Internal Spec\nRead replicas serve GETs.\nPage 3 of 4",
    "Appendix\nCLI flags summary.\nPage 4 of 4",
]
for i, p in enumerate(strip_running_headers_footers(pages), start=1):
    print(f"Page {i}: {p!r}".replace("'", ""))
```

**Output**
```text
Page 1: Introduction to sharding.\nKeys hash to slots.
Page 2: Rebalancing moves hot keys.
Page 3: Read replicas serve GETs.
Page 4: Appendix\nCLI flags summary.
```

**Takeaway:** Digit-masking (`\d+` -> `#`) catches `"Page 1 of 4"` / `"Page 2 of 4"` automatically while restricting checks to first/last lines prevents stripping valid repeated headings mid-page.

---

### Solution 5: Exact Content-Hash Deduplication with Provenance Merge

```python
from collections import defaultdict
import hashlib
import re


def _content_hash(text: str) -> str:
    canonical = re.sub(r"\s+", " ", text.strip()).lower()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def deduplicate_documents(docs: list[dict]) -> tuple[list[dict], dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for doc in docs:
        groups[_content_hash(doc["text"])].append(doc)

    kept: list[dict] = []
    for h, group in groups.items():
        ranked = sorted(group, key=lambda d: (-d["trust_score"], d["doc_id"]))
        winner = dict(ranked[0])
        winner["content_hash"] = h[:12]
        winner["sources"] = sorted({d["source"] for d in ranked})
        winner["aliases"] = sorted(d["doc_id"] for d in ranked[1:])
        kept.append(winner)

    kept.sort(key=lambda d: d["doc_id"])
    stats = {
        "input_count": len(docs),
        "kept_count": len(kept),
        "dropped_count": len(docs) - len(kept),
    }
    return kept, stats


docs = [
    {"doc_id": "slack-9", "source": "slack", "trust_score": 0.4, "text": "Rotate  JWT secrets every 90 days."},
    {"doc_id": "git-2", "source": "git", "trust_score": 0.9, "text": "rotate jwt secrets every 90 days."},
    {"doc_id": "wiki-5", "source": "confluence", "trust_score": 0.9, "text": "Rotate JWT secrets every 90 days.\n"},
    {"doc_id": "git-7", "source": "git", "trust_score": 0.8, "text": "Enable TLS 1.3 on all ingress hosts."},
]
kept, stats = deduplicate_documents(docs)
print("kept:", stats["kept_count"], "dropped:", stats["dropped_count"])
for d in kept:
    print(f"{d['doc_id']} | sources={d['sources']} | aliases={d['aliases']}")
```

**Output**
```text
kept: 2 dropped: 2
git-2 | sources=['confluence', 'git', 'slack'] | aliases=['slack-9', 'wiki-5']
git-7 | sources=['git'] | aliases=[]
```

**Takeaway:** Deduplication keeps top-`k` retrieval slots diverse while preserving full provenance so citations and RBAC policies still know every origin source.

---

### Solution 6: Markdown Table Preservation During Prose Cleaning

```python
import re


def _is_table_block(lines: list[str]) -> bool:
    return bool(lines) and all(ln.strip().startswith("|") and ln.strip().endswith("|") for ln in lines)


def _clean_table_block(lines: list[str]) -> str:
    cleaned_rows: list[str] = []
    for ln in lines:
        cells = [cell.strip() for cell in ln.strip().strip("|").split("|")]
        cleaned_rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(cleaned_rows)


def _clean_prose_block(block: str) -> str:
    block = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", block)
    return re.sub(r"\s+", " ", block).strip()


def clean_preserving_tables(md_text: str) -> str:
    text = md_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    blocks = re.split(r"\n\s*\n", text)
    out: list[str] = []
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        if _is_table_block(lines):
            out.append(_clean_table_block(lines))
        else:
            out.append(_clean_prose_block(block))
    return "\n\n".join(out)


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
print(clean_preserving_tables(md_doc))
```

**Output**
```text
Latency targets are documented in the table below.

| Tier | P99 | SLA |
| :--- | ---: | :---: |
| Free | 800ms | 99.0% |
| Pro | 120ms | 99.9% |

Exceeding limits triggers an alert.
```

**Takeaway:** Structural-block classification (`table` vs `prose` vs `code`) before whitespace normalization prevents silent corruption of tabular RAG answers.

---

### Solution 7: Streaming JSONL Document Loader & Quarantine

```python
import json
from typing import Iterable, Iterator


def stream_jsonl_docs(lines: Iterable[str], quarantine: list[dict]) -> Iterator[dict]:
    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            quarantine.append({"line_no": line_no, "reason": "invalid_json", "raw": raw})
            continue

        if not isinstance(obj, dict):
            quarantine.append({"line_no": line_no, "reason": "not_a_dict", "raw": raw})
            continue

        doc_id = obj.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            quarantine.append({"line_no": line_no, "reason": "invalid_doc_id", "raw": raw})
            continue

        text = obj.get("text")
        if not isinstance(text, str) or not text.strip():
            quarantine.append({"line_no": line_no, "reason": "empty_text", "raw": raw})
            continue

        metadata = obj.get("metadata", {})
        if not isinstance(metadata, dict):
            quarantine.append({"line_no": line_no, "reason": "invalid_metadata", "raw": raw})
            continue

        yield {"doc_id": doc_id.strip(), "text": text.strip(), "metadata": dict(metadata)}


jsonl_lines = [
    '{"doc_id": "d1", "text": "  Vector search uses cosine similarity. ", "metadata": {"team": "search"}}',
    "",
    "{bad json",
    '["not", "an", "object"]',
    '{"doc_id": "", "text": "Missing id"}',
    '{"doc_id": "d2", "text": "   "}',
    '{"doc_id": "d3", "text": "BM25 scores lexical overlap.", "metadata": "bad"}',
    '{"doc_id": "d4", "text": "Hybrid retrieval combines both."}',
]
quarantine: list[dict] = []
valid = list(stream_jsonl_docs(jsonl_lines, quarantine))
print("valid_ids:", [d["doc_id"] for d in valid])
print("d1 meta:", valid[0]["metadata"])
print("d4 meta:", valid[1]["metadata"])
print("quarantine:")
for item in quarantine:
    print(f"  line {item['line_no']}: {item['reason']}")
```

**Output**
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

**Takeaway:** A generator + dead-letter quarantine list lets batch ingestion process multi-GB JSONL dumps with `O(1)` memory and auditable failure reports.

---

### Solution 8: Metadata Enrichment Pipeline (Freshness, Tokens & Sensitivity)

```python
import copy
from datetime import date
import math

SENSITIVE_MARKERS = ("ssn", "api_key", "secret")


def enrich_metadata(doc: dict, as_of: str, stale_days: int = 180) -> dict:
    enriched = copy.deepcopy(doc)
    text = enriched.get("text", "")
    path = enriched.get("path", "").lower()
    meta = dict(enriched.get("metadata", {}))

    words = text.split()
    meta["word_count"] = len(words)
    meta["est_tokens"] = math.ceil(len(words) * 1.3)

    if "```" in text:
        meta["content_type"] = "code"
    elif "\n|" in text and "---" in text:
        meta["content_type"] = "table"
    else:
        meta["content_type"] = "prose"

    updated_at = meta.get("updated_at")
    if not updated_at:
        meta["is_stale"] = True
    else:
        days_old = (date.fromisoformat(as_of) - date.fromisoformat(updated_at)).days
        meta["is_stale"] = days_old > stale_days

    lowered = text.lower()
    if "/private/" in path or any(m in lowered for m in SENSITIVE_MARKERS):
        meta["sensitivity"] = "restricted"
    else:
        meta["sensitivity"] = "internal"

    meta["tags"] = sorted({t.strip().lower() for t in meta.get("tags", []) if t.strip()})
    enriched["metadata"] = meta
    return enriched


raw_doc = {
    "doc_id": "sec-11",
    "path": "/docs/private/auth_rotation.md",
    "text": "Rotate API_KEY quarterly.\n```bash\nrotate --env prod\n```",
    "metadata": {
        "updated_at": "2026-01-15",
        "tags": [" Security ", "Auth", "security", ""],
    },
}
out = enrich_metadata(raw_doc, as_of="2026-10-01")
m = out["metadata"]
print("doc_id:", out["doc_id"])
print("word_count:", m["word_count"])
print("est_tokens:", m["est_tokens"])
print("content_type:", m["content_type"])
print("is_stale:", m["is_stale"])
print("sensitivity:", m["sensitivity"])
print("tags:", m["tags"])
print("orig_tags_unchanged:", raw_doc["metadata"]["tags"])
```

**Output**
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

**Takeaway:** Enriching sensitivity and freshness at ingestion time enables cheap pre-filtering at query time — never rely on prompt instructions alone for access control.

---

### Solution 9: Composable Metadata Filter Compiler (`$eq`, `$in`, `$gte`, `$lte`, `$and`, `$or`)

```python
from typing import Callable


def _compile_op(field: str, op: str, target) -> Callable[[dict], bool]:
    if op == "$eq":
        return lambda m: field in m and m[field] == target
    if op == "$in":
        allowed = set(target)
        return lambda m: field in m and m[field] in allowed
    if op == "$gte":
        return lambda m: field in m and m[field] is not None and m[field] >= target
    if op == "$lte":
        return lambda m: field in m and m[field] is not None and m[field] <= target
    raise ValueError(f"Unsupported operator: {op}")


def compile_filter(spec: dict) -> Callable[[dict], bool]:
    if not spec:
        return lambda _m: True

    predicates: list[Callable[[dict], bool]] = []
    for key, val in spec.items():
        if key == "$and":
            subs = [compile_filter(sub) for sub in val]
            predicates.append(lambda m, subs=subs: all(fn(m) for fn in subs))
        elif key == "$or":
            subs = [compile_filter(sub) for sub in val]
            predicates.append(lambda m, subs=subs: any(fn(m) for fn in subs))
        elif key.startswith("$"):
            raise ValueError(f"Unsupported combinator: {key}")
        elif isinstance(val, dict):
            for op, target in val.items():
                predicates.append(_compile_op(key, op, target))
        else:
            predicates.append(lambda m, k=key, v=val: k in m and m[k] == v)

    return lambda m: all(fn(m) for fn in predicates)


def filter_docs(docs: list[dict], spec: dict) -> list[dict]:
    pred = compile_filter(spec)
    return [d for d in docs if pred(d.get("metadata", {}))]


docs = [
    {"doc_id": "a", "metadata": {"team": "ml", "year": 2026, "tier": "public"}},
    {"doc_id": "b", "metadata": {"team": "infra", "year": 2025, "tier": "internal"}},
    {"doc_id": "c", "metadata": {"team": "ml", "year": 2024, "tier": "restricted"}},
    {"doc_id": "d", "metadata": {"team": "search", "year": 2026, "tier": "internal"}},
    {"doc_id": "e", "metadata": {"team": "ml"}},
]
spec = {
    "$and": [
        {"tier": {"$in": ["public", "internal"]}},
        {"$or": [{"team": "ml"}, {"year": {"$gte": 2026}}]},
    ]
}
print("matched:", [d["doc_id"] for d in filter_docs(docs, spec)])
print("empty_filter_all:", [d["doc_id"] for d in filter_docs(docs, {})])
ranged = sorted(
    filter_docs(docs, {"year": {"$gte": 2025, "$lte": 2026}}),
    key=lambda d: (d["metadata"]["year"], d["doc_id"]),
)
print("range_check:", [d["doc_id"] for d in ranged])
```

**Output**
```text
matched: ['a', 'd']
empty_filter_all: ['a', 'b', 'c', 'd', 'e']
range_check: ['b', 'a', 'd']
```

**Takeaway:** Notice the default-argument capture (`k=key, v=val`, `subs=subs`) inside lambdas — without it, Python's late-binding closure bug makes every predicate test the *last* loop variable!

---

### Solution 10: Incremental Ingestion Sync with Change Detection

```python
import hashlib
import re


def make_hash(text: str) -> str:
    canonical = re.sub(r"\s+", " ", text.strip()).lower()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def ingest_batch(incoming: list[dict], manifest: dict[str, str], prune_deleted: bool = True) -> dict:
    incoming_hashes: dict[str, str] = {}
    for doc in incoming:
        doc_id = doc["doc_id"]
        if doc_id in incoming_hashes:
            raise ValueError(f"Duplicate doc_id in incoming batch: {doc_id}")
        incoming_hashes[doc_id] = make_hash(doc["text"])

    inserted: list[str] = []
    updated: list[str] = []
    unchanged: list[str] = []

    for doc_id in sorted(incoming_hashes):
        h = incoming_hashes[doc_id]
        if doc_id not in manifest:
            inserted.append(doc_id)
        elif manifest[doc_id] != h:
            updated.append(doc_id)
        else:
            unchanged.append(doc_id)

    deleted = sorted(set(manifest) - set(incoming_hashes)) if prune_deleted else []
    new_manifest = dict(incoming_hashes) if prune_deleted else {**manifest, **incoming_hashes}
    return {
        "inserted": inserted,
        "updated": updated,
        "unchanged": unchanged,
        "deleted": deleted,
        "to_embed": sorted(inserted + updated),
        "new_manifest": new_manifest,
    }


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
res = ingest_batch(incoming, manifest)
print("inserted:", res["inserted"])
print("updated:", res["updated"])
print("unchanged:", res["unchanged"])
print("deleted:", res["deleted"])
print("to_embed:", res["to_embed"])
print("manifest_keys:", sorted(res["new_manifest"]))
```

**Output**
```text
inserted: ['doc-4']
updated: ['doc-3']
unchanged: ['doc-1']
deleted: ['doc-2']
to_embed: ['doc-3', 'doc-4']
manifest_keys: ['doc-1', 'doc-3', 'doc-4']
```

**Takeaway:** A lightweight `(doc_id -> content_hash)` manifest cuts embedding API spend by 90%+ on routine syncs and prevents zombie chunks from deleted docs.
