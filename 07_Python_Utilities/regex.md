# `re` — Regular Expressions & Text Processing

## 1. Brief Topic Introduction

Python's `re` module is essential for parsing unstructured logs, extracting structured fields, scrubbing PII, and cleaning Markdown/HTML chunks before feeding text into RAG embeddings or LLM prompts. Always use **raw strings (`r"..."`)** so backslashes reach the regex engine untouched.

> **Python 3.11+ Compatibility Note:** Python 3.11 added atomic grouping `(?>...)` and possessive quantifiers (`*+`, `++`, `?+`) to `re`, helping prevent catastrophic backtracking (ReDoS).

---

## 2. Important Syntax (Metacharacters & Flags)

### 2.1 Core Metacharacters & Groups

| Token | Meaning | Example |
| --- | --- | --- |
| `.` | Any char except `\n` (unless `re.S`) | `a.c` matches `"abc"`, `"a-c"` |
| `\d`, `\w`, `\s` | Digit, word char (`[a-zA-Z0-9_]`), whitespace | Uppercase `\D`, `\W`, `\S` = negated |
| `^`, `$` | Start / end of string (or line with `re.M`) | `^ERROR` |
| `\b` | Word boundary | `\bcat\b` skips `"scatter"` |
| `*`, `+`, `?`, `{m,n}` | Greedy quantifiers (match as much as possible) | `.*` |
| `*?`, `+?`, `??`, `{m,n}?` | **Lazy** quantifiers (match as little as possible) | `".*?"` |
| `(expr)` | Capturing group | `(\d{4})-(\d{2})` |
| `(?:expr)` | **Non-capturing** group (faster, cleaner `findall`) | `(?:http\|https)://` |
| `(?P<name>expr)` | **Named** capturing group | `(?P<ip>\d+\.\d+\.\d+\.\d+)` |
| `(?=expr)` / `(?!expr)` | Positive / negative **lookahead** (zero-width) | `\w+(?=:)` |
| `(?<=expr)` / `(?<!expr)` | Positive / negative **lookbehind** (fixed-width!) | `(?<=\$)\d+` |
| `\|` | Alternation | `error\|warn\|fatal` |

### 2.2 Common Flags

| Short | Long | Effect |
| --- | --- | --- |
| `re.I` | `re.IGNORECASE` | Case-insensitive matching |
| `re.M` | `re.MULTILINE` | `^` and `$` match start/end of every line |
| `re.S` | `re.DOTALL` | `.` also matches `\n` (crucial for fenced code blocks) |
| `re.X` | `re.VERBOSE` | Ignore whitespace and `# comments` for readable patterns |

---

## 3. Commonly Used Methods & Functions

| Function | Returns | Behavior |
| --- | --- | --- |
| `re.search(pat, s)` | `Match \| None` | Scans **anywhere** in `s` for first match |
| `re.match(pat, s)` | `Match \| None` | Anchored at **start** of `s` only |
| `re.fullmatch(pat, s)` | `Match \| None` | Entire string `s` must match (best for validation!) |
| `re.findall(pat, s)` | `list[str \| tuple]` | All non-overlapping matches (returns tuples if groups exist!) |
| `re.finditer(pat, s)` | `Iterator[Match]` | Lazy iterator of `Match` objects (positions, named groups) |
| `re.sub(pat, repl, s, count=0)` | `str` | Replace matches (`repl` may be a string or callable `fn(match)`) |
| `re.subn(pat, repl, s, count=0)` | `tuple[str, int]` | Like `sub`, also returns replacement count (great for audits) |
| `re.split(pat, s, maxsplit=0)` | `list[str]` | Split on regex delimiter |
| `re.compile(pat, flags=0)` | `Pattern` | Pre-compile pattern reused in hot loops |

---

## 4. Syntax Examples with Expected Outputs

### 4.1 `search` vs `match` vs `fullmatch`

```python
import re

s = "ID: 429-OK"
print(bool(re.match(r"\d+", s)))
print(re.search(r"\d+", s).group())
print(bool(re.fullmatch(r"\d+", "429")))
print(bool(re.fullmatch(r"\d+", s)))
```

**Expected Output:**
```text
False
429
True
False
```

### 4.2 Named Groups, Non-Capturing Groups & `findall` Gotcha

```python
import re

line = "2026-01-15 [ERROR] latency=420ms host=api-1"
pat = re.compile(r"(?P<date>\d{4}-\d{2}-\d{2}) \[(?P<level>\w+)\] latency=(?P<ms>\d+)ms")
m = pat.search(line)
print(m.groupdict())

# Non-capturing (?:...) keeps findall returning full strings instead of tuples
text = "visit https://a.com or http://b.org"
print(re.findall(r"(?:https?)://\S+", text))
print(re.findall(r"(https?)://\S+", text))
```

**Expected Output:**
```text
{'date': '2026-01-15', 'level': 'ERROR', 'ms': '420'}
['https://a.com', 'http://b.org']
['https', 'http']
```

### 4.3 Lookaheads, Lookbehinds & Greedy vs Lazy

```python
import re

html = "<b>first</b> and <b>second</b>"
print(re.findall(r"<b>.*</b>", html))    # greedy
print(re.findall(r"<b>.*?</b>", html))   # lazy

prices = "itemA=$10 itemB=€20 itemC=$35"
print(re.findall(r"(?<=\$)\d+", prices))
print(re.findall(r"\b\w+(?==\$)", prices))
```

**Expected Output:**
```text
['<b>first</b> and <b>second</b>']
['<b>first</b>', '<b>second</b>']
['10', '35']
['itemA', 'itemC']
```

### 4.4 `sub`, `subn`, Callable Replacer & `split`

```python
import re

masked, count = re.subn(r"\b\d{4}-\d{4}\b", "XXXX-XXXX", "cards 1234-5678 and 9876-5432")
print(masked, "| replaced:", count)

# Callable replacer: normalize whitespace & redact numbers
print(re.sub(r"\d+", lambda m: f"<{len(m.group())}d>", "id=7 code=404"))
print(re.split(r"[,;\s]+", "rag, llm;  eval   bm25"))
```

**Expected Output:**
```text
cards XXXX-XXXX and XXXX-XXXX | replaced: 2
id=<1d> code=<3d>
['rag', 'llm', 'eval', 'bm25']
```

### 4.5 Flags: `re.I`, `re.M`, `re.S`, `re.X`

```python
import re

doc = "Note: alpha\n# heading 1\nBody\n# heading 2\n```py\nx = 1\ny = 2\n```"
print(re.findall(r"^#\s+(.+)$", doc, flags=re.M))
print(re.findall(r"```py\n(.*?)\n```", doc, flags=re.S))
print(re.findall(r"note:\s*(\w+)", doc, flags=re.I))
```

**Expected Output:**
```text
['heading 1', 'heading 2']
['x = 1\ny = 2']
['alpha']
```

---

## 5. Practical Real-World Examples

### 5.1 Structured Log Parser (`re.VERBOSE` + Named Groups)

```python
import re

LOG_RE = re.compile(
    r"""
    ^(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+
    (?P<level>DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+
    (?P<service>[\w-]+):\s+
    (?P<msg>.*)$
    """,
    re.VERBOSE | re.MULTILINE,
)

raw_logs = """2026-01-15T10:00:01Z INFO embed-svc: indexed 128 chunks
2026-01-15T10:00:04Z ERROR llm-proxy: timeout after 30s"""

parsed = [m.groupdict() for m in LOG_RE.finditer(raw_logs)]
print(parsed)
```

**Expected Output:**
```text
[{'ts': '2026-01-15T10:00:01Z', 'level': 'INFO', 'service': 'embed-svc', 'msg': 'indexed 128 chunks'}, {'ts': '2026-01-15T10:00:04Z', 'level': 'ERROR', 'service': 'llm-proxy', 'msg': 'timeout after 30s'}]
```

### 5.2 PII Redaction (Emails + URLs) with Audit Counts

```python
import re

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"https?://[^\s)>\"']+")

def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    text, n_emails = EMAIL_RE.subn("[EMAIL]", text)
    text, n_urls = URL_RE.subn("[URL]", text)
    return text, {"emails": n_emails, "urls": n_urls}

cleaned, stats = redact_pii("Contact alice@example.com or see https://docs.example.com/rag.")
print(cleaned)
print(stats)
```

**Expected Output:**
```text
Contact [EMAIL] or see [URL].
{'emails': 1, 'urls': 1}
```

### 5.3 Markdown Cleaning & Heading-Aware Chunk Prep for RAG

```python
import re

def clean_markdown_for_embedding(md: str) -> str:
    # Remove fenced code blocks, replace inline links [text](url) -> text, collapse whitespace
    text = re.sub(r"```.*?```", " ", md, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[#*_`]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

sample = "# RAG Guide\nRead [the docs](https://example.com) for **best** tips.\n```py\nprint(1)\n```\nDone."
print(clean_markdown_for_embedding(sample))
```

**Expected Output:**
```text
RAG Guide Read the docs for best tips. Done.
```

---

## 6. Common Mistakes & Solutions

| ❌ Mistake | Why It Breaks | ✅ Solution |
| --- | --- | --- |
| `re.search("\bword\b", s)` (non-raw string) | `\b` is interpreted by Python as ASCII backspace! | Always use raw string `r"\bword\b"` |
| Using `re.match` expecting to find a substring | `re.match` only checks index 0 | Use `re.search` (anywhere) or `re.fullmatch` (entire string) |
| Validating input with `re.match(r"^\d+$", "123\n")` | `$` matches right **before** a trailing `\n`! | Use `re.fullmatch(r"\d+", s)` (or `\Z`) |
| `re.findall(r"(http\|https)://\S+", text)` | Capturing group causes `findall` to return only `'http'` / `'https'` | Use non-capturing `(?:https?)` or `re.finditer` |
| Greedy `.*` inside delimiters (`".*"`, `<b>.*</b>`) | Spans from the **first** opening tag to the **last** closing tag | Use lazy `.*?` or negated class `[^"]*` |
| Catastrophic backtracking like `(a+)+$` | Exponential runtime on crafted input (ReDoS) | Flatten nested quantifiers, use atomic `(?>...)` *(3.11+)*, or write a parser |
| Parsing arbitrary nested HTML/JSON with regex | Regex cannot handle recursive nesting reliably | Use `html.parser` / `BeautifulSoup` / `json` |
| Recompiling dynamic patterns with `re.escape` forgotten | User input containing `.` or `+` acts as metacharacters | Wrap literal user text with `re.escape(user_str)` |

---

## 7. When to Use Each Method

| Task | Best Choice | Alternative |
| --- | --- | --- |
| Simple prefix/substring/replace | `str.startswith`, `in`, `str.replace` | Faster & simpler than `re` |
| Validate entire string format | `re.fullmatch` | Pydantic / dedicated validator |
| Extract first match anywhere | `re.search` | — |
| Extract all matches with spans/groups | `re.finditer` | `re.findall` (when no groups) |
| Replace + count modifications | `re.subn` | `re.sub` (when count unused) |
| Pattern reused across thousands of lines | `re.compile` with `re.VERBOSE` | Module-level constant |
| Split on mixed punctuation/whitespace | `re.split` | `str.split()` for whitespace only |

---

## 8. Practice Exercises

1. **(Easy) Extract Hashtags:** Return all unique lowercase hashtags (letters/digits/underscore after `#`) from a social post without the `#`.
   <details><summary>Solution</summary>

   ```python
   import re

   post = "Loving #Python3, #RAG and #python3! (#LLM_Ops)"
   tags = sorted({m.lower() for m in re.findall(r"#(\w+)", post)})
   print(tags)
   # ['llm_ops', 'python3', 'rag']
   ```
   </details>

2. **(Easy) Strict Semantic Version Check:** Use `re.fullmatch` to accept `"1.2.3"` and `"10.0.12-beta.1"`, rejecting `"1.2"` and `"1.2.3\n"`.
   <details><summary>Solution</summary>

   ```python
   import re

   SEMVER = re.compile(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?")
   tests = ["1.2.3", "10.0.12-beta.1", "1.2", "1.2.3\n"]
   print([bool(SEMVER.fullmatch(t)) for t in tests])
   # [True, True, False, False]
   ```
   </details>

3. **(Medium) Extract Markdown Code Fences:** Extract `(lang, code)` tuples from all fenced blocks in a Markdown document using `re.S`.
   <details><summary>Solution</summary>

   ```python
   import re

   md = "Text\n```python\nprint(1)\n```\nMore\n```bash\nls -la\n```"
   blocks = re.findall(r"```(\w*)\n(.*?)\n```", md, flags=re.S)
   print(blocks)
   # [('python', 'print(1)'), ('bash', 'ls -la')]
   ```
   </details>

4. **(Medium) Safe `key=value` Parser:** Use `re.finditer` to parse `model="gpt-4o" temp=0.2 tag=eval_v1` into a dictionary.
   <details><summary>Solution</summary>

   ```python
   import re

   line = 'model="gpt-4o" temp=0.2 tag=eval_v1'
   pat = re.compile(r'(\w+)=(?:"([^"]*)"|(\S+))')
   kv = {m.group(1): m.group(2) if m.group(2) is not None else m.group(3) for m in pat.finditer(line)}
   print(kv)
   # {'model': 'gpt-4o', 'temp': '0.2', 'tag': 'eval_v1'}
   ```
   </details>

5. **(Advanced) Mask API Keys Only After Prefix:** Redact secrets matching `sk-[A-Za-z0-9]{10,}` using a lookbehind or capture group so the `"sk-"` prefix stays visible for debugging (e.g., `sk-***`).
   <details><summary>Solution</summary>

   ```python
   import re

   log = "auth failed for key sk-abc123XYZ789 and sk-short"
   masked = re.sub(r"(?<=sk-)[A-Za-z0-9]{10,}", "***", log)
   print(masked)
   # auth failed for key sk-*** and sk-short
   ```
   </details>

---

## 9. Quick Revision Summary

- Always write regex literals as raw strings `r"..."`.
- Use `re.fullmatch` for validation (avoids the trailing-`\n` `$` trap).
- Prefer `(?:...)` non-capturing groups with `findall`, and `(?P<name>...)` named groups with `finditer`.
- Use lazy quantifiers `.*?` or negated classes `[^"]+` instead of greedy `.*`.
- Compile complex patterns with `re.VERBOSE` for maintainability and reuse.
- Reach for `str` methods before regex, and dedicated parsers before regex on nested markup.

## Related Notes

- [logging.md](./logging.md) — Scrubbing PII/API keys inside log formatters
- [json_and_csv.md](./json_and_csv.md) — Cleaning text before serializing to LLM JSONL datasets
- [../08_Practical_Coding_Patterns/](../08_Practical_Coding_Patterns/) — String parsing and text-processing patterns
