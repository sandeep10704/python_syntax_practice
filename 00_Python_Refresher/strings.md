# Strings

Python `str` is an **immutable sequence of Unicode code points**, distinct from raw `bytes`. Clean string handling—f-string debugging, UTF-8 encoding boundaries, safe templating, and `removeprefix`/`partition`—shows up constantly in LLM prompting, log parsing, ETL, and coding interviews.

> **Python 3.11+ note:** Use `f"{x=}"` (3.8+) for debug output, `str.removeprefix()` / `str.removesuffix()` (3.9+) instead of `lstrip`/`rstrip`, and remember that in Python **3.11** you still cannot reuse the exact same quote style inside an f-string expression (that landed in 3.12 via PEP 701).

## 1. Important Syntax

| Construct | Syntax | Notes |
| --- | --- | --- |
| String literals | `'a'`, `"a"`, `"""multi"""` | Triple quotes preserve newlines & indentation |
| Raw / byte strings | `r"\d+\n"`, `b"utf8"` | Raw skips escape processing (cannot end in odd `\`) |
| f-string expression | `f"{name}: {score:.2%}"` | Evaluates inline expressions at runtime |
| f-string debug | `f"{lr=:.1e}"` | Prints `lr=1.0e-03` (keeps whitespace around `=`) |
| Conversions | `f"{s!r}"`, `f"{s!s}"`, `f"{s!a}"` | Calls `repr()`, `str()`, or `ascii()` before formatting |
| Alignment & fill | `f"{x:>8}"`, `f"{x:<8}"`, `f"{x:0^9}"` | Right, left, center (optional fill char before alignment) |
| Numeric formatting | `f"{n:,}"`, `f"{n:06d}"`, `f"{n:#x}"` | Thousands separator, zero-pad, `0x` hex prefix |
| Dynamic width/prec | `f"{val:{w}.{p}f}"` | Nested format specs evaluated dynamically |
| Slicing | `s[start:stop:step]`, `s[::-1]` | Always returns a new `str`; out-of-range bounds clip safely |
| Implicit concat | `("a" "b")` | Adjacent literals join at compile time (no `+` needed) |
| Encode / decode | `s.encode("utf-8")`, `b.decode("utf-8", errors="replace")` | Explicit boundary between `str` and `bytes` |

## 2. Commonly Used Methods & Functions

| Method | Signature | Behavior |
| --- | --- | --- |
| `split` / `rsplit` | `s.split(sep=None, maxsplit=-1)` | `sep=None` collapses whitespace & strips ends; `sep=" "` does NOT |
| `splitlines` | `s.splitlines(keepends=False)` | Splits on `\n`, `\r\n`, `\r`, Unicode line breaks |
| `partition` / `rpartition` | `s.partition(":")` | Always returns 3-tuple `(before, sep, after)`; `("", "", s)` if missing on `rpartition` |
| `join` | `",".join(iterable)` | $O(n)$ total concatenation; all elements must be `str` |
| `removeprefix` / `removesuffix` | `s.removeprefix("pre_")` | Strips exact affix once (unlike `lstrip`/`rstrip`) |
| `strip` / `lstrip` / `rstrip` | `s.strip(" \t\n")` | Strips **any char in the given set** from ends |
| `replace` | `s.replace(old, new, count=-1)` | Non-regex substring replacement |
| `find` vs `index` | `s.find(sub)` / `s.index(sub)` | `find` returns `-1`; `index` raises `ValueError` |
| `startswith` / `endswith` | `s.endswith((".py", ".md"))` | Accepts a single `str` or a `tuple` of prefixes/suffixes |
| `lower` vs `casefold` | `s.casefold()` | Aggressive Unicode folding (`"ß".casefold() == "ss"`) |
| `maketrans` / `translate` | `s.translate(str.maketrans("ab", "12", "x"))` | Fast single-pass char map + deletion table |
| `str.format_map` | `"{k}".format_map(d)` | Formats using a mapping directly (supports custom `__missing__`) |
| `textwrap.dedent` | `dedent("""\n  hi\n""")` | Strips common leading whitespace from multiline prompts |
| `string.Template` | `Template("$user").safe_substitute(d)` | Safer than `.format()` on untrusted templates |

## 3. Syntax Examples with Expected Outputs

### f-string formatting & debugging

```python
loss = 0.04321
acc = 0.964
step = 12000
tag = "eval"

print(f"{loss=:.3f} | {acc=:.1%}")
print(f"{step:,} | {step:#08x} | {tag:>8} | {tag:*^8}")
print(f"{'hello'!r} | {'café'!a}")
```

```text
loss=0.043 | acc=96.4%
12,000 | 0x002ee0 |     eval | **eval**
'hello' | 'caf\xe9'
```

### `removeprefix` vs `lstrip`, `partition`, and `split` nuances

```python
path = "test_test_model.py"
print(path.lstrip("test_"))        # strips character set {'t','e','s','_'}!
print(path.removeprefix("test_"))  # strips prefix ONCE

line = "ERROR:timeout:retry=3"
level, sep, rest = line.partition(":")
print(level, sep, rest)
print(line.split(":", maxsplit=1))

raw = "  a   b\t\nc  "
print(raw.split())     # collapses arbitrary whitespace
print(raw.split(" "))  # splits on every single space
```

```text
model.py
test_model.py
ERROR : timeout:retry=3
['ERROR', 'timeout:retry=3']
['a', 'b', 'c']
['', '', 'a', '', '', 'b\t\nc', '', '']
```

### `casefold`, `translate`, and UTF-8 bytes length vs `str` length

```python
print("Straße".lower(), "Straße".casefold())
print("Straße".casefold() == "STRASSE".casefold())

tbl = str.maketrans({"a": "4", "e": "3", "!": None})
print("data science!".translate(tbl))

emoji = "café🚀"
print(len(emoji), len(emoji.encode("utf-8")))
```

```text
straße strasse
True
d4t4 sci3nc3
5 9
```

## 4. Practical Real-World Examples

### LLM Prompt Construction with `dedent` & Safe `string.Template`

```python
from string import Template
from textwrap import dedent

SYSTEM_PROMPT = Template(dedent("""\
    You are a $role assistant.
    Answer in at most $max_words words.
    Preserve literal JSON braces like {"ok": true}.
"""))

# Unlike str.format(), braces in literal JSON do not need escaping,
# and untrusted user data cannot traverse object attributes.
rendered = SYSTEM_PROMPT.substitute(role="code-review", max_words=100)
print(rendered)
```

```text
You are a code-review assistant.
Answer in at most 100 words.
Preserve literal JSON braces like {"ok": true}.
```

### Parsing Structured Key=Value Logs Without Regex

```python
def parse_log(line: str) -> dict[str, str]:
    ts, _, rest = line.strip().partition(" ")
    level, _, msg = rest.partition(" ")
    fields: dict[str, str] = {"ts": ts, "level": level.strip("[]")}
    for tok in msg.split():
        k, sep, v = tok.partition("=")
        if sep:
            fields[k] = v.removeprefix('"').removesuffix('"')
    return fields

print(parse_log('2026-12-23T10:00Z [WARN] latency_ms=412 route="/v1/embed"'))
```

```text
{'ts': '2026-12-23T10:00Z', 'level': 'WARN', 'latency_ms': '412', 'route': '/v1/embed'}
```

### Unicode Normalization for Search / Dataset Deduplication

```python
import unicodedata

def normalize_text(text: str) -> str:
    # NFKC folds compatibility chars (e.g., full-width ASCII, ligatures)
    nfkc = unicodedata.normalize("NFKC", text).casefold()
    # Strip combining diacritics while preserving base letters
    stripped = "".join(
        ch for ch in unicodedata.normalize("NFD", nfkc)
        if unicodedata.category(ch) != "Mn"
    )
    return " ".join(stripped.split())

print(normalize_text("  Café  \t ﬁle  Straße "))
```

```text
cafe file strasse
```

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Fix | Why |
| --- | --- | --- |
| `filename.lstrip("test_")` | `filename.removeprefix("test_")` | `lstrip` takes a **character set**, over-stripping matching chars |
| `s.replace("a", "b")` without assigning | `s = s.replace("a", "b")` | `str` is immutable; methods return a new string |
| `out = ""; for x in items: out += x` | `out = "".join(items)` | Avoids $O(n^2)$ quadratic copying on large loops |
| `user_tpl.format(x=obj)` on untrusted input | `Template(user_tpl).safe_substitute(...)` | `.format()` allows `{x.__class__.__init__.__globals__}` attribute leaks |
| `s1.lower() == s2.lower()` for Unicode | `s1.casefold() == s2.casefold()` | Fails on chars like German `"ß"` vs `"ss"` |
| `s.split(" ")` to tokenize whitespace | `s.split()` | `split(" ")` emits empty strings on multiple spaces and ignores `\t`/`\n` |
| `p = r"C:\dir\"` | `p = r"C:\dir" + "\\"` | Even raw strings cannot end with an odd number of backslashes |
| `data.decode()` assuming ASCII | `data.decode("utf-8", errors="replace")` | Avoids platform-dependent encoding & crashes on stray bytes |
| `", ".join([1, 2, 3])` | `", ".join(map(str, [1, 2, 3]))` | `join()` requires every element to already be `str` |

## 6. When to Use Each Method

| Task | Best Tool | Why |
| --- | --- | --- |
| Known variable interpolation & debug logs | f-string (`f"{x=}"`) | Fastest, cleanest, compile-time checked syntax |
| Untrusted or JSON-heavy templates | `string.Template` | No brace escaping, no attribute/index traversal |
| Strip exact prefix or suffix once | `removeprefix` / `removesuffix` | No char-set footgun |
| Split once on first/last delimiter | `partition` / `rpartition` | Fixed 3-tuple return, never raises |
| Build a large string incrementally | `list.append()` + `"".join()` | Linear $O(n)$ memory & time |
| Case-insensitive matching across languages | `str.casefold()` | Proper Unicode case folding |
| Fast single-char substitution/deletion | `str.maketrans()` + `translate()` | Single C-level pass over the string |
| Complex pattern extraction / validation | `re` module | Use regex only when string methods fall short |

## 7. Practice Exercises

1. **Easy — Safe Extension Swap:** Write `replace_ext(name: str, old: str, new: str) -> str` that swaps `old` suffix only if present (case-sensitive).
   <details><summary>Solution</summary>

   ```python
   def replace_ext(name: str, old: str, new: str) -> str:
       if name.endswith(old):
           return name.removesuffix(old) + new
       return name

   print(replace_ext("report.tar.gz", ".gz", ".bz2"))  # report.tar.bz2
   print(replace_ext("model.pt", ".onnx", ".engine"))  # model.pt
   ```
   </details>

2. **Easy — Align Training Metrics Table:** Format a list of `(epoch, loss, acc)` tuples into fixed-width aligned lines (`E01 | loss=0.4521 | acc=81.2%`).
   <details><summary>Solution</summary>

   ```python
   rows = [(1, 0.45214, 0.8123), (12, 0.103, 0.954)]
   for ep, loss, acc in rows:
       print(f"E{ep:02d} | loss={loss:.4f} | acc={acc:5.1%}")
   # E01 | loss=0.4521 | acc=81.2%
   # E12 | loss=0.1030 | acc=95.4%
   ```
   </details>

3. **Medium — Parse URL Query-Free Endpoint:** Given `"https://api.example.com/v1/chat?temp=0.2#top"`, extract `scheme`, `host`, and `path` using only `partition`/`removeprefix` (no `urllib`).
   <details><summary>Solution</summary>

   ```python
   def split_url(url: str) -> tuple[str, str, str]:
       scheme, _, rest = url.partition("://")
       no_frag, _, _ = rest.partition("#")
       no_query, _, _ = no_frag.partition("?")
       host, sep, path = no_query.partition("/")
       return scheme, host, sep + path

   print(split_url("https://api.example.com/v1/chat?temp=0.2#top"))
   # ('https', 'api.example.com', '/v1/chat')
   ```
   </details>

4. **Medium — Slugify Title (Unicode-safe):** Turn `"  Hello, World! Café — 2026  "` into `"hello-world-cafe-2026"`.
   <details><summary>Solution</summary>

   ```python
   import unicodedata

   def slugify(title: str) -> str:
       nfd = unicodedata.normalize("NFD", title.casefold())
       ascii_ish = "".join(
           ch if ch.isalnum() else " "
           for ch in nfd
           if unicodedata.category(ch) != "Mn"
       )
       return "-".join(ascii_ish.split())

   print(slugify("  Hello, World! Café — 2026  "))
   # hello-world-cafe-2026
   ```
   </details>

5. **Advanced — Template with Fallback Values:** Use `str.format_map` and a custom `dict` subclass overriding `__missing__` so missing keys stay intact as `{key}` instead of raising `KeyError`.
   <details><summary>Solution</summary>

   ```python
   class SafeDict(dict[str, object]):
       def __missing__(self, key: str) -> str:
           return "{" + key + "}"

   tpl = "Model={model}, temp={temp}, seed={seed}"
   print(tpl.format_map(SafeDict(model="gemini", temp=0.2)))
   # Model=gemini, temp=0.2, seed={seed}
   ```
   </details>

6. **Advanced — Token-Safe Truncation on Byte Budget:** Write `truncate_utf8(s: str, max_bytes: int) -> str` that truncates without splitting a multi-byte UTF-8 character or raising `UnicodeDecodeError`.
   <details><summary>Solution</summary>

   ```python
   def truncate_utf8(s: str, max_bytes: int) -> str:
       raw = s.encode("utf-8")
       if len(raw) <= max_bytes:
           return s
       return raw[:max_bytes].decode("utf-8", errors="ignore")

   print(truncate_utf8("café🚀!", 5))  # café (c=1, a=1, f=1, é=2 => 5 bytes)
   print(truncate_utf8("café🚀!", 7))  # café (rocket needs 4 bytes; cut cleanly)
   ```
   </details>

## 8. Quick Revision Summary

- `str` = immutable Unicode code points; `bytes` = raw byte sequence. Always encode/decode explicitly with `"utf-8"`.
- Prefer `removeprefix`/`removesuffix` over `lstrip`/`rstrip` for exact affixes.
- `partition`/`rpartition` always return a 3-tuple and beat chained `find` + slicing.
- Use `"".join()` for loop assembly, `casefold()` for Unicode equality, `translate()` for single-pass char maps.
- Use f-strings for trusted code/debugging (`f"{x=}"`) and `string.Template` for untrusted or brace-heavy prompts.

## Related Notes

- [variables_and_data_types.md](./variables_and_data_types.md)
- [operators_and_comprehensions.md](./operators_and_comprehensions.md)
- [file_handling.md](./file_handling.md)
- [../01_Python_Collections/lists.md](../01_Python_Collections/lists.md)
- [../10_Quick_Revision/python_one_page_cheatsheet.md](../10_Quick_Revision/python_one_page_cheatsheet.md)
