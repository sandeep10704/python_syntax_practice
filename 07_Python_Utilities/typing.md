# `typing` — Modern Python 3.11+ Type Annotations

## 1. Brief Topic Introduction

Modern Python typing improves IDE navigation, prevents interface bugs across ML/LLM pipelines, and documents contracts that static checkers (`mypy`, `pyright`, `ruff`) verify before runtime. Remember: **type annotations are not enforced at runtime** by default — use Pydantic / runtime checks at untrusted I/O boundaries.

> **Python 3.11+ / 3.12+ Compatibility Note:**
> - **3.9+:** Built-in generics (`list[str]`, `dict[str, Any]`, `collections.abc.Sequence`).
> - **3.10+:** Union operator `X | Y` and `X | None` (prefer over `Union` / `Optional`).
> - **3.11+:** `typing.Self`, `Required`, `NotRequired` built into `typing`.
> - **3.12+:** PEP 695 syntax (`type Alias = ...`, `def fn[T](x: T) -> T: ...`, `class Box[T]: ...`). On 3.11, use `TypeAlias`, `TypeVar`, and `Generic`.

---

## 2. Important Syntax

| Feature | Python 3.11+ Syntax | Legacy (Avoid in 3.11+) |
| --- | --- | --- |
| Built-in generics | `list[str]`, `dict[str, Any]`, `tuple[int, ...]` | `List[str]`, `Dict[str, Any]`, `Tuple[...]` |
| Union / Optional | `int \| str`, `str \| None` | `Union[int, str]`, `Optional[str]` |
| Abstract collections | `from collections.abc import Sequence, Mapping, Iterable, Iterator, Callable` | `from typing import Sequence, ...` |
| Type alias | `JSONValue: TypeAlias = ...` *(3.12+: `type JSONValue = ...`)* | Bare assignment `JSONValue = ...` |
| Generic function/class | `T = TypeVar("T")` + `class Box(Generic[T]): ...` *(3.12+: `class Box[T]: ...`)* | — |
| Return own class | `def with_tag(self, t: str) -> Self:` *(3.11+)* | `TypeVar("S", bound="Cls")` |
| Constants | `MAX_RETRIES: Final = 3` | Comment `# constant` |
| Fixed value choices | `Role = Literal["system", "user", "assistant"]` | Plain `str` |

---

## 3. Commonly Used Constructs

| Construct | Import | Purpose |
| --- | --- | --- |
| `Any` | `typing` | Opt-out of static checking (use sparingly at dynamic edges) |
| `Literal[...]` | `typing` | Restrict value to exact constants (`str`, `int`, `bool`) |
| `Final` | `typing` | Disallow reassignment (variable) or overriding (method/class) |
| `TypedDict` | `typing` | Shape dicts with known string keys (`total=False` makes keys optional) |
| `Required` / `NotRequired` | `typing` *(3.11+)* | Per-key override inside `TypedDict` |
| `Protocol` | `typing` | **Structural typing** (static duck typing; no inheritance needed) |
| `TypeAlias` | `typing` | Explicit alias (PEP 613; `type X = ...` in 3.12+) |
| `Callable[[Arg1, Arg2], Ret]` | `collections.abc` | Function signatures (`Callable[..., Ret]` for arbitrary args) |
| `Sequence` / `Mapping` | `collections.abc` | Read-only covariant input types (prefer over `list`/`dict` in params) |
| `Iterable` / `Iterator` | `collections.abc` | Accepts any loopable / stateful generator |
| `TypeVar` / `Generic` | `typing` | Parametric polymorphism for functions & containers |
| `Self` | `typing` *(3.11+)* | Fluent builders & classmethods preserving subclasses |
| `Annotated[T, meta]` | `typing` | Attach metadata (used heavily by FastAPI, Pydantic, LangGraph) |
| `@overload` | `typing` | Multiple type signatures for one runtime implementation |
| `cast(T, expr)` | `typing` | **Zero-cost** assertion to type checker (does NOT convert at runtime!) |
| `ParamSpec` | `typing` | Preserve exact parameter list `(args, kwargs)` in decorators |

---

## 4. Syntax Examples with Expected Outputs

### 4.1 `TypedDict`, `Required`, `NotRequired`, `Literal`, `Final`

```python
from typing import Final, Literal, NotRequired, Required, TypedDict

DEFAULT_MODEL: Final[str] = "gpt-4o-mini"

class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str
    name: NotRequired[str]

class PartialConfig(TypedDict, total=False):
    model: Required[str]
    temperature: float

msg: ChatMessage = {"role": "user", "content": "Summarize this."}
cfg: PartialConfig = {"model": DEFAULT_MODEL}
print(msg["role"], cfg["model"])
```

**Expected Output:**
```text
user gpt-4o-mini
```

### 4.2 `Protocol` (Structural Typing) & `Self` (3.11+)

```python
from typing import Protocol, Self

class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...

class MockEmbedder:
    # No inheritance from Embedder required!
    def embed(self, text: str) -> list[float]:
        return [float(len(text)), 0.5]

def index_text(text: str, model: Embedder) -> list[float]:
    return model.embed(text)

class QueryBuilder:
    def __init__(self) -> None:
        self.filters: list[str] = []

    def where(self, expr: str) -> Self:
        self.filters.append(expr)
        return self

print(index_text("rag", MockEmbedder()))
print(QueryBuilder().where("lang=en").where("score>0.8").filters)
```

**Expected Output:**
```text
[3.0, 0.5]
['lang=en', 'score>0.8']
```

### 4.3 `TypeVar`, `Generic`, `TypeAlias` (and 3.12+ Note)

```python
from collections.abc import Sequence
from typing import Generic, TypeAlias, TypeVar

T = TypeVar("T")
Vector: TypeAlias = list[float]  # Python 3.12+: type Vector = list[float]

class Batch(Generic[T]):
    def __init__(self, items: Sequence[T]) -> None:
        self.items = list(items)

    def first(self) -> T:
        return self.items[0]

def first_item(seq: Sequence[T]) -> T:
    return seq[0]

vec: Vector = [0.1, 0.2]
print(Batch(vec).first(), first_item(["a", "b"]))
```

**Expected Output:**
```text
0.1 a
```

### 4.4 `@overload`, `Annotated`, `cast`, `ParamSpec`

```python
from collections.abc import Callable
from functools import wraps
from typing import Annotated, Literal, ParamSpec, TypeVar, cast, overload

PositiveInt = Annotated[int, "must be > 0"]
P = ParamSpec("P")
R = TypeVar("R")

@overload
def infer(prompt: str, *, batch: Literal[False] = False) -> str: ...
@overload
def infer(prompt: list[str], *, batch: Literal[True]) -> list[str]: ...

def infer(prompt: str | list[str], *, batch: bool = False) -> str | list[str]:
    if batch:
        return [f"out:{p}" for p in cast(list[str], prompt)]
    return f"out:{prompt}"

def trace(fn: Callable[P, R]) -> Callable[P, R]:
    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        return fn(*args, **kwargs)
    return wrapper

@trace
def top_k(k: PositiveInt) -> list[str]:
    return infer([f"q{i}" for i in range(k)], batch=True)

print(infer("hi"))
print(top_k(2))
```

**Expected Output:**
```text
out:hi
['out:q0', 'out:q1']
```

---

## 5. Practical Real-World Examples

### 5.1 Duck-Typed Retriever Interface for RAG Testing

```python
from collections.abc import Mapping, Sequence
from typing import Protocol, TypedDict

class Chunk(TypedDict):
    id: str
    text: str
    score: float

class Retriever(Protocol):
    def search(self, query: str, k: int = 3) -> Sequence[Chunk]: ...

class InMemoryRetriever:
    def __init__(self, docs: Mapping[str, str]) -> None:
        self._docs = docs

    def search(self, query: str, k: int = 3) -> Sequence[Chunk]:
        q = query.lower()
        hits = [
            Chunk(id=i, text=t, score=1.0 if q in t.lower() else 0.1)
            for i, t in self._docs.items()
        ]
        return sorted(hits, key=lambda c: c["score"], reverse=True)[:k]

def build_context(query: str, retriever: Retriever) -> str:
    return "\n".join(c["text"] for c in retriever.search(query, k=1))

r = InMemoryRetriever({"1": "FAISS vector search", "2": "BM25 lexical search"})
print(build_context("faiss", r))
```

**Expected Output:**
```text
FAISS vector search
```

### 5.2 Typed Middleware / Timing Decorator (`ParamSpec` + `TypeVar`)

```python
from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

def log_result(fn: Callable[P, R]) -> Callable[P, R]:
    @wraps(fn)
    def inner(*args: P.args, **kwargs: P.kwargs) -> R:
        result = fn(*args, **kwargs)
        print(f"{fn.__name__} -> {result!r}")
        return result
    return inner

@log_result
def score_pair(gold: str, pred: str) -> float:
    return 1.0 if gold.strip() == pred.strip() else 0.0

_ = score_pair("yes", " yes ")
```

**Expected Output:**
```text
score_pair -> 1.0
```

---

## 6. Common Mistakes & Solutions

| ❌ Mistake | Why It Breaks | ✅ Solution |
| --- | --- | --- |
| Accepting `items: list[str]` in a read-only function | `list` is invariant — passing `tuple[str, ...]` or `Sequence[str]` fails mypy | Accept `Sequence[str]` or `Iterable[str]`; return concrete `list[str]` |
| `def fn(x: dict = None)` | Implicit Optional rejected by strict type checkers | Write `x: dict[str, Any] \| None = None` |
| Thinking `cast(int, "42")` converts types at runtime | `cast` is a no-op returning `"42"` unchanged | Parse explicitly (`int(val)`) or validate with `isinstance` / Pydantic |
| Using `TypedDict` as a runtime validator | `msg: ChatMessage = raw_json` does **not** check keys at runtime | Use Pydantic `BaseModel` / `TypeAdapter` at external boundaries |
| Returning `Any` from a decorator (`Callable[..., Any]`) | Erases autocomplete and type checking on every decorated function | Use `ParamSpec` + `TypeVar` |
| Missing `-> None` on `__init__` or void functions | Strict checkers skip body checking of unannotated functions! | Annotate `-> None` explicitly |
| Using `Optional[X]` mixed with `X \| Y` | Inconsistent style in Python 3.11+ | Standardize on `X \| None` |
| `isinstance(x, MyProtocol)` without decorator | Raises `TypeError: Instance and class checks can only be used with @runtime_checkable` | Add `@runtime_checkable` if runtime check is genuinely needed |

---

## 7. When to Use Each Construct

| Goal | Best Construct | Avoid |
| --- | --- | --- |
| Structured JSON-like dict (no methods) | `TypedDict` (+ `Required`/`NotRequired`) | `dict[str, Any]` |
| Domain object with validation/methods | `dataclass` or Pydantic `BaseModel` | `TypedDict` |
| Plugin / test-double interface | `Protocol` | Heavy `ABC` inheritance (when state isn't shared) |
| Enum-like fixed string options | `Literal["a", "b"]` | `str` (loses exhaustiveness checking) |
| Function taking a read-only collection | `Sequence[T]` / `Mapping[K, V]` | `list[T]` / `dict[K, V]` |
| Return type depends on flag/input type | `@overload` | `int \| str \| list[int]` union |
| Fluent method chaining | `Self` *(3.11+)* | String forward ref `"ClassName"` |
| Decorator keeping original signature | `ParamSpec` + `TypeVar` | `Callable[..., Any]` |

---

## 8. Practice Exercises

1. **(Easy) Modernize Legacy Annotations:** Convert `def load(paths: List[str], cfg: Optional[Dict[str, Union[int, str]]] = None) -> Tuple[int, ...]:` to Python 3.11+ syntax accepting any `Sequence` for `paths`.
   <details><summary>Solution</summary>

   ```python
   from collections.abc import Mapping, Sequence

   def load(
       paths: Sequence[str],
       cfg: Mapping[str, int | str] | None = None,
   ) -> tuple[int, ...]:
       return tuple(len(p) for p in paths)

   print(load(("a.json", "bb.csv")))
   # (6, 6)
   ```
   </details>

2. **(Easy) `TypedDict` with Optional Field:** Define `ToolCall` with required `name: str`, required `args: dict[str, object]`, and optional `timeout_ms: int` using `NotRequired`.
   <details><summary>Solution</summary>

   ```python
   from typing import NotRequired, TypedDict

   class ToolCall(TypedDict):
       name: str
       args: dict[str, object]
       timeout_ms: NotRequired[int]

   call: ToolCall = {"name": "search", "args": {"q": "rag"}}
   print(call)
   # {'name': 'search', 'args': {'q': 'rag'}}
   ```
   </details>

3. **(Medium) Structural `Protocol` Check:** Define a `Scorer` `Protocol` with `score(self, pred: str, ref: str) -> float` and verify two unrelated classes (one callable via a wrapper or method) satisfy `evaluate(pairs, scorer)`.
   <details><summary>Solution</summary>

   ```python
   from collections.abc import Sequence
   from typing import Protocol

   class Scorer(Protocol):
       def score(self, pred: str, ref: str) -> float: ...

   class ExactMatch:
       def score(self, pred: str, ref: str) -> float:
           return float(pred.strip() == ref.strip())

   class PrefixMatch:
       def score(self, pred: str, ref: str) -> float:
           return float(pred.startswith(ref))

   def evaluate(pairs: Sequence[tuple[str, str]], scorer: Scorer) -> float:
       return sum(scorer.score(p, r) for p, r in pairs) / len(pairs)

   data = [("hi there", "hi"), ("ok", "ok")]
   print(evaluate(data, ExactMatch()), evaluate(data, PrefixMatch()))
   # 0.5 1.0
   ```
   </details>

4. **(Medium) Generic `Result` Container:** Implement a minimal `Result(Generic[T])` with `ok: bool`, `value: T | None`, and `unwrap() -> T` raising `ValueError` when not ok.
   <details><summary>Solution</summary>

   ```python
   from dataclasses import dataclass
   from typing import Generic, TypeVar

   T = TypeVar("T")

   @dataclass(frozen=True, slots=True)
   class Result(Generic[T]):
       ok: bool
       value: T | None = None
       error: str = ""

       def unwrap(self) -> T:
           if not self.ok or self.value is None:
               raise ValueError(self.error or "Empty result")
           return self.value

   print(Result(ok=True, value=42).unwrap())
   # 42
   ```
   </details>

5. **(Advanced) Overloaded `parse` Function:** Write `@overload` signatures for `parse(raw: str, as_list: Literal[False] = False) -> dict[str, object]` and `parse(raw: str, as_list: Literal[True]) -> list[object]`, backed by `json.loads`.
   <details><summary>Solution</summary>

   ```python
   import json
   from typing import Literal, overload

   @overload
   def parse(raw: str, as_list: Literal[False] = False) -> dict[str, object]: ...
   @overload
   def parse(raw: str, as_list: Literal[True]) -> list[object]: ...

   def parse(raw: str, as_list: bool = False) -> dict[str, object] | list[object]:
       data = json.loads(raw)
       if as_list and not isinstance(data, list):
           raise TypeError("Expected JSON array")
       if not as_list and not isinstance(data, dict):
           raise TypeError("Expected JSON object")
       return data

   print(parse('{"a": 1}'), parse('[1, 2]', as_list=True))
   # {'a': 1} [1, 2]
   ```
   </details>

---

## 9. Quick Revision Summary

- Use `list[...]`, `dict[...]`, `X | Y`, `X | None`, and `collections.abc` (`Sequence`, `Mapping`, `Iterable`, `Callable`).
- Model JSON shapes with `TypedDict` + `Required`/`NotRequired` + `Literal`.
- Favor `Protocol` for duck-typed interfaces and `Self` *(3.11+)* for fluent builders.
- Keep decorators strictly typed with `ParamSpec` + `TypeVar`.
- Remember: annotations are static hints only (`cast` does nothing at runtime).

## Related Notes

- [functools.md](./functools.md) — Applying `ParamSpec` and `TypeVar` to `@wraps` decorators
- [json_and_csv.md](./json_and_csv.md) — Mapping JSON/JSONL records to `TypedDict`
- [../06_Generative_AI/structured_outputs_and_tools.md](../06_Generative_AI/structured_outputs_and_tools.md) — Runtime schema enforcement for LLM outputs
- [../08_Practical_Coding_Patterns/](../08_Practical_Coding_Patterns/) — Clean interface and design patterns
