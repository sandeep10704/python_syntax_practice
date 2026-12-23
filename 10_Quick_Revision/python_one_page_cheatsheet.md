# Python 3.11+ One-Page Cheatsheet

> **5-minute interview & mid-project quick reference.** Zero fluff — copy-pasteable syntax & gotchas.
> Deep dives: [00_Python_Refresher](../00_Python_Refresher/) · [01_Python_Collections](../01_Python_Collections/) · [07_Python_Utilities](../07_Python_Utilities/) · [08_Practical_Coding_Patterns](../08_Practical_Coding_Patterns/) · [09_Practice](../09_Practice/) · [Common Mistakes](common_python_mistakes.md)

---

## 1. Core Types, Literals & Truthiness

| Type | Example | Mutable? | Hashable? | Falsy Value |
| :--- | :--- | :---: | :---: | :--- |
| `int` / `float` / `complex` | `1_000`, `1e-3`, `3+4j` | No | Yes | `0`, `0.0`, `0j` |
| `bool` (subclass of `int`) | `True`, `False` (`True + True == 2`) | No | Yes | `False` |
| `NoneType` | `None` (check with `is None`) | No | Yes | `None` |
| `str` / `bytes` | `"hi"`, `r"\nraw"`, `b"\x00"` | No | Yes | `""`, `b""` |
| `list` | `[1, 2, 3]` | **Yes** | No | `[]` |
| `tuple` | `(1,)` *(trailing comma!)* | No | If elems are | `()` |
| `dict` | `{"a": 1}` *(insertion-ordered 3.7+)* | **Yes** | No | `{}` |
| `set` / `frozenset` | `{1, 2}`, `set()` *(not `{}`)* | Yes / No | No / Yes | `set()` |

```python
a, b = b, a                      # swap
first, *mid, last = [1, 2, 3, 4] # star unpacking -> first=1, mid=[2,3], last=4
if (n := len(items)) > 0: ...    # walrus operator (3.8+)
val = x if cond else y           # ternary expression
a == b  # value equality         # a is b -> identity (use for None/sentinels)
7 // 2, 7 % 2, 2 ** 3            # 3, 1, 8  (note: -7 // 2 == -4, floor division)
divmod(7, 2)                     # (3, 1)
```

---

## 2. Strings & f-Strings

```python
s = "  Hello, Python 3.12!  "
s.strip()                        # "Hello, Python 3.12!"  (.lstrip / .rstrip)
s.lower(), s.upper(), s.title()  # case transforms (.casefold() for Unicode compare)
s.split(","), " | ".join(["a", "b"])
s.replace("Python", "World", 1)  # max 1 replacement
s.removeprefix("  He"), s.removesuffix("  ")  # 3.9+ (safer than strip!)
s.startswith(("H", " ")), s.endswith("!")
s.find("Py"), s.count("l")       # -1 if missing (vs .index() raises ValueError)
s.isdigit(), s.isalpha(), s.isalnum(), s.isspace()

# f-strings (3.8+ = debug, 3.11+ formats)
name, x, pct, n = "Ada", 3.14159, 0.873, 42
f"{x=}"                          # "x=3.14159" (debug)
f"{x:.2f} | {pct:.1%}"           # "3.14 | 87.3%"
f"{1_234_567:,}"                 # "1,234,567"
f"{n:05d} | {n:#x} | {n:08b}"    # "00042 | 0x2a | 00101010"
f"{name:>8} | {name:<8} | {name:^8}"  # right / left / center align
f"{val!r}"                       # calls repr(val)
```

---

## 3. Slicing & Comprehensions

```python
a = [0, 1, 2, 3, 4, 5]           # seq[start:stop:step]  (stop exclusive)
a[1:4]     # [1, 2, 3]           a[-2:]     # [4, 5]
a[::2]     # [0, 2, 4]           a[::-1]    # [5, 4, 3, 2, 1] (reversed copy)
a[1:3] = [9, 9, 9]               # slice assignment mutates list in place
b = a[:]                         # shallow copy (or a.copy())

# Comprehensions (prefer over map/filter for readability)
[x**2 for x in range(10) if x % 2 == 0]                 # list
{k: v for k, v in pairs if v is not None}               # dict
{x.lower() for x in words}                              # set
sum(x*x for x in range(100))                            # generator expr (lazy, O(1) mem)
[x for row in matrix for x in row]                      # flatten 2D (outer loop FIRST)
[v if v > 0 else 0 for v in nums]                       # if/else goes BEFORE `for`
```

---

## 4. Functions, Arguments & Lambdas

```python
# Positional-only (/), normal, keyword-only (*), varargs (*args, **kwargs)
def fn(pos_only: int, /, std: int = 0, *args: int, kw_only: bool = False, **kwargs) -> int:
    return pos_only + std + sum(args)

def safe_append(x: int, target: list[int] | None = None) -> list[int]:
    if target is None:           # NEVER use mutable default `target=[]`!
        target = []
    target.append(x)
    return target

fn(**{"std": 2, "kw_only": True})  # dict unpack into kwargs; *seq unpacks positional
d_merged = d1 | d2                 # dict merge (3.9+); d1 |= d2 updates in place
sorted(users, key=lambda u: (-u.score, u.name))  # multi-key sort (desc score, asc name)
# Late-binding closure fix: [lambda x, i=i: x + i for i in range(3)]
```

---

## 5. OOP, Dataclasses, Enums & ABC

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum          # 3.11+

class Status(StrEnum):
    PENDING = "pending"
    DONE = "done"

@dataclass(frozen=True, slots=True)  # slots=True (3.10+): faster + lower RAM; frozen: hashable
class Point:
    x: float
    y: float
    tags: tuple[str, ...] = ()
    # For mutable defaults when NOT frozen: field(default_factory=list)

    @property
    def norm(self) -> float: return (self.x**2 + self.y**2) ** 0.5
    @classmethod
    def origin(cls) -> "Point": return cls(0.0, 0.0)
    @staticmethod
    def is_valid(v: float) -> bool: return v == v  # not NaN

class Retriever(ABC):
    @abstractmethod
    def retrieve(self, query: str) -> list[str]: ...

# Key dunders: __init__, __repr__, __str__, __eq__, __hash__, __lt__, __len__,
#              __getitem__, __iter__, __enter__/__exit__, __call__
# Pattern matching (3.10+):
match event:
    case {"type": "click", "x": x, "y": y} if x > 0: ...
    case ("err", code): ...
    case _: ...
```

---

## 6. Iterators, Generators, Decorators & Context Managers

```python
from contextlib import contextmanager
from functools import wraps
from collections.abc import Iterator

def gen_chunks(seq: list, size: int) -> Iterator[list]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]          # lazy; `yield from sub_iter` delegates

def timed(fn):
    @wraps(fn)                           # preserves __name__, __doc__, signature
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)
    return wrapper

@contextmanager
def managed(resource):
    res = acquire(resource)
    try: yield res
    finally: res.close()
```

---

## 7. Exceptions & Files (`pathlib`)

```python
try:
    data = json.loads(raw)
except (json.JSONDecodeError, TypeError) as e:
    raise ValueError("bad payload") from e   # preserve traceback cause!
except* ValueError as eg:                    # 3.11+ ExceptionGroup
    handle(eg.exceptions)
else:
    process(data)                            # runs only if no exception
finally:
    cleanup()                                # always runs

from pathlib import Path
import json, tomllib                         # tomllib is stdlib in 3.11+

p = Path("data") / "sub" / "file.json"       # OS-safe join
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps({"k": 1}), encoding="utf-8")
text = p.read_text(encoding="utf-8")
p.name, p.stem, p.suffix, p.exists(), p.is_file()
list(Path("src").rglob("*.py"))              # recursive glob
```

---

## 8. Standard Library Power Tools

| Module | Essential One-Liners |
| :--- | :--- |
| **`collections`** | `Counter(xs).most_common(k)` · `defaultdict(list)` · `deque(maxlen=n)` (`appendleft`/`popleft` O(1)) · `namedtuple` |
| **`heapq`** *(min-heap)* | `heapify(h)` · `heappush(h, x)` · `heappop(h)` · `nlargest(k, xs)` · max-heap: push `-x` |
| **`bisect`** *(sorted)* | `bisect_left(a, x)` (first `>= x`) · `bisect_right(a, x)` (first `> x`) · `insort(a, x)` |
| **`itertools`** | `chain.from_iterable(ll)` · `islice(it, n)` · `batched(it, k)` *(3.12+)* · `pairwise(it)` · `accumulate(xs)` · `product(a, b)` · `combinations(xs, k)` · `permutations(xs, k)` · `groupby(sorted_xs, key=...)` |
| **`functools`** | `@cache` / `@lru_cache(maxsize=128)` · `partial(fn, a=1)` · `reduce(op, xs, init)` · `@total_ordering` · `@singledispatch` |
| **`math` / `operator`** | `math.isclose(a, b)` · `inf`, `nan`, `ceil`, `floor`, `gcd`, `lcm`, `comb`, `isqrt` · `itemgetter(1)` |

```python
for i, val in enumerate(xs, start=1): ...    # index + value
for a, b in zip(xs, ys, strict=True): ...    # strict=True (3.10+) catches len mismatch
any(cond(x) for x in xs); all(cond(x) for x in xs)
next((x for x in xs if pred(x)), None)       # first match or default
```

---

## 9. Big-O Time Complexity Mini-Table

| Operation | `list` | `deque` | `dict` / `set` | `heapq` | `str` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Index `[i]` | **O(1)** | O(n) | — | O(1) min | **O(1)** |
| Lookup `x in c` | O(n) | O(n) | **O(1)** avg | O(n) | O(n·m) |
| Append / Pop end | **O(1)** amort | **O(1)** | **O(1)** avg | O(log n) | O(n) concat |
| Push / Pop front | O(n) | **O(1)** | — | — | — |
| Insert / Del mid | O(n) | O(n) | **O(1)** avg | — | — |
| Sort / Heapify | O(n log n) | — | — | **O(n)** build | — |

> Rule of thumb: repeated `x in my_list` → convert to `set`. Repeated `s += chunk` → `"".join(parts)`. Repeated `pop(0)` → `deque.popleft()`.

---

## 10. Typing Essentials (Python 3.11+)

```python
from typing import Any, Callable, Literal, Never, Protocol, Self, TypedDict, TypeVar

T = TypeVar("T")                                     # 3.12+: def first[T](xs: list[T]) -> T
def parse(raw: str | bytes, mode: Literal["r", "w"] = "r") -> dict[str, Any]: ...
def apply(fn: Callable[[int], str], xs: list[int]) -> list[str]: ...

class Config(TypedDict, total=False):                # structural dict typing
    host: str
    port: int

class Closable(Protocol):                            # structural (duck) typing
    def close(self) -> None: ...

class Builder:
    def step(self) -> Self: return self              # 3.11+ Self

def fail(msg: str) -> Never: raise RuntimeError(msg) # 3.11+ Never
```

- **Modern syntax:** `list[int]`, `dict[str, float]`, `tuple[int, ...]`, `X | None` *(avoid legacy `List`, `Dict`, `Optional` in 3.10+)*.
- **Type narrowing:** `isinstance(x, int)`, `x is None`, `assert x is not None`.
- **Runtime note:** Type hints are **not** enforced by Python — use `mypy`/`pyright` statically or `pydantic` at runtime.
