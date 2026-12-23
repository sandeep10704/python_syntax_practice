# Object-Oriented Programming (OOP)

Python OOP blends classic class hierarchies with lightweight data containers (`dataclass`), memory-lean `__slots__`, structural typing (`Protocol`), and rich dunder protocols that integrate seamlessly with built-ins (`len`, `in`, `with`, sorting, hashing). Favor **composition and `Protocol`** for pluggable architectures over deep inheritance trees.

> **Python 3.11+ note:** Use `@dataclass(slots=True, kw_only=True, frozen=True)` (3.10+) for fast, immutable configs, `typing.Self` (3.11+, PEP 673) for fluent method return types, and `enum.StrEnum` (3.11+) for string-compatible enums (roles, statuses, task modes).

## 1. Important Syntax

| Construct | Syntax | Purpose / Notes |
| --- | --- | --- |
| Dataclass | `@dataclass(slots=True, frozen=True, kw_only=True)` | Auto-generates `__init__`, `__repr__`, `__eq__`, optional `__hash__` |
| Mutable field default | `tags: list[str] = field(default_factory=list)` | Prevents sharing one list across instances |
| Post-init validation | `def __post_init__(self) -> None:` | Validate invariants or derive fields (`object.__setattr__` if frozen) |
| `__slots__` | `__slots__ = ("x", "y")` | Drops per-instance `__dict__`; cuts RAM & speeds attribute lookup |
| Property | `@property` / `@x.setter` | Computed/validated attribute access with clean field syntax |
| Cached property | `@functools.cached_property` | Computes once per instance and caches in `__dict__` (not with `__slots__` alone) |
| Class / static method | `@classmethod` / `@staticmethod` | Alt constructors (`cls`) vs namespaced pure helper |
| ABC (nominal) | `class Base(ABC): @abstractmethod` | Enforces subclass implementation at instantiation time |
| Protocol (structural) | `class Store(Protocol): ...` | Duck-typed static interface; no inheritance required |
| `StrEnum` (3.11+) | `class Role(StrEnum): USER = auto()` | Values behave directly as `str` (`Role.USER == "user"`) |
| `Self` (3.11+) | `def set_lr(self, lr: float) -> Self:` | Preserves subclass type in fluent builders & classmethods |
| Subclass hook | `def __init_subclass__(cls, **kw):` | Auto-registers plugins without writing a metaclass |

## 2. Commonly Used Dunder Methods & Built-ins

| Dunder / Built-in | Triggered By | Notes |
| --- | --- | --- |
| `__new__` / `__init__` | `Cls(...)` | `__new__` allocates/returns instance (singletons, immutable subclasses); `__init__` initializes |
| `__repr__` / `__str__` | `repr(x)` / `print(x)` | `__repr__` for devs/debugging (always implement); `__str__` falls back to `__repr__` |
| `__eq__` / `__hash__` | `==`, `set`, `dict` keys | Defining `__eq__` sets `__hash__ = None` unless `__hash__` is also defined |
| `__lt__` (+ `@total_ordering`) | `<`, `sorted()` | `@functools.total_ordering` derives `<=`, `>`, `>=` from `__eq__` + `__lt__` |
| `__len__` / `__bool__` | `len(x)`, `if x:` | `__bool__` falls back to `len(x) != 0`, else `True` |
| `__getitem__` / `__contains__` | `x[i]`, `k in x` | Sequence/mapping access; also makes indexing work |
| `__call__` | `obj(*args)` | Callable objects (PyTorch layers, stateful scorers, middleware) |
| `__enter__` / `__exit__` | `with obj:` | Context manager protocol (also see `contextlib.contextmanager`) |
| `super().method()` | Cooperative dispatch | Follows `Cls.mro()` (C3 linearization), **not** just direct parent |
| `isinstance(x, Proto)` | Runtime Protocol check | Works only if Protocol is decorated with `@runtime_checkable` |

## 3. Syntax Examples with Expected Outputs

### `@dataclass(slots=True, frozen=True)` + `__post_init__` + `StrEnum` (3.11+)

```python
from dataclasses import dataclass, field
from enum import StrEnum, auto

class TaskType(StrEnum):
    CLASSIFY = auto()  # "classify"
    EMBED = auto()     # "embed"

@dataclass(slots=True, frozen=True, kw_only=True)
class RunConfig:
    model: str
    task: TaskType = TaskType.EMBED
    lr: float = 1e-3
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.lr <= 0:
            raise ValueError(f"lr must be positive, got {self.lr}")

cfg = RunConfig(model="mini-lm", task=TaskType.CLASSIFY, tags=("v1", "fp16"))
print(cfg)
print(cfg.task == "classify", hash(cfg) == hash(cfg))
```

```text
RunConfig(model='mini-lm', task=<TaskType.CLASSIFY: 'classify'>, lr=0.001, tags=('v1', 'fp16'))
True True
```

### Cooperative Multiple Inheritance & MRO

```python
class Base:
    def run(self) -> list[str]:
        return ["Base"]

class LogMixin(Base):
    def run(self) -> list[str]:
        return ["LogMixin"] + super().run()

class AuthMixin(Base):
    def run(self) -> list[str]:
        return ["AuthMixin"] + super().run()

class Service(AuthMixin, LogMixin):
    def run(self) -> list[str]:
        return ["Service"] + super().run()

print([c.__name__ for c in Service.mro()])
print(Service().run())
```

```text
['Service', 'AuthMixin', 'LogMixin', 'Base', 'object']
['Service', 'AuthMixin', 'LogMixin', 'Base']
```

### `__init_subclass__` Plugin Registry (Metaclass-Free!)

```python
class Metric:
    registry: dict[str, type["Metric"]] = {}

    def __init_subclass__(cls, name: str, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        Metric.registry[name] = cls

class Accuracy(Metric, name="acc"):
    pass

class F1Score(Metric, name="f1"):
    pass

print(list(Metric.registry.keys()))
```

```text
['acc', 'f1']
```

## 4. Practical Real-World Examples

### Structural Subtyping (`Protocol`) for Pluggable RAG Vector Stores

```python
from typing import Protocol, runtime_checkable

@runtime_checkable
class VectorStore(Protocol):
    def search(self, query: str, k: int = 3) -> list[str]: ...

class InMemoryStore:  # Note: does NOT inherit from VectorStore
    def __init__(self, docs: list[str]) -> None:
        self._docs = docs

    def search(self, query: str, k: int = 3) -> list[str]:
        q = query.lower()
        return [d for d in self._docs if q in d.lower()][:k]

def retrieve(store: VectorStore, query: str) -> list[str]:
    return store.search(query, k=2)

store = InMemoryStore(["Python slots guide", "Asyncio tasks", "Python typing"])
print(isinstance(store, VectorStore))
print(retrieve(store, "python"))
```

```text
True
['Python slots guide', 'Python typing']
```

### Fluent Query/Pipeline Builder Typed with `typing.Self` (Python 3.11+)

```python
from typing import Self

class QueryBuilder:
    def __init__(self, table: str) -> None:
        self._table = table
        self._filters: list[str] = []
        self._limit: int | None = None

    def where(self, cond: str) -> Self:
        self._filters.append(cond)
        return self

    def limit(self, n: int) -> Self:
        self._limit = n
        return self

    def build(self) -> str:
        sql = f"SELECT * FROM {self._table}"
        if self._filters:
            sql += " WHERE " + " AND ".join(self._filters)
        if self._limit is not None:
            sql += f" LIMIT {self._limit}"
        return sql

print(QueryBuilder("runs").where("acc > 0.9").where("active = 1").limit(5).build())
```

```text
SELECT * FROM runs WHERE acc > 0.9 AND active = 1 LIMIT 5
```

### Stateful Callable Transform (ML Preprocessing / Rate Scorer)

```python
class StandardScaler:
    def __init__(self) -> None:
        self.mean = 0.0
        self.std = 1.0

    def fit(self, xs: list[float]) -> "StandardScaler":
        self.mean = sum(xs) / len(xs)
        var = sum((x - self.mean) ** 2 for x in xs) / len(xs)
        self.std = var ** 0.5 or 1.0
        return self

    def __call__(self, x: float) -> float:
        return round((x - self.mean) / self.std, 3)

    def __repr__(self) -> str:
        return f"StandardScaler(mean={self.mean:.2f}, std={self.std:.2f})"

scaler = StandardScaler().fit([10.0, 20.0, 30.0])
print(scaler, [scaler(v) for v in (10.0, 20.0, 30.0)])
```

```text
StandardScaler(mean=20.00, std=8.16) [-1.225, 0.0, 1.225]
```

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Fix | Why |
| --- | --- | --- |
| `class Box: items = []` (class attr) | Assign `self.items = []` in `__init__` | Class-level mutables are shared across **every** instance |
| `@dataclass` with `tags: list[str] = []` | `tags: list[str] = field(default_factory=list)` | Python raises `ValueError: mutable default` to prevent sharing |
| Defining `__eq__` without `__hash__` | Use `@dataclass(frozen=True)` or define `__hash__` | Custom `__eq__` disables hashing (`TypeError: unhashable type`) |
| Subclassing a `__slots__` class without `__slots__` | Define `__slots__ = (...)` on subclass too | Otherwise Python silently re-adds `__dict__`, losing memory savings |
| Calling `Parent.__init__(self)` in diamond inheritance | Use `super().__init__()` everywhere | Direct parent calls run shared base `__init__` twice |
| `@cached_property` on a class with `slots=True` (no `__dict__`) | Omit `slots=True` or use explicit `_cache` slot | `cached_property` writes directly into `self.__dict__` |
| Deep `if isinstance(x, Base)` hierarchy everywhere | Use `Protocol` + composition | Keeps modules decoupled and simplifies testing/mocking |
| Mutating state in `__eq__` or hashing mutable fields | Hash only immutable identity fields | Mutating a hashed key breaks `dict`/`set` invariants |

## 6. When to Use Each Method

| Need | Prefer | Avoid |
| --- | --- | --- |
| Data container / DTO / ML config | `@dataclass(slots=True, frozen=True)` | Hand-written `__init__` + `__repr__` + `__eq__` |
| Interface for third-party / duck-typed objects | `typing.Protocol` | Forcing inheritance from an `ABC` |
| Shared default implementation + enforced contract | `ABC` + `@abstractmethod` | Empty methods raising `NotImplementedError` lazily |
| String constants with type safety (3.11+) | `enum.StrEnum` | Raw magic strings |
| Millions of small objects in RAM | `__slots__` / `@dataclass(slots=True)` | Regular `__dict__`-backed classes |
| Auto-register subclasses / codecs / plugins | `__init_subclass__` | Custom metaclass (`type` subclass) |
| Alternative constructors (`from_json`, `from_env`) | `@classmethod` | Overloaded `__init__` with 6 optional args |
| Stateless utility grouped on a class | `@staticmethod` (or module function) | Method taking unused `self` |

## 7. Practice Exercises

1. **Easy — Immutable Hashable Point:** Create a frozen, slotted dataclass `Point(x: float, y: float)` with a `norm` `@property` and verify it works as a `dict` key.
   <details><summary>Solution</summary>

   ```python
   from dataclasses import dataclass
   import math

   @dataclass(frozen=True, slots=True)
   class Point:
       x: float
       y: float

       @property
       def norm(self) -> float:
           return math.hypot(self.x, self.y)

   p = Point(3.0, 4.0)
   cache = {p: p.norm}
   print(p.norm, cache[Point(3.0, 4.0)])  # 5.0 5.0
   ```
   </details>

2. **Easy — Validated Temperature Property:** Build a class `Temp` whose `.celsius` setter rejects values below `-273.15` and exposes a read-only `.kelvin` property.
   <details><summary>Solution</summary>

   ```python
   class Temp:
       def __init__(self, celsius: float) -> None:
           self.celsius = celsius  # goes through setter validation

       @property
       def celsius(self) -> float:
           return self._c

       @celsius.setter
       def celsius(self, value: float) -> None:
           if value < -273.15:
               raise ValueError("Below absolute zero")
           self._c = value

       @property
       def kelvin(self) -> float:
           return round(self._c + 273.15, 2)

   t = Temp(25.0)
   print(t.celsius, t.kelvin)  # 25.0 298.15
   ```
   </details>

3. **Medium — Ordering Version Objects:** Implement `SemVer(major, minor, patch)` using `@dataclass(frozen=True, order=True, slots=True)` and test sorting.
   <details><summary>Solution</summary>

   ```python
   from dataclasses import dataclass

   @dataclass(frozen=True, order=True, slots=True)
   class SemVer:
       major: int
       minor: int
       patch: int

       def __str__(self) -> str:
           return f"{self.major}.{self.minor}.{self.patch}"

   versions = [SemVer(2, 0, 0), SemVer(1, 10, 0), SemVer(1, 2, 9)]
   print([str(v) for v in sorted(versions)])  # ['1.2.9', '1.10.0', '2.0.0']
   ```
   </details>

4. **Medium — Enforce Contract via `ABC` vs `Protocol`:** Write a `Tokenizer(Protocol)` with `encode(text: str) -> list[int]` and a concrete `CharTokenizer` that does not inherit from `Tokenizer`.
   <details><summary>Solution</summary>

   ```python
   from typing import Protocol

   class Tokenizer(Protocol):
       def encode(self, text: str) -> list[int]: ...

   class CharTokenizer:
       def encode(self, text: str) -> list[int]:
           return [ord(ch) for ch in text]

   def token_count(tok: Tokenizer, text: str) -> int:
       return len(tok.encode(text))

   print(token_count(CharTokenizer(), "abc"))  # 3
   ```
   </details>

5. **Advanced — Safe Frozen Dataclass Derived Field:** Create a frozen dataclass `Span(start: int, end: int)` that validates `end >= start` and caches `length` in `__post_init__` using `object.__setattr__`.
   <details><summary>Solution</summary>

   ```python
   from dataclasses import dataclass, field

   @dataclass(frozen=True, slots=True)
   class Span:
       start: int
       end: int
       length: int = field(init=False)

       def __post_init__(self) -> None:
           if self.end < self.start:
               raise ValueError("end must be >= start")
           object.__setattr__(self, "length", self.end - self.start)

   s = Span(4, 10)
   print(s, s.length)  # Span(start=4, end=10, length=6) 6
   ```
   </details>

6. **Advanced — Lightweight Singleton / Flyweight via `__new__`:** Implement a `ModelHandle` that reuses the same instance for identical `model_name` keys (flyweight pattern) without re-running initialization logic.
   <details><summary>Solution</summary>

   ```python
   class ModelHandle:
       _pool: dict[str, "ModelHandle"] = {}

       def __new__(cls, name: str) -> "ModelHandle":
           if name not in cls._pool:
               inst = super().__new__(cls)
               inst.name = name
               cls._pool[name] = inst
           return cls._pool[name]

   a = ModelHandle("bert-base")
   b = ModelHandle("bert-base")
   c = ModelHandle("gpt-mini")
   print(a is b, a is c, list(ModelHandle._pool))  # True False ['bert-base', 'gpt-mini']
   ```
   </details>

## 8. Quick Revision Summary

- Prefer `@dataclass(slots=True, frozen=True, kw_only=True)` for configs/DTOs; use `field(default_factory=...)` for mutable defaults.
- Custom `__eq__` sets `__hash__ = None`; keep hashed fields immutable.
- Use `Protocol` for structural duck-typed interfaces and `ABC` when sharing concrete base logic or enforcing instantiation checks.
- Always call `super()` cooperatively in multiple inheritance; dispatch follows `cls.mro()`.
- Use `StrEnum` and `typing.Self` (Python 3.11+) and `__init_subclass__` instead of metaclasses for simple registries.

## Related Notes

- [variables_and_data_types.md](./variables_and_data_types.md)
- [functions_and_lambda.md](./functions_and_lambda.md)
- [iterators_generators_decorators.md](./iterators_generators_decorators.md)
- [exception_handling.md](./exception_handling.md)
- [../07_Python_Utilities/typing.md](../07_Python_Utilities/typing.md)
- [../10_Quick_Revision/python_one_page_cheatsheet.md](../10_Quick_Revision/python_one_page_cheatsheet.md)
