# Variables and Data Types

Python is dynamically typed and strongly typed: variables are **references (names)** bound to heap-allocated objects, not typed memory boxes. Knowing mutability, identity vs. equality, numeric edge cases, and truthiness prevents subtle bugs in data pipelines, APIs, and ML code.

> **Python 3.11+ note:** Use structural pattern matching (`match`/`case`, 3.10+) for runtime type/shape branching, `f"{expr=}"` (3.8+) for quick debugging, and `typing.Self` / PEP 673 (3.11+) when annotating fluent APIs. Python 3.11 also added fine-grained error carets pointing at the exact failing operand in type errors.

## 1. Important Syntax

| Construct | Syntax | Behavior / Notes |
| --- | --- | --- |
| Assignment & unpacking | `a, *mid, b = [1, 2, 3, 4]` | `a=1, mid=[2, 3], b=4`; starred target is always a `list` |
| Annotated variable | `lr: float = 1e-3` | Stored in `__annotations__`; **not** enforced at runtime |
| Walrus assignment | `if (n := len(buf)) > 0:` | Binds and evaluates in a single expression (see [operators_and_comprehensions.md](./operators_and_comprehensions.md)) |
| Numeric literals | `1_000_000`, `0xFF`, `0b1010`, `0o755`, `3 + 4j` | Underscores improve readability; `complex` uses `j` |
| Special floats | `float("inf")`, `float("-inf")`, `float("nan")` | `nan != nan`; use `math.isnan()` / `math.isinf()` |
| Exact numeric types | `Decimal("0.1")`, `Fraction(1, 3)` | Avoid IEEE 754 binary rounding drift (pass strings to `Decimal`) |
| Binary types | `b"abc"`, `bytearray(b"abc")`, `memoryview(buf)` | `bytes` immutable; `bytearray` mutable; `memoryview` zero-copy slice |
| Identity vs. equality | `x is None`, `a == b` | `is` compares object identity (`id(a) == id(b)`); `==` invokes `__eq__` |
| Type checking | `isinstance(x, (int, float))` | Prefer over `type(x) is int` to respect subclasses; watch `bool` |
| Runtime type matching | `match val: case bool(): ... case int(): ...` | Put `bool()` **before** `int()` because `bool` subclasses `int` |
| Deletion | `del x` | Unbinds the name (removes ref); garbage collector frees when refcount hits 0 |

## 2. Commonly Used Methods & Functions

| Function / Method | Signature | Returns / Purpose |
| --- | --- | --- |
| `type(x)` | `type(obj)` | Exact runtime class of `obj` |
| `isinstance(x, cls)` | `isinstance(x, A \| B)` | `True` if `x` is instance of `cls` or subclass (union syntax 3.10+) |
| `issubclass(sub, cls)` | `issubclass(bool, int)` | `True` if `sub` inherits from `cls` |
| `id(x)` | `id(obj)` | Unique integer identity for `obj`'s lifetime (memory address in CPython) |
| `bool(x)` | `bool(val)` | Evaluates truthiness (`__bool__`, else `__len__`, else `True`) |
| `int(x, base=10)` | `int("ff", 16)` | Parses integer in given base; truncates floats toward zero |
| `float(x)` | `float("1e-4")` | Parses float (handles `"inf"`, `"-inf"`, `"nan"`) |
| `round(x, ndigits)` | `round(2.5)` | **Banker's rounding** (round half to even); `int` if `ndigits` omitted |
| `divmod(a, b)` | `divmod(17, 5)` | `(a // b, a % b)` tuple in one call |
| `math.isclose(a, b)` | `math.isclose(a, b, rel_tol=1e-9, abs_tol=0.0)` | Safe floating-point equality check |
| `int.bit_length()` / `bit_count()` | `(42).bit_length()`, `(42).bit_count()` | Bits needed / popcount of 1-bits (`bit_count` added in 3.10) |
| `float.is_integer()` | `(3.0).is_integer()` | `True` if float has zero fractional part |
| `copy.copy` / `deepcopy` | `deepcopy(obj)` | Shallow vs. recursive copy for nested mutable containers |
| `sys.getsizeof(x)` | `sys.getsizeof(obj)` | Shallow CPython object size in bytes (excludes referenced objects) |

## 3. Syntax Examples with Expected Outputs

### Reference binding, mutability, and `bool` as `int`

```python
a = [1, 2]
b = a
b.append(3)
print(a, a is b)

# bool subclasses int
print(issubclass(bool, int), isinstance(True, int))
print(True + True, int(False), {1: "int", True: "bool"})
```

```text
[1, 2, 3] True
True True
2 0 {1: 'bool'}
```

### Float precision, banker's rounding, and `Decimal`

```python
import math
from decimal import Decimal

x = 0.1 + 0.2
print(f"{x=}")
print(x == 0.3, math.isclose(x, 0.3))
print(Decimal("0.1") + Decimal("0.2") == Decimal("0.3"))
print(Decimal(0.1))  # float binary artifact leaked!

# Banker's rounding (half to even)
print([round(n) for n in (0.5, 1.5, 2.5, 3.5, 4.5)])

# NaN never equals itself
nan = float("nan")
print(nan == nan, math.isnan(nan))
```

```text
x=0.30000000000000004
False True
True
0.1000000000000000055511151231257827021181583404541015625
[0, 2, 2, 4, 4]
False True
```

### Truthiness, numeric bases, and `bytes` / `memoryview`

```python
samples = [0, 0.0, -0.0, "", "0", "False", [], {}, None, float("nan")]
print([(repr(v), bool(v)) for v in samples])

print(int("1010", 2), int("ff", 16), (0b101101).bit_count())

buf = bytearray(b"TENSOR")
view = memoryview(buf)
view[0:3] = b"NUM"  # zero-copy mutation
print(buf, bytes(view))
```

```text
[('0', False), ('0.0', False), ('-0.0', False), ("''", False), ("'0'", True), ("'False'", True), ('[]', False), ('{}', False), ('None', False), ('nan', True)]
10 255 4
bytearray(b'NUMSOR') b'NUMSOR'
```

### Starred unpacking & `match`/`case` type dispatch (Python 3.10+)

```python
def describe(val: object) -> str:
    match val:
        case None:
            return "missing"
        case bool() as flag:  # must precede int()
            return f"bool:{flag}"
        case int() as n:
            return f"int:{n}"
        case float() as f if f != f:
            return "nan"
        case float() as f:
            return f"float:{f:.2f}"
        case str() as s:
            return f"str({len(s)})"
        case _:
            return type(val).__name__

print([describe(v) for v in (None, True, 42, float("nan"), 3.14159, "ok", b"x")])
```

```text
['missing', 'bool:True', 'int:42', 'nan', 'float:3.14', 'str(2)', 'bytes']
```

## 4. Practical Real-World Examples

### ML Feature Normalization & Safe NaN/Bool Guarding

```python
import math

def to_numeric_feature(raw: object, default: float = 0.0) -> float:
    """Coerce heterogeneous JSON/CSV feature values safely without turning bools into 0/1 by accident."""
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        try:
            val = float(raw.strip())
        except ValueError:
            return default
    else:
        return default
    return default if (math.isnan(val) or math.isinf(val)) else val

batch = [42, "3.14", True, None, "bad", float("nan"), float("inf")]
print([to_numeric_feature(v, default=-1.0) for v in batch])
```

```text
[42.0, 3.14, -1.0, -1.0, -1.0, -1.0, -1.0]
```

### Exact Billing / Metric Aggregation with `Decimal`

```python
from decimal import Decimal, ROUND_HALF_UP

prices = ["19.99", "0.10", "0.20"]
subtotal = sum((Decimal(p) for p in prices), Decimal("0"))
tax = (subtotal * Decimal("0.18")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
print(f"{subtotal=}, {tax=}, total={subtotal + tax}")
```

```text
subtotal=Decimal('20.29'), tax=Decimal('3.65'), total=Decimal('23.94')
```

### Zero-Copy Binary Header Parsing (Model Weights / Network Frames)

```python
import struct

# Header: 4-byte magic, uint32 version, float32 scale (little-endian)
packet = struct.pack("<4sIf", b"GGUF", 3, 0.25) + b"\x01\x02\x03\x04"
mv = memoryview(packet)
magic, version, scale = struct.unpack("<4sIf", mv[:12])
payload = mv[12:]  # no byte copy made
print(magic, version, scale, list(payload))
```

```text
b'GGUF' 3 0.25 [1, 2, 3, 4]
```

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Fix | Why |
| --- | --- | --- |
| `x == None` / `x != None` | `x is None` / `x is not None` | Custom `__eq__` (e.g., NumPy arrays, pandas Series) breaks `== None` |
| `a is 1000` | `a == 1000` | Small-int interning (`-5..256`) is a CPython detail, not a language guarantee |
| `if isinstance(x, int): ... elif isinstance(x, bool): ...` | Check `bool` **first** | `bool` subclasses `int`, so the `bool` branch is unreachable |
| `if 0.1 + 0.2 == 0.3:` | `math.isclose(0.1 + 0.2, 0.3)` or `Decimal("0.1")` | IEEE 754 binary float representation error |
| `Decimal(0.1)` | `Decimal("0.1")` | Passing a float captures the binary approximation before `Decimal` sees it |
| `if val:` when `0` or `0.0` is valid | `if val is not None:` | `0`, `0.0`, `""`, `[]` are all falsy |
| `a = b = []` | `a, b = [], []` | Chained assignment binds both names to the **same** list object |
| `bool("False")` expecting `False` | `s.strip().lower() == "true"` | Any non-empty string is truthy |
| `int("3.14")` | `int(float("3.14"))` | `int()` rejects decimal-point strings with `ValueError` |
| `round(2.5)` expecting `3` | `Decimal("2.5").quantize(Decimal("1"), ROUND_HALF_UP)` | `round()` uses round-half-to-even (banker's rounding) |

## 6. When to Use Each Method

| Need | Prefer | Avoid |
| --- | --- | --- |
| Check for `None` or singleton sentinel | `x is None` / `x is _MISSING` | `x == None` |
| Check value equality of floats | `math.isclose(a, b, rel_tol=..., abs_tol=...)` | `a == b` |
| Currency / exact base-10 arithmetic | `Decimal("...")` | `float` |
| Exact rational math | `fractions.Fraction(p, q)` | `float` division |
| Large read-only / mutable binary slicing | `memoryview(buf)` | Repeated `buf[i:j]` copies |
| Runtime type check supporting subclasses | `isinstance(x, int \| float)` | `type(x) == int` |
| Exact class match (reject subclasses like `bool`) | `type(x) is int` | `isinstance(x, int)` alone |
| Deep copy nested mutable config dicts | `copy.deepcopy(cfg)` | `cfg.copy()` (shallow only) |
| Check for `NaN` | `math.isnan(x)` | `x == float("nan")` |

## 7. Practice Exercises

1. **Easy — Safe Boolean Parser:** Write `parse_bool(raw: object) -> bool | None` accepting `bool`, `"true"/"1"/"yes"`, `"false"/"0"/"no"` (case-insensitive, stripped), returning `None` for anything else. Reject `int` values other than `0`/`1`? Decide explicitly—actually reject `int` values that aren't `bool`!
   <details><summary>Solution</summary>

   ```python
   def parse_bool(raw: object) -> bool | None:
       if isinstance(raw, bool):
           return raw
       if isinstance(raw, str):
           s = raw.strip().lower()
           if s in {"true", "1", "yes"}:
               return True
           if s in {"false", "0", "no"}:
               return False
       return None

   print([parse_bool(v) for v in (True, False, " Yes ", "0", 1, "maybe", None)])
   # [True, False, True, False, None, None, None]
   ```
   </details>

2. **Easy — Exact Float-Safe Dict Key Check:** Explain and fix why `{1: "a", 1.0: "b", True: "c"}` has length `1` and value `"c"`.
   <details><summary>Solution</summary>

   ```python
   # Because 1 == 1.0 == True AND hash(1) == hash(1.0) == hash(True) == 1.
   # Python keeps the FIRST key object (1) and overwrites its value with the latest ('c').
   d = {1: "a", 1.0: "b", True: "c"}
   print(d, type(next(iter(d))))  # {1: 'c'} <class 'int'>

   # Fix if type distinction matters: key by (type(k), k)
   typed_d = {(type(k), k): v for k, v in [(1, "a"), (1.0, "b"), (True, "c")]}
   print(len(typed_d), typed_d)
   # 3 {(<class 'int'>, 1): 'a', (<class 'float'>, 1.0): 'b', (<class 'bool'>, True): 'c'}
   ```
   </details>

3. **Medium — Classify JSON Scalar Safely:** Using `match`/`case`, return `"null"`, `"bool"`, `"int"`, `"finite_float"`, `"nonfinite_float"`, `"str"`, or `"container"` for any Python object.
   <details><summary>Solution</summary>

   ```python
   import math

   def classify(x: object) -> str:
       match x:
           case None:
               return "null"
           case bool():
               return "bool"
           case int():
               return "int"
           case float() as f if math.isfinite(f):
               return "finite_float"
           case float():
               return "nonfinite_float"
           case str():
               return "str"
           case list() | dict() | tuple() | set():
               return "container"
           case _:
               return f"other:{type(x).__name__}"

   print([classify(v) for v in (None, False, 7, 1.5, float("inf"), "hi", [1])])
   # ['null', 'bool', 'int', 'finite_float', 'nonfinite_float', 'str', 'container']
   ```
   </details>

4. **Medium — Half-Up Rounding Helper:** Implement `round_half_up(val: str | int | float, places: int = 2) -> Decimal` avoiding float contamination when `val` is a `str`.
   <details><summary>Solution</summary>

   ```python
   from decimal import Decimal, ROUND_HALF_UP

   def round_half_up(val: str | int | float, places: int = 2) -> Decimal:
       d = val if isinstance(val, Decimal) else Decimal(str(val))
       quant = Decimal("1").scaleb(-places)  # e.g., Decimal('0.01') for places=2
       return d.quantize(quant, rounding=ROUND_HALF_UP)

   print(round_half_up("2.345", 2), round_half_up("2.5", 0), round_half_up(1.005, 2))
   # 2.35 3 1.01
   ```
   </details>

5. **Advanced — Detect Reference Cycles / Deep Alias Count:** Write `count_distinct_objects(obj)` that returns the count of unique mutable container objects reachable via `list`/`dict` references without infinite recursion on cycles.
   <details><summary>Solution</summary>

   ```python
   def count_distinct_objects(root: object) -> int:
       seen: set[int] = set()
       def dfs(x: object) -> None:
           if isinstance(x, (list, dict)):
               oid = id(x)
               if oid in seen:
                   return
               seen.add(oid)
               items = x.values() if isinstance(x, dict) else x
               for item in items:
                   dfs(item)
       dfs(root)
       return len(seen)

   shared = [1, 2]
   cyc: dict[str, object] = {"a": shared, "b": shared}
   cyc["self"] = cyc
   print(count_distinct_objects(cyc))  # 2 (cyc and shared)
   ```
   </details>

6. **Advanced — Zero-Copy Chunk View:** Given a `bytes` buffer of `N` little-endian `uint16` values, write a function returning a `list[memoryview]` of `k` non-copying byte windows (each aligned to 2-byte elements).
   <details><summary>Solution</summary>

   ```python
   import struct

   def split_u16_views(buf: bytes, chunk_elems: int) -> list[memoryview]:
       mv = memoryview(buf)
       if len(mv) % 2 != 0:
           raise ValueError("Buffer length must be a multiple of 2 bytes")
       step = chunk_elems * 2
       return [mv[i:i + step] for i in range(0, len(mv), step)]

   raw = struct.pack("<6H", 10, 20, 30, 40, 50, 60)
   views = split_u16_views(raw, 2)
   print([list(v.cast("H")) for v in views])
   # [[10, 20], [30, 40], [50, 60]]
   ```
   </details>

## 8. Quick Revision Summary

- Variables are **references to objects**; mutating an object affects every alias pointing to it.
- Use `is` only for singletons (`None`, custom `_SENTINEL`); use `==` for values, `math.isclose()` for floats, `Decimal("str")` for exact base-10.
- `bool` subclasses `int` (`True == 1`, `hash(True) == hash(1)`): always match/check `bool` before `int`.
- `round()` uses **banker's rounding** (half to even); `int()` truncates toward zero; `float("nan") != float("nan")`.
- Non-empty strings (`"0"`, `"False"`) and `NaN` are all truthy.
- `bytes` is immutable, `bytearray` is mutable, `memoryview` slices without copying.
- Container semantics (lists, dicts, sets, tuples) live in collections notes; static typing lives in typing notes.

## Related Notes

- [strings.md](./strings.md)
- [operators_and_comprehensions.md](./operators_and_comprehensions.md)
- [functions_and_lambda.md](./functions_and_lambda.md)
- [oop.md](./oop.md)
- [../01_Python_Collections/lists.md](../01_Python_Collections/lists.md)
- [../07_Python_Utilities/typing.md](../07_Python_Utilities/typing.md)
- [../10_Quick_Revision/python_one_page_cheatsheet.md](../10_Quick_Revision/python_one_page_cheatsheet.md)
