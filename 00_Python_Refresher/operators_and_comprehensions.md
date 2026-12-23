# Operators and Comprehensions

Python operators cover more than arithmetic: short-circuiting logical operands, chained comparisons, dict merging (`|`), matrix multiplication (`@`), the walrus operator (`:=`), and `match`/`case` let you express control flow and data transforms cleanly. Comprehensions replace verbose accumulator loops with concise, C-optimized expressions.

> **Python 3.11+ note:** Structural pattern matching (`match`/`case`, 3.10+) supports sequence/mapping/class unpacking with `if` guards, and dict union `|`/`|=` (3.9+) replaces `{**a, **b}` for shallow merges. Python 3.11's specializing adaptive interpreter and fine-grained traceback carets make operator bugs (like `None + int` or missing keys in chained expressions) immediately pinpointable.

## 1. Important Syntax

| Category | Syntax | Notes |
| --- | --- | --- |
| Arithmetic | `+ - * / // % **` | `/` always returns `float`; `//` is **floor** division toward $-\infty$ |
| Matrix multiply | `A @ B`, `A @= B` | Invokes `__matmul__` (NumPy, PyTorch, custom linear algebra types) |
| Bitwise | `& \| ^ ~ << >>` | `~x == -(x + 1)`; also overloaded for `set` operations |
| Chained comparison | `0 <= idx < n` | Evaluated as `(0 <= idx) and (idx < n)` with `idx` evaluated **once** |
| Logical short-circuit | `a and b`, `a or b`, `not a` | Returns the **deciding operand**, not necessarily `bool` |
| Ternary expression | `x if cond else y` | Right-associative; only the chosen branch evaluates |
| Walrus operator | `(n := len(x)) > 0` | Assignment expression; cannot rebind loop variable directly in comprehension target |
| Dict merge / update | `d1 \| d2`, `d1 \|= d2` | Right-hand side wins on duplicate keys (3.9+, shallow copy for `\|`) |
| Star unpacking | `[*a, 0, *b]`, `{**d1, **d2}` | Works in literals, calls, and targets |
| List / Set / Dict comp | `[f(x) for x in it if p(x)]` | Set: `{f(x) for ...}`; Dict: `{k: v for ...}` |
| Comp with `if/else` | `[a if p(x) else b for x in it]` | Mapping `if/else` goes **before** `for`; filtering `if` goes **after** |
| Generator expression | `(f(x) for x in it if p(x))` | Lazy, $O(1)$ extra memory; single-pass iterator |
| `match` / `case` | `match obj: case {"k": v} if v > 0:` | Structural matching with capture, OR (`\|`), alias (`as`), star (`*_`) |

## 2. Commonly Used Operators & Precedence (High → Low)

| Priority | Operators | Gotcha |
| --- | --- | --- |
| 1 | `()`, `[]`, `.`, call `f()` | Highest binding |
| 2 | `**` | **Right-associative**: `2 ** 3 ** 2 == 512`, and `-2 ** 2 == -4` |
| 3 | `+x`, `-x`, `~x` | Unary minus binds looser than `**` |
| 4 | `*`, `@`, `/`, `//`, `%` | Left-associative |
| 5 | `+`, `-` | Left-associative |
| 6 | `<<`, `>>` | Shifts |
| 7 | `&`, then `^`, then `\|` | Tighter than `==`! Always parenthesize `(flags & MASK) == 0` |
| 8 | `in`, `not in`, `is`, `is not`, `<`, `<=`, `>`, `>=`, `!=`, `==` | All chain left-to-right |
| 9 | `not`, then `and`, then `or` | `a or b and c` means `a or (b and c)` |
| 10 | `if ... else ...` | Conditional expression |
| 11 | `:=` | Lowest expression operator; parenthesize in calls/conditions |

## 3. Syntax Examples with Expected Outputs

### Floor division, exponentiation, short-circuiting, and chaining

```python
print(-7 // 2, -7 % 2, divmod(-7, 2))   # floor toward -inf; remainder matches divisor sign
print(2 ** 3 ** 2, -2 ** 2, (-2) ** 2)

# Logical operators return operands, not bool
print("" or "fallback", "ok" and 42, 0 and 42)

# Chaining subtlety
print(1 < 2 < 3)
print(False == False in [False])  # (False == False) and (False in [False]) -> True!
```

```text
-4 1 (-4, 1)
512 -4 4
fallback 42 0
True
True
```

### Walrus operator, dict merge, and comprehensions

```python
scores = [0.2, 0.85, 0.4, 0.91]
# Filter AND keep transformed value without calling twice
high = [s for raw in scores if (s := round(raw * 100)) >= 80]
print(high)

# Nested comprehension: outer loop FIRST, inner loop SECOND (same as nested for-loops)
matrix = [[1, 2], [3, 4], [5, 6]]
flat = [val for row in matrix for val in row if val % 2 == 0]
print(flat)

# Conditional expression (before for) vs filter (after for)
labels = ["pos" if x > 0 else "non-pos" for x in (-1, 0, 2, -3)]
print(labels)

# Dict merge (Python 3.9+)
defaults = {"lr": 1e-3, "epochs": 10}
override = {"epochs": 30, "amp": True}
print(defaults | override)
```

```text
[85, 91]
[2, 4, 6]
['non-pos', 'non-pos', 'pos', 'non-pos']
{'lr': 0.001, 'epochs': 30, 'amp': True}
```

### Structural Pattern Matching (`match`/`case`, Python 3.10+)

```python
def handle_event(event: dict[str, object]) -> str:
    match event:
        case {"type": "login", "user": str(user)}:
            return f"login:{user}"
        case {"type": "metric", "name": name, "val": float() | int() as v} if v > 0.9:
            return f"ALERT {name}={v}"
        case {"type": "metric", "name": name, "val": v}:
            return f"ok {name}={v}"
        case {"type": "batch", "items": [first, *rest]}:
            return f"batch:{first}+{len(rest)}"
        case _:
            return "ignored"

events = [
    {"type": "login", "user": "sandeep"},
    {"type": "metric", "name": "gpu_mem", "val": 0.95},
    {"type": "metric", "name": "loss", "val": 0.12},
    {"type": "batch", "items": [10, 20, 30]},
]
print([handle_event(e) for e in events])
```

```text
['login:sandeep', 'ALERT gpu_mem=0.95', 'ok loss=0.12', 'batch:10+2']
```

## 4. Practical Real-World Examples

### Avoid Double Computation in Data/ML Filtering with `:=`

```python
def score_doc(doc: str) -> float:
    return round(len(set(doc.split())) / max(len(doc.split()), 1), 3)

docs = ["repeat repeat repeat", "diverse unique tokens here", "one two one"]
# score_doc runs ONCE per doc instead of twice
kept = [
    (doc, s)
    for doc in docs
    if (s := score_doc(doc)) >= 0.65
]
print(kept)
```

```text
[('diverse unique tokens here', 1.0), ('one two one', 0.667)]
```

### Bitmask Feature Flags & Permissions

```python
READ, WRITE, EXEC = 1 << 0, 1 << 1, 1 << 2
perms = READ | WRITE

print(f"bin={perms:03b}")
print("can_write:", bool(perms & WRITE))
print("can_exec:", (perms & EXEC) != 0)
perms ^= WRITE  # toggle write off
print(f"after_toggle={perms:03b}")
```

```text
bin=011
can_write: True
can_exec: False
after_toggle=001
```

### Custom `@` Matrix Multiplication Protocol (Minimal Vector/Matrix Hint)

```python
class Vec:
    def __init__(self, data: list[float]) -> None:
        self.data = data

    def __matmul__(self, other: "Vec") -> float:
        if len(self.data) != len(other.data):
            raise ValueError("Dimension mismatch")
        return sum(a * b for a, b in zip(self.data, other.data))

print(Vec([1.0, 2.0, 3.0]) @ Vec([4.0, 5.0, 6.0]))
```

```text
32.0
```

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Fix | Why |
| --- | --- | --- |
| `if x == 1 or 2:` | `if x in (1, 2):` | `or 2` is always truthy because `2` evaluates independently of `x == 1` |
| `cond and 0 or 5` (C-style ternary) | `0 if cond else 5` | When truthy branch is falsy (`0`, `""`, `[]`), `or` silently falls through to `5` |
| `[[0] * 3] * 3` | `[[0] * 3 for _ in range(3)]` | Outer `*` aliases the same inner row 3 times |
| `{k: [] for k in keys}` confused with `dict.fromkeys(keys, [])` | `{k: [] for k in keys}` | `dict.fromkeys(keys, [])` shares **one** list across every key |
| `-2 ** 2` expecting `4` | `(-2) ** 2` | `**` binds tighter than unary `-`, giving `-4` |
| `[x for row in mat for x in row]` order guessed backward | Read left-to-right like nested `for` loops | `for row in mat:` is outer, `for x in row:` is inner |
| Over-nested 3-level comprehension | Write a clean `for` loop or helper generator | Readability beats one-liner cleverness in reviews |
| `if n := len(x) > 0:` | `if (n := len(x)) > 0:` | Without parens, `n` binds to the **boolean** `len(x) > 0` |
| `case STATUS_OK:` where `STATUS_OK = 200` | `case status.OK:` (dotted name / enum) | Bare identifier in `case` is a **capture variable**, always matching! |
| `a \| b` expecting deep dict merge | Recursive merge helper | `\|` only performs a **shallow** top-level merge |

## 6. When to Use Each Method

| Need | Use | Avoid |
| --- | --- | --- |
| Build a small/medium list for reuse or indexing | List comprehension `[...]` | Empty list + `.append()` boilerplate |
| Feed `sum()`, `any()`, `all()`, `max()` | Generator expression `(...)` | List comprehension `[...]` (wastes RAM) |
| Deduplicate while transforming | Set comprehension `{...}` | `set([...])` (extra intermediate list) |
| Shallow merge configs returning new dict | `defaults \| override` | Mutating `defaults.update(override)` |
| Multi-shape event / AST / API dispatch | `match` / `case` | Long `isinstance` + `elif` chains |
| Avoid calling expensive function twice in filter/loop | Walrus `:=` | Calling `f(x)` in both `if` and output expr |
| Complex multi-statement transform with `try`/`except` | Regular `for` loop | Cramming side effects into comprehensions |

## 7. Practice Exercises

1. **Easy — Invert Bijection Dict:** Invert `{"a": 1, "b": 2, "c": 3}` to `{1: "a", 2: "b", 3: "c"}` using a comprehension.
   <details><summary>Solution</summary>

   ```python
   d = {"a": 1, "b": 2, "c": 3}
   inv = {v: k for k, v in d.items()}
   print(inv)  # {1: 'a', 2: 'b', 3: 'c'}
   ```
   </details>

2. **Easy — Matrix Transpose:** Transpose a 2D list `m = [[1, 2, 3], [4, 5, 6]]` with a comprehension (no NumPy).
   <details><summary>Solution</summary>

   ```python
   m = [[1, 2, 3], [4, 5, 6]]
   t = [[row[c] for row in m] for c in range(len(m[0]))]
   print(t)  # [[1, 4], [2, 5], [3, 6]]
   ```
   </details>

3. **Medium — `match`/`case` CLI Command Parser:** Parse `["train", "resnet", "--lr", "0.01"]`, `["eval", "ckpt.pt"]`, and `["quit"]` into structured action strings using sequence patterns.
   <details><summary>Solution</summary>

   ```python
   def parse_cmd(argv: list[str]) -> str:
       match argv:
           case ["train", model, "--lr", lr]:
               return f"TRAIN model={model} lr={float(lr)}"
           case ["eval", ckpt]:
               return f"EVAL ckpt={ckpt}"
           case ["quit" | "exit"]:
               return "EXIT"
           case [cmd, *rest]:
               return f"UNKNOWN cmd={cmd} args={rest}"
           case _:
               return "EMPTY"

   print([parse_cmd(c) for c in (
       ["train", "resnet", "--lr", "0.01"],
       ["eval", "ckpt.pt"],
       ["exit"],
       ["foo", "bar"],
   )])
   # ['TRAIN model=resnet lr=0.01', 'EVAL ckpt=ckpt.pt', 'EXIT', "UNKNOWN cmd=foo args=['bar']"]
   ```
   </details>

4. **Medium — Read Stream Until Sentinel with Walrus:** Given an iterator yielding integers, consume values using `:=` until `0` is encountered (excluding `0`).
   <details><summary>Solution</summary>

   ```python
   def take_until_zero(stream) -> list[int]:
       it = iter(stream)
       out: list[int] = []
       while (val := next(it, None)) is not None and val != 0:
           out.append(val)
       return out

   print(take_until_zero([3, 1, -2, 0, 9, 8]))  # [3, 1, -2]
   ```
   </details>

5. **Advanced — Deep Dict Merge Without Mutating Inputs:** Write `deep_merge(base: dict, override: dict) -> dict` merging nested dicts recursively while keeping `base | override` semantics for scalars and lists.
   <details><summary>Solution</summary>

   ```python
   def deep_merge(base: dict, override: dict) -> dict:
       out = base.copy()
       for k, v in override.items():
           if k in out and isinstance(out[k], dict) and isinstance(v, dict):
               out[k] = deep_merge(out[k], v)
           else:
               out[k] = v
       return out

   b = {"model": {"dim": 256, "heads": 4}, "lr": 1e-3}
   o = {"model": {"heads": 8}, "amp": True}
   print(deep_merge(b, o))
   # {'model': {'dim': 256, 'heads': 8}, 'lr': 0.001, 'amp': True}
   ```
   </details>

6. **Advanced — Power-of-Two & Single-Bit Checks:** Write `is_pow2(n: int) -> bool` and `clear_lowest_set_bit(n: int) -> int` using bitwise operators.
   <details><summary>Solution</summary>

   ```python
   def is_pow2(n: int) -> bool:
       return n > 0 and (n & (n - 1)) == 0

   def clear_lowest_set_bit(n: int) -> int:
       return n & (n - 1)

   print([(x, is_pow2(x)) for x in (0, 1, 2, 6, 16, -8)])
   # [(0, False), (1, True), (2, True), (6, False), (16, True), (-8, False)]
   print(bin(clear_lowest_set_bit(0b101100)))  # 0b101000
   ```
   </details>

## 8. Quick Revision Summary

- `/` always produces `float`; `//` floors toward $-\infty$; `**` is right-associative and tighter than unary `-`.
- `and` / `or` return the deciding operand; use `a if cond else b` for true ternaries.
- Parenthesize `(n := expr)` in comparisons and remember bare names in `match`/`case` **capture** rather than compare constants.
- Comprehensions: `[expr for x in it if filter]` (filter at end) vs `[a if cond else b for x in it]` (ternary at front).
- Use generator expressions `(...)` inside reduction calls (`sum`, `any`, `all`, `max`) to avoid allocating intermediate lists.

## Related Notes

- [variables_and_data_types.md](./variables_and_data_types.md)
- [strings.md](./strings.md)
- [iterators_generators_decorators.md](./iterators_generators_decorators.md)
- [../01_Python_Collections/lists.md](../01_Python_Collections/lists.md)
- [../10_Quick_Revision/python_one_page_cheatsheet.md](../10_Quick_Revision/python_one_page_cheatsheet.md)
