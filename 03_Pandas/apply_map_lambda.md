# `apply()`, `map()`, `lambda`, `transform()` & `pipe()`

> **Pandas 2.1+ / 3.0 Breaking Change:**
> - `DataFrame.applymap()` was **deprecated in Pandas 2.1** and **removed in Pandas 3.0**. Always use **`DataFrame.map()`** instead!
> - Before reaching for `.apply()` or `lambda`, ask: *"Can I do this with vectorized arithmetic, `np.where()`, `np.select()`, `.str`, or `.dt`?"* Vectorized operations are typically **20× to 100× faster**.

Understanding the exact contract of `apply()`, `Series.map()`, `DataFrame.map()`, `transform()`, `pipe()`, and vectorized NumPy/Pandas ops separates slow, brittle notebook code from production-ready ML preprocessing pipelines.

---

## 1. Important Syntax

### Exhaustive Comparison Matrix

| Method | Works On | Input Passed to `func` | Return Shape | Primary Use Case | Relative Speed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Vectorized ops** (`+`, `np.where`, `np.select`, `.str`, `.dt`) | Series / DataFrame | Entire C/Arrow buffer at once | Same shape | Arithmetic, conditionals, strings, dates | **1× (Baseline — Fastest!)** |
| **`Series.map(arg)`** | `Series` only | Dict / Series lookup, or **1 scalar** at a time | Same-length `Series` | Dictionary/lookup mapping (fastest for dicts!), simple 1-to-1 scalar map | Fast for dict; slow for Python lambda |
| **`DataFrame.map(func)`** *(replaces `applymap`)* | `DataFrame` only | **1 scalar cell** at a time | Same-shape `DataFrame` | Element-wise formatting/cleaning across every cell (rarely needed!) | Slow (nested Python loop over cells) |
| **`DataFrame.applymap(func)`** | ❌ **Deprecated 2.1 / Removed 3.0** | — | — | **DO NOT USE** — migrate to `DataFrame.map()` | — |
| **`Series.apply(func)`** | `Series` only | **1 scalar** at a time | `Series` (or `DataFrame` if func returns Series) | Complex custom scalar function with extra `*args`/`**kwargs` | Slow (Python loop over rows) |
| **`DataFrame.apply(func, axis=0)`** | `DataFrame` | **1 column `Series`** at a time | `Series` (or `DataFrame`) | Column-wise custom reductions / transforms | Medium (loops over #columns) |
| **`DataFrame.apply(func, axis=1)`** | `DataFrame` | **1 row `Series`** at a time | `Series` (or `DataFrame`) | Complex multi-column row logic **only when unvectorizable** | **Very Slow** (creates a Series per row!) |
| **`df.transform(func)` / `gb.transform(func)`** | `DataFrame` / `GroupBy` | Column / Group `Series` | **Strictly same shape/index** | Group z-scores, group-mean imputation, feature engineering | Fast for built-in string agg names (`"mean"`) |
| **`df.pipe(func, *args, **kwargs)`** | `DataFrame` / `Series` / `GroupBy` | The **entire object** | Whatever `func` returns | Clean, readable, modular method chaining | Zero overhead |

### Core Signatures

```python
s.map(arg, na_action=None)                          # na_action="ignore" skips NaN!
df.map(func, na_action=None, **kwargs)              # Pandas 2.1+ replacement for applymap()
s.apply(func, args=(), **kwargs)
df.apply(func, axis=0, raw=False, result_type=None) # raw=True passes 1D ndarray (faster!)
df.transform(func, axis=0)
df.pipe(func, *args, **kwargs)                      # or (func, "df_param_name")
```

### Benchmark Mindset Table (Rule of Thumb on 1M Rows)

| Approach | Typical Latency (1M numeric rows) | Why |
| :--- | :--- | :--- |
| Vectorized (`df["a"] + df["b"]`, `np.where`) | **~2–10 ms** | Tight compiled C / SIMD loops |
| `df.eval("a + b")` | **~5–15 ms** | Avoids intermediate array allocations on large expressions |
| `s.map(mapping_dict)` | **~15–40 ms** | Hash-table lookup implemented in Cython |
| `df.apply(func, axis=0, raw=True)` | **~20–100 ms** | Passes raw NumPy 1D arrays (if `func` is NumPy-vectorized) |
| `s.apply(lambda x: ...)` / `s.map(lambda x: ...)` | **~300–1,000 ms** | Python bytecode call per element |
| `df.apply(lambda row: ..., axis=1)` | **~8,000–30,000 ms** | Constructs 1,000,000 Python `Series` objects + index lookup per row! |

> *Numbers are order-of-magnitude mental benchmarks; exact timings depend on CPU, dtype, and function complexity.*

---

## 2. Commonly Used Methods & Functions

| Function | Signature Pattern | Key Pitfall / Tip |
| :--- | :--- | :--- |
| `np.where(cond, a, b)` | Binary vectorized if/else | Replaces `df.apply(lambda r: a if cond else b, axis=1)` |
| `np.select(conds, choices, default=...)` | Multi-branch vectorized if/elif/else | Keep all choices compatible dtypes (e.g., all `str` or all `float`) |
| `pd.cut()` / `pd.qcut()` | Numeric binning / quantile binning | Replaces custom bucket `lambda` functions |
| `s.map(dict)` | Label encoding / lookup mapping | **Unmapped values silently become `NaN`!** Chain `.fillna(s)` to keep them |
| `s.replace(dict)` | Value substitution | Keeps unmapped values unchanged (unlike `s.map(dict)`) |
| `df.map(func, na_action="ignore")` | Cell-wise formatting (e.g., rounding strings) | Replaces deprecated/removed `df.applymap()` |
| `df.apply(fn, raw=True)` | Faster NumPy-based column/row apply | Passes `np.ndarray` instead of constructing a `Series` |
| `gb.transform("mean")` | Group-level broadcast matching input length | Built-in names (`"mean"`, `"sum"`, `"std"`) run in Cython |
| `df.pipe(fn)` | Reusable pipeline step in method chains | Supports tuples `(fn, "data_arg")` when DataFrame isn't 1st param |

---

## 3. Syntax Examples with Expected Outputs

### 3.1 `Series.map()` (Dict vs Callable vs `na_action="ignore"`) vs `Series.replace()`

```python
import pandas as pd

status = pd.Series(["ok", "warn", "err", None, "unknown"])

# 1. Dict mapping — unmapped keys become NaN!
code_map = {"ok": 0, "warn": 1, "err": 2}
print("map(dict):\n", status.map(code_map))

# 2. replace(dict) — leaves unmapped values untouched
print("\nreplace(dict):\n", status.replace({"ok": "healthy", "err": "failed"}))

# 3. na_action="ignore" avoids crashing on None/NaN
print("\nmap(callable, ignore NA):\n", status.map(lambda s: s.upper(), na_action="ignore"))
```

**Expected Output:**
```text
map(dict):
 0    0.0
1    1.0
2    2.0
3    NaN
4    NaN
dtype: float64

replace(dict):
 0    healthy
1       warn
2     failed
3       None
4    unknown
dtype: object

map(callable, ignore NA):
 0         OK
1       WARN
2        ERR
3       None
4    UNKNOWN
dtype: object
```

### 3.2 `DataFrame.map()` (Pandas 2.1+ / 3.0 Replacement for `applymap()`)

```python
import pandas as pd

metrics = pd.DataFrame({
    "acc": [0.91234, 0.87654],
    "f1": [0.89112, None],
})

# ✅ Pandas 2.1+ / 3.0 standard (do NOT use deprecated/removed applymap!)
formatted = metrics.map(lambda x: f"{x:.1%}", na_action="ignore")
print(formatted)
```

**Expected Output:**
```text
     acc     f1
0  91.2%  89.1%
1  87.7%    NaN
```

### 3.3 `DataFrame.apply()` — `axis=0` (Columns) vs `axis=1` (Rows) & `raw=True`

```python
import pandas as pd
import numpy as np

df = pd.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]})

# axis=0: receives each column as a Series
col_range = df.apply(lambda col: col.max() - col.min(), axis=0)
print("Column range (axis=0):\n", col_range)

# axis=1: receives each row as a Series (avoid when vectorizable!)
row_weighted = df.apply(lambda row: 0.7 * row["a"] + 0.3 * row["b"], axis=1)
print("\nRow weighted (axis=1):\n", row_weighted)

# raw=True passes a NumPy array directly (much faster than Series creation)
row_l2 = df.apply(lambda arr: float(np.sqrt(np.sum(arr ** 2))), axis=1, raw=True)
print("\nRow L2 norm (raw=True):\n", row_l2.round(2))
```

**Expected Output:**
```text
Column range (axis=0):
 a     2
b    20
dtype: int64

Row weighted (axis=1):
 0     3.7
1     7.4
2    11.1
dtype: float64

Row L2 norm (raw=True):
 0    10.05
1    20.10
2    30.15
dtype: float64
```

### 3.4 Replacing Slow `apply(axis=1)` with Vectorized `np.where` / `np.select`

```python
import pandas as pd
import numpy as np

orders = pd.DataFrame({
    "amount": [50, 250, 800, 1200],
    "is_vip": [False, True, False, True],
})

# ❌ Slow: row-by-row apply
# orders["tier"] = orders.apply(
#     lambda r: "gold" if r["amount"] >= 1000 or r["is_vip"] else ("silver" if r["amount"] >= 200 else "bronze"),
#     axis=1,
# )

# ✅ Fast & clean: vectorized np.select
conditions = [
    (orders["amount"] >= 1000) | orders["is_vip"],
    orders["amount"] >= 200,
]
choices = ["gold", "silver"]
orders["tier"] = np.select(conditions, choices, default="bronze")
orders["discount"] = np.where(orders["tier"] == "gold", 0.20, 0.05)
print(orders)
```

**Expected Output:**
```text
   amount  is_vip    tier  discount
0      50   False  bronze      0.05
1     250    True    gold      0.20
2     800   False  silver      0.05
3    1200    True    gold      0.20
```

### 3.5 `transform()` vs `apply()` on `GroupBy`

| Aspect | `gb.transform()` | `gb.apply()` |
| :--- | :--- | :--- |
| **Output length** | Always equals `len(df)` (aligned to original index) | Any shape (reduced, expanded, or same) |
| **Input** | Each column Series of each group (one at a time) | Entire group DataFrame (can use multiple columns) |
| **Result assignment** | Directly assignable: `df["x"] = gb["y"].transform(...)` | Often produces a MultiIndex requiring `.reset_index()` |
| **Pandas 2.2+/3.0 note** | Safe & clean | Pass `include_groups=False` to avoid FutureWarning/removal |

```python
import pandas as pd

df = pd.DataFrame({
    "grp": ["A", "A", "B", "B"],
    "val": [10.0, 20.0, 100.0, 200.0],
})

# transform() aligns directly back to df's index!
df["grp_mean"] = df.groupby("grp")["val"].transform("mean")
df["centered"] = df["val"] - df["grp_mean"]
print(df)
```

**Expected Output:**
```text
  grp    val  grp_mean  centered
0   A   10.0      15.0      -5.0
1   A   20.0      15.0       5.0
2   B  100.0     150.0     -50.0
3   B  200.0     150.0      50.0
```

### 3.6 `pipe()` for Clean, Modular Method Chaining

```python
import pandas as pd

def drop_invalid(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df["price"] > 0].copy()

def add_tax(df: pd.DataFrame, rate: float = 0.18) -> pd.DataFrame:
    return df.assign(price_with_tax=(df["price"] * (1 + rate)).round(2))

raw = pd.DataFrame({"item": ["A", "B", "C"], "price": [100.0, -5.0, 200.0]})

clean = (
    raw
    .pipe(drop_invalid)
    .pipe(add_tax, rate=0.10)
    .reset_index(drop=True)
)
print(clean)
```

**Expected Output:**
```text
  item  price  price_with_tax
0    A  100.0           110.0
1    C  200.0           220.0
```

---

## 4. Practical Real-World Examples

### Example A: Production-Style ML Preprocessing Pipeline with `pipe()`

```python
import pandas as pd
import numpy as np

def standardize_cols(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=lambda c: c.strip().lower().replace(" ", "_"))

def encode_priority(df: pd.DataFrame) -> pd.DataFrame:
    prio_map = {"low": 0, "medium": 1, "high": 2}
    return df.assign(
        priority_code=df["priority"].str.lower().map(prio_map).fillna(-1).astype("int8")
    )

def add_risk_flag(df: pd.DataFrame, threshold: float = 500.0) -> pd.DataFrame:
    return df.assign(
        is_high_risk=np.where((df["amount"] > threshold) & (df["priority_code"] >= 1), 1, 0)
    )

raw_tickets = pd.DataFrame({
    " Priority ": ["High", "low", "Medium", "urgent"],
    "Amount": [900.0, 120.0, 600.0, 50.0],
})

features = (
    raw_tickets
    .pipe(standardize_cols)
    .pipe(encode_priority)
    .pipe(add_risk_flag, threshold=500.0)
)
print(features)
```

**Expected Output:**
```text
  priority  amount  priority_code  is_high_risk
0     High   900.0              2             1
1      low   120.0              0             0
2   Medium   600.0              1             1
3   urgent    50.0             -1             0
```

### Example B: When `apply()` IS Actually Justified

`apply()` is legitimate when calling an **external Python library / non-vectorizable object** that cannot be expressed in NumPy/Arrow:
1. Running a regex parser returning a complex nested `dict` or calling `json.loads()` on raw log strings.
2. Calling a pretrained NLP tokenizer / spaCy pipeline / custom Pydantic validator (though batching is even faster!).
3. Calling a custom domain function (e.g., complex tax-slab or graph traversal logic) on a **small** DataFrame (< 10k rows) where readability beats 5 ms of speed.

```python
import json
import pandas as pd

logs = pd.DataFrame({"payload": ['{"code": 200, "ms": 12}', '{"code": 500, "ms": 95}']})
parsed = pd.json_normalize(logs["payload"].map(json.loads))
print(parsed)
```

**Expected Output:**
```text
   code  ms
0   200  12
1   500  95
```

---

## 5. Common Mistakes & Solutions

| ❌ Mistake | Why It Breaks | ✅ Fix |
| :--- | :--- | :--- |
| **Using `df.applymap(func)`** | Deprecated in Pandas 2.1, **removed in Pandas 3.0** (`AttributeError`). | Use **`df.map(func)`**. |
| **`df.apply(lambda r: r["a"] + r["b"], axis=1)`** | 50×–100× slower than vectorized addition. | Use `df["a"] + df["b"]`. |
| **`s.map({"a": 1})` expecting `"b"` to stay `"b"`** | `map(dict)` converts all unmapped keys to **`NaN`**! | Use `s.replace({"a": 1})` or `s.map(d).fillna(s)`. |
| **Using `df.apply(fn)` returning a dict/list per row** | Produces a Series of objects instead of columns. | Wrap with `pd.DataFrame(res.tolist(), index=df.index)` or `pd.json_normalize(...)`. |
| **Forgetting `na_action="ignore"` with `map()`** | `lambda s: s.upper()` crashes with `AttributeError: 'float' object has no attribute 'upper'` on `NaN`. | Pass `na_action="ignore"` (or better, use `s.str.upper()`). |
| **Mutating `df` inside `df.apply()`** | Side effects are fragile and break under Copy-on-Write. | Keep functions pure: compute and return values; assign outside. |
| **Calling `df.groupby(g).apply(fn)` without `include_groups=False`** | Triggers `FutureWarning` in Pandas 2.2+ and changes behavior in 3.0. | Pass `include_groups=False` or use `transform()`/`agg()` when possible. |

---

## 6. When to Use Each Method

```text
Need element-wise / row-wise transformation?
├── Arithmetic, comparisons, if/else, strings, dates?
│   └── ✅ VECTORIZE (df["a"] + df["b"], np.where, np.select, .str, .dt)
├── Dictionary lookup / remapping on 1 Series?
│   ├── Unmapped -> NaN?   -> Series.map(dict)
│   └── Keep unmapped?     -> Series.replace(dict)
├── Group-level feature matching original df length?
│   └── ✅ groupby().transform("mean" / "std" / ...)
├── External non-vectorizable Python function (json.loads, custom parser)?
│   ├── On 1 Series?       -> Series.map(func, na_action="ignore")
│   ├── On every DF cell?  -> DataFrame.map(func, na_action="ignore")
│   └── On each row/col?   -> DataFrame.apply(func, axis=..., raw=True if numeric)
└── Composing reusable preprocessing steps?
    └── ✅ DataFrame.pipe(func, **kwargs)
```

---

## 7. Practice Exercises

### Easy
1. **Replace Deprecated `applymap`:** Convert every float cell in a DataFrame to a 2-decimal formatted string while keeping `NaN` untouched.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({"a": [1.234, None], "b": [5.678, 9.1]})
   print(df.map(lambda x: f"{x:.2f}", na_action="ignore"))
   ```
   </details>

2. **Dict Lookup Safety:** Map `{"S": 0, "M": 1, "L": 2}` onto `pd.Series(["S", "XL", "M"])` so `"XL"` becomes `-1` (int) instead of `NaN`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   s = pd.Series(["S", "XL", "M"])
   print(s.map({"S": 0, "M": 1, "L": 2}).fillna(-1).astype(int))
   ```
   </details>

### Medium
3. **Eliminate `apply(axis=1)`:** Rewrite `df.apply(lambda r: "high" if r["score"] >= 80 and r["att"] >= 0.75 else ("mid" if r["score"] >= 50 else "low"), axis=1)` using `np.select`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd
   import numpy as np

   df = pd.DataFrame({"score": [85, 90, 60, 30], "att": [0.9, 0.5, 0.8, 0.9]})
   conds = [(df["score"] >= 80) & (df["att"] >= 0.75), df["score"] >= 50]
   df["grade"] = np.select(conds, ["high", "mid"], default="low")
   print(df)
   ```
   </details>

4. **Group Z-Score with `transform()`:** Compute the within-group z-score `(x - mean) / std` for each row without merging back.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({"grp": ["A", "A", "B", "B"], "x": [10.0, 20.0, 100.0, 200.0]})
   g = df.groupby("grp")["x"]
   df["z"] = (df["x"] - g.transform("mean")) / g.transform("std")
   print(df)
   ```
   </details>

5. **Write a `pipe()` Chain:** Chain two functions—`clip_outliers(df, col, lo, hi)` and `log1p_col(df, col)`—on a DataFrame of skewed prices.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd
   import numpy as np

   def clip_outliers(df: pd.DataFrame, col: str, lo: float, hi: float) -> pd.DataFrame:
       return df.assign(**{col: df[col].clip(lo, hi)})

   def log1p_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
       return df.assign(**{f"{col}_log": np.log1p(df[col])})

   df = pd.DataFrame({"price": [-5.0, 10.0, 100.0, 9999.0]})
   out = df.pipe(clip_outliers, col="price", lo=0, hi=500).pipe(log1p_col, col="price")
   print(out)
   ```
   </details>

### Advanced
6. **Vectorized Custom Math vs `raw=True`:** Compute Euclidean distance of each row `(x, y, z)` from origin using `np.linalg.norm` via `apply(..., axis=1, raw=True)` AND compare with pure vectorized Pandas/NumPy arithmetic.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd
   import numpy as np

   df = pd.DataFrame({"x": [3.0, 0.0], "y": [4.0, 5.0], "z": [0.0, 12.0]})
   d_raw = df.apply(np.linalg.norm, axis=1, raw=True)
   d_vec = np.sqrt(df["x"] ** 2 + df["y"] ** 2 + df["z"] ** 2)
   # Or even cleaner across arbitrary numeric cols:
   d_np = np.linalg.norm(df.to_numpy(), axis=1)
   assert np.allclose(d_raw, d_vec) and np.allclose(d_vec, d_np)
   print(d_np)  # [5., 13.]
   ```
   </details>

7. **Safe JSON Log Expansion:** Expand a column of JSON strings where some rows are `None` or malformed JSON without crashing.
   <details><summary>Solution</summary>

   ```python
   import json
   import pandas as pd

   def safe_load(s):
       try:
           return json.loads(s) if isinstance(s, str) else {}
       except json.JSONDecodeError:
           return {}

   df = pd.DataFrame({"raw": ['{"a": 1, "b": 2}', None, "INVALID", '{"a": 3}']})
   expanded = pd.json_normalize(df["raw"].map(safe_load)).set_index(df.index)
   print(pd.concat([df, expanded], axis=1))
   ```
   </details>

---

## 8. Quick Revision Summary

- **Vectorize first** (`np.where`, `np.select`, arithmetic, `.str`, `.dt`)—typically **20×–100× faster** than `apply`.
- **`DataFrame.map()`** replaces deprecated (2.1) / removed (3.0) **`DataFrame.applymap()`**.
- **`Series.map(dict)`** is fast but turns unmapped keys into `NaN`; use **`replace(dict)`** to preserve them.
- **`df.apply(axis=1)`** is the slowest common Pandas pattern; use **`raw=True`** if you must pass numeric rows to NumPy.
- Use **`groupby().transform()`** for group-level features aligned with the original DataFrame.
- Use **`pipe()`** to turn messy notebooks into modular, testable method chains.

## Related Notes

- [Adding, Updating & Deleting Columns](adding_updating_deleting.md)
- [GroupBy & Aggregation](groupby_and_aggregation.md)
- [String & DateTime Operations](string_and_datetime_operations.md)
- [Performance Optimization](performance_optimization.md)
- [Pandas Cheatsheet](pandas_cheatsheet.md)
- [NumPy Vectorization](../02_NumPy/array_operations.md)
- [ML Feature Engineering](../04_Machine_Learning/feature_engineering.md)
- [Pandas Practice Exercises](../09_Practice/pandas_exercises.md)
- [One-Page Pandas Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md)
