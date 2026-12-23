# Performance Optimization & Large Datasets

> **Pandas 2.x / 3.0 Note:**
> - **Copy-on-Write (CoW)** (optional in 2.x, **mandatory default in 3.0**) eliminates unnecessary defensive copies during indexing, filtering, and chaining—dramatically lowering peak RAM and speeding up pipelines.
> - **PyArrow-backed dtypes** (`dtype_backend="pyarrow"` in `read_csv`/`read_parquet`, and `StringDtype[pyarrow]`) cut string RAM by **2×–5×** and enable faster columnar I/O with predicate pushdown.

When a dataset grows from 10 MB to 5 GB, naive Pandas patterns (`iterrows()`, `apply(axis=1)`, adding columns in a loop, loading full CSVs as `float64`/`object`) turn 2-second jobs into out-of-memory (OOM) crashes. This guide covers high-leverage optimizations that typically yield **10×–100× speedups** and **50%–85% RAM savings**.

---

## 1. Important Syntax

### Performance Hierarchy (Iteration & Transformation)

| Approach | Relative Speed (1M Rows) | Why |
| :--- | :--- | :--- |
| **1. Vectorized Pandas / NumPy** (`+`, `np.where`, `.str`, `.dt`) | **~1× (Fastest)** | Compiled C / SIMD over contiguous buffers |
| **2. `df.eval()` / `df.query()`** | **~1×–2×** | Compiles expression via `numexpr`; avoids temp arrays on big frames |
| **3. `.to_numpy()` + NumPy / Numba** | **~0.5×–1×** | Zero Pandas index alignment overhead |
| **4. `df.apply(fn, raw=True)`** | **~5×–15×** | Passes raw ndarray slices (still loops in Python) |
| **5. `df.itertuples(index=False)`** | **~50×–100×** | Lightweight `namedtuple` per row (fastest Python row loop) |
| **6. `df.apply(fn, axis=1)`** | **~200×–500×** | Builds a full Pandas `Series` per row! |
| **7. `df.iterrows()`** | **~500×–1,000× (Slowest)** | Builds a full `Series` per row **and** can silently upcast dtypes! |

### Memory Optimization & Streaming Signatures

```python
# Exact RAM audit (ALWAYS pass deep=True for object/string cols!)
df.memory_usage(deep=True).sum() / (1024 ** 2)       # MB

# Downcast numeric dtypes safely
df["id"] = pd.to_numeric(df["id"], downcast="unsigned")   # or "integer"
df["x"] = pd.to_numeric(df["x"], downcast="float")        # float64 -> float32 (watch precision!)

# Low-cardinality strings -> category (massive RAM win!)
df["country"] = df["country"].astype("category")

# PyArrow strings (high-cardinality text)
df = pd.read_parquet("data.parquet", dtype_backend="pyarrow")

# Parquet column pruning + predicate pushdown (skip reading unused data from disk!)
df = pd.read_parquet(
    "events.parquet",
    columns=["user_id", "ts", "amount"],
    filters=[("year", "==", 2026), ("amount", ">", 0)],
)

# Streaming large CSVs in bounded RAM
chunks = pd.read_csv("huge.csv", usecols=["id", "val"], chunksize=250_000)

# Avoid fragmentation (build dict of Series, concat ONCE)
new_cols = {f"lag_{k}": df["y"].shift(k) for k in range(1, 25)}
df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

# Fast expression evaluation / filtering without intermediate copies
df.query("age >= 18 and country == 'IN'")
df.eval("ratio = revenue / (cost + 1e-9)", inplace=False)
```

---

## 2. Commonly Used Methods & Functions

| Technique | RAM Impact | Speed Impact | When to Use |
| :--- | :--- | :--- | :--- |
| `usecols=` / Parquet `columns=` | ↓↓ Huge | ↑↑ Huge | Almost every data load |
| Parquet `filters=` (predicate pushdown) | ↓↓ Huge | ↑↑ Huge | Reading subsets from partitioned/large Parquet |
| `category` dtype (low cardinality) | ↓↓ 80–95% | ↑ `groupby` / `merge` | Columns with `< ~5%` unique ratio |
| `StringDtype[pyarrow]` / `dtype_backend="pyarrow"` | ↓ 50–80% | ↑ `.str` & I/O | High-cardinality strings / Arrow interop |
| Downcast `int64→int32/16/8`, `float64→float32` | ↓ 50–87% | ↑ Cache locality | Large numeric tables & PyTorch (`float32`!) |
| `df.eval()` / `df.query()` | ↓ Avoids temp arrays | ↑ (for > ~100k rows) | Complex arithmetic/boolean masks |
| `chunksize=` streaming | ↓ Bounded RAM | Neutral | CSVs larger than RAM (filter/aggregate per chunk) |
| `pd.concat` once vs loop column inserts | ↓ Prevents fragmentation | ↑ Avoids `PerformanceWarning` | Creating 10s–100s of lag/rolling features |
| Switch to **Polars / DuckDB** | ↓↓ Streaming / zero-copy | ↑↑ Multi-threaded | Datasets > ~20–30% of available RAM |

---

## 3. Syntax Examples with Expected Outputs

### 3.1 Quantifying Memory Savings (`category` + Downcasting)

```python
import pandas as pd
import numpy as np

# 10,000 rows: naive dtypes
df = pd.DataFrame({
    "user_id": np.arange(10_000, dtype="int64"),         # 8 bytes/val -> 80,000 B
    "score": np.linspace(0, 1, 10_000, dtype="float64"), # 8 bytes/val -> 80,000 B
    "country": np.tile(["IN", "US", "UK", "DE"], 2500),  # Python str objects -> ~510 KB!
})
before_kb = df.memory_usage(deep=True).sum() / 1024

# Optimized dtypes
df_opt = df.copy()
df_opt["user_id"] = pd.to_numeric(df_opt["user_id"], downcast="unsigned")  # uint16 (2 B) -> 20,000 B
df_opt["score"] = df_opt["score"].astype("float32")                        # float32 (4 B) -> 40,000 B
df_opt["country"] = df_opt["country"].astype("category")                   # uint8 codes (1 B) -> ~10,400 B
after_kb = df_opt.memory_usage(deep=True).sum() / 1024

print("Optimized dtypes:\n", df_opt.dtypes)
print(f"\nBefore: {before_kb:.1f} KB -> After: {after_kb:.1f} KB ({after_kb/before_kb:.0%} of original)")
```

**Expected Output (approx. platform-dependent for Python object overhead):**
```text
Optimized dtypes:
 user_id      uint16
score       float32
country    category
dtype: object

Before: ~660 KB -> After: ~69 KB (~10% of original)
```

> **Note:** Exact `object` memory depends on Python version and pointer size (64-bit CPython stores ~51 bytes per short ASCII `str`). Notice how `category` collapses ~510 KB of strings into ~10 KB of `int8` codes + a 4-entry lookup table!

### 3.2 `query()` & `eval()` (Clean, Fast, Memory-Light)

```python
import pandas as pd

df = pd.DataFrame({
    "price": [100.0, 250.0, 50.0, 400.0],
    "qty": [2, 1, 5, 3],
    "region": ["IN", "US", "IN", "UK"],
})

min_total = 220.0
# Use @var to reference local Python variables inside query/eval!
high_val = (
    df.eval("total = price * qty")
      .query("region == 'IN' and total >= @min_total")
)
print(high_val)
```

**Expected Output:**
```text
   price  qty region  total
2   50.0    5     IN  250.0
```

### 3.3 Avoiding DataFrame Fragmentation (`PerformanceWarning`)

```python
import pandas as pd

df = pd.DataFrame({"y": [10, 20, 30, 40, 50]})

# ❌ Adding 50+ columns one by one in a loop fragments internal blocks:
# for k in range(1, 50):
#     df[f"lag_{k}"] = df["y"].shift(k)  # PerformanceWarning: DataFrame is highly fragmented!

# ✅ Build all new Series in a dict, attach ONCE via pd.concat:
lag_dict = {f"lag_{k}": df["y"].shift(k) for k in range(1, 4)}
df = pd.concat([df, pd.DataFrame(lag_dict, index=df.index)], axis=1)
print(df)
```

**Expected Output:**
```text
    y  lag_1  lag_2  lag_3
0  10    NaN    NaN    NaN
1  20   10.0    NaN    NaN
2  30   20.0   10.0    NaN
3  40   30.0   20.0   10.0
4  50   40.0   30.0   20.0
```

### 3.4 `itertuples()` vs `iterrows()` (When a Row Loop Is Unavoidable)

```python
import pandas as pd

df = pd.DataFrame({"a": [1, 2], "b": [3.5, 4.5]})

# ✅ Prefer itertuples (5–10× faster than iterrows AND preserves exact dtypes!)
total = sum(row.a + row.b for row in df.itertuples(index=False))
print("Sum via itertuples:", total)
```

**Expected Output:**
```text
Sum via itertuples: 11.0
```

---

## 4. Practical Real-World Examples

### Example A: Bounded-RAM Streaming Aggregation of a Multi-GB CSV

Never load a 10 GB CSV into a 16 GB laptop just to filter and aggregate! Stream with `chunksize=`, prune columns via `usecols=`, and combine compact per-chunk summaries.

```python
import io
import pandas as pd

# Simulated multi-chunk CSV stream
csv_data = """user_id,country,amount,unused_blob
1,IN,100,aaaa
2,US,200,bbbb
1,IN,50,cccc
3,IN,300,dddd
"""

def stream_country_totals(path_or_buf, chunksize: int = 2) -> pd.Series:
    partials = []
    reader = pd.read_csv(
        path_or_buf,
        usecols=["country", "amount"],
        dtype={"country": "category", "amount": "float32"},
        chunksize=chunksize,
    )
    for chunk in reader:
        # Filter & reduce BEFORE storing in memory
        filtered = chunk.loc[chunk["amount"] > 0]
        partials.append(filtered.groupby("country", observed=True)["amount"].sum())

    # Combine small partial Series and perform final rollup
    return pd.concat(partials).groupby(level=0, observed=True).sum()

print(stream_country_totals(io.StringIO(csv_data)))
```

**Expected Output:**
```text
country
IN    450.0
US    200.0
Name: amount, dtype: float32
```

### Example B: Copy-on-Write (CoW) Memory Benefit & Safe Chaining

In Pandas 2.x (with `pd.options.mode.copy_on_write = True`) and **mandatory in Pandas 3.0**:
- Slicing a DataFrame (`sub = df[["a", "b"]]`) is a **lazy zero-copy view** until one of them is actually mutated.
- You no longer need defensive `.copy()` everywhere just to silence `SettingWithCopyWarning`!
- **Chained assignment** (`df[df["a"] > 0]["b"] = 1`) **never mutates `df`**—use `.loc[cond, "b"] = 1` instead.

### Example C: When Pandas Hits RAM Limits — Polars & DuckDB Quick Reference

A good rule of thumb: **Pandas needs ~3×–5× the dataset's raw size in RAM** for joins, sorts, and `groupby`. When data exceeds ~20–30% of your machine's RAM, switch tools instead of fighting OOMs:

| Tool | Best For | Example One-Liner |
| :--- | :--- | :--- |
| **Pandas + PyArrow** | Up to ~1–5 GB, tight sklearn/PyTorch ecosystem | `pd.read_parquet("f.parquet", dtype_backend="pyarrow")` |
| **DuckDB** | Out-of-core SQL on multi-GB Parquet/CSV files directly from disk | `duckdb.sql("SELECT k, SUM(v) FROM 'huge/*.parquet' GROUP BY k").df()` |
| **Polars** | Fast multi-threaded Rust DataFrames + lazy query optimization | `pl.scan_parquet("huge.parquet").filter(pl.col("x") > 0).group_by("k").agg(pl.col("v").sum()).collect()` |

---

## 5. Common Mistakes & Solutions

| ❌ Mistake | Why It Breaks | ✅ Fix |
| :--- | :--- | :--- |
| **Calling `df.memory_usage()` without `deep=True`** | Reports only pointer sizes (8 B/cell) for `object` columns, hiding 90% of actual RAM! | Always call `df.memory_usage(deep=True)`. |
| **Downcasting `int64` IDs or `float64` coordinates blindly** | Integer overflow (`int8` caps at `127`) or precision loss (`float32` has ~7 decimal digits—bad for timestamps/GPS/finance!). | Use `pd.to_numeric(..., downcast=...)` for safe int ranges; keep `float64` for money/lat-lon/epoch seconds. |
| **Converting high-cardinality IDs/UUIDs to `category`** | Category table becomes as big as the column—**increases** RAM! | Only use `category` when `nunique / len(df) < 0.05` (approx. rule). |
| **Using `iterrows()` or `apply(axis=1)` on 1M+ rows** | 200×–1,000× slower than vectorization. | Vectorize (`np.where`, `.str`, `.dt`), or use `itertuples()` / `raw=True` as last resort. |
| **Calling `pd.concat` or assigning `df[col]` inside a loop** | $O(N^2)$ copies / fragmented DataFrame blocks. | Collect rows/chunks/columns in a `list` or `dict`, then `pd.concat()` **once**. |
| **Storing huge tabular datasets as `.csv`** | Slow text parsing, loses dtypes, 5×–10× larger on disk than Parquet. | Cache processed tables as **Parquet** (`compression="zstd"` or `"snappy"`). |
| **Using `df.query()` on tiny DataFrames (< 10k rows)** | Expression parsing overhead beats plain boolean indexing. | Use `df.loc[cond]` for small DataFrames; `query()` shines on > 100k rows. |

---

## 6. When to Use Each Optimization

| Bottleneck | First Move |
| :--- | :--- |
| Slow file loading & huge disk footprint | Convert CSV → **Parquet** + `columns=` + `filters=` |
| OOM / High RAM from strings | Low-cardinality → `category`; High-cardinality → `StringDtype[pyarrow]` |
| OOM / High RAM from numbers | Downcast ints safely; `float32` for ML tensors |
| Slow row-wise transformation | Vectorize (`np.where`, `np.select`, arithmetic, `.to_numpy()`) |
| `PerformanceWarning: DataFrame is highly fragmented` | Build dict of Series → single `pd.concat(..., axis=1)` |
| Dataset > 30% of available RAM | Stream with `chunksize=` or switch to **DuckDB / Polars** |

---

## 7. Practice Exercises

### Easy
1. **True Memory Check:** Compare `df.memory_usage().sum()` vs `df.memory_usage(deep=True).sum()` on a DataFrame with a string column of 10,000 repeated `"hello_world"` values.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({"s": ["hello_world"] * 10_000})
   print("Shallow:", df.memory_usage().sum(), "bytes")
   print("Deep:   ", df.memory_usage(deep=True).sum(), "bytes")
   ```
   </details>

2. **Safe Category Threshold:** Write a snippet that converts string/object columns to `category` **only if** unique ratio `< 0.05`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   def optimize_cats(df: pd.DataFrame, max_ratio: float = 0.05) -> pd.DataFrame:
       out = df.copy()
       for col in out.select_dtypes(include=["object", "string"]).columns:
           if out[col].nunique(dropna=True) / max(len(out), 1) < max_ratio:
               out[col] = out[col].astype("category")
       return out
   ```
   </details>

### Medium
3. **Eliminate Fragmentation:** Create 20 rolling-mean/lag columns cleanly without triggering `PerformanceWarning`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({"x": range(100)})
   feats = {f"lag_{k}": df["x"].shift(k) for k in range(1, 21)}
   df = pd.concat([df, pd.DataFrame(feats, index=df.index)], axis=1)
   print(df.shape)  # (100, 21)
   ```
   </details>

4. **Rewrite Slow `iterrows()` Sum:** Replace a loop computing `sum(row["a"] * row["b"] for _, row in df.iterrows() if row["flag"])` with a vectorized expression.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30], "flag": [True, False, True]})
   ans = (df.loc[df["flag"], "a"] * df.loc[df["flag"], "b"]).sum()
   print(ans)  # 100
   ```
   </details>

5. **Write a Safe Numeric Downcaster:** Write `downcast_df(df)` that downcasts integers to smallest signed/unsigned dtype and converts `float64` feature columns to `float32` while skipping columns listed in `exclude=`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   def downcast_df(df: pd.DataFrame, exclude: tuple[str, ...] = ()) -> pd.DataFrame:
       out = df.copy()
       for col in out.columns:
           if col in exclude:
               continue
           if pd.api.types.is_integer_dtype(out[col]):
               kind = "unsigned" if out[col].min() >= 0 else "integer"
               out[col] = pd.to_numeric(out[col], downcast=kind)
           elif pd.api.types.is_float_dtype(out[col]):
               out[col] = out[col].astype("float32")
       return out
   ```
   </details>

### Advanced
6. **Chunked Exact Mean:** Compute the exact global mean of column `"x"` over a CSV streamed with `chunksize=` **without** loading the entire file into RAM (remember: mean of chunk means is WRONG when chunk sizes differ!).
   <details><summary>Solution</summary>

   ```python
   import io
   import pandas as pd

   csv_buf = io.StringIO("x\n10\n20\n30\n40\n50\n")
   total_sum = 0.0
   total_cnt = 0
   for chunk in pd.read_csv(csv_buf, usecols=["x"], chunksize=2):
       s = chunk["x"].dropna()
       total_sum += float(s.sum())
       total_cnt += int(s.count())

   exact_mean = total_sum / total_cnt
   print("Exact mean:", exact_mean)  # 30.0
   ```
   </details>

7. **Memory-Efficient Feature Matrix for PyTorch:** Convert a mixed DataFrame into a contiguous `float32` NumPy array ready for `torch.from_numpy(...)`, verifying zero `NaN`/`Inf` values and minimal copy overhead.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import pandas as pd

   df = pd.DataFrame({"f1": [1.0, 2.0, 3.0], "f2": [4.0, 5.0, 6.0]})
   X = df.to_numpy(dtype=np.float32, na_value=0.0, copy=False)
   assert np.isfinite(X).all()
   print(X.dtype, X.shape, X.flags["C_CONTIGUOUS"])
   # tensor = torch.from_numpy(X)  # zero-copy share with CPU tensor!
   ```
   </details>

---

## 8. Quick Revision Summary

- **Measure first** with `df.memory_usage(deep=True)` and `%timeit`.
- **Save RAM fast:** Parquet `columns=`/`filters=`, `category` (low-card strings), `StringDtype[pyarrow]` (high-card strings), safe integer downcasting, `float32` for ML.
- **Speed ladder:** Vectorized / NumPy > `eval`/`query` > `apply(raw=True)` > `itertuples()` > `apply(axis=1)` > `iterrows()`.
- **Never** append/concat rows or assign many new columns inside loops—collect in a `list`/`dict`, then `pd.concat()` once.
- **Copy-on-Write** (default in 3.0) removes defensive `.copy()` bloat and kills silent chained-assignment bugs.
- When data outgrows Pandas RAM (> 20–30% of RAM), reach for **DuckDB** or **Polars**.

## Related Notes

- [Data Loading & Saving (CSV vs Parquet)](data_loading_and_saving.md)
- [Apply, Map & Lambda](apply_map_lambda.md)
- [Merge, Join & Concat](merge_join_concat.md)
- [String & DateTime Operations](string_and_datetime_operations.md)
- [Pandas Cheatsheet](pandas_cheatsheet.md)
- [NumPy Memory & Views](../02_NumPy/array_operations.md)
- [Pandas Practice Exercises](../09_Practice/pandas_exercises.md)
- [One-Page Pandas Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md)
