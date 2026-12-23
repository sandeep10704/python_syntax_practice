# Pandas 2.x / 3.0 One-Page Cheatsheet

> **5-minute interview & mid-project quick reference.** Covers **Pandas 2.x** and **3.0 defaults** (`import pandas as pd`).
> Deep dives: [03_Pandas](../03_Pandas/) · [02_NumPy](../02_NumPy/) · [04_Machine_Learning](../04_Machine_Learning/) · [Common Mistakes](common_python_mistakes.md)

---

## 1. I/O & Inspection

```python
df = pd.read_csv("data.csv", parse_dates=["ts"], usecols=["id", "ts", "val"])
df = pd.read_csv("big.csv", dtype_backend="pyarrow")   # faster + Arrow strings/nulls
df = pd.read_parquet("data.parquet")                  # preferred format for ML/analytics
df.to_parquet("out.parquet", index=False)
df.to_csv("out.csv", index=False)                     # avoid unnamed index col!

df.shape, df.columns.tolist(), df.dtypes
df.head(5), df.tail(5), df.sample(5, random_state=42)
df.info(memory_usage="deep")                          # true RAM usage incl. strings
df.describe(include="all")                            # numeric + categorical summary
df.isna().sum().sort_values(ascending=False)          # missing count per column
df.nunique()                                          # distinct values per column
```

---

## 2. Selection: `loc` vs `iloc`

| Feature | `df.loc[rows, cols]` (**Label**) | `df.iloc[rows, cols]` (**Integer Pos**) |
| :--- | :--- | :--- |
| Select by | Index labels / column names / bool mask | 0-based integer positions |
| Slice stop | **INCLUSIVE** (`loc[0:2]` → rows 0, 1, 2) | **EXCLUSIVE** (`iloc[0:2]` → rows 0, 1) |
| Single cell (fast) | `df.at[row_label, "col"]` | `df.iat[r, c]` |
| Column(s) | `df["col"]` (Series) / `df[["a", "b"]]` (DF) | `df.iloc[:, [0, 2]]` |

```python
df.loc[df["age"] > 30, ["name", "salary"]]            # ✅ filter + select + assign safely
df.loc[df["age"] > 30, "tier"] = "senior"             # ✅ NEVER df[mask]["tier"] = ...
```

---

## 3. Filtering: `query`, `isin`, `between`

```python
df[(df["age"] >= 25) & (df["city"].isin(["NYC", "SF"]))]   # use &, |, ~ + parens!
df[df["score"].between(0.7, 0.9, inclusive="both")]
df[df["email"].notna()]
df.query("age >= @min_age and city in ['NYC', 'SF'] and not is_bot")  # @ pulls Python var
df.filter(regex="^feat_")                                  # select columns by pattern
```

---

## 4. Cleaning, Nulls & Dtypes

```python
df = df.dropna(subset=["user_id"])
df = df.fillna({"age": df["age"].median(), "city": "unknown"})  # dict API (CoW-safe)
df["price"] = df["price"].ffill().bfill()                       # replaces fillna(method=...)
df = df.drop_duplicates(subset=["user_id"], keep="last")
df = df.rename(columns={"old": "new"}).drop(columns=["tmp"])
df["dt"] = pd.to_datetime(df["dt"], errors="coerce", utc=True)
df["amt"] = pd.to_numeric(df["amt"], errors="coerce")
df["status"] = df["status"].astype("category")
df = df.assign(log_amt=lambda d: np.log1p(d["amt"]))            # chainable new columns
df["label"] = np.where(df["score"] >= 0.5, "pos", "neg")        # fast conditional col
```

---

## 5. `groupby().agg()` vs `transform()`

| Method | Output Length | Use When |
| :--- | :--- | :--- |
| **`agg()`** | 1 row **per group** | Summary tables (mean, sum, count, nunique) |
| **`transform()`** | **Same as original `df`** | Group feature engineering (z-score, group mean fill, pct of group) |
| **`filter()`** | Subset of original rows | Keep only groups matching a condition |

```python
# Named aggregations -> clean flat column names
summary = df.groupby("dept", observed=True, as_index=False).agg(
    n_emp=("emp_id", "count"),
    avg_sal=("salary", "mean"),
    p90_sal=("salary", lambda s: s.quantile(0.9)),
)

# transform -> broadcasts group stat back onto every row
df["dept_avg"] = df.groupby("dept", observed=True)["salary"].transform("mean")
df["sal_z"] = (df["salary"] - df["dept_avg"]) / df.groupby("dept", observed=True)["salary"].transform("std")
df["age"] = df["age"].fillna(df.groupby("dept", observed=True)["age"].transform("median"))

# Keep groups with >= 5 rows
df_big = df.groupby("dept", observed=True).filter(lambda g: len(g) >= 5)
```

---

## 6. `merge` vs `join` vs `concat`

| Operation | Aligns On | Default Join | Typical Use |
| :--- | :--- | :---: | :--- |
| **`pd.merge(a, b, on=...)`** | Columns (SQL-style) | `inner` | Joining tables by keys |
| **`a.join(b)`** | Index (fast) | `left` | Joining DataFrames sharing an index |
| **`pd.concat([a, b], axis=0/1)`** | Stack rows (`0`) / cols (`1`) | `outer` | Appending shards or side-by-side blocks |

```python
# Always pass validate= in critical pipelines to catch accidental many-to-many blowups!
merged = pd.merge(
    orders, users, left_on="user_id", right_on="id",
    how="left", validate="m:1", indicator=True, suffixes=("_ord", "_usr"),
)
stacked = pd.concat([df1, df2], ignore_index=True)         # reset row index
asof = pd.merge_asof(trades.sort_values("ts"), quotes.sort_values("ts"), on="ts", direction="backward")
```

---

## 7. `apply` vs `map` vs Vectorized

| Pattern | Scope | Speed | Use When |
| :--- | :--- | :---: | :--- |
| **Vectorized / NumPy** (`df["a"] + df["b"]`, `np.where`, `.str`, `.dt`) | Column | ⚡ Fastest (C) | **Always first choice** |
| **`Series.map(dict_or_fn)`** | Elementwise (1D) | Fast (dict) / Med (fn) | Value lookup / remapping categories |
| **`DataFrame.map(fn)`** *(was `applymap`)* | Elementwise (2D) | Slow | Formatting every cell |
| **`df.apply(fn, axis=1)`** | Row-by-row Python | 🐢 Slowest | Last resort (multi-column complex logic) |

---

## 8. Sorting, Ranking & `value_counts`

```python
df.sort_values(["dept", "salary"], ascending=[True, False], na_position="last")
df.nlargest(10, "revenue")                                 # faster than full sort
df["rank"] = df.groupby("dept", observed=True)["salary"].rank(method="dense", ascending=False)
df["country"].value_counts(normalize=True, dropna=False)   # proportions incl. NaN
```

---

## 9. `.str`, `.dt`, Rolling & Resampling

```python
# Strings (null-safe)
df["clean"] = df["raw"].str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
df["has_py"] = df["text"].str.contains("python", case=False, na=False)
df[["first", "last"]] = df["name"].str.split(" ", n=1, expand=True)

# Datetimes
df["year"], df["dow"], df["month"] = df["ts"].dt.year, df["ts"].dt.dayofweek, df["ts"].dt.month
df["date_day"] = df["ts"].dt.floor("D")

# Window / time series (sort by ts first!)
df["roll_7d"] = df.groupby("id")["val"].transform(lambda s: s.rolling(7, min_periods=1).mean())
df["lag_1"] = df.groupby("id")["val"].shift(1)
df["pct_chg"] = df.groupby("id")["val"].pct_change()
monthly = df.set_index("ts").resample("ME")["sales"].sum() # "ME"/"QE"/"YE" (not "M"/"Q"/"Y"!)
```

---

## 10. Reshaping: `pivot_table`, `melt`, `explode`

```python
# Long -> Wide (handles duplicates via aggfunc)
piv = df.pivot_table(index="user", columns="month", values="spend", aggfunc="sum", fill_value=0)

# Wide -> Long (tidy)
long = df.melt(id_vars=["user"], value_vars=["jan", "feb"], var_name="month", value_name="spend")

# List column -> 1 row per element
flat = df.explode("tags", ignore_index=True)

# Cross-tabulation
pd.crosstab(df["actual"], df["pred"], normalize="index")
```

---

## 11. Memory Optimization Tips

- **Downcast numerics:** `float64 → float32`, `int64 → int32/int16/int8` (saves 50–87% RAM).
- **Use `category`:** for string columns with low cardinality (`nunique() / len(df) < 0.05`).
- **Load selectively:** `usecols=`, `dtype=`, `read_parquet` with `columns=`, or `chunksize=` for huge CSVs.
- **Avoid Python objects:** keep strings as Arrow/3.0 `str` dtype (`dtype_backend="pyarrow"`).

---

## 12. Pandas 2.x → 3.0 Breaking Changes

| Change in 3.0 (warned in 2.x) | Write This Instead |
| :--- | :--- |
| **Copy-on-Write (CoW) always ON** | `df.loc[mask, "c"] = v` (chained `df[mask]["c"] = v` **raises** `ChainedAssignmentError`!) |
| **`inplace=True` on column subsets fails/warns** | `df["c"] = df["c"].fillna(0)` or `df.fillna({"c": 0})` |
| **Default string dtype is `str` (PyArrow-backed)**, not `object` | `df.select_dtypes(include="str")` (check `pd.api.types.is_string_dtype`) |
| **`groupby(..., observed=True)` default for Categorical** | Always pass `observed=True` explicitly |
| **`applymap` removed** | `DataFrame.map(fn)` |
| **`fillna(method="ffill"/"bfill")` removed** | `s.ffill()` / `s.bfill()` |
| **`freq="M"`, `"Q"`, `"Y"` removed** | `"ME"`, `"QE"`, `"YE"` (month/quarter/year end) |
| **Silent downcasting in `replace`/`fillna` removed** | Cast explicitly with `.astype(...)` |

---

## 13. DataFrame → NumPy → PyTorch Snippet

```python
import numpy as np, torch

feature_cols = ["f1", "f2", "f3"]
# copy=True guarantees writable contiguous array (avoids PyTorch CoW/Arrow read-only warning!)
X_np = df[feature_cols].to_numpy(dtype=np.float32, copy=True)
y_np = df["target"].to_numpy(dtype=np.int64, copy=True)

X = torch.from_numpy(X_np)                # zero-copy tensor from writable float32 ndarray
y = torch.from_numpy(y_np)                # int64 (torch.long) for nn.CrossEntropyLoss
# For regression targets: y = torch.from_numpy(y_np).float().unsqueeze(1)
```
