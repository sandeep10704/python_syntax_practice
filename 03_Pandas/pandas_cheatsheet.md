# Pandas 2.x / 3.0 High-Signal Cheatsheet

Dense, copy-pasteable reference for EDA, data cleaning, reshaping, joins, time-series, Pandas 2.x→3.0 migration, and ML/PyTorch handoff.

```python
import numpy as np
import pandas as pd
```

---

## 1. EDA Checklist (First 60 Seconds on Any Dataset)

```python
df.shape                                      # (rows, cols)
df.info(memory_usage="deep")                  # dtypes, non-null counts, TRUE RAM
df.head(5); df.tail(5); df.sample(5, random_state=42)
df.describe(include="number").T               # numeric summary
df.describe(include=["object", "string", "category"]).T
df.isna().mean().sort_values(ascending=False) # null fraction per col
df.nunique(dropna=False).sort_values()        # cardinality / ID detector
df.duplicated().sum()                         # exact duplicate rows
df["target"].value_counts(normalize=True, dropna=False)  # class balance
```

---

## 2. Cleaning Checklist

```python
df = (
    df.rename(columns=lambda c: c.strip().lower().replace(" ", "_"))
      .drop_duplicates()
      .assign(
          ts=lambda d: pd.to_datetime(d["ts"], format="%Y-%m-%d", errors="coerce"),
          city=lambda d: d["city"].astype("string").str.strip().str.lower(),
          amount=lambda d: pd.to_numeric(d["amount"], errors="coerce"),
      )
      .loc[lambda d: d["amount"].notna() & (d["amount"] >= 0)]
      .reset_index(drop=True)
)
```

- Missing fill (modern API): `df["x"].ffill()`, `df["x"].bfill()`, `df.fillna({"x": 0})`, `df.dropna(subset=["id"])`.
- Keep latest record per entity: `df.sort_values("ts").drop_duplicates("user_id", keep="last")`.
- Validate keys before join: `assert df["id"].notna().all() and df["id"].is_unique`.

---

## 3. Core API Quick Table

| Task | Idiom |
| :--- | :--- |
| Load Parquet (fast + pruned) | `pd.read_parquet("f.parquet", columns=[...], filters=[("yr", "==", 2026)])` |
| Save Parquet | `df.to_parquet("f.parquet", index=False, compression="zstd")` |
| Load CSV (safe + typed) | `pd.read_csv("f.csv", usecols=[...], dtype={...}, parse_dates=["ts"])` |
| Conditional new col | `np.where(cond, a, b)` / `np.select([c1, c2], [v1, v2], default=v3)` |
| Multi-step assign | `df.assign(a=lambda d: d.x * 2, b=lambda d: d.a + 1)` |
| Filter (compound) | `df.loc[(df["a"] > 0) & (df["b"].isin(["x", "y"]))]` |
| Fast filter (big DF) | `df.query("a > 0 and b in @allowed")` |
| Top-K / Bottom-K | `df.nlargest(10, "score", keep="all")` / `df.nsmallest(5, "loss")` |
| Group named agg | `df.groupby("k", observed=True).agg(mu=("x", "mean"), n=("x", "size"))` |
| Rank (SQL window) | `df.groupby("g")["x"].rank(method="dense", ascending=False)` (`min`=`RANK`, `first`=`ROW_NUMBER`) |
| Pivot + totals | `df.pivot_table(index="r", columns="c", values="v", aggfunc="sum", fill_value=0, margins=True, observed=True)` |
| Flatten MultiIndex cols | `df.columns = [f"{a}_{b}" for a, b in df.columns]` |
| Wide → Long | `pd.melt(df, id_vars=["id"], var_name="var", value_name="val")` |
| Explode paired lists | `df.explode(["items", "qty"], ignore_index=True)` |
| Regex parse into cols | `df["s"].str.extract(r"(?P<k>[A-Z]+)-(?P<n>\d+)")` |
| Literal replace | `df["s"].str.replace(".", "", regex=False)` |
| Contains mask (NA-safe) | `df["s"].str.contains("pat", na=False)` |
| Duration (days safe!) | `(df["t2"] - df["t1"]).dt.total_seconds() / 3600` |
| Time-series resample | `df.resample("1h", on="ts")["y"].sum()` (aliases: `"h"`, `"min"`, `"s"`, `"ME"`, `"QE"`, `"YE"`) |
| Leakage-free rolling | `df.groupby("id")["y"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())` |
| Audit RAM | `df.memory_usage(deep=True).sum() / 1024**2` |

---

## 4. `loc` vs `iloc`

| Feature | `.loc[row_label, col_label]` | `.iloc[row_pos, col_pos]` |
| :--- | :--- | :--- |
| Indexes by | **Labels** (names) | **Integer positions** (`0..N-1`) |
| Slice endpoint `a:b` | **Inclusive** of `b`! | **Exclusive** of `b` (standard Python) |
| Boolean masks | Yes (`df.loc[mask, ["a", "b"]]`) | Array/list only (not aligned Series) |
| Safe mutation | `df.loc[cond, "col"] = val` | `df.iloc[0, 2] = val` |

> Never write `df[cond]["col"] = val` (fails under Copy-on-Write / raises `ChainedAssignmentError` in 3.0).

---

## 5. `merge()` vs `join()` vs `concat()` vs `merge_asof()`

| Function | Default `how` | Joins On | Multi-DF? | Key Flags |
| :--- | :--- | :--- | :--- | :--- |
| `pd.merge(a, b, ...)` | `"inner"` | Columns (or index) | 2 | `on=`, `left_on=`/`right_on=`, `validate="m:1"`, `indicator=True`, `suffixes=` |
| `a.join(b, ...)` | `"left"` | Index (or `a[on]`→`b.index`) | Yes | `lsuffix=`, `rsuffix=` |
| `pd.concat([...])` | `join="outer"` | Stack rows (`axis=0`) / align cols (`axis=1`) | Yes | `ignore_index=True`, `keys=` |
| `pd.merge_asof(a, b)` | left-like | Nearest sorted key | 2 | `on=`, `by=`, `direction="backward"`, `tolerance=` |

- **Anti-join:** `pd.merge(a, b[["k"]], on="k", how="left", indicator=True).query("_merge == 'left_only'")`.
- **Golden rule:** Always pass `validate="m:1"` or `"1:1"` on merges, and never `pd.concat()` inside a loop.

---

## 6. `apply()` vs `map()` vs Vectorized

| Method | Input | Speed | Use For |
| :--- | :--- | :--- | :--- |
| Vectorized (`+`, `np.where`, `.str`, `.dt`) | Whole buffer | **Fastest** | Arithmetic, branching, strings, dates |
| `Series.map(dict)` | Hash lookup | Fast | Mapping dict (unmapped → **`NaN`**; use `.replace(dict)` to keep) |
| `Series.map(fn, na_action="ignore")` | 1 scalar | Slow | Non-vectorizable Python fn (`json.loads`) |
| `DataFrame.map(fn, na_action="ignore")` | 1 cell | Slow | Replaces deprecated/removed `applymap()` |
| `DataFrame.apply(fn, axis=0\|1, raw=...)` | Col/Row Series (or ndarray if `raw=True`) | Slow (`axis=1`) | Last-resort custom logic |
| `df.pipe(fn, **kw)` | Whole DF | Zero overhead | Clean modular method chaining |

---

## 7. `agg()` vs `transform()` vs `filter()` (GroupBy)

| Method | Output Shape | Typical Use |
| :--- | :--- | :--- |
| `gb.agg(...)` | 1 row **per group** | Summary tables, aggregations |
| `gb.transform(...)` | **Same length** as original DF | Group mean imputation, z-scores, ranks |
| `gb.filter(fn)` | Subset of original rows | Keep only groups meeting condition (e.g., `len(g) >= 5`) |

---

## 8. Pandas 2.x → 3.0 Breaking Changes Cheat Table

| Legacy Pattern (1.x / early 2.x) | Status in 2.x / 3.0 | Modern Replacement |
| :--- | :--- | :--- |
| `df.append(other)` | **Removed in 2.0** | `pd.concat([df, other], ignore_index=True)` |
| `df.iteritems()` | **Removed in 2.0** | `df.items()` |
| `df.applymap(fn)` | Deprecated 2.1, **removed 3.0** | `df.map(fn)` |
| `df.fillna(method="ffill" \| "bfill")` | Deprecated 2.1, **removed 3.0** | `df.ffill()` / `df.bfill()` |
| `groupby(..., observed=False)` default | Deprecated 2.1, **`True` default in 3.0** | Pass `observed=True` explicitly |
| Chained assignment `df[c]["x"] = v` | **CoW mandatory in 3.0** (raises/no-op) | `df.loc[c, "x"] = v` |
| Strings as `object` dtype | **`str` / `StringDtype` default in 3.0** | Explicit `"string"` or `"string[pyarrow]"` |
| `infer_datetime_format=True` | Deprecated/removed | Explicit `format=` / `"ISO8601"` / `"mixed"` |
| Freq aliases `"H"`, `"T"`, `"S"`, `"M"`, `"Q"`, `"Y"` | Deprecated 2.2+, removed 3.0 | `"h"`, `"min"`, `"s"`, `"ME"`, `"QE"`, `"YE"` |
| `df.stack()` legacy behavior | Deprecated | `df.stack(future_stack=True)` |
| `groupby.apply(fn)` includes group cols | Deprecated 2.2+ | Pass `include_groups=False` |
| `pd.get_dummies()` returns `uint8` | Changed to **`bool`** in 2.0 | Pass `dtype=int` if integers needed |
| `df.replace()` silent downcasting | Deprecated 2.2+, removed 3.0 | Cast explicitly with `.astype()` |

---

## 9. ML DataFrame → NumPy / PyTorch Handoff

```python
import numpy as np
import pandas as pd
# import torch
# from torch.utils.data import TensorDataset, DataLoader

def df_to_numpy(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    target_dtype=np.float32,   # np.int64 for CrossEntropyLoss, np.float32 for regression/BCE
) -> tuple[np.ndarray, np.ndarray]:
    X = df[feature_cols].to_numpy(dtype=np.float32, copy=False)
    y = df[target_col].to_numpy(dtype=target_dtype, copy=False)
    assert np.isfinite(X).all(), "NaN/Inf detected in features!"
    assert np.isfinite(y).all(), "NaN/Inf detected in target!"
    return np.ascontiguousarray(X), np.ascontiguousarray(y)

# PyTorch Dataset / DataLoader (zero-copy from CPU float32 ndarray):
# X_np, y_np = df_to_numpy(train_df, feature_cols, "label", target_dtype=np.int64)
# ds = TensorDataset(torch.from_numpy(X_np), torch.from_numpy(y_np))
# loader = DataLoader(ds, batch_size=256, shuffle=True, pin_memory=True)
```

- **Classification (`nn.CrossEntropyLoss`):** `y` must be `int64` (`torch.long`) with shape `(N,)` (NOT one-hot unless using soft labels).
- **Binary (`nn.BCEWithLogitsLoss`) / Regression (`nn.MSELoss`):** `y` must be `float32` matching logits shape.
- **Golden ML Rule:** Fit scalers, imputers, and `OneHotEncoder` on **`train_df` only** (never before splitting!).

---

## Related Notes

- [Series & DataFrames](series_and_dataframes.md)
- [Data Loading & Saving](data_loading_and_saving.md)
- [Indexing & Filtering](indexing_and_filtering.md)
- [`loc` & `iloc`](loc_iloc.md)
- [Adding, Updating & Deleting](adding_updating_deleting.md)
- [Missing Values](missing_values.md)
- [GroupBy & Aggregation](groupby_and_aggregation.md)
- [Merge, Join & Concat](merge_join_concat.md)
- [Sorting & Ranking](sorting_and_ranking.md)
- [Apply, Map & Lambda](apply_map_lambda.md)
- [String & DateTime Operations](string_and_datetime_operations.md)
- [Pivot Tables & Reshaping](pivot_tables.md)
- [Performance Optimization](performance_optimization.md)
- [Pandas Practice Exercises](../09_Practice/pandas_exercises.md)
- [One-Page Pandas Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md)
