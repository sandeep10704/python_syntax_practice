# Missing Values

Missing data appears in virtually every production dataset — dropped sensor packets, optional signup fields, failed joins, or disguised sentinel values like `-999` and `"N/A"`. Handling nulls correctly means understanding Pandas' three missing markers (`pd.NA`, `np.nan`, `None`), using modern Pandas 2.x/3.0 methods (`ffill()` / `bfill()`), and **preventing train/test data leakage** during ML imputation.

> **Pandas 2.x / 3.0 Note:**
> - **Use `s.ffill()` / `s.bfill()`** instead of `s.fillna(method="ffill")` / `s.fillna(method="bfill")`. The `method=` parameter was deprecated in Pandas 2.1 and **removed in Pandas 3.0**.
> - Nullable extension dtypes (`"Int64"`, `"Float64"`, `"boolean"`, `"string"`) represent missingness with the singleton `pd.NA` instead of forcing numeric columns to `float64` with `np.nan`.
> - Always test missingness with `pd.isna()` / `pd.notna()` — never `== np.nan` or `== pd.NA`.

---

## 1. Missing-Value Sentinels: `pd.NA` vs `np.nan` vs `None`

| Marker | Python/NumPy Type | Used In Dtypes | `x == x` | `bool(x)` | `pd.isna(x)` | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `np.nan` | `float` (IEEE-754) | `float64`, `float32`, legacy `object` | `False` | `True` *(gotcha!)* | `True` | Forces NumPy int columns to `float64` |
| `pd.NA` | `NAType` singleton | Nullable `Int64`, `Float64`, `boolean`, `string`, PyArrow | `pd.NA` | Raises `TypeError` | `True` | Consistent three-valued Kleene logic |
| `None` | `NoneType` | Python objects, converted to `np.nan`/`pd.NA` in Pandas | `True` | `False` | `True` | Inside numeric Series, Pandas converts `None` → `NaN`/`<NA>` |
| `pd.NaT` | `NaTType` | `datetime64`, `timedelta64` | `False` | Raises `ValueError`/`TypeError` | `True` | "Not a Time" for temporal columns |

---

## 2. Important Syntax

| Operation | Syntax | Key Parameters |
| --- | --- | --- |
| Detect missing / present | `df.isna()`, `df.notna()` | Aliases: `isnull()`, `notnull()` |
| Drop rows/cols with nulls | `df.dropna(axis=0, how="any", thresh=..., subset=[...])` | `axis=0` (rows) or `1` (cols); `how="any"` / `"all"` |
| Constant / dict fill | `df.fillna({"age": med, "city": "unknown"})` | Accepts scalar, dict per column, or aligned Series |
| Forward / backward fill | `df.ffill(limit=...)`, `df.bfill(limit=...)` | **Replaces deprecated `fillna(method=...)`** |
| Linear / time interpolation | `s.interpolate(method="linear")` | Also `"time"` (needs `DatetimeIndex`), `"polynomial"` |
| Replace sentinel values | `df.replace([-999, "?", "N/A", ""], np.nan)` | Convert fake values to real nulls first! |
| Null counts per column | `df.isna().sum()` | Pair with `df.isna().mean() * 100` for null % |
| Rows with any missing value | `df[df.isna().any(axis=1)]` | Useful for auditing dirty records |

---

## 3. Commonly Used Methods & Functions

| Method | Purpose | Typical Use Case |
| --- | --- | --- |
| `isna()` / `notna()` | Element-wise boolean mask of nulls | Filtering, counting, auditing |
| `dropna(subset=[...])` | Drop rows missing critical fields | Dropping rows with missing ML target `y` |
| `dropna(thresh=k)` | Keep rows/cols with **at least `k` non-null** values | Dropping mostly empty columns/records |
| `fillna(value)` | Replace nulls with constant/stat/per-column dict | Mode/median/domain-constant imputation |
| `ffill()` / `bfill()` | Carry last/next valid observation forward/backward | Sensor telemetry, stock prices, sorted time series |
| `interpolate(method=...)` | Estimate gaps smoothly between neighbors | Evenly spaced measurements & `DatetimeIndex` |
| `df.replace(sentinels, np.nan)` | Normalize sentinel placeholders into true nulls | Cleaning `-999`, `"null"`, `"--"` after CSV load |

---

## 4. Syntax Examples with Expected Outputs

### 4.1 Counting & Visualizing Null Percentage per Column

```python
import numpy as np
import pandas as pd

users = pd.DataFrame({
    "user_id": [1, 2, 3, 4],
    "email": pd.Series(["a@x.com", None, None, "d@x.com"], dtype="string"),
    "age": pd.Series([25, 31, pd.NA, 40], dtype="Int64"),
    "plan": pd.Series(["free", "pro", "free", "pro"], dtype="string"),
})

null_report = pd.DataFrame({
    "missing_count": users.isna().sum(),
    "missing_pct": (users.isna().mean() * 100).round(1),
}).sort_values("missing_pct", ascending=False)

print(null_report)
#          missing_count  missing_pct
# email                2         50.0
# age                  1         25.0
# user_id              0          0.0
# plan                 0          0.0

# Quick terminal ASCII bar chart (zero extra plotting dependencies)
for col, pct in null_report["missing_pct"].items():
    bar = "#" * int(pct // 5)
    print(f"{col:8s} | {pct:5.1f}% {bar}")
# email    |  50.0% ##########
# age      |  25.0% #####
# user_id  |   0.0%
# plan     |   0.0%
```

### 4.2 `dropna(axis, how, thresh, subset)`

```python
raw = pd.DataFrame({
    "id": [1, 2, 3, 4],
    "a": [10.0, np.nan, np.nan, 40.0],
    "b": [np.nan, np.nan, 30.0, 40.0],
    "c": [1.0, np.nan, 3.0, 4.0],
})

# Drop rows where ALL feature columns are null (row index 1)
print(raw.dropna(subset=["a", "b", "c"], how="all")["id"].tolist())
# [1, 3, 4]

# Keep rows with at least 3 NON-null values across all columns
print(raw.dropna(thresh=3)["id"].tolist())
# [1, 3, 4]

# Drop columns where ANY value is null (axis=1)
print(list(raw.dropna(axis=1, how="any").columns))
# ['id']
```

### 4.3 `fillna`, `ffill`, `bfill`, and `interpolate`

```python
# Per-column dictionary fill
filled = users.fillna({"email": "missing@unknown", "age": 31})
print(filled)
#    user_id            email  age  plan
# 0        1          a@x.com   25  free
# 1        2  missing@unknown   31   pro
# 2        3  missing@unknown   31  free
# 3        4          d@x.com   40   pro

# Time-series gap filling (use ffill()/bfill(), NOT fillna(method=...))
s_gap = pd.Series([10.0, np.nan, np.nan, 40.0])
print("ffill      :", s_gap.ffill().tolist())
# ffill      : [10.0, 10.0, 10.0, 40.0]
print("bfill      :", s_gap.bfill().tolist())
# bfill      : [10.0, 40.0, 40.0, 40.0]
print("interpolate:", s_gap.interpolate(method="linear").tolist())
# interpolate: [10.0, 20.0, 30.0, 40.0]

# Limit consecutive fills so huge outages stay visibly missing
print("ffill(1)   :", s_gap.ffill(limit=1).tolist())
# ffill(1)   : [10.0, 10.0, nan, 40.0]
```

### 4.4 Converting Disguised Sentinel Values First

```python
dirty = pd.DataFrame({
    "sensor": ["S1", "S2", "S3", "S4"],
    "temp_c": [24.5, -999.0, 26.0, -999.0],
    "note": ["ok", "N/A", "?", "ok"],
})

cleaned = dirty.replace({
    "temp_c": {-999.0: np.nan},
    "note": {"N/A": pd.NA, "?": pd.NA},
})
print(cleaned)
#   sensor  temp_c  note
# 0     S1    24.5    ok
# 1     S2     NaN  <NA>
# 2     S3    26.0  <NA>
# 3     S4     NaN    ok
```

---

## 5. Practical Real-World Examples

### Example A: ML-Safe Imputation (Avoiding Data Leakage)

> **Critical ML Rule:** Never compute `mean()` / `median()` / `mode()` on the full dataset before splitting into train and test! Test-set distribution leaks into training features, inflating validation metrics. Fit imputation statistics on **train only**, then apply them to both train and test.

```python
import numpy as np
import pandas as pd

train = pd.DataFrame({"age": [20.0, 30.0, np.nan, 40.0], "income": [50, 60, 70, 80]})
test = pd.DataFrame({"age": [np.nan, 90.0], "income": [65, 100]})

# ✅ Fit statistics on TRAIN only
train_medians = train.median(numeric_only=True)

# Optional missingness indicator (often a strong predictive signal in tabular ML!)
train_out = train.assign(age_was_missing=train["age"].isna().astype("int8")).fillna(train_medians)
test_out = test.assign(age_was_missing=test["age"].isna().astype("int8")).fillna(train_medians)

print("train age:", train_out["age"].tolist())
# train age: [20.0, 30.0, 30.0, 40.0]
print("test  age:", test_out["age"].tolist())   # uses train median 30.0, NOT test median 90.0!
# test  age: [30.0, 90.0]
```

For production pipelines, encapsulate this inside `scikit-learn`'s `SimpleImputer` + `Pipeline` / `ColumnTransformer` (see [Data Preprocessing (ML)](../04_Machine_Learning/data_preprocessing.md)).

### Example B: Grouped Forward-Fill for Multi-Sensor Telemetry

```python
import numpy as np
import pandas as pd

telemetry = pd.DataFrame({
    "sensor_id": ["S1", "S1", "S2", "S2"],
    "ts": pd.to_datetime([
        "2026-01-01 00:00",
        "2026-01-01 00:05",
        "2026-01-01 00:00",
        "2026-01-01 00:05",
    ]),
    "temp_c": [21.0, np.nan, 45.0, np.nan],
}).sort_values(["sensor_id", "ts"])

# ffill WITHIN each sensor so S1 values never bleed into S2!
telemetry["temp_c"] = telemetry.groupby("sensor_id")["temp_c"].ffill()
print(telemetry[["sensor_id", "temp_c"]])
#   sensor_id  temp_c
# 0        S1    21.0
# 1        S1    21.0
# 2        S2    45.0
# 3        S2    45.0
```

---

## 6. Common Mistakes & Solutions

1. **Using deprecated/removed `fillna(method="ffill")`**
   - ❌ `df["x"].fillna(method="ffill")` (deprecated in 2.1, **removed in Pandas 3.0**)
   - ✅ `df["x"].ffill()` / `df["x"].bfill()`

2. **Forward-filling across group boundaries or unsorted timestamps**
   - ❌ `telemetry["temp_c"].ffill()` (carries Sensor S1's reading into Sensor S2!)
   - ✅ Sort by timestamp first, then `telemetry.groupby("sensor_id")["temp_c"].ffill()`

3. **Checking nulls with `== np.nan` or `== pd.NA`**
   - ❌ `df[df["age"] == np.nan]` (always returns 0 rows!)
   - ❌ `if x == pd.NA:` (raises `TypeError: boolean value of NA is ambiguous`)
   - ✅ `df[df["age"].isna()]` and `if pd.isna(x):`

4. **Imputing before `train_test_split` (Data Leakage)**
   - ❌ `df["age"] = df["age"].fillna(df["age"].median())` then split
   - ✅ Split first, compute median on `X_train`, apply to both `X_train` and `X_test`

5. **Ignoring sentinel values like `-999`, `0` (for physiological measurements), or `""`**
   - ❌ Running `.mean()` directly when `-999` is in `temp_c`
   - ✅ Pass `na_values=[...]` at `read_csv()` time or `.replace(..., np.nan)` before computing stats

6. **Leaving `pd.NA` in a plain NumPy/PyTorch tensor conversion**
   - ❌ `df.to_numpy(dtype="float32")` on a DataFrame with `pd.NA` without `na_value` may error depending on dtype
   - ✅ Impute first, or pass `df.to_numpy(dtype="float32", na_value=np.nan)`

---

## 7. When to Use Each Strategy

| Situation | Best Strategy | Why |
| --- | --- | --- |
| Missing ML target `y` | `dropna(subset=["target"])` | Never fabricate supervised ground-truth labels |
| Numeric feature, skewed / outliers | Train-split **median** + `_is_missing` flag | Robust to extreme values & preserves missingness signal |
| Numeric feature, symmetric | Train-split **mean** (or model-based iterative imputer) | Unbiased center estimate |
| Categorical feature | Constant `"unknown"` (or train **mode**) | Prevents inventing dominant class when missingness is informative |
| Sorted sensor / financial time series | `groupby(...).ffill(limit=k)` | Avoids look-ahead bias (`bfill` leaks future data!) |
| Offline visualization / evenly spaced gap | `interpolate(method="time")` | Smooth reconstruction between known points |
| Column > 80–90% missing | Audit signal first; drop if uninformative | Missingness itself can occasionally be a strong feature |

---

## 8. Practice Exercises

1. **(Easy)** Count the total number of missing cells in the entire `users` DataFrame (single integer).
   <details><summary>Solution</summary>

   ```python
   print(int(users.isna().sum().sum()))
   # 3
   ```
   </details>

2. **(Easy)** Forward-fill `pd.Series([5.0, np.nan, np.nan, 12.0, np.nan])` using the modern Pandas 2.x/3.0 API with `limit=1`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import pandas as pd

   s = pd.Series([5.0, np.nan, np.nan, 12.0, np.nan])
   print(s.ffill(limit=1).tolist())
   # [5.0, 5.0, nan, 12.0, 12.0]
   ```
   </details>

3. **(Medium)** Compute the missing percentage per column of a DataFrame and return the names of all columns with `> 30%` missing values.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import pandas as pd

   df = pd.DataFrame({
       "a": [1, 2, np.nan, 4],       # 25%
       "b": [np.nan, np.nan, 3, 4],  # 50%
       "c": [1, 2, 3, 4],            # 0%
   })
   high_null = df.columns[df.isna().mean() > 0.30].tolist()
   print(high_null)
   # ['b']
   ```
   </details>

4. **(Medium)** Replace sentinel values `-1` and `999` in `"age"` with `np.nan`, then fill them with the median of valid ages.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import pandas as pd

   df = pd.DataFrame({"age": [20, -1, 30, 999, 40]})
   clean = df["age"].replace([-1, 999], np.nan)
   print(clean.fillna(clean.median()).tolist())
   # [20.0, 30.0, 30.0, 30.0, 40.0]
   ```
   </details>

5. **(Medium)** Interpolate a time-indexed Series using `method="time"` where timestamps are unevenly spaced (Day 1 = `10`, Day 2 = `NaN`, Day 5 = `50`).
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import pandas as pd

   idx = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05"])
   s = pd.Series([10.0, np.nan, 50.0], index=idx)
   print(s.interpolate(method="time").tolist())
   # [10.0, 20.0, 50.0]
   ```
   Day 2 is 1/4 of the way from Day 1 (`10`) to Day 5 (`50`) → `20.0`.
   </details>

6. **(Advanced)** Why is `bfill()` dangerous in a forecasting / real-time ML feature pipeline?
   <details><summary>Solution</summary>

   `bfill()` copies **future** observations backward into earlier timestamps, introducing **look-ahead data leakage**. In production you don't know tomorrow's value yet, so offline CV looks artificially optimistic while live accuracy collapses. Use causal `ffill()` (within each entity group) during inference/training feature generation.
   </details>

7. **(Advanced)** Show the difference between `pd.Series([True, pd.NA], dtype="boolean") & False` vs `| True` (three-valued Kleene logic).
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   s = pd.Series([True, pd.NA], dtype="boolean")
   print((s & False).tolist())  # [False, False]  -> False dominates AND!
   print((s | True).tolist())   # [True, True]    -> True dominates OR!
   print((s & True).tolist())   # [True, <NA>]    -> result still unknown
   ```
   Because `unknown AND False` is guaranteed `False` regardless of the missing value, Kleene logic resolves it cleanly without throwing away known truth values.
   </details>

---

## 9. Quick Revision Summary

- Test nulls with `isna()` / `notna()` — never `== np.nan` or `== pd.NA`.
- Use **`ffill()` / `bfill()`** (Pandas 2.x/3.0 standard; `fillna(method=...)` is removed in 3.0).
- Convert sentinel values (`-999`, `"?"`, `"N/A"`) to true nulls **before** stats/imputation.
- Group and sort before time-series `ffill()`; avoid `bfill()` in causal ML features.
- Always fit imputation stats on **training data only** and consider adding `_is_missing` indicator flags.

## Related Notes

- [Series and DataFrames](series_and_dataframes.md)
- [Data Loading and Saving](data_loading_and_saving.md)
- [Adding, Updating, and Deleting](adding_updating_deleting.md)
- [GroupBy and Aggregation](groupby_and_aggregation.md)
- [Pandas Cheatsheet](pandas_cheatsheet.md)
- [Data Preprocessing (ML)](../04_Machine_Learning/data_preprocessing.md)
- [Pandas Exercises](../09_Practice/pandas_exercises.md)
- [Pandas One-Page Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md)
