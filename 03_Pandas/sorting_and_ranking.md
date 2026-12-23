# Sorting, Ranking, Value Counts & Deduplication

> **Pandas 2.x / 3.0 Note:** `sort_values(..., inplace=True)` is discouraged under **Copy-on-Write (CoW)** (mandatory in Pandas 3.0)—assign the result or chain it instead (`df = df.sort_values(...)`). `value_counts()` ignores `NaN` by default unless you pass `dropna=False`. With categorical columns, `value_counts()` respects unused categories unless you filter or inspect dtypes carefully.

Ordering records, computing percentile ranks, profiling class imbalance, and keeping only the latest record per entity are essential steps in EDA, SQL-to-Pandas translation, and ML dataset curation.

---

## 1. Important Syntax

```python
# Sort by column values
df.sort_values(
    by=["col1", "col2"],          # str or list[str]
    ascending=[True, False],      # bool or list[bool] matching `by`
    na_position="last",           # "last" (default) | "first"
    key=None,                     # callable applied to each Series BEFORE sorting
    ignore_index=False,           # True resets index to 0..N-1
)

# Sort by index labels (or MultiIndex level)
df.sort_index(axis=0, level=None, ascending=True, na_position="last")

# Fast Top-K / Bottom-K without full O(N log N) sort
df.nlargest(n=5, columns=["score"], keep="first")   # "first" | "last" | "all"
df.nsmallest(n=5, columns=["loss"], keep="first")

# Ranking
s.rank(
    method="average",             # "average" | "min" | "max" | "first" | "dense"
    ascending=True,
    na_option="keep",             # "keep" | "top" | "bottom"
    pct=False,                    # True -> normalized rank in (0, 1]
)

# Frequencies & cardinality
s.value_counts(normalize=False, sort=True, ascending=False, bins=None, dropna=True)
s.nunique(dropna=True)            # count of distinct values
s.unique()                        # numpy/extension array of distinct values (unsorted, order of first appearance)

# Duplicate detection & removal
df.duplicated(subset=["id"], keep="first")          # "first" | "last" | False (marks ALL dups True)
df.drop_duplicates(subset=["id"], keep="last", ignore_index=True)
```

---

## 2. Commonly Used Methods & Functions

| Method | Return Type | Key Parameters | Typical Use Case |
| :--- | :--- | :--- | :--- |
| `df.sort_values()` | `DataFrame` | `by`, `ascending`, `na_position`, `key` | Multi-key sorting, case-insensitive sort |
| `df.sort_index()` | `DataFrame` | `level`, `ascending`, `sort_remaining` | Chronological `DatetimeIndex`, speeding up `.loc` slicing |
| `df.nlargest(n, cols)` | `DataFrame` | `keep="first"\|"last"\|"all"` | Top-K recommendations / leaderboard |
| `df.nsmallest(n, cols)` | `DataFrame` | `keep="first"\|"last"\|"all"` | Lowest latency / lowest loss runs |
| `s.rank()` | `Series` | `method`, `ascending`, `pct=True` | SQL `RANK`/`DENSE_RANK`/`ROW_NUMBER`, percentile features |
| `s.value_counts()` | `Series` | `normalize=True`, `dropna=False`, `bins=k` | Target class balance check, quick histogram |
| `df.value_counts(cols)` | `Series` | `normalize=True`, `dropna=False` | Joint frequency table of multiple columns |
| `s.nunique()` / `df.nunique()` | `int` / `Series` | `dropna=True` | High-cardinality feature check before One-Hot Encoding |
| `s.unique()` | `ndarray` / `EA` | — | Inspect exact distinct category labels |
| `df.duplicated()` | `Series[bool]` | `subset`, `keep=False` | Audit colliding primary keys before `merge()` |
| `df.drop_duplicates()` | `DataFrame` | `subset`, `keep="last"` | Deduplicate events keeping latest snapshot |

---

## 3. Syntax Examples with Expected Outputs

### 3.1 Multi-Column Sort, `na_position`, and `key=`

```python
import pandas as pd
import numpy as np

df = pd.DataFrame({
    "name": ["charlie", "Alice", "bob", "dave"],
    "dept": ["ML", "ML", "Sys", "Sys"],
    "score": [88.0, 95.0, np.nan, 91.0],
})

# Multi-column sort: dept ascending, score descending, NaNs first
print(df.sort_values(by=["dept", "score"], ascending=[True, False], na_position="first"))

print("\n--- Case-insensitive sort via key= ---")
print(df.sort_values(by="name", key=lambda col: col.str.lower(), ignore_index=True))
```

**Expected Output:**
```text
      name dept  score
1    Alice   ML   95.0
0  charlie   ML   88.0
2      bob  Sys    NaN
3     dave  Sys   91.0

--- Case-insensitive sort via key= ---
      name dept  score
0    Alice   ML   95.0
1      bob  Sys    NaN
2  charlie   ML   88.0
3     dave  Sys   91.0
```

> **Note:** In `key=`, Pandas passes the **entire Series** (not individual scalars), so use vectorized ops like `.str.lower()` or `np.abs`.

### 3.2 `sort_index()` and `nlargest()` / `nsmallest()`

```python
import pandas as pd

ts = pd.DataFrame({"val": [30, 10, 20]}, index=[3, 1, 2])
print(ts.sort_index())

scores = pd.DataFrame({
    "model": ["A", "B", "C", "D"],
    "f1": [0.89, 0.94, 0.94, 0.81],
})
print("\n--- Top 2 (keep='all' retains ties) ---")
print(scores.nlargest(2, columns="f1", keep="all"))
```

**Expected Output:**
```text
   val
1   10
2   20
3   30

--- Top 2 (keep='all' retains ties) ---
  model    f1
1     B  0.94
2     C  0.94
```

### 3.3 `rank()` — All Tie-Breaking Methods vs SQL Window Functions

```python
import pandas as pd

r = pd.DataFrame({"score": [100, 90, 90, 80]})

r["average"] = r["score"].rank(method="average", ascending=False)
r["min"] = r["score"].rank(method="min", ascending=False)          # SQL RANK()
r["dense"] = r["score"].rank(method="dense", ascending=False)      # SQL DENSE_RANK()
r["first"] = r["score"].rank(method="first", ascending=False)      # SQL ROW_NUMBER()
r["pct"] = r["score"].rank(method="average", ascending=True, pct=True)
print(r)
```

**Expected Output:**
```text
   score  average  min  dense  first    pct
0    100      1.0  1.0    1.0    1.0  1.000
1     90      2.5  2.0    2.0    2.0  0.625
2     90      2.5  2.0    2.0    3.0  0.625
3     80      4.0  4.0    3.0    4.0  0.250
```

| `rank(method=...)` | SQL Equivalent | Ties `[100, 90, 90, 80]` (desc) |
| :--- | :--- | :--- |
| `"average"` (default) | — | `1.0, 2.5, 2.5, 4.0` |
| `"min"` | `RANK()` | `1.0, 2.0, 2.0, 4.0` (gap after tie) |
| `"dense"` | `DENSE_RANK()` | `1.0, 2.0, 2.0, 3.0` (no gap) |
| `"first"` | `ROW_NUMBER()` | `1.0, 2.0, 3.0, 4.0` (order breaks tie) |
| `"max"` | — | `1.0, 3.0, 3.0, 4.0` |

### 3.4 `value_counts()`, `nunique()`, `unique()`

```python
import pandas as pd

y = pd.Series(["cat", "dog", "cat", None, "cat", "bird"])

print(y.value_counts(normalize=True, dropna=False).round(3))
print("\nunique:", y.unique())
print("nunique (dropna=True):", y.nunique(), "| (dropna=False):", y.nunique(dropna=False))

# Quick binning of continuous numbers
ages = pd.Series([18, 22, 25, 35, 40, 62])
print("\nBinned:\n", ages.value_counts(bins=3, sort=False))
```

**Expected Output:**
```text
cat     0.500
dog     0.167
None    0.167
bird    0.167
Name: proportion, dtype: float64

unique: ['cat' 'dog' None 'bird']
nunique (dropna=True): 3 | (dropna=False): 4

Binned:
 (17.955, 32.667]    3
(32.667, 47.333]    2
(47.333, 62.0]      1
Name: count, dtype: int64
```

### 3.5 Duplicate Handling & "Keep Latest Record" Pattern

```python
import pandas as pd

logs = pd.DataFrame({
    "user_id": [1, 2, 1, 1, 2],
    "ts": pd.to_datetime([
        "2026-01-01", "2026-01-02", "2026-01-05", "2026-01-03", "2026-01-04"
    ]),
    "status": ["trial", "paid", "churned", "paid", "paused"],
})

# Audit ALL conflicting records (keep=False flags every row sharing a duplicate key)
print("All dup rows:\n", logs[logs.duplicated(subset=["user_id"], keep=False)])

# ✅ Canonical "Keep Latest Record per Entity" pattern
latest = (
    logs.sort_values("ts")
    .drop_duplicates(subset=["user_id"], keep="last")
    .reset_index(drop=True)
)
print("\nLatest per user:\n", latest)
```

**Expected Output:**
```text
All dup rows:
    user_id         ts   status
0        1 2026-01-01    trial
1        2 2026-01-02     paid
2        1 2026-01-05  churned
3        1 2026-01-03     paid
4        2 2026-01-04   paused

Latest per user:
    user_id         ts   status
0        2 2026-01-04   paused
1        1 2026-01-05  churned
```

---

## 4. Practical Real-World Examples

### Example A: ML Dataset Audit — Class Imbalance & Cardinality Check

```python
import pandas as pd

df = pd.DataFrame({
    "user_id": [1, 2, 3, 4, 5, 6],
    "country": ["IN", "IN", "US", "IN", "UK", "US"],
    "plan": ["free", "free", "pro", "free", "free", "pro"],
    "fraud": [0, 0, 0, 1, 0, 0],
})

# 1. Target imbalance check (always dropna=False to catch unlabeled rows!)
print("Class ratio:\n", df["fraud"].value_counts(normalize=True, dropna=False).round(3))

# 2. High-cardinality detector (avoid blindly one-hot encoding IDs!)
card = df.nunique(dropna=False).sort_values(ascending=False)
high_card = card[card / len(df) > 0.8].index.tolist()
print("\nCardinality:\n", card)
print("Potential ID / high-card cols:", high_card)
```

**Expected Output:**
```text
Class ratio:
 fraud
0    0.833
1    0.167
Name: proportion, dtype: float64

Cardinality:
 user_id    6
country    3
plan       2
fraud      2
dtype: int64
Potential ID / high-card cols: ['user_id']
```

### Example B: Groupwise Top-2 Ranking (SQL `QUALIFY ROW_NUMBER() <= 2`)

```python
import pandas as pd

preds = pd.DataFrame({
    "user_id": [1, 1, 1, 2, 2, 2],
    "item": ["A", "B", "C", "B", "C", "D"],
    "prob": [0.91, 0.45, 0.78, 0.60, 0.85, 0.30],
})

preds["rn"] = preds.groupby("user_id")["prob"].rank(method="first", ascending=False)
top2 = preds.loc[preds["rn"] <= 2].sort_values(["user_id", "rn"])
print(top2.reset_index(drop=True))
```

**Expected Output:**
```text
   user_id item  prob   rn
0        1    A  0.91  1.0
1        1    C  0.78  2.0
2        2    C  0.85  1.0
3        2    B  0.60  2.0
```

---

## 5. Common Mistakes & Solutions

| ❌ Mistake | Why It Breaks | ✅ Fix |
| :--- | :--- | :--- |
| **`drop_duplicates(subset="id", keep="last")` without sorting first** | Keeps whichever row happened to sit last in file order, not chronologically latest! | Always call `.sort_values("ts")` (or tie-break cols) **before** `.drop_duplicates(..., keep="last")`. |
| **Using `sort_values()` just to get Top 5 from 10M rows** | Full $O(N \log N)$ sort wastes CPU & memory. | Use `df.nlargest(5, "col")` ($O(N)$ heap selection). |
| **Passing a scalar function to `sort_values(key=...)`** | Raises `AttributeError` because `key` receives a `Series`, not a cell value. | Pass a vectorized callable: `key=lambda s: s.str.lower()`. |
| **Checking `df["label"].value_counts()` without `dropna=False`** | Silently hides missing labels in classification datasets. | Always audit targets with `value_counts(dropna=False, normalize=True)`. |
| **Using `sort_values()` when you meant `sort_index()`** | If index is a `DatetimeIndex` without a column, `sort_values()` can't sort it directly. | Use `df.sort_index()` (required before `.loc["2026-01":"2026-03"]` slicing). |
| **Expecting `unique()` to be sorted** | Returns values in order of first appearance. | Wrap with `sorted(s.dropna().unique())` if sorted order matters. |
| **Assuming `rank()` ranks high-to-low by default** | Default is `ascending=True` (smallest value gets rank `1.0`). | Pass `ascending=False` for leaderboards. |

---

## 6. When to Use Each Method

| Goal | Best Method | Time Complexity |
| :--- | :--- | :--- |
| Sort whole table by 1+ columns | `df.sort_values(by=[...], ascending=[...])` | $O(N \log N)$ |
| Sort by index / time-series index | `df.sort_index()` | $O(N \log N)$ |
| Top-K / Bottom-K rows ($K \ll N$) | `df.nlargest(k, col)` / `df.nsmallest(k, col)` | $O(N)$ |
| Percentile score feature (`0` to `1`) | `s.rank(pct=True)` | $O(N \log N)$ |
| SQL `DENSE_RANK()` / `ROW_NUMBER()` | `df.groupby(g)[col].rank(method="dense" \| "first", ascending=False)` | $O(N \log N)$ |
| Class distribution / proportions | `s.value_counts(normalize=True, dropna=False)` | $O(N)$ |
| Count distinct values per column | `df.nunique()` | $O(N)$ |
| Keep latest event per user/device | `sort_values("ts").drop_duplicates("id", keep="last")` | $O(N \log N)$ |

---

## 7. Practice Exercises

### Easy
1. **Multi-Sort:** Sort a DataFrame of products by `category` ascending and `price` descending, placing missing prices first.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({
       "category": ["A", "B", "A", "B"],
       "price": [10.0, None, 25.0, 15.0],
   })
   print(df.sort_values(["category", "price"], ascending=[True, False], na_position="first"))
   ```
   </details>

2. **Target Proportions:** Given `y = pd.Series([0, 1, 0, 0, None, 1])`, compute normalized percentages including `NaN`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   y = pd.Series([0, 1, 0, 0, None, 1])
   print((y.value_counts(normalize=True, dropna=False) * 100).round(2))
   ```
   </details>

### Medium
3. **Absolute Error Sorting:** Sort a regression residuals Series `err = pd.Series([2.5, -9.1, 0.3, -4.0])` by absolute magnitude descending **without** adding a temporary column.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   err = pd.Series([2.5, -9.1, 0.3, -4.0])
   print(err.sort_values(key=lambda s: s.abs(), ascending=False))
   ```
   </details>

4. **Tie-Aware Top 3:** From scores `[95, 90, 90, 88, 70]`, show the difference between `nlargest(3, keep="first")` and `nlargest(3, keep="all")`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({"score": [95, 90, 90, 88, 70]})
   print("first:\n", df.nlargest(3, "score", keep="first"))  # 95, 90, 90 (3 rows)
   print("all:\n", df.nlargest(3, "score", keep="all"))      # 95, 90, 90 (3 rows here; try n=2 to see 3 rows!)
   print("n=2 all:\n", df.nlargest(2, "score", keep="all"))  # 95, 90, 90
   ```
   </details>

5. **SQL `DENSE_RANK`:** Add a `salary_rank` column ranking employees within each `dept` from highest salary to lowest with no rank gaps.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   emp = pd.DataFrame({"dept": ["Eng", "Eng", "Eng", "ML"], "salary": [150, 150, 120, 180]})
   emp["salary_rank"] = (
       emp.groupby("dept")["salary"]
       .rank(method="dense", ascending=False)
       .astype(int)
   )
   print(emp)
   ```
   </details>

### Advanced
6. **Deterministic Deduplication:** Given multiple duplicate rows for the same `(user_id, date)` with different `updated_at` timestamps and a tie-breaker `event_id`, keep strictly the latest record per `(user_id, date)`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({
       "user_id": [1, 1, 1],
       "date": ["2026-01-01", "2026-01-01", "2026-01-01"],
       "updated_at": pd.to_datetime(["2026-01-01 08:00", "2026-01-01 09:00", "2026-01-01 09:00"]),
       "event_id": [10, 11, 12],
       "val": ["old", "mid", "final"],
   })
   dedup = (
       df.sort_values(["updated_at", "event_id"])
       .drop_duplicates(subset=["user_id", "date"], keep="last")
       .reset_index(drop=True)
   )
   print(dedup)  # event_id=12, val='final'
   ```
   </details>

7. **Find Duplicate-Key Conflicts Only:** Return only `user_id`s that have **more than 1 unique** `country` recorded (data inconsistency audit).
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({
       "user_id": [1, 1, 2, 2, 3],
       "country": ["IN", "IN", "IN", "US", "UK"],
   })
   n_countries = df.groupby("user_id")["country"].nunique()
   conflicts = n_countries[n_countries > 1].index.tolist()
   print("Conflicting users:", conflicts)  # [2]
   ```
   </details>

---

## 8. Quick Revision Summary

- Pass lists to `by=` and `ascending=` for multi-column sorting; use `na_position="first"` when nulls need attention.
- Use `key=` with **vectorized Series operations** (e.g., `lambda s: s.str.lower()`).
- Prefer `nlargest()` / `nsmallest()` over full sorting when fetching Top-K.
- Memorize `rank(method=...)`: `"min"` = `RANK()`, `"dense"` = `DENSE_RANK()`, `"first"` = `ROW_NUMBER()`, `pct=True` = percentile rank.
- Always audit targets with `value_counts(normalize=True, dropna=False)`.
- Canonical latest-record dedup: **`sort_values(ts_col).drop_duplicates(key_col, keep="last")`**.

## Related Notes

- [Indexing & Filtering](indexing_and_filtering.md)
- [GroupBy & Aggregation](groupby_and_aggregation.md)
- [Missing Values](missing_values.md)
- [Merge, Join & Concat](merge_join_concat.md)
- [Adding, Updating & Deleting](adding_updating_deleting.md)
- [Pandas Cheatsheet](pandas_cheatsheet.md)
- [NumPy Sorting](../02_NumPy/array_operations.md)
- [ML Evaluation Metrics](../04_Machine_Learning/model_evaluation.md)
- [Pandas Practice Exercises](../09_Practice/pandas_exercises.md)
- [One-Page Pandas Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md)
