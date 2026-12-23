# Pivot Tables, Reshaping & Encoding (`pivot`, `melt`, `stack`, `explode`)

> **Pandas 2.x / 3.0 Note:** Always pass **`observed=True`** to `df.pivot_table()` (and `groupby()`) when grouping by `category` columns to avoid huge Cartesian blowups of unused categories (it becomes the default in Pandas 3.0). For `pd.get_dummies()`, the default output dtype changed from `uint8` to **`bool`** in Pandas 2.0—pass `dtype=int` if your downstream library expects `0`/`1` integers.

Real-world datasets rarely arrive in the exact shape your model or chart expects. Reshaping moves data between **long (tidy)** format (ideal for `groupby`, seaborn, SQL, and PyTorch) and **wide (matrix)** format (ideal for executive summaries, correlation matrices, and tabular ML features).

---

## 1. Important Syntax

### `pivot()` vs `pivot_table()` vs `crosstab()`

| Feature | `df.pivot()` | `df.pivot_table()` | `pd.crosstab()` |
| :--- | :--- | :--- | :--- |
| **Handles Duplicate `(index, columns)` Keys?** | **No** (raises `ValueError`) | **Yes** (aggregates via `aggfunc=`) | **Yes** (counts by default) |
| **Default Aggregation** | None (pure reshape) | `aggfunc="mean"` | Frequency count (or `aggfunc=` if `values=` given) |
| **Input Type** | DataFrame columns | DataFrame columns | Standalone **Series / arrays** (or DF columns) |
| **Row/Column Totals (`margins=True`)** | No | **Yes** (`margins_name="All"`) | **Yes** (`margins_name="All"`) |
| **Normalization (`normalize=`)** | No | No (manual division) | **Yes** (`"all"`, `"index"`, `"columns"`) |
| **Fill Missing Cells** | Chain `.fillna()` | `fill_value=0` | Chain `.fillna()` (or `0` for counts) |

### Visual Mental Model

```text
LONG (tidy)                                WIDE (matrix)
region  month  sales                       month    Jan  Feb
North   Jan      100   --- pivot_table --> region
North   Feb      120   <----- melt ------- North    100  120
South   Jan       80                       South     80   90
South   Feb       90
```

### Core Signatures

```python
# Strict reshape (unique index/column pairs only)
df.pivot(index="row_col", columns="col_col", values="val_col")

# Aggregating pivot table
df.pivot_table(
    values="val_col",
    index="row_col",
    columns="col_col",
    aggfunc="mean",           # str | list | dict | callable (e.g., ["sum", "mean"])
    fill_value=0,
    margins=True,             # adds "All" total row & column
    margins_name="All",
    observed=True,            # explicit for Pandas 2.x/3.0 Categorical safety
)

# Frequency & contingency tables (great for EDA / chi-square tests)
pd.crosstab(
    index=df["a"], columns=df["b"],
    values=None, aggfunc=None,
    normalize=False,          # False | "all" | "index" | "columns"
    margins=False,
    dropna=True,
)

# Wide -> Long (unpivot)
pd.melt(
    df,
    id_vars=["id"],           # columns to keep fixed
    value_vars=["jan", "feb"],# columns to unpivot (None = all remaining)
    var_name="month",
    value_name="sales",
)

# Index <-> Column level reshaping
df.stack(level=-1, future_stack=True)   # Pandas 2.1+/3.0 future-proof stack!
df.unstack(level=-1, fill_value=None)

# Expand list-like column into multiple rows
df.explode("tags", ignore_index=True)

# Quick one-hot encoding (EDA/prototyping only — use sklearn in ML pipelines!)
pd.get_dummies(df, columns=["color"], drop_first=False, dtype=int)
```

---

## 2. Commonly Used Methods & Functions

| Method | Direction | Typical Use Case |
| :--- | :--- | :--- |
| `df.pivot()` | Long → Wide | Reshaping clean, deduplicated time-series or user-item matrices |
| `df.pivot_table()` | Long → Wide (agg) | Aggregated reports, multi-metric summaries, handling duplicate keys |
| `pd.crosstab()` | Series → Matrix | Confusion matrices, class-vs-feature proportions (`normalize="index"`) |
| `pd.melt()` | Wide → Long | Converting wide monthly columns into tidy format for plotting / `groupby` |
| `df.stack()` / `df.unstack()` | Columns ↔ Index | Moving MultiIndex levels between rows and columns |
| `df.explode()` | List-cell → Rows | Flattening JSON arrays, multi-label tags, tokenized lists |
| `pd.get_dummies()` | Cat col → Binary cols | Quick notebook prototyping (NOT production ML inference!) |

---

## 3. Syntax Examples with Expected Outputs

### 3.1 `pivot_table()` with `aggfunc`, `fill_value`, `margins=True` & MultiIndex Flattening

```python
import pandas as pd

sales = pd.DataFrame({
    "region": ["North", "North", "North", "South", "South"],
    "product": ["A", "A", "B", "A", "A"],
    "revenue": [100, 50, 200, 80, 120],
})

pt = sales.pivot_table(
    values="revenue",
    index="region",
    columns="product",
    aggfunc="sum",
    fill_value=0,
    margins=True,
    margins_name="Total",
    observed=True,
)
print(pt)
```

**Expected Output:**
```text
product    A    B  Total
region                  
North    150  200    350
South    200    0    200
Total    350  200    550
```

```python
# Multiple aggregations -> MultiIndex columns -> flatten cleanly!
pt_multi = sales.pivot_table(
    values="revenue",
    index="region",
    columns="product",
    aggfunc=["sum", "count"],
    fill_value=0,
    observed=True,
)
pt_multi.columns = [f"{agg}_{prod}" for agg, prod in pt_multi.columns]
pt_flat = pt_multi.reset_index()
print(pt_flat)
```

**Expected Output:**
```text
  region  sum_A  sum_B  count_A  count_B
0  North    150    200        2        1
1  South    200      0        2        0
```

### 3.2 `pd.crosstab()` — Counts, Normalization & Quick Confusion Matrix

```python
import pandas as pd

df = pd.DataFrame({
    "y_true": ["cat", "cat", "dog", "dog", "cat", "dog"],
    "y_pred": ["cat", "dog", "dog", "dog", "cat", "cat"],
})

print("Counts (Confusion Matrix):\n", pd.crosstab(df["y_true"], df["y_pred"], margins=True))
print("\nRow-normalized (Recall per class):\n", pd.crosstab(df["y_true"], df["y_pred"], normalize="index").round(3))
```

**Expected Output:**
```text
Counts (Confusion Matrix):
 y_pred  cat  dog  All
y_true               
cat       2    1    3
dog       1    2    3
All       3    3    6

Row-normalized (Recall per class):
 y_pred    cat    dog
y_true              
cat     0.667  0.333
dog     0.333  0.667
```

### 3.3 `pd.melt()` — Wide to Long (Tidy Data)

```python
import pandas as pd

wide = pd.DataFrame({
    "model": ["LogReg", "XGBoost"],
    "acc_train": [0.85, 0.98],
    "acc_val": [0.82, 0.91],
})

long = pd.melt(
    wide,
    id_vars=["model"],
    value_vars=["acc_train", "acc_val"],
    var_name="split",
    value_name="accuracy",
)
print(long)
```

**Expected Output:**
```text
     model      split  accuracy
0   LogReg  acc_train      0.85
1  XGBoost  acc_train      0.98
2   LogReg    acc_val      0.82
3  XGBoost    acc_val      0.91
```

### 3.4 `stack()` / `unstack()` & `explode()`

```python
import pandas as pd

# stack() / unstack()
idx = pd.MultiIndex.from_tuples([("A", "2025"), ("A", "2026"), ("B", "2025"), ("B", "2026")], names=["item", "year"])
s = pd.Series([10, 15, 20, 25], index=idx, name="qty")
wide_s = s.unstack("year")
print("unstack():\n", wide_s)

# explode() for list-valued columns
articles = pd.DataFrame({
    "id": [1, 2],
    "tags": [["python", "pandas"], ["ml"]],
})
print("\nexplode():\n", articles.explode("tags", ignore_index=True))
```

**Expected Output:**
```text
unstack():
 year  2025  2026
item            
A       10    15
B       20    25

explode():
    id    tags
0   1  python
1   1  pandas
2   2      ml
```

### 3.5 `pd.get_dummies()` vs `sklearn.preprocessing.OneHotEncoder`

```python
import pandas as pd

df = pd.DataFrame({"color": ["red", "blue", "red"], "size": [10, 20, 15]})
print(pd.get_dummies(df, columns=["color"], dtype=int))
```

**Expected Output:**
```text
   size  color_blue  color_red
0    10           0          1
1    20           1          0
2    15           0          1
```

| Aspect | `pd.get_dummies()` | `sklearn.OneHotEncoder` |
| :--- | :--- | :--- |
| **Train / Test Schema Consistency** | **Poor** — if `"green"` appears only in test, columns mismatch and crash the model! | **Excellent** — `handle_unknown="ignore"` guarantees identical columns at inference |
| **Fits into `sklearn.Pipeline`** | No | **Yes** (`ColumnTransformer` + `joblib.dump`) |
| **Sparse Matrix Support** | Optional (`sparse=True`) | Native (`sparse_output=True`, default) |
| **Best Use Case** | Fast EDA, correlation heatmaps, throwaway prototypes | **All production & CV-safe ML pipelines** |

---

## 4. Practical Real-World Examples

### Example A: User–Item Interaction Matrix for Recommender Systems

```python
import pandas as pd

ratings = pd.DataFrame({
    "user_id": [1, 1, 2, 2, 3, 1],
    "item_id": ["I1", "I2", "I1", "I3", "I2", "I1"],  # duplicate (1, I1)!
    "rating": [4.0, 5.0, 3.0, 4.0, 2.0, 5.0],
})

# pivot() would fail due to duplicate (user 1, I1); pivot_table aggregates cleanly!
user_item = ratings.pivot_table(
    index="user_id",
    columns="item_id",
    values="rating",
    aggfunc="mean",
    fill_value=0.0,
)
print(user_item)
```

**Expected Output:**
```text
item_id   I1   I2   I3
user_id               
1        4.5  5.0  0.0
2        3.0  0.0  4.0
3        0.0  2.0  0.0
```

### Example B: Multi-Label Tag Frequency & Binary Multi-Hot Features

```python
import pandas as pd

movies = pd.DataFrame({
    "movie_id": [1, 2, 3],
    "genres": ["Action|Sci-Fi", "Drama", "Action|Drama"],
})

# Split -> explode -> crosstab gives exact multi-hot encoding!
exploded = movies.assign(genre=movies["genres"].str.split("|")).explode("genre")
multi_hot = pd.crosstab(exploded["movie_id"], exploded["genre"])
print(multi_hot)
```

**Expected Output:**
```text
genre     Action  Drama  Sci-Fi
movie_id                       
1              1      0       1
2              0      1       0
3              1      1       0
```

---

## 5. Common Mistakes & Solutions

| ❌ Mistake | Why It Breaks | ✅ Fix |
| :--- | :--- | :--- |
| **Using `df.pivot()` on data with duplicate keys** | Raises `ValueError: Index contains duplicate entries, cannot reshape`. | Deduplicate first or use **`df.pivot_table(..., aggfunc="mean" \| "sum")`** . |
| **Leaving MultiIndex columns unflattened before ML/SQL export** | `df["sum"]` returns a DataFrame instead of a Series; Parquet/CSV headers get ugly tuples. | Flatten: `pt.columns = [f"{a}_{b}" for a, b in pt.columns]`. |
| **Calling `pd.get_dummies()` separately on `train` and `test`** | Missing/unseen categories produce **different column counts** → model crashes or silent feature misalignment! | Use `sklearn.preprocessing.OneHotEncoder(handle_unknown="ignore")`. |
| **Using `df.explode("col")` on a JSON-string column (`"['a', 'b']"`)** | Strings aren't Python lists, so nothing explodes! | Parse first (`ast.literal_eval` / `json.loads` / `.str.split()`), then `.explode()`. |
| **Exploding multiple columns one after another** | `df.explode("a").explode("b")` creates a Cartesian product of `len(a) × len(b)`! | Pass a list when lengths match: **`df.explode(["a", "b"])`**. |
| **Forgetting `observed=True` on Categorical columns** | Emits huge rows/cols of all-zero unused categories & `FutureWarning` in Pandas 2.x. | Always pass `observed=True`. |
| **Calling `stack()` without `future_stack=True` in Pandas 2.1+** | Deprecated implementation emits `FutureWarning` and drops NA differently from Pandas 3.0. | Use `df.stack(future_stack=True)`. |

---

## 6. When to Use Each Method

| Need | Best Tool |
| :--- | :--- |
| Strict long → wide (guaranteed unique keys) | `df.pivot()` |
| Aggregated long → wide (with duplicates / totals) | `df.pivot_table(..., aggfunc=..., margins=True, observed=True)` |
| Contingency table / confusion matrix / normalized counts | `pd.crosstab(..., normalize=...)` |
| Wide → long (tidy format for plots & `groupby`) | `pd.melt()` |
| Move MultiIndex level from columns → rows (or vice versa) | `df.stack(future_stack=True)` / `df.unstack()` |
| Unpack list-of-values cell into one row per element | `df.explode(col, ignore_index=True)` |
| Production one-hot encoding for ML | `sklearn.preprocessing.OneHotEncoder(handle_unknown="ignore")` |

---

## 7. Practice Exercises

### Easy
1. **Wide-to-Long Conversion:** Melt `df(city, q1, q2, q3)` into `(city, quarter, sales)`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({"city": ["BLR", "DEL"], "q1": [10, 20], "q2": [15, 25], "q3": [20, 30]})
   print(pd.melt(df, id_vars=["city"], var_name="quarter", value_name="sales"))
   ```
   </details>

2. **Normalized Crosstab:** Given `gender` and `clicked` columns, compute click rate **within each gender** (`normalize="index"`).
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({"gender": ["F", "F", "M", "M", "M"], "clicked": [1, 0, 1, 1, 0]})
   print(pd.crosstab(df["gender"], df["clicked"], normalize="index").round(2))
   ```
   </details>

### Medium
3. **Flatten Multi-Agg Pivot Table:** Build a pivot table of `revenue` (`sum` and `mean`) indexed by `region` and columned by `channel`, then flatten column names to strings like `sum_web`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({
       "region": ["N", "N", "S", "S"],
       "channel": ["web", "app", "web", "web"],
       "revenue": [100, 200, 50, 150],
   })
   pt = df.pivot_table(index="region", columns="channel", values="revenue", aggfunc=["sum", "mean"], fill_value=0, observed=True)
   pt.columns = [f"{a}_{c}" for a, c in pt.columns]
   print(pt.reset_index())
   ```
   </details>

4. **Parallel Column Explode:** Explode `items` and `qty` together without creating a Cartesian blowup.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   orders = pd.DataFrame({"order_id": [1, 2], "items": [["pen", "book"], ["bag"]], "qty": [[2, 1], [1]]})
   print(orders.explode(["items", "qty"], ignore_index=True))
   ```
   </details>

5. **Fix `pivot()` Duplicate Error:** Given two rows for `(date="2026-01-01", city="BLR")`, reshape safely so duplicates are averaged.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({"date": ["2026-01-01", "2026-01-01"], "city": ["BLR", "BLR"], "temp": [24.0, 26.0]})
   print(df.pivot_table(index="date", columns="city", values="temp", aggfunc="mean"))
   ```
   </details>

### Advanced
6. **Multi-Hot Encoding + Frequency Filter:** Split pipe-separated `tags`, explode, keep only tags appearing at least twice, and produce a binary multi-hot DataFrame indexed by `doc_id`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   docs = pd.DataFrame({"doc_id": [1, 2, 3], "tags": ["nlp|dl|llm", "cv|dl", "nlp|rare"]})
   exp = docs.assign(tag=docs["tags"].str.split("|")).explode("tag")
   freq = exp["tag"].value_counts()
   valid = freq[freq >= 2].index
   exp = exp[exp["tag"].isin(valid)]
   print(pd.crosstab(exp["doc_id"], exp["tag"]))
   ```
   </details>

7. **Time-Series Wide → Long Feature Table:** Given a wide sensor table indexed by `date` with columns `sensor_1`, `sensor_2`, convert it to long format sorted by `(sensor, date)` and compute a 2-day lag per sensor.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   wide = pd.DataFrame({
       "date": pd.date_range("2026-01-01", periods=3),
       "sensor_1": [10, 12, 15],
       "sensor_2": [20, 22, 21],
   })
   long = (
       wide.melt(id_vars="date", var_name="sensor", value_name="reading")
       .sort_values(["sensor", "date"])
       .reset_index(drop=True)
   )
   long["lag_2"] = long.groupby("sensor")["reading"].shift(2)
   print(long)
   ```
   </details>

---

## 8. Quick Revision Summary

- **`pivot()`** = pure reshape (fails on duplicates); **`pivot_table()`** = reshape + aggregate (`observed=True`, `margins=True`, `fill_value=0`).
- **`pd.crosstab()`** excels at confusion matrices and row/column normalized contingency tables.
- **`pd.melt()`** converts wide → long; **`df.explode(["col1", "col2"])`** expands paired list columns without Cartesian blowup.
- Flatten MultiIndex columns immediately via `[f"{a}_{b}" for a, b in df.columns]`.
- Use **`pd.get_dummies(..., dtype=int)`** only for quick EDA—use **`sklearn.OneHotEncoder(handle_unknown="ignore")`** for real ML pipelines.

## Related Notes

- [GroupBy & Aggregation](groupby_and_aggregation.md)
- [Merge, Join & Concat](merge_join_concat.md)
- [String & DateTime Operations](string_and_datetime_operations.md)
- [Pandas Cheatsheet](pandas_cheatsheet.md)
- [ML Feature Engineering & Encoding](../04_Machine_Learning/feature_engineering.md)
- [Pandas Practice Exercises](../09_Practice/pandas_exercises.md)
- [One-Page Pandas Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md)
