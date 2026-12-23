# Adding, Updating, and Deleting Data

Feature engineering and data cleaning boil down to creating derived columns, recoding values conditionally, fixing dtypes, dropping junk columns/duplicates, and keeping pipelines declarative via method chaining. Vectorized Pandas/NumPy operations make these transformations concise and orders of magnitude faster than Python loops.

> **Pandas 2.x / 3.0 Note:**
> - **Copy-on-Write (CoW)** is mandatory in Pandas 3.0: avoid `inplace=True` for chaining and avoid chained assignment (`df[mask]["col"] = val`). Prefer returning a new DataFrame with `.assign()`, `.drop()`, `.replace()`, `.clip()`, or mutating explicitly with `.loc[mask, "col"] = val`.
> - **`df.replace` downcasting:** In Pandas 2.2+ / 3.0, `replace()` no longer silently downcasts `object` columns after replacement. Cast explicitly with `.astype(...)` or `pd.to_numeric(..., errors="coerce")`.

---

## 1. Important Syntax

| Operation | Syntax | Mutates `df`? |
| --- | --- | --- |
| Add/overwrite column | `df["total"] = df["price"] * df["qty"]` | Yes (in place on `df`) |
| Chain-friendly add/update | `df.assign(total=lambda d: d["price"] * d["qty"])` | No (returns new DF) |
| Insert at exact position | `df.insert(1, "sku", values)` | Yes (no return value) |
| Binary conditional column | `np.where(cond, val_if_true, val_if_false)` | Returns NumPy array |
| Multi-branch conditional | `np.select(condlist, choicelist, default=...)` | Returns NumPy array |
| Equal-width / custom bins | `pd.cut(s, bins=[0, 100, 500], labels=[...])` | Returns Categorical Series |
| Equal-frequency quantile bins | `pd.qcut(s, q=4, labels=[...])` | Returns Categorical Series |
| Conditional update | `df.loc[mask, "status"] = "vip"` | Yes (safe under CoW) |
| Value mapping / substitution | `df["col"].replace({"old": "new"})` | No (returns new Series/DF) |
| Clamp outliers | `df["col"].clip(lower=0, upper=100)` | No (returns new Series/DF) |
| Drop columns / rows | `df.drop(columns=["tmp"])`, `df.drop(index=[0, 2])` | No (returns new DF) |
| Remove & return column | `target = df.pop("label")` | Yes (returns popped Series) |
| Delete column statement | `del df["tmp"]` | Yes |
| Detect / remove duplicates | `df.duplicated(subset=...)`, `df.drop_duplicates(subset=..., keep="first")` | No |
| Safe numeric parsing | `pd.to_numeric(s, errors="coerce")` | Returns numeric Series |

---

## 2. Commonly Used Methods & Functions

| Method / Function | Purpose | Key Argument |
| --- | --- | --- |
| `df.assign(**kwargs)` | Add/overwrite 1+ columns inside a method chain | Accepts callables `lambda d: ...` seeing prior columns |
| `df.insert(loc, col, val)` | Insert column at integer position `loc` | `allow_duplicates=False` (default) |
| `np.where(cond, a, b)` | Vectorized ternary `a if cond else b` | Use `np.select` when you have 3+ branches |
| `np.select(conds, choices, default)` | Vectorized `if / elif / else` | Keep `default` same compatible dtype as choices |
| `pd.cut(x, bins, labels)` | Bin continuous feature into fixed intervals | `right=True` (default `(a, b]`) |
| `pd.qcut(x, q, labels)` | Bin continuous feature into quantiles (e.g., quartiles) | `duplicates="drop"` when ties collapse bin edges |
| `s.clip(lower, upper)` | Winsorize / bound values to `[lower, upper]` | Great for outlier capping |
| `s.replace(to_replace, value)` | Exact value substitution | Prefer over `.map()` when unmapped values should stay intact |
| `df.drop(columns=..., index=...)` | Drop columns or rows cleanly | Prefer `columns=`/`index=` over `axis=1`/`0` |
| `df.drop_duplicates(subset, keep)` | Deduplicate rows | `keep="first"` / `"last"` / `False` (drop all dups) |
| `pd.to_numeric(s, errors="coerce")` | Parse dirty numeric strings into numbers | `errors="coerce"` turns unparseable strings into `NaN` |

---

## 3. Syntax Examples with Expected Outputs

### 3.1 Creating Columns, Vectorized Expressions, `assign()`, and `insert()`

```python
import pandas as pd

orders = pd.DataFrame({
    "order_id": [101, 102, 103, 104],
    "price": [100.0, 250.0, 500.0, 50.0],
    "qty": [2, 1, 3, 4],
})

# Method chaining with assign() — later lambdas see columns created earlier!
enriched = orders.assign(
    revenue=lambda d: d["price"] * d["qty"],
    tax=lambda d: d["revenue"] * 0.18,
    total=lambda d: d["revenue"] + d["tax"],
)
print(enriched)
#    order_id  price  qty  revenue    tax   total
# 0       101  100.0    2    200.0   36.0   236.0
# 1       102  250.0    1    250.0   45.0   295.0
# 2       103  500.0    3   1500.0  270.0  1770.0
# 3       104   50.0    4    200.0   36.0   236.0

# insert() places a column at a specific position (mutates in place)
df_ins = orders.copy()
df_ins.insert(1, "currency", "USD")
print(list(df_ins.columns))
# ['order_id', 'currency', 'price', 'qty']
```

### 3.2 Conditional Columns: `np.where`, `np.select`, `pd.cut`, and `pd.qcut`

```python
import numpy as np
import pandas as pd

# np.where: binary flag
enriched["is_bulk"] = np.where(enriched["qty"] >= 3, True, False)

# np.select: multi-branch tiering (if / elif / else)
conditions = [
    enriched["total"] >= 1000,
    enriched["total"] >= 250,
]
choices = ["platinum", "gold"]
enriched["tier"] = np.select(conditions, choices, default="standard")
print(enriched[["order_id", "total", "is_bulk", "tier"]])
#    order_id   total  is_bulk      tier
# 0       101   236.0    False  standard
# 1       102   295.0    False      gold
# 2       103  1770.0     True  platinum
# 3       104   236.0     True  standard

# pd.cut: fixed interval bins
spend = pd.Series([10, 55, 120, 400])
print(pd.cut(spend, bins=[0, 100, 250, 500], labels=["low", "mid", "high"]).tolist())
# ['low', 'low', 'mid', 'high']

# pd.qcut: equal-count quantile bins
scores = pd.Series([10, 20, 30, 40])
print(pd.qcut(scores, q=2, labels=["bottom", "top"]).tolist())
# ['bottom', 'bottom', 'top', 'top']
```

### 3.3 Updating Values: `.loc`, `replace`, and `clip`

```python
df = enriched[["order_id", "price", "tier"]].copy()

# Conditional update with .loc (CoW-safe)
df.loc[df["price"] >= 500, "price"] = 475.0

# Exact substitution with replace() (unmapped values stay unchanged)
df["tier"] = df["tier"].replace({"standard": "bronze", "gold": "silver"})

# Clamp values to [100.0, 300.0]
df["price_clipped"] = df["price"].clip(lower=100.0, upper=300.0)
print(df)
#    order_id  price      tier  price_clipped
# 0       101  100.0    bronze          100.0
# 1       102  250.0    silver          250.0
# 2       103  475.0  platinum          300.0
# 3       104  100.0    bronze          100.0
```

### 3.4 Deleting Columns/Rows, `pop`, `del`, and Duplicates

```python
work = pd.DataFrame({
    "user_id": [1, 2, 2, 3],
    "event": ["login", "buy", "buy", "logout"],
    "debug": [0, 0, 1, 0],
    "target": [0, 1, 1, 0],
})

# Pop separates target column y cleanly from features X
y = work.pop("target")
print(y.tolist(), list(work.columns))
# [0, 1, 1, 0] ['user_id', 'event', 'debug']

# del removes a column immediately in place
del work["debug"]

# drop() returns a new DataFrame (non-destructive)
no_row_0 = work.drop(index=[0])
print(no_row_0.index.tolist())
# [1, 2, 3]

# Deduplication: inspect first, then drop
print(work.duplicated(subset=["user_id", "event"]).tolist())
# [False, False, True, False]

deduped = work.drop_duplicates(subset=["user_id", "event"], keep="last").reset_index(drop=True)
print(deduped)
#    user_id   event
# 0        1   login
# 1        2     buy
# 2        3  logout
```

### 3.5 Safe Type Conversions: `pd.to_numeric(errors="coerce")` and `astype`

```python
raw = pd.Series(["12.5", "bad", "30", None], dtype="string")
num = pd.to_numeric(raw, errors="coerce")
print(num)
# 0    12.5
# 1     NaN
# 2    30.0
# 3     NaN
# dtype: float64

# Nullable integer conversion after coercing
clean_ids = pd.to_numeric(pd.Series(["1", "2", "N/A"]), errors="coerce").astype("Int64")
print(clean_ids)
# 0       1
# 1       2
# 2    <NA>
# dtype: Int64
```

---

## 4. Practical Real-World Examples

### Example A: End-to-End Clean ML Feature Pipeline via Method Chaining

```python
import numpy as np
import pandas as pd

raw_users = pd.DataFrame({
    "user_id": [1, 2, 2, 3, 4],
    "raw_spend": ["120.5", "0", "0", "error", "950.0"],
    "tenure_mo": [2, 18, 18, 30, 1],
    "plan": ["free", "pro", "pro", "pro", "free"],
    "internal_note": ["a", "b", "c", "d", "e"],
})

features = (
    raw_users
    .drop_duplicates(subset=["user_id"], keep="last")
    .drop(columns=["internal_note"])
    .assign(
        spend=lambda d: pd.to_numeric(d["raw_spend"], errors="coerce").fillna(0.0),
        spend_capped=lambda d: d["spend"].clip(upper=500.0),
        is_new_high_value=lambda d: np.where(
            (d["tenure_mo"] <= 3) & (d["spend"] >= 100), 1, 0
        ),
        tenure_bucket=lambda d: pd.cut(
            d["tenure_mo"],
            bins=[0, 6, 24, 100],
            labels=["new", "mid", "loyal"],
        ),
    )
    .drop(columns=["raw_spend"])
    .reset_index(drop=True)
)
print(features[["user_id", "spend_capped", "is_new_high_value", "tenure_bucket"]])
#    user_id  spend_capped  is_new_high_value tenure_bucket
# 0        1         120.5                  1           new
# 1        2           0.0                  0           mid
# 2        3           0.0                  0         loyal
# 3        4         500.0                  1           new
```

### Example B: Extracting Features `X` and Target `y` Safely

```python
df = pd.DataFrame({
    "age": [25, 40, 32],
    "income": [50000, 90000, 65000],
    "churned": [0, 0, 1],
})

# Copy/assign approach avoids accidentally mutating original df
X = df.copy()
y = X.pop("churned")
print(list(X.columns), y.tolist())
# ['age', 'income'] [0, 0, 1]
```

---

## 5. Common Mistakes & Solutions

1. **Using `.map()` instead of `.replace()` for partial recoding**
   - ❌ `s.map({"old": "new"})` turns every value **not** in the dict into `NaN`!
   - ✅ `s.replace({"old": "new"})` preserves all unmapped values untouched.

2. **Mutating a DataFrame inside a loop to add columns one by one**
   - ❌ Adding 200 columns via `df[f"f_{i}"] = ...` fragments internal blocks (`PerformanceWarning: DataFrame is highly fragmented`)
   - ✅ Build a dict `new_cols = {...}` and call `pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)` once.

3. **Calling `pd.to_numeric(s)` without `errors="coerce"` on dirty CSV text**
   - ❌ Raises `ValueError: Unable to parse string "N/A"` on the first malformed entry
   - ✅ Use `pd.to_numeric(s, errors="coerce")` and inspect newly introduced `NaN`s (`num.isna().sum()`)

4. **Using `inplace=True` in Pandas 2.x/3.0 pipelines**
   - ❌ `df = df.drop(columns=["x"], inplace=True)` assigns `None` to `df`!
   - ✅ `df = df.drop(columns=["x"])` (cleaner, chainable, CoW-aligned)

5. **Dropping duplicates without sorting by timestamp first**
   - ❌ `events.drop_duplicates(subset=["user_id"], keep="last")` keeps an arbitrary row if rows are unsorted
   - ✅ `events.sort_values("updated_at").drop_duplicates(subset=["user_id"], keep="last")`

---

## 6. When to Use Each Method

| Task | Preferred Method | Avoid |
| --- | --- | --- |
| Add 1–5 derived columns in a pipeline | `.assign(col=lambda d: ...)` | Temp variables + repeated mutation |
| 2-way if/else column | `np.where(cond, a, b)` | `df.apply(lambda r: ..., axis=1)` |
| 3+ branch if/elif/else column | `np.select(conds, choices, default)` | Nested `np.where` or row-wise `apply` |
| Fixed domain bins (e.g., age groups) | `pd.cut(...)` | Manual chained `.loc` ranges |
| Equal-sized percentile bins | `pd.qcut(...)` | Computing quantiles manually |
| Partial value recoding | `.replace({...})` | `.map({...})` (wipes unmapped keys!) |
| Cap extreme numeric outliers | `.clip(lower, upper)` | Filtering rows out when you need to preserve row count |
| Drop columns cleanly | `df.drop(columns=[...])` | `df.drop([...], axis=1, inplace=True)` |
| Pop target column for ML | `y = X.pop("target")` | Forgetting to drop target (leakage!) |

---

## 7. Practice Exercises

1. **(Easy)** Add columns `"subtotal" = price * qty` and `"discounted" = subtotal * 0.9` to `orders` in a single `.assign()` call.
   <details><summary>Solution</summary>

   ```python
   res = orders.assign(
       subtotal=lambda d: d["price"] * d["qty"],
       discounted=lambda d: d["subtotal"] * 0.9,
   )
   print(res[["order_id", "subtotal", "discounted"]])
   #    order_id  subtotal  discounted
   # 0       101     200.0       180.0
   # 1       102     250.0       225.0
   # 2       103    1500.0      1350.0
   # 3       104     200.0       180.0
   ```
   </details>

2. **(Easy)** Convert `pd.Series(["10", "20", "oops", "40"])` to floats with `"oops"` turned into `NaN`, then count how many parsing failures occurred.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   s = pd.Series(["10", "20", "oops", "40"])
   parsed = pd.to_numeric(s, errors="coerce")
   print(parsed.tolist(), "failures:", parsed.isna().sum())
   # [10.0, 20.0, nan, 40.0] failures: 1
   ```
   </details>

3. **(Medium)** Create a `"risk"` column using `np.select` from `score`: `>= 80` → `"high"`, `>= 50` → `"medium"`, else `"low"`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import pandas as pd

   df = pd.DataFrame({"score": [25, 55, 82, 50, 95]})
   df["risk"] = np.select(
       [df["score"] >= 80, df["score"] >= 50],
       ["high", "medium"],
       default="low",
   )
   print(df["risk"].tolist())
   # ['low', 'medium', 'high', 'medium', 'high']
   ```
   </details>

4. **(Medium)** Deduplicate a user-update table keeping **only the latest row per `user_id`** based on `"updated_at"`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   updates = pd.DataFrame({
       "user_id": [1, 2, 1],
       "updated_at": pd.to_datetime(["2026-01-05", "2026-01-02", "2026-01-01"]),
       "plan": ["pro", "free", "free"],
   })
   latest = (
       updates
       .sort_values("updated_at")
       .drop_duplicates(subset=["user_id"], keep="last")
       .reset_index(drop=True)
   )
   print(latest[["user_id", "plan"]])
   #    user_id  plan
   # 0        2  free
   # 1        1   pro
   ```
   </details>

5. **(Medium)** Drop **all** rows where `email` appears more than once (keep neither the first nor the last duplicate).
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({"email": ["a@x.com", "b@x.com", "a@x.com", "c@x.com"]})
   unique_only = df.drop_duplicates(subset=["email"], keep=False).reset_index(drop=True)
   print(unique_only["email"].tolist())
   # ['b@x.com', 'c@x.com']
   ```
   </details>

6. **(Advanced)** Given a DataFrame with 100 numeric feature columns, clip every column simultaneously to its `[1st, 99th]` percentile bounds computed on a training split `train_df` (no leakage!).
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   def clip_by_train_quantiles(
       train_df: pd.DataFrame,
       test_df: pd.DataFrame,
       low: float = 0.01,
       high: float = 0.99,
   ) -> tuple[pd.DataFrame, pd.DataFrame]:
       lower = train_df.quantile(low)
       upper = train_df.quantile(high)
       return (
           train_df.clip(lower=lower, upper=upper, axis=1),
           test_df.clip(lower=lower, upper=upper, axis=1),
       )
   ```
   </details>

7. **(Advanced)** Why does `df["cat_col"].replace({"A": "X"})` preserve `"B"` while `df["cat_col"].map({"A": "X"})` turns `"B"` into `NaN`? When would you intentionally prefer `.map()`?
   <details><summary>Solution</summary>

   `replace()` is a substitution table: values not listed as keys remain untouched. `map()` is a strict lookup/function application: every input element is replaced by `dict.get(x, NaN)`. Prefer `.map()` when mapping an exhaustive vocabulary (e.g., encoding all known categories `{"yes": 1, "no": 0}` so unexpected typos become visible `NaN`s) or applying a callable/Series lookup.
   </details>

---

## 8. Quick Revision Summary

- Use `.assign()` for readable, immutable, chainable column creation.
- Vectorize conditionals with `np.where()` (2 branches) or `np.select()` (3+ branches); bin continuous data with `pd.cut()` / `pd.qcut()`.
- Mutate conditionally with `.loc[mask, col] = val`; substitute selectively with `.replace()`; bound outliers with `.clip()`.
- Remove columns cleanly with `.drop(columns=[...])` or separate ML targets with `y = X.pop("target")`.
- Always sort before `drop_duplicates(keep="last")`.
- Parse messy strings with `pd.to_numeric(..., errors="coerce")`.

## Related Notes

- [Series and DataFrames](series_and_dataframes.md)
- [Indexing and Filtering](indexing_and_filtering.md)
- [loc and iloc](loc_iloc.md)
- [Missing Values](missing_values.md)
- [Apply, Map, and Lambda](apply_map_lambda.md)
- [Performance Optimization](performance_optimization.md)
- [NumPy Array Operations](../02_NumPy/array_operations.md)
- [Data Preprocessing (ML)](../04_Machine_Learning/data_preprocessing.md)
- [Pandas Exercises](../09_Practice/pandas_exercises.md)
- [Pandas One-Page Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md)
