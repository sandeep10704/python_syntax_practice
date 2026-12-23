# Indexing and Filtering

Selecting columns and filtering rows cleanly is the bread and butter of exploratory data analysis and feature engineering. Pandas provides vectorized boolean masks, SQL-like `query()`, range/membership helpers (`between`, `isin`), pattern matching (`filter`, `str.contains`), and shape-preserving masking (`where`/`mask`).

> **Pandas 2.x / 3.0 Note — Copy-on-Write (CoW):**
> - In Pandas 2.x, CoW is opt-in (`pd.options.mode.copy_on_write = True`); in **Pandas 3.0 it is mandatory**.
> - Under CoW, every indexing operation (`df[mask]`, `df["col"]`, `df[["a", "b"]]`) behaves **as if it returns a copy**: mutating the derived variable never silently corrupts the parent `df`, and assigning through chained brackets (`df[mask]["col"] = val`) raises an error instead of silently failing or warning. Always use `.loc[mask, "col"] = val` to mutate (see [loc_iloc.md](loc_iloc.md)).

---

## 1. Important Syntax

| Operation | Syntax | Return Type |
| --- | --- | --- |
| Single column | `df["amount"]` | `Series` (1D) |
| Multiple columns (or 1-col DF) | `df[["amount"]]`, `df[["customer", "amount"]]` | `DataFrame` (2D) |
| Boolean row filter | `df[(df["a"] > 10) & (df["b"] == "x")]` | Filtered `DataFrame` |
| Negated mask | `df[~df["status"].isin(["cancelled"])]` | Filtered `DataFrame` |
| Membership check | `df[df["country"].isin(["IN", "US"])]` | Filtered `DataFrame` |
| Inclusive range check | `df[df["price"].between(100, 500)]` | Filtered `DataFrame` |
| Expression query | `df.query("amount >= @min_amt and `user tier` == 'pro'")` | Filtered `DataFrame` |
| Null / non-null filter | `df[df["email"].notna()]`, `df[df["email"].isna()]` | Filtered `DataFrame` |
| String substring preview | `df[df["event"].str.contains("err", case=False, na=False)]` | Filtered `DataFrame` |
| Top / bottom *k* rows | `df.nlargest(5, "amount")`, `df.nsmallest(5, "latency_ms")` | Top/bottom `DataFrame` |
| Label-based column subset | `df.filter(like="temp_")`, `df.filter(regex="^feat_")` | Subset `DataFrame` |
| Select by dtype | `df.select_dtypes(include="number")` | Subset `DataFrame` |
| Shape-preserving replace | `df.where(cond, other)`, `df.mask(cond, other)` | Same-shape `DataFrame` |

---

## 2. Commonly Used Methods & Functions

| Method | Purpose | Key Gotcha |
| --- | --- | --- |
| `&`, `\|`, `~` | Element-wise AND, OR, NOT on boolean Series | **Must wrap each condition in `(...)`** due to operator precedence |
| `isin(values)` | Tests membership against list/set/Series | Faster and cleaner than chained `\|` equality checks |
| `between(low, high, inclusive="both")` | Closed/open numeric or datetime range filter | `inclusive` accepts `"both"`, `"neither"`, `"left"`, `"right"` |
| `query(expr)` | Readable string-expression filtering | Use `@var` for Python variables and `` `backticks` `` for spaces/keywords |
| `isna()` / `notna()` | Boolean mask for missing / present values | Prefer over `== None` or `!= np.nan` |
| `str.contains(pat, na=False)` | Regex/literal substring match | Always set `na=False` (nulls otherwise break boolean indexing) |
| `nlargest(n, cols)` / `nsmallest(n, cols)` | Fast partial sort for top/bottom `n` rows | Faster than `sort_values().head(n)` on large tables |
| `filter(items, like, regex, axis=1)` | Select columns (default) or index labels by name pattern | Matches **labels**, NOT cell contents |
| `select_dtypes(include, exclude)` | Pick numeric, string, datetime, or category columns | Ideal for splitting ML preprocessing pipelines |
| `where(cond, other)` / `mask(cond, other)` | Keep shape; replace where `cond` is `False` / `True` | Opposite polarity: `where` keeps True; `mask` replaces True |

---

## 3. Syntax Examples with Expected Outputs

### Sample Dataset

```python
import pandas as pd

orders = pd.DataFrame({
    "order_id": [101, 102, 103, 104, 105],
    "customer": pd.Series(["Asha", "Ben", "Cara", "Dev", "Esha"], dtype="string"),
    "country": pd.Series(["IN", "US", "IN", "UK", "US"], dtype="string"),
    "amount": [150.0, 420.0, 80.0, 950.0, 260.0],
    "coupon": pd.Series(["SAVE10", None, "SAVE20", None, "WELCOME"], dtype="string"),
    "status": ["shipped", "pending", "cancelled", "delivered", "shipped"],
})
```

### 3.1 Column Selection: `Series` vs `DataFrame`

```python
s = orders["amount"]             # 1D Series
print(type(s).__name__, s.shape)
# Series (5,)

d1 = orders[["amount"]]          # 2D single-column DataFrame
print(type(d1).__name__, d1.shape)
# DataFrame (5, 1)

print(orders[["order_id", "amount"]].head(2))
#    order_id  amount
# 0       101   150.0
# 1       102   420.0
```

### 3.2 Boolean Masks, `isin`, `between`, `isna`/`notna`, and `str.contains`

```python
# Always wrap conditions in parentheses!
mask = (orders["country"] == "IN") & (orders["amount"] >= 100)
print(orders[mask][["order_id", "customer", "amount"]])
#    order_id customer  amount
# 0       101     Asha   150.0

# Negation (~) + isin()
active = orders[~orders["status"].isin(["cancelled", "pending"])]
print(active[["order_id", "status"]])
#    order_id     status
# 0       101    shipped
# 3       104  delivered
# 4       105    shipped

# Range filter with between()
mid = orders[orders["amount"].between(150, 420, inclusive="both")]
print(mid["order_id"].tolist())
# [101, 102, 105]

# Null check + str.contains preview (na=False is essential when nulls exist!)
save_promos = orders[orders["coupon"].str.contains("SAVE", na=False)]
print(save_promos[["order_id", "coupon"]])
#    order_id  coupon
# 0       101  SAVE10
# 2       103  SAVE20

no_coupon = orders[orders["coupon"].isna()]
print(no_coupon["order_id"].tolist())
# [102, 104]
```

### 3.3 `query()` with `@variable` and Backticks

```python
min_amount = 200
target_countries = ["US", "UK"]

res = orders.query("amount >= @min_amount and country in @target_countries")
print(res[["order_id", "country", "amount"]])
#    order_id country  amount
# 1       102      US   420.0
# 3       104      UK   950.0
# 4       105      US   260.0

# Backticks handle column names with spaces, hyphens, or Python keywords
weird_df = pd.DataFrame({"unit price": [10, 50, 120], "class": ["a", "b", "a"]})
print(weird_df.query("`unit price` >= 50 and `class` == 'a'"))
#    unit price class
# 2         120     a
```

### 3.4 `nlargest`, `nsmallest`, `filter`, `select_dtypes`, `where`, and `mask`

```python
# Top 2 orders by amount
print(orders.nlargest(2, "amount")[["order_id", "amount"]])
#    order_id  amount
# 3       104   950.0
# 1       102   420.0

# Select columns by label pattern (NOT cell values!)
print(orders.filter(regex="^(order|am)").head(2))
#    order_id  amount
# 0       101   150.0
# 1       102   420.0

# Select columns by dtype
print(list(orders.select_dtypes(include="number").columns))
# ['order_id', 'amount']
print(list(orders.select_dtypes(include="string").columns))
# ['customer', 'country', 'coupon']

# where(): KEEP values where condition is True, replace False with other
s = orders["amount"]
print(s.where(s >= 200, other=0.0).tolist())
# [0.0, 420.0, 0.0, 950.0, 260.0]

# mask(): REPLACE values where condition is True (exact opposite of where)
print(s.mask(s > 500, other=500.0).tolist())
# [150.0, 420.0, 80.0, 500.0, 260.0]
```

---

## 4. Practical Real-World Examples

### Example A: Auto-Detect Numeric vs Categorical Features for scikit-learn `ColumnTransformer`

```python
import pandas as pd

churn = pd.DataFrame({
    "user_id": [1, 2, 3],
    "tenure_mo": [5, 24, 11],
    "monthly_usd": [19.99, 49.99, 29.99],
    "plan": pd.Series(["basic", "pro", "basic"], dtype="category"),
    "region": pd.Series(["apac", "emea", "na"], dtype="string"),
    "churned": [1, 0, 0],
})

X = churn.drop(columns=["user_id", "churned"])
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(include=["category", "string", "object"]).columns.tolist()

print("numeric:", num_cols)
# numeric: ['tenure_mo', 'monthly_usd']
print("categorical:", cat_cols)
# categorical: ['plan', 'region']
```

### Example B: Filtering Sensor Telemetry Anomalies & Capping Spikes

```python
import pandas as pd

sensors = pd.DataFrame({
    "sensor_id": ["S1", "S2", "S3", "S4"],
    "temp_c": [22.5, 98.4, 24.0, 120.0],
    "voltage": [3.3, 3.2, 1.8, 3.3],
    "msg": ["ok", "ERR: overheat", "WARN: low volt", "ERR: shutdown"],
})

# Filter actionable errors within valid reading range
critical = sensors[
    sensors["msg"].str.contains("^ERR:", regex=True, na=False)
    & sensors["temp_c"].between(80, 150)
]
print(critical[["sensor_id", "temp_c", "msg"]])
#   sensor_id  temp_c            msg
# 1        S2    98.4  ERR: overheat
# 3        S4   120.0  ERR: shutdown

# Replace implausible spikes > 100C with NaN while preserving DataFrame shape
sensors_safe = sensors.assign(temp_c=sensors["temp_c"].mask(sensors["temp_c"] > 100))
print(sensors_safe["temp_c"].tolist())
# [22.5, 98.4, 24.0, nan]
```

---

## 5. Common Mistakes & Solutions

1. **Using Python `and` / `or` / `not` instead of `&` / `|` / `~`**
   - ❌ `df[df["a"] > 1 and df["b"] < 5]` → `ValueError: The truth value of a Series is ambiguous`
   - ✅ `df[(df["a"] > 1) & (df["b"] < 5)]`

2. **Forgetting parentheses around conditions**
   - ❌ `df[df["a"] > 1 & df["b"] < 5]` → parsed as `df["a"] > (1 & df["b"]) < 5`!
   - ✅ `df[(df["a"] > 1) & (df["b"] < 5)]`

3. **Calling `str.contains()` on a column with missing values without `na=False`**
   - ❌ `df[df["coupon"].str.contains("SAVE")]` → `ValueError: Cannot mask with array containing NA / NaN values`
   - ✅ `df[df["coupon"].str.contains("SAVE", na=False)]`

4. **Expecting `df.filter()` to filter rows by cell values**
   - ❌ `df.filter(like="shipped")` → looks for column names containing `"shipped"`, returns empty DF!
   - ✅ `df[df["status"] == "shipped"]` (use `filter()` only for column/index **labels**)

5. **Mutating a filtered subset via chained brackets**
   - ❌ `df[df["amount"] > 500]["status"] = "review"` → fails silently or raises `ChainedAssignmentError` in Pandas 3.0!
   - ✅ `df.loc[df["amount"] > 500, "status"] = "review"` (under Copy-on-Write, always assign in one step with `.loc`)

---

## 6. When to Use Each Method

| Need | Best Tool | Why |
| --- | --- | --- |
| Multiple AND/OR conditions | Boolean mask `(...) & (...)` | Fastest, zero string-parsing overhead, full IDE/type support |
| Readable ad-hoc EDA filter | `df.query(...)` | Clean syntax, supports `@var` & method-chain readability |
| Match many allowed values | `col.isin([...])` | Hash-table lookup, cleaner than chaining `\|` |
| Numeric/date closed/open range | `col.between(lo, hi)` | Concise and explicitly controls endpoint inclusivity |
| Top/bottom `n` rows | `df.nlargest(n, col)` / `nsmallest` | Faster than full `sort_values().head(n)` |
| Subset columns by prefix/regex | `df.filter(like=..., regex=...)` | Doesn't require listing column names manually |
| Subset columns by type | `df.select_dtypes(...)` | Schema-agnostic ML preprocessing pipelines |
| Replace values conditionally, keep shape | `where()` / `mask()` | Preserves row count (unlike boolean filtering which drops rows) |

---

## 7. Practice Exercises

1. **(Easy)** Select `"amount"` from `orders` as a **1-column DataFrame** (not a Series) and verify `shape == (5, 1)`.
   <details><summary>Solution</summary>

   ```python
   sub = orders[["amount"]]
   print(type(sub).__name__, sub.shape)
   # DataFrame (5, 1)
   ```
   </details>

2. **(Easy)** Filter `orders` to keep only rows where `country` is `"IN"` or `"UK"` and `amount >= 100`.
   <details><summary>Solution</summary>

   ```python
   res = orders[orders["country"].isin(["IN", "UK"]) & (orders["amount"] >= 100)]
   print(res["order_id"].tolist())
   # [101, 104]
   ```
   </details>

3. **(Medium)** Rewrite the filter above using `query()` with Python variables `countries = ["IN", "UK"]` and `floor = 100`.
   <details><summary>Solution</summary>

   ```python
   countries = ["IN", "UK"]
   floor = 100
   res = orders.query("country in @countries and amount >= @floor")
   print(res["order_id"].tolist())
   # [101, 104]
   ```
   </details>

4. **(Medium)** Return the `order_id`s of rows that have a non-null coupon **not** starting with `"SAVE"`.
   <details><summary>Solution</summary>

   ```python
   res = orders[orders["coupon"].notna() & ~orders["coupon"].str.startswith("SAVE", na=False)]
   print(res["order_id"].tolist())
   # [105]
   ```
   </details>

5. **(Medium)** Given a DataFrame with columns `["user_id", "feat_1", "feat_2", "meta_ts", "target"]`, select only columns starting with `"feat_"` using one method call.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame(columns=["user_id", "feat_1", "feat_2", "meta_ts", "target"])
   print(list(df.filter(regex="^feat_").columns))
   # ['feat_1', 'feat_2']
   ```
   </details>

6. **(Advanced)** Use `mask()` to cap any value above the 90th percentile of a Series at the 90th percentile without dropping rows.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   s = pd.Series([10, 20, 30, 40, 50, 60, 70, 80, 90, 500])
   p90 = s.quantile(0.9)  # 131.0
   capped = s.mask(s > p90, p90)
   print(capped.max())
   # 131.0
   ```
   </details>

7. **(Advanced)** Explain why `sub = orders[orders["amount"] > 200]; sub["amount"] = 0` does NOT modify `orders` in Pandas 3.0, and why `orders[orders["amount"] > 200]["amount"] = 0` raises an error.
   <details><summary>Solution</summary>

   Pandas 3.0 enforces **Copy-on-Write (CoW)**. Assigning to `sub` triggers a lazy copy-on-write so `sub` and `orders` stay completely isolated. In the chained expression `orders[mask]["amount"] = 0`, the intermediate filtered DataFrame has no variable holding it and is immediately discarded after the write, so mutating it could never affect `orders`; Pandas therefore rejects it with `ChainedAssignmentError`. Use `orders.loc[orders["amount"] > 200, "amount"] = 0` instead.
   </details>

---

## 8. Quick Revision Summary

- `df["col"]` → `Series`; `df[["col"]]` → `DataFrame`.
- Combine masks with `&`, `|`, `~` and **always** wrap each condition in parentheses.
- Use `isin()`, `between()`, `notna()`, `str.contains(..., na=False)`, and `query()` (`@var`, `` `backticks` ``) for clean filters.
- `filter()` matches **labels** (column/index names); `select_dtypes()` picks columns by dtype.
- `where()` preserves rows where `True`; `mask()` replaces rows where `True`.
- Under Pandas 2.x/3.0 Copy-on-Write, filter into a variable safely or mutate via `.loc[mask, col] = val`.

## Related Notes

- [Series and DataFrames](series_and_dataframes.md)
- [loc and iloc](loc_iloc.md)
- [Adding, Updating, and Deleting](adding_updating_deleting.md)
- [Missing Values](missing_values.md)
- [String and Datetime Operations](string_and_datetime_operations.md)
- [Sorting and Ranking](sorting_and_ranking.md)
- [Pandas Cheatsheet](pandas_cheatsheet.md)
- [NumPy Indexing and Slicing](../02_NumPy/indexing_and_slicing.md)
- [Pandas Exercises](../09_Practice/pandas_exercises.md)
- [Pandas One-Page Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md)
