# GroupBy and Aggregation

`groupby()` implements the **Split → Apply → Combine** paradigm: split rows into groups by key(s), apply an operation to each group (reduce, transform, filter, or custom logic), and combine the results back into a `Series` or `DataFrame`. It is the cornerstone of analytics reporting and tabular ML feature engineering.

```mermaid
flowchart LR
    A["Input DataFrame"] --> B["Split by key(s)"]
    B --> C1["Group u1"]
    B --> C2["Group u2"]
    B --> C3["Group u3"]
    C1 --> D["Apply: agg / transform / filter / apply"]
    C2 --> D
    C3 --> D
    D --> E["Combine result"]
```

> **Pandas 2.x / 3.0 Note:**
> - **Categoricals & `observed=True`:** Always pass `observed=True` when grouping by `category` columns in Pandas 2.x (otherwise Pandas warns and generates empty rows for every unused Cartesian category combination). In **Pandas 3.0**, `observed=True` is the **default**.
> - **`groupby().apply(..., include_groups=False)`:** In Pandas 2.2+ / 3.0, passing `include_groups=False` silences deprecation warnings when your function operates only on non-grouping columns.
> - **Copy-on-Write:** Group transformations return independent results; assign them back explicitly (`df["col"] = df.groupby(...)["x"].transform(...)`).

---

## 1. The Big Four: `agg()` vs `transform()` vs `filter()` vs `apply()`

| Method | Output Shape | Typical Return | Use Case | Speed |
| --- | --- | --- | --- | --- |
| **`.agg()`** | **1 row per group** (reduced) | Summary `DataFrame` / `Series` | Totals, averages, counts, named KPIs | **Very fast** (Cython/vectorized built-ins) |
| **`.transform()`** | **Same row count & index as input** | Aligned `Series` / `DataFrame` | Group z-score, % of group total, group imputation, feature broadcast | **Fast** (vectorized built-ins) |
| **`.filter()`** | **Subset of original rows** | Filtered `DataFrame` | Keep/drop entire groups (e.g., users with `>= 2` orders) | Moderate (Python call per group) |
| **`.apply()`** | **Flexible** (any shape) | `Series`, `DataFrame`, or scalar | Complex multi-column per-group logic (custom ratios, top-N per group) | **Slowest** (Python loop over groups) |

---

## 2. Important Syntax

| Pattern | Syntax | Notes |
| --- | --- | --- |
| Single-key aggregation | `df.groupby("user_id")["amount"].sum()` | Returns `Series` indexed by `user_id` |
| Multi-key aggregation | `df.groupby(["user_id", "category"], as_index=False, observed=True)["amount"].sum()` | Flat DataFrame output |
| Keep `NaN` as its own group | `df.groupby("region", dropna=False)["amount"].sum()` | Default `dropna=True` silently drops nulls! |
| Dict aggregation | `df.groupby("user_id").agg({"amount": ["sum", "mean"], "order_id": "count"})` | Creates MultiIndex columns |
| Named aggregation (tuple / `NamedAgg`) | `df.groupby("user_id", as_index=False).agg(total_spend=("amount", "sum"), n_orders=("amount", "size"))` | **Clean flat column names!** |
| Broadcast group stat back | `df.groupby("user_id")["amount"].transform("mean")` | Exact same length/index as `df` |
| Keep whole qualifying groups | `df.groupby("user_id").filter(lambda g: len(g) >= 2)` | Predicate must return a single `bool` |
| Custom per-group logic | `df.groupby("user_id").apply(fn, include_groups=False)` | Avoid when `agg`/`transform` works |
| Sequence ops inside group | `df.groupby("user_id").cumcount()`, `...cumsum()`, `...shift(1)` | Lag/running features without loops |

---

## 3. Commonly Used GroupBy Methods

| Method | Meaning |
| --- | --- |
| `count()` vs `size()` | `count()` skips `NaN` per column; `size()` counts **all rows** including `NaN` |
| `sum()`, `mean()`, `median()`, `std()`, `min()`, `max()` | Fast Cython numeric reductions |
| `nunique()` | Distinct non-null count per group |
| `first()` / `last()` | First/last non-null observation (sort first!) |
| `cumcount()` | 0-based row sequence number inside each group (`0, 1, 2, ...`) |
| `cumsum()` / `cummax()` / `cummin()` | Running cumulative stats inside each group |
| `shift(k)` / `diff(k)` | Previous/next row value or change within each group (lag features!) |
| `ffill()` / `bfill()` | Fill missing values strictly inside each group |

---

## 4. Syntax Examples with Expected Outputs

### Sample Dataset

```python
import pandas as pd

tx = pd.DataFrame({
    "user_id": ["u1", "u1", "u2", "u2", "u2", "u3"],
    "category": ["books", "tech", "books", "tech", "tech", "books"],
    "amount": [20.0, 100.0, 30.0, 50.0, 100.0, 40.0],
})
```

### 4.1 Named Aggregations & `as_index=False` (Clean Flat Columns)

```python
user_stats = tx.groupby("user_id", as_index=False).agg(
    total_spend=("amount", "sum"),
    avg_spend=("amount", "mean"),
    tx_count=("amount", "size"),
    max_tx=pd.NamedAgg(column="amount", aggfunc="max"),
)
print(user_stats)
#   user_id  total_spend  avg_spend  tx_count  max_tx
# 0      u1        120.0       60.0         2   100.0
# 1      u2        180.0       60.0         3   100.0
# 2      u3         40.0       40.0         1    40.0
```

### 4.2 Side-by-Side Comparison: `agg()` vs `transform()` vs `filter()` vs `apply()`

```python
# 1. agg() -> 1 row per group (3 rows)
print(tx.groupby("user_id")["amount"].agg(["mean", "max"]))
#          mean    max
# user_id
# u1       60.0  100.0
# u2       60.0  100.0
# u3       40.0   40.0

# 2. transform() -> SAME length as tx (6 rows), ideal for new columns!
tx_t = tx.assign(
    user_mean=lambda d: d.groupby("user_id")["amount"].transform("mean"),
    user_share=lambda d: (
        d["amount"] / d.groupby("user_id")["amount"].transform("sum")
    ).round(3),
)
print(tx_t[["user_id", "amount", "user_mean", "user_share"]])
#   user_id  amount  user_mean  user_share
# 0      u1    20.0       60.0       0.167
# 1      u1   100.0       60.0       0.833
# 2      u2    30.0       60.0       0.167
# 3      u2    50.0       60.0       0.278
# 4      u2   100.0       60.0       0.556
# 5      u3    40.0       40.0       1.000

# 3. filter() -> keeps ENTIRE rows for groups passing predicate (drops u3!)
repeat_buyers = tx.groupby("user_id").filter(lambda g: len(g) >= 2)
print(repeat_buyers["user_id"].tolist())
# ['u1', 'u1', 'u2', 'u2', 'u2']

# 4. apply() -> arbitrary custom per-group logic (spread = max - min)
spread = tx.groupby("user_id").apply(
    lambda g: g["amount"].max() - g["amount"].min(),
    include_groups=False,
)
print(spread)
# user_id
# u1    80.0
# u2    70.0
# u3     0.0
# dtype: float64
```

### 4.3 Multi-Key GroupBy, `observed=True`, and `dropna=False`

```python
df_cat = pd.DataFrame({
    "tier": pd.Categorical(
        ["free", "pro", "free", None],
        categories=["free", "pro", "enterprise"],  # "enterprise" never appears!
    ),
    "region": ["IN", "IN", None, "US"],
    "revenue": [10.0, 50.0, 15.0, 30.0],
})

# observed=True avoids emitting empty 'enterprise' rows (and Pandas 2.x warning)
# dropna=False keeps the NaN region/tier rows instead of silently dropping them!
summary = df_cat.groupby(
    ["tier", "region"],
    observed=True,
    dropna=False,
    as_index=False,
)["revenue"].sum()
print(summary)
#    tier region  revenue
# 0  free     IN     10.0
# 1  free    NaN     15.0
# 2   pro     IN     50.0
# 3   NaN     US     30.0
```

### 4.4 `cumcount`, `cumsum`, and `shift` Inside Groups

```python
seq = tx.assign(
    tx_num=lambda d: d.groupby("user_id").cumcount(),
    running_total=lambda d: d.groupby("user_id")["amount"].cumsum(),
    prev_amount=lambda d: d.groupby("user_id")["amount"].shift(1),
)
print(seq[["user_id", "amount", "tx_num", "running_total", "prev_amount"]])
#   user_id  amount  tx_num  running_total  prev_amount
# 0      u1    20.0       0           20.0          NaN
# 1      u1   100.0       1          120.0         20.0
# 2      u2    30.0       0           30.0          NaN
# 3      u2    50.0       1           80.0         30.0
# 4      u2   100.0       2          180.0         50.0
# 5      u3    40.0       0           40.0          NaN
```

---

## 5. Practical Real-World Examples

### Example A: E-Commerce Customer Feature Table (RFM-Style ML Features)

```python
import pandas as pd

orders = pd.DataFrame({
    "order_id": [1, 2, 3, 4, 5],
    "customer_id": ["C1", "C1", "C2", "C3", "C1"],
    "order_date": pd.to_datetime([
        "2026-01-01", "2026-01-10", "2026-01-05", "2026-01-12", "2026-01-15",
    ]),
    "amount": [100.0, 200.0, 80.0, 300.0, 150.0],
})

snapshot = pd.Timestamp("2026-01-20")
rfm = orders.groupby("customer_id", as_index=False).agg(
    last_order=("order_date", "max"),
    frequency=("order_id", "nunique"),
    monetary=("amount", "sum"),
    avg_order_value=("amount", "mean"),
).assign(
    recency_days=lambda d: (snapshot - d["last_order"]).dt.days,
)
print(rfm[["customer_id", "recency_days", "frequency", "monetary", "avg_order_value"]])
#   customer_id  recency_days  frequency  monetary  avg_order_value
# 0          C1             5          3     450.0            150.0
# 1          C2            15          1      80.0             80.0
# 2          C3             8          1     300.0            300.0
```

### Example B: Group-Normalized Features & Prior-Order Expanding Lag (No Leakage)

```python
import pandas as pd

# Within-region z-score (e.g., cross-sectional normalization)
listings = pd.DataFrame({
    "region": ["A", "A", "A", "B", "B"],
    "price": [100.0, 200.0, 300.0, 50.0, 150.0],
})

g = listings.groupby("region")["price"]
listings["price_z"] = (listings["price"] - g.transform("mean")) / g.transform("std")
print(listings.round(3))
#   region  price  price_z
# 0      A  100.0   -1.000
# 1      A  200.0    0.000
# 2      A  300.0    1.000
# 3      B   50.0   -0.707
# 4      B  150.0    0.707
```

*(Note: verify `std`: for `[100, 200, 300]` ddof=1 → `std=100.0` → z = `-1, 0, 1`. For `[50, 150]` ddof=1 → `mean=100`, `std=sqrt((2500+2500)/1)=70.7107` → `-50/70.7107 = -0.707`.)*

---

## 6. Common Mistakes & Solutions

1. **Grouping by a categorical column without `observed=True` (Pandas 2.x)**
   - ❌ `df.groupby("unused_cat")["sales"].sum()` → explodes memory with all unused Cartesian combinations and emits `FutureWarning`
   - ✅ `df.groupby("unused_cat", observed=True)["sales"].sum()` (default in Pandas 3.0)

2. **Silently losing `NaN` groups**
   - ❌ `df.groupby("region")["amount"].sum()` drops rows where `region` is `NaN`! (Revenue totals won't reconcile!)
   - ✅ `df.groupby("region", dropna=False)["amount"].sum()`

3. **Confusing `count()` and `size()`**
   - ❌ Using `count()` on a nullable column to get row counts per group (under-counts rows with `NaN`)
   - ✅ Use `size()` (counts all rows) or `count()` explicitly when counting non-null observations

4. **Using `.apply()` for built-in reductions or transforms**
   - ❌ `df.groupby("k")["x"].apply(lambda g: g.mean())` (10–100x slower Python loop)
   - ✅ `df.groupby("k")["x"].mean()` or `.transform("mean")`

5. **Using `.shift()` / `.cumsum()` inside `groupby` without sorting first**
   - ❌ Unsorted timestamps produce nonsense lag features and running totals
   - ✅ `df = df.sort_values(["user_id", "ts"])` **before** calling `groupby("user_id")["amount"].shift(1)`

6. **Leaving `include_groups` unspecified in `groupby().apply()` (Pandas 2.2+/3.0)**
   - ❌ Emits `DeprecationWarning: DataFrameGroupBy.apply operated on the grouping columns`
   - ✅ Pass `include_groups=False` explicitly

---

## 7. When to Use Each Method

| Goal | Use | Example |
| --- | --- | --- |
| Summary table (1 row per group) | `.agg(...)` with named tuples | `groupby("u", as_index=False).agg(sum=("x", "sum"))` |
| Add group stat back to every row | `.transform(...)` | `df["x"] - df.groupby("u")["x"].transform("mean")` |
| Keep/drop entire groups by rule | `.filter(lambda g: ...)` | `groupby("u").filter(lambda g: len(g) >= 5)` |
| Sequence / lag / cumulative features | `.cumcount()`, `.cumsum()`, `.shift()` | Sort first, then compute per-entity history |
| Complex multi-column per-group logic | `.apply(fn, include_groups=False)` | Only when `agg`/`transform`/`filter` cannot express it |
| 2D matrix summary (rows × cols) | `pd.pivot_table()` | See [Pivot Tables](pivot_tables.md) |

---

## 8. Practice Exercises

1. **(Easy)** Compute total and average `amount` per `category` in `tx` using named aggregations and `as_index=False`.
   <details><summary>Solution</summary>

   ```python
   res = tx.groupby("category", as_index=False).agg(
       total=("amount", "sum"),
       average=("amount", "mean"),
   )
   print(res)
   #   category  total  average
   # 0    books   90.0     30.0
   # 1     tech  250.0     83.333333
   ```
   *(Verify: books = `20+30+40=90`, avg `30.0`; tech = `100+50+100=250`, avg `250/3=83.333333`.)*
   </details>

2. **(Easy)** Using `tx`, keep only rows belonging to users whose **total spend exceeds `100`**.
   <details><summary>Solution</summary>

   ```python
   big = tx.groupby("user_id").filter(lambda g: g["amount"].sum() > 100)
   print(big["user_id"].unique().tolist())
   # ['u1', 'u2']
   ```
   </details>

3. **(Medium)** Add a column `"diff_from_user_max"` equal to each transaction's `amount` minus that user's maximum `amount` (single line using `transform`).
   <details><summary>Solution</summary>

   ```python
   out = tx.assign(
       diff_from_user_max=lambda d: d["amount"] - d.groupby("user_id")["amount"].transform("max")
   )
   print(out["diff_from_user_max"].tolist())
   # [-80.0, 0.0, -70.0, -50.0, 0.0, 0.0]
   ```
   </details>

4. **(Medium)** Group by `["user_id", "category"]` and find the count and sum of `amount`, making sure the output has flat columns with no MultiIndex.
   <details><summary>Solution</summary>

   ```python
   res = tx.groupby(["user_id", "category"], as_index=False).agg(
       n_tx=("amount", "size"),
       spend=("amount", "sum"),
   )
   print(res)
   #   user_id category  n_tx  spend
   # 0      u1    books     1   20.0
   # 1      u1     tech     1  100.0
   # 2      u2    books     1   30.0
   # 3      u2     tech     2  150.0
   # 4      u3    books     1   40.0
   ```
   </details>

5. **(Medium)** Using `df_cat` above, compare total revenue with default `dropna=True` vs `dropna=False`. How much revenue would be silently lost?
   <details><summary>Solution</summary>

   ```python
   default_sum = df_cat.groupby(["tier", "region"], observed=True)["revenue"].sum().sum()
   safe_sum = df_cat.groupby(["tier", "region"], observed=True, dropna=False)["revenue"].sum().sum()
   print(f"default={default_sum}, safe={safe_sum}, lost={safe_sum - default_sum}")
   # default=60.0, safe=105.0, lost=45.0
   ```
   Rows with `region=NaN` (`15.0`) and `tier=NaN` (`30.0`) total `45.0` — silently dropped unless `dropna=False`!
   </details>

6. **(Advanced)** Given a sorted event log, compute `prev_amount` **and** `delta_from_prev` per `user_id`, filling the first event's `delta_from_prev` with `0.0`.
   <details><summary>Solution</summary>

   ```python
   res = tx.assign(
       prev_amount=lambda d: d.groupby("user_id")["amount"].shift(1),
       delta_from_prev=lambda d: (d["amount"] - d["prev_amount"]).fillna(0.0),
   )
   print(res[["user_id", "amount", "delta_from_prev"]])
   #   user_id  amount  delta_from_prev
   # 0      u1    20.0              0.0
   # 1      u1   100.0             80.0
   # 2      u2    30.0              0.0
   # 3      u2    50.0             20.0
   # 4      u2   100.0             50.0
   # 5      u3    40.0              0.0
   ```
   </details>

7. **(Advanced)** How do you compute a **weighted average** of `price` weighted by `qty` per `group` **without** slow `groupby().apply()`?
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({
       "group": ["A", "A", "B", "B"],
       "price": [10.0, 20.0, 30.0, 50.0],
       "qty": [1, 3, 2, 2],
   })

   # Pure vectorized arithmetic + agg (10-50x faster than apply!)
   res = (
       df.assign(pq=lambda d: d["price"] * d["qty"])
       .groupby("group", as_index=False)
       .agg(sum_pq=("pq", "sum"), sum_q=("qty", "sum"))
       .assign(weighted_avg=lambda d: d["sum_pq"] / d["sum_q"])
   )
   print(res[["group", "weighted_avg"]])
   #   group  weighted_avg
   # 0     A          17.5
   # 1     B          40.0
   ```
   *(Verify: A = `(10*1+20*3)/4 = 70/4 = 17.5`; B = `(30*2+50*2)/4 = 160/4 = 40.0`.)*
   </details>

---

## 9. Quick Revision Summary

- **`agg()`** reduces (1 row/group); **`transform()`** broadcasts (same length); **`filter()`** keeps whole groups; **`apply()`** is last-resort custom logic (`include_groups=False`).
- Prefer **named aggregations** + `as_index=False` for clean, flat column names.
- Always pass **`observed=True`** for categoricals in Pandas 2.x (default in 3.0).
- Pass **`dropna=False`** whenever null keys must reconcile with raw totals.
- Use `size()` for row counts (includes nulls), `count()` for non-null counts.
- Sort before `shift()`, `diff()`, `cumsum()`, `first()`, or `last()` inside groups.

## Related Notes

- [Series and DataFrames](series_and_dataframes.md)
- [Missing Values](missing_values.md)
- [Merge, Join, and Concat](merge_join_concat.md)
- [Sorting and Ranking](sorting_and_ranking.md)
- [Apply, Map, and Lambda](apply_map_lambda.md)
- [Pivot Tables](pivot_tables.md)
- [Performance Optimization](performance_optimization.md)
- [Pandas Cheatsheet](pandas_cheatsheet.md)
- [Data Preprocessing (ML)](../04_Machine_Learning/data_preprocessing.md)
- [Pandas Exercises](../09_Practice/pandas_exercises.md)
- [Pandas One-Page Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md)
