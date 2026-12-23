# `loc[]` and `iloc[]` (Exhaustive Guide)

Mastering label-based selection (`.loc[]`) versus integer-position selection (`.iloc[]`) eliminates the single largest source of subtle bugs in Pandas: off-by-one slices, `KeyError` on non-integer indices, misaligned boolean masks, and `SettingWithCopyWarning` / `ChainedAssignmentError`.

> **Pandas 2.x / 3.0 Note:**
> - **Copy-on-Write (CoW)** is mandatory in Pandas 3.0. All conditional updates **must** use single-step `.loc[row_mask, col_selector] = value` instead of chained indexing (`df[row_mask][col] = value`).
> - `.iloc` accepts **positional** integers, slices, integer lists, or **NumPy boolean arrays** (NOT Pandas Series with arbitrary non-RangeIndex labels).
> - Scalar fast accessors `.at[]` (label) and `.iat[]` (position) bypass Pandas indexing overhead for single-cell reads/writes.

---

## 1. Side-by-Side Comparison: `.loc[]` vs `.iloc[]` vs `.at[]` vs `.iat[]`

| Feature | `.loc[rows, cols]` | `.iloc[rows, cols]` | `.at[row, col]` | `.iat[row, col]` |
| --- | --- | --- | --- | --- |
| **Lookup basis** | Index & column **labels** | 0-based **integer positions** | Single label pair | Single integer position pair |
| **Slice stop endpoint** | **INCLUSIVE** (`"a":"c"` includes `"c"`) | **EXCLUSIVE** (`0:3` excludes `3`) | N/A (scalar only) | N/A (scalar only) |
| **Accepts boolean mask?** | ✅ Series or NumPy array (aligned by **index**) | ⚠️ NumPy array / Python list only (NOT Series with index) | ❌ No | ❌ No |
| **Accepts list of keys?** | ✅ List of labels `["a", "c"]` | ✅ List of ints `[0, 2]` | ❌ No | ❌ No |
| **Accepts callable?** | ✅ `df.loc[lambda d: d["x"] > 0]` | ✅ `df.iloc[lambda d: ...]` | ❌ No | ❌ No |
| **Negative indexing?** | ❌ Treated as label `-1` (`KeyError` if absent) | ✅ `-1` = last row/column | ❌ No | ✅ `-1` = last |
| **Safe assignment?** | ✅ Canonical way (`df.loc[mask, "c"] = v`) | ✅ Position-based (`df.iloc[0, 1] = v`) | ✅ Fast scalar write | ✅ Fast scalar write |
| **Speed on single cell** | Moderate | Moderate | **Fastest (label)** | **Fastest (position)** |
| **Duplicate index behavior** | Returns all matching rows (may change Series→DF) | Always unambiguous by position | Returns Series/array instead of scalar! | Always single scalar |

---

## 2. Important Syntax

| Goal | `.loc[]` Syntax | `.iloc[]` Syntax |
| --- | --- | --- |
| Single row (Series) | `df.loc["ORD-2"]` | `df.iloc[1]` |
| Single row (1-row DF) | `df.loc[["ORD-2"]]` | `df.iloc[[1]]` |
| Row slice | `df.loc["ORD-1":"ORD-3"]` *(includes `ORD-3`)* | `df.iloc[0:3]` *(rows `0, 1, 2`)* |
| Specific row & column | `df.loc["ORD-2", "amount"]` | `df.iloc[1, 1]` |
| Block selection | `df.loc["ORD-1":"ORD-3", ["customer", "amount"]]` | `df.iloc[0:3, 0:2]` |
| Last row / last column | `df.loc[df.index[-1], df.columns[-1]]` | `df.iloc[-1, -1]` |
| Boolean rows + cols | `df.loc[mask, ["customer", "amount"]]` | `df.iloc[mask.to_numpy(), [0, 1]]` |
| Safe scalar get/set | `df.at["ORD-2", "amount"] = 500.0` | `df.iat[1, 1] = 500.0` |
| Conditional mutation | `df.loc[df["amount"] > 300, "tier"] = "vip"` | — (prefer `.loc` for mask writes) |

---

## 3. Syntax Examples with Expected Outputs

### Sample Dataset (Custom String Index)

```python
import pandas as pd

orders = pd.DataFrame(
    {
        "customer": ["Asha", "Ben", "Cara", "Dev"],
        "amount": [120.0, 450.0, 310.0, 80.0],
        "status": ["shipped", "pending", "delivered", "cancelled"],
    },
    index=["ORD-1", "ORD-2", "ORD-3", "ORD-4"],
)
print(orders)
#       customer  amount     status
# ORD-1     Asha   120.0    shipped
# ORD-2      Ben   450.0    pending
# ORD-3     Cara   310.0  delivered
# ORD-4      Dev    80.0  cancelled
```

### 3.1 Inclusive `.loc` Slicing vs Exclusive `.iloc` Slicing

```python
# .loc slice INCLUDES BOTH start and stop labels ("ORD-3" IS included)
print(orders.loc["ORD-1":"ORD-3", ["customer", "amount"]])
#       customer  amount
# ORD-1     Asha   120.0
# ORD-2      Ben   450.0
# ORD-3     Cara   310.0

# .iloc slice EXCLUDES stop position (position 3 "ORD-4" is NOT included)
print(orders.iloc[0:3, 0:2])
#       customer  amount
# ORD-1     Asha   120.0
# ORD-2      Ben   450.0
# ORD-3     Cara   310.0

# Classic trap with integer index!
num_df = pd.DataFrame({"x": [10, 20, 30, 40]}, index=[0, 1, 2, 3])
print("loc[0:2]  ->", num_df.loc[0:2, "x"].tolist())   # 3 elements!
# loc[0:2]  -> [10, 20, 30]
print("iloc[0:2] ->", num_df.iloc[0:2, 0].tolist())    # 2 elements!
# iloc[0:2] -> [10, 20]
```

### 3.2 Negative Positions & Single Row/Cell Access

```python
# Last row and last column
print(orders.iloc[-1, -1])
# cancelled

# Reverse rows with iloc step
print(orders.iloc[::-1]["customer"].tolist())
# ['Dev', 'Cara', 'Ben', 'Asha']

# Single-row return shape: scalar label -> Series; list of labels -> DataFrame
print(type(orders.loc["ORD-2"]).__name__)     # Series
print(type(orders.loc[["ORD-2"]]).__name__)   # DataFrame

# Fast scalar accessors (.at / .iat)
print(orders.at["ORD-2", "amount"])
# 450.0
print(orders.iat[1, 1])
# 450.0
```

### 3.3 Boolean Masks with `.loc` vs `.iloc`

```python
mask = orders["amount"] >= 300

# .loc accepts a Pandas boolean Series directly (and aligns on index labels)
print(orders.loc[mask, ["customer", "status"]])
#       customer     status
# ORD-2      Ben    pending
# ORD-3     Cara  delivered

# .iloc requires a NumPy boolean array (or Python list) — NOT a Pandas Series!
print(orders.iloc[mask.to_numpy(), [0, 2]])
#       customer     status
# ORD-2      Ben    pending
# ORD-3     Cara  delivered

# Callable inside .loc (great for method chaining without temp variables)
print(orders.loc[lambda d: d["status"] == "shipped", "customer"].tolist())
# ['Asha']
```

### 3.4 Safe Assignment with `.loc` (Zero `SettingWithCopyWarning` / CoW-Safe)

```python
df = orders.copy()

# Create/update column conditionally in a SINGLE .loc step
df["priority"] = "normal"
df.loc[df["amount"] >= 300, "priority"] = "high"
df.loc[df["status"] == "cancelled", ["amount", "priority"]] = [0.0, "none"]

print(df)
#       customer  amount     status priority
# ORD-1     Asha   120.0    shipped   normal
# ORD-2      Ben   450.0    pending     high
# ORD-3     Cara   310.0  delivered     high
# ORD-4      Dev     0.0  cancelled     none

# Scalar update with .at (fast in rare single-cell updates)
df.at["ORD-1", "status"] = "delivered"
print(df.at["ORD-1", "status"])
# delivered
```

### 3.5 Duplicate Index & Non-Integer Index Gotchas

```python
# Duplicate index labels
dup = pd.DataFrame(
    {"val": [10, 20, 30]},
    index=["a", "a", "b"],
)
print(type(dup.loc["a"]).__name__)  # DataFrame (2 rows!)
print(type(dup.loc["b"]).__name__)  # Series (1 row!)
# Always pass a list if downstream code expects a DataFrame:
print(type(dup.loc[["b"]]).__name__)  # DataFrame

# Uniqueness check before using .loc / .at for scalar lookups
print("is_unique:", dup.index.is_unique)
# is_unique: False

# Non-integer index: df.loc[0] raises KeyError!
print("ORD-1" in orders.index, 0 in orders.index)
# True False

# Unsorted index slicing: .loc["b":"a"] fails with KeyError or empty result if non-monotonic
unsorted = pd.DataFrame({"val": [1, 2, 3]}, index=[20, 10, 30])
# unsorted.loc[10:25]  -> KeyError: 'Cannot get right slice bound for non-unique/unsorted index'
print(unsorted.sort_index().loc[10:25]["val"].tolist())
# [2, 1]
```

---

## 4. Practical Real-World Examples

### Example A: Time-Series Train / Test Split (No Data Leakage)

```python
import pandas as pd

dates = pd.date_range("2026-01-01", periods=6, freq="D")
ts = pd.DataFrame({"sales": [100, 110, 105, 130, 125, 150]}, index=dates)

# Label-based date slicing (.loc is INCLUSIVE on both endpoints!)
train = ts.loc["2026-01-01":"2026-01-04"]
test = ts.loc["2026-01-05":"2026-01-06"]
print(len(train), len(test))
# 4 2

# Positional 80/20-style split (works regardless of index type)
split = int(len(ts) * 0.67)  # 4
train_p, test_p = ts.iloc[:split], ts.iloc[split:]
print(len(train_p), len(test_p))
# 4 2
```

### Example B: Rule-Based Labeling & Data Cleaning in One Pass

```python
import pandas as pd

tickets = pd.DataFrame({
    "ticket_id": [1, 2, 3, 4],
    "wait_min": [5, 45, 120, 15],
    "plan": ["free", "pro", "enterprise", "free"],
    "sla_breach": [False, False, False, False],
})

# Apply business rules safely with .loc
tickets.loc[(tickets["plan"] == "pro") & (tickets["wait_min"] > 30), "sla_breach"] = True
tickets.loc[(tickets["plan"] == "enterprise") & (tickets["wait_min"] > 15), "sla_breach"] = True
print(tickets[["ticket_id", "plan", "sla_breach"]])
#    ticket_id        plan  sla_breach
# 0          1        free       False
# 1          2         pro        True
# 2          3  enterprise        True
# 3          4        free       False
```

---

## 5. Common Mistakes & Solutions

1. **Chained assignment (`SettingWithCopyWarning` in 2.x, `ChainedAssignmentError` in 3.0)**
   - ❌ `orders[orders["amount"] > 300]["status"] = "vip"`
   - ✅ `orders.loc[orders["amount"] > 300, "status"] = "vip"`

2. **Passing a Pandas boolean Series to `.iloc`**
   - ❌ `orders.iloc[orders["amount"] > 300, 0]` → `ValueError: iLocation based boolean indexing cannot use an indexable as a mask`
   - ✅ `orders.loc[orders["amount"] > 300, "customer"]` OR `orders.iloc[(orders["amount"] > 300).to_numpy(), 0]`

3. **Assuming `.loc[0:5]` returns 5 rows**
   - ❌ `df.loc[0:5]` returns **6 rows** (labels `0, 1, 2, 3, 4, 5` are all included!)
   - ✅ `df.iloc[0:5]` returns **5 rows** (positions `0, 1, 2, 3, 4`)

4. **Using `.loc[0]` after dropping rows or setting a custom index**
   - ❌ `after_filter.loc[0]` → `KeyError: 0` if row with label `0` was filtered out
   - ✅ `after_filter.iloc[0]` (first row by position) or `reset_index(drop=True)` first

5. **Using `.loc[-1]` expecting the last row**
   - ❌ `df.loc[-1]` → `KeyError: -1`
   - ✅ `df.iloc[-1]`

6. **Slicing an unsorted index with `.loc[low:high]`**
   - ❌ `unsorted.loc[10:25]` → `KeyError` (when bounds aren't in the index) or misleading row order
   - ✅ `unsorted.sort_index().loc[10:25]`

7. **Using `.at` on a non-unique index**
   - ❌ `dup.at["a", "val"]` returns a `Series`, breaking code that expects a scalar
   - ✅ Check `df.index.is_unique` first, or use `.iat[row_pos, col_pos]`

---

## 6. When to Use Each Method

| Scenario | Use | Why |
| --- | --- | --- |
| Select/slice by column names, IDs, or dates | `.loc[]` | Self-documenting & immune to column reordering |
| Select first/last `k` rows or train/test split by count | `.iloc[]` | Unambiguous 0-based positional slicing |
| Conditional assignment / updating multiple columns | `.loc[mask, cols] = val` | Atomic, CoW-safe, no chained assignment |
| Single scalar read/write in a tight lookup | `.at[]` / `.iat[]` | Lower overhead than `.loc`/`.iloc` |
| Duplicate index where row count must be predictable | `.loc[[label]]` or `.iloc[pos]` | Guarantees DataFrame (list) or exact single row (int) |
| Chained pipeline filter depending on prior step | `.loc[lambda d: ...]` | Avoids temporary variable names |

---

## 7. Practice Exercises

1. **(Easy)** From `orders` (index `["ORD-1", "ORD-2", "ORD-3", "ORD-4"]`), select rows `"ORD-2"` through `"ORD-4"` and column `"amount"` using `.loc`. How many rows are returned?
   <details><summary>Solution</summary>

   ```python
   res = orders.loc["ORD-2":"ORD-4", "amount"]
   print(len(res), res.tolist())
   # 3 [450.0, 310.0, 80.0]
   ```
   `.loc` slicing is inclusive of both endpoints (`ORD-2`, `ORD-3`, `ORD-4`).
   </details>

2. **(Easy)** Select the last 2 rows and first 2 columns of `orders` using `.iloc`.
   <details><summary>Solution</summary>

   ```python
   print(orders.iloc[-2:, :2])
   #       customer  amount
   # ORD-3     Cara   310.0
   # ORD-4      Dev    80.0
   ```
   </details>

3. **(Medium)** Filter `orders` where `amount > 100` and select columns `["customer", "status"]` using **both** `.loc` and `.iloc`.
   <details><summary>Solution</summary>

   ```python
   m = orders["amount"] > 100
   a = orders.loc[m, ["customer", "status"]]
   b = orders.iloc[m.to_numpy(), [0, 2]]
   assert a.equals(b)
   print(a)
   #       customer     status
   # ORD-1     Asha    shipped
   # ORD-2      Ben    pending
   # ORD-3     Cara  delivered
   ```
   </details>

4. **(Medium)** Rewrite `df[df["amount"] < 100]["status"] = "small"` into safe Pandas 2.x/3.0 syntax and confirm the update takes effect.
   <details><summary>Solution</summary>

   ```python
   df = orders.copy()
   df.loc[df["amount"] < 100, "status"] = "small"
   print(df.at["ORD-4", "status"])
   # small
   ```
   </details>

5. **(Medium)** Given `s_df = pd.DataFrame({"v": [10, 20, 30]}, index=[5, 10, 15])`, what is the difference between `s_df.loc[5:10]` and `s_df.iloc[0:1]`?
   <details><summary>Solution</summary>

   `s_df.loc[5:10]` matches **labels** `5` through `10` inclusive → **2 rows** (`[10, 20]`).
   `s_df.iloc[0:1]` matches **position** `0` exclusive of `1` → **1 row** (`[10]`).
   </details>

6. **(Advanced)** Given a DataFrame with an unsorted `DatetimeIndex`, slice all rows between `"2026-01-02"` and `"2026-01-04"` reliably.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame(
       {"val": [3, 1, 4, 2]},
       index=pd.to_datetime(["2026-01-04", "2026-01-01", "2026-01-03", "2026-01-02"]),
   )
   res = df.sort_index().loc["2026-01-02":"2026-01-04"]
   print(res["val"].tolist())
   # [2, 4, 3]
   ```
   </details>

7. **(Advanced)** Given a DataFrame where index `"u1"` appears twice and `"u2"` appears once, write a helper function `get_user_rows(df, uid)` that **always** returns a `DataFrame` (never a `Series`).
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   def get_user_rows(df: pd.DataFrame, uid: str) -> pd.DataFrame:
       return df.loc[[uid]]

   sample = pd.DataFrame({"score": [10, 20, 30]}, index=["u1", "u1", "u2"])
   print(type(get_user_rows(sample, "u2")).__name__, get_user_rows(sample, "u2").shape)
   # DataFrame (1, 1)
   print(type(get_user_rows(sample, "u1")).__name__, get_user_rows(sample, "u1").shape)
   # DataFrame (2, 1)
   ```
   </details>

---

## 8. Quick Revision Summary

- `.loc` = **labels**, **inclusive** stop slicing, accepts Pandas boolean `Series`.
- `.iloc` = **0-based positions**, **exclusive** stop slicing, needs `.to_numpy()` for boolean masks.
- `.at` / `.iat` = fastest **single scalar** lookup/update (verify `index.is_unique` before `.at`).
- Always mutate with `df.loc[mask, col] = val` — never chained brackets (mandatory under Pandas 3.0 CoW).
- Pass a list `df.loc[[label]]` if downstream code always expects a `DataFrame`.
- Call `sort_index()` before label-range slicing on an unsorted index.

## Related Notes

- [Series and DataFrames](series_and_dataframes.md)
- [Indexing and Filtering](indexing_and_filtering.md)
- [Adding, Updating, and Deleting](adding_updating_deleting.md)
- [Sorting and Ranking](sorting_and_ranking.md)
- [Performance Optimization](performance_optimization.md)
- [Pandas Cheatsheet](pandas_cheatsheet.md)
- [NumPy Indexing and Slicing](../02_NumPy/indexing_and_slicing.md)
- [Pandas Exercises](../09_Practice/pandas_exercises.md)
- [Pandas One-Page Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md)
