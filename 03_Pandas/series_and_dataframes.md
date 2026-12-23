# Series and DataFrames

`Series` (1D labeled array) and `DataFrame` (2D labeled table of columns sharing a common row index) are the two foundational data structures in Pandas. Every column in a `DataFrame` is a `Series` backed by a NumPy or PyArrow buffer, allowing fast vectorized operations alongside rich metadata like row indices and dtypes.

> **Pandas 2.x / 3.0 Note:**
> - **Strings:** Legacy Pandas stored text as Python `object` dtype (slow, high memory, mixes strings with arbitrary objects). Pandas 2.x introduced opt-in nullable `"string"` (`StringDtype`) and PyArrow-backed strings (`dtype_backend="pyarrow"`). In **Pandas 3.0**, the dedicated string dtype (`str` / PyArrow-backed `StringDtype` when `pyarrow` is installed) is the **default** for text columns.
> - **Nullable Dtypes:** Use capitalized nullable dtypes (`"Int64"`, `"Float64"`, `"boolean"`, `"string"`) when columns contain missing values; they use the singleton `pd.NA` instead of forcing integer columns to `float64` with `np.nan`.
> - **Copy-on-Write (CoW):** Opt-in in Pandas 2.x and **mandatory in Pandas 3.0**. Extracting a column/slice behaves logically like a copy while deferring actual memory copying until mutation.

---

## 1. Important Syntax

| Operation | Syntax | Return Type / Notes |
| --- | --- | --- |
| Create Series from list | `pd.Series(data, index=..., name=..., dtype=...)` | 1D `Series` |
| Create Series from dict | `pd.Series({"a": 1, "b": 2})` | Dict keys become index labels |
| Create DataFrame from dict of lists | `pd.DataFrame({"col1": [...], "col2": [...]})` | Column-oriented construction (most common) |
| Create DataFrame from list of dicts | `pd.DataFrame([{"a": 1}, {"a": 2, "b": 3}])` | Missing keys become `NaN` / `pd.NA` |
| Create DataFrame from list of tuples | `pd.DataFrame(rows, columns=["a", "b"])` | Row-oriented (common from SQL cursors) |
| Create DataFrame from NumPy array | `pd.DataFrame(arr, index=..., columns=...)` | Zero-copy view when possible (until CoW write) |
| Create DataFrame from dataclasses | `pd.DataFrame(dataclass_list)` | Works directly on lists of `@dataclass` objects |
| Cast dtype | `df.astype({"col": "Int64", "cat": "category"})` | Returns new DataFrame with updated dtypes |
| Rename columns / index | `df.rename(columns={"old": "new"})` | Also supports `index={...}` or callable `str.lower` |
| Set / reset index | `df.set_index("id")`, `df.reset_index(drop=False)` | Moves column into/out of the row index |
| Convert to NumPy array | `df.to_numpy(dtype=..., copy=False)` | Preferred over legacy `.values` |

---

## 2. Commonly Used Methods & Functions

| Attribute / Method | Purpose | Typical Use Case |
| --- | --- | --- |
| `df.shape` | Tuple `(n_rows, n_cols)` | Quick size sanity check after joins/filters |
| `df.columns` / `df.index` | Column labels / row index object | Schema inspection and index alignment |
| `df.dtypes` | `Series` mapping each column name to its dtype | Spotting accidental `object` numeric columns |
| `df.head(n)` / `df.tail(n)` | First / last `n` rows (default `5`) | Quick visual check |
| `df.sample(n, frac, random_state)` | Random row sample | Unbiased spot-checking (unlike `head()`) |
| `df.info(memory_usage="deep")` | Non-null counts, dtypes, and true memory usage | First step of every EDA notebook |
| `df.describe(include="all")` | Summary stats (percentiles, count, unique, top, freq) | Spotting outliers, skew, and constant columns |
| `df.memory_usage(deep=True)` | Byte size per column (measures actual string objects) | Finding memory bottlenecks before optimization |
| `df.astype(dtype)` | Cast one or multiple columns | Downcasting floats/ints or enabling `category` |
| `df.rename(columns=...)` | Rename column or index labels | Standardizing snake_case column names |
| `df.set_index(keys)` | Promote column(s) to row index (or `MultiIndex`) | Setting `order_id` or `timestamp` as index |
| `df.reset_index(drop=...)` | Move index back to regular column(s) | Flattening index after `groupby` or filtering |
| `df.to_numpy()` | Export underlying values as `np.ndarray` | Passing features `X` to NumPy / PyTorch / sklearn |

---

## 3. Syntax Examples with Expected Outputs

### 3.1 Creating `Series` and `DataFrame` Objects

```python
from dataclasses import dataclass
import numpy as np
import pandas as pd

# 1. Series from dict and NumPy array
stock = pd.Series({"SKU-1": 42, "SKU-2": 0, "SKU-3": 19}, name="units_in_stock")
print(stock)
# SKU-1    42
# SKU-2     0
# SKU-3    19
# Name: units_in_stock, dtype: int64

# 2. DataFrame from dict of lists (column-oriented)
orders = pd.DataFrame({
    "order_id": [101, 102, 103, 104],
    "customer": pd.Series(["Asha", "Ben", "Cara", "Dev"], dtype="string"),
    "amount": [100.0, 200.0, 300.0, 400.0],
    "status": pd.Categorical(
        ["shipped", "pending", "delivered", "shipped"],
        categories=["pending", "shipped", "delivered"],
        ordered=True,
    ),
})
print(orders)
#    order_id customer  amount     status
# 0       101     Asha   100.0    shipped
# 1       102      Ben   200.0    pending
# 2       103     Cara   300.0  delivered
# 3       104      Dev   400.0    shipped

# 3. From list of dicts (missing keys become NaN)
events = pd.DataFrame([
    {"user_id": 1, "event": "click"},
    {"user_id": 2, "event": "purchase", "value": 49.99},
])
print(events)
#    user_id     event  value
# 0        1     click    NaN
# 1        2  purchase  49.99

# 4. From list of tuples (e.g., SQL query rows)
rows = [("node-a", 0.72), ("node-b", 0.45)]
telemetry = pd.DataFrame(rows, columns=["host", "cpu_load"])
print(telemetry)
#      host  cpu_load
# 0  node-a      0.72
# 1  node-b      0.45

# 5. From NumPy 2D array
arr = np.array([[10, 20], [30, 40]], dtype=np.float32)
features = pd.DataFrame(arr, index=["s1", "s2"], columns=["f1", "f2"])
print(features)
#       f1    f2
# s1  10.0  20.0
# s2  30.0  40.0

# 6. From dataclasses (supported natively in Pandas)
@dataclass
class UserRecord:
    user_id: int
    tier: str
    churned: bool

users = pd.DataFrame([
    UserRecord(1, "pro", False),
    UserRecord(2, "free", True),
])
print(users)
#    user_id  tier  churned
# 0        1   pro    False
# 1        2  free     True
```

### 3.2 Modern Dtypes: `StringDtype`, Nullable `Int64`, `category`, and `pd.NA` vs `np.nan`

```python
import numpy as np
import pandas as pd

# Legacy NumPy int64 CANNOT hold missing values -> silently promotes to float64
s_legacy = pd.Series([10, 20, None])
print(s_legacy)
# 0    10.0
# 1    20.0
# 2     NaN
# dtype: float64

# Nullable Int64 preserves exact integer values and uses pd.NA
s_nullable = pd.Series([10, 20, pd.NA], dtype="Int64")
print(s_nullable)
# 0      10
# 1      20
# 2    <NA>
# dtype: Int64

# StringDtype ("string") vs legacy object dtype
s_str = pd.Series(["alpha", "beta", None], dtype="string")
print(s_str)
# 0    alpha
# 1     beta
# 2     <NA>
# dtype: string

# Nullable boolean (supports True, False, pd.NA)
s_bool = pd.Series([True, False, pd.NA], dtype="boolean")
print(s_bool.dtype)
# boolean

# Ordered categorical allows meaningful comparison & sorting
priority = pd.Series(
    ["low", "high", "medium", "low"],
    dtype=pd.CategoricalDtype(["low", "medium", "high"], ordered=True),
)
print(priority > "low")
# 0    False
# 1     True
# 2     True
# 3    False
# dtype: bool

# Key difference: pd.NA propagates three-valued logic; np.nan evaluates False
print(pd.NA == pd.NA)   # <NA>
print(np.nan == np.nan) # False
print(pd.isna(pd.NA), pd.isna(np.nan), pd.isna(None))  # True True True
```

### 3.3 Inspecting Structure, Schema, and Memory Usage

```python
print(orders.shape)           # (4, 4)
print(list(orders.columns))   # ['order_id', 'customer', 'amount', 'status']
print(orders.index)           # RangeIndex(start=0, stop=4, step=1)
print(orders.dtypes)
# order_id       int64
# customer      string
# amount       float64
# status      category
# dtype: object

print(orders.describe())
#          order_id      amount
# count    4.000000    4.000000
# mean   102.500000  250.000000
# std      1.290994  129.099445
# min    101.000000  100.000000
# 25%    101.750000  175.000000
# 50%    102.500000  250.000000
# 75%    103.250000  325.000000
# max    104.000000  400.000000

print(orders.head(2))
#    order_id customer  amount   status
# 0       101     Asha   100.0  shipped
# 1       102      Ben   200.0  pending

print(orders.tail(1))
#    order_id customer  amount   status
# 3       104      Dev   400.0  shipped

print(orders.sample(2, random_state=42))
#    order_id customer  amount     status
# 1       102      Ben   200.0    pending
# 3       104      Dev   400.0    shipped

orders.info()
# <class 'pandas.core.frame.DataFrame'>
# RangeIndex: 4 entries, 0 to 3
# Data columns (total 4 columns):
#  #   Column    Non-Null Count  Dtype
# ---  ------    --------------  -----
#  0   order_id  4 non-null      int64
#  1   customer  4 non-null      string
#  2   amount    4 non-null      float64
#  3   status    4 non-null      category
# dtypes: category(1), float64(1), int64(1), string(1)
# memory usage: 394.0 bytes

# Exact byte usage per column (deep=True inspects Python string objects)
print(orders.memory_usage(deep=True))
# Index       132
# order_id     32
# customer    240
# amount       32
# status      318
# dtype: int64
```

### 3.4 `astype`, `rename`, `set_index`, `reset_index`, and `to_numpy()`

```python
clean = (
    orders
    .rename(columns={"amount": "amount_usd"})
    .astype({"order_id": "int32", "amount_usd": "float32"})
    .set_index("order_id")
)
print(clean)
#          customer  amount_usd     status
# order_id
# 101          Asha       100.0    shipped
# 102           Ben       200.0    pending
# 103          Cara       300.0  delivered
# 104           Dev       400.0    shipped

# Move index back to a regular column (drop=False preserves order_id)
flat = clean.reset_index()
print(list(flat.columns))
# ['order_id', 'customer', 'amount_usd', 'status']

# Export numeric matrix for ML libraries (preferred over legacy .values)
X = orders[["order_id", "amount"]].to_numpy(dtype=np.float32)
print(X.shape, X.dtype)
# (4, 2) float32
```

---

## 4. Practical Real-World Examples

### Example A: Schema Audit & Memory Optimization for Sensor Logs

```python
import pandas as pd

raw_logs = pd.DataFrame({
    "sensor_id": ["S01", "S02", "S01", "S02"],
    "temp_c": [23.4, 24.1, 23.8, 25.0],
    "error_code": [0, 0, None, 2],          # floats due to None
    "region": ["us-east", "us-west", "us-east", "us-west"],
})

# Audit before casting
print(raw_logs.dtypes)
# sensor_id      object
# temp_c        float64
# error_code    float64
# region         object
# dtype: object

# Convert to explicit, ML/storage-friendly schema
logs = raw_logs.astype({
    "sensor_id": "category",
    "temp_c": "float32",
    "error_code": "Int8",     # nullable 8-bit integer!
    "region": "category",
})
print(logs.dtypes)
# sensor_id     category
# temp_c         float32
# error_code        Int8
# region        category
# dtype: object
```

### Example B: Preparing Clean Feature Matrices for PyTorch / scikit-learn

```python
import numpy as np
import pandas as pd

churn_df = pd.DataFrame({
    "user_id": [1, 2, 3],
    "tenure_mo": [12, 3, 24],
    "monthly_usd": [50.0, 20.0, 80.0],
    "churned": [0, 1, 0],
}).set_index("user_id")

feature_cols = ["tenure_mo", "monthly_usd"]
X = churn_df[feature_cols].to_numpy(dtype=np.float32)
y = churn_df["churned"].to_numpy(dtype=np.int64)

print(X.shape, y.shape)
# (3, 2) (3,)
```

---

## 5. Common Mistakes & Solutions

1. **Using `.values` instead of `.to_numpy()`**
   - ❌ `arr = df.values` (ambiguous dtype with mixed ExtensionArrays like `Int64`/`string`/tz-aware datetimes; returns `object` unpredictably)
   - ✅ `arr = df.to_numpy(dtype="float32", na_value=np.nan)` (explicit dtype & missing-value handling)

2. **Checking memory with `df.info()` without `memory_usage="deep"`**
   - ❌ `df.info()` (for `object` strings, counts only 8-byte pointers, hiding gigabytes of Python string overhead)
   - ✅ `df.info(memory_usage="deep")` or `df.memory_usage(deep=True)`

3. **Comparing against `pd.NA` or `np.nan` with `==`**
   - ❌ `if val == pd.NA:` (raises `TypeError: boolean value of NA is ambiguous`!)
   - ❌ `if val == np.nan:` (always `False`!)
   - ✅ `if pd.isna(val):` (works uniformly for `None`, `np.nan`, `pd.NA`, `pd.NaT`)

4. **Using `astype("int64")` on a column containing missing values**
   - ❌ `s.astype("int64")` (raises `IntCastingNaNError: Cannot convert non-finite values (NA or inf) to integer`)
   - ✅ `s.astype("Int64")` (nullable integer) or fill missing values first

5. **Forgetting `reset_index(drop=True)` after discarding the old index**
   - ❌ `df.reset_index()` creates an unwanted `"index"` column (`level_0` if it already exists)
   - ✅ `df.reset_index(drop=True)` drops the old index cleanly when it carries no meaning

---

## 6. When to Use Each Method

| Need | Use | Avoid | Why |
| --- | --- | --- | --- |
| Text column (Pandas 2.x/3.0) | `"string"` (or `"string[pyarrow]"`) | `"object"` | Type-safe, NA-consistent, lower memory & faster Arrow ops |
| Integer column with nulls | `"Int64"` / `"Int32"` / `"Int8"` | `"float64"` | Keeps exact integer semantics (no `.0` or 64-bit precision loss on huge IDs) |
| Low-cardinality string column | `"category"` | `"string"` / `"object"` | Huge RAM savings & faster `groupby` / joins |
| Export to NumPy/PyTorch | `.to_numpy()` | `.values` | Explicit `dtype`, `copy`, and `na_value` parameters |
| Quick random spot-check | `.sample(5, random_state=42)` | `.head(5)` | Avoids bias from sorted timestamps/IDs |
| True RAM audit | `.memory_usage(deep=True)` | `.memory_usage()` | Counts actual string buffer bytes, not just pointers |

---

## 7. Practice Exercises

1. **(Easy)** Create a `Series` named `"latency_ms"` with values `[12.5, 45.0, 18.2]` and index `["api", "db", "cache"]`. Print its `dtype` and `name`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   latency = pd.Series([12.5, 45.0, 18.2], index=["api", "db", "cache"], name="latency_ms")
   print(latency.dtype, latency.name)
   # float64 latency_ms
   ```
   </details>

2. **(Easy)** Build a `DataFrame` from the list of tuples `[("A", 10), ("B", 25), ("C", 15)]` with columns `["item", "qty"]`, then rename `"qty"` to `"quantity"`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame([("A", 10), ("B", 25), ("C", 15)], columns=["item", "qty"])
   df = df.rename(columns={"qty": "quantity"})
   print(df)
   #   item  quantity
   # 0    A        10
   # 1    B        25
   # 2    C        15
   ```
   </details>

3. **(Medium)** Create a `DataFrame` with a nullable integer column `"age"` containing `[21, pd.NA, 30]` and a `"string"` column `"city"` containing `["Delhi", None, "Pune"]`. Verify that `"age"` is NOT converted to `float64` and count missing values with `isna().sum()`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({
       "age": pd.Series([21, pd.NA, 30], dtype="Int64"),
       "city": pd.Series(["Delhi", None, "Pune"], dtype="string"),
   })
   print(df.dtypes)
   # age      Int64
   # city    string
   # dtype: object
   print(df.isna().sum())
   # age     1
   # city    1
   # dtype: int64
   ```
   </details>

4. **(Medium)** Define a `@dataclass` `SensorReading(sensor_id: str, voltage: float, ok: bool)`, instantiate 3 readings, build a `DataFrame`, and set `"sensor_id"` as the index.
   <details><summary>Solution</summary>

   ```python
   from dataclasses import dataclass
   import pandas as pd

   @dataclass
   class SensorReading:
       sensor_id: str
       voltage: float
       ok: bool

   readings = [
       SensorReading("S1", 3.3, True),
       SensorReading("S2", 2.9, False),
       SensorReading("S3", 3.25, True),
   ]
   df = pd.DataFrame(readings).set_index("sensor_id")
   print(df)
   #            voltage     ok
   # sensor_id
   # S1            3.30   True
   # S2            2.90  False
   # S3            3.25   True
   ```
   </details>

5. **(Medium)** Convert an ordered categorical column `["small", "large", "medium", "small"]` with order `small < medium < large`, and verify which rows are strictly greater than `"small"`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   sizes = pd.Series(
       ["small", "large", "medium", "small"],
       dtype=pd.CategoricalDtype(["small", "medium", "large"], ordered=True),
   )
   print(sizes[sizes > "small"].tolist())
   # ['large', 'medium']
   ```
   </details>

6. **(Advanced)** Given a `DataFrame` with 2 columns `["x1", "x2"]` where `"x1"` has dtype `"Int64"` and contains one `pd.NA`, export it to a `float32` NumPy array with missing values replaced by `-1.0` without mutating the original `DataFrame`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import pandas as pd

   df = pd.DataFrame({
       "x1": pd.Series([1, pd.NA, 3], dtype="Int64"),
       "x2": [4.0, 5.0, 6.0],
   })
   arr = df.to_numpy(dtype=np.float32, na_value=-1.0)
   print(arr)
   # [[ 1.  4.]
   #  [-1.  5.]
   #  [ 3.  6.]]
   print(arr.dtype)
   # float32
   ```
   </details>

7. **(Advanced)** Why does `pd.Series([1, 2, pd.NA], dtype="Int64").to_numpy()` produce an `object` array while `df.to_numpy(dtype="float64", na_value=np.nan)` produces a contiguous numeric `float64` array?
   <details><summary>Solution</summary>

   NumPy's native `int64` dtype has no sentinel for missing values (`pd.NA` is a Python singleton), so calling `.to_numpy()` without specifying `dtype`/`na_value` falls back to an `object` array holding Python ints and `pd.NA`. Passing `dtype="float64", na_value=np.nan` maps `pd.NA` to IEEE-754 `NaN`, producing a fast contiguous C-order `float64` buffer suitable for BLAS, scikit-learn, and PyTorch.
   </details>

---

## 8. Quick Revision Summary

- `Series` = 1D labeled array; `DataFrame` = 2D dict-like container of aligned `Series`.
- Prefer **nullable extension dtypes** (`"string"`, `"Int64"`, `"Float64"`, `"boolean"`) and `"category"` over legacy `object`.
- Use `pd.isna(x)` to test for `None`, `np.nan`, `pd.NA`, or `pd.NaT` — never `==`.
- Always check `df.info(memory_usage="deep")` and `df.dtypes` first on any new dataset.
- Export to NumPy with `.to_numpy(dtype=..., na_value=...)`, not `.values`.
- Use `set_index` / `reset_index(drop=True)` cleanly to avoid stray `"index"` columns.

## Related Notes

- [Data Loading and Saving](data_loading_and_saving.md)
- [Indexing and Filtering](indexing_and_filtering.md)
- [loc and iloc](loc_iloc.md)
- [Adding, Updating, and Deleting](adding_updating_deleting.md)
- [Missing Values](missing_values.md)
- [GroupBy and Aggregation](groupby_and_aggregation.md)
- [Performance Optimization](performance_optimization.md)
- [Pandas Cheatsheet](pandas_cheatsheet.md)
- [NumPy Array Creation](../02_NumPy/array_creation.md)
- [Data Preprocessing (ML)](../04_Machine_Learning/data_preprocessing.md)
- [Pandas Exercises](../09_Practice/pandas_exercises.md)
- [Pandas One-Page Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md)
