# Data Loading and Saving

Real-world ML and analytics pipelines spend substantial time reading from and persisting to storage — CSV logs, Parquet data lakes, Feather scratch caches, JSON/JSONL API dumps, Excel reports, and SQL databases. Picking the right file format and reader options cuts load time and memory usage by 5–20x.

> **Pandas 2.x / 3.0 Note:**
> - **PyArrow Backend:** Passing `engine="pyarrow"` and `dtype_backend="pyarrow"` (requires `pip install pyarrow`) dramatically accelerates `read_csv` and `read_parquet` and preserves exact string/nullable schemas.
> - **String Defaults:** In Pandas 3.0, text read from CSV/JSON/Parquet uses the new default string dtype (`str` / Arrow-backed `StringDtype`) instead of legacy `object`.
> - **Always pass `index=False`** on `to_csv` / `to_parquet` unless the index holds meaningful keys; otherwise reading the file back creates an extra `"Unnamed: 0"` column.

---

## 1. Important Syntax

| Format | Read Function | Write Method | Key Arguments |
| --- | --- | --- | --- |
| CSV / TSV | `pd.read_csv(path, ...)` | `df.to_csv(path, index=False)` | `sep`, `usecols`, `dtype`, `parse_dates`, `na_values`, `chunksize`, `compression`, `engine` |
| Parquet | `pd.read_parquet(path, ...)` | `df.to_parquet(path, index=False)` | `engine="pyarrow"`, `columns`, `compression="snappy"/"zstd"`, `partition_cols` |
| Feather | `pd.read_feather(path, ...)` | `df.to_feather(path)` | `columns`, `dtype_backend="pyarrow"` |
| JSON / JSONL | `pd.read_json(path, ...)` | `df.to_json(path, orient="records", lines=True)` | `lines=True` (NDJSON/JSONL), `orient`, `dtype_backend` |
| Excel | `pd.read_excel(path, ...)` | `df.to_excel(path, index=False)` | `sheet_name`, `engine="openpyxl"`, `usecols`, `skiprows` |
| SQL | `pd.read_sql(query, con)` | `df.to_sql(name, con, if_exists="replace", index=False)` | `params`, `chunksize`, `parse_dates` |
| Clipboard | `pd.read_clipboard()` | `df.to_clipboard(index=False)` | Quick ad-hoc copy/paste from spreadsheets |
| In-memory Buffer | `pd.read_csv(io.StringIO(text))` | `df.to_csv(buf, index=False)` | Unit tests, API responses, streaming zip/tar bytes |

---

## 2. Commonly Used Methods & Parameters

| Parameter | Function(s) | Effect |
| --- | --- | --- |
| `usecols=[...]` / `columns=[...]` | `read_csv`, `read_excel` / `read_parquet`, `read_feather` | Reads only needed columns (saves RAM & I/O; Parquet skips unread column chunks on disk) |
| `dtype={...}` | `read_csv`, `read_json`, `read_excel` | Prevents slow type inference and preserves leading zeros (e.g., `zip_code: "string"`) |
| `parse_dates=[...]` | `read_csv`, `read_excel`, `read_sql` | Parses date/timestamp strings straight into `datetime64[ns]` |
| `na_values=[...]` | `read_csv`, `read_excel` | Maps custom sentinels (`"NA"`, `"-999"`, `"?"`, `"null"`) to `NaN` |
| `chunksize=N` | `read_csv`, `read_sql` | Returns an iterator of `DataFrame`s of `N` rows for out-of-core processing |
| `nrows=N` | `read_csv`, `read_excel` | Peeks at the first `N` rows of a huge file before loading everything |
| `compression="infer"` | `read_csv`, `to_csv` | Reads/writes `.gz`, `.bz2`, `.zip`, `.xz`, `.zst` transparently |
| `engine="pyarrow"` | `read_csv`, `read_parquet`, `to_parquet` | Multi-threaded Arrow CSV parser / Parquet engine |
| `index=False` | `to_csv`, `to_excel`, `to_parquet`, `to_sql` | Avoids saving a meaningless `0, 1, 2, ...` RangeIndex |

---

## 3. Syntax Examples with Expected Outputs

### 3.1 Reading CSV from an In-Memory Buffer (`io.StringIO`) with Explicit Schema

```python
import io
import pandas as pd

raw_csv = """order_id,order_date,zip_code,amount,status
1001,2026-01-10,00421,199.50,shipped
1002,2026-01-11,07030,?,pending
1003,2026-01-12,94107,349.00,N/A
"""

df = pd.read_csv(
    io.StringIO(raw_csv),
    usecols=["order_id", "order_date", "zip_code", "amount", "status"],
    dtype={
        "order_id": "int32",
        "zip_code": "string",   # preserves leading zeros!
        "status": "category",
    },
    parse_dates=["order_date"],
    na_values=["?", "N/A"],
)

print(df)
#    order_id order_date zip_code  amount   status
# 0      1001 2026-01-10    00421   199.5  shipped
# 1      1002 2026-01-11    07030     NaN  pending
# 2      1003 2026-01-12    94107   349.0      NaN

print(df.dtypes)
# order_id               int32
# order_date    datetime64[ns]
# zip_code              string
# amount               float64
# status              category
# dtype: object
```

### 3.2 Writing & Reading CSV, JSONL, Parquet, and Feather

```python
# CSV (compressed gzip, no index)
df.to_csv("orders.csv.gz", index=False, compression="gzip")
df_csv = pd.read_csv("orders.csv.gz", compression="gzip")

# JSON Lines (NDJSON) — ideal for streaming logs & LLM/telemetry pipelines
json_text = df.to_json(orient="records", lines=True, date_format="iso")
print(json_text.strip())
# {"order_id":1001,"order_date":"2026-01-10T00:00:00.000","zip_code":"00421","amount":199.5,"status":"shipped"}
# {"order_id":1002,"order_date":"2026-01-11T00:00:00.000","zip_code":"07030","amount":null,"status":"pending"}
# {"order_id":1003,"order_date":"2026-01-12T00:00:00.000","zip_code":"94107","amount":349.0,"status":null}

df_jsonl = pd.read_json(io.StringIO(json_text), lines=True)

# Parquet (preserves exact dtypes, compressed, columnar projection pushdown)
df.to_parquet("orders.parquet", engine="pyarrow", compression="snappy", index=False)
df_pq = pd.read_parquet("orders.parquet", columns=["order_id", "amount"], engine="pyarrow")

# Feather (ultra-fast local IPC cache between scripts/notebooks)
df.to_feather("orders.feather")
df_ft = pd.read_feather("orders.feather", columns=["order_id", "status"])

# Excel (requires openpyxl for .xlsx)
df.to_excel("orders_report.xlsx", sheet_name="Jan_Orders", index=False)
df_xl = pd.read_excel("orders_report.xlsx", sheet_name="Jan_Orders")
```

### 3.3 SQLite Round-Trip with `read_sql` / `to_sql`

```python
import sqlite3
import pandas as pd

with sqlite3.connect(":memory:") as conn:
    df[["order_id", "zip_code", "amount"]].to_sql(
        "orders",
        con=conn,
        if_exists="replace",
        index=False,
    )
    high_value = pd.read_sql(
        "SELECT order_id, amount FROM orders WHERE amount >= ?",
        con=conn,
        params=(200.0,),
    )
    print(high_value)
#    order_id  amount
# 0      1003   349.0
```

> **Security Tip:** Always use parameterized queries (`params=...`) instead of f-strings to prevent SQL injection.

### 3.4 Chunked Reading for Large CSV Files (`chunksize`)

```python
import io
import pandas as pd

big_csv = """user_id,revenue
1,25.0
2,40.0
3,15.0
4,60.0
5,10.0
"""

total_revenue = 0.0
row_count = 0
for chunk in pd.read_csv(io.StringIO(big_csv), chunksize=2):
    total_revenue += chunk["revenue"].sum()
    row_count += len(chunk)

print(f"rows={row_count}, total={total_revenue}")
# rows=5, total=150.0
```

### 3.5 Reading Remote URLs & Buffers

```python
# Direct HTTPS URL (public CSV or Parquet)
# url = "https://example.com/datasets/churn.csv"
# df_remote = pd.read_csv(url, engine="pyarrow")

# Cloud storage (requires s3fs / gcsfs / adlfs installed)
# df_s3 = pd.read_parquet("s3://my-bucket/features/train.parquet", engine="pyarrow")

# In-memory binary buffer (e.g., HTTP response.content from requests)
buf = io.BytesIO()
df.to_parquet(buf, engine="pyarrow", index=False)
buf.seek(0)
df_roundtrip = pd.read_parquet(buf, engine="pyarrow")
print(df_roundtrip.shape)
# (3, 5)
```

---

## 4. Practical Real-World Examples

### Example A: Convert Raw CSV Dump to Partitioned Parquet Dataset

```python
import pandas as pd

# One-time ETL step: read messy CSV once, store fast typed Parquet forever
def csv_to_parquet(csv_path: str, parquet_path: str) -> None:
    df = pd.read_csv(
        csv_path,
        engine="pyarrow",
        dtype_backend="pyarrow",
        na_values=["", "NULL", "null", "N/A", "-999"],
    )
    df.to_parquet(
        parquet_path,
        engine="pyarrow",
        compression="zstd",
        index=False,
    )

# Subsequent ML training runs load only needed feature columns in milliseconds:
# X = pd.read_parquet("events.parquet", columns=["tenure", "spend_30d", "clicks"])
```

### Example B: Filtering Out-of-Core Telemetry CSV Logs by Threshold

```python
import io
import pandas as pd

sensor_stream = """ts,device_id,temp_c
2026-01-01 00:00:00,D1,35.2
2026-01-01 00:01:00,D2,82.5
2026-01-01 00:02:00,D1,91.0
2026-01-01 00:03:00,D3,40.1
"""

alerts = []
for chunk in pd.read_csv(
    io.StringIO(sensor_stream),
    chunksize=2,
    parse_dates=["ts"],
):
    hot = chunk[chunk["temp_c"] >= 80.0]
    if not hot.empty:
        alerts.append(hot)

alerts_df = pd.concat(alerts, ignore_index=True)
print(alerts_df)
#                    ts device_id  temp_c
# 0 2026-01-01 00:01:00        D2    82.5
# 1 2026-01-01 00:02:00        D1    91.0
```

---

## 5. Common Mistakes & Solutions

1. **Forgetting `index=False` when saving CSV**
   - ❌ `df.to_csv("out.csv")` → writes an unlabeled index column; reloading produces `"Unnamed: 0"`
   - ✅ `df.to_csv("out.csv", index=False)`

2. **Losing leading zeros on zip codes / phone numbers / SKUs**
   - ❌ `pd.read_csv("orders.csv")` parses `"00421"` as integer `421`
   - ✅ `pd.read_csv("orders.csv", dtype={"zip_code": "string"})`

3. **Reading entire multi-GB CSV just to inspect columns**
   - ❌ `pd.read_csv("huge.csv").head()`
   - ✅ `pd.read_csv("huge.csv", nrows=100)`

4. **Using CSV as an intermediate format in ML workflows**
   - ❌ Saving/reloading CSV between preprocessing and training (loses `datetime`/`category`/`Int64` dtypes, huge disk & CPU cost)
   - ✅ Save as **Parquet** (long-term/sharing/cloud) or **Feather** (local temporary cache)

5. **Reading newline-delimited JSON without `lines=True`**
   - ❌ `pd.read_json("logs.jsonl")` raises `ValueError: Trailing data`
   - ✅ `pd.read_json("logs.jsonl", lines=True)`

6. **Leaving `chunksize` iterator unconsumed or appending with `concat` inside loop**
   - ❌ `out = pd.concat([out, chunk])` inside the loop → $O(n^2)$ copying!
   - ✅ Collect filtered chunks in a Python list and call `pd.concat(chunks, ignore_index=True)` **once** after the loop.

---

## 6. Format Comparison & When to Use Each

| Format | Preserves Dtypes? | Column Projection? | File Size | Read/Write Speed | Human Readable? | Best For |
| --- | --- | --- | --- | --- | --- | --- |
| **CSV** | ❌ No | Partial (still parses rows) | Large (small with `.gz`) | Slow | ✅ Yes | Universal exchange, small exports, quick inspection |
| **Parquet** | ✅ Yes | ✅ True columnar skip | Very small (`snappy`/`zstd`) | Fast | ❌ Binary | **Default for ML datasets, data lakes, DuckDB/Spark interop** |
| **Feather (Arrow IPC)** | ✅ Yes | ✅ Yes | Small–Medium | Fastest (local) | ❌ Binary | Temporary scratch files & fast Python↔R IPC |
| **JSON / JSONL** | ❌ Partial | ❌ No | Very large | Slow | ✅ Yes | REST APIs, nested payloads, streaming logs (`lines=True`) |
| **Excel (`.xlsx`)** | Partial | Partial | Medium | Very slow | ✅ GUI | Stakeholder reports & manual business inputs |
| **SQL (SQLite/Postgres)** | ✅ Yes | ✅ Via `SELECT` | Medium | Fast with indexes | Via SQL | Transactional stores & server-side filtering before loading |

---

## 7. Practice Exercises

1. **(Easy)** Load `"id,price\n1,10.5\n2,20.0"` using `io.StringIO` into a `DataFrame` with `"id"` as `int32`.
   <details><summary>Solution</summary>

   ```python
   import io
   import pandas as pd

   df = pd.read_csv(io.StringIO("id,price\n1,10.5\n2,20.0"), dtype={"id": "int32"})
   print(df.dtypes)
   # id         int32
   # price    float64
   # dtype: object
   ```
   </details>

2. **(Easy)** Read a CSV string where missing values are represented by `"NONE"` and `"-99"`, keeping only columns `["user", "score"]`.
   <details><summary>Solution</summary>

   ```python
   import io
   import pandas as pd

   text = "user,score,extra\nalice,95,x\nbob,-99,y\ncara,NONE,z\n"
   df = pd.read_csv(io.StringIO(text), usecols=["user", "score"], na_values=["NONE", "-99"])
   print(df)
   #     user  score
   # 0  alice   95.0
   # 1    bob    NaN
   # 2   cara    NaN
   ```
   </details>

3. **(Medium)** Serialize a `DataFrame` to JSON Lines (`orient="records", lines=True`), then read it back with `pd.read_json(..., lines=True)`.
   <details><summary>Solution</summary>

   ```python
   import io
   import pandas as pd

   df = pd.DataFrame({"sku": ["A1", "B2"], "price": [9.99, 14.5]})
   payload = df.to_json(orient="records", lines=True)
   reloaded = pd.read_json(io.StringIO(payload), lines=True)
   print(reloaded)
   #   sku  price
   # 0  A1   9.99
   # 1  B2  14.50
   ```
   </details>

4. **(Medium)** Read a CSV string with `chunksize=2` and compute the exact mean of column `"latency"` without keeping the full DataFrame in memory.
   <details><summary>Solution</summary>

   ```python
   import io
   import pandas as pd

   csv = "latency\n10\n20\n30\n40\n50\n"
   total, count = 0.0, 0
   for chunk in pd.read_csv(io.StringIO(csv), chunksize=2):
       total += chunk["latency"].sum()
       count += chunk["latency"].count()
   print(total / count)
   # 30.0
   ```
   </details>

5. **(Medium)** Write a `DataFrame` to an in-memory SQLite database table `"users"`, then query rows where `churned = 1` using a parameterized SQL query.
   <details><summary>Solution</summary>

   ```python
   import sqlite3
   import pandas as pd

   users = pd.DataFrame({"user_id": [1, 2, 3], "churned": [0, 1, 1]})
   with sqlite3.connect(":memory:") as conn:
       users.to_sql("users", conn, index=False, if_exists="replace")
       res = pd.read_sql("SELECT user_id FROM users WHERE churned = ?", conn, params=(1,))
   print(res)
   #    user_id
   # 0        2
   # 1        3
   ```
   </details>

6. **(Advanced)** Why is `df.to_parquet(..., compression="zstd")` usually preferred over `df.to_csv(..., compression="gzip")` when storing a 50M-row ML feature table with 200 columns, even if training only uses 15 columns?
   <details><summary>Solution</summary>

   Parquet is **columnar** and self-describing:
   1. **Projection pushdown** lets `read_parquet(..., columns=feature_cols)` read only the 15 requested columns from disk instead of decompressing and parsing all 200 columns.
   2. **Exact dtype preservation** stores `category`, `datetime64`, `float32`, and nullable integers directly with zero type-inference overhead.
   3. **Better compression & speed**: column values share similar distributions (dictionary/RLE + zstd encoding), producing smaller files and faster parallel reads via PyArrow.
   </details>

7. **(Advanced)** Demonstrate a Parquet round-trip using `io.BytesIO()` that reads back only 1 column and preserves `dtype`.
   <details><summary>Solution</summary>

   ```python
   import io
   import pandas as pd

   df = pd.DataFrame({
       "id": pd.Series([1, 2], dtype="Int64"),
       "label": pd.Series(["pos", "neg"], dtype="category"),
   })
   buf = io.BytesIO()
   df.to_parquet(buf, engine="pyarrow", index=False)
   buf.seek(0)
   sub = pd.read_parquet(buf, columns=["label"], engine="pyarrow")
   print(sub.dtypes)
   # label    category
   # dtype: object
   ```
   </details>

---

## 8. Quick Revision Summary

- Default to **Parquet (`engine="pyarrow"`)** for ML/analytics storage; use **Feather** for fast local scratch caches.
- On `read_csv`, specify `usecols`, `dtype`, `parse_dates`, and `na_values` upfront to prevent silent bugs and wasted RAM.
- Preserve leading zeros (IDs, ZIPs) with `dtype="string"`.
- Always pass `index=False` when writing CSV/Excel/Parquet/SQL unless the index is meaningful data.
- For files larger than RAM, iterate with `chunksize=...`, filter per chunk, collect in a list, and `pd.concat` once.

## Related Notes

- [Series and DataFrames](series_and_dataframes.md)
- [Indexing and Filtering](indexing_and_filtering.md)
- [Missing Values](missing_values.md)
- [Performance Optimization](performance_optimization.md)
- [Pandas Cheatsheet](pandas_cheatsheet.md)
- [Data Preprocessing (ML)](../04_Machine_Learning/data_preprocessing.md)
- [Pandas Exercises](../09_Practice/pandas_exercises.md)
- [Pandas One-Page Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md)
