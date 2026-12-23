# String (`.str`) & DateTime (`.dt`) Operations

> **Pandas 2.x / 3.0 Note:**
> - **Strings:** Pandas 3.0 adopts a dedicated **`str` / `StringDtype`** (PyArrow-backed when installed) as the default instead of legacy `object` dtype. Under `dtype="string"`, missing values are `pd.NA` (nullable); under Pandas 3.0's default inferred `str`, missing values use `np.nan` for smooth NumPy/scikit-learn compatibility.
> - **DateTime:** `infer_datetime_format` was removed in 2.x—pass an explicit `format=` (or `format="ISO8601"` / `format="mixed"`). Old frequency aliases **`"M"`, `"Y"`, `"Q"`, `"H"`, `"T"`, `"S"`** are deprecated in 2.2+ → use **`"ME"`, `"YE"`, `"QE"`, `"h"`, `"min"`, `"s"`**.

Text normalization, regex extraction, timezone alignment, rolling windows, and lag feature engineering are among the highest-leverage skills for real-world NLP, analytics, and time-series ML. Both `.str` and `.dt` accessors propagate missing values safely without crashing.

---

## 1. Important Syntax

### String Accessor (`.str`)

```python
s = df["text"].astype("string")          # explicit StringDtype (or PyArrow: "string[pyarrow]")

# Cleaning & case
s.str.strip()                            # also .str.lstrip() / .str.rstrip()
s.str.lower()                            # also .str.upper() / .str.title() / .str.casefold()
s.str.replace(pat, repl, regex=True)     # NOTE: regex=True is default for pattern strings in Pandas 2.0+!
s.str.normalize("NFKC")                  # Unicode normalization

# Matching & extraction
s.str.contains(pat, case=True, na=False, regex=True)
s.str.startswith(prefix, na=False)       # also .str.endswith(suffix, na=False)
s.str.match(pat)                         # anchored at start of string
s.str.extract(r"(?P<group>...)")         # first match -> columns for capture groups
s.str.extractall(r"(...)")               # all matches -> MultiIndex (row, match)
s.str.findall(pat)                       # list of all matches per row

# Splitting, joining & metrics
s.str.split(",", n=-1, expand=True)      # expand=True -> DataFrame of columns
s.str.cat(other, sep="-", na_rep="")     # vectorized string concat
s.str.len()                              # character length
s.str.pad(width, side="left", fillchar="0") # also .str.zfill(width)
s.str.slice(start, stop)                 # or s.str[0:4]
```

### DateTime Accessor (`.dt`) & Time-Series Tools

```python
# Parsing
pd.to_datetime(s, format="%Y-%m-%d", errors="coerce", utc=False)
pd.to_datetime(s, format="ISO8601")      # fast mixed-precision ISO timestamps
pd.to_datetime(epoch_col, unit="s", utc=True)

# Calendar components via .dt
ts.dt.year                               # also .month / .day / .hour / .minute / .second
ts.dt.dayofweek                          # 0=Mon ... 6=Sun (alias: .weekday)
ts.dt.day_name()                         # also .dt.month_name()
ts.dt.quarter                            # also .is_month_end (weekend: dayofweek >= 5)
ts.dt.days_in_month                      # also .dt.dayofyear

# Rounding & timezones
ts.dt.floor("h")                         # also .dt.ceil("15min") / .dt.round("D")
ts.dt.tz_localize("Asia/Kolkata")        # attach tz to naive timestamps
ts.dt.tz_convert("UTC")                  # convert tz-aware timestamps

# Date ranges, offsets & timedeltas
pd.date_range("2026-01-01", periods=7, freq="D")
pd.Timedelta("2h 30min")
(ts2 - ts1).dt.total_seconds()           # exact float seconds

# Time-series windows (on sorted DatetimeIndex or `on=` column)
df.resample("D", on="ts").agg(...)       # downsample / upsample
df["y"].rolling(window=7, min_periods=1).mean()
df["y"].expanding(min_periods=1).mean()
df["y"].ewm(span=7, adjust=False).mean()
df["y"].shift(1)                         # lag t-1 (NEVER use negative shift as ML feature!)
df["y"].diff(1)                          # y[t] - y[t-1]
df["y"].pct_change(1)                    # (y[t] - y[t-1]) / y[t-1]
```

---

## 2. Commonly Used Methods & Functions

### `StringDtype` (`"string"`) vs Legacy `object` Dtype

| Feature | Legacy `object` | `"string"` (`StringDtype`) | `"string[pyarrow]"` (PyArrow) |
| :--- | :--- | :--- | :--- |
| **Underlying Storage** | Array of Python `str` pointers | Python strings (or PyArrow if configured) | Contiguous Arrow memory buffer |
| **Mixed Types Allowed?** | Yes (`"a"`, `42`, `None` — buggy!) | **No** (strictly string + NA) | **No** (strictly string + NA) |
| **Missing Value Sentinel** | `None` / `np.nan` | `pd.NA` (or `np.nan` in 3.0 default `str`) | `pd.NA` |
| **Boolean Mask from `.str.contains()`** | `object` dtype if NaNs present (crashes `df[mask]`!) | Nullable `boolean` | Nullable `boolean` |
| **Memory & Speed** | Heavy & slow | Safer semantics | **2×–5× less RAM, much faster** |

### Modern Frequency Aliases (Pandas 2.2+ / 3.0)

| Old (Deprecated) | New (Use This!) | Meaning |
| :--- | :--- | :--- |
| `"H"` | `"h"` | Hourly |
| `"T"` | `"min"` | Minutely |
| `"S"` | `"s"` | Secondly |
| `"M"` | `"ME"` | Month end (`"MS"` = month start) |
| `"Q"` | `"QE"` | Quarter end (`"QS"` = quarter start) |
| `"Y"` / `"A"` | `"YE"` | Year end (`"YS"` = year start) |

---

## 3. Syntax Examples with Expected Outputs

### 3.1 `.str` Cleaning, Regex `extract`, `extractall`, `split`, `cat`, `pad`

```python
import pandas as pd

raw = pd.Series(
    ["  Order #A-104 ($29.50) ", "Order #B-07 ($120.00)", None],
    dtype="string",
)

clean = raw.str.strip().str.lower()
print("contains 'order':\n", clean.str.contains("order", na=False))

# Named capture groups with extract() -> directly produces a DataFrame!
parts = raw.str.extract(r"#(?P<prefix>[A-Z])-(?P<num>\d+)\s+\(\$(?P<price>[\d.]+)\)")
parts["price"] = pd.to_numeric(parts["price"])
print("\nextract():\n", parts)

# split(expand=True) + pad/zfill + cat
codes = pd.Series(["py-ml-01", "cv-dl-02"], dtype="string")
split_df = codes.str.split("-", expand=True)
split_df.columns = ["domain", "track", "id"]
split_df["padded_id"] = split_df["id"].str.pad(4, side="left", fillchar="0")
split_df["label"] = split_df["domain"].str.cat(split_df["track"], sep="/")
print("\nsplit + pad + cat:\n", split_df)
```

**Expected Output:**
```text
contains 'order':
 0     True
1     True
2    False
dtype: boolean

extract():
   prefix   num  price
0      A   104   29.5
1      B    07  120.0
2   <NA>  <NA>   <NA>

split + pad + cat:
   domain track  id padded_id  label
0     py    ml  01      0001  py/ml
1     cv    dl  02      0002  cv/dl
```

```python
# extractall() returns EVERY match with a (row_idx, match_idx) MultiIndex
tags = pd.Series(["uses #python and #ml", "only #pytorch"], dtype="string")
print(tags.str.extractall(r"#(\w+)"))
```

**Expected Output:**
```text
             0
  match       
0 0     python
  1         ml
1 0    pytorch
```

### 3.2 `pd.to_datetime`, `.dt` Components, Rounding & Timezones

```python
import pandas as pd

dates = pd.Series(["2026-03-15 14:37:00", "2026-03-16 09:05:00", "bad_date"])
ts = pd.to_datetime(dates, format="%Y-%m-%d %H:%M:%S", errors="coerce")

out = pd.DataFrame({
    "ts": ts,
    "year": ts.dt.year,
    "dow": ts.dt.dayofweek,          # Mon=0, Sat=5, Sun=6
    "day_name": ts.dt.day_name(),
    "floor_h": ts.dt.floor("h"),
    "is_wknd": ts.dt.dayofweek >= 5,
})
print(out)

# Timezone localize (naive -> aware) then convert (IST -> UTC)
ist = ts.dropna().dt.tz_localize("Asia/Kolkata")
utc = ist.dt.tz_convert("UTC")
print("\nIST -> UTC:\n", utc)
```

**Expected Output:**
```text
                   ts    year  dow day_name             floor_h  is_wknd
0 2026-03-15 14:37:00  2026.0  6.0   Sunday 2026-03-15 14:00:00     True
1 2026-03-16 09:05:00  2026.0  0.0   Monday 2026-03-16 09:00:00    False
2                 NaT     NaN  NaN      NaN                 NaT    False

IST -> UTC:
 0   2026-03-15 09:07:00+00:00
1   2026-03-16 03:35:00+00:00
dtype: datetime64[ns, UTC]
```

### 3.3 `date_range()`, `resample()`, `rolling()`, `expanding()`, `shift()`, `diff()`

```python
import pandas as pd

idx = pd.date_range("2026-01-01", periods=6, freq="D")
df = pd.DataFrame({"sales": [10, 20, 30, 40, 50, 60]}, index=idx)

df["lag_1"] = df["sales"].shift(1)
df["diff_1"] = df["sales"].diff(1)
# Leakage-free rolling mean: shift(1) BEFORE rolling so day t never sees sales[t]!
df["roll_2_past"] = df["sales"].shift(1).rolling(2, min_periods=1).mean()
df["expanding_past"] = df["sales"].shift(1).expanding(min_periods=1).mean()
print(df)

print("\nResampled every 3 days (sum):\n", df[["sales"]].resample("3D").sum())
```

**Expected Output:**
```text
            sales  lag_1  diff_1  roll_2_past  expanding_past
2026-01-01     10    NaN     NaN          NaN             NaN
2026-01-02     20   10.0    10.0         10.0            10.0
2026-01-03     30   20.0    10.0         15.0            15.0
2026-01-04     40   30.0    10.0         25.0            20.0
2026-01-05     50   40.0    10.0         35.0            25.0
2026-01-06     60   50.0    10.0         45.0            30.0

Resampled every 3 days (sum):
             sales
2026-01-01     60
2026-01-04    150
```

---

## 4. Practical Real-World Examples

### Example A: Leakage-Free ML Time-Series Feature Engineering (Per Entity)

Includes **cyclical sin/cos encoding** (so hour 23 is close to hour 0 for neural networks & linear models!), entity-grouped lags, and past-only rolling stats.

```python
import numpy as np
import pandas as pd

events = pd.DataFrame({
    "store_id": [1, 1, 1, 2, 2],
    "ts": pd.to_datetime([
        "2026-05-01 00:00", "2026-05-01 06:00", "2026-05-01 12:00",
        "2026-05-01 06:00", "2026-05-01 18:00",
    ]),
    "demand": [100, 120, 150, 80, 110],
}).sort_values(["store_id", "ts"]).reset_index(drop=True)

# 1. Calendar + cyclical encodings
hour = events["ts"].dt.hour
events["hour_sin"] = np.sin(2 * np.pi * hour / 24).round(3)
events["hour_cos"] = np.cos(2 * np.pi * hour / 24).round(3)
events["hours_since_prev"] = (
    events.groupby("store_id")["ts"].diff().dt.total_seconds() / 3600
)

# 2. Per-store lag & leakage-free rolling mean
g = events.groupby("store_id")["demand"]
events["lag_1"] = g.shift(1)
events["roll_2_mean"] = g.transform(lambda s: s.shift(1).rolling(2, min_periods=1).mean())

print(events[["store_id", "ts", "demand", "hour_sin", "hours_since_prev", "lag_1", "roll_2_mean"]])
```

**Expected Output:**
```text
   store_id                  ts  demand  hour_sin  hours_since_prev  lag_1  roll_2_mean
0         1 2026-05-01 00:00:00     100       0.0               NaN    NaN          NaN
1         1 2026-05-01 06:00:00     120       1.0               6.0  100.0        100.0
2         1 2026-05-01 12:00:00     150       0.0               6.0  120.0        110.0
3         2 2026-05-01 06:00:00      80       1.0               NaN    NaN          NaN
4         2 2026-05-01 18:00:00     110      -1.0              12.0   80.0         80.0
```

### Example B: Cleaning Messy Free-Text User Inputs for NLP / Tabular Features

```python
import pandas as pd

emails = pd.Series(["  Alice.Dev+ml@Gmail.COM ", "bob@company.co.in", "not-an-email"], dtype="string")

df = pd.DataFrame({"raw": emails})
df["clean"] = df["raw"].str.strip().str.lower()
df["is_valid_email"] = df["clean"].str.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", na=False)
df["domain"] = df["clean"].where(df["is_valid_email"]).str.split("@").str[-1]
df["char_len"] = df["clean"].str.len()
print(df)
```

**Expected Output:**
```text
                        raw                     clean  is_valid_email         domain  char_len
0    Alice.Dev+ml@Gmail.COM   alice.dev+ml@gmail.com            True      gmail.com        22
1         bob@company.co.in         bob@company.co.in            True  company.co.in        17
2              not-an-email              not-an-email           False           <NA>        12
```

---

## 5. Common Mistakes & Solutions

| ❌ Mistake | Why It Breaks | ✅ Fix |
| :--- | :--- | :--- |
| **`s.str.replace(".", "")` expecting literal dot** | `regex=True` treats `"."` as "match ANY character" and wipes the whole string! | Pass `regex=False` for literal replacements: `s.str.replace(".", "", regex=False)`. |
| **`df[df["txt"].str.contains("ml")]` with `NaN` rows** | `ValueError: Cannot mask with non-boolean array containing NA / NaN values`. | Always pass `na=False`: `df["txt"].str.contains("ml", na=False)`. |
| **Using `rolling(7).mean()` on the target without `shift(1)`** | **Target leakage!** Includes current timestamp `y[t]` when predicting `y[t]`. | Call `.shift(1).rolling(7).mean()` so only past data is used. |
| **Computing `.shift(1)` without `groupby("entity")`** | Last row of Store A leaks into the first row of Store B! | Always sort by `["entity", "ts"]` and call `df.groupby("entity")["col"].shift(1)`. |
| **Subtracting tz-aware and tz-naive datetimes** | Raises `TypeError: Cannot subtract tz-naive and tz-aware datetime-like objects`. | Convert both to UTC with `tz_convert("UTC")` / `tz_localize("UTC")`. |
| **Using deprecated `"H"`, `"M"`, `"Y"`, `"T"`, `"S"`** | Deprecated in Pandas 2.2+, removed in 3.0. | Use `"h"`, `"ME"`, `"YE"`, `"min"`, `"s"`. |
| **Using `(t2 - t1).dt.seconds` for durations > 24h** | `.dt.seconds` returns only the sub-day component (`0..86399`), silently truncating days! | Always use **`.dt.total_seconds()`**. |

---

## 6. When to Use Each Method

| Task | Best Method |
| :--- | :--- |
| Literal find/replace | `.str.replace(old, new, regex=False)` |
| Regex pattern check / filter | `.str.contains(pat, na=False)` |
| Parse multiple fields from text into columns | `.str.extract(r"(?P<a>...) (?P<b>...)")` |
| Extract **all** repeated tags/URLs per row | `.str.extractall(pat)` |
| Split delimited text into columns | `.str.split(",", expand=True)` |
| Parse timestamps safely with invalid entries | `pd.to_datetime(..., format=..., errors="coerce")` |
| Aggregate irregular events to fixed buckets | `df.resample("1h", on="ts").agg(...)` |
| Fixed-size trailing window feature | `s.shift(1).rolling(w).mean()` |
| Cumulative / expanding historical average | `s.shift(1).expanding().mean()` |
| Exact duration between timestamps (including days!) | `(t2 - t1).dt.total_seconds()` |

---

## 7. Practice Exercises

### Easy
1. **Normalize Strings:** Clean `pd.Series(["  Hello, World! ", "ML  ROCKS "], dtype="string")` to lowercase, stripped, and replace commas with nothing.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   s = pd.Series(["  Hello, World! ", "ML  ROCKS "], dtype="string")
   print(s.str.strip().str.lower().str.replace(",", "", regex=False))
   ```
   </details>

2. **Weekend Flag:** Parse `["2026-03-14", "2026-03-16", "invalid"]` with `errors="coerce"` and add an `is_weekend` boolean column.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   ts = pd.to_datetime(pd.Series(["2026-03-14", "2026-03-16", "invalid"]), format="%Y-%m-%d", errors="coerce")
   df = pd.DataFrame({"ts": ts, "is_weekend": ts.dt.dayofweek >= 5})
   print(df)  # Sat 14 -> True, Mon 16 -> False, NaT -> False
   ```
   </details>

### Medium
3. **Regex Currency Parser:** Convert `pd.Series(["USD 1,250.50", "INR 400", "EUR 99.95"], dtype="string")` into two columns: `currency` (`str`) and `amount` (`float`).
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   s = pd.Series(["USD 1,250.50", "INR 400", "EUR 99.95"], dtype="string")
   out = s.str.extract(r"^(?P<currency>[A-Z]{3})\s+(?P<amount>[\d,.]+)$")
   out["amount"] = out["amount"].str.replace(",", "", regex=False).astype(float)
   print(out)
   ```
   </details>

4. **Duration Trap:** Compute exact hours between `2026-01-01 00:00` and `2026-01-03 06:00` (should be `54.0`, NOT `6.0`).
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   t1 = pd.Series(pd.to_datetime(["2026-01-01 00:00"]))
   t2 = pd.Series(pd.to_datetime(["2026-01-03 06:00"]))
   print((t2 - t1).dt.total_seconds() / 3600)  # 54.0
   ```
   </details>

5. **Hourly Resampling with Fill:** Resample 3 irregular timestamps within a day to hourly frequency using modern alias `"h"`, summing `clicks` and filling empty hours with `0`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({
       "ts": pd.to_datetime(["2026-01-01 09:15", "2026-01-01 09:45", "2026-01-01 12:10"]),
       "clicks": [3, 5, 2],
   }).set_index("ts")
   print(df.resample("h").sum().fillna(0).astype(int))
   ```
   </details>

### Advanced
6. **Leakage-Free Entity Rolling Std:** For two users with sorted timestamps and spend values, compute each transaction's 3-tx past-only rolling mean and rolling std (excluding the current transaction).
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({
       "user": [1, 1, 1, 1, 2, 2],
       "ts": pd.date_range("2026-01-01", periods=6, freq="D"),
       "spend": [10.0, 20.0, 30.0, 40.0, 5.0, 15.0],
   }).sort_values(["user", "ts"])

   g = df.groupby("user")["spend"]
   df["prev_mean_3"] = g.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
   df["prev_std_3"] = g.transform(lambda s: s.shift(1).rolling(3, min_periods=2).std())
   print(df)
   ```
   </details>

7. **Time-Based Rolling Window:** Compute a **7-day calendar rolling sum** (NOT 7-row rolling sum!) on irregularly spaced dates using `rolling("7D", on="ts")`.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   df = pd.DataFrame({
       "ts": pd.to_datetime(["2026-01-01", "2026-01-03", "2026-01-08", "2026-01-10"]),
       "val": [10, 20, 30, 40],
   }).sort_values("ts")

   df["sum_7d"] = df.rolling("7D", on="ts")["val"].sum()
   print(df)  # 01-01: 10, 01-03: 30, 01-08: 50 (01-03 + 01-08), 01-10: 70 (01-08 + 01-10)
   ```
   </details>

---

## 8. Quick Revision Summary

- Prefer **`StringDtype` / `"string[pyarrow]"`** over legacy `object` for strict string semantics & lower RAM.
- Always pass **`regex=False`** for literal `.str.replace()` and **`na=False`** for `.str.contains()` masks.
- Use **`.str.extract()`** with named groups `(?P<name>...)` to parse structured columns cleanly.
- Pass explicit **`format=`** and **`errors="coerce"`** to `pd.to_datetime()`, and always use **`.dt.total_seconds()`**.
- Use modern frequency aliases: **`"h"`, `"min"`, `"s"`, `"ME"`, `"QE"`, `"YE"`**.
- Prevent **target leakage** in time-series ML: sort by `["entity", "ts"]`, group by entity, and **`shift(1)` before `rolling()`/`expanding()`**.

## Related Notes

- [Series & DataFrames](series_and_dataframes.md)
- [Missing Values](missing_values.md)
- [GroupBy & Aggregation](groupby_and_aggregation.md)
- [Merge, Join & Concat](merge_join_concat.md)
- [Performance Optimization](performance_optimization.md)
- [Pandas Cheatsheet](pandas_cheatsheet.md)
- [Time-Series Feature Engineering](../04_Machine_Learning/feature_engineering.md)
- [Pandas Practice Exercises](../09_Practice/pandas_exercises.md)
- [One-Page Pandas Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md)
