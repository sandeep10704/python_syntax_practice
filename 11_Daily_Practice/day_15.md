# Day 15 — Missing Values & Data Cleaning

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Theme:** IoT Industrial Sensors & SaaS Churn Analytics
> **Difficulty Split:** 3 Easy · 4 Medium · 3 Advanced
> **Navigation:** [← Day 14](./day_14.md) · Day 16 →

**Rules for all problems today:**
- Idiomatic **Pandas 2.2+ / 3.0** (Copy-on-Write safe, zero chained assignment, no `inplace=True` chaining).
- Use **`.ffill()` / `.bfill()`** — never deprecated `fillna(method="ffill")` / `fillna(method="bfill")`!
- Avoid deprecated silent downcasting in `.replace()` — always call `pd.to_numeric(..., errors="coerce")` explicitly.

---

## Problem 1 (Easy) — Null Audit Report

**Problem Statement**
Build a per-column missing-value audit DataFrame from `saas` with exact columns `["column", "non_null", "null_count", "null_pct"]`, where `null_pct` is rounded to 1 decimal, sorted by `null_pct` descending then `column` ascending.

Also report:
- `account_id`s of rows that have **any** missing value.
- `account_id`s of rows where **every non-ID column** is missing.

**Input**
```python
import pandas as pd

saas = pd.DataFrame({
    "account_id": ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"],
    "email": ["a1@co.io", None, "a3@co.io", None, "a5@co.io", "a6@co.io", "a7@co.io", "a8@co.io"],
    "plan": ["pro", "free", "pro", None, "free", None, "starter", "starter"],
    "seats": [120, 15, None, None, 30, 80, None, 45],
    "active": [True, False, True, None, None, False, True, False],
})
```

**Expected Output**
```text
       column  non_null  null_count  null_pct
0       seats         5           3      37.5
1      active         6           2      25.0
2       email         6           2      25.0
3        plan         6           2      25.0
4  account_id         8           0       0.0
Rows with any null (6): ['A2', 'A3', 'A4', 'A5', 'A6', 'A7']
Rows with all non-ID cols null (1): ['A4']
```

**Constraints**
- Use `.isna()` and `.notna()` vectorized — no loops over rows or columns.

<details><summary>Hint</summary>

For non-ID columns, `non_id = saas.drop(columns=["account_id"])`, then check `non_id.isna().all(axis=1)`.

</details>

---

## Problem 2 (Easy) — Precision Dropping with `dropna()` (`how` vs `thresh`)

**Problem Statement**
Compare three `dropna()` strategies on the same SaaS snapshot and print the surviving `account_id` list and count for each:
1. `subset=["email", "plan"], how="any"`
2. `subset=["email", "plan"], how="all"`
3. `thresh=4` (keep rows with **at least 4 non-null values** across all 5 columns)

**Input**
```python
import pandas as pd

saas = pd.DataFrame({
    "account_id": ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"],
    "email": ["a1@co.io", None, "a3@co.io", None, "a5@co.io", "a6@co.io", "a7@co.io", "a8@co.io"],
    "plan": ["pro", "free", "pro", None, "free", None, "starter", "starter"],
    "seats": [120, 15, None, None, 30, 80, None, 45],
    "active": [True, False, True, None, None, False, True, False],
})
```

**Expected Output**
```text
subset=[email,plan], how='any' (5): ['A1', 'A3', 'A5', 'A7', 'A8']
subset=[email,plan], how='all' (7): ['A1', 'A2', 'A3', 'A5', 'A6', 'A7', 'A8']
thresh=4 (7): ['A1', 'A2', 'A3', 'A5', 'A6', 'A7', 'A8']
```

**Constraints**
- Do not pass `inplace=True` to `dropna()`.

<details><summary>Hint</summary>

`thresh=k` counts **non-null** cells (NOT null cells!). A row with 5 columns and `thresh=4` may have at most 1 missing value.

</details>

---

## Problem 3 (Easy) — Type-Appropriate Static `fillna()` + Missingness Flag

**Problem Statement**
Clean `saas` without mutating it:
1. Add a binary missingness indicator `seats_missing` (`int8`: `1` where `seats` was null, else `0`) **before** imputing!
2. Fill missing values by column using a single `.fillna({...})` call:
   - `email` → `"unknown"`
   - `plan` → `"free"`
   - `seats` → median of `seats` (`55.0`)
   - `active` → `False` (column uses nullable `"boolean"` dtype so filling is warning-free!)
3. Verify total remaining nulls equals `0`.

**Input**
```python
import pandas as pd

saas = pd.DataFrame({
    "account_id": ["A1", "A2", "A3", "A4", "A5"],
    "email": ["a1@co.io", None, "a3@co.io", "a4@co.io", "a5@co.io"],
    "plan": ["pro", "free", None, "starter", "pro"],
    "seats": [120.0, 15.0, None, 30.0, 80.0],
    "active": pd.Series([True, False, None, True, False], dtype="boolean"),
})
```

**Expected Output**
```text
seats median used: 55.0
Remaining nulls: 0
  account_id     email     plan  seats  active  seats_missing
0         A1  a1@co.io      pro  120.0    True              0
1         A2   unknown     free   15.0   False              0
2         A3  a3@co.io     free   55.0   False              1
3         A4  a4@co.io  starter   30.0    True              0
4         A5  a5@co.io      pro   80.0   False              0
```

**Constraints**
- Compute `seats_median = saas["seats"].median()` dynamically (do not hard-code `55.0`).
- Fill all columns in one `.fillna({...})` call, leaving `saas` unmodified.

<details><summary>Hint</summary>

Create `seats_missing` via `.assign(seats_missing=lambda d: d["seats"].isna().astype("int8"))` *before* calling `.fillna(...)`, because after filling all nulls are gone.

</details>

---

## Problem 4 (Medium) — Bounded `.ffill(limit=1)` & `.bfill(limit=1)`

**Problem Statement**
An IoT pressure gauge experienced a single-tick dropout at index `1` and a 3-tick outage at indices `3, 4, 5`. Apply (without deprecated `fillna(method=...)`):
1. `ffill_1 = s.ffill(limit=1)`
2. `bfill_1 = s.bfill(limit=1)`
3. `both_1 = s.ffill(limit=1).bfill(limit=1)`

Print each result list (replacing `NaN` with `None` only for clean comparison/display) and its remaining null count.

**Input**
```python
import numpy as np
import pandas as pd

pressure = pd.Series([10.0, np.nan, 14.0, np.nan, np.nan, np.nan, 22.0], name="kpa")
```

**Expected Output**
```text
ffill_1 (2 nulls): [10.0, 10.0, 14.0, 14.0, None, None, 22.0]
bfill_1 (2 nulls): [10.0, 14.0, 14.0, None, None, 22.0, 22.0]
both_1  (1 null):  [10.0, 10.0, 14.0, 14.0, None, 22.0, 22.0]
```

**Constraints**
- Must use `.ffill(limit=1)` and `.bfill(limit=1)` (Pandas 2.2/3.0 removed `method=` from `fillna`).

<details><summary>Hint</summary>

`limit=1` restricts filling to at most 1 consecutive `NaN` per gap edge. Combining `ffill(limit=1)` then `bfill(limit=1)` bridges gaps of length 1–2 while preserving the interior of longer outages as missing so downstream models know the sensor was offline.

</details>

---

## Problem 5 (Medium) — Linear vs Time-Weighted Interpolation

**Problem Statement**
Temperature telemetry arrives at **unevenly spaced** timestamps (`10:00`, `10:05`, `10:20`, `10:25`, `10:35`, `10:40`). Compare:
1. `interp_linear = s.interpolate(method="linear")` (treats observations as equally spaced)
2. `interp_time = s.interpolate(method="time")` (weights by actual elapsed time on the `DatetimeIndex`)

Print both filled values at the two missing timestamps (`10:05` and `10:35`).

**Input**
```python
import numpy as np
import pandas as pd

ts = pd.to_datetime([
    "2026-05-01 10:00",
    "2026-05-01 10:05",
    "2026-05-01 10:20",
    "2026-05-01 10:25",
    "2026-05-01 10:35",
    "2026-05-01 10:40",
])
temp_c = pd.Series([20.0, np.nan, 28.0, 30.0, np.nan, 36.0], index=ts, name="temp_c")
```

**Expected Output**
```text
At 10:05 -> linear: 24.0 | time: 22.0
At 10:35 -> linear: 33.0 | time: 34.0
```

**Constraints**
- Keep the `DatetimeIndex` on `temp_c` (`method="time"` requires a datetime index).

<details><summary>Hint</summary>

`10:05` is only 5 minutes past `10:00` out of the 20-minute interval to `10:20`, so time-weighted interpolation computes `20.0 + (5/20) * (28.0 - 20.0) = 22.0` instead of the naive midpoint `24.0`.

</details>

---

## Problem 6 (Medium) — Multi-Sentinel Cleanup Without Deprecated Downcasting

**Problem Statement**
Raw edge-gateway telemetry embeds domain sentinels (`-999`, `9999`, `"ERR"`, `"N/A"`, `""`, `"--"`) inside numeric columns alongside genuine `None` values.
1. Count original nulls per column (`temp_c`, `humidity`).
2. Replace all sentinels with `np.nan`, then explicitly convert both columns via `pd.to_numeric(..., errors="coerce")` (avoiding Pandas 2.2/3.0 silent-downcasting warnings).
3. Report `sentinel_nulls_added`, final `mean`, and final `dtype` for each column.

**Input**
```python
import numpy as np
import pandas as pd

raw_edge = pd.DataFrame({
    "reading_id": [1, 2, 3, 4, 5, 6],
    "temp_c": ["21.5", "-999", None, "ERR", "23.0", "9999"],
    "humidity": ["45", "N/A", "50", "", "--", None],
})
sentinels = [-999, 9999, "-999", "9999", "ERR", "N/A", "", "--"]
```

**Expected Output**
```text
temp_c -> orig_nulls: 1 | sentinel_nulls_added: 3 | dtype: float64 | mean: 22.25
humidity -> orig_nulls: 1 | sentinel_nulls_added: 3 | dtype: float64 | mean: 47.5
```

**Constraints**
- Pass explicit `pd.to_numeric(..., errors="coerce")` after replacing sentinels (do not rely on `.replace()` automatically inferring `float64`).

<details><summary>Hint</summary>

Notice `"-999"` and `"9999"` appear as strings in `raw_edge["temp_c"]` — including both string and numeric forms in `sentinels` ensures clean matching whether upstream delivered strings or ints.

</details>

---

## Problem 7 (Medium) — Grouped `.ffill()` Without Cross-Device Leakage

**Problem Statement**
Stacked telemetry from devices `D1`, `D2`, and `D3` arrives slightly out of timestamp order. Calling `df["voltage"].ffill()` directly would **corrupt `D2`'s leading `NaN` with `D1`'s last reading**!

1. Sort by `["device_id", "ts"]`.
2. Forward-fill `voltage` strictly **within each `device_id` group**.
3. Count how many leading `NaN`s remain (correctly unfilled!).

**Input**
```python
import numpy as np
import pandas as pd

telemetry = pd.DataFrame({
    "device_id": ["D2", "D1", "D1", "D3", "D2", "D1", "D3", "D2", "D3"],
    "ts": pd.to_datetime([
        "2026-05-01 10:00", "2026-05-01 10:05", "2026-05-01 10:00",
        "2026-05-01 10:10", "2026-05-01 10:05", "2026-05-01 10:10",
        "2026-05-01 10:00", "2026-05-01 10:10", "2026-05-01 10:05",
    ]),
    "voltage": [np.nan, np.nan, 3.3, 5.0, 4.1, 3.4, np.nan, np.nan, np.nan],
})
```

**Expected Output**
```text
Remaining leading nulls: 3
  device_id                  ts  voltage  voltage_ffill
0        D1 2026-05-01 10:00:00      3.3            3.3
1        D1 2026-05-01 10:05:00      NaN            3.3
2        D1 2026-05-01 10:10:00      3.4            3.4
3        D2 2026-05-01 10:00:00      NaN            NaN
4        D2 2026-05-01 10:05:00      4.1            4.1
5        D2 2026-05-01 10:10:00      NaN            4.1
6        D3 2026-05-01 10:00:00      NaN            NaN
7        D3 2026-05-01 10:05:00      NaN            NaN
8        D3 2026-05-01 10:10:00      5.0            5.0
```

**Constraints**
- Use `groupby("device_id")["voltage"].ffill()` (Pandas 2.x/3.0 direct grouped method — aligned automatically to the sorted DataFrame's index!).

<details><summary>Hint</summary>

`df.sort_values(["device_id", "ts"]).reset_index(drop=True)` first, then `.assign(voltage_ffill=lambda d: d.groupby("device_id")["voltage"].ffill())`.

</details>

---

## Problem 8 (Advanced) — Grouped Median Imputation with Global Fallback

**Problem Statement**
On a SaaS usage table where `plan` is a **categorical** column, impute missing `monthly_api_calls` with the **median of each customer's `plan` tier**. Notice `"enterprise"` has *all* missing values — its group median is `NaN`, so fall back to the **global median** of all non-null `monthly_api_calls`!

**Input**
```python
import numpy as np
import pandas as pd

usage = pd.DataFrame({
    "acct_id": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"],
    "plan": pd.Series(
        ["free", "free", "free", "free", "pro", "pro", "pro", "enterprise", "enterprise"],
        dtype="category",
    ),
    "monthly_api_calls": [100.0, np.nan, 200.0, 150.0, 1000.0, np.nan, 1400.0, np.nan, np.nan],
})
```

**Expected Output**
```text
Global median fallback: 200.0
Remaining nulls: 0
  acct_id        plan  monthly_api_calls  api_calls_imputed
0      C1        free              100.0              100.0
1      C2        free                NaN              150.0
2      C3        free              200.0              200.0
3      C4        free              150.0              150.0
4      C5         pro             1000.0             1000.0
5      C6         pro                NaN             1200.0
6      C7         pro             1400.0             1400.0
7      C8  enterprise                NaN              200.0
8      C9  enterprise                NaN              200.0
```

**Constraints**
- Pass `observed=True` to `groupby("plan", observed=True)` (silences the Pandas 2.x FutureWarning and matches Pandas 3.0 default!).
- Use `.transform("median")` chained with `.fillna(global_median)` — no loops or merges.

<details><summary>Hint</summary>

`group_med = d.groupby("plan", observed=True)["monthly_api_calls"].transform("median")`
`global_med = d["monthly_api_calls"].median()`
`d["monthly_api_calls"].fillna(group_med).fillna(global_med)`

</details>

---

## Problem 9 (Advanced) — ML-Safe Train-Only Imputation Pipeline (Zero Leakage)

**Problem Statement**
Computing imputation statistics on the combined train+test dataset causes **data leakage**. Write a clean pipeline on `train_df` and `test_df`:
1. Fit imputation stats **strictly on `train_df`**:
   - Numeric columns (`monthly_logins`, `tenure_mo`): train-only median.
   - Categorical/string column (`plan`): train-only mode (`.mode().iloc[0]`).
2. Add binary missingness indicators (`{col}_missing`, `int8`) for all 3 feature columns in **both** `train_df` and `test_df` before filling.
3. Fill missing values in **both** `train_df` and `test_df` using **only** the `train_df`-fitted `fill_values` dict.

Print the learned `fill_values` dict, plus the transformed `test_df` (notice `test_df` must receive `monthly_logins=17.0` and `plan="free"`, NOT test/combined stats!).

**Input**
```python
import numpy as np
import pandas as pd

train_df = pd.DataFrame({
    "monthly_logins": [12.0, 18.0, np.nan, 20.0, 14.0, 16.0, np.nan, 22.0],
    "tenure_mo": [6.0, 12.0, 18.0, np.nan, 10.0, 8.0, 24.0, 14.0],
    "plan": ["free", "pro", "free", "pro", None, "free", "pro", "free"],
})

test_df = pd.DataFrame({
    "monthly_logins": [np.nan, 200.0, 180.0, 220.0],
    "tenure_mo": [np.nan, 36.0, 48.0, 60.0],
    "plan": [None, "pro", "pro", "pro"],
})
```

**Expected Output**
```text
Learned train-only fill_values: {'monthly_logins': 17.0, 'tenure_mo': 12.0, 'plan': 'free'}
Transformed test_df:
   monthly_logins  tenure_mo plan  monthly_logins_missing  tenure_mo_missing  plan_missing
0            17.0       12.0 free                       1                  1             1
1           200.0       36.0  pro                       0                  0             0
2           180.0       48.0  pro                       0                  0             0
3           220.0       60.0  pro                       0                  0             0
Train remaining nulls: 0 | Test remaining nulls: 0
```

**Constraints**
- Never inspect or call `.median()` / `.mode()` on `test_df` or `pd.concat([train_df, test_df])`.
- Leave original `train_df` and `test_df` unmodified.

<details><summary>Hint</summary>

Write a small `apply_imputer(df, fill_values)` helper that adds `{col}_missing` flags via dict comprehension inside `.assign(**flags)` and then calls `.fillna(fill_values)`.

</details>

---

## Problem 10 (Advanced) — End-to-End Messy Telemetry Cleaning Pipeline

**Problem Statement**
Build a complete cleaning pipeline for raw multi-device telemetry:
1. Sort by `["device_id", "ts"]` (keeping original input order on ties via `kind="stable"`) and deduplicate on `["device_id", "ts"]` keeping `"last"`.
2. Replace string/numeric sentinels (`"NULL"`, `-999`, `"-999"`) with `np.nan` and coerce `temp_c` and `pressure_kpa` via `pd.to_numeric(..., errors="coerce")`.
3. Null out physically impossible temperature spikes (`temp_c < -40` or `temp_c > 120`).
   *(Record total `sentinels_or_spikes_nulled` across the deduplicated rows.)*
4. Per device (`groupby("device_id")`), linearly interpolate `temp_c` and `pressure_kpa` with `limit=1, limit_area="inside"` (round to 2 decimals).
5. Drop any row where **both** `temp_c` and `pressure_kpa` are still `NaN`.

Return the cleaned DataFrame (reset index) and the audit dict `{"rows_in", "dups_removed", "sentinels_or_spikes_nulled", "rows_out", "remaining_nulls"}`.

**Input**
```python
import numpy as np
import pandas as pd

raw = pd.DataFrame({
    "device_id": ["D1", "D1", "D1", "D1", "D1", "D1", "D1", "D2", "D2", "D2"],
    "ts": pd.to_datetime([
        "2026-05-01 10:00", "2026-05-01 10:05", "2026-05-01 10:05",
        "2026-05-01 10:10", "2026-05-01 10:15", "2026-05-01 10:20",
        "2026-05-01 10:25", "2026-05-01 10:00", "2026-05-01 10:05",
        "2026-05-01 10:10",
    ]),
    "temp_c": ["22.0", "NULL", "-999", "26.0", "180.0", "NULL", "32.0", "18.0", "20.0", "22.0"],
    "pressure_kpa": ["101.2", "101.4", "101.4", "101.6", "NULL", "NULL", "102.2", "100.0", "NULL", "100.8"],
})
```

**Expected Output**
```text
Audit: {'rows_in': 10, 'dups_removed': 1, 'sentinels_or_spikes_nulled': 6, 'rows_out': 8, 'remaining_nulls': 0}
  device_id                  ts  temp_c  pressure_kpa
0        D1 2026-05-01 10:00:00    22.0         101.2
1        D1 2026-05-01 10:05:00    24.0         101.4
2        D1 2026-05-01 10:10:00    26.0         101.6
3        D1 2026-05-01 10:15:00    28.0         101.8
4        D1 2026-05-01 10:25:00    32.0         102.2
5        D2 2026-05-01 10:00:00    18.0         100.0
6        D2 2026-05-01 10:05:00    20.0         100.4
7        D2 2026-05-01 10:10:00    22.0         100.8
```

**Constraints**
- Use `limit_area="inside"` so leading/trailing outages are never extrapolated blindly.
- Use `groupby("device_id")[col].transform(lambda s: s.interpolate(...))` so devices never leak into one another.

<details><summary>Hint</summary>

At `D1 10:15` and `10:20`, both `temp_c` and `pressure_kpa` have 2-tick gaps. With `limit=1`, `10:15` gets filled (`28.0`, `101.8`), while `10:20` stays `NaN` in both columns and is cleanly dropped by `dropna(subset=num_cols, how="all")`.

</details>

---

[Check Solutions](./solutions/day_15_solutions.md)
