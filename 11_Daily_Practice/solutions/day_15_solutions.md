# Day 15 — Solutions

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Back to Problems:** [Day 15 Problems](../day_15.md)

---

## Solution 1 — Null Audit Report

```python
import pandas as pd

saas = pd.DataFrame({
    "account_id": ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"],
    "email": ["a1@co.io", None, "a3@co.io", None, "a5@co.io", "a6@co.io", "a7@co.io", "a8@co.io"],
    "plan": ["pro", "free", "pro", None, "free", None, "starter", "starter"],
    "seats": [120, 15, None, None, 30, 80, None, 45],
    "active": [True, False, True, None, None, False, True, False],
})

non_null = saas.notna().sum()
null_count = saas.isna().sum()

audit = (
    pd.DataFrame({
        "column": saas.columns,
        "non_null": non_null.to_numpy(),
        "null_count": null_count.to_numpy(),
        "null_pct": (null_count / len(saas) * 100).round(1).to_numpy(),
    })
    .sort_values(by=["null_pct", "column"], ascending=[False, True])
    .reset_index(drop=True)
)

any_null_ids = saas.loc[saas.isna().any(axis=1), "account_id"].tolist()
non_id_cols = saas.drop(columns=["account_id"])
all_null_ids = saas.loc[non_id_cols.isna().all(axis=1), "account_id"].tolist()

print(audit)
print(f"Rows with any null ({len(any_null_ids)}): {any_null_ids}")
print(f"Rows with all non-ID cols null ({len(all_null_ids)}): {all_null_ids}")
```

**Output:**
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

**Explanation & Takeaway:** Checking `all(axis=1)` on non-key columns exposes dead/corrupt skeleton records (`A4`) that look non-empty only because an `account_id` is present.

---

## Solution 2 — Precision Dropping with `dropna()` (`how` vs `thresh`)

```python
import pandas as pd

saas = pd.DataFrame({
    "account_id": ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"],
    "email": ["a1@co.io", None, "a3@co.io", None, "a5@co.io", "a6@co.io", "a7@co.io", "a8@co.io"],
    "plan": ["pro", "free", "pro", None, "free", None, "starter", "starter"],
    "seats": [120, 15, None, None, 30, 80, None, 45],
    "active": [True, False, True, None, None, False, True, False],
})

any_ids = saas.dropna(subset=["email", "plan"], how="any")["account_id"].tolist()
all_ids = saas.dropna(subset=["email", "plan"], how="all")["account_id"].tolist()
thresh_ids = saas.dropna(thresh=4)["account_id"].tolist()

print(f"subset=[email,plan], how='any' ({len(any_ids)}): {any_ids}")
print(f"subset=[email,plan], how='all' ({len(all_ids)}): {all_ids}")
print(f"thresh=4 ({len(thresh_ids)}): {thresh_ids}")
```

**Output:**
```text
subset=[email,plan], how='any' (5): ['A1', 'A3', 'A5', 'A7', 'A8']
subset=[email,plan], how='all' (7): ['A1', 'A2', 'A3', 'A5', 'A6', 'A7', 'A8']
thresh=4 (7): ['A1', 'A2', 'A3', 'A5', 'A6', 'A7', 'A8']
```

**Explanation & Takeaway:** Prefer `subset=...` over blanket `df.dropna()` so missing optional metadata doesn't wipe out otherwise usable records. Remember `thresh` counts **non-null** values required to *keep* a row.

---

## Solution 3 — Type-Appropriate Static `fillna()` + Missingness Flag

```python
import pandas as pd

saas = pd.DataFrame({
    "account_id": ["A1", "A2", "A3", "A4", "A5"],
    "email": ["a1@co.io", None, "a3@co.io", "a4@co.io", "a5@co.io"],
    "plan": ["pro", "free", None, "starter", "pro"],
    "seats": [120.0, 15.0, None, 30.0, 80.0],
    "active": pd.Series([True, False, None, True, False], dtype="boolean"),
})

seats_median = saas["seats"].median()

cleaned = (
    saas.assign(seats_missing=lambda d: d["seats"].isna().astype("int8"))
    .fillna({
        "email": "unknown",
        "plan": "free",
        "seats": seats_median,
        "active": False,
    })
)

print(f"seats median used: {seats_median}")
print(f"Remaining nulls: {int(cleaned.isna().sum().sum())}")
print(cleaned)
```

**Output:**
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

**Explanation & Takeaway:** Passing a dict to `.fillna()` applies domain-specific defaults per column in one step, and preserving `seats_missing` keeps the signal that missingness itself may correlate with churn! Using nullable `"boolean"` avoids Pandas 2.2/3.0 silent-downcasting warnings when filling booleans.

---

## Solution 4 — Bounded `.ffill(limit=1)` & `.bfill(limit=1)`

```python
import numpy as np
import pandas as pd

pressure = pd.Series([10.0, np.nan, 14.0, np.nan, np.nan, np.nan, 22.0], name="kpa")

ffill_1 = pressure.ffill(limit=1)
bfill_1 = pressure.bfill(limit=1)
both_1 = pressure.ffill(limit=1).bfill(limit=1)

fmt = lambda s: [None if pd.isna(v) else float(v) for v in s]

print(f"ffill_1 ({int(ffill_1.isna().sum())} nulls): {fmt(ffill_1)}")
print(f"bfill_1 ({int(bfill_1.isna().sum())} nulls): {fmt(bfill_1)}")
print(f"both_1  ({int(both_1.isna().sum())} null):  {fmt(both_1)}")
```

**Output:**
```text
ffill_1 (2 nulls): [10.0, 10.0, 14.0, 14.0, None, None, 22.0]
bfill_1 (2 nulls): [10.0, 14.0, 14.0, None, None, 22.0, 22.0]
both_1  (1 null):  [10.0, 10.0, 14.0, 14.0, None, 22.0, 22.0]
```

**Explanation & Takeaway:** Bounding `.ffill(limit=1)` and `.bfill(limit=1)` prevents stale values from being carried blindly across multi-hour sensor outages. **Gotcha:** In ML forecasting, avoid `.bfill()` on causal features—using future readings leaks target information backward in time!

---

## Solution 5 — Linear vs Time-Weighted Interpolation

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

interp_linear = temp_c.interpolate(method="linear")
interp_time = temp_c.interpolate(method="time")

print(
    f"At 10:05 -> linear: {interp_linear.loc['2026-05-01 10:05']} "
    f"| time: {interp_time.loc['2026-05-01 10:05']}"
)
print(
    f"At 10:35 -> linear: {interp_linear.loc['2026-05-01 10:35']} "
    f"| time: {interp_time.loc['2026-05-01 10:35']}"
)
```

**Output:**
```text
At 10:05 -> linear: 24.0 | time: 22.0
At 10:35 -> linear: 33.0 | time: 34.0
```

**Explanation & Takeaway:** Whenever telemetry arrives irregularly, `method="linear"` introduces bias because it assumes equal spacing between rows. `method="time"` weights values proportionally to true elapsed timestamps (`10:05` is 1/4 of the way from `10:00` to `10:20` → `22.0`; `10:35` is 2/3 of the way from `10:25` to `10:40` → `34.0`).

---

## Solution 6 — Multi-Sentinel Cleanup Without Deprecated Downcasting

```python
import numpy as np
import pandas as pd

raw_edge = pd.DataFrame({
    "reading_id": [1, 2, 3, 4, 5, 6],
    "temp_c": ["21.5", "-999", None, "ERR", "23.0", "9999"],
    "humidity": ["45", "N/A", "50", "", "--", None],
})
sentinels = [-999, 9999, "-999", "9999", "ERR", "N/A", "", "--"]

cols = ["temp_c", "humidity"]
orig_nulls = raw_edge[cols].isna().sum()

cleaned = raw_edge.assign(
    **{
        c: pd.to_numeric(raw_edge[c].replace(sentinels, np.nan), errors="coerce")
        for c in cols
    }
)

for c in cols:
    added = int(cleaned[c].isna().sum() - orig_nulls[c])
    print(
        f"{c} -> orig_nulls: {int(orig_nulls[c])} "
        f"| sentinel_nulls_added: {added} "
        f"| dtype: {cleaned[c].dtype} "
        f"| mean: {cleaned[c].mean()}"
    )
```

**Output:**
```text
temp_c -> orig_nulls: 1 | sentinel_nulls_added: 3 | dtype: float64 | mean: 22.25
humidity -> orig_nulls: 1 | sentinel_nulls_added: 3 | dtype: float64 | mean: 47.5
```

**Explanation & Takeaway:** Replacing sentinels and immediately calling `pd.to_numeric(..., errors="coerce")` enforces numeric dtypes cleanly without relying on Pandas' deprecated silent downcasting behavior. Tracking `sentinel_nulls_added` separates true upstream packet loss from firmware error codes.

---

## Solution 7 — Grouped `.ffill()` Without Cross-Device Leakage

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

out = (
    telemetry.sort_values(["device_id", "ts"])
    .reset_index(drop=True)
    .assign(voltage_ffill=lambda d: d.groupby("device_id")["voltage"].ffill())
)

print(f"Remaining leading nulls: {int(out['voltage_ffill'].isna().sum())}")
print(out)
```

**Output:**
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

**Explanation & Takeaway:** Sorting by `["device_id", "ts"]` before `groupby("device_id")["voltage"].ffill()` keeps every device strictly isolated so `D1`'s `3.4V` never bleeds into `D2`'s initial `NaN`.

---

## Solution 8 — Grouped Median Imputation with Global Fallback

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

global_med = usage["monthly_api_calls"].median()

out = usage.assign(
    api_calls_imputed=lambda d: (
        d["monthly_api_calls"]
        .fillna(d.groupby("plan", observed=True)["monthly_api_calls"].transform("median"))
        .fillna(global_med)
    )
)

print(f"Global median fallback: {global_med}")
print(f"Remaining nulls: {int(out['api_calls_imputed'].isna().sum())}")
print(out)
```

**Output:**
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

**Explanation & Takeaway:** Always chain a global fallback after grouped imputation—if a rare or brand-new segment (`"enterprise"`) arrives entirely null, `.transform("median")` produces `NaN` for that whole group! Always pass `observed=True` when grouping on categorical columns.

---

## Solution 9 — ML-Safe Train-Only Imputation Pipeline (Zero Leakage)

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

num_cols = ["monthly_logins", "tenure_mo"]
cat_cols = ["plan"]

fill_values = {c: float(train_df[c].median()) for c in num_cols}
for c in cat_cols:
    fill_values[c] = train_df[c].mode(dropna=True).iloc[0]


def apply_imputer(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    flags = {f"{col}_missing": df[col].isna().astype("int8") for col in stats}
    return df.assign(**flags).fillna(stats)


train_clean = apply_imputer(train_df, fill_values)
test_clean = apply_imputer(test_df, fill_values)

print(f"Learned train-only fill_values: {fill_values}")
print("Transformed test_df:")
print(test_clean)
print(
    f"Train remaining nulls: {int(train_clean.isna().sum().sum())} "
    f"| Test remaining nulls: {int(test_clean.isna().sum().sum())}"
)
```

**Output:**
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

**Explanation & Takeaway:** Fitting medians and modes exclusively on `train_df` prevents future/test distribution shifts from leaking into model evaluation (here `test_df` logins average `200`, which would bias a leaky combined median upward). In scikit-learn pipelines, this mirrors `SimpleImputer(add_indicator=True)` fit on `X_train` and `.transform()`-ed on `X_test`.

---

## Solution 10 — End-to-End Messy Telemetry Cleaning Pipeline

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

rows_in = len(raw)
num_cols = ["temp_c", "pressure_kpa"]
sentinels = ["NULL", "-999", -999]

deduped = (
    raw.sort_values(["device_id", "ts"], kind="stable")
    .drop_duplicates(subset=["device_id", "ts"], keep="last")
    .reset_index(drop=True)
)
dups_removed = rows_in - len(deduped)

coerced = deduped.assign(
    **{
        c: pd.to_numeric(deduped[c].replace(sentinels, np.nan), errors="coerce")
        for c in num_cols
    }
)
spike_mask = (coerced["temp_c"] < -40) | (coerced["temp_c"] > 120)
coerced.loc[spike_mask, "temp_c"] = np.nan

sentinels_or_spikes_nulled = int(coerced[num_cols].isna().sum().sum())

interpolated = coerced.assign(
    **{
        c: coerced.groupby("device_id")[c].transform(
            lambda s: s.interpolate(method="linear", limit=1, limit_area="inside")
        ).round(2)
        for c in num_cols
    }
)

cleaned = interpolated.dropna(subset=num_cols, how="all").reset_index(drop=True)

audit = {
    "rows_in": rows_in,
    "dups_removed": dups_removed,
    "sentinels_or_spikes_nulled": sentinels_or_spikes_nulled,
    "rows_out": len(cleaned),
    "remaining_nulls": int(cleaned[num_cols].isna().sum().sum()),
}

print(f"Audit: {audit}")
print(cleaned)
```

**Output:**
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

**Explanation & Takeaway:** The ordering of stages matters critically: deduplicate *before* sentinel/spike nulling, null physical spikes *before* interpolating (otherwise `180.0` would poison neighbor interpolations!), interpolate per device with `limit_area="inside"`, and only then drop completely unrecoverable rows (`D1 10:20`).
