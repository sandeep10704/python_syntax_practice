# Day 20 Solutions — `.str` Accessor, `.dt` Time-Series (`resample`, `rolling`, `shift`, `diff`), `pivot_table()`, `melt()` & `explode()`

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`

---

## Solution 1 — Normalizing & Parsing Retail SKU Strings with `.str`

```python
clean = skus["raw_sku"].str.strip().str.upper()
extracted = clean.str.extract(r"SKU-(\d+)-([A-Z]+)")
result = skus.assign(
    clean_sku=clean,
    sku_num=extracted[0],
    tier=extracted[1],
)
```

**Output**
```text
         raw_sku     clean_sku sku_num tier
0  sku-1042-pro   SKU-1042-PRO    1042  PRO
1   SKU-209-std    SKU-209-STD     209  STD
2  sku-3310-max   SKU-3310-MAX    3310  MAX
3  SKU-088-PRO     SKU-088-PRO     088  PRO
```

**Why this beats the alternative:** `.str.extract()` applies one compiled regex across the column and safely returns `NaN` for non-matching strings instead of crashing with `AttributeError: 'NoneType' object has no attribute 'group'`.

---

## Solution 2 — Extracting Clickstream Calendar Features with `.dt`

```python
ts = pd.to_datetime(clicks["ts"])
result = clicks.assign(
    ts=ts,
    hour=ts.dt.hour,
    dayofweek=ts.dt.dayofweek,
    is_weekend=ts.dt.dayofweek >= 5,
    year_month=ts.dt.strftime("%Y-%m"),
)
```

**Output**
```text
  event_id                  ts  hour  dayofweek  is_weekend year_month
0       E1 2026-05-01 08:15:00     8          4       False    2026-05
1       E2 2026-05-02 14:30:00    14          5        True    2026-05
2       E3 2026-05-03 21:05:00    21          6        True    2026-05
3       E4 2026-05-04 09:00:00     9          0       False    2026-05
```

**Why this beats the alternative:** `.dt` extracts datetime components directly from nanosecond integer arrays in C/Cython — orders of magnitude faster than `apply(lambda d: d.weekday())`.

---

## Solution 3 — Counting LLM Eval Tags with `explode()`

```python
result = eval_logs["tags"].explode().value_counts()
```

**Output**
```text
tags
rag              3
latency          2
safety           2
hallucination    1
Name: count, dtype: int64
```

**Why this beats the alternative:** Exploding only the `tags` Series avoids duplicating unrelated wide columns in memory before counting.

---

## Solution 4 — Hourly Sensor Resampling (Modern `"1h"` Alias)

```python
result = (
    sensors.set_index("ts")
    .resample("1h")
    .agg({"temp_c": "mean", "alerts": "sum"})
)
```

**Output**
```text
                     temp_c  alerts
ts                                 
2026-05-10 10:00:00    22.0       1
2026-05-10 11:00:00    28.0       3
2026-05-10 12:00:00     NaN       0
2026-05-10 13:00:00    28.0       0
```

**Why this beats the alternative:** Using modern `"1h"` avoids Pandas 2.2+ deprecation warnings and Pandas 3.0 errors on `"1H"`. Resampling naturally preserves empty gap buckets (`12:00`) that `groupby(ts.dt.floor("1h"))` would silently omit.

---

## Solution 5 — Leakage-Free Lag, Diff & Shifted Rolling Mean

```python
result = (
    prices.sort_values(["symbol", "date"], ignore_index=True)
    .assign(
        prev_close=lambda d: d.groupby("symbol")["close"].shift(1),
        day_diff=lambda d: d.groupby("symbol")["close"].diff(1),
        roll3_prev_mean=lambda d: (
            d.groupby("symbol")["close"]
            .transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
            .round(2)
        ),
    )
)
```

**Output**
```text
  symbol       date  close  prev_close  day_diff  roll3_prev_mean
0   AAPL 2026-05-01  100.0         NaN       NaN              NaN
1   AAPL 2026-05-02  102.0       100.0       2.0              NaN
2   AAPL 2026-05-03  106.0       102.0       4.0           101.00
3   AAPL 2026-05-04  104.0       106.0      -2.0           102.67
4   AAPL 2026-05-05  110.0       104.0       6.0           104.00
5   MSFT 2026-05-01  200.0         NaN       NaN              NaN
6   MSFT 2026-05-02  210.0       200.0      10.0              NaN
7   MSFT 2026-05-03  205.0       210.0      -5.0           205.00
```

**Why this beats the alternative:** Calling `s.shift(1)` *inside* each symbol group guarantees both zero target leakage (current row excluded) and zero cross-symbol bleed (`AAPL` never leaks into `MSFT`).

---

## Solution 6 — A/B Revenue Matrix via `pivot_table()` with Margins

```python
result = pd.pivot_table(
    ab_rev,
    index="channel",
    columns="variant",
    values="revenue",
    aggfunc="sum",
    fill_value=0.0,
    margins=True,
    margins_name="Total",
)
```

**Output**
```text
variant  control  variant  Total
channel                         
app         80.0    250.0  330.0
email       40.0      0.0   40.0
web        150.0    200.0  350.0
Total      270.0    450.0  720.0
```

**Why this beats the alternative:** `pivot_table()` handles duplicate `(channel, variant)` rows (unlike `.pivot()`, which raises `ValueError: Index contains duplicate entries`) and computes row/column totals in a single call.

---

## Solution 7 — Wide-to-Long SaaS MRR Reshaping with `melt()`

```python
result = (
    wide_mrr.melt(id_vars="account_id", var_name="quarter_col", value_name="mrr")
    .assign(quarter=lambda d: d["quarter_col"].str.extract(r"(\d+)", expand=False).astype("int64"))
    .sort_values(["account_id", "quarter"], ignore_index=True)
)
total_mrr = int(result["mrr"].sum())  # 1400
```

**Output**
- Shape: `(8, 4)`
- `total_mrr`: `1400`

**Why this beats the alternative:** `melt()` produces tidy data ready for `groupby`, SQL loading, and Seaborn/Altair plotting without manually concatenating 4 separate column slices.

---

## Solution 8 — Multi-Metric `pivot_table()` with MultiIndex Flattening

```python
piv = pd.pivot_table(
    sales,
    index="region",
    columns="channel",
    values=["revenue", "units"],
    aggfunc="sum",
    fill_value=0,
)
piv.columns = [f"{metric}_{channel}" for metric, channel in piv.columns]
result = (
    piv.reset_index()
    .assign(
        web_rev_share_pct=lambda d: (
            100.0 * d["revenue_web"] / (d["revenue_web"] + d["revenue_app"])
        ).round(2)
    )
)
```

**Output**
```text
  region  revenue_app  revenue_web  units_app  units_web  web_rev_share_pct
0   East        150.0        300.0          3          6              66.67
1   West        220.0        300.0          3          5              57.69
```

**Why this beats the alternative:** Flattening MultiIndex tuples *before* `reset_index()` produces clean, SQL/Parquet-friendly column names ready for direct arithmetic (`d["revenue_web"]`).

---

## Solution 9 — Quarterly (`"QE"`) & Year-End (`"YE"`) Order-Book Resampling

```python
indexed = daily_vol.set_index("date")

quarterly = (
    indexed.resample("QE")[["notional"]]
    .sum()
    .assign(qoq_pct_change=lambda d: (d["notional"].pct_change() * 100.0).round(2))
)

yearly = indexed.resample("YE")[["notional"]].sum()
```

**Output**
`quarterly`:
```text
            notional  qoq_pct_change
date                                
2025-12-31     250.0             NaN
2026-03-31     300.0            20.0
2026-06-30     360.0            20.0
```
`yearly`:
```text
            notional
date                
2025-12-31     250.0
2026-12-31     660.0
```

**Why this beats the alternative:** Modern Pandas 2.2+/3.0 aliases (`"QE"`, `"YE"`, `"ME"`, `"h"`, `"min"`) are explicit about period-end vs period-start anchoring and stay forward-compatible without deprecation warnings or runtime errors.

---

## Solution 10 — Delimited Tags `explode()` + `crosstab()` & Per-User Event Gaps

```python
exploded = (
    events[["user_id", "tags"]]
    .assign(tag=lambda d: d["tags"].str.split(";"))
    .explode("tag")
    .assign(tag=lambda d: d["tag"].str.strip())
)
tag_matrix = pd.crosstab(exploded["user_id"], exploded["tag"])

events_with_gap = (
    events.sort_values(["user_id", "ts"], ignore_index=True)
    .assign(
        mins_since_prev=lambda d: (
            d.groupby("user_id")["ts"].diff().dt.total_seconds() / 60.0
        )
    )
)
```

**Output**
`tag_matrix`:
```text
tag      buy  filter  search  support
user_id                              
U1         1       2       1        1
U2         0       1       2        0
```
`events_with_gap`: `mins_since_prev` = `[NaN, 15.0, 45.0, NaN, 30.0]`

**Why this beats the alternative:** `pd.crosstab()` builds the full frequency matrix directly in one line without adding a dummy `ones` column for `pivot_table()`, and `groupby().diff().dt.total_seconds()` computes session gaps cleanly with zero Python loops.
