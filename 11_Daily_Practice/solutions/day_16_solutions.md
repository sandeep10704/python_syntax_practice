# Day 16 Solutions — `groupby().agg()`, Named Aggregations, `observed=True`, `dropna=False` & Multi-Key Summaries

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`

---

## Solution 1 — SaaS Plan Revenue Summary

```python
result = (
    subs.groupby("plan", as_index=False)
    .agg(
        active_accounts=("account_id", "count"),
        total_mrr=("mrr", "sum"),
        avg_mrr=("mrr", "mean"),
        max_seats=("seats", "max"),
    )
    .assign(avg_mrr=lambda d: d["avg_mrr"].round(2))
    .sort_values("plan", ignore_index=True)
)
```

**Output**
```text
         plan  active_accounts  total_mrr  avg_mrr  max_seats
0  enterprise                2     2298.0  1149.00         55
1         pro                3      627.0   209.00         10
2     starter                3      157.0    52.33          4
```

**Why this beats the alternative:** Named tuple aggregations return a clean flat schema in one Cython pass — no MultiIndex headers to unwrap and much faster than `groupby().apply(lambda g: pd.Series(...))`.

---

## Solution 2 — Multi-Key Retail Store & Department Rollup

```python
result = (
    skus.assign(line_rev=lambda d: d["price"] * d["units"])
    .groupby(["store", "dept"], as_index=False)
    .agg(
        revenue=("line_rev", "sum"),
        units=("units", "sum"),
        sku_count=("sku", "nunique"),
    )
    .sort_values(["store", "dept"], ignore_index=True)
)
```

**Output**
```text
  store   dept  revenue  units  sku_count
0    LA  audio    200.0      1          1
1   NYC  audio    480.0      5          2
2   NYC   home    200.0      4          1
3    SF  audio    120.0      1          1
4    SF   home    400.0      7          2
```

**Why this beats the alternative:** Vectorized precomputation (`price * units`) runs once on contiguous NumPy/Arrow arrays rather than inside a per-group Python callback.

---

## Solution 3 — Preserving Missing Providers in LLM Eval Logs

```python
result = (
    evals.groupby("provider", dropna=False, as_index=False)
    .agg(
        runs=("eval_id", "count"),
        avg_latency_ms=("latency_ms", "mean"),
    )
    .assign(avg_latency_ms=lambda d: d["avg_latency_ms"].round(2))
)
```

**Output**
```text
    provider  runs  avg_latency_ms
0  anthropic     2           500.0
1     google     1           290.0
2     openai     2           400.0
3        NaN     2           660.0
```

**Why this beats the alternative:** Default `dropna=True` silently drops 2 of 7 rows (~29% of eval runs), skewing total counts and hiding telemetry gaps. `dropna=False` keeps missing keys visible without mutating raw values.

---

## Solution 4 — Categorical Grouping with `observed=True` vs `observed=False`

```python
observed_summary = (
    retail.groupby(["size", "tier"], observed=True, as_index=False)
    .agg(
        items=("amount", "count"),
        total_sales=("amount", "sum"),
    )
)

full_row_count = len(
    retail.groupby(["size", "tier"], observed=False, as_index=False)
    .agg(items=("amount", "count"))
)
# full_row_count == 12 (4 * 3 Cartesian combinations)
```

**Output**
```text
  size     tier  items  total_sales
0    S     core      2         50.0
1    M     core      1         30.0
2    M  premium      1         65.0
3    L     core      1         35.0
```
`full_row_count`: `12`

**Why this beats the alternative:** With high-cardinality categoricals (e.g., 100 stores × 1,000 SKUs × 50 categories), `observed=False` explodes memory into millions of empty zero rows. Explicit `observed=True` prevents both memory blowups and Pandas 2.x `FutureWarning`s while matching Pandas 3.0's default.

---

## Solution 5 — Clickstream `size` vs `count`, `nunique`, and Conversion Rate

```python
result = (
    clicks.groupby("channel", as_index=False)
    .agg(
        events=("duration_s", "size"),
        dur_non_null=("duration_s", "count"),
        unique_users=("user_id", "nunique"),
        avg_dur=("duration_s", "mean"),
        conv_rate=("converted", "mean"),
    )
    .assign(
        avg_dur=lambda d: d["avg_dur"].round(2),
        conv_rate=lambda d: d["conv_rate"].round(4),
    )
)
```

**Output**
```text
  channel  events  dur_non_null  unique_users  avg_dur  conv_rate
0     app       5             4             3     17.5        0.4
1     web       4             3             3     20.0        0.5
```

**Why this beats the alternative:** Every metric uses a compiled Cython aggregation in one pass. Confusing `"count"` with `"size"` is a classic silent bug that undercounts event volume whenever optional columns contain `NaN`.

---

## Solution 6 — A/B Experiment KPI Table with `pd.NamedAgg`

```python
result = (
    ab.assign(converted=lambda d: (d["revenue"] > 0).astype("int8"))
    .groupby(["experiment", "variant"], observed=True, as_index=False)
    .agg(
        users=pd.NamedAgg(column="user_id", aggfunc="count"),
        conversions=pd.NamedAgg(column="converted", aggfunc="sum"),
        conv_rate=pd.NamedAgg(column="converted", aggfunc="mean"),
        mean_rev=pd.NamedAgg(column="revenue", aggfunc="mean"),
        rev_sd=pd.NamedAgg(column="revenue", aggfunc="std"),
    )
    .assign(
        conv_rate=lambda d: d["conv_rate"].round(4),
        mean_rev=lambda d: d["mean_rev"].round(2),
        rev_sd=lambda d: d["rev_sd"].round(2),
    )
)
```

**Output**
```text
     experiment  variant  users  conversions  conv_rate  mean_rev  rev_sd
0  exp_checkout  control      4            2     0.5000      30.0   38.30
1  exp_checkout  variant      4            3     0.7500      50.0   41.63
2   exp_pricing  control      3            2     0.6667      20.0   20.00
3   exp_pricing  variant      3            3     1.0000      40.0   17.32
```

**Why this beats the alternative:** Precomputing `converted` eliminates custom Python lambdas like `lambda s: (s > 0).mean()`, letting Pandas stay 100% inside Cython kernels. `pd.NamedAgg` makes column lineage self-documenting in wide analytics pipelines.

---

## Solution 7 — Sensor Telemetry Percentiles & Spread

```python
result = (
    sensors.groupby("sensor_id", as_index=False)
    .agg(
        min_temp=pd.NamedAgg(column="temp_c", aggfunc="min"),
        max_temp=pd.NamedAgg(column="temp_c", aggfunc="max"),
        p90_temp=pd.NamedAgg(column="temp_c", aggfunc=lambda s: s.quantile(0.9)),
    )
    .assign(reading_range=lambda d: d["max_temp"] - d["min_temp"])
)
```

**Output**
```text
  sensor_id  min_temp  max_temp  p90_temp  reading_range
0        S1      20.0      30.0      28.4           10.0
1        S2      18.0      25.0      23.8            7.0
2        S3      30.0      50.0      46.0           20.0
```

**Why this beats the alternative:** Computing `reading_range` as a vectorized column subtraction *after* `.agg()` avoids a second custom Python reduction (`lambda s: s.max() - s.min()`) over every group.

---

## Solution 8 — Order Book VWAP Without `groupby().apply()`

```python
result = (
    fills.assign(notional=lambda d: d["price"] * d["qty"])
    .groupby(["symbol", "side"], as_index=False)
    .agg(
        fills=("qty", "count"),
        total_qty=("qty", "sum"),
        total_notional=("notional", "sum"),
    )
    .assign(vwap=lambda d: (d["total_notional"] / d["total_qty"]).round(2))
)
```

**Output**
```text
  symbol  side  fills  total_qty  total_notional    vwap
0   AAPL   buy      2        300         54400.0  181.33
1   AAPL  sell      1        100         18500.0  185.00
2   MSFT   buy      2        150         60400.0  402.67
3   MSFT  sell      1        150         61500.0  410.00
```

**Why this beats the alternative:** `groupby().apply(lambda g: np.average(g["price"], weights=g["qty"]))` triggers Python overhead per group and emits deprecation warnings without `include_groups=False`. Decomposing VWAP into two Cython sums is 10–50× faster on large order books.

---

## Solution 9 — Multi-Column `.agg()` & MultiIndex Flattening

```python
summary = eval_runs.groupby("model").agg({
    "passed": ["mean", "sum"],
    "cost_usd": ["sum", "mean"],
})
summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
result = (
    summary.reset_index()
    .assign(
        passed_mean=lambda d: d["passed_mean"].round(4),
        cost_usd_sum=lambda d: d["cost_usd_sum"].round(4),
        cost_usd_mean=lambda d: d["cost_usd_mean"].round(4),
    )
    .sort_values(["passed_mean", "cost_usd_sum"], ascending=[False, True], ignore_index=True)
)
```

**Output**
```text
      model  passed_mean  passed_sum  cost_usd_sum  cost_usd_mean
0  claude-b       1.0000           3         0.060          0.020
1   llama-d       0.6667           2         0.018          0.006
2  gemini-c       0.6667           2         0.030          0.010
3     gpt-a       0.6667           2         0.060          0.020
```

**Why this beats the alternative:** Flattening columns *before* `reset_index()` avoids awkward `"model_"` trailing underscores and keeps downstream Parquet/SQL exports compatible with single-level schemas.

---

## Solution 10 — Combined `dropna=False`, `observed=True` & Vectorized Churn Rollup

```python
result = (
    subs_churn.assign(churn_amt=lambda d: d["mrr"].where(d["churned"], 0.0))
    .groupby(["channel", "plan"], dropna=False, observed=True, as_index=False)
    .agg(
        accounts=("mrr", "size"),
        gross_mrr=("mrr", "sum"),
        churned_mrr=("churn_amt", "sum"),
    )
    .assign(
        net_mrr=lambda d: d["gross_mrr"] - d["churned_mrr"],
        churn_rate_pct=lambda d: (100.0 * d["churned_mrr"] / d["gross_mrr"]).round(2),
    )
    .sort_values(["channel", "plan"], na_position="last", ignore_index=True)
)
```

**Output**
```text
   channel        plan  accounts  gross_mrr  churned_mrr  net_mrr  churn_rate_pct
0  organic     starter         2      100.0         50.0     50.0            50.0
1  organic         pro         1      200.0          0.0    200.0             0.0
2     paid         pro         1      200.0        200.0      0.0           100.0
3     paid  enterprise         2     2000.0          0.0   2000.0             0.0
4      NaN     starter         2      100.0         50.0     50.0            50.0
```

**Why this beats the alternative:** Combining `dropna=False` with `observed=True` keeps real missing attribution data (`channel=NaN`) while preventing phantom rows for unused `"free"` plan combinations. Vectorized `.where()` avoids per-group boolean slicing inside `.apply()`.
