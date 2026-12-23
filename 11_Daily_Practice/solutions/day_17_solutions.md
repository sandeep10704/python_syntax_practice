# Day 17 Solutions — `groupby().transform()` vs `filter()` vs `apply(..., include_groups=False)`

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`

---

## Solution 1 — Percentage of Category Revenue

```python
cat_total = skus.groupby("category")["revenue"].transform("sum")
result = skus.assign(pct_of_cat=(100.0 * skus["revenue"] / cat_total).round(2))
```

**Output**
```text
  category    sku  revenue  pct_of_cat
0    audio  SKU-1    300.0        30.0
1    audio  SKU-2    200.0        20.0
2    audio  SKU-3    500.0        50.0
3     home  SKU-4    150.0        37.5
4     home  SKU-5    250.0        62.5
```

**Why this beats the alternative:** `transform("sum")` computes and broadcasts in one call without allocating a temporary summary DataFrame or hashing keys again in a `merge()`.

---

## Solution 2 — Rack-Level Mean Imputation for Sensor Telemetry

```python
rack_mean = sensors.groupby("rack_id")["temp_c"].transform("mean")
result = sensors.assign(temp_filled=sensors["temp_c"].fillna(rack_mean))
```

**Output**
```text
  rack_id sensor_id  temp_c  temp_filled
0      R1        S1    20.0         20.0
1      R1        S2     NaN         22.0
2      R1        S3    24.0         24.0
3      R2        S4    30.0         30.0
4      R2        S5    36.0         36.0
5      R2        S6     NaN         33.0
```

**Why this beats the alternative:** Using `.fillna(rack_mean)` keeps raw `temp_c` intact for auditability, stays Copy-on-Write safe, and runs completely vectorized rather than calling `lambda s: s.fillna(s.mean())` per group.

---

## Solution 3 — Keeping Active Clickstream Sessions

```python
result = clicks.groupby("session_id").filter(lambda g: len(g) >= 3)
```

**Output**
```text
  session_id  event
0     sess_1   view
1     sess_1  click
2     sess_1    buy
5     sess_3   view
6     sess_3  click
7     sess_3   cart
8     sess_3    buy
```

**Why this beats the alternative:** `groupby().filter()` reads directly like SQL `HAVING COUNT(*) >= 3`. On multi-million-row tables, the faster equivalent is `clicks.loc[clicks.groupby("session_id")["event"].transform("size") >= 3]`, which avoids per-group Python calls.

---

## Solution 4 — Within-Model Latency Z-Scores (Zero-Variance Safe)

```python
import numpy as np

grp = evals.groupby("model")["latency_ms"]
mu = grp.transform("mean")
sd = grp.transform("std").replace(0.0, np.nan)
result = evals.assign(latency_z=((evals["latency_ms"] - mu) / sd).fillna(0.0).round(4))
```

**Output**
```text
  model  latency_ms  latency_z
0    m1       100.0       -1.0
1    m1       200.0        0.0
2    m1       300.0        1.0
3    m2        50.0       -1.0
4    m2        70.0        0.0
5    m2        90.0        1.0
6    m3       120.0        0.0
7    m3       120.0        0.0
```

**Why this beats the alternative:** Calling `transform("mean")` and `transform("std")` separately uses compiled Cython reductions instead of `transform(lambda s: (s - s.mean()) / s.std())` (which executes Python per group and leaves `NaN` on constant groups).

---

## Solution 5 — Within-Plan Dense Rank & Gap to Leader

```python
result = subs.assign(
    plan_rank=lambda d: d.groupby("plan")["mrr"].rank(method="dense", ascending=False).astype("int64"),
    gap_to_leader=lambda d: d.groupby("plan")["mrr"].transform("max") - d["mrr"],
)
```

**Output**
```text
  account_id plan     mrr  plan_rank  gap_to_leader
0         A1  pro   300.0          2          200.0
1         A2  pro   500.0          1            0.0
2         A3  pro   300.0          2          200.0
3         A4  pro   200.0          3          300.0
4         A5  ent  1200.0          2          300.0
5         A6  ent  1500.0          1            0.0
6         A7  ent  1200.0          2          300.0
```

**Why this beats the alternative:** `rank(method="dense")` mirrors SQL `DENSE_RANK()` directly in Cython without sorting each group inside a Python `.apply()`.

---

## Solution 6 — Running Net Position & Peak Exposure per Symbol

```python
result = (
    trades.sort_values(["symbol", "ts"], ignore_index=True)
    .assign(net_pos=lambda d: d.groupby("symbol")["signed_qty"].cumsum())
    .assign(peak_pos=lambda d: d.groupby("symbol")["net_pos"].cummax())
)
```

**Output**
```text
  symbol                  ts  signed_qty  net_pos  peak_pos
0   AAPL 2026-03-01 09:30:00          50       50        50
1   AAPL 2026-03-01 09:31:00         100      150       150
2   AAPL 2026-03-01 09:32:00         -80       70       150
3   MSFT 2026-03-01 09:30:00          40       40        40
4   MSFT 2026-03-01 09:31:00         -10       30        40
5   MSFT 2026-03-01 09:32:00          60       90        90
```

**Why this beats the alternative:** Explicit chronological sorting guarantees `cumsum()`/`cummax()` reflect market time, while the built-in cumulative kernels avoid slow `expanding()` Python callbacks.

---

## Solution 7 — Multi-Condition Group Filtering on A/B Experiments

```python
def is_valid_experiment(g: pd.DataFrame) -> bool:
    counts = g["variant"].value_counts()
    has_both = counts.get("control", 0) >= 2 and counts.get("variant", 0) >= 2
    return bool(has_both and g["revenue"].mean() > 50.0)

result = ab.groupby("experiment").filter(is_valid_experiment)
```

**Output**
`8` rows retained (`E1` with 4 rows, `E4` with 4 rows). `E2` (insufficient control sample) and `E3` (mean revenue `35.0 <= 50.0`) are removed completely.

**Why this beats the alternative:** Extracting a typed predicate function keeps multi-condition group rules readable, testable, and explicit compared to deeply nested boolean merges.

---

## Solution 8 — Monthly Cohort Retention Table

```python
c_dt = pd.to_datetime(events["cohort_month"], format="%Y-%m")
a_dt = pd.to_datetime(events["active_month"], format="%Y-%m")

cohort_counts = (
    events.assign(month_offset=(a_dt.dt.year - c_dt.dt.year) * 12 + (a_dt.dt.month - c_dt.dt.month))
    .groupby(["cohort_month", "month_offset"], as_index=False)
    .agg(active_users=("user_id", "nunique"))
)

cohort_sizes = cohort_counts.groupby("cohort_month")["active_users"].transform("max")
result = cohort_counts.assign(
    retention_pct=(100.0 * cohort_counts["active_users"] / cohort_sizes).round(2)
)
```

**Output**
```text
  cohort_month  month_offset  active_users  retention_pct
0      2026-01             0             4          100.0
1      2026-01             1             2           50.0
2      2026-01             2             2           50.0
3      2026-02             0             2          100.0
4      2026-02             1             1           50.0
```

**Why this beats the alternative:** Integer year/month subtraction avoids constructing `Period` objects or calling `.apply(lambda p: p.n)`. Note: if a cohort could ever have missing offset-0 rows, look up `month_offset == 0` via `.map()` instead of `transform("max")`.

---

## Solution 9 — Top-2 Largest Trades per Desk (`head()` vs `apply()`)

```python
result = (
    book.assign(notional=lambda d: d["qty"] * d["price"])
    .sort_values(["desk", "notional"], ascending=[True, False])
    .groupby("desk", sort=False)
    .head(2)
    .reset_index(drop=True)
)
```

**Output**
```text
  trade_id desk   qty  price  notional
0       T3   eq    50  200.0   10000.0
1       T2   eq   200   40.0    8000.0
2       T5   fx  5000    1.1    5500.0
3       T6   fx  3000    1.0    3000.0
```

**Why this beats the alternative:** `sort_values()` + `groupby().head(2)` is vectorized and orders of magnitude faster than `groupby().apply(lambda g: g.nlargest(2, "notional"), include_groups=False)` — reserve `.apply()` strictly for logic that cannot be expressed with sort/agg/transform.

---

## Solution 10 — Multi-Column Per-Model Eval Summary with `include_groups=False`

```python
import numpy as np

def summarize_model(g: pd.DataFrame) -> pd.Series:
    total_cost = ((g["tokens"] / 1000.0) * g["cost_per_1k"]).sum()
    p50 = g["latency_ms"].quantile(0.50)
    p95 = g["latency_ms"].quantile(0.95)
    p95_to_p50 = p95 / p50 if p50 > 0 else np.nan
    pass_sum = g["passed"].sum()
    pass_avg_score = (
        (g["passed"] * g["quality_score"]).sum() / pass_sum
        if pass_sum > 0 else np.nan
    )
    return pd.Series({
        "total_cost": round(float(total_cost), 4),
        "p95_to_p50": round(float(p95_to_p50), 4),
        "pass_avg_score": round(float(pass_avg_score), 4),
    })

result = (
    eval_detail.groupby("model")
    .apply(summarize_model, include_groups=False)
    .reset_index()
)
```

**Output**
```text
      model  total_cost  p95_to_p50  pass_avg_score
0  claude-b       0.048        2.80          0.9000
1     gpt-a       0.080        1.88          0.8833
```

**Why this beats the alternative:** Passing `include_groups=False` is mandatory in Pandas 2.2+/3.0 to keep grouping columns out of `g` and avoid `DeprecationWarning` / `FutureWarning` while returning a clean multi-metric `Series` per group.
