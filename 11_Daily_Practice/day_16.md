# Day 16 — `groupby().agg()`, Named Aggregations, `observed=True`, `dropna=False` & Multi-Key Summaries

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Difficulty Mix:** 3 Easy · 4 Medium · 3 Advanced (10 problems)
> **Rule:** Attempt all problems without peeking at solutions. Pandas 2.x/3.0 standards apply (CoW-safe, `observed=True` on categoricals, no `iterrows()` or Python loops).

---

## Problem 1 (Easy) — SaaS Plan Revenue Summary

**Problem Statement**
Given a SaaS subscriptions table of active accounts, compute a per-`plan` summary using **named aggregations** containing: `active_accounts` (count of `account_id`), `total_mrr` (sum of `mrr`), `avg_mrr` (mean of `mrr`, rounded to 2 decimals), and `max_seats` (max of `seats`). Return a flat DataFrame sorted alphabetically by `plan`.

**Input**
```python
import pandas as pd

subs = pd.DataFrame({
    "account_id": ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"],
    "plan": ["starter", "pro", "starter", "enterprise", "pro", "enterprise", "starter", "pro"],
    "mrr": [49.0, 199.0, 49.0, 999.0, 249.0, 1299.0, 59.0, 179.0],
    "seats": [2, 8, 3, 40, 10, 55, 4, 6],
    "status": ["active"] * 8,
})
```

**Expected Output**
```text
         plan  active_accounts  total_mrr  avg_mrr  max_seats
0  enterprise                2     2298.0  1149.00         55
1         pro                3      627.0   209.00         10
2     starter                3      157.0    52.33          4
```
Shape: `(3, 5)`

**Constraints**
- Use `groupby(..., as_index=False)` with named keyword aggregations (`col=("src", "func")`).
- Do not use Python loops or `groupby().apply()`.
- Copy-on-Write safe (no chained assignment or `inplace=True`).

<details><summary>Hint</summary>
Compute `avg_mrr=("mrr", "mean")` in `.agg()`, then round that column with `.assign(avg_mrr=lambda d: d["avg_mrr"].round(2))`.
</details>

---

## Problem 2 (Easy) — Multi-Key Retail Store & Department Rollup

**Problem Statement**
Calculate per-`(store, dept)` `revenue` (total `price * units`), `units` (total units sold), and `sku_count` (unique SKU count). Return a flat DataFrame sorted by `["store", "dept"]`.

**Input**
```python
import pandas as pd

skus = pd.DataFrame({
    "store": ["NYC", "NYC", "NYC", "SF", "SF", "SF", "LA"],
    "dept": ["audio", "audio", "home", "audio", "home", "home", "audio"],
    "sku": ["SKU-10", "SKU-11", "SKU-20", "SKU-10", "SKU-21", "SKU-20", "SKU-12"],
    "price": [120.0, 80.0, 50.0, 120.0, 75.0, 50.0, 200.0],
    "units": [2, 3, 4, 1, 2, 5, 1],
})
```

**Expected Output**
```text
  store   dept  revenue  units  sku_count
0    LA  audio    200.0      1          1
1   NYC  audio    480.0      5          2
2   NYC   home    200.0      4          1
3    SF  audio    120.0      1          1
4    SF   home    400.0      7          2
```
Shape: `(5, 5)`

**Constraints**
- Precompute `line_rev = price * units` via `.assign()` before grouping.
- Use `as_index=False` and `"nunique"` for `sku_count`.
- No `groupby().apply()` or Python loops.

<details><summary>Hint</summary>
Use `skus.assign(line_rev=lambda d: d["price"] * d["units"]).groupby(["store", "dept"], as_index=False).agg(...)`.
</details>

---

## Problem 3 (Easy) — Preserving Missing Providers in LLM Eval Logs

**Problem Statement**
By default, `groupby()` silently drops `NaN` keys. Aggregate LLM evaluation runs by `provider` **while keeping missing (`None`/`NaN`) providers**, reporting `runs` (count of `eval_id`) and `avg_latency_ms` (mean `latency_ms`, rounded to 2 decimals).

**Input**
```python
import pandas as pd

evals = pd.DataFrame({
    "eval_id": ["E1", "E2", "E3", "E4", "E5", "E6", "E7"],
    "provider": ["openai", "anthropic", None, "openai", None, "google", "anthropic"],
    "latency_ms": [420.0, 510.0, 600.0, 380.0, 720.0, 290.0, 490.0],
})
```

**Expected Output**
```text
    provider  runs  avg_latency_ms
0  anthropic     2           500.0
1     google     1           290.0
2     openai     2           400.0
3        NaN     2           660.0
```
Shape: `(4, 3)`

**Constraints**
- Must pass `dropna=False` to `groupby()`.
- Do not impute `"unknown"` before grouping; keep `NaN` as the actual key.
- Use named aggregations and `as_index=False`.

<details><summary>Hint</summary>
`evals.groupby("provider", dropna=False, as_index=False).agg(...)` places the `NaN` group last by default.
</details>

---

## Problem 4 (Medium) — Categorical Grouping with `observed=True` vs `observed=False`

**Problem Statement**
A retail DataFrame uses ordered `Categorical` columns `size` (4 levels: `S, M, L, XL`) and `tier` (3 levels: `core, premium, luxury`). Build:
1. `observed_summary`: total `items` (count) and `total_sales` (sum of `amount`) using **`observed=True`**.
2. `full_row_count`: the number of rows that **`observed=False`** would generate (unused Cartesian combinations).

Verify that `observed_summary` contains only combinations that actually appear in the data.

**Input**
```python
import pandas as pd

retail = pd.DataFrame({
    "size": pd.Categorical(["S", "M", "M", "L", "S"], categories=["S", "M", "L", "XL"], ordered=True),
    "tier": pd.Categorical(["core", "core", "premium", "core", "core"], categories=["core", "premium", "luxury"], ordered=True),
    "amount": [25.0, 30.0, 65.0, 35.0, 25.0],
})
```

**Expected Output**
`observed_summary`:
```text
  size     tier  items  total_sales
0    S     core      2         50.0
1    M     core      1         30.0
2    M  premium      1         65.0
3    L     core      1         35.0
```
Shape: `(4, 4)`
`full_row_count`: `12` (`4 * 3` Cartesian combinations; 8 empty rows avoided).

**Constraints**
- Explicitly pass `observed=True` for `observed_summary` and `observed=False` when measuring `full_row_count` (Pandas 2.x compatibility without warnings).
- Do not cast `size` or `tier` to `object`/`str`.

<details><summary>Hint</summary>
In Pandas 2.x, `observed=False` is the legacy default and emits a `FutureWarning`; in Pandas 3.0, `observed=True` becomes the default.
</details>

---

## Problem 5 (Medium) — Clickstream `size` vs `count`, `nunique`, and Conversion Rate

**Problem Statement**
Summarize clickstream events by `channel` computing:
- `events`: total rows including rows with missing `duration_s`
- `dur_non_null`: count of non-null `duration_s` values
- `unique_users`: distinct `user_id` count
- `avg_dur`: mean `duration_s` (ignoring `NaN`, rounded to 2 decimals)
- `conv_rate`: mean of binary `converted` (rounded to 4 decimals)

**Input**
```python
import numpy as np
import pandas as pd

clicks = pd.DataFrame({
    "channel": ["web", "web", "web", "web", "app", "app", "app", "app", "app"],
    "user_id": ["U1", "U2", "U1", "U3", "U4", "U4", "U5", "U5", "U6"],
    "duration_s": [12.0, np.nan, 30.0, 18.0, 25.0, np.nan, 10.0, 20.0, 15.0],
    "converted": [1, 0, 0, 1, 1, 0, 0, 0, 1],
})
```

**Expected Output**
```text
  channel  events  dur_non_null  unique_users  avg_dur  conv_rate
0     app       5             4             3     17.5        0.4
1     web       4             3             3     20.0        0.5
```
Shape: `(2, 6)`

**Constraints**
- Distinguish `"size"` (row count including `NaN`) from `"count"` (non-null count) inside a single `.agg()` call.
- Do not use `groupby().apply()` or Python loops.

<details><summary>Hint</summary>
Pass `events=("duration_s", "size")` and `dur_non_null=("duration_s", "count")` inside `.agg()`.
</details>

---

## Problem 6 (Medium) — A/B Experiment KPI Table with `pd.NamedAgg`

**Problem Statement**
Using `pd.NamedAgg`, produce an experiment summary per `(experiment, variant)` with:
- `users`: row count
- `conversions`: number of rows where `revenue > 0`
- `conv_rate`: `conversions / users` (rounded to 4 decimals)
- `mean_rev`: mean `revenue` (rounded to 2 decimals)
- `rev_sd`: sample standard deviation (`ddof=1`) of `revenue` (rounded to 2 decimals)

**Input**
```python
import pandas as pd

ab = pd.DataFrame({
    "experiment": ["exp_checkout"] * 8 + ["exp_pricing"] * 6,
    "variant": [
        "control", "control", "control", "control",
        "variant", "variant", "variant", "variant",
        "control", "control", "control",
        "variant", "variant", "variant",
    ],
    "user_id": [f"U{i}" for i in range(1, 15)],
    "revenue": [
        0.0, 40.0, 0.0, 80.0,
        60.0, 0.0, 100.0, 40.0,
        20.0, 0.0, 40.0,
        50.0, 50.0, 20.0,
    ],
})
```

**Expected Output**
```text
     experiment  variant  users  conversions  conv_rate  mean_rev  rev_sd
0  exp_checkout  control      4            2     0.5000      30.0   38.30
1  exp_checkout  variant      4            3     0.7500      50.0   41.63
2   exp_pricing  control      3            2     0.6667      20.0   20.00
3   exp_pricing  variant      3            3     1.0000      40.0   17.32
```
Shape: `(4, 7)`

**Constraints**
- Use `pd.NamedAgg(column=..., aggfunc=...)` explicitly.
- Precompute the boolean/int indicator `converted = (revenue > 0).astype("int8")` so every aggregation uses fast built-ins (`"sum"`, `"mean"`, `"std"`, `"count"`).

<details><summary>Hint</summary>
Computing `converted` vectorized before `.groupby()` lets you pass `"sum"` and `"mean"` directly instead of a slower Python lambda.
</details>

---

## Problem 7 (Medium) — Sensor Telemetry Percentiles & Spread

**Problem Statement**
For each `sensor_id`, compute `min_temp`, `max_temp`, `p90_temp` (90th percentile using linear interpolation), and `reading_range` (`max_temp - min_temp`).

**Input**
```python
import pandas as pd

sensors = pd.DataFrame({
    "sensor_id": ["S1"] * 5 + ["S2"] * 4 + ["S3"] * 5,
    "temp_c": [
        20.0, 22.0, 24.0, 26.0, 30.0,
        18.0, 19.0, 21.0, 25.0,
        30.0, 32.0, 35.0, 40.0, 50.0,
    ],
})
```

**Expected Output**
```text
  sensor_id  min_temp  max_temp  p90_temp  reading_range
0        S1      20.0      30.0      28.4           10.0
1        S2      18.0      25.0      23.8            7.0
2        S3      30.0      50.0      46.0           20.0
```
Shape: `(3, 5)`

**Constraints**
- Use a single `.agg()` call to produce `min_temp`, `max_temp`, and `p90_temp`, then derive `reading_range` vectorized via `.assign()`.
- Match NumPy/Pandas default linear interpolation (`s.quantile(0.9)`).

<details><summary>Hint</summary>
Define `p90_temp=pd.NamedAgg(column="temp_c", aggfunc=lambda s: s.quantile(0.9))` and compute `reading_range = d["max_temp"] - d["min_temp"]` after `.agg()`.
</details>

---

## Problem 8 (Advanced) — Order Book VWAP Without `groupby().apply()`

**Problem Statement**
Compute per-`(symbol, side)` execution summary from equity fills: `fills` (row count), `total_qty` (sum of `qty`), `total_notional` (sum of `price * qty`), and **`vwap`** (volume-weighted average price = `total_notional / total_qty`, rounded to 2 decimals). Avoid `groupby().apply()` completely.

**Input**
```python
import pandas as pd

fills = pd.DataFrame({
    "symbol": ["AAPL", "AAPL", "AAPL", "MSFT", "MSFT", "MSFT"],
    "side": ["buy", "buy", "sell", "buy", "sell", "buy"],
    "price": [180.0, 182.0, 185.0, 400.0, 410.0, 404.0],
    "qty": [100, 200, 100, 50, 150, 100],
})
```

**Expected Output**
```text
  symbol  side  fills  total_qty  total_notional    vwap
0   AAPL   buy      2        300         54400.0  181.33
1   AAPL  sell      1        100         18500.0  185.00
2   MSFT   buy      2        150         60400.0  402.67
3   MSFT  sell      1        150         61500.0  410.00
```
Shape: `(4, 6)`

**Constraints**
- Zero `groupby().apply()` calls; zero Python loops.
- Precompute `notional = price * qty`, aggregate with Cython built-ins (`"count"`, `"sum"`), then divide columns after `.agg()`.

<details><summary>Hint</summary>
Weighted averages decompose into `sum(w * x) / sum(w)`, turning a slow per-group Python lambda into two pure C-speed sums.
</details>

---

## Problem 9 (Advanced) — Multi-Column `.agg()` & MultiIndex Flattening

**Problem Statement**
Aggregate LLM evaluation logs by `model` using a **dictionary** mapping `passed -> ["mean", "sum"]` and `cost_usd -> ["sum", "mean"]`. Then:
1. Flatten the resulting MultiIndex columns into `snake_case` names (`pass_rate_mean` or `passed_mean`, `passed_sum`, `cost_usd_sum`, `cost_usd_mean`).
2. Reset index so `model` is a regular column.
3. Sort by `passed_mean` descending, breaking ties by `cost_usd_sum` ascending.

Round `passed_mean` and `cost_usd_mean` to 4 decimals, `cost_usd_sum` to 4 decimals.

**Input**
```python
import pandas as pd

eval_runs = pd.DataFrame({
    "model": [
        "gpt-a", "gpt-a", "gpt-a",
        "claude-b", "claude-b", "claude-b",
        "gemini-c", "gemini-c", "gemini-c",
        "llama-d", "llama-d", "llama-d",
    ],
    "passed": [1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0],
    "cost_usd": [
        0.020, 0.030, 0.010,
        0.015, 0.025, 0.020,
        0.008, 0.012, 0.010,
        0.005, 0.007, 0.006,
    ],
})
```

**Expected Output**
```text
      model  passed_mean  passed_sum  cost_usd_sum  cost_usd_mean
0  claude-b       1.0000           3         0.060          0.020
1   llama-d       0.6667           2         0.018          0.006
2  gemini-c       0.6667           2         0.030          0.010
3     gpt-a       0.6667           2         0.060          0.020
```
Shape: `(4, 5)`

**Constraints**
- Use a dict-style `.agg({"passed": ["mean", "sum"], "cost_usd": ["sum", "mean"]})` specifically to practice MultiIndex flattening.
- Flatten with `["_".join(col) for col in summary.columns]` (or `to_flat_index()`), then `.reset_index()`.
- Explicit tie-breaking sort via `sort_values(by=[...], ascending=[False, True])`.

<details><summary>Hint</summary>
Apply `summary.columns = [f"{c}_{s}" for c, s in summary.columns]` *before* `.reset_index()` so the `"model"` column doesn't get a trailing underscore `"model_"`.
</details>

---

## Problem 10 (Advanced) — Combined `dropna=False`, `observed=True` & Vectorized Churn Rollup

**Problem Statement**
Build a SaaS revenue & churn summary grouped by `channel` (nullable string, must preserve `NaN`) and `plan` (ordered `Categorical` with an unused `"free"` category — must exclude unused combinations). Compute:
- `accounts`: total rows
- `gross_mrr`: sum of `mrr`
- `churned_mrr`: sum of `mrr` where `churned == True`
- `net_mrr`: `gross_mrr - churned_mrr`
- `churn_rate_pct`: `100 * churned_mrr / gross_mrr` rounded to 2 decimals

Sort by `channel` (with `NaN` last) then `plan`.

**Input**
```python
import pandas as pd

subs_churn = pd.DataFrame({
    "channel": ["organic", "organic", "organic", "paid", "paid", "paid", None, None],
    "plan": pd.Categorical(
        ["starter", "starter", "pro", "pro", "enterprise", "enterprise", "starter", "starter"],
        categories=["free", "starter", "pro", "enterprise"],
        ordered=True,
    ),
    "mrr": [50.0, 50.0, 200.0, 200.0, 1000.0, 1000.0, 50.0, 50.0],
    "churned": [False, True, False, True, False, False, True, False],
})
```

**Expected Output**
```text
   channel        plan  accounts  gross_mrr  churned_mrr  net_mrr  churn_rate_pct
0  organic     starter         2      100.0         50.0     50.0            50.0
1  organic         pro         1      200.0          0.0    200.0             0.0
2     paid         pro         1      200.0        200.0      0.0           100.0
3     paid  enterprise         2     2000.0          0.0   2000.0             0.0
4      NaN     starter         2      100.0         50.0     50.0            50.0
```
Shape: `(5, 7)`

**Constraints**
- Must combine **both** `dropna=False` and `observed=True` in the same `groupby()`.
- Precompute `churn_amt = np.where(churned, mrr, 0.0)` (or `mrr * churned`) so zero Python loops or `groupby().apply()` are used.
- No unused `"free"` rows in output.

<details><summary>Hint</summary>
Use `subs_churn.assign(churn_amt=lambda d: d["mrr"].where(d["churned"], 0.0))` before grouping, then derive `net_mrr` and `churn_rate_pct` after `.agg()`.
</details>

---

[Check Solutions](./solutions/day_16_solutions.md)
