# Day 17 — `groupby().transform()` vs `filter()` vs `apply(..., include_groups=False)`

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Difficulty Mix:** 3 Easy · 4 Medium · 3 Advanced (10 problems)
> **Rule:** Attempt all problems without peeking at solutions. Pandas 2.x/3.0 standards apply (CoW-safe, `include_groups=False` on `groupby().apply()`, `observed=True` on categoricals).

---

## Problem 1 (Easy) — Percentage of Category Revenue

**Problem Statement**
Add a `pct_of_cat` column giving each SKU's revenue as a percentage (`0–100`) of its own `category` total, rounded to 2 decimals. Preserve the original 5 rows and row order.

**Input**
```python
import pandas as pd

skus = pd.DataFrame({
    "category": ["audio", "audio", "audio", "home", "home"],
    "sku": ["SKU-1", "SKU-2", "SKU-3", "SKU-4", "SKU-5"],
    "revenue": [300.0, 200.0, 500.0, 150.0, 250.0],
})
```

**Expected Output**
```text
  category    sku  revenue  pct_of_cat
0    audio  SKU-1    300.0        30.0
1    audio  SKU-2    200.0        20.0
2    audio  SKU-3    500.0        50.0
3     home  SKU-4    150.0        37.5
4     home  SKU-5    250.0        62.5
```
Shape: `(5, 4)`

**Constraints**
- Use `groupby("category")["revenue"].transform("sum")` — do **not** create an intermediate `.agg()` + `.merge()`.
- Copy-on-Write safe (use `.assign()` or single assignment).

<details><summary>Hint</summary>
`transform("sum")` broadcasts each group's sum back to the exact original index so you can divide directly.
</details>

---

## Problem 2 (Easy) — Rack-Level Mean Imputation for Sensor Telemetry

**Problem Statement**
Fill missing `temp_c` readings using the mean temperature of each sensor's own `rack_id`, producing a new column `temp_filled` (do not overwrite `temp_c`).

**Input**
```python
import numpy as np
import pandas as pd

sensors = pd.DataFrame({
    "rack_id": ["R1", "R1", "R1", "R2", "R2", "R2"],
    "sensor_id": ["S1", "S2", "S3", "S4", "S5", "S6"],
    "temp_c": [20.0, np.nan, 24.0, 30.0, 36.0, np.nan],
})
```

**Expected Output**
```text
  rack_id sensor_id  temp_c  temp_filled
0      R1        S1    20.0         20.0
1      R1        S2     NaN         22.0
2      R1        S3    24.0         24.0
3      R2        S4    30.0         30.0
4      R2        S5    36.0         36.0
5      R2        S6     NaN         33.0
```
Shape: `(6, 4)`

**Constraints**
- Use `groupby("rack_id")["temp_c"].transform("mean")` paired with `.fillna()`.
- No `inplace=True` and no `groupby().apply()`.

<details><summary>Hint</summary>
`sensors["temp_c"].fillna(sensors.groupby("rack_id")["temp_c"].transform("mean"))`.
</details>

---

## Problem 3 (Easy) — Keeping Active Clickstream Sessions

**Problem Statement**
Filter the clickstream DataFrame to keep **all rows belonging to sessions that have at least 3 events**, discarding shorter sessions entirely.

**Input**
```python
import pandas as pd

clicks = pd.DataFrame({
    "session_id": [
        "sess_1", "sess_1", "sess_1",
        "sess_2", "sess_2",
        "sess_3", "sess_3", "sess_3", "sess_3",
        "sess_4",
    ],
    "event": ["view", "click", "buy", "view", "exit", "view", "click", "cart", "buy", "view"],
})
```

**Expected Output**
Rows retained: `7` rows — only `sess_1` (3 rows) and `sess_3` (4 rows):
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
Shape: `(7, 2)`

**Constraints**
- Use `groupby("session_id").filter(...)` (and note in your head how you could also do it faster with `transform("size") >= 3` on huge data!).
- Preserve original row order.

<details><summary>Hint</summary>
`clicks.groupby("session_id").filter(lambda g: len(g) >= 3)`.
</details>

---

## Problem 4 (Medium) — Within-Model Latency Z-Scores (Zero-Variance Safe)

**Problem Statement**
Standardize `latency_ms` within each `model` group using sample standard deviation (`ddof=1`): `z = (x - group_mean) / group_std`. When a model has zero variance (`std == 0`, like `m3`), set `latency_z` to `0.0` instead of `NaN`. Round to 4 decimals.

**Input**
```python
import pandas as pd

evals = pd.DataFrame({
    "model": ["m1", "m1", "m1", "m2", "m2", "m2", "m3", "m3"],
    "latency_ms": [100.0, 200.0, 300.0, 50.0, 70.0, 90.0, 120.0, 120.0],
})
```

**Expected Output**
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
Shape: `(8, 3)`

**Constraints**
- Use vectorized `transform("mean")` and `transform("std")` — do **not** run a Python lambda inside `transform()`.
- Handle `std == 0` cleanly (no `inf` or `NaN`).

<details><summary>Hint</summary>
`sd = g.transform("std").replace(0, np.nan)`, then `((col - mu) / sd).fillna(0.0)`.
</details>

---

## Problem 5 (Medium) — Within-Plan Dense Rank & Gap to Leader

**Problem Statement**
For each SaaS account, add:
- `plan_rank`: dense rank of `mrr` **descending** within its `plan` (as integer; ties share rank, no skipped rank numbers)
- `gap_to_leader`: difference between the highest `mrr` in the account's `plan` and the account's own `mrr`

**Input**
```python
import pandas as pd

subs = pd.DataFrame({
    "account_id": ["A1", "A2", "A3", "A4", "A5", "A6", "A7"],
    "plan": ["pro", "pro", "pro", "pro", "ent", "ent", "ent"],
    "mrr": [300.0, 500.0, 300.0, 200.0, 1200.0, 1500.0, 1200.0],
})
```

**Expected Output**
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
Shape: `(7, 5)`

**Constraints**
- Use `groupby("plan")["mrr"].rank(method="dense", ascending=False).astype("int64")`.
- Use `groupby("plan")["mrr"].transform("max")` for `gap_to_leader`.

<details><summary>Hint</summary>
Notice `rank()` already behaves like a transform (preserves the input row count and index).
</details>

---

## Problem 6 (Medium) — Running Net Position & Peak Exposure per Symbol

**Problem Statement**
Given unsorted signed equity fills (`+` buy, `-` sell), sort chronologically by `["symbol", "ts"]` and compute per-symbol:
- `net_pos`: cumulative sum of `signed_qty`
- `peak_pos`: running maximum of `net_pos` within each symbol

**Input**
```python
import pandas as pd

trades = pd.DataFrame({
    "symbol": ["AAPL", "AAPL", "AAPL", "MSFT", "MSFT", "MSFT"],
    "ts": pd.to_datetime([
        "2026-03-01 09:31", "2026-03-01 09:30", "2026-03-01 09:32",
        "2026-03-01 09:30", "2026-03-01 09:31", "2026-03-01 09:32",
    ]),
    "signed_qty": [100, 50, -80, 40, -10, 60],
})
```

**Expected Output**
```text
  symbol                  ts  signed_qty  net_pos  peak_pos
0   AAPL 2026-03-01 09:30:00          50       50        50
1   AAPL 2026-03-01 09:31:00         100      150       150
2   AAPL 2026-03-01 09:32:00         -80       70       150
3   MSFT 2026-03-01 09:30:00          40       40        40
4   MSFT 2026-03-01 09:31:00         -10       30        40
5   MSFT 2026-03-01 09:32:00          60       90        90
```
Shape: `(6, 5)`

**Constraints**
- Sort before calling `cumsum()` and `cummax()` (otherwise running totals follow arrival order, not time!).
- Compute both using vectorized `groupby("symbol")[...].cumsum()` and `.cummax()`.

<details><summary>Hint</summary>
Chain `.sort_values(["symbol", "ts"], ignore_index=True)` first, then assign `net_pos`, then `peak_pos` from `net_pos`.
</details>

---

## Problem 7 (Medium) — Multi-Condition Group Filtering on A/B Experiments

**Problem Statement**
Keep only A/B experiments that pass **both** quality checks:
1. Both `"control"` and `"variant"` have at least `2` users each.
2. Overall experiment mean `revenue` is strictly greater than `50.0`.

Return the filtered rows preserving original columns.

**Input**
```python
import pandas as pd

ab = pd.DataFrame({
    "experiment": [
        "E1", "E1", "E1", "E1",
        "E2", "E2", "E2",
        "E3", "E3", "E3", "E3",
        "E4", "E4", "E4", "E4",
    ],
    "variant": [
        "control", "control", "variant", "variant",
        "control", "variant", "variant",
        "control", "control", "variant", "variant",
        "control", "control", "variant", "variant",
    ],
    "revenue": [
        60.0, 70.0, 80.0, 90.0,
        100.0, 120.0, 140.0,
        20.0, 30.0, 40.0, 50.0,
        45.0, 55.0, 60.0, 80.0,
    ],
})
```

**Expected Output**
Only `E1` (4 rows, mean `75.0`) and `E4` (4 rows, mean `60.0`) remain — **`8` rows total**.
- `E2` dropped: `"control"` has only 1 user.
- `E3` dropped: overall mean revenue is `35.0` (`<= 50.0`).

Shape: `(8, 3)`

**Constraints**
- Solve with `groupby("experiment").filter(...)`.
- Return value must be a `bool` for every group.

<details><summary>Hint</summary>
Inside `keep(g)`, compute `counts = g["variant"].value_counts()` and check `counts.get("control", 0) >= 2 and counts.get("variant", 0) >= 2 and g["revenue"].mean() > 50.0`.
</details>

---

## Problem 8 (Advanced) — Monthly Cohort Retention Table

**Problem Statement**
From user activity logs containing `user_id`, `cohort_month`, and `active_month` (`YYYY-MM` strings), build a retention summary with columns: `cohort_month`, `month_offset` (integer months since signup), `active_users` (distinct users), and `retention_pct` (`100 * active_users / cohort_size`, rounded to 2 decimals).

**Input**
```python
import pandas as pd

events = pd.DataFrame({
    "user_id": ["U1", "U1", "U1", "U2", "U2", "U3", "U4", "U4", "U5", "U5", "U6"],
    "cohort_month": [
        "2026-01", "2026-01", "2026-01",
        "2026-01", "2026-01",
        "2026-01",
        "2026-01", "2026-01",
        "2026-02", "2026-02",
        "2026-02",
    ],
    "active_month": [
        "2026-01", "2026-02", "2026-03",
        "2026-01", "2026-02",
        "2026-01",
        "2026-01", "2026-03",
        "2026-02", "2026-03",
        "2026-02",
    ],
})
```

**Expected Output**
```text
  cohort_month  month_offset  active_users  retention_pct
0      2026-01             0             4          100.0
1      2026-01             1             2           50.0
2      2026-01             2             2           50.0
3      2026-02             0             2          100.0
4      2026-02             1             1           50.0
```
Shape: `(5, 4)`

**Constraints**
- Compute `month_offset` with vectorized `.dt.year` / `.dt.month` arithmetic after `pd.to_datetime(..., format="%Y-%m")` (no Python row loops).
- Use `groupby("cohort_month")["active_users"].transform("max")` (or map from `month_offset == 0`) to broadcast cohort size cleanly.

<details><summary>Hint</summary>
`month_offset = (a_dt.dt.year - c_dt.dt.year) * 12 + (a_dt.dt.month - c_dt.dt.month)`. Then aggregate `active_users=("user_id", "nunique")` per `(cohort_month, month_offset)`.
</details>

---

## Problem 9 (Advanced) — Top-2 Largest Trades per Desk (`head()` vs `apply()`)

**Problem Statement**
Compute `notional = qty * price` and return the **top 2 largest trades by `notional` for each `desk`**, sorted by `desk` ascending and `notional` descending.

**Input**
```python
import pandas as pd

book = pd.DataFrame({
    "trade_id": ["T1", "T2", "T3", "T4", "T5", "T6"],
    "desk": ["eq", "eq", "eq", "fx", "fx", "fx"],
    "qty": [100, 200, 50, 1000, 5000, 3000],
    "price": [50.0, 40.0, 200.0, 1.2, 1.1, 1.0],
})
```

**Expected Output**
```text
  trade_id desk   qty  price  notional
0       T3   eq    50  200.0   10000.0
1       T2   eq   200   40.0    8000.0
2       T5   fx  5000    1.1    5500.0
3       T6   fx  3000    1.0    3000.0
```
Shape: `(4, 5)`

**Constraints**
- Solve using `sort_values()` + `groupby("desk").head(2)` — **do not** use `groupby().apply(lambda g: g.nlargest(2, ...))` (which is slower and requires `include_groups=False`).
- Preserve all original columns plus `notional`.

<details><summary>Hint</summary>
Sorting by `["desk", "notional"]` with `ascending=[True, False]` lets `.groupby("desk").head(2)` grab the top 2 rows in C speed without Python callbacks.
</details>

---

## Problem 10 (Advanced) — Multi-Column Per-Model Eval Summary with `include_groups=False`

**Problem Statement**
Sometimes a per-group summary genuinely needs multiple columns together (ratios across quantiles + weighted scores across subsets). Using `groupby("model").apply(fn, include_groups=False)`, compute for each model:
- `total_cost`: sum of `(tokens / 1000) * cost_per_1k` (rounded to 4 decimals)
- `p95_to_p50`: `latency_ms.quantile(0.95) / latency_ms.quantile(0.50)` (rounded to 4 decimals)
- `pass_avg_score`: weighted average of `quality_score` over **passed rows only** (`sum(passed * quality_score) / sum(passed)`, rounded to 4 decimals)

**Input**
```python
import pandas as pd

eval_detail = pd.DataFrame({
    "model": ["gpt-a", "gpt-a", "gpt-a", "gpt-a", "claude-b", "claude-b", "claude-b"],
    "tokens": [1000, 2000, 1000, 4000, 1000, 3000, 2000],
    "cost_per_1k": [0.010, 0.010, 0.010, 0.010, 0.008, 0.008, 0.008],
    "latency_ms": [200, 400, 600, 1000, 300, 300, 900],
    "passed": [1, 1, 0, 1, 1, 1, 0],
    "quality_score": [0.90, 0.80, 0.30, 0.95, 0.85, 0.95, 0.40],
})
```

**Expected Output**
```text
      model  total_cost  p95_to_p50  pass_avg_score
0  claude-b       0.048        2.80          0.9000
1     gpt-a       0.080        1.88          0.8833
```
Shape: `(2, 4)`

**Constraints**
- Must pass `include_groups=False` to `.apply()` (Pandas 2.2+ / 3.0 standard — no `DeprecationWarning`).
- Guard against `sum(passed) == 0` returning `np.nan` instead of raising `ZeroDivisionError`.

<details><summary>Hint</summary>
Write `def summarize_model(g: pd.DataFrame) -> pd.Series:` referencing only non-grouping columns, then call `.groupby("model").apply(summarize_model, include_groups=False).reset_index()`.
</details>

---

[Check Solutions](./solutions/day_17_solutions.md)
