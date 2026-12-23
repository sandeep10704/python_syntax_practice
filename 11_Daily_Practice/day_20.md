# Day 20 — `.str` Accessor, `.dt` Time-Series (`resample`, `rolling`, `shift`, `diff`), `pivot_table()`, `melt()` & `explode()`

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Difficulty Mix:** 3 Easy · 4 Medium · 3 Advanced (10 problems)
> **Rule:** Attempt all problems without peeking at solutions. Pandas 2.x/3.0 standards apply: use modern frequency aliases (`"h"`, `"min"`, `"ME"`, `"QE"`, `"YE"` — never deprecated `"H"`, `"T"`, `"M"`, `"Q"`, `"Y"`), keep lag/rolling features leakage-free, and stay CoW-safe.

---

## Problem 1 (Easy) — Normalizing & Parsing Retail SKU Strings with `.str`

**Problem Statement**
Clean messy SKU strings by stripping whitespace and uppercasing, then extract the numeric ID (`sku_num`) and tier suffix (`tier`) using a single regex capture group via `.str.extract()`.

**Input**
```python
import pandas as pd

skus = pd.DataFrame({
    "raw_sku": ["  sku-1042-pro ", "SKU-209-std", " sku-3310-max", "SKU-088-PRO  "],
})
```

**Expected Output**
```text
         raw_sku     clean_sku sku_num tier
0  sku-1042-pro   SKU-1042-PRO    1042  PRO
1   SKU-209-std    SKU-209-STD     209  STD
2  sku-3310-max   SKU-3310-MAX    3310  MAX
3  SKU-088-PRO     SKU-088-PRO     088  PRO
```
Shape: `(4, 4)`

**Constraints**
- Use vectorized `.str.strip().str.upper()` and `.str.extract(r"SKU-(\d+)-([A-Z]+)")`.
- Zero Python loops or `re.search` inside `apply()`.

<details><summary>Hint</summary>
`.str.extract()` with two capture groups returns a 2-column DataFrame that you can assign directly to `["sku_num", "tier"]`.
</details>

---

## Problem 2 (Easy) — Extracting Clickstream Calendar Features with `.dt`

**Problem Statement**
Parse `ts` strings with `pd.to_datetime()` and extract:
- `hour` (0–23)
- `dayofweek` (Monday=`0` .. Sunday=`6`)
- `is_weekend` (`True` when Saturday/Sunday, i.e., `dayofweek >= 5`)
- `year_month` (`YYYY-MM` string via `.dt.strftime("%Y-%m")`)

**Input**
```python
import pandas as pd

clicks = pd.DataFrame({
    "event_id": ["E1", "E2", "E3", "E4"],
    "ts": [
        "2026-05-01 08:15",
        "2026-05-02 14:30",
        "2026-05-03 21:05",
        "2026-05-04 09:00",
    ],
})
```

**Expected Output**
```text
  event_id                  ts  hour  dayofweek  is_weekend year_month
0       E1 2026-05-01 08:15:00     8          4       False    2026-05
1       E2 2026-05-02 14:30:00    14          5        True    2026-05
2       E3 2026-05-03 21:05:00    21          6        True    2026-05
3       E4 2026-05-04 09:00:00     9          0       False    2026-05
```
Shape: `(4, 6)`

**Constraints**
- Use the vectorized `.dt` accessor only (no `apply(lambda d: d.weekday())`).

<details><summary>Hint</summary>
Assign `ts = pd.to_datetime(clicks["ts"])` first, then pull `.dt.hour`, `.dt.dayofweek`, and `.dt.strftime("%Y-%m")`.
</details>

---

## Problem 3 (Easy) — Counting LLM Eval Tags with `explode()`

**Problem Statement**
Each LLM eval log row stores a Python list of `tags`. Flatten the list column with `explode()` and return tag frequencies sorted descending.

**Input**
```python
import pandas as pd

eval_logs = pd.DataFrame({
    "eval_id": ["E1", "E2", "E3", "E4"],
    "tags": [
        ["rag", "latency"],
        ["safety", "rag"],
        ["rag", "hallucination", "safety"],
        ["latency"],
    ],
})
```

**Expected Output**
```text
tags
rag              3
latency          2
safety           2
hallucination    1
Name: count, dtype: int64
```

**Constraints**
- Use `eval_logs["tags"].explode().value_counts()`.
- No nested Python `for` loops or `Counter`.

<details><summary>Hint</summary>
Calling `.explode()` on the `Series` directly avoids duplicating other columns when you only need counts.
</details>

---

## Problem 4 (Medium) — Hourly Sensor Resampling (Modern `"1h"` Alias)

**Problem Statement**
Resample irregular sensor telemetry to **1-hour buckets** computing mean `temp_c` and summed `alerts`. Keep empty gap hours visible (`12:00` has `temp_c=NaN`, `alerts=0`).

**Input**
```python
import pandas as pd

sensors = pd.DataFrame({
    "ts": pd.to_datetime([
        "2026-05-10 10:05",
        "2026-05-10 10:25",
        "2026-05-10 10:50",
        "2026-05-10 11:10",
        "2026-05-10 11:40",
        "2026-05-10 13:05",
    ]),
    "temp_c": [20.0, 22.0, 24.0, 26.0, 30.0, 28.0],
    "alerts": [0, 1, 0, 2, 1, 0],
})
```

**Expected Output**
```text
                     temp_c  alerts
ts                                 
2026-05-10 10:00:00    22.0       1
2026-05-10 11:00:00    28.0       3
2026-05-10 12:00:00     NaN       0
2026-05-10 13:00:00    28.0       0
```
Shape: `(4, 2)`

**Constraints**
- Use the modern Pandas 2.2+/3.0 alias **`"1h"`** (lowercase `h`, never deprecated `"1H"`).
- Use `set_index("ts").resample("1h").agg({"temp_c": "mean", "alerts": "sum"})`.

<details><summary>Hint</summary>
Notice `sum` returns `0` for the empty `12:00` bucket while `mean` returns `NaN` — both are usually exact analytics semantics.
</details>

---

## Problem 5 (Medium) — Leakage-Free Lag, Diff & Shifted Rolling Mean

**Problem Statement**
For daily closing prices across two symbols, sort by `["symbol", "date"]` and compute **strictly leakage-free** per-symbol features (using only *past* days, never the current day's `close`):
- `prev_close`: `shift(1)` within each symbol
- `day_diff`: `diff(1)` within each symbol
- `roll3_prev_mean`: mean of the **prior up to 3 days** (`shift(1).rolling(3, min_periods=2).mean()`, rounded to 2 decimals)

**Input**
```python
import pandas as pd

prices = pd.DataFrame({
    "symbol": ["AAPL"] * 5 + ["MSFT"] * 3,
    "date": pd.to_datetime([
        "2026-05-01", "2026-05-02", "2026-05-03", "2026-05-04", "2026-05-05",
        "2026-05-01", "2026-05-02", "2026-05-03",
    ]),
    "close": [100.0, 102.0, 106.0, 104.0, 110.0, 200.0, 210.0, 205.0],
})
```

**Expected Output**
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
Shape: `(8, 6)`

**Constraints**
- Shift **inside** each symbol group (`groupby("symbol")["close"].transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())`) so values never leak across symbols or from the current row.

<details><summary>Hint</summary>
If you forget to `shift(1)` before `.rolling()`, your ML model sees the target day's close inside its feature — instant target leakage!
</details>

---

## Problem 6 (Medium) — A/B Revenue Matrix via `pivot_table()` with Margins

**Problem Statement**
Build a `channel` × `variant` revenue summary table summing `revenue`, filling missing combinations with `0.0`, and adding row & column totals named `"Total"`.

**Input**
```python
import pandas as pd

ab_rev = pd.DataFrame({
    "channel": ["web", "web", "web", "app", "app", "app", "email"],
    "variant": ["control", "control", "variant", "control", "variant", "variant", "control"],
    "revenue": [100.0, 50.0, 200.0, 80.0, 120.0, 130.0, 40.0],
})
```

**Expected Output**
```text
variant  control  variant  Total
channel                         
app         80.0    250.0  330.0
email       40.0      0.0   40.0
web        150.0    200.0  350.0
Total      270.0    450.0  720.0
```
Shape: `(4, 3)`

**Constraints**
- Use `pd.pivot_table(..., aggfunc="sum", fill_value=0.0, margins=True, margins_name="Total")`.

<details><summary>Hint</summary>
`email` has zero `"variant"` rows; `fill_value=0.0` prevents `NaN` in the matrix.
</details>

---

## Problem 7 (Medium) — Wide-to-Long SaaS MRR Reshaping with `melt()`

**Problem Statement**
Convert quarterly MRR columns (`mrr_q1` .. `mrr_q4`) into tidy long format with columns `account_id`, `quarter_col`, `mrr`, and integer `quarter` (`1`–`4`) extracted from `quarter_col`. Compute total `mrr` across all rows.

**Input**
```python
import pandas as pd

wide_mrr = pd.DataFrame({
    "account_id": ["A1", "A2"],
    "mrr_q1": [100, 200],
    "mrr_q2": [120, 210],
    "mrr_q3": [120, 240],
    "mrr_q4": [150, 260],
})
```

**Expected Output**
- Long shape: `(8, 4)` sorted by `["account_id", "quarter"]`
- First 4 rows (`A1`): `(A1, mrr_q1, 100, 1)`, `(A1, mrr_q2, 120, 2)`, `(A1, mrr_q3, 120, 3)`, `(A1, mrr_q4, 150, 4)`
- Total MRR sum: `1400`

**Constraints**
- Use `.melt(id_vars="account_id", var_name="quarter_col", value_name="mrr")`.
- Extract integer `quarter` using `.str.extract(r"(\d+)").astype("int64")` (no Python loop).

<details><summary>Hint</summary>
`.str.extract(r"(\d+)")` returns a single-column DataFrame; use `expand=False` (or index `[0]`) inside `.assign()`.
</details>

---

## Problem 8 (Advanced) — Multi-Metric `pivot_table()` with MultiIndex Flattening

**Problem Statement**
Pivot retail sales with `index="region"`, `columns="channel"`, `values=["revenue", "units"]`, and `aggfunc="sum"`. Then:
1. Flatten the MultiIndex columns to `f"{metric}_{channel}"` (e.g., `revenue_app`, `revenue_web`, `units_app`, `units_web`).
2. Reset index so `region` is a column.
3. Add `web_rev_share_pct = 100 * revenue_web / (revenue_web + revenue_app)` rounded to 2 decimals.

**Input**
```python
import pandas as pd

sales = pd.DataFrame({
    "region": ["East", "East", "East", "West", "West", "West"],
    "channel": ["web", "web", "app", "web", "app", "app"],
    "revenue": [100.0, 200.0, 150.0, 300.0, 100.0, 120.0],
    "units": [2, 4, 3, 5, 1, 2],
})
```

**Expected Output**
```text
  region  revenue_app  revenue_web  units_app  units_web  web_rev_share_pct
0   East        150.0        300.0          3          6              66.67
1   West        220.0        300.0          3          5              57.69
```
Shape: `(2, 6)`

**Constraints**
- Flatten columns *before* calling `.reset_index()`.
- Pass `fill_value=0` so empty channel cells stay numeric.

<details><summary>Hint</summary>
`piv.columns = [f"{metric}_{channel}" for metric, channel in piv.columns]`.
</details>

---

## Problem 9 (Advanced) — Quarterly (`"QE"`) & Year-End (`"YE"`) Order-Book Resampling

**Problem Statement**
Using **modern Pandas 2.2+/3.0 frequency aliases**, resample daily order-book notional volume to:
1. `quarterly`: sum per quarter-end (`"QE"`), plus `qoq_pct_change` (`pct_change() * 100`, rounded to 2 decimals).
2. `yearly`: sum per year-end (`"YE"`).

**Input**
```python
import pandas as pd

daily_vol = pd.DataFrame({
    "date": pd.to_datetime([
        "2025-11-15", "2025-12-20",
        "2026-01-10", "2026-02-14",
        "2026-04-05", "2026-05-20",
    ]),
    "notional": [100.0, 150.0, 120.0, 180.0, 200.0, 160.0],
})
```

**Expected Output**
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

**Constraints**
- Must use `"QE"` and `"YE"` (never deprecated `"Q"` or `"Y"`).
- Compute `qoq_pct_change` with `.pct_change().mul(100.0).round(2)`.

<details><summary>Hint</summary>
In Pandas 2.2+, `"M"`, `"Q"`, `"Y"`, `"H"`, and `"T"` were deprecated in favor of `"ME"`, `"QE"`, `"YE"`, `"h"`, and `"min"`.
</details>

---

## Problem 10 (Advanced) — Delimited Tags `explode()` + `crosstab()` & Per-User Event Gaps

**Problem Statement**
From clickstream rows with semicolon-delimited `tags` strings:
1. Build `tag_matrix`: a `user_id` × `tag` count matrix by chaining `.str.split(";")` → `.explode()` → `.str.strip()` → `pd.crosstab()`.
2. Build `events_with_gap`: sort original rows by `["user_id", "ts"]` and compute `mins_since_prev` — minutes elapsed since that user's previous event using `groupby("user_id")["ts"].diff().dt.total_seconds() / 60.0`.

**Input**
```python
import pandas as pd

events = pd.DataFrame({
    "user_id": ["U1", "U1", "U1", "U2", "U2"],
    "ts": pd.to_datetime([
        "2026-05-12 10:00",
        "2026-05-12 10:15",
        "2026-05-12 11:00",
        "2026-05-12 09:00",
        "2026-05-12 09:30",
    ]),
    "tags": [
        "search; filter",
        "filter; buy",
        "support",
        "search; search",
        "filter",
    ],
})
```

**Expected Output**
`tag_matrix`:
```text
tag      buy  filter  search  support
user_id                              
U1         1       2       1        1
U2         0       1       2        0
```
`events_with_gap` (`mins_since_prev`):
- `U1 10:00` → `NaN`
- `U1 10:15` → `15.0`
- `U1 11:00` → `45.0`
- `U2 09:00` → `NaN`
- `U2 09:30` → `30.0`

**Constraints**
- Zero Python loops; use vectorized `.str.split(";")`, `.explode()`, `.str.strip()`, `pd.crosstab()`, and `.dt.total_seconds()`.

<details><summary>Hint</summary>
Notice `groupby("user_id")["ts"].diff()` returns a `Timedelta` Series directly, avoiding an explicit `shift(1)` subtraction.
</details>

---

[Check Solutions](./solutions/day_20_solutions.md)
