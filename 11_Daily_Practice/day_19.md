# Day 19 — `apply()` vs `Series.map()` vs `DataFrame.map()` vs Vectorized Ops & `pipe()`

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Difficulty Mix:** 3 Easy · 4 Medium · 3 Advanced (10 problems)
> **Rule:** Attempt all problems without peeking at solutions. Pandas 2.x/3.0 standards apply: use `DataFrame.map()` (never removed `applymap()`), replace row-wise `apply(axis=1)` with vectorized NumPy/Pandas ops, and keep pipelines CoW-safe.

---

## Problem 1 (Easy) — Mapping SaaS Plan Codes with `Series.map()`

**Problem Statement**
Translate short plan codes (`"STR"`, `"PRO"`, `"ENT"`) into display names using `Series.map(dict)`, filling any unrecognized code (like `"LEG"`) with `"unknown"`.

**Input**
```python
import pandas as pd

subs = pd.DataFrame({
    "account_id": ["A1", "A2", "A3", "A4", "A5"],
    "plan_code": ["STR", "PRO", "ENT", "LEG", "PRO"],
})
plan_labels = {"STR": "Starter", "PRO": "Pro", "ENT": "Enterprise"}
```

**Expected Output**
```text
  account_id plan_code  plan_label
0         A1       STR     Starter
1         A2       PRO         Pro
2         A3       ENT  Enterprise
3         A4       LEG     unknown
4         A5       PRO         Pro
```
Shape: `(5, 3)`

**Constraints**
- Use `Series.map(plan_labels).fillna("unknown")` — do **not** use `apply(lambda x: ...)` or `replace()`.

<details><summary>Hint</summary>
`Series.map(dict)` performs a vectorized hash-table lookup and maps unknown keys to `NaN`, ready for `.fillna("unknown")`.
</details>

---

## Problem 2 (Easy) — Formatting a Sensor Matrix with `DataFrame.map()`

**Problem Statement**
Clamp all numeric values in `readings` to `[0.0, 10.0]` and format every cell as a fixed 2-decimal string (e.g. `"1.23"`, `"10.00"`). Replace the legacy `applymap()` pattern with Pandas 2.1+/3.0 **`DataFrame.map()`**.

**Input**
```python
import pandas as pd

readings = pd.DataFrame({
    "rack_a": [1.234, 0.5, 9.999],
    "rack_b": [5.678, 12.345, 0.0],
})
```

**Expected Output**
```text
  rack_a rack_b
0   1.23   5.68
1   0.50  10.00
2  10.00   0.00
```
Shape: `(3, 2)`

**Constraints**
- Use vectorized `.clip(0.0, 10.0)` followed by `.map(lambda x: f"{x:.2f}")`.
- Never use `DataFrame.applymap()` (deprecated in 2.1, removed in 3.0).

<details><summary>Hint</summary>
`readings.clip(0.0, 10.0).map(lambda x: f"{x:.2f}")` clamps in C speed and formats element-wise with `DataFrame.map()`.
</details>

---

## Problem 3 (Easy) — Vectorizing Retail Net Revenue (Replacing `apply(axis=1)`)

**Problem Statement**
Refactor this slow row-wise lambda into a pure vectorized expression and compute the total net revenue:
```python
# Legacy slow code to refactor:
# orders["net_rev"] = orders.apply(lambda r: r["price"] * r["qty"] * (1 - r["discount"]), axis=1)
```

**Input**
```python
import pandas as pd

orders = pd.DataFrame({
    "sku": ["SKU-1", "SKU-2", "SKU-3", "SKU-4"],
    "price": [100.0, 50.0, 200.0, 80.0],
    "qty": [2, 3, 1, 4],
    "discount": [0.10, 0.00, 0.25, 0.05],
})
```

**Expected Output**
- `net_rev` column: `[180.0, 150.0, 150.0, 304.0]`
- Total net revenue: `784.0`

**Constraints**
- Zero `apply()`, zero lambdas, zero Python loops.

<details><summary>Hint</summary>
Multiply the three Pandas `Series` directly inside `.assign(net_rev=...)`.
</details>

---

## Problem 4 (Medium) — Refactoring `if/elif/else` Clickstream Tiers to `np.select()`

**Problem Statement**
Classify each session's `duration_s` into engagement tiers without row-wise `apply()`:
- `>= 600` → `"power"`
- `>= 180` → `"active"`
- `>= 30` → `"casual"`
- otherwise → `"bounce"`

Also count how many sessions land in each tier.

**Input**
```python
import pandas as pd

sessions = pd.DataFrame({
    "session_id": [f"S{i}" for i in range(1, 9)],
    "duration_s": [12, 45, 240, 900, 180, 30, 599, 0],
})
```

**Expected Output**
- `tier`: `["bounce", "casual", "active", "power", "active", "casual", "active", "bounce"]`
- Tier counts: `active: 3`, `bounce: 2`, `casual: 2`, `power: 1`

**Constraints**
- Use `np.select(conditions, choices, default="bounce")`.
- Do **not** use `Series.apply()` or `DataFrame.apply(axis=1)`.

<details><summary>Hint</summary>
Order conditions from highest threshold (`>= 600`) to lowest (`>= 30`) because `np.select` picks the *first* matching condition.
</details>

---

## Problem 5 (Medium) — Vectorized LLM Latency Alerts with `np.where()`

**Problem Statement**
Compute three columns for each LLM call without `apply(axis=1)`:
- `is_slow`: boolean, `latency_ms > 500`
- `est_cost`: `(tok_in * 0.002 + tok_out * 0.008) / 1000` (rounded to 6 decimals)
- `status`: `"alert"` if `is_slow` **and** `est_cost > 0.005`, else `"ok"`

**Input**
```python
import pandas as pd

llm_calls = pd.DataFrame({
    "call_id": ["C1", "C2", "C3", "C4"],
    "tok_in": [500, 1200, 800, 2000],
    "tok_out": [200, 400, 100, 1000],
    "latency_ms": [320, 680, 500, 950],
})
```

**Expected Output**
```text
  call_id  tok_in  tok_out  latency_ms  is_slow  est_cost status
0      C1     500      200         320    False    0.0026     ok
1      C2    1200      400         680     True    0.0056  alert
2      C3     800      100         500    False    0.0024     ok
3      C4    2000     1000         950     True    0.0120  alert
```
Shape: `(4, 7)`

**Constraints**
- Use pure vectorized arithmetic and `np.where(cond, "alert", "ok")`.
- Use bitwise `&` (not Python `and`) with parentheses around comparisons.

<details><summary>Hint</summary>
Notice row `C3` has `latency_ms == 500`, so strictly `> 500` evaluates to `False`.
</details>

---

## Problem 6 (Medium) — Missing-Safe `Series.map(..., na_action="ignore")`

**Problem Statement**
Map A/B experiment codes (`"A"`, `"B"`) to readable labels (`"control"`, `"treatment"`) while keeping existing `None`/`NaN` untouched and letting unmapped code `"C"` become `NaN`.

**Input**
```python
import pandas as pd

ab_codes = pd.DataFrame({
    "user_id": ["U1", "U2", "U3", "U4", "U5", "U6"],
    "variant_code": ["A", "B", None, "A", None, "C"],
})
variant_map = {"A": "control", "B": "treatment"}
```

**Expected Output**
```text
  user_id variant_code variant_label
0      U1            A       control
1      U2            B     treatment
2      U3         None           NaN
3      U4            A       control
4      U5         None           NaN
5      U6            C           NaN
```
Count of non-null `variant_label`: `3`

**Constraints**
- Pass `na_action="ignore"` explicitly (essential practice whenever mapping functions like `str.lower` or dict lookups over nullable columns).

<details><summary>Hint</summary>
`ab_codes["variant_code"].map(variant_map, na_action="ignore")` skips missing entries safely before calling the mapping logic.
</details>

---

## Problem 7 (Medium) — Sanitizing Dirty Order-Book Strings with `DataFrame.map()`

**Problem Statement**
Clean an all-string order-book export frame using `DataFrame.map()`:
- Strip surrounding whitespace.
- Convert sentinel placeholders (`""`, `"-"`, `"N/A"`, case-insensitive) to `np.nan`.
- Uppercase all remaining valid strings.

**Input**
```python
import pandas as pd

raw_book = pd.DataFrame({
    "symbol": ["  AAPL ", "msft", ""],
    "note": ["N/A", " - ", "  OK "],
})
```

**Expected Output**
```text
  symbol note
0   AAPL  NaN
1   MSFT  NaN
2    NaN   OK
```
Total `NaN` cells: `3`

**Constraints**
- Must use `raw_book.map(sanitize_cell)` (Pandas 2.1+/3.0 replacement for removed `applymap()`).
- Guard with `isinstance(val, str)` so `sanitize_cell` stays safe even if non-string values appear later.

<details><summary>Hint</summary>
Strip and lowercase first to check membership in `{"", "-", "n/a"}`; if matched return `np.nan`, else return `cleaned.upper()`.
</details>

---

## Problem 8 (Advanced) — Vectorized SaaS Discount & Clamped Net ARR

**Problem Statement**
Refactor a complex nested row-wise pricing calculator into pure vectorized operations:
- `gross_arr = seats * price_per_seat * 12`
- `discount`:
  - if `billing == "annual"` and `seats >= 50` → `0.20`
  - if `billing == "annual"` and `seats >= 20` → `0.10`
  - if `billing == "annual"` and `seats < 20` → `0.05`
  - if `billing == "monthly"` → `0.00`
- `net_arr = (gross_arr * (1 - discount))`, **floored at `1000.0`** and **capped at `50000.0`**

**Input**
```python
import pandas as pd

contracts = pd.DataFrame({
    "account_id": ["A1", "A2", "A3", "A4", "A5"],
    "billing": ["annual", "annual", "annual", "monthly", "annual"],
    "seats": [10, 25, 60, 30, 5],
    "price_per_seat": [150.0, 200.0, 100.0, 100.0, 10.0],
})
```

**Expected Output**
```text
  account_id  billing  seats  price_per_seat  discount  gross_arr  net_arr
0         A1   annual     10           150.0      0.05    18000.0  17100.0
1         A2   annual     25           200.0      0.10    60000.0  50000.0
2         A3   annual     60           100.0      0.20    72000.0  50000.0
3         A4  monthly     30           100.0      0.00    36000.0  36000.0
4         A5   annual      5            10.0      0.05      600.0   1000.0
```
Shape: `(5, 7)`

**Constraints**
- Zero `apply()`, zero Python loops.
- Use `np.select` for `discount` and `.clip(lower=1000.0, upper=50000.0)` for `net_arr`.

<details><summary>Hint</summary>
Combine `(d["billing"] == "annual") & (d["seats"] >= 50)` first, then `>= 20`, then `d["billing"] == "annual"`, with `default=0.0`.
</details>

---

## Problem 9 (Advanced) — Reusable Sensor Preprocessing Chain with `.pipe()`

**Problem Statement**
Build three pure functions that each take a DataFrame and return a new DataFrame (never mutating the caller's input), then compose them with `.pipe()`:
1. `drop_faulty(df, valid_status="ok")`: keep rows where `status == valid_status`.
2. `impute_by_rack(df)`: fill missing `temp_c` using each `rack_id`'s mean `temp_c`.
3. `flag_outliers(df, z_thresh=1.0)`: add `temp_z` (within-rack sample z-score, ddof=1, zero-variance safe, rounded to 4 decimals) and boolean `is_outlier = abs(temp_z) > z_thresh`.

**Input**
```python
import numpy as np
import pandas as pd

telemetry = pd.DataFrame({
    "rack_id": ["R1", "R1", "R1", "R1", "R2", "R2", "R2"],
    "temp_c": [20.0, np.nan, 24.0, 999.0, 10.0, 14.0, 38.0],
    "status": ["ok", "ok", "ok", "fault", "ok", "ok", "ok"],
})
```

**Expected Output**
```text
  rack_id  temp_c status  temp_z  is_outlier
0      R1    20.0     ok -1.0000       False
1      R1    22.0     ok  0.0000       False
2      R1    24.0     ok  1.0000       False
3      R2    10.0     ok -0.7044       False
4      R2    14.0     ok -0.4402       False
5      R2    38.0     ok  1.1446        True
```
Shape: `(6, 5)`

**Constraints**
- Chain via `telemetry.pipe(drop_faulty, valid_status="ok").pipe(impute_by_rack).pipe(flag_outliers, z_thresh=1.0)`.
- CoW-safe: never mutate the input DataFrame in place.

<details><summary>Hint</summary>
Call `.reset_index(drop=True)` inside `drop_faulty` so downstream index alignment stays tidy, and use `df.assign(...)` inside each stage.
</details>

---

## Problem 10 (Advanced) — End-to-End `pipe()` LLM Eval Cleaning & Scoring Chain

**Problem Statement**
Build a clean, zero-loop `pipe()` pipeline over raw string LLM eval logs:
1. `strip_strings(df)`: apply `DataFrame.map()` to strip whitespace on all cells.
2. `cast_and_normalize(df)`: lowercase `model`, cast `tokens` to `int64` and `latency_ms` to `float64`.
3. `score_calls(df, price_map)`: map `model` → price per 1k tokens via `Series.map()`, compute `cost_usd = ((tokens / 1000.0) * rate).round(4)`, and classify `latency_bucket` with `np.select` (`>= 1000` → `"slow"`, `>= 500` → `"medium"`, else `"fast"`).
4. `summarize_models(df)`: group by `model` returning `calls`, `total_cost`, and `avg_latency_ms`.

**Input**
```python
import pandas as pd

raw_evals = pd.DataFrame({
    "model": ["  gpt-a ", "GPT-A", " claude-b", "claude-b "],
    "tokens": [" 1000 ", "2000", "1500", "500"],
    "latency_ms": ["300", "750", "1200", "450"],
})
price_per_1k = {"gpt-a": 0.005, "claude-b": 0.008}
```

**Expected Output**
`scored` rows:
- `("gpt-a", 1000, 300.0, 0.005, "fast")`
- `("gpt-a", 2000, 750.0, 0.010, "medium")`
- `("claude-b", 1500, 1200.0, 0.012, "slow")`
- `("claude-b", 500, 450.0, 0.004, "fast")`

`summary`:
```text
      model  calls  total_cost  avg_latency_ms
0  claude-b      2       0.016           825.0
1     gpt-a      2       0.015           525.0
```
Shape: `(2, 4)`

**Constraints**
- Combine `DataFrame.map()`, `Series.map()`, `np.select()`, `.pipe()`, and named `.agg()`.
- Zero loops, zero `apply(axis=1)`, zero deprecated methods.

<details><summary>Hint</summary>
Use `scored = raw_evals.pipe(strip_strings).pipe(cast_and_normalize).pipe(score_calls, price_map=price_per_1k)` so you can inspect `scored` and then pass `scored.pipe(summarize_models)`.
</details>

---

[Check Solutions](./solutions/day_19_solutions.md)
