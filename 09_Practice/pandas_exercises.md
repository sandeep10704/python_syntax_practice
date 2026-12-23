# Pandas Data Wrangling & Analytics Exercises

A realistic practice worksheet built around e-commerce orders, customer churn, and IoT sensor telemetry. Covers selection, missing-data hygiene, vectorized strings & datetimes, `groupby` vs `transform`, joins (`merge`, `concat`, `merge_asof`), reshaping, rolling lags, performance refactoring, and memory optimization.

> **How to use this worksheet**
> 1. Run the **Shared Fixture** below (`practice_pandas.py`).
> 2. Avoid chained indexing (`df[mask]["col"] = val`) and prefer `.loc`, `.assign`, and vectorized ops.
> 3. Expand `<details>` in **Solutions** to review idiomatic Pandas patterns and performance notes.
>
> **Version note:** Written for **Pandas 2.x–3.0** (Copy-on-Write safe; uses `DataFrame.map` instead of removed `applymap`, `agg` named aggregations, explicit `observed=True` on categorical `groupby`, and no `inplace=True` chaining).

---

## Shared Fixture

```python
import numpy as np
import pandas as pd

orders = pd.DataFrame({
    "order_id":   ["O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8", "O9"],
    "customer_id": ["C1", "C2", "C1", "C3", "C2", "C1", "C4", "C3", "C2"],
    "order_ts": pd.to_datetime([
        "2026-01-03 09:15", "2026-01-05 14:30", "2026-01-12 18:05",
        "2026-01-15 11:00", "2026-01-20 20:45", "2026-02-02 08:20",
        "2026-02-05 16:10", "2026-02-10 13:50", "2026-02-14 19:00",
    ]),
    "category": ["  Electronics ", "books", "ELECTRONICS", "Books", "home ", "electronics", "Home", "books", "tech "],
    "sku":      ["SKU-101-A", "SKU-204-B", "SKU-101-A", "SKU-205-B", "SKU-301-C", "SKU-102-A", "SKU-302-C", "SKU-204-B", "SKU-103-A"],
    "channel":  ["web", "app", "app", "web", "web", "store", "app", "web", "app"],
    "amount":   [250.0, 35.0, np.nan, 40.0, 120.0, 310.0, 85.0, 28.0, 490.0],
    "qty":      [1, 2, 1, 2, 1, 2, 1, 1, 1],
})

customers = pd.DataFrame({
    "customer_id": ["C1", "C2", "C3", "C4", "C5"],
    "region":      ["US-East", "EU-West", "US-West", "US-East", "APAC"],
    "email":       ["alice@Shop.COM ", "bob@mail.io", None, "dave@shop.com", "erin@mail.io"],
    "churned":     [0, 0, 1, 0, 1],
})

sensors = pd.DataFrame({
    "sensor_id": ["S1", "S1", "S1", "S2", "S2", "S2"],
    "ts": pd.to_datetime([
        "2026-02-01 10:00", "2026-02-01 10:05", "2026-02-01 10:12",
        "2026-02-01 10:01", "2026-02-01 10:06", "2026-02-01 10:11",
    ]),
    "temp_c": [21.0, 22.5, 25.0, 19.0, 20.0, 23.0],
})

firmware_updates = pd.DataFrame({
    "sensor_id": ["S1", "S1", "S2"],
    "ts": pd.to_datetime([
        "2026-02-01 09:50", "2026-02-01 10:08", "2026-02-01 10:00",
    ]),
    "fw_version": ["v1.0", "v1.1", "v2.0"],
})
```

---

## Easy

### Problem 1: Filtering with `query()`, `loc`, & `iloc`
- **Goal:** Select high-value web/app orders cleanly using both `df.query()` and `.loc[]`, and slice the last 3 rows and first 4 columns by position with `.iloc`.
- **Input:** `orders`, `min_amount = 80.0`.
- **Expected Output:**
  - `filtered`: rows where `channel in ["web", "app"]` and `amount >= min_amount`, keeping columns `["order_id", "customer_id", "amount"]` (rows `O1`, `O5`, `O7`, `O9`).
  - `tail_block`: shape `(3, 4)` via `.iloc[-3:, :4]`.
- **Hints:** Reference local Python variables inside `query()` with the `@` prefix (`amount >= @min_amount`).

### Problem 2: Missing-Value Audit & CoW-Safe Imputation
- **Goal:** Produce a missing-value summary table (`count`, `pct`) for `orders`, then create a cleaned copy where missing `amount` is imputed with the **median order amount of the same normalized category** (or overall median fallback).
- **Input:** `orders` (notice `O3` has `NaN` in `amount`).
- **Expected Output:**
  - Audit reports `amount`: `1` missing (`11.1%`).
  - Zero remaining `NaN`s in `orders_clean["amount"]`; `orders` itself remains **unmutated**.
  - `O3` gets `280.0` (median of `electronics` values `[250.0, 310.0]`).
- **Hints:** Normalize category strings first, then use `groupby(...)["amount"].transform("median")` inside `fillna()`.

### Problem 3: Vectorized String Cleaning (`.str`)
- **Goal:** Clean `orders["category"]`, extract numeric SKU code and tier letter from `orders["sku"]` using `.str.extract()`, and normalize `customers["email"]` domains.
- **Input:** `orders`, `customers`.
- **Expected Output:**
  - `category_clean`: stripped & lowercased (`"electronics"`, `"books"`, `"home"`, `"tech"`).
  - `sku_num`: `["101", "204", "101", "205", "301", "102", "302", "204", "103"]`; `sku_tier`: `["A", "B", ...]`.
  - `email_domain`: `["shop.com", "mail.io", NaN, "shop.com", "mail.io"]`.
- **Hints:** Use a named regex capture group `r"SKU-(?P<sku_num>\d+)-(?P<sku_tier>[A-Z])"` with `.str.extract()`.

### Problem 4: Datetime Feature Extraction (`.dt`) & Timezone Conversion
- **Goal:** Treat `orders["order_ts"]` as UTC, convert to `"America/New_York"`, and extract calendar features (`month`, `dow_name`, `hour`, `is_weekend`, and `order_date`).
- **Input:** `orders`.
- **Expected Output:**
  - New DataFrame with timezone-aware `order_ts_ny` (`US/Eastern` / `America/New_York`).
  - `is_weekend` is `True` for Saturday/Sunday orders (`O1`: `2026-01-03` is Saturday, `O9`: `2026-02-14` is Saturday).
- **Hints:** Use `.dt.tz_localize("UTC").dt.tz_convert("America/New_York")` and `.dt.dayofweek >= 5`.

---

## Medium

### Problem 5: `groupby().agg()` vs `groupby().transform()`
- **Goal:**
  1. Build a customer summary table using named aggregations (`.agg(...)`): `n_orders`, `total_spend`, `avg_order`, `last_order_ts`.
  2. Add two row-level columns directly onto the cleaned `orders` table using `.transform()`: `cust_total_spend` and `pct_of_cust_spend`.
- **Input:** Cleaned `orders` (from Problem 2).
- **Expected Output:**
  - Summary has 4 rows (`C1`..`C4`) with flat column names (no MultiIndex).
  - On the enriched orders frame, `pct_of_cust_spend` sums to `1.0` per customer.
- **Hints:** `.agg()` collapses rows (one per group); `.transform()` preserves the original index length so you can broadcast directly.

### Problem 6: Safe `merge()` (`validate=`, `indicator=`) & `concat()`
- **Goal:** Join cleaned `orders` to `customers` with explicit cardinality validation (`many_to_one`) and find customers who have **zero orders** using a left/outer merge with `indicator=True`. Also concatenate two monthly shards resetting the index cleanly.
- **Input:** Cleaned `orders`, `customers`.
- **Expected Output:**
  - `orders_enriched` has 9 rows (same as `orders`, guaranteed by `validate="many_to_one"`).
  - `inactive_customers`: `["C5"]`.
  - Concatenated shard frame has a clean `RangeIndex(0, 9)`.
- **Hints:** Pass `validate="many_to_one"` to catch accidental duplicate dimension keys loudly instead of silently multiplying rows.

### Problem 7: Wide ↔ Long Reshaping with `pivot_table()` & `melt()`
- **Goal:** Create a `category_clean × channel` revenue matrix with `pivot_table` (filling missing cells with `0.0` and adding row/col totals via `margins=True`), then unpivot the core matrix (without margins) back into long tidy format using `melt()`.
- **Input:** Cleaned `orders`.
- **Expected Output:**
  - Pivot table has columns `["app", "store", "web", "All"]` and no `NaN`s.
  - Melted DataFrame has columns `["category_clean", "channel", "revenue"]`.
- **Hints:** Drop `"All"` row/column before calling `.reset_index().melt(...)` to avoid double-counting totals.

### Problem 8: Grouped Lags, Deltas, & Rolling Averages
- **Goal:** On `sensors` sorted by `["sensor_id", "ts"]`, compute per-sensor:
  1. `prev_temp` (`.shift(1)`),
  2. `temp_delta` (`.diff()`),
  3. `minutes_since_prev`,
  4. 2-reading rolling mean `roll2_temp`.
- **Input:** `sensors`.
- **Expected Output:**
  - First reading of each sensor (`S1` at `10:00`, `S2` at `10:01`) has `NaN` for `prev_temp` and `temp_delta` (no cross-sensor bleed!).
  - For `S1` at `10:12`, `minutes_since_prev == 7.0` and `roll2_temp == 23.75`.
- **Hints:** Always sort before grouped shifts/rolling; convert timedelta via `.dt.total_seconds() / 60.0`.

---

## Advanced

### Problem 9: Point-in-Time Join with `pd.merge_asof()`
- **Goal:** Attach the **most recent firmware version active at the time of each sensor reading** (`firmware_updates.ts <= sensors.ts`, matching `sensor_id`).
- **Input:** `sensors`, `firmware_updates`.
- **Expected Output:**
  - `S1` readings at `10:00` and `10:05` get `"v1.0"`; `10:12` gets `"v1.1"`.
  - `S2` readings at `10:01`, `10:06`, `10:11` all get `"v2.0"`.
- **Hints:** `pd.merge_asof` requires both frames to be **globally sorted by the `on="ts"` key** (even when passing `by="sensor_id"`!) and defaults to `direction="backward"`.

### Problem 10: `DataFrame.map` vs Vectorized Operations (Refactor Slow `.apply`)
- **Goal:** Refactor a slow row-wise `.apply(axis=1)` shipping-fee calculation into a pure vectorized solution (`np.select` / `np.where`) and demonstrate `DataFrame.map` (Pandas 2.1+/3.0 replacement for `applymap`) for elementwise formatting of a numeric summary table.
- **Input:** Cleaned `orders` with rule:
  - `amount >= 250` → shipping `0.0`
  - `channel == "store"` → shipping `0.0`
  - `channel == "app"` → shipping `4.99`
  - else → shipping `9.99`
- **Expected Output:**
  - Vectorized `shipping` matches the slow `.apply(axis=1)` column exactly.
  - Formatted numeric table displays values like `"$250.00"` using `.map(lambda v: f"${v:,.2f}")`.
- **Hints:** `np.select(conditions, choices, default=9.99)` runs in C-speed contiguous NumPy arrays.

### Problem 11: Method-Chained RFM & Churn Risk Pipeline
- **Goal:** Build a single readable method chain (`.pipe()` / `.assign()` / `pd.qcut` / `pd.merge`) producing a customer RFM table relative to `ref_date = pd.Timestamp("2026-02-20")`:
  - `recency_days`: days since last order
  - `frequency`: number of orders
  - `monetary`: total spend
  - `m_tier`: monetary quantile label (`"Low"`, `"Mid"`, `"High"`)
  - Joined with `customers["churned"]`.
- **Input:** Cleaned `orders`, `customers`.
- **Expected Output:**
  - 4 rows (`C1`..`C4`) with columns `["customer_id", "recency_days", "frequency", "monetary", "m_tier", "churned"]`.
  - No intermediate global mutations; `ref_date` is passed cleanly via `.pipe()`.
- **Hints:** Use `pd.qcut(df["monetary"], q=3, labels=["Low", "Mid", "High"])` (or `rank(method="first")` if ties exist).

### Problem 12: Memory Optimization & Dtype Downcasting
- **Goal:** Write `optimize_memory(df: pd.DataFrame) -> tuple[pd.DataFrame, float]` that:
  1. Converts low-cardinality object/string columns (`nunique / len <= 0.5`) to `category`,
  2. Downcasts integers/floats (`pd.to_numeric(..., downcast=...)`),
  3. Reports percentage reduction using `memory_usage(deep=True).sum()`.
- **Input:** A synthetic 50,000-row DataFrame mimicking `orders` with repeated strings (`category`, `channel`, `region`), `int64` qty, and `float64` amount.
- **Expected Output:**
  - Substantial memory drop (typically **65%–85%+** reduction on string-heavy frames).
  - Exact values preserved (note: check float32 tolerance if downcasting floats to `float32`).
- **Hints:** Pass `deep=True` to `memory_usage()` so Python object string buffers are actually counted!

---

## Solutions

<details>
<summary>Click to expand Solution #1 (`query`, `loc`, & `iloc`)</summary>

```python
min_amount = 80.0
filtered = (
    orders
    .query("channel in ['web', 'app'] and amount >= @min_amount")
    .loc[:, ["order_id", "customer_id", "amount"]]
)
tail_block = orders.iloc[-3:, :4]

assert list(filtered["order_id"]) == ["O1", "O5", "O7", "O9"]
assert tail_block.shape == (3, 4)
```
**Complexity / Takeaway:** `query()` is concise for multi-condition filters on large frames (can use `numexpr` when installed); `.loc`/`.iloc` give explicit label vs position safety.
</details>

<details>
<summary>Click to expand Solution #2 (Missing-Value Audit & Safe Imputation)</summary>

```python
audit = pd.DataFrame({
    "missing_count": orders.isna().sum(),
    "missing_pct": (orders.isna().mean() * 100).round(1),
})
assert audit.loc["amount", "missing_count"] == 1

orders_clean = orders.assign(
    category_clean=lambda d: d["category"].str.strip().str.lower()
)
cat_medians = orders_clean.groupby("category_clean")["amount"].transform("median")
orders_clean = orders_clean.assign(
    amount=lambda d: d["amount"].fillna(cat_medians).fillna(d["amount"].median())
)

assert orders["amount"].isna().sum() == 1          # original untouched
assert orders_clean["amount"].isna().sum() == 0
assert orders_clean.loc[orders_clean["order_id"] == "O3", "amount"].item() == 280.0
```
**Complexity / Takeaway:** Using `.assign()` + `transform("median")` is 100% Copy-on-Write safe and avoids chained-assignment warnings in Pandas 2.x/3.0.
</details>

<details>
<summary>Click to expand Solution #3 (Vectorized `.str` Cleaning)</summary>

```python
sku_parts = orders["sku"].str.extract(r"SKU-(?P<sku_num>\d+)-(?P<sku_tier>[A-Z])")
customers_clean = customers.assign(
    email_domain=lambda d: d["email"].str.strip().str.lower().str.split("@").str[-1]
)

assert sku_parts["sku_num"].iloc[0] == "101"
assert sku_parts["sku_tier"].iloc[1] == "B"
assert customers_clean["email_domain"].iloc[0] == "shop.com"
assert pd.isna(customers_clean["email_domain"].iloc[2])
```
**Complexity / Takeaway:** `.str` methods propagate `NaN`/`<NA>` safely without raising `AttributeError`. Prefer `.str.extract()` over custom Python regex loops.
</details>

<details>
<summary>Click to expand Solution #4 (Datetime Features & Timezones)</summary>

```python
orders_dt = orders.assign(
    order_ts_ny=lambda d: d["order_ts"].dt.tz_localize("UTC").dt.tz_convert("America/New_York"),
    month=lambda d: d["order_ts_ny"].dt.month,
    dow_name=lambda d: d["order_ts_ny"].dt.day_name(),
    hour=lambda d: d["order_ts_ny"].dt.hour,
    is_weekend=lambda d: d["order_ts_ny"].dt.dayofweek >= 5,
    order_date=lambda d: d["order_ts_ny"].dt.normalize(),
)

assert str(orders_dt["order_ts_ny"].dt.tz) == "America/New_York"
assert bool(orders_dt.loc[orders_dt["order_id"] == "O1", "is_weekend"].item()) is True
assert bool(orders_dt.loc[orders_dt["order_id"] == "O9", "is_weekend"].item()) is True
```
**Complexity / Takeaway:** `tz_localize` attaches a timezone to naive timestamps; `tz_convert` shifts existing tz-aware timestamps. Always store UTC in production pipelines and convert only at reporting boundaries.
</details>

<details>
<summary>Click to expand Solution #5 (`groupby().agg()` vs `transform()`)</summary>

```python
cust_summary = (
    orders_clean
    .groupby("customer_id", as_index=False)
    .agg(
        n_orders=("order_id", "count"),
        total_spend=("amount", "sum"),
        avg_order=("amount", "mean"),
        last_order_ts=("order_ts", "max"),
    )
)

orders_with_share = orders_clean.assign(
    cust_total_spend=lambda d: d.groupby("customer_id")["amount"].transform("sum"),
    pct_of_cust_spend=lambda d: d["amount"] / d["cust_total_spend"],
)

assert len(cust_summary) == 4
assert np.allclose(
    orders_with_share.groupby("customer_id")["pct_of_cust_spend"].sum(), 1.0
)
```
**Complexity / Takeaway:** Mental model: `.agg()` = `N -> G` rows (summary table); `.transform()` = `N -> N` rows (broadcast group stat back to every original row).
</details>

<details>
<summary>Click to expand Solution #6 (`merge` Validation & `concat`)</summary>

```python
orders_enriched = orders_clean.merge(
    customers, on="customer_id", how="left", validate="many_to_one"
)
assert len(orders_enriched) == len(orders_clean)

check = customers[["customer_id"]].merge(
    orders_clean[["customer_id"]].drop_duplicates(),
    on="customer_id",
    how="left",
    indicator=True,
)
inactive_customers = check.loc[check["_merge"] == "left_only", "customer_id"].tolist()
assert inactive_customers == ["C5"]

jan = orders_clean.loc[orders_clean["order_ts"] < "2026-02-01"]
feb = orders_clean.loc[orders_clean["order_ts"] >= "2026-02-01"]
combined = pd.concat([jan, feb], ignore_index=True)
assert len(combined) == len(orders_clean)
assert combined.index.equals(pd.RangeIndex(len(orders_clean)))
```
**Complexity / Takeaway:** Always pass `validate="many_to_one"` / `"one_to_one"` on production joins—it catches duplicate dimension keys immediately instead of silently exploding row counts.
</details>

<details>
<summary>Click to expand Solution #7 (`pivot_table` & `melt`)</summary>

```python
piv_margins = orders_clean.pivot_table(
    index="category_clean",
    columns="channel",
    values="amount",
    aggfunc="sum",
    fill_value=0.0,
    margins=True,
)
assert "All" in piv_margins.columns and piv_margins.isna().sum().sum() == 0

piv_core = piv_margins.drop(index="All", columns="All")
long_df = piv_core.reset_index().melt(
    id_vars="category_clean", var_name="channel", value_name="revenue"
)
assert list(long_df.columns) == ["category_clean", "channel", "revenue"]
assert np.isclose(long_df["revenue"].sum(), orders_clean["amount"].sum())
```
**Complexity / Takeaway:** Wide tables (`pivot_table`) are great for human inspection and matrix ops; tidy long tables (`melt`) are ideal for plotting, `groupby`, and ML pipelines.
</details>

<details>
<summary>Click to expand Solution #8 (Grouped Lags, Deltas & Rolling)</summary>

```python
s = sensors.sort_values(["sensor_id", "ts"]).copy()
g = s.groupby("sensor_id")
s["prev_temp"] = g["temp_c"].shift(1)
s["temp_delta"] = g["temp_c"].diff()
s["minutes_since_prev"] = g["ts"].diff().dt.total_seconds() / 60.0
s["roll2_temp"] = g["temp_c"].transform(lambda x: x.rolling(2, min_periods=1).mean())

row_s1_last = s.loc[(s["sensor_id"] == "S1") & (s["ts"] == "2026-02-01 10:12")]
assert np.isclose(row_s1_last["minutes_since_prev"].item(), 7.0)
assert np.isclose(row_s1_last["roll2_temp"].item(), 23.75)
assert s.groupby("sensor_id")["prev_temp"].first().isna().all()
```
**Complexity / Takeaway:** Sorting explicitly before `.shift()` / `.diff()` / `.rolling()` prevents subtle ordering bugs when rows arrive out of chronological order.
</details>

<details>
<summary>Click to expand Solution #9 (`merge_asof` Point-in-Time Join)</summary>

```python
left = sensors.sort_values("ts")
right = firmware_updates.sort_values("ts")
asof = pd.merge_asof(
    left, right, on="ts", by="sensor_id", direction="backward"
)

s1_fw = asof.loc[asof["sensor_id"] == "S1", "fw_version"].tolist()
s2_fw = asof.loc[asof["sensor_id"] == "S2", "fw_version"].tolist()
assert s1_fw == ["v1.0", "v1.0", "v1.1"]
assert s2_fw == ["v2.0", "v2.0", "v2.0"]
```
**Complexity / Takeaway:** `O(n log n)` sort + linear merge sweep. Ideal for avoiding future data leakage when joining event/feature tables in ML and finance.
</details>

<details>
<summary>Click to expand Solution #10 (`DataFrame.map` vs Vectorized `np.select`)</summary>

```python
# Slow baseline: row-wise apply
def calc_ship(row: pd.Series) -> float:
    if row["amount"] >= 250 or row["channel"] == "store":
        return 0.0
    return 4.99 if row["channel"] == "app" else 9.99

ship_slow = orders_clean.apply(calc_ship, axis=1)

# Fast vectorized replacement
conds = [
    (orders_clean["amount"] >= 250) | (orders_clean["channel"] == "store"),
    orders_clean["channel"] == "app",
]
ship_fast = np.select(conds, [0.0, 4.99], default=9.99)
assert np.allclose(ship_slow.to_numpy(), ship_fast)

# Display formatting with DataFrame.map (Pandas 2.1+/3.0)
summary_nums = orders_clean[["amount"]].assign(shipping=ship_fast)
formatted = summary_nums.map(lambda v: f"${v:,.2f}")
assert formatted.iloc[0, 0] == "$250.00"
```
**Complexity / Takeaway:** Replacing `.apply(axis=1)` with `np.select` commonly delivers **50×–200× speedups** on large tables. Reserve `DataFrame.map` strictly for small presentation/formatting tables.
</details>

<details>
<summary>Click to expand Solution #11 (Method-Chained RFM Pipeline)</summary>

```python
def compute_rfm(df: pd.DataFrame, ref_date: pd.Timestamp) -> pd.DataFrame:
    return (
        df.groupby("customer_id", as_index=False)
        .agg(
            last_ts=("order_ts", "max"),
            frequency=("order_id", "count"),
            monetary=("amount", "sum"),
        )
        .assign(
            recency_days=lambda d: (ref_date - d["last_ts"]).dt.days,
            m_tier=lambda d: pd.qcut(
                d["monetary"], q=3, labels=["Low", "Mid", "High"]
            ),
        )
        .drop(columns=["last_ts"])
    )

rfm = (
    orders_clean
    .pipe(compute_rfm, ref_date=pd.Timestamp("2026-02-20"))
    .merge(customers[["customer_id", "churned"]], on="customer_id", how="left", validate="one_to_one")
    .loc[:, ["customer_id", "recency_days", "frequency", "monetary", "m_tier", "churned"]]
)

assert len(rfm) == 4
assert set(rfm.columns) == {
    "customer_id", "recency_days", "frequency", "monetary", "m_tier", "churned"
}
```
**Complexity / Takeaway:** `.pipe()` + `.assign()` turns multi-step transformations into linear, self-documenting pipelines with zero accidental state mutation.
</details>

<details>
<summary>Click to expand Solution #12 (Memory Optimization)</summary>

```python
def optimize_memory(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    before = df.memory_usage(deep=True).sum()
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            if len(s) > 0 and s.nunique(dropna=True) / len(s) <= 0.5:
                out[col] = s.astype("category")
        elif pd.api.types.is_integer_dtype(s):
            out[col] = pd.to_numeric(s, downcast="integer")
        elif pd.api.types.is_float_dtype(s):
            out[col] = pd.to_numeric(s, downcast="float")
    after = out.memory_usage(deep=True).sum()
    pct_saved = 100.0 * (before - after) / before if before else 0.0
    return out, pct_saved

rng = np.random.default_rng(0)
n = 50_000
big = pd.DataFrame({
    "category": rng.choice(["electronics", "books", "home", "tech"], size=n),
    "channel": rng.choice(["web", "app", "store"], size=n),
    "region": rng.choice(["US-East", "US-West", "EU-West", "APAC"], size=n),
    "qty": rng.integers(1, 5, size=n, dtype=np.int64),
    "amount": rng.uniform(10.0, 500.0, size=n),
})
big_opt, saved = optimize_memory(big)
assert saved > 65.0
assert str(big_opt["category"].dtype) == "category"
assert big_opt["qty"].dtype == np.int8
```
**Complexity / Takeaway:** Low-cardinality strings stored as `category` shrink from ~55–65 bytes/value to 1 byte/value (plus tiny dictionary). Watch out for float32 precision loss in financial totals before downcasting floats blindly.
</details>

---

## Self-Assessment Checklist

- [ ] Can write CoW-safe transformations using `.loc`, `.assign()`, and `.pipe()`.
- [ ] Can distinguish `.agg()` (collapse rows) vs `.transform()` (preserve index length).
- [ ] Can prevent row-explosion bugs with `merge(..., validate=...)` and future leakage with `merge_asof`.
- [ ] Can refactor row-wise `.apply(axis=1)` into `np.where` / `np.select` and measure memory with `deep=True`.

---

## Related Notes

- [Indexing & Filtering](../03_Pandas/indexing_and_filtering.md) & [loc & iloc](../03_Pandas/loc_iloc.md) — `query()`, label/position selection
- [Missing Values](../03_Pandas/missing_values.md) & [String & Datetime Operations](../03_Pandas/string_and_datetime_operations.md) — imputation, `.str`, `.dt`
- [GroupBy & Aggregation](../03_Pandas/groupby_and_aggregation.md) & [Pivot Tables](../03_Pandas/pivot_tables.md) — `agg` vs `transform`, `melt`
- [Merge, Join & Concat](../03_Pandas/merge_join_concat.md) — `validate=`, `indicator=`, `merge_asof`
- [Apply, Map & Lambda](../03_Pandas/apply_map_lambda.md) & [Performance Optimization](../03_Pandas/performance_optimization.md) — vectorization & memory downcasting
- [Pandas One-Page Cheatsheet](../10_Quick_Revision/pandas_one_page_cheatsheet.md) — quick syntax lookup
