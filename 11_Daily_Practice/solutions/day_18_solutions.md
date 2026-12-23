# Day 18 Solutions — `merge()`, `join()`, `concat()` & `merge_asof()`

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`

---

## Solution 1 — `inner` vs `left` Plan Lookup

```python
inner_df = accounts.merge(plans, on="plan", how="inner", validate="many_to_one")
left_df = accounts.merge(plans, on="plan", how="left", validate="many_to_one")
```

**Output**
- `inner_df`: shape `(2, 3)` (`A1`, `A2` — `A3` silently dropped)
- `left_df`: shape `(3, 3)` (`A1`, `A2`, `A3` with `monthly_price=NaN` for `A3`)

**Why this beats the alternative:** Passing `validate="many_to_one"` turns silent lookup-table duplication into an immediate, loud error instead of corrupting revenue sums.

---

## Solution 2 — Left Anti-Join for Unstocked Retail SKUs

```python
result = (
    catalog.merge(warehouse, on="sku", how="left", indicator=True)
    .loc[lambda d: d["_merge"] == "left_only", ["sku", "name"]]
)
```

**Output**
```text
  sku   name
1  S2   Dock
3  S4  Stand
```

**Why this beats the alternative:** The `indicator=True` anti-join generalizes cleanly to **multi-column keys**, unlike `~catalog["sku"].isin(warehouse["sku"])` which only handles single columns and trips on `NaN`.

---

## Solution 3 — Vertical `concat()` of Mismatched Sensor Shards

```python
combined = pd.concat([shard1, shard2], ignore_index=True)
n_rows = len(combined)                      # 5
humidity_nulls = int(combined["humidity_pct"].isna().sum())  # 2
mean_temp = round(float(combined["temp_c"].mean()), 2)       # 21.1
```

**Output**
- `n_rows`: `5`
- `humidity_nulls`: `2`
- `mean_temp`: `21.1`

**Why this beats the alternative:** Calling `pd.concat([shard1, shard2])` allocates the output block **once** instead of repeated quadratic copies (`O(n²)`) from appending inside a loop or using the removed `DataFrame.append()`.

---

## Solution 4 — Full Outer Reconciliation of Web & Mobile Conversions

```python
merged = web_conv.merge(
    mobile_conv,
    on="user_id",
    how="outer",
    indicator=True,
    validate="one_to_one",
)
audit = merged["_merge"].value_counts()
```

**Output**
- `both`: `2` (`U2`, `U3`)
- `left_only`: `1` (`U1`)
- `right_only`: `2` (`U4`, `U5`)
- Total rows: `5`

**Why this beats the alternative:** `how="outer"` + `indicator=True` lets you spot mismatches in *both* directions in one pass, avoiding two separate anti-joins plus an inner join.

---

## Solution 5 — Catching & Fixing a Silent Cartesian Blowup

```python
naive_rows = len(trades.merge(ref_table, on="symbol", how="left"))  # 5

try:
    trades.merge(ref_table, on="symbol", how="left", validate="many_to_one")
except pd.errors.MergeError as exc:
    print("Caught fan-out:", exc)

ref_clean = (
    ref_table.sort_values(["symbol", "version"])
    .drop_duplicates(subset=["symbol"], keep="last")
)
result = trades.merge(ref_clean, on="symbol", how="left", validate="many_to_one")
```

**Output**
- `naive_rows`: `5` (silent duplication!)
- `result`: shape `(3, 5)` — every `AAPL` trade cleanly mapped to `version="v2"`.

**Why this beats the alternative:** Without `validate="many_to_one"`, a single duplicate key in a dimension table silently doubles every downstream metric without raising an exception.

---

## Solution 6 — Index-Based `DataFrame.join()` with Overlapping Columns

```python
result = (
    click_stats.set_index("user_id")
    .join(users.set_index("user_id"), how="left", lsuffix="_click", rsuffix="_user")
)
```

**Output**
```text
         clicks status_click region status_user
user_id                                        
U1           12           ok     US      active
U2            5      pending     EU       trial
U4            2           ok    NaN         NaN
```

**Why this beats the alternative:** When tables already share a meaningful index, `.join()` is concise and supports joining a list of multiple DataFrames simultaneously (`df.join([d1, d2])`).

---

## Solution 7 — Cross-Join Eligibility Grid for Retail Promos

```python
grid = stores.merge(promos, how="cross")
active = (
    grid.loc[(grid["promo_scope"] == "all") | (grid["promo_scope"] == grid["store_tier"])]
    .reset_index(drop=True)
)
```

**Output**
- `len(grid)`: `9`
- `active` (`6` rows): `(NYC, SAVE10)`, `(NYC, WELCOME5)`, `(LA, SAVE10)`, `(LA, WELCOME5)`, `(AUS, WELCOME5)`, `(AUS, VIP20)`.

**Why this beats the alternative:** `how="cross"` is explicit and removes the legacy dummy `key=1` column clutter and cleanup step.

---

## Solution 8 — Point-in-Time Trade-to-Quote Join with `merge_asof()`

```python
result = pd.merge_asof(
    trades.sort_values("ts"),
    quotes.sort_values("ts"),
    on="ts",
    by="symbol",
    direction="backward",
    tolerance=pd.Timedelta("2min"),
)
```

**Output**
```text
  symbol                  ts  qty    bid
0   AAPL 2026-04-01 09:30:30  100  180.0
1   MSFT 2026-04-01 09:31:15   80  410.0
2   AAPL 2026-04-01 09:33:00  200    NaN
3   MSFT 2026-04-01 09:34:00   40  412.0
4   AAPL 2026-04-01 09:35:10   50  181.5
```

**Why this beats the alternative:** Exact `merge()` misses almost every trade because quote timestamps don't match trade timestamps to the second. `merge_asof(..., direction="backward")` prevents future look-ahead leakage, while `tolerance` rejects stale quotes.

---

## Solution 9 — Nearest-Timestamp Sensor Calibration Join

```python
result = (
    pd.merge_asof(
        readings.sort_values("ts"),
        calibrations.sort_values("ts"),
        on="ts",
        by="sensor_id",
        direction="nearest",
        tolerance=pd.Timedelta("90s"),
    )
    .assign(
        calibrated_val=lambda d: d["raw_val"] + d["offset"],
        has_calibration=lambda d: d["offset"].notna(),
    )
)
```

**Output**
```text
  sensor_id                  ts  raw_val  offset  calibrated_val  has_calibration
0        S1 2026-04-01 10:00:00     20.0     0.5            20.5             True
1        S2 2026-04-01 10:01:00     30.0     0.2            30.2             True
2        S1 2026-04-01 10:02:10     22.0     0.5            22.5             True
3        S2 2026-04-01 10:04:00     32.0     NaN             NaN            False
4        S1 2026-04-01 10:05:00     25.0     NaN             NaN            False
```

**Why this beats the alternative:** Doing a cross join per sensor + computing `abs(ts_x - ts_y)` + filtering min blows up quadratically (`O(N × M)`). `merge_asof` performs an `O(N + M)` sorted merge scan.

---

## Solution 10 — Multi-Batch LLM Eval Reconciliation Pipeline

```python
all_evals = (
    pd.concat([batch_a, batch_b], keys=["batch_a", "batch_b"])
    .reset_index(level=0, names="batch")
    .reset_index(drop=True)
)
prompts_clean = prompts.drop_duplicates(subset=["prompt_id"], keep="first")

reconciled = all_evals.merge(
    prompts_clean,
    on="prompt_id",
    how="outer",
    indicator=True,
    validate="many_to_one",
)

audit = reconciled["_merge"].value_counts()
orphan_evals = reconciled.loc[reconciled["_merge"] == "left_only", "prompt_id"].tolist()
missing_prompts = reconciled.loc[reconciled["_merge"] == "right_only", "prompt_id"].tolist()
```

**Output**
- `len(all_evals)`: `5`
- `len(prompts_clean)`: `4`
- `len(reconciled)`: `6`
- `audit`: `both=4`, `left_only=1`, `right_only=1`
- `orphan_evals`: `["P4"]`
- `missing_prompts`: `["P5"]`

**Why this beats the alternative:** `keys=` captures data provenance during ingestion, `drop_duplicates()` + `validate="many_to_one"` prevents fan-out, and `indicator=True` surfaces both orphan evals and uncovered prompts in one reproducible audit step.
