# Day 18 — `merge()`, `join()`, `concat()` & `merge_asof()`

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Difficulty Mix:** 3 Easy · 4 Medium · 3 Advanced (10 problems)
> **Rule:** Attempt all problems without peeking at solutions. Pandas 2.x/3.0 standards apply (always consider `validate=` to catch unexpected Cartesian blowups and sort keys before `merge_asof()`).

---

## Problem 1 (Easy) — `inner` vs `left` Plan Lookup

**Problem Statement**
Join `accounts` with `plans` on `"plan"` to attach `monthly_price`. Produce both `inner_df` and `left_df`, and report their row counts (notice `"legacy"` is missing from `plans`).

**Input**
```python
import pandas as pd

accounts = pd.DataFrame({
    "account_id": ["A1", "A2", "A3"],
    "plan": ["starter", "pro", "legacy"],
})

plans = pd.DataFrame({
    "plan": ["starter", "pro", "enterprise"],
    "monthly_price": [49.0, 199.0, 999.0],
})
```

**Expected Output**
- `inner_df` shape: `(2, 3)` — contains `A1`, `A2` (`A3` dropped).
- `left_df` shape: `(3, 3)` — contains `A1`, `A2`, `A3` with `monthly_price=NaN` for `A3`.

**Constraints**
- Use `validate="many_to_one"` on both merges to guarantee `plans["plan"]` is unique.

<details><summary>Hint</summary>
Pass `on="plan"`, `how="inner"` / `how="left"`, and `validate="many_to_one"`.
</details>

---

## Problem 2 (Easy) — Left Anti-Join for Unstocked Retail SKUs

**Problem Statement**
Find all SKUs present in `catalog` that have **no** record in `warehouse`, returning only the `catalog` columns (`sku`, `name`).

**Input**
```python
import pandas as pd

catalog = pd.DataFrame({
    "sku": ["S1", "S2", "S3", "S4", "S5"],
    "name": ["Cable", "Dock", "Mouse", "Stand", "Hub"],
})

warehouse = pd.DataFrame({
    "sku": ["S1", "S3", "S5"],
    "qty_on_hand": [40, 15, 22],
})
```

**Expected Output**
```text
  sku   name
1  S2   Dock
3  S4  Stand
```
Shape: `(2, 2)`

**Constraints**
- Implement using `merge(..., how="left", indicator=True)` and filter `_merge == "left_only"`.
- Drop the `_merge` and `qty_on_hand` columns from the final output.

<details><summary>Hint</summary>
Keep `catalog.columns` after filtering `merged["_merge"] == "left_only"`.
</details>

---

## Problem 3 (Easy) — Vertical `concat()` of Mismatched Sensor Shards

**Problem Statement**
Stack two sensor telemetry shards vertically into a single DataFrame with a clean `RangeIndex`, even though `shard1` lacks the optional `humidity_pct` column. Compute the resulting row count, number of `NaN`s in `humidity_pct`, and overall mean `temp_c`.

**Input**
```python
import pandas as pd

shard1 = pd.DataFrame({
    "sensor_id": ["S1", "S2"],
    "temp_c": [21.0, 22.0],
})

shard2 = pd.DataFrame({
    "sensor_id": ["S3", "S4", "S5"],
    "temp_c": [19.5, 20.0, 23.0],
    "humidity_pct": [45.0, 50.0, 40.0],
})
```

**Expected Output**
- Row count: `5`
- `humidity_pct` nulls: `2` (for `S1`, `S2`)
- Mean `temp_c`: `21.1`

**Constraints**
- Use `pd.concat([shard1, shard2], ignore_index=True)` (never deprecated `DataFrame.append()`).

<details><summary>Hint</summary>
`pd.concat` aligns columns by name and fills absent columns with `NaN` automatically.
</details>

---

## Problem 4 (Medium) — Full Outer Reconciliation of Web & Mobile Conversions

**Problem Statement**
Perform a full outer join between `web_conv` and `mobile_conv` on `"user_id"` with `validate="one_to_one"` and `indicator=True`. Report the counts of `"both"`, `"left_only"`, and `"right_only"`, plus total distinct users.

**Input**
```python
import pandas as pd

web_conv = pd.DataFrame({
    "user_id": ["U1", "U2", "U3"],
    "web_rev": [100.0, 50.0, 0.0],
})

mobile_conv = pd.DataFrame({
    "user_id": ["U2", "U3", "U4", "U5"],
    "mob_rev": [75.0, 25.0, 120.0, 40.0],
})
```

**Expected Output**
- `both`: `2` (`U2`, `U3`)
- `left_only`: `1` (`U1`)
- `right_only`: `2` (`U4`, `U5`)
- Total merged rows: `5`

**Constraints**
- Must pass `how="outer"`, `indicator=True`, and `validate="one_to_one"`.
- Summarize with `merged["_merge"].value_counts()`.

<details><summary>Hint</summary>
`value_counts()` on `_merge` gives a quick reconciliation audit table right after an outer join.
</details>

---

## Problem 5 (Medium) — Catching & Fixing a Silent Cartesian Blowup

**Problem Statement**
`ref_table` accidentally contains two rows for `"AAPL"` (`version` `"v1"` and `"v2"`). A naive `trades.merge(ref_table, on="symbol", how="left")` silently inflates `3` trades into `5` rows!
1. Show that `validate="many_to_one"` raises `pd.errors.MergeError` on the dirty reference table.
2. Deduplicate `ref_table` keeping the **latest** `version` per `symbol` (`v2` over `v1`), then perform the validated `many_to_one` merge producing exactly `3` rows.

**Input**
```python
import pandas as pd

trades = pd.DataFrame({
    "trade_id": ["T1", "T2", "T3"],
    "symbol": ["AAPL", "AAPL", "MSFT"],
    "qty": [10, 20, 5],
})

ref_table = pd.DataFrame({
    "symbol": ["AAPL", "AAPL", "MSFT"],
    "sector": ["Tech", "Tech", "Tech"],
    "version": ["v1", "v2", "v1"],
})
```

**Expected Output**
- Naive merge row count: `5` (silent fan-out bug!)
- Validated merge on deduplicated `ref_clean` shape: `(3, 5)` with `AAPL` mapped to `"v2"`.

**Constraints**
- Catch `pd.errors.MergeError` in a `try/except` to prove detection works.
- Use `sort_values(["symbol", "version"]).drop_duplicates(subset=["symbol"], keep="last")` before merging with `validate="many_to_one"`.

<details><summary>Hint</summary>
Always assert expected row counts or use `validate=` whenever enriching fact tables from dimension tables.
</details>

---

## Problem 6 (Medium) — Index-Based `DataFrame.join()` with Overlapping Columns

**Problem Statement**
Set `"user_id"` as the index on both `click_stats` and `users`, then left-join `users` onto `click_stats` using `.join()`, disambiguating the overlapping `"status"` column with suffixes `"_click"` and `"_user"`.

**Input**
```python
import pandas as pd

click_stats = pd.DataFrame({
    "user_id": ["U1", "U2", "U4"],
    "clicks": [12, 5, 2],
    "status": ["ok", "pending", "ok"],
})

users = pd.DataFrame({
    "user_id": ["U1", "U2", "U3"],
    "region": ["US", "EU", "APAC"],
    "status": ["active", "trial", "active"],
})
```

**Expected Output**
```text
         clicks status_click region status_user
user_id                                        
U1           12           ok     US      active
U2            5      pending     EU       trial
U4            2           ok    NaN         NaN
```
Shape: `(3, 4)` (index name: `"user_id"`)

**Constraints**
- Must use `DataFrame.join(..., how="left", lsuffix="_click", rsuffix="_user")` after `set_index("user_id")`.

<details><summary>Hint</summary>
Unlike `merge()`, `DataFrame.join()` defaults to joining on the index and requires `lsuffix`/`rsuffix` when non-key column names collide.
</details>

---

## Problem 7 (Medium) — Cross-Join Eligibility Grid for Retail Promos

**Problem Statement**
Generate the full Cartesian grid of `(store, promo_code)` pairs using `how="cross"`, then filter to active combinations where `promo_scope == "all"` OR `promo_scope == store_tier`.

**Input**
```python
import pandas as pd

stores = pd.DataFrame({
    "store": ["NYC", "LA", "AUS"],
    "store_tier": ["tier1", "tier1", "tier2"],
})

promos = pd.DataFrame({
    "promo_code": ["SAVE10", "WELCOME5", "VIP20"],
    "promo_scope": ["tier1", "all", "tier2"],
})
```

**Expected Output**
- Full grid rows: `9` (`3 × 3`)
- Active eligible pairs (`6` rows):
  - `("NYC", "SAVE10")`, `("NYC", "WELCOME5")`
  - `("LA", "SAVE10")`, `("LA", "WELCOME5")`
  - `("AUS", "WELCOME5")`, `("AUS", "VIP20")`

Shape of filtered grid: `(6, 4)`

**Constraints**
- Use `stores.merge(promos, how="cross")` (no dummy `key=1` column hack!).
- Filter with a vectorized boolean mask.

<details><summary>Hint</summary>
`grid.loc[(grid["promo_scope"] == "all") | (grid["promo_scope"] == grid["store_tier"])]`.
</details>

---

## Problem 8 (Advanced) — Point-in-Time Trade-to-Quote Join with `merge_asof()`

**Problem Statement**
Match each stock trade to the **most recent prior quote** (`direction="backward"`) for the same `symbol`, rejecting quotes older than **`2 minutes`** (`tolerance=pd.Timedelta("2min")`).

**Input**
```python
import pandas as pd

trades = pd.DataFrame({
    "symbol": ["AAPL", "AAPL", "AAPL", "MSFT", "MSFT"],
    "ts": pd.to_datetime([
        "2026-04-01 09:30:30", "2026-04-01 09:33:00", "2026-04-01 09:35:10",
        "2026-04-01 09:31:15", "2026-04-01 09:34:00",
    ]),
    "qty": [100, 200, 50, 80, 40],
})

quotes = pd.DataFrame({
    "symbol": ["AAPL", "AAPL", "MSFT", "MSFT"],
    "ts": pd.to_datetime([
        "2026-04-01 09:30:00", "2026-04-01 09:34:00",
        "2026-04-01 09:30:00", "2026-04-01 09:33:30",
    ]),
    "bid": [180.00, 181.50, 410.00, 412.00],
})
```

**Expected Output**
Matched `bid` prices (sorted by `ts`):
- `AAPL 09:30:30` → `180.0` (30s old)
- `MSFT 09:31:15` → `410.0` (75s old)
- `AAPL 09:33:00` → `NaN` (180s old > 2min tolerance!)
- `MSFT 09:34:00` → `412.0` (30s old)
- `AAPL 09:35:10` → `181.5` (70s old)

Shape: `(5, 4)`

**Constraints**
- Both DataFrames **must be sorted ascending on `"ts"`** before calling `pd.merge_asof()`.
- Pass `by="symbol"`, `on="ts"`, `direction="backward"`, and `tolerance=pd.Timedelta("2min")`.

<details><summary>Hint</summary>
`merge_asof` raises `ValueError: left keys must be sorted` if `"ts"` is not globally sorted ascending, even when using `by="symbol"`.
</details>

---

## Problem 9 (Advanced) — Nearest-Timestamp Sensor Calibration Join

**Problem Statement**
Attach each sensor reading to the **nearest calibration event** (past or future) within **`90 seconds`** for the same `sensor_id`. Compute `calibrated_val = raw_val + offset` and a boolean `has_calibration` flag.

**Input**
```python
import pandas as pd

readings = pd.DataFrame({
    "sensor_id": ["S1", "S1", "S1", "S2", "S2"],
    "ts": pd.to_datetime([
        "2026-04-01 10:00:00", "2026-04-01 10:02:10", "2026-04-01 10:05:00",
        "2026-04-01 10:01:00", "2026-04-01 10:04:00",
    ]),
    "raw_val": [20.0, 22.0, 25.0, 30.0, 32.0],
})

calibrations = pd.DataFrame({
    "sensor_id": ["S1", "S1", "S2"],
    "ts": pd.to_datetime([
        "2026-04-01 10:01:00", "2026-04-01 10:08:00", "2026-04-01 10:00:15",
    ]),
    "offset": [0.5, -1.0, 0.2],
})
```

**Expected Output**
- `S1 10:00:00` → `offset=0.5`, `calibrated_val=20.5`, `has_calibration=True`
- `S2 10:01:00` → `offset=0.2`, `calibrated_val=30.2`, `has_calibration=True`
- `S1 10:02:10` → `offset=0.5`, `calibrated_val=22.5`, `has_calibration=True` (70s away)
- `S2 10:04:00` → `offset=NaN`, `calibrated_val=NaN`, `has_calibration=False` (225s > 90s)
- `S1 10:05:00` → `offset=NaN`, `calibrated_val=NaN`, `has_calibration=False` (180s > 90s)

Shape: `(5, 6)`

**Constraints**
- Sort both DataFrames ascending on `"ts"`.
- Use `pd.merge_asof(..., on="ts", by="sensor_id", direction="nearest", tolerance=pd.Timedelta("90s"))`.

<details><summary>Hint</summary>
Notice `S1 10:00:00` matched a *future* calibration at `10:01:00` because `direction="nearest"` searches both directions within tolerance.
</details>

---

## Problem 10 (Advanced) — Multi-Batch LLM Eval Reconciliation Pipeline

**Problem Statement**
Combine two eval batches (`batch_a` and `batch_b`) using `pd.concat(..., keys=["batch_a", "batch_b"])` so the source batch is preserved as a `"batch"` column. Deduplicate `prompts` (notice `"P2"` is duplicated), then run a validated **outer** reconciliation merge (`validate="many_to_one"`, `indicator=True`) between `all_evals` and `prompts_clean`. Report:
- Total concatenated eval rows
- Deduplicated prompt rows
- Counts of `both`, `left_only` (orphan evals), and `right_only` (un-evaluated prompts)
- Which `prompt_id` values are orphan evals vs missing evaluations

**Input**
```python
import pandas as pd

batch_a = pd.DataFrame({
    "prompt_id": ["P1", "P2"],
    "model": ["gpt-a", "gpt-a"],
    "score": [0.90, 0.70],
})

batch_b = pd.DataFrame({
    "prompt_id": ["P2", "P3", "P4"],
    "model": ["claude-b", "claude-b", "claude-b"],
    "score": [0.80, 0.60, 0.95],
})

prompts = pd.DataFrame({
    "prompt_id": ["P1", "P2", "P2", "P3", "P5"],
    "task": ["summarize", "code", "code", "qa", "qa"],
})
```

**Expected Output**
- Concatenated eval rows: `5`
- Deduplicated prompt rows: `4`
- Outer merged rows: `6`
- `_merge` counts: `both=4` (rows `P1`, `P2`×2, `P3`), `left_only=1` (`P4`), `right_only=1` (`P5`)
- Orphan eval IDs: `["P4"]`
- Un-evaluated prompt IDs: `["P5"]`

**Constraints**
- Use `pd.concat(..., keys=[...]).reset_index(level=0, names="batch").reset_index(drop=True)`.
- Deduplicate `prompts` with `.drop_duplicates(subset=["prompt_id"])` before passing `validate="many_to_one"`.

<details><summary>Hint</summary>
Because `P2` appears in both batches, `all_evals` is **many** on `"prompt_id"` while `prompts_clean` is **one**, so `validate="many_to_one"` passes only after deduplicating `prompts`.
</details>

---

[Check Solutions](./solutions/day_18_solutions.md)
