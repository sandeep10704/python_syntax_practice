# Day 14 — Adding, Updating, Deleting & Type Conversion

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Theme:** E-Commerce Orders & Marketplace Catalog
> **Difficulty Split:** 3 Easy · 4 Medium · 3 Advanced
> **Navigation:** [← Day 13](./day_13.md) · [Day 15 →](./day_15.md)

**Rules for all problems today:**
- Idiomatic **Pandas 2.2+ / 3.0** (Copy-on-Write safe, zero chained assignment, no `inplace=True` chaining).
- Vectorized transformations (`assign`, `np.where`, `np.select`, `pd.cut`, `pd.qcut`, `.str`, `pd.to_numeric`) — no `df.apply(axis=1)` row loops!

---

## Problem 1 (Easy) — Chained Derived Columns via `.assign()`

**Problem Statement**
Using a **single `.assign()` call** (leveraging `lambda d: ...` so new columns reference earlier newly created columns in the same call), compute:
- `gross_revenue = qty * unit_price`
- `discount_amt = gross_revenue * disc_rate`
- `net_revenue = gross_revenue - discount_amt`
- `net_per_unit = net_revenue / qty`

Verify the original `orders` DataFrame still has only its 4 original columns.

**Input**
```python
import pandas as pd

orders = pd.DataFrame({
    "order_id": ["O1", "O2", "O3", "O4"],
    "qty": [2, 5, 1, 4],
    "unit_price": [50.0, 20.0, 120.0, 25.0],
    "disc_rate": [0.10, 0.20, 0.0, 0.15],
})
```

**Expected Output**
```text
Original cols: ['order_id', 'qty', 'unit_price', 'disc_rate']
  order_id  qty  unit_price  disc_rate  gross_revenue  discount_amt  net_revenue  net_per_unit
0       O1    2        50.0       0.10          100.0          10.0         90.0          45.0
1       O2    5        20.0       0.20          100.0          20.0         80.0          16.0
2       O3    1       120.0       0.00          120.0           0.0        120.0         120.0
3       O4    4        25.0       0.15          100.0          15.0         85.0          21.25
```

**Constraints**
- All 4 new columns must be created inside a single `.assign(...)` call.
- Do not mutate `orders`.

<details><summary>Hint</summary>

Python 3.7+ preserves keyword argument order in `.assign()`. Later lambdas receive the intermediate DataFrame containing earlier columns added in the same call!

</details>

---

## Problem 2 (Easy) — Binary & Multi-Tier Classification (`np.where` / `np.select`)

**Problem Statement**
Add two vectorized business columns to a new DataFrame:
- `shipping`: `"free"` if `net_total >= 50.0`, else `"paid"` (via `np.where`).
- `size_tier`: `"bulk"` if `qty >= 10`, `"standard"` if `qty >= 3`, else `"small"` (via `np.select` with explicit string `default`).

**Input**
```python
import numpy as np
import pandas as pd

cart = pd.DataFrame({
    "order_id": ["C1", "C2", "C3", "C4", "C5"],
    "qty": [1, 3, 12, 2, 10],
    "net_total": [25.0, 50.0, 180.0, 75.0, 49.0],
})
```

**Expected Output**
```text
  order_id  qty  net_total shipping size_tier
0       C1    1       25.0     paid     small
1       C2    3       50.0     free  standard
2       C3   12      180.0     free      bulk
3       C4    2       75.0     free     small
4       C5   10       49.0     paid      bulk
```

**Constraints**
- Use `np.where` and `np.select` inside `.assign()` — no `apply`/`lambda` per row.
- Pass `default="small"` explicitly to `np.select` (NumPy 2.0 rejects incompatible numeric default `0` with string choices!).

<details><summary>Hint</summary>

Order `np.select` conditions from most restrictive (`qty >= 10`) to least (`qty >= 3`); the first matching condition wins.

</details>

---

## Problem 3 (Easy) — Dropping Rows/Columns & Reordering with `.pop()` / `.insert()`

**Problem Statement**
On the orders table indexed by `order_id`:
1. Drop columns `["internal_hash", "debug_note"]` and rows `["O3", "O99"]` using `.drop(..., errors="ignore")` (so missing `"O99"` does not raise!).
2. Move `"net_total"` to column position `1` (right after `"customer"`) using `.pop()` and `.insert()`.

**Input**
```python
import pandas as pd

orders = pd.DataFrame(
    {
        "customer": ["alice", "bob", "cara", "dave"],
        "qty": [2, 1, 3, 4],
        "internal_hash": ["h1", "h2", "h3", "h4"],
        "debug_note": ["ok", "ok", "cancelled", "ok"],
        "net_total": [100.0, 40.0, 90.0, 200.0],
    },
    index=pd.Index(["O1", "O2", "O3", "O4"], name="order_id"),
)
```

**Expected Output**
```text
Final columns: ['customer', 'net_total', 'qty']
         customer  net_total  qty
order_id                         
O1          alice      100.0    2
O2            bob       40.0    1
O4           dave      200.0    4
```

**Constraints**
- Use `.drop(columns=..., index=..., errors="ignore")`.
- Use `.pop("net_total")` followed by `.insert(1, "net_total", ...)` on the dropped result (not on original `orders`).

<details><summary>Hint</summary>

`.drop()` returns a brand-new DataFrame, so calling `.pop()` and `.insert()` on that new DataFrame leaves `orders` completely intact.

</details>

---

## Problem 4 (Medium) — Fixed Bins (`pd.cut`) & Equal-Count Quartiles (`pd.qcut`)

**Problem Statement**
1. Bin item `price` into fixed retail tiers using `pd.cut`:
   - `(0, 25]` → `"budget"`
   - `(25, 100]` → `"mid"`
   - `(100, 250]` → `"premium"`
   - `(250, inf]` → `"luxury"`
   (Set `include_lowest=True` so a `$0.0` promo item falls into `"budget"`, not `NaN`!)
2. Split 8 distinct seller `gmv` values into 4 equal-count quartiles `["Q1", "Q2", "Q3", "Q4"]` using `pd.qcut`.

**Input**
```python
import numpy as np
import pandas as pd

catalog = pd.DataFrame({
    "item": ["cable", "mug", "lamp", "chair", "sofa", "free_sample"],
    "price": [15.0, 25.0, 79.0, 250.0, 650.0, 0.0],
})

sellers = pd.DataFrame({
    "seller_id": ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"],
    "gmv": [950, 120, 1850, 410, 250, 1200, 580, 720],
})
```

**Expected Output**
```text
Price bands:
          item  price price_band
0        cable   15.0     budget
1          mug   25.0     budget
2         lamp   79.0        mid
3        chair  250.0    premium
4         sofa  650.0     luxury
5  free_sample    0.0     budget
Quartile counts:
Q1    2
Q2    2
Q3    2
Q4    2
Sellers sorted by gmv:
  seller_id   gmv quartile
1        S2   120       Q1
4        S5   250       Q1
3        S4   410       Q2
6        S7   580       Q2
7        S8   720       Q3
0        S1   950       Q3
5        S6  1200       Q4
2        S3  1850       Q4
```

**Constraints**
- Use `pd.cut(..., right=True, include_lowest=True)` and `pd.qcut(..., q=4, labels=["Q1", "Q2", "Q3", "Q4"])`.

<details><summary>Hint</summary>

With `include_lowest=True`, Pandas slightly extends the leftmost bin edge so `0.0` is included inside `[0, 25]`. For quartile counts, call `value_counts().sort_index()` so `Q1..Q4` appear in ordinal order.

</details>

---

## Problem 5 (Medium) — Parsing Messy Currency Strings with `pd.to_numeric`

**Problem Statement**
Marketplace CSV feeds frequently mix currency symbols, commas, whitespace, and text sentinels inside price columns. Clean `raw_price` into a `float64` column `price_usd` (unparseable values become `NaN`), and report:
1. Number of valid parsed prices and failed coercions.
2. Mean and sum of valid `price_usd` values (rounded to 2 decimals).

**Input**
```python
import pandas as pd

feed = pd.DataFrame({
    "sku": ["K1", "K2", "K3", "K4", "K5", "K6"],
    "raw_price": ["$1,240.50", "N/A", " 89.00 ", "free", "", "$45.25"],
})
```

**Expected Output**
```text
price_usd dtype: float64
Valid: 3 | Failed (coerced to NaN): 3
Sum: 1374.75 | Mean: 458.25
  sku  raw_price  price_usd
0  K1  $1,240.50    1240.50
1  K2        N/A        NaN
2  K3     89.00       89.00
3  K4       free        NaN
4  K5                   NaN
5  K6     $45.25      45.25
```

**Constraints**
- Strip `"$"`, `","`, and whitespace vectorized with `.str.replace(..., regex=True).str.strip()`.
- Parse with `pd.to_numeric(..., errors="coerce")` (no `try/except float()` loops!).

<details><summary>Hint</summary>

`cleaned = feed["raw_price"].str.replace(r"[$,]", "", regex=True).str.strip()` followed by `pd.to_numeric(cleaned, errors="coerce")` turns `""`, `"N/A"`, and `"free"` cleanly into `NaN`.

</details>

---

## Problem 6 (Medium) — Webhook Deduplication & Dropped-Row Audit

**Problem Statement**
Payment webhooks sometimes retry and deliver duplicate `(order_id, event_type)` events. Sort events chronologically by `received_at`, then:
1. Capture the **exact dropped duplicate rows** (keeping the latest event per `(order_id, event_type)`) into `dropped_audit`.
2. Deduplicate into `clean_events` keeping `"last"`.

Print both tables' `event_id` lists and counts.

**Input**
```python
import pandas as pd

webhooks = pd.DataFrame({
    "event_id": ["E1", "E2", "E3", "E4", "E5", "E6"],
    "order_id": ["O1", "O1", "O2", "O1", "O2", "O3"],
    "event_type": ["paid", "paid", "shipped", "refunded", "shipped", "paid"],
    "received_at": pd.to_datetime([
        "2026-04-01 10:00",
        "2026-04-01 10:05",
        "2026-04-01 10:12",
        "2026-04-01 10:15",
        "2026-04-01 10:09",  # older than E3!
        "2026-04-01 10:20",
    ]),
})
```

**Expected Output**
```text
Kept (4): ['E2', 'E3', 'E4', 'E6']
Dropped duplicates (2): ['E1', 'E5']
```

**Constraints**
- Sort chronologically (`sort_values("received_at")`) **before** calling `.duplicated()` / `.drop_duplicates()`.
- Notice `E5` arrived with an *earlier* timestamp (`10:09`) than `E3` (`10:12`), so sorting ensures `E3` is kept!

<details><summary>Hint</summary>

After sorting `s = webhooks.sort_values("received_at")`, `dup_mask = s.duplicated(subset=["order_id", "event_type"], keep="last")` flags the exact rows that `drop_duplicates(..., keep="last")` discards.

</details>

---

## Problem 7 (Medium) — `.map()` vs `.replace()` & Nullable Boolean Conversion

**Problem Statement**
Marketplace status codes arrive as single letters (`"P"`, `"R"`, `"C"`), plus an unexpected `"X"`.
1. Create `status_map = df["code"].map(mapping)` (unknown `"X"` becomes `NaN`).
2. Create `status_replace = df["code"].replace(mapping)` (unknown `"X"` stays `"X"`).
3. Normalize `gift_wrap` (`"yes"`, `"YES"`, `"no"`, `"No"`, `None`) into a nullable `"boolean"` column using `.str.strip().str.lower().map({"yes": True, "no": False}).astype("boolean")`.

**Input**
```python
import pandas as pd

orders = pd.DataFrame({
    "order_id": ["O1", "O2", "O3", "O4", "O5"],
    "code": ["P", "R", "X", "C", "P"],
    "gift_wrap": ["yes", "No", None, "YES", "no"],
})
mapping = {"P": "paid", "R": "refunded", "C": "cancelled"}
```

**Expected Output**
```text
status_map nulls: 1 | values: ['paid', 'refunded', nan, 'cancelled', 'paid']
status_replace nulls: 0 | values: ['paid', 'refunded', 'X', 'cancelled', 'paid']
gift_wrap_bool dtype: boolean
gift_wrap_bool values: [True, False, <NA>, True, False]
```

**Constraints**
- Use `.map(mapping)` for strict allowlist translation and `.replace(mapping)` for pass-through translation.
- Cast `gift_wrap_bool` to nullable `"boolean"` (capital/full name `"boolean"`, NOT `"bool"`).

<details><summary>Hint</summary>

`.map()` is ideal when unmapped codes represent corrupted data you want flagged as missing; `.replace()` is ideal when you only want to patch a few known values and preserve everything else.

</details>

---

## Problem 8 (Advanced) — Multi-Step Catalog Normalization & Safe `Int64` Casting

**Problem Statement**
Clean the raw seller catalog feed below into a typed DataFrame:
1. `price_usd`: strip spaces, coerce to numeric (`errors="coerce"`), and **drop** rows where `price_usd` is `NaN`.
2. `stock_qty`: replace `"-"` with `NA`, coerce to numeric (`errors="coerce"`), and cast exact integers to nullable `"Int64"` (so `"25.0"` becomes `25` and `"-"` becomes `<NA>`).
3. `discount_pct`: strip `"%"`, coerce to numeric (treating `"N/A"` / failures as `0.0`), and divide by `100.0`.
4. `final_price = (price_usd * (1 - discount_pct)).round(2)`.

Output columns: `["sku", "stock_qty", "price_usd", "discount_pct", "final_price"]` (reset index).

**Input**
```python
import pandas as pd

raw_catalog = pd.DataFrame({
    "sku": ["SKU-1", "SKU-2", "SKU-3", "SKU-4", "SKU-5", "SKU-6"],
    "stock_qty": ["10", "25.0", "-", "5", "0", "12"],
    "price_usd": ["100.00", " 80.00", "120.00", "bad", "200.00", " 50.00 "],
    "discount_pct": ["10%", "0%", "25%", "15%", "5%", "N/A"],
})
```

**Expected Output**
```text
Shape: (5, 5)
stock_qty dtype: Int64
     sku  stock_qty  price_usd  discount_pct  final_price
0  SKU-1         10      100.0          0.10         90.0
1  SKU-2         25       80.0          0.00         80.0
2  SKU-3       <NA>      120.0          0.25         90.0
3  SKU-5          0      200.0          0.05        190.0
4  SKU-6         12       50.0          0.00         50.0
```

**Constraints**
- Zero Python loops; use vectorized `.str`, `pd.to_numeric(..., errors="coerce")`, `.dropna(subset=["price_usd"])`, `.astype("Int64")`, and `.reset_index(drop=True)`.

<details><summary>Hint</summary>

`pd.to_numeric(d["stock_qty"], errors="coerce").astype("Int64")` handles `"-" → NaN → <NA>` and `"25.0" → 25.0 → 25` cleanly in a single step!

</details>

---

## Problem 9 (Advanced) — Tiered Commission Matrix & Schema Contract

**Problem Statement**
Compute marketplace seller payouts using a rule matrix:
- Commission rate (`comm_rate`):
  - `category == "electronics"` AND `seller_tier == "pro"` → `0.08`
  - `category == "electronics"` (non-pro) → `0.12`
  - `category == "apparel"` AND `seller_tier == "pro"` → `0.10`
  - All other orders → `0.15`
- `commission_usd = (gmv * comm_rate).round(2)`
- `net_payout = (gmv - commission_usd).round(2)`

Return **only** the downstream schema contract columns `["order_id", "gmv", "commission_usd", "net_payout"]` (no intermediate `comm_rate` or raw category columns!).

**Input**
```python
import numpy as np
import pandas as pd

payouts = pd.DataFrame({
    "order_id": ["P1", "P2", "P3", "P4", "P5"],
    "category": ["electronics", "electronics", "apparel", "apparel", "home"],
    "seller_tier": ["pro", "basic", "pro", "basic", "pro"],
    "gmv": [500.0, 200.0, 100.0, 100.0, 300.0],
})
```

**Expected Output**
```text
Columns: ['order_id', 'gmv', 'commission_usd', 'net_payout']
  order_id    gmv  commission_usd  net_payout
0       P1  500.0            40.0       460.0
1       P2  200.0            24.0       176.0
2       P3  100.0            10.0        90.0
3       P4  100.0            15.0        85.0
4       P5  300.0            45.0       255.0
```

**Constraints**
- Use `np.select` inside `.assign()` for `comm_rate`, and enforce the output schema cleanly (e.g., `.loc[:, contract_cols]` or `.drop(columns=...)`).

<details><summary>Hint</summary>

Check the `pro` condition **before** the general `"electronics"` condition in `np.select`, because `np.select` takes the first matching rule.

</details>

---

## Problem 10 (Advanced) — Conflicting Duplicate SKU Resolution & Spread Audit

**Problem Statement**
Seller sync glitches produced duplicate `sku` listings with conflicting prices/statuses.
1. Resolve to **one canonical row per `sku`** using priority order:
   1. `status`: `"active"` beats `"draft"` (even if the draft has a newer timestamp!)
   2. `updated_at`: latest timestamp wins
   3. `price`: lowest price breaks ties
2. Sort the final canonical table by `sku` ascending (reset index).
3. Produce a separate `conflicts` summary DataFrame covering **only SKUs that had duplicates**, with columns `["sku", "duplicates_removed", "price_spread"]` where `price_spread = max(price) - min(price)`.

**Input**
```python
import pandas as pd

listings = pd.DataFrame({
    "sku": ["A100", "A100", "A100", "B200", "C300", "C300", "C300", "D400"],
    "status": ["active", "active", "draft", "active", "draft", "active", "active", "draft"],
    "updated_at": pd.to_datetime([
        "2026-03-02", "2026-03-05", "2026-03-06", "2026-03-01",
        "2026-03-03", "2026-03-03", "2026-03-03", "2026-03-04",
    ]),
    "price": [49.0, 52.0, 45.0, 120.0, 80.0, 85.0, 82.0, 30.0],
})
```

**Expected Output**
```text
Canonical listings:
    sku  status updated_at  price
0  A100  active 2026-03-05   52.0
1  B200  active 2026-03-01  120.0
2  C300  active 2026-03-03   82.0
3  D400   draft 2026-03-04   30.0
Conflict audit:
    sku  duplicates_removed  price_spread
0  A100                   2           7.0
1  C300                   2           5.0
```

**Constraints**
- Use a helper priority column (e.g., `status_rank = (status != "active").astype("int8")`), multi-key `sort_values`, and `drop_duplicates(subset=["sku"], keep="first")`, then drop the helper column!
- Compute `conflicts` via `groupby("sku").agg(...)` filtering `count > 1`.

<details><summary>Hint</summary>

With `status_rank` (`0` for `"active"`, `1` for `"draft"`), sort by `["sku", "status_rank", "updated_at", "price"]` with `ascending=[True, True, False, True]` so the winning row for every SKU is guaranteed to sit first!

</details>

---

[Check Solutions](./solutions/day_14_solutions.md)
