# Day 14 — Solutions

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Back to Problems:** [Day 14 Problems](../day_14.md)

---

## Solution 1 — Chained Derived Columns via `.assign()`

```python
import pandas as pd

orders = pd.DataFrame({
    "order_id": ["O1", "O2", "O3", "O4"],
    "qty": [2, 5, 1, 4],
    "unit_price": [50.0, 20.0, 120.0, 25.0],
    "disc_rate": [0.10, 0.20, 0.0, 0.15],
})

enriched = orders.assign(
    gross_revenue=lambda d: d["qty"] * d["unit_price"],
    discount_amt=lambda d: d["gross_revenue"] * d["disc_rate"],
    net_revenue=lambda d: d["gross_revenue"] - d["discount_amt"],
    net_per_unit=lambda d: d["net_revenue"] / d["qty"],
)

print(f"Original cols: {orders.columns.tolist()}")
print(enriched)
```

**Output:**
```text
Original cols: ['order_id', 'qty', 'unit_price', 'disc_rate']
  order_id  qty  unit_price  disc_rate  gross_revenue  discount_amt  net_revenue  net_per_unit
0       O1    2        50.0       0.10          100.0          10.0         90.0          45.0
1       O2    5        20.0       0.20          100.0          20.0         80.0          16.0
2       O3    1       120.0       0.00          120.0           0.0        120.0         120.0
3       O4    4        25.0       0.15          100.0          15.0         85.0          21.25
```

**Explanation & Takeaway:** `.assign()` evaluates keyword arguments sequentially and passes the evolving DataFrame to each `lambda`, enabling clean immutable feature engineering pipelines.

---

## Solution 2 — Binary & Multi-Tier Classification (`np.where` / `np.select`)

```python
import numpy as np
import pandas as pd

cart = pd.DataFrame({
    "order_id": ["C1", "C2", "C3", "C4", "C5"],
    "qty": [1, 3, 12, 2, 10],
    "net_total": [25.0, 50.0, 180.0, 75.0, 49.0],
})

out = cart.assign(
    shipping=lambda d: np.where(d["net_total"] >= 50.0, "free", "paid"),
    size_tier=lambda d: np.select(
        [d["qty"] >= 10, d["qty"] >= 3],
        ["bulk", "standard"],
        default="small",
    ),
)

print(out)
```

**Output:**
```text
  order_id  qty  net_total shipping size_tier
0       C1    1       25.0     paid     small
1       C2    3       50.0     free  standard
2       C3   12      180.0     free      bulk
3       C4    2       75.0     free     small
4       C5   10       49.0     paid      bulk
```

**Explanation & Takeaway:** Vectorized `np.where` / `np.select` execute in C speed and are orders of magnitude faster than `df.apply(axis=1)`. **Gotcha:** In NumPy 2.0, omitting `default` when `choicelist` contains strings raises `TypeError` because NumPy refuses to promote default `0` to string.

---

## Solution 3 — Dropping Rows/Columns & Reordering with `.pop()` / `.insert()`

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

cleaned = orders.drop(
    columns=["internal_hash", "debug_note"],
    index=["O3", "O99"],
    errors="ignore",
)
net_col = cleaned.pop("net_total")
cleaned.insert(1, "net_total", net_col)

print(f"Final columns: {cleaned.columns.tolist()}")
print(cleaned)
```

**Output:**
```text
Final columns: ['customer', 'net_total', 'qty']
         customer  net_total  qty
order_id                         
O1          alice      100.0    2
O2            bob       40.0    1
O4           dave      200.0    4
```

**Explanation & Takeaway:** `errors="ignore"` lets cleanup jobs stay idempotent when optional audit columns or already-removed IDs are absent. **Gotcha:** `.pop()` and `.insert()` mutate the target frame in place — always run them on a new DataFrame returned by `.drop()` or `.copy()`.

---

## Solution 4 — Fixed Bins (`pd.cut`) & Equal-Count Quartiles (`pd.qcut`)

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

catalog_binned = catalog.assign(
    price_band=lambda d: pd.cut(
        d["price"],
        bins=[0, 25, 100, 250, np.inf],
        labels=["budget", "mid", "premium", "luxury"],
        right=True,
        include_lowest=True,
    )
)

sellers_q = sellers.assign(
    quartile=lambda d: pd.qcut(d["gmv"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])
)

print("Price bands:")
print(catalog_binned)
print("Quartile counts:")
print(sellers_q["quartile"].value_counts().sort_index().to_string())
print("Sellers sorted by gmv:")
print(sellers_q.sort_values("gmv"))
```

**Output:**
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

**Explanation & Takeaway:** `pd.cut` defines fixed business edges; `pd.qcut` creates balanced quantile buckets. **Gotcha:** If a dataset has heavy ties at quantile boundaries, `pd.qcut` raises `ValueError: Bin edges must be unique` unless you pass `duplicates="drop"` (and omit fixed-length `labels`).

---

## Solution 5 — Parsing Messy Currency Strings with `pd.to_numeric`

```python
import pandas as pd

feed = pd.DataFrame({
    "sku": ["K1", "K2", "K3", "K4", "K5", "K6"],
    "raw_price": ["$1,240.50", "N/A", " 89.00 ", "free", "", "$45.25"],
})

cleaned = feed.assign(
    price_usd=lambda d: pd.to_numeric(
        d["raw_price"].str.replace(r"[$,]", "", regex=True).str.strip(),
        errors="coerce",
    )
)

n_valid = int(cleaned["price_usd"].notna().sum())
n_failed = int(cleaned["price_usd"].isna().sum())

print(f"price_usd dtype: {cleaned['price_usd'].dtype}")
print(f"Valid: {n_valid} | Failed (coerced to NaN): {n_failed}")
print(f"Sum: {cleaned['price_usd'].sum():.2f} | Mean: {cleaned['price_usd'].mean():.2f}")
print(cleaned)
```

**Output:**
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

**Explanation & Takeaway:** Stripping formatting tokens first and calling `pd.to_numeric(..., errors="coerce")` converts every valid string cleanly while turning arbitrary garbage into `NaN` so you can audit failure rates immediately.

---

## Solution 6 — Webhook Deduplication & Dropped-Row Audit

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
        "2026-04-01 10:09",
        "2026-04-01 10:20",
    ]),
})

ordered = webhooks.sort_values("received_at")
dup_mask = ordered.duplicated(subset=["order_id", "event_type"], keep="last")

dropped_audit = ordered.loc[dup_mask].sort_values("event_id")
clean_events = ordered.loc[~dup_mask].sort_values("event_id")

print(f"Kept ({len(clean_events)}): {clean_events['event_id'].tolist()}")
print(f"Dropped duplicates ({len(dropped_audit)}): {dropped_audit['event_id'].tolist()}")
```

**Output:**
```text
Kept (4): ['E2', 'E3', 'E4', 'E6']
Dropped duplicates (2): ['E1', 'E5']
```

**Explanation & Takeaway:** `drop_duplicates(keep="last")` keeps the *last row in current order*, not automatically the latest timestamp. Sorting by `received_at` first ensures out-of-order retry `E5` (`10:09`) never overwrites `E3` (`10:12`).

---

## Solution 7 — `.map()` vs `.replace()` & Nullable Boolean Conversion

```python
import pandas as pd

orders = pd.DataFrame({
    "order_id": ["O1", "O2", "O3", "O4", "O5"],
    "code": ["P", "R", "X", "C", "P"],
    "gift_wrap": ["yes", "No", None, "YES", "no"],
})
mapping = {"P": "paid", "R": "refunded", "C": "cancelled"}

status_map = orders["code"].map(mapping)
status_replace = orders["code"].replace(mapping)
gift_wrap_bool = (
    orders["gift_wrap"]
    .str.strip()
    .str.lower()
    .map({"yes": True, "no": False})
    .astype("boolean")
)

print(f"status_map nulls: {int(status_map.isna().sum())} | values: {status_map.tolist()}")
print(f"status_replace nulls: {int(status_replace.isna().sum())} | values: {status_replace.tolist()}")
print(f"gift_wrap_bool dtype: {gift_wrap_bool.dtype}")
print(f"gift_wrap_bool values: {gift_wrap_bool.tolist()}")
```

**Output:**
```text
status_map nulls: 1 | values: ['paid', 'refunded', nan, 'cancelled', 'paid']
status_replace nulls: 0 | values: ['paid', 'refunded', 'X', 'cancelled', 'paid']
gift_wrap_bool dtype: boolean
gift_wrap_bool values: [True, False, <NA>, True, False]
```

**Explanation & Takeaway:** Choosing `.map()` vs `.replace()` encodes your contract for unseen codes: `.map()` fails loud to `NaN`, while `.replace()` leaves unseen values untouched. **Gotcha:** Standard NumPy `"bool"` silently turns `None`/`NaN` into `True` if you call `.astype(bool)` — always use nullable `"boolean"` when missing values may exist!

---

## Solution 8 — Multi-Step Catalog Normalization & Safe `Int64` Casting

```python
import pandas as pd

raw_catalog = pd.DataFrame({
    "sku": ["SKU-1", "SKU-2", "SKU-3", "SKU-4", "SKU-5", "SKU-6"],
    "stock_qty": ["10", "25.0", "-", "5", "0", "12"],
    "price_usd": ["100.00", " 80.00", "120.00", "bad", "200.00", " 50.00 "],
    "discount_pct": ["10%", "0%", "25%", "15%", "5%", "N/A"],
})

catalog = (
    raw_catalog.assign(
        price_usd=lambda d: pd.to_numeric(d["price_usd"].str.strip(), errors="coerce"),
        stock_qty=lambda d: pd.to_numeric(d["stock_qty"], errors="coerce").astype("Int64"),
        discount_pct=lambda d: (
            pd.to_numeric(d["discount_pct"].str.rstrip("%"), errors="coerce").fillna(0.0) / 100.0
        ),
    )
    .dropna(subset=["price_usd"])
    .assign(final_price=lambda d: (d["price_usd"] * (1 - d["discount_pct"])).round(2))
    .loc[:, ["sku", "stock_qty", "price_usd", "discount_pct", "final_price"]]
    .reset_index(drop=True)
)

print(f"Shape: {catalog.shape}")
print(f"stock_qty dtype: {catalog['stock_qty'].dtype}")
print(catalog)
```

**Output:**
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

**Explanation & Takeaway:** `pd.to_numeric(..., errors="coerce").astype("Int64")` converts exact float representations like `"25.0"` and sentinels like `"-"` cleanly without losing integer semantics. **Gotcha:** If any non-null value had a fractional component (e.g., `25.5`), `.astype("Int64")` raises `TypeError: cannot safely cast` — validate with `(s.dropna() % 1 == 0).all()` in untrusted feeds.

---

## Solution 9 — Tiered Commission Matrix & Schema Contract

```python
import numpy as np
import pandas as pd

payouts = pd.DataFrame({
    "order_id": ["P1", "P2", "P3", "P4", "P5"],
    "category": ["electronics", "electronics", "apparel", "apparel", "home"],
    "seller_tier": ["pro", "basic", "pro", "basic", "pro"],
    "gmv": [500.0, 200.0, 100.0, 100.0, 300.0],
})

contract_cols = ["order_id", "gmv", "commission_usd", "net_payout"]

result = (
    payouts.assign(
        comm_rate=lambda d: np.select(
            [
                (d["category"] == "electronics") & (d["seller_tier"] == "pro"),
                d["category"] == "electronics",
                (d["category"] == "apparel") & (d["seller_tier"] == "pro"),
            ],
            [0.08, 0.12, 0.10],
            default=0.15,
        ),
        commission_usd=lambda d: (d["gmv"] * d["comm_rate"]).round(2),
        net_payout=lambda d: (d["gmv"] - d["commission_usd"]).round(2),
    )
    .loc[:, contract_cols]
)

print(f"Columns: {result.columns.tolist()}")
print(result)
```

**Output:**
```text
Columns: ['order_id', 'gmv', 'commission_usd', 'net_payout']
  order_id    gmv  commission_usd  net_payout
0       P1  500.0            40.0       460.0
1       P2  200.0            24.0       176.0
2       P3  100.0            10.0        90.0
3       P4  100.0            15.0        85.0
4       P5  300.0            45.0       255.0
```

**Explanation & Takeaway:** Ending a transformation pipeline with `.loc[:, contract_cols]` simultaneously drops temporary helper columns (`comm_rate`) and locks column ordering to the downstream consumer contract.

---

## Solution 10 — Conflicting Duplicate SKU Resolution & Spread Audit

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

canonical = (
    listings.assign(status_rank=lambda d: (d["status"] != "active").astype("int8"))
    .sort_values(
        by=["sku", "status_rank", "updated_at", "price"],
        ascending=[True, True, False, True],
    )
    .drop_duplicates(subset=["sku"], keep="first")
    .drop(columns=["status_rank"])
    .reset_index(drop=True)
)

conflicts = (
    listings.groupby("sku", as_index=False)
    .agg(
        row_count=("price", "size"),
        min_price=("price", "min"),
        max_price=("price", "max"),
    )
    .loc[lambda d: d["row_count"] > 1]
    .assign(
        duplicates_removed=lambda d: d["row_count"] - 1,
        price_spread=lambda d: d["max_price"] - d["min_price"],
    )
    .loc[:, ["sku", "duplicates_removed", "price_spread"]]
    .reset_index(drop=True)
)

print("Canonical listings:")
print(canonical)
print("Conflict audit:")
print(conflicts)
```

**Output:**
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

**Explanation & Takeaway:** Encoding domain priority into a temporary `status_rank` lets a single deterministic `sort_values` + `drop_duplicates(keep="first")` resolve arbitrary tie-breaking rules, while named aggregation (`agg`) isolates duplicate conflicts and price drift cleanly.
