# Day 19 Solutions — `apply()` vs `Series.map()` vs `DataFrame.map()` vs Vectorized Ops & `pipe()`

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`

---

## Solution 1 — Mapping SaaS Plan Codes with `Series.map()`

```python
result = subs.assign(
    plan_label=lambda d: d["plan_code"].map(plan_labels).fillna("unknown")
)
```

**Output**
```text
  account_id plan_code  plan_label
0         A1       STR     Starter
1         A2       PRO         Pro
2         A3       ENT  Enterprise
3         A4       LEG     unknown
4         A5       PRO         Pro
```

**Why this beats the alternative:** `Series.map(dict)` uses a direct C-level hash lookup and makes unmapped values (`NaN`) explicit so you can catch unexpected codes instead of silently passing them through like `replace()` does.

---

## Solution 2 — Formatting a Sensor Matrix with `DataFrame.map()`

```python
result = readings.clip(0.0, 10.0).map(lambda x: f"{x:.2f}")
```

**Output**
```text
  rack_a rack_b
0   1.23   5.68
1   0.50  10.00
2  10.00   0.00
```

**Why this beats the alternative:** `DataFrame.map()` is the Pandas 2.1+/3.0 replacement for the removed `DataFrame.applymap()`. Doing `.clip()` *before* `.map()` keeps numeric clamping vectorized inside NumPy/C.

---

## Solution 3 — Vectorizing Retail Net Revenue (Replacing `apply(axis=1)`)

```python
result = orders.assign(
    net_rev=lambda d: d["price"] * d["qty"] * (1.0 - d["discount"])
)
total_net_rev = float(result["net_rev"].sum())  # 784.0
```

**Output**
- `net_rev`: `[180.0, 150.0, 150.0, 304.0]`
- `total_net_rev`: `784.0`

**Why this beats the alternative:** Row-wise `apply(axis=1)` builds a Python `Series` for every single row and is typically **50–200× slower** than column-wise vectorized arithmetic.

---

## Solution 4 — Refactoring `if/elif/else` Clickstream Tiers to `np.select()`

```python
import numpy as np

d = sessions["duration_s"]
result = sessions.assign(
    tier=np.select(
        [d >= 600, d >= 180, d >= 30],
        ["power", "active", "casual"],
        default="bounce",
    )
)
tier_counts = result["tier"].value_counts()
```

**Output**
- `tier`: `["bounce", "casual", "active", "power", "active", "casual", "active", "bounce"]`
- `tier_counts`: `active=3`, `bounce=2`, `casual=2`, `power=1`

**Why this beats the alternative:** `np.select()` compiles multi-branch conditional rules down to vectorized NumPy mask indexing with zero per-row Python interpreter overhead.

---

## Solution 5 — Vectorized LLM Latency Alerts with `np.where()`

```python
import numpy as np

result = (
    llm_calls.assign(
        is_slow=lambda d: d["latency_ms"] > 500,
        est_cost=lambda d: ((d["tok_in"] * 0.002 + d["tok_out"] * 0.008) / 1000.0).round(6),
    )
    .assign(
        status=lambda d: np.where(d["is_slow"] & (d["est_cost"] > 0.005), "alert", "ok")
    )
)
```

**Output**
```text
  call_id  tok_in  tok_out  latency_ms  is_slow  est_cost status
0      C1     500      200         320    False    0.0026     ok
1      C2    1200      400         680     True    0.0056  alert
2      C3     800      100         500    False    0.0024     ok
3      C4    2000     1000         950     True    0.0120  alert
```

**Why this beats the alternative:** Chained `.assign()` + `np.where()` evaluates every flag and cost across whole arrays at once, staying readable and Copy-on-Write safe.

---

## Solution 6 — Missing-Safe `Series.map(..., na_action="ignore")`

```python
result = ab_codes.assign(
    variant_label=lambda d: d["variant_code"].map(variant_map, na_action="ignore")
)
non_null_count = int(result["variant_label"].notna().sum())  # 3
```

**Output**
```text
  user_id variant_code variant_label
0      U1            A       control
1      U2            B     treatment
2      U3         None           NaN
3      U4            A       control
4      U5         None           NaN
5      U6            C           NaN
```
`non_null_count`: `3`

**Why this beats the alternative:** Passing `na_action="ignore"` explicitly prevents `AttributeError`/`TypeError` surprises when swapping a dict mapper for a callable later.

---

## Solution 7 — Sanitizing Dirty Order-Book Strings with `DataFrame.map()`

```python
import numpy as np

SENTINELS = {"", "-", "n/a"}

def sanitize_cell(val: object) -> object:
    if not isinstance(val, str):
        return val
    cleaned = val.strip()
    if cleaned.lower() in SENTINELS:
        return np.nan
    return cleaned.upper()

result = raw_book.map(sanitize_cell)
nan_count = int(result.isna().sum().sum())  # 3
```

**Output**
```text
  symbol note
0   AAPL  NaN
1   MSFT  NaN
2    NaN   OK
```
`nan_count`: `3`

**Why this beats the alternative:** `DataFrame.map()` handles heterogeneous multi-column string cleanup cleanly without looping over `for col in df.columns:` or calling the removed `applymap()`.

---

## Solution 8 — Vectorized SaaS Discount & Clamped Net ARR

```python
import numpy as np

result = (
    contracts.assign(
        gross_arr=lambda d: d["seats"] * d["price_per_seat"] * 12.0,
        discount=lambda d: np.select(
            [
                (d["billing"] == "annual") & (d["seats"] >= 50),
                (d["billing"] == "annual") & (d["seats"] >= 20),
                d["billing"] == "annual",
            ],
            [0.20, 0.10, 0.05],
            default=0.0,
        ),
    )
    .assign(
        net_arr=lambda d: (d["gross_arr"] * (1.0 - d["discount"])).clip(lower=1000.0, upper=50000.0)
    )
)
```

**Output**
```text
  account_id  billing  seats  price_per_seat  discount  gross_arr  net_arr
0         A1   annual     10           150.0      0.05    18000.0  17100.0
1         A2   annual     25           200.0      0.10    60000.0  50000.0
2         A3   annual     60           100.0      0.20    72000.0  50000.0
3         A4  monthly     30           100.0      0.00    36000.0  36000.0
4         A5   annual      5            10.0      0.05      600.0   1000.0
```

**Why this beats the alternative:** `np.select` + `.clip()` replaces deeply nested Python `if/elif` functions with readable, vectorized business rules that scale effortlessly to millions of contracts.

---

## Solution 9 — Reusable Sensor Preprocessing Chain with `.pipe()`

```python
import numpy as np

def drop_faulty(df: pd.DataFrame, valid_status: str = "ok") -> pd.DataFrame:
    return df.loc[df["status"] == valid_status].reset_index(drop=True)

def impute_by_rack(df: pd.DataFrame) -> pd.DataFrame:
    rack_mean = df.groupby("rack_id")["temp_c"].transform("mean")
    return df.assign(temp_c=df["temp_c"].fillna(rack_mean))

def flag_outliers(df: pd.DataFrame, z_thresh: float = 1.0) -> pd.DataFrame:
    grp = df.groupby("rack_id")["temp_c"]
    mu = grp.transform("mean")
    sd = grp.transform("std").replace(0.0, np.nan)
    z = ((df["temp_c"] - mu) / sd).fillna(0.0).round(4)
    return df.assign(temp_z=z, is_outlier=z.abs() > z_thresh)

result = (
    telemetry.pipe(drop_faulty, valid_status="ok")
    .pipe(impute_by_rack)
    .pipe(flag_outliers, z_thresh=1.0)
)
```

**Output**
```text
  rack_id  temp_c status  temp_z  is_outlier
0      R1    20.0     ok -1.0000       False
1      R1    22.0     ok  0.0000       False
2      R1    24.0     ok  1.0000       False
3      R2    10.0     ok -0.7044       False
4      R2    14.0     ok -0.4402       False
5      R2    38.0     ok  1.1446        True
```

**Why this beats the alternative:** `.pipe()` reads top-to-bottom like a recipe (avoiding inside-out `flag_outliers(impute_by_rack(drop_faulty(df)))` nesting) and keeps every step independently unit-testable and CoW-safe.

---

## Solution 10 — End-to-End `pipe()` LLM Eval Cleaning & Scoring Chain

```python
import numpy as np

def strip_strings(df: pd.DataFrame) -> pd.DataFrame:
    return df.map(lambda v: v.strip() if isinstance(v, str) else v)

def cast_and_normalize(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(
        model=lambda d: d["model"].str.lower(),
        tokens=lambda d: d["tokens"].astype("int64"),
        latency_ms=lambda d: d["latency_ms"].astype("float64"),
    )

def score_calls(df: pd.DataFrame, price_map: dict[str, float]) -> pd.DataFrame:
    return df.assign(
        cost_usd=lambda d: ((d["tokens"] / 1000.0) * d["model"].map(price_map)).round(4),
        latency_bucket=lambda d: np.select(
            [d["latency_ms"] >= 1000, d["latency_ms"] >= 500],
            ["slow", "medium"],
            default="fast",
        ),
    )

def summarize_models(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("model", as_index=False)
        .agg(
            calls=("tokens", "size"),
            total_cost=("cost_usd", "sum"),
            avg_latency_ms=("latency_ms", "mean"),
        )
        .assign(total_cost=lambda d: d["total_cost"].round(4))
        .sort_values("model", ignore_index=True)
    )

scored = (
    raw_evals.pipe(strip_strings)
    .pipe(cast_and_normalize)
    .pipe(score_calls, price_map=price_per_1k)
)
summary = scored.pipe(summarize_models)
```

**Output**
```text
      model  calls  total_cost  avg_latency_ms
0  claude-b      2       0.016           825.0
1     gpt-a      2       0.015           525.0
```

**Why this beats the alternative:** Every Pandas tool sits at its sweet spot — `DataFrame.map()` for uniform string trimming, vectorized `.str.lower()` + `.astype()` for schemas, `Series.map()` for pricing lookups, `np.select()` for bucketing, and named `.agg()` for summarization — composed without a single Python loop.
