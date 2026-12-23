# Day 12 — Solutions

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Back to Problems:** [Day 12 Problems](../day_12.md)

---

## Solution 1 — Compound Boolean Masking with Operator Precedence

```python
import pandas as pd

tx = pd.DataFrame({
    "tx_id": ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T12"],
    "channel": ["card", "card", "wire", "card", "ach", "card", "wire", "card", "ach", "card", "wire", "card"],
    "category": ["grocery", "travel", "crypto", "gaming", "utility", "luxury", "travel", "crypto", "grocery", "luxury", "gaming", "travel"],
    "country": ["US", "FR", "US", "RU", "US", "UK", "DE", "SG", "US", "US", "CN", "JP"],
    "amount": [85.5, 640.0, 1250.0, 520.0, 140.0, 980.0, 310.0, 750.0, 42.0, 500.0, 180.0, 640.0],
    "risk_score": [0.12, 0.74, 0.91, 0.88, 0.05, 0.74, 0.35, 0.82, 0.08, 0.44, 0.61, 0.52],
    "manual_review": [False, False, True, False, False, True, False, False, False, True, False, False],
    "status": ["settled", "settled", "flagged", "flagged", "settled", "flagged", "reversed", "settled", "settled", "settled", "test", "settled"],
})

mask = ((tx["amount"] > 500) & (tx["country"] != "US")) | tx["manual_review"]
matched = tx.loc[mask]

print(f"Matched tx_ids: {matched['tx_id'].tolist()}")
print(f"Count: {len(matched)}")
print(f"Total amount: {float(matched['amount'].sum())}")
```

**Output:**
```text
Matched tx_ids: ['T02', 'T03', 'T04', 'T06', 'T08', 'T10', 'T12']
Count: 7
Total amount: 5280.0
```

**Explanation & Takeaway:** `tx.loc[mask]` selects matching rows in one pass without creating intermediate DataFrames. **Gotcha:** Forgetting parentheses around `(tx["amount"] > 500)` causes Python to evaluate `500 & (tx["country"] != "US")`, raising a `TypeError`.

---

## Solution 2 — Inclusion & Exclusion Lists with `.isin()`

```python
import pandas as pd

tx = pd.DataFrame({
    "tx_id": ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T12"],
    "category": ["grocery", "travel", "crypto", "gaming", "utility", "luxury", "travel", "crypto", "grocery", "luxury", "gaming", "travel"],
    "country": ["US", "FR", "US", "RU", "US", "UK", "DE", "SG", "US", "US", "CN", "JP"],
    "amount": [85.5, 640.0, 1250.0, 520.0, 140.0, 980.0, 310.0, 750.0, 42.0, 500.0, 180.0, 640.0],
})

high_risk_cats = {"crypto", "luxury", "gaming"}
excluded_countries = {"US", "DE"}

mask = tx["category"].isin(high_risk_cats) & ~tx["country"].isin(excluded_countries)
print(tx.loc[mask])
```

**Output:**
```text
   tx_id category country  amount
3    T04   gaming      RU   520.0
5    T06   luxury      UK   980.0
7    T08   crypto      SG   750.0
10   T11   gaming      CN   180.0
```

**Explanation & Takeaway:** `.isin()` replaces verbose `|` chains with vectorized hash lookup. **Gotcha:** Passing a `NaN` value into `~s.isin(excluded)` treats `NaN` as `False` for `isin` and therefore `True` after `~` — add `s.notna()` if missing countries should be excluded.

---

## Solution 3 — Inclusive vs Exclusive Bounds with `.between()`

```python
import pandas as pd

tx = pd.DataFrame({
    "tx_id": ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T12"],
    "amount": [85.5, 640.0, 1250.0, 520.0, 140.0, 980.0, 310.0, 750.0, 42.0, 500.0, 180.0, 640.0],
})

both_ids = tx.loc[tx["amount"].between(180.0, 640.0, inclusive="both"), "tx_id"].tolist()
neither_ids = tx.loc[tx["amount"].between(180.0, 640.0, inclusive="neither"), "tx_id"].tolist()

print(f"both ({len(both_ids)}): {both_ids}")
print(f"neither ({len(neither_ids)}): {neither_ids}")
```

**Output:**
```text
both (6): ['T02', 'T04', 'T07', 'T10', 'T11', 'T12']
neither (3): ['T04', 'T07', 'T10']
```

**Explanation & Takeaway:** `.between()` is concise, readable, and also works directly on `datetime64` Series. Missing values (`NaN`) always evaluate to `False`.

---

## Solution 4 — Top-N / Bottom-N with Tie Preservation

```python
import pandas as pd

tx = pd.DataFrame({
    "tx_id": ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T12"],
    "amount": [85.5, 640.0, 1250.0, 520.0, 140.0, 980.0, 310.0, 750.0, 42.0, 500.0, 180.0, 640.0],
    "risk_score": [0.12, 0.74, 0.91, 0.88, 0.05, 0.74, 0.35, 0.82, 0.08, 0.44, 0.61, 0.52],
})

top_amt = tx.nlargest(4, "amount", keep="all")
low_risk = tx.nsmallest(2, "risk_score")

print(f"Top 4 amounts (keep='all') -> {len(top_amt)} rows:")
print(top_amt)
print(f"Bottom 2 risk_scores -> {len(low_risk)} rows:")
print(low_risk)
```

**Output:**
```text
Top 4 amounts (keep='all') -> 5 rows:
   tx_id  amount  risk_score
2    T03  1250.0        0.91
5    T06   980.0        0.74
7    T08   750.0        0.82
1    T02   640.0        0.74
11   T12   640.0        0.52
Bottom 2 risk_scores -> 2 rows:
  tx_id  amount  risk_score
4   T05   140.0        0.05
8   T09    42.0        0.08
```

**Explanation & Takeaway:** `keep="all"` prevents arbitrarily dropping `T12` when it ties `T02` at `640.0`. **Gotcha:** `nlargest`/`nsmallest` only work on numeric and datetime columns — not strings.

---

## Solution 5 — Dynamic `.query()` with `@vars` & Backticks

```python
import pandas as pd

tx = pd.DataFrame({
    "tx_id": ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T12"],
    "channel": ["card", "card", "wire", "card", "ach", "card", "wire", "card", "ach", "card", "wire", "card"],
    "amount": [85.5, 640.0, 1250.0, 520.0, 140.0, 980.0, 310.0, 750.0, 42.0, 500.0, 180.0, 640.0],
    "risk-score": [0.12, 0.74, 0.91, 0.88, 0.05, 0.74, 0.35, 0.82, 0.08, 0.44, 0.61, 0.52],
    "is vip": [True, False, False, False, True, True, False, False, False, True, False, False],
})

min_amt = 300.0
min_risk = 0.50
allowed_channels = ["card", "wire"]

expr = (
    "amount >= @min_amt "
    "and `risk-score` >= @min_risk "
    "and channel in @allowed_channels "
    "and not `is vip`"
)
matched = tx.query(expr)

print(f"Matched tx_ids: {matched['tx_id'].tolist()}")
print(f"Count: {len(matched)}")
```

**Output:**
```text
Matched tx_ids: ['T02', 'T03', 'T04', 'T08', 'T12']
Count: 5
```

**Explanation & Takeaway:** `.query()` shines for readable multi-clause filters and method chains without repeating `df[...]` everywhere. **Gotcha:** Backticks only handle column names with spaces/hyphens/keywords — never pass untrusted user input directly into a `.query()` string.

---

## Solution 6 — Pattern-Based Axis Selection with `.filter()`

```python
import pandas as pd

fx_tx = pd.DataFrame(
    {
        "usd_amt_gross": [100.0, 250.0, 400.0, 50.0],
        "eur_amt_gross": [92.0, 230.0, 368.0, 46.0],
        "fx_rate": [0.92, 0.92, 0.92, 0.92],
        "velocity_flag": [False, True, False, False],
        "geo_flag": [False, False, True, False],
        "flagged_by": ["none", "rules", "ml", "none"],
    },
    index=pd.Index(["T01", "T02", "T03", "T04"], name="tx_id"),
)

flag_cols = fx_tx.filter(regex=r"_flag$").columns.tolist()
amt_cols = fx_tx.filter(like="_amt_").columns.tolist()
subset = fx_tx.filter(items=["T02", "T04"], axis=0).filter(like="_amt_")

print(f"*_flag columns: {flag_cols}")
print(f"*_amt_* columns: {amt_cols}")
print("Subset T02/T04 amounts:")
print(subset)
```

**Output:**
```text
*_flag columns: ['velocity_flag', 'geo_flag']
*_amt_* columns: ['usd_amt_gross', 'eur_amt_gross']
Subset T02/T04 amounts:
       usd_amt_gross  eur_amt_gross
tx_id                              
T02            250.0          230.0
T04             50.0           46.0
```

**Explanation & Takeaway:** `.filter()` matches axis **labels** (never cell values). Using `regex=r"_flag$"` cleanly separates boolean flag columns from `"flagged_by"`. **Gotcha:** `items=[...]` silently drops missing labels instead of raising `KeyError` (unlike `.loc[[...]]`).

---

## Solution 7 — Type-Safe Feature Extraction with `.select_dtypes()`

```python
import pandas as pd

kyc_df = pd.DataFrame({
    "acct_id": pd.Series(["A1", "A2", "A3", "A4"], dtype="string"),
    "tier": pd.Series(["gold", "standard", "gold", "platinum"], dtype="category"),
    "age": [29, 41, 35, 51],
    "tenure_mo": [12.0, 24.0, 6.0, 38.0],
    "is_verified": [True, True, False, True],
    "country": ["US", "UK", "DE", "US"],
})

num_df = kyc_df.select_dtypes(include="number")
bool_df = kyc_df.select_dtypes(include="bool")
text_cat_df = kyc_df.select_dtypes(include=["object", "string", "category"])

print(f"Numeric cols: {num_df.columns.tolist()}")
print(f"Numeric means: {num_df.mean().round(2).to_dict()}")
print(f"Bool cols: {bool_df.columns.tolist()}")
print(f"Text/cat cols: {text_cat_df.columns.tolist()}")
```

**Output:**
```text
Numeric cols: ['age', 'tenure_mo']
Numeric means: {'age': 39.0, 'tenure_mo': 20.0}
Bool cols: ['is_verified']
Text/cat cols: ['acct_id', 'tier', 'country']
```

**Explanation & Takeaway:** Including `["object", "string", "category"]` guarantees future-proof selection across Pandas 2.2 (where `"country"` is `object`) and Pandas 3.0 (where string inference makes `"country"` `str`/`StringDtype`).

---

## Solution 8 — Multi-Column Dict Matching with `DataFrame.isin()`

```python
import pandas as pd

tx = pd.DataFrame({
    "tx_id": ["M1", "M2", "M3", "M4", "M5"],
    "channel": ["card", "ach", "wire", "ach", "card"],
    "status": ["settled", "settled", "test", "reversed", "flagged"],
    "amount": [100.0, 200.0, 50.0, 300.0, 900.0],
})
rules = {"status": ["settled", "flagged"], "channel": ["card", "wire"]}

match_matrix = tx[list(rules)].isin(rules)
all_ids = tx.loc[match_matrix.all(axis=1), "tx_id"].tolist()
any_ids = tx.loc[match_matrix.any(axis=1), "tx_id"].tolist()

print(f"ALL match tx_ids: {all_ids}")
print(f"ANY match tx_ids: {any_ids}")
```

**Output:**
```text
ALL match tx_ids: ['M1', 'M5']
ANY match tx_ids: ['M1', 'M2', 'M3', 'M5']
```

**Explanation & Takeaway:** Slicing to `tx[list(rules)]` before `.isin(rules)` avoids Pandas filling non-rule columns (`tx_id`, `amount`) with `False`, which would make `.all(axis=1)` return zero rows.

---

## Solution 9 — NaN-Safe Fraud Triage Pipeline

```python
import numpy as np
import pandas as pd

alerts = pd.DataFrame({
    "id": ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10"],
    "amount": [120.0, 850.0, np.nan, 450.0, 2000.0, 600.0, 1500.0, 50.0, 300.0, 700.0],
    "risk_score": [0.20, 0.85, 0.90, 0.65, 0.95, 0.72, 0.72, 0.10, np.nan, 0.55],
    "tier": ["gold", "platinum", "gold", "standard", "gold", "gold", "platinum", "standard", "gold", "platinum"],
    "status": ["settled", "settled", "settled", "settled", "reversed", "settled", "settled", "test", "settled", "settled"],
})

p10, p90 = alerts["amount"].quantile([0.10, 0.90]).to_list()

mask = (
    ~alerts["status"].isin(["reversed", "test"])
    & alerts["tier"].isin(["gold", "platinum"])
    & alerts["amount"].notna()
    & (alerts["amount"].between(p10, p90, inclusive="both") | (alerts["amount"] >= 1200.0))
    & alerts["risk_score"].notna()
    & (alerts["risk_score"] >= 0.55)
)

result = (
    alerts.loc[mask, ["id", "amount", "risk_score", "tier"]]
    .sort_values(by=["risk_score", "amount"], ascending=[False, False])
)

print(f"p10={p10}, p90={p90}")
print(result)
```

**Output:**
```text
p10=106.0, p90=1600.0
    id  amount  risk_score      tier
1   F2   850.0        0.85  platinum
6   F7  1500.0        0.72  platinum
5   F6   600.0        0.72      gold
9  F10   700.0        0.55  platinum
```

**Explanation & Takeaway:** Combining `.notna()` guards with `.between()` protects the pipeline even if input columns later switch to nullable extension dtypes (`Float64`), where Kleene boolean masks with `<NA>` raise `ValueError: Cannot mask with array containing NA / NaN values`.

---

## Solution 10 — Boolean Filter Funnel Audit

```python
import pandas as pd

tx = pd.DataFrame({
    "tx_id": ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T12"],
    "channel": ["card", "card", "wire", "card", "ach", "card", "wire", "card", "ach", "card", "wire", "card"],
    "amount": [85.5, 640.0, 1250.0, 520.0, 140.0, 980.0, 310.0, 750.0, 42.0, 500.0, 180.0, 640.0],
    "risk_score": [0.12, 0.74, 0.91, 0.88, 0.05, 0.74, 0.35, 0.82, 0.08, 0.44, 0.61, 0.52],
    "status": ["settled", "settled", "flagged", "flagged", "settled", "flagged", "reversed", "settled", "settled", "settled", "test", "settled"],
})

rules = [
    ("not_rev_test", ~tx["status"].isin(["reversed", "test"])),
    ("amt_ge_100", tx["amount"] >= 100.0),
    ("card_or_wire", tx["channel"].isin(["card", "wire"])),
    ("risk_ge_050", tx["risk_score"] >= 0.50),
]

total = len(tx)
cum = pd.Series(True, index=tx.index)
records = []

for step_name, mask in rules:
    cum = cum & mask
    cum_count = int(cum.sum())
    records.append({
        "step": step_name,
        "step_pass_count": int(mask.sum()),
        "cumulative_pass_count": cum_count,
        "pct_remaining": round(cum_count / total * 100, 1),
    })

funnel = pd.DataFrame(records)
print(funnel)
print(f"Final tx_ids: {tx.loc[cum, 'tx_id'].tolist()}")
```

**Output:**
```text
           step  step_pass_count  cumulative_pass_count  pct_remaining
0  not_rev_test               10                     10           83.3
1    amt_ge_100               10                      8           66.7
2  card_or_wire               10                      7           58.3
3   risk_ge_050                7                      6           50.0
Final tx_ids: ['T02', 'T03', 'T04', 'T06', 'T08', 'T12']
```

**Explanation & Takeaway:** Computing a boolean funnel without copying the DataFrame at every step is fast and makes it immediately obvious which rule drops the most volume (`not_rev_test` and `amt_ge_100` each drop 2 rows sequentially).
