# Day 12 — Boolean Filtering, `isin`, `between`, `query`, `nlargest`/`nsmallest`, `filter` & `select_dtypes`

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Theme:** Fintech Transactions & Fraud Risk Monitoring
> **Difficulty Split:** 4 Easy · 4 Medium · 2 Advanced
> **Navigation:** [← Day 11](./day_11.md) · [Day 13 →](./day_13.md)

**Rules for all problems today:**
- Idiomatic **Pandas 2.2+ / 3.0** (Copy-on-Write safe, zero chained assignment, no `inplace=True` chaining).
- Parenthesize every comparison inside `&`, `|`, and `~` masks.
- Avoid Python loops over rows — use vectorized boolean masks, `.query()`, `.isin()`, `.between()`, `.filter()`, and `.select_dtypes()`.

---

## Problem 1 (Easy) — Compound Boolean Masking with Operator Precedence

**Problem Statement**
From the card/wire transaction ledger below, isolate transactions that meet **either** rule:
- High-value cross-border: `amount > 500` **AND** `country != "US"`
- **OR** flagged for `manual_review == True`

Return only the matching `tx_id`s in original order and the total `amount` of those transactions.

**Input**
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
```

**Expected Output**
```text
Matched tx_ids: ['T02', 'T03', 'T04', 'T06', 'T08', 'T10', 'T12']
Count: 7
Total amount: 5280.0
```

**Constraints**
- Use `&` and `|` with explicit parentheses (do not use Python `and`/`or`).
- Use `df.loc[mask, "tx_id"]` for clean selection.

<details><summary>Hint</summary>

`&` binds tighter than `|`, and both bind tighter than comparisons like `>` and `!=`. Always write `((df["amount"] > 500) & (df["country"] != "US")) | df["manual_review"]`.

</details>

---

## Problem 2 (Easy) — Inclusion & Exclusion Lists with `.isin()`

**Problem Statement**
Filter transactions where `category` is in `{"crypto", "luxury", "gaming"}` **AND** `country` is **not** in `{"US", "DE"}`. Print the resulting subset (`["tx_id", "category", "country", "amount"]`).

**Input**
```python
import pandas as pd

tx = pd.DataFrame({
    "tx_id": ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T12"],
    "category": ["grocery", "travel", "crypto", "gaming", "utility", "luxury", "travel", "crypto", "grocery", "luxury", "gaming", "travel"],
    "country": ["US", "FR", "US", "RU", "US", "UK", "DE", "SG", "US", "US", "CN", "JP"],
    "amount": [85.5, 640.0, 1250.0, 520.0, 140.0, 980.0, 310.0, 750.0, 42.0, 500.0, 180.0, 640.0],
})
```

**Expected Output**
```text
   tx_id category country  amount
3    T04   gaming      RU   520.0
5    T06   luxury      UK   980.0
7    T08   crypto      SG   750.0
10   T11   gaming      CN   180.0
```

**Constraints**
- Use `.isin()` and negated `~...isin()` — do not chain multiple `==` / `!=` checks.

<details><summary>Hint</summary>

`mask = df["category"].isin(high_risk_cats) & ~df["country"].isin(excluded_countries)`. Note that passing a `set` or `list` to `.isin()` works cleanly and uses fast hash lookups.

</details>

---

## Problem 3 (Easy) — Inclusive vs Exclusive Bounds with `.between()`

**Problem Statement**
Compare closed-interval vs open-interval filtering on `amount` between `180.0` and `640.0`:
1. `inclusive="both"` (includes `180.0` and `640.0`)
2. `inclusive="neither"` (strictly greater than `180.0` and strictly less than `640.0`)

Print the `tx_id` list and row count for each.

**Input**
```python
import pandas as pd

tx = pd.DataFrame({
    "tx_id": ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T12"],
    "amount": [85.5, 640.0, 1250.0, 520.0, 140.0, 980.0, 310.0, 750.0, 42.0, 500.0, 180.0, 640.0],
})
```

**Expected Output**
```text
both (6): ['T02', 'T04', 'T07', 'T10', 'T11', 'T12']
neither (3): ['T04', 'T07', 'T10']
```

**Constraints**
- Use `Series.between(180.0, 640.0, inclusive=...)` for both checks.

<details><summary>Hint</summary>

`inclusive` accepts `"both"`, `"neither"`, `"left"`, or `"right"` in Pandas 2.x/3.0 (the older boolean `inclusive=True/False` parameter was removed in Pandas 2.0!).

</details>

---

## Problem 4 (Easy) — Top-N / Bottom-N with Tie Preservation

**Problem Statement**
Using `.nlargest()` and `.nsmallest()` (without calling `sort_values()`):
1. Select the top `4` transactions by `amount` with `keep="all"` so ties at the cutoff (`640.0`) are preserved.
2. Select the bottom `2` transactions by `risk_score`.

**Input**
```python
import pandas as pd

tx = pd.DataFrame({
    "tx_id": ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T12"],
    "amount": [85.5, 640.0, 1250.0, 520.0, 140.0, 980.0, 310.0, 750.0, 42.0, 500.0, 180.0, 640.0],
    "risk_score": [0.12, 0.74, 0.91, 0.88, 0.05, 0.74, 0.35, 0.82, 0.08, 0.44, 0.61, 0.52],
})
```

**Expected Output**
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

**Constraints**
- Use `.nlargest(4, "amount", keep="all")` and `.nsmallest(2, "risk_score")`.

<details><summary>Hint</summary>

`nlargest`/`nsmallest` are faster than sorting the entire DataFrame when `n << len(df)` and explicitly document tie behavior via `keep` (`"first"`, `"last"`, or `"all"`).

</details>

---

## Problem 5 (Medium) — Dynamic `.query()` with `@vars` & Backticks

**Problem Statement**
Some legacy warehouse columns contain spaces and hyphens (`` `risk-score` ``, `` `is vip` ``). Using a **single `.query(...)` expression**, filter transactions where:
- `amount >= min_amt` (where `min_amt = 300.0`)
- `` `risk-score` >= min_risk `` (where `min_risk = 0.50`)
- `channel` is in `allowed_channels` (where `allowed_channels = ["card", "wire"]`)
- `` `is vip` `` is `False`

Return matching `tx_id`s.

**Input**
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
```

**Expected Output**
```text
Matched tx_ids: ['T02', 'T03', 'T04', 'T08', 'T12']
Count: 5
```

**Constraints**
- Must use `tx.query(...)` referencing local variables via `@`.
- Escape column names containing hyphens or spaces with backticks (`` `risk-score` ``, `` `is vip` ``).

<details><summary>Hint</summary>

Inside `.query()`, Python's `in` and `not` keywords work naturally:
``amount >= @min_amt and `risk-score` >= @min_risk and channel in @allowed_channels and not `is vip` ``.

</details>

---

## Problem 6 (Medium) — Pattern-Based Axis Selection with `.filter()`

**Problem Statement**
Given a wide cross-currency transaction table indexed by `tx_id`, use `.filter()` (no manual column lists!) to extract:
1. All columns ending with `"_flag"` using `regex=...`.
2. All columns containing `"_amt_"` using `like=...`.
3. Rows `["T02", "T04"]` using `axis=0` and `items=...`, combined with the `"_amt_"` columns.

**Input**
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
```

**Expected Output**
```text
*_flag columns: ['velocity_flag', 'geo_flag']
*_amt_* columns: ['usd_amt_gross', 'eur_amt_gross']
Subset T02/T04 amounts:
       usd_amt_gross  eur_amt_gross
tx_id                              
T02            250.0          230.0
T04             50.0           46.0
```

**Constraints**
- Notice `"flagged_by"` contains `"flag"` but does **not** end with `"_flag"` — your regex must exclude `"flagged_by"`!
- Use `.filter(regex=...)`, `.filter(like=...)`, and `.filter(items=..., axis=0)`.

<details><summary>Hint</summary>

Anchor the end of the column name with `$`: `regex=r"_flag$"`. And remember `.filter()` operates on **labels** (columns by default), never values!

</details>

---

## Problem 7 (Medium) — Type-Safe Feature Extraction with `.select_dtypes()`

**Problem Statement**
Feature pipelines must separate pure numeric features from booleans and text/categorical identifiers (remember `bool` is *not* included in `select_dtypes(include="number")` in Pandas, so verify explicitly!). Given `kyc_df`, extract:
1. Pure numeric columns (`include="number"`) and compute their column means (rounded to 2 decimals).
2. Boolean columns (`include="bool"`).
3. Text/categorical columns (`include=["object", "string", "category"]`) — portable across Pandas 2.2 and 3.0!

**Input**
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
```

**Expected Output**
```text
Numeric cols: ['age', 'tenure_mo']
Numeric means: {'age': 39.0, 'tenure_mo': 20.0}
Bool cols: ['is_verified']
Text/cat cols: ['acct_id', 'tier', 'country']
```

**Constraints**
- Use `.select_dtypes()` for all three groups; do not hard-code column names.
- Include both `"object"` and `"string"` alongside `"category"` so the code works identically on Pandas 2.2 and 3.0.

<details><summary>Hint</summary>

`df.select_dtypes(include="number")` selects integer and floating dtypes (including nullable `Int64`/`Float64`) while cleanly excluding `bool`.

</details>

---

## Problem 8 (Medium) — Multi-Column Dict Matching with `DataFrame.isin()`

**Problem Statement**
Pandas `DataFrame.isin(dict)` returns a boolean DataFrame matching each column against its own allowlist. Using `rules = {"status": ["settled", "flagged"], "channel": ["card", "wire"]}`:
1. Find `tx_id`s where **ALL** rule columns match (`all(axis=1)`).
2. Find `tx_id`s where **ANY** rule column matches (`any(axis=1)`).
*(Important: pass only the rule columns `df[list(rules)]` into `.isin(rules)` so unmatched columns don't turn into all-`False`!)*

**Input**
```python
import pandas as pd

tx = pd.DataFrame({
    "tx_id": ["M1", "M2", "M3", "M4", "M5"],
    "channel": ["card", "ach", "wire", "ach", "card"],
    "status": ["settled", "settled", "test", "reversed", "flagged"],
    "amount": [100.0, 200.0, 50.0, 300.0, 900.0],
})
rules = {"status": ["settled", "flagged"], "channel": ["card", "wire"]}
```

**Expected Output**
```text
ALL match tx_ids: ['M1', 'M5']
ANY match tx_ids: ['M1', 'M2', 'M3', 'M5']
```

**Constraints**
- Do **not** call `tx.isin(rules).all(axis=1)` directly on the full frame (that evaluates `tx_id` and `amount` as `False`!). Slice `tx[list(rules)].isin(rules)`.

<details><summary>Hint</summary>

Check `M4` (`ach`, `reversed`): neither matches so it's excluded from both `ALL` and `ANY`. `M2` (`ach`, `settled`) and `M3` (`wire`, `test`) each match exactly one rule.

</details>

---

## Problem 9 (Advanced) — NaN-Safe Fraud Triage Pipeline

**Problem Statement**
Build a NaN-safe fraud triage filter on `alerts`:
1. Compute `p10` and `p90` of `amount` across all rows (Pandas `.quantile()` ignores `NaN` by default).
2. Keep rows where **all** of the following hold:
   - `status` is NOT in `{"reversed", "test"}`
   - `tier` is in `{"gold", "platinum"}`
   - `amount` is within `[p10, p90]` inclusive **OR** `amount >= 1200.0` (note: `NaN` amounts MUST be excluded, not crash or sneak through!)
   - `risk_score >= 0.55` (note: `NaN` risk scores MUST be excluded!)
3. Return only `["id", "amount", "risk_score", "tier"]`, sorted by `risk_score` descending then `amount` descending.

**Input**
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
```

**Expected Output**
```text
p10=106.0, p90=1600.0
    id  amount  risk_score      tier
1   F2   850.0        0.85  platinum
6   F7  1500.0        0.72  platinum
5   F6   600.0        0.72      gold
9  F10   700.0        0.55  platinum
```

**Constraints**
- Use `.between(p10, p90, inclusive="both")` and explicit `.notna()` guards (safe even if nullable `Float64` with `pd.NA` were passed later, since `~pd.NA` raises or yields `<NA>`!).
- Sort with `sort_values(["risk_score", "amount"], ascending=[False, False])`.

<details><summary>Hint</summary>

With `float64`, `np.nan >= 0.55` evaluates to `False`, so it naturally drops `F3` and `F9`. Guarding with `.notna()` ensures the same logic won't break if someone upgrades the column to nullable `"Float64"` where comparisons return `<NA>`.

</details>

---

## Problem 10 (Advanced) — Boolean Filter Funnel Audit

**Problem Statement**
Analytics teams often need to explain *where* rows get dropped across chained business rules. Given the 4 named rules below on `tx` (12 rows), construct a funnel DataFrame with exact columns `["step", "step_pass_count", "cumulative_pass_count", "pct_remaining"]` (where `pct_remaining = round(cumulative / len(tx) * 100, 1)`), and print the final surviving `tx_id` list.

**Input**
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
```

**Expected Output**
```text
           step  step_pass_count  cumulative_pass_count  pct_remaining
0  not_rev_test               10                     10           83.3
1    amt_ge_100               10                      8           66.7
2  card_or_wire               10                      7           58.3
3   risk_ge_050                7                      6           50.0
Final tx_ids: ['T02', 'T03', 'T04', 'T06', 'T08', 'T12']
```

**Constraints**
- Combine masks iteratively with `&` starting from `pd.Series(True, index=tx.index)` (do not slice/copy the DataFrame 4 times).
- Notice `step_pass_count` evaluates each rule independently on all 12 rows, while `cumulative_pass_count` evaluates the running intersection.

<details><summary>Hint</summary>

Initialize `cum = pd.Series(True, index=tx.index)`. For each `(name, mask)` in `rules`, update `cum = cum & mask` and record `int(mask.sum())`, `int(cum.sum())`, and `round(cum.sum() / len(tx) * 100, 1)`.

</details>

---

[Check Solutions](./solutions/day_12_solutions.md)
