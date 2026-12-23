# Day 11 — Pandas Series/DataFrames, Inspection, Dtypes & In-Memory I/O

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Theme:** MLOps Experiment Logs & Model-Serving Telemetry
> **Difficulty Split:** 4 Easy · 4 Medium · 2 Advanced
> **Navigation:** ← Day 10 · [Day 12 →](./day_12.md)

**Rules for all problems today:**
- Write idiomatic **Pandas 2.2+ / 3.0** code (Copy-on-Write safe, zero chained assignment, no `inplace=True` chaining).
- Prefer modern nullable/specialized dtypes: `"string"` (`StringDtype`), `"Int64"`, and `pd.CategoricalDtype`.
- Every snippet is self-contained and runs offline using dict literals or `io.StringIO`.

---

## Problem 1 (Easy) — Named Series & Promotion to DataFrame

**Problem Statement**
Given a dictionary mapping ML model names to validation F1 scores, construct a named `pd.Series` (`name="val_f1"`) with index name `"model"`. Then report:
1. The Series `dtype`, best model name (via `.idxmax()`), best F1 score, and mean F1 score (rounded to 3 decimals).
2. A single-column DataFrame created via `.to_frame(name="val_f1")`, keeping `"model"` as the index name.

**Input**
```python
import pandas as pd

scores = {
    "logreg": 0.78,
    "rf": 0.84,
    "xgb": 0.89,
    "mlp": 0.86,
    "knn": 0.74,
}
```

**Expected Output**
```text
Series dtype: float64
Best model: xgb (0.89)
Mean F1: 0.822
DataFrame shape: (5, 1)
DataFrame columns: ['val_f1']
Index name: model
        val_f1
model         
logreg    0.78
rf        0.84
xgb       0.89
mlp       0.86
knn       0.74
```

**Constraints**
- Construct the Series directly from `scores` with `name="val_f1"`.
- Use `.idxmax()` and `.to_frame()` rather than manual Python loops or rebuilding a second dict.

<details><summary>Hint</summary>

Set `s.index.name = "model"` (or `s.rename_axis("model")`) before calling `s.to_frame(name="val_f1")`.

</details>

---

## Problem 2 (Easy) — Row-Oriented Experiment Runs with Sparse Keys

**Problem Statement**
Experiment logs often arrive as a list of dictionaries where optional metrics are omitted on failed or aborted runs. Build a DataFrame from `runs` preserving an explicit column order `["run_id", "model", "val_auc", "epochs", "notes"]`, then compute:
1. The DataFrame `shape`.
2. Per-row missing value count (`row_nulls`) as a Series indexed by `run_id`.

**Input**
```python
import pandas as pd

runs = [
    {"run_id": "R01", "model": "xgb", "val_auc": 0.91, "epochs": 120, "notes": "baseline"},
    {"run_id": "R02", "model": "lgbm", "val_auc": 0.93},
    {"run_id": "R03", "model": "mlp", "epochs": 40, "notes": "oom_aborted"},
    {"run_id": "R04", "model": "rf", "val_auc": 0.87, "epochs": 100},
]
col_order = ["run_id", "model", "val_auc", "epochs", "notes"]
```

**Expected Output**
```text
Shape: (4, 5)
Columns: ['run_id', 'model', 'val_auc', 'epochs', 'notes']
Row nulls by run_id:
run_id
R01    0
R02    2
R03    1
R04    1
dtype: int64
```

**Constraints**
- Pass `columns=col_order` directly to `pd.DataFrame(...)`.
- Compute row-wise missing counts vectorized with `.isna().sum(axis=1)` (no loops).

<details><summary>Hint</summary>

Use `df.set_index("run_id").isna().sum(axis=1)` so the resulting Series is cleanly indexed by `run_id`.

</details>

---

## Problem 3 (Easy) — Programmatic Inspection & Custom Percentiles

**Problem Statement**
For a 10-run inference telemetry table, inspect it programmatically:
1. Capture `df.info(buf=buf)` into an `io.StringIO` buffer and confirm it contains `"10 entries"` (do **not** print to stdout directly inside `info()`).
2. Extract custom summary percentiles `[0.1, 0.5, 0.9]` for numeric columns using `.describe(percentiles=...)`, rounded to 2 decimals.

**Input**
```python
import io
import pandas as pd

telemetry = pd.DataFrame({
    "model": ["m1", "m2", "m3", "m1", "m2", "m3", "m1", "m2", "m3", "m1"],
    "latency_ms": [18.0, 22.0, 25.0, 30.0, 35.0, 42.0, 50.0, 68.0, 95.0, 140.0],
    "cost_usd": [0.40, 0.55, 0.60, 0.75, 0.80, 1.10, 1.30, 1.60, 2.20, 3.70],
})
```

**Expected Output**
```text
info contains '10 entries': True
       latency_ms  cost_usd
count       10.00     10.00
mean        52.50      1.30
std         38.74      1.01
min         18.00      0.40
10%         21.60      0.54
50%         38.50      0.95
90%         99.50      2.35
max        140.00      3.70
```

**Constraints**
- Capture `.info()` output via `io.StringIO` (`buf.getvalue()`).
- Use `describe(percentiles=[0.1, 0.5, 0.9]).round(2)` — do not manually call `.quantile()` in a loop.

<details><summary>Hint</summary>

Remember `df.info()` prints to `sys.stdout` and returns `None`; pass `buf=buf` to redirect the text into your `StringIO` instance.

</details>

---

## Problem 4 (Easy) — In-Memory CSV Parsing with Custom NA & Dates

**Problem Statement**
Parse the raw experiment CSV below using `io.StringIO` and `pd.read_csv`:
- Treat `"NA"`, `"null"`, and `"-"` as missing values.
- Parse `run_date` as a datetime column (`datetime64[ns]` or `datetime64[us]` in Pandas 3.0).
- Set `run_id` as the DataFrame index.
- Report `shape`, whether `run_date` is a datetime dtype (`pd.api.types.is_datetime64_any_dtype`), and total missing cell count.

**Input**
```python
import io
import pandas as pd

raw_csv = """run_id,run_date,model,val_loss,gpu_hours
E101,2026-03-01,resnet50,0.42,1.5
E102,2026-03-02,vit_b16,NA,3.2
E103,2026-03-03,convnext,0.38,-
E104,2026-03-04,resnet50,null,1.4
E105,2026-03-05,vit_b16,0.35,2.9
"""
```

**Expected Output**
```text
Shape: (5, 4)
Index name: run_id
run_date is datetime: True
Total nulls: 3
Nulls per column: {'run_date': 0, 'model': 0, 'val_loss': 2, 'gpu_hours': 1}
val_loss mean: 0.3833
```

**Constraints**
- Do everything inside a single `pd.read_csv(...)` call (no post-hoc `replace()` or `to_datetime()`).
- Use `na_values=["NA", "null", "-"]`, `parse_dates=["run_date"]`, and `index_col="run_id"`.

<details><summary>Hint</summary>

`pd.api.types.is_datetime64_any_dtype(df["run_date"])` works cleanly across both Pandas 2.x (`ns`) and Pandas 3.0 (`us`/`s` resolution).

</details>

---

## Problem 5 (Medium) — Parsing JSONL Serving Logs & Flattening Nested Metrics

**Problem Statement**
Model-serving pipelines frequently emit **JSON Lines (JSONL)** logs with nested metric objects. Read `jsonl_logs` using `io.StringIO` and `pd.read_json(..., lines=True)`, flatten the nested `metrics` dictionary column with `pd.json_normalize()`, and concatenate it horizontally with the top-level `["req_id", "model", "status"]` columns (dropping the raw `metrics` dict column).

**Input**
```python
import io
import pandas as pd

jsonl_logs = """{"req_id": "Q1", "model": "llm-small", "status": 200, "metrics": {"latency_ms": 120, "tokens": 256}}
{"req_id": "Q2", "model": "llm-large", "status": 200, "metrics": {"latency_ms": 480, "tokens": 512}}
{"req_id": "Q3", "model": "llm-small", "status": 429, "metrics": {"latency_ms": 15, "tokens": 0}}
{"req_id": "Q4", "model": "llm-large", "status": 200, "metrics": {"latency_ms": 390, "tokens": 384}}
"""
```

**Expected Output**
```text
Shape: (4, 5)
Columns: ['req_id', 'model', 'status', 'latency_ms', 'tokens']
  req_id      model  status  latency_ms  tokens
0     Q1  llm-small     200         120     256
1     Q2  llm-large     200         480     512
2     Q3  llm-small     429          15       0
3     Q4  llm-large     200         390     384
Total tokens: 1152
```

**Constraints**
- Use `pd.read_json(io.StringIO(jsonl_logs), lines=True)` (do not manually parse lines with `json.loads`).
- Use `pd.json_normalize(...)` and `pd.concat(..., axis=1)` without mutating the original DataFrame via chained assignment.

<details><summary>Hint</summary>

Because `read_json(..., lines=True)` produces a default `RangeIndex(0, 4)`, `pd.json_normalize(raw["metrics"])` aligns cleanly on index for `pd.concat([raw.drop(columns=["metrics"]), metrics_df], axis=1)`.

</details>

---

## Problem 6 (Medium) — Modern Dtypes: `StringDtype`, `Int64` & Ordered `category`

**Problem Statement**
Convert the raw experiment registry below so that:
- `exp_name` uses `StringDtype` (`"string"`).
- `retry_count` uses nullable integer `"Int64"`.
- `priority` uses an **ordered** `CategoricalDtype` with order `["low", "medium", "high"]`.

Then filter rows where `priority > "medium"` and sort by `priority` descending, then `exp_name` ascending.

**Input**
```python
import pandas as pd

registry = pd.DataFrame({
    "exp_name": ["embed_v2", "rerank_v1", "rag_v3", "ocr_v1", "classify_v4"],
    "retry_count": [0, None, 2, 1, None],
    "priority": ["low", "high", "medium", "high", "low"],
})
```

**Expected Output**
```text
exp_name is StringDtype: True
retry_count dtype: Int64
priority ordered: True
priority categories: ['low', 'medium', 'high']
Rows with priority > 'medium':
    exp_name  retry_count priority
3     ocr_v1            1     high
1  rerank_v1         <NA>     high
```

**Constraints**
- Do **not** replace `None` in `retry_count` with `0` or convert to `float64` — preserve `<NA>` in `Int64`.
- Construct `pd.CategoricalDtype(categories=["low", "medium", "high"], ordered=True)` explicitly.
- Perform sorting/filtering without mutating `registry` in place.

<details><summary>Hint</summary>

Use `registry.astype({"exp_name": "string", "retry_count": "Int64", "priority": priority_dtype})`. On an ordered categorical, `df["priority"] > "medium"` performs ordinal comparison rather than alphabetical comparison.

</details>

---

## Problem 7 (Medium) — Nullable `Int64` Arithmetic vs `<NA>` Propagation

**Problem Statement**
An evaluation suite logs `passed` and `failed` test counts as nullable `"Int64"` columns (missing when a runner crashed). Compute:
1. `total = passed + failed` (must stay `"Int64"` with `<NA>` preserved where either input is `<NA>`).
2. `pass_rate = passed / total` (use nullable `"Float64"` semantics — verify dtype and `<NA>` count).
3. `total_filled` as non-nullable `"int64"` where `<NA>` becomes `0`.

**Input**
```python
import pandas as pd

eval_runs = pd.DataFrame({
    "suite": ["unit", "smoke", "safety", "latency"],
    "passed": pd.array([45, pd.NA, 18, 30], dtype="Int64"),
    "failed": pd.array([5, 2, pd.NA, 0], dtype="Int64"),
})
```

**Expected Output**
```text
total dtype: Int64
total null count: 2
pass_rate dtype: Float64
total_filled dtype: int64
     suite  passed  failed  total  pass_rate  total_filled
0     unit      45       5     50        0.9            50
1    smoke    <NA>       2   <NA>       <NA>             2
2   safety      18    <NA>   <NA>       <NA>            18
3  latency      30       0     30        1.0            30
```

**Constraints**
- Use `.assign(...)` for adding derived columns (CoW-safe).
- Note that dividing two `"Int64"` Series in Pandas automatically returns `"Float64"`.
- Convert `total_filled` using `.fillna(0).astype("int64")` (no `downcast=` deprecated args).

<details><summary>Hint</summary>

For `"smoke"`, `passed` is `<NA>` so `total = <NA> + 2` propagates `<NA>`. However, `fillna(0)` on each term **before** summing gives `0 + 2 = 2`! Wait: check the Expected Output carefully — `smoke` has `total_filled = 2` and `safety` has `total_filled = 18`. That comes from `passed.fillna(0) + failed.fillna(0)`, NOT `total.fillna(0)`!

</details>

---

## Problem 8 (Medium) — Numeric & Categorical Downcasting Memory Audit

**Problem Statement**
A serving log stores 8 rows with oversized default dtypes (`int64`, `float64`, and low-cardinality string column `region`). Optimize a copy with:
- `req_id` → `"int16"`
- `status_code` → `"int16"`
- `batch_size` → `"int8"`
- `latency_ms` → `"float32"`
- `region` → `"category"`

Report the exact memory (in bytes, `index=False`) of the **4 numeric columns** before and after downcasting, plus the percentage saved (rounded to 2 decimals), and verify `region` is `"category"`.

**Input**
```python
import pandas as pd

logs = pd.DataFrame({
    "req_id": pd.Series([1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008], dtype="int64"),
    "status_code": pd.Series([200, 200, 429, 200, 500, 200, 200, 400], dtype="int64"),
    "batch_size": pd.Series([1, 4, 8, 16, 2, 4, 32, 8], dtype="int64"),
    "latency_ms": pd.Series([12.5, 18.0, 42.5, 65.0, 90.5, 19.0, 110.0, 31.5], dtype="float64"),
    "region": ["us-east", "eu-west", "us-east", "ap-south", "us-east", "eu-west", "us-east", "ap-south"],
})
```

**Expected Output**
```text
Numeric bytes before: 256
Numeric bytes after: 72
Numeric bytes saved: 184 (71.88%)
region dtype is category: True
region codes dtype: int8
```

**Constraints**
- Compare `.select_dtypes(include="number").memory_usage(index=False).sum()` so results are identical across Python 3.10–3.13 and Pandas 2.2/3.0.
- Do not mutate `logs` directly; create `opt = logs.astype({...})`.

<details><summary>Hint</summary>

Each `int64`/`float64` column uses `8 * 8 = 64` bytes (4 columns → 256 bytes). After downcasting: `int16` (16B) + `int16` (16B) + `int8` (8B) + `float32` (32B) = 72 bytes. Inspect categorical codes with `opt["region"].cat.codes.dtype`.

</details>

---

## Problem 9 (Advanced) — Lossless CSV Round-Trip with Schema Re-Hydration

**Problem Statement**
CSV files strip all Pandas dtype metadata (`Int64` becomes `float64`, ordered `category` becomes string/`object`, `StringDtype` loses its type). Write the DataFrame `summary` to an in-memory CSV string via `io.StringIO` (`index=False`), then read it back so that the **exact schema** is restored:
- `exp_id` → `"string"`
- `tier` → ordered `CategoricalDtype(["bronze", "silver", "gold"], ordered=True)`
- `gpu_count` → `"Int64"`
- `f1_score` → `"float64"`

Verify equality using `pd.testing.assert_frame_equal(reloaded, summary, check_categorical=True)` (must pass with no exception!) and print the boolean result plus dtype summary.

**Input**
```python
import io
import pandas as pd

tier_dtype = pd.CategoricalDtype(categories=["bronze", "silver", "gold"], ordered=True)

summary = pd.DataFrame({
    "exp_id": pd.Series(["X01", "X02", "X03", "X04"], dtype="string"),
    "tier": pd.Series(["gold", "bronze", "silver", "gold"], dtype=tier_dtype),
    "gpu_count": pd.Series([8, pd.NA, 4, 16], dtype="Int64"),
    "f1_score": pd.Series([0.91, 0.76, 0.84, 0.93], dtype="float64"),
})
```

**Expected Output**
```text
Round-trip exact match: True
exp_id dtype is StringDtype: True
tier ordered: True
gpu_count dtype: Int64
f1_score dtype: float64
```

**Constraints**
- Pass the `dtype` dict directly to `pd.read_csv(...)` so columns are parsed with their target dtypes immediately.
- Do **not** modify `summary` during serialization or read-back.

<details><summary>Hint</summary>

Pandas `pd.read_csv(..., dtype={"exp_id": "string", "tier": tier_dtype, "gpu_count": "Int64", "f1_score": "float64"})` accepts `CategoricalDtype`, `"Int64"`, and `"string"` directly! Remember to call `buf.seek(0)` before reading from the same `StringIO` buffer (or pass `io.StringIO(buf.getvalue())`).

</details>

---

## Problem 10 (Advanced) — Defensive Schema Audit Helper

**Problem Statement**
Write a function `audit_schema(df: pd.DataFrame, required_cols: list[str]) -> pd.DataFrame`:
1. If any column in `required_cols` is missing from `df.columns`, raise a `ValueError` whose message lists the missing column names in sorted order (e.g., `"Missing required columns: ['col_a', 'col_b']"`).
2. Otherwise, return a DataFrame with one row per column in `df.columns` and exact columns:
   `["column", "dtype", "non_null", "null_count", "n_unique", "is_constant"]`
   where `n_unique` excludes nulls (`dropna=True`) and `is_constant` is `True` when `n_unique == 1`.

Run `audit_schema` on `metrics_df` twice: once with valid `required_cols = ["run_id", "val_auc"]`, and once with `["run_id", "missing_b", "missing_a"]` inside a `try/except ValueError` block.

**Input**
```python
import pandas as pd

metrics_df = pd.DataFrame({
    "run_id": ["R1", "R2", "R3", "R4"],
    "env": ["prod", "prod", "prod", "prod"],
    "val_auc": [0.88, 0.91, None, 0.91],
    "notes": [None, None, None, None],
})
```

**Expected Output**
```text
Happy-path audit:
    column    dtype  non_null  null_count  n_unique  is_constant
0   run_id   object         4           0         4        False
1      env   object         4           0         1         True
2  val_auc  float64         3           1         2        False
3    notes   object         0           4         0        False
Caught ValueError: Missing required columns: ['missing_a', 'missing_b']
```
*(Note: On Pandas 3.0 with string inference enabled, `dtype` for `run_id`/`env` displays as `str` instead of `object`.)*

**Constraints**
- Raise `ValueError` with the exact sorted missing-column list.
- Avoid `df.apply()` across columns; iterate lightly over column metadata or use vectorized Series summaries (`df.notna().sum()`, `df.isna().sum()`, `df.nunique(dropna=True)`).

<details><summary>Hint</summary>

Compute `missing = sorted(set(required_cols) - set(df.columns))`. For the audit frame, `non_null = df.notna().sum()`, `null_count = df.isna().sum()`, and `n_unique = df.nunique(dropna=True)` align cleanly on `df.columns`. Note that `notes` (all null) has `n_unique == 0`, so `is_constant` is `False`.

</details>

---

[Check Solutions](./solutions/day_11_solutions.md)
