# Day 11 — Solutions

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Back to Problems:** [Day 11 Problems](../day_11.md)

---

## Solution 1 — Named Series & Promotion to DataFrame

```python
import pandas as pd

scores = {
    "logreg": 0.78,
    "rf": 0.84,
    "xgb": 0.89,
    "mlp": 0.86,
    "knn": 0.74,
}

s = pd.Series(scores, name="val_f1").rename_axis("model")
best_model = s.idxmax()
df = s.to_frame(name="val_f1")

print(f"Series dtype: {s.dtype}")
print(f"Best model: {best_model} ({s.loc[best_model]})")
print(f"Mean F1: {s.mean():.3f}")
print(f"DataFrame shape: {df.shape}")
print(f"DataFrame columns: {df.columns.tolist()}")
print(f"Index name: {df.index.name}")
print(df)
```

**Output:**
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

**Explanation & Takeaway:** `rename_axis("model")` returns a new Series without mutating in place, and `.to_frame(name="val_f1")` preserves the index name. **Gotcha:** `idxmax()` returns only the *first* index label on ties — use `s[s == s.max()].index` if you need all tied winners.

---

## Solution 2 — Row-Oriented Experiment Runs with Sparse Keys

```python
import pandas as pd

runs = [
    {"run_id": "R01", "model": "xgb", "val_auc": 0.91, "epochs": 120, "notes": "baseline"},
    {"run_id": "R02", "model": "lgbm", "val_auc": 0.93},
    {"run_id": "R03", "model": "mlp", "epochs": 40, "notes": "oom_aborted"},
    {"run_id": "R04", "model": "rf", "val_auc": 0.87, "epochs": 100},
]
col_order = ["run_id", "model", "val_auc", "epochs", "notes"]

df = pd.DataFrame(runs, columns=col_order)
row_nulls = df.set_index("run_id").isna().sum(axis=1)

print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print("Row nulls by run_id:")
print(row_nulls)
```

**Output:**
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

**Explanation & Takeaway:** Passing `columns=col_order` locks column ordering and safely inserts missing columns filled with `NaN` if no dict contained a key. Setting `run_id` as the index before `.isna().sum(axis=1)` produces a directly labeled Series.

---

## Solution 3 — Programmatic Inspection & Custom Percentiles

```python
import io
import pandas as pd

telemetry = pd.DataFrame({
    "model": ["m1", "m2", "m3", "m1", "m2", "m3", "m1", "m2", "m3", "m1"],
    "latency_ms": [18.0, 22.0, 25.0, 30.0, 35.0, 42.0, 50.0, 68.0, 95.0, 140.0],
    "cost_usd": [0.40, 0.55, 0.60, 0.75, 0.80, 1.10, 1.30, 1.60, 2.20, 3.70],
})

buf = io.StringIO()
telemetry.info(buf=buf)
info_text = buf.getvalue()

stats = telemetry.describe(percentiles=[0.1, 0.5, 0.9]).round(2)

print(f"info contains '10 entries': {'10 entries' in info_text}")
print(stats)
```

**Output:**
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

**Explanation & Takeaway:** `info(buf=buf)` is ideal for structured logging or automated data-quality assertions. **Gotcha:** `describe()` omits `50%` only if you omit `0.5`—actually Pandas always includes `50%` even if not listed, and automatically uses `ddof=1` (sample standard deviation).

---

## Solution 4 — In-Memory CSV Parsing with Custom NA & Dates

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

df = pd.read_csv(
    io.StringIO(raw_csv),
    na_values=["NA", "null", "-"],
    parse_dates=["run_date"],
    index_col="run_id",
)

print(f"Shape: {df.shape}")
print(f"Index name: {df.index.name}")
print(f"run_date is datetime: {pd.api.types.is_datetime64_any_dtype(df['run_date'])}")
print(f"Total nulls: {int(df.isna().sum().sum())}")
print(f"Nulls per column: {df.isna().sum().to_dict()}")
print(f"val_loss mean: {df['val_loss'].mean():.4f}")
```

**Output:**
```text
Shape: (5, 4)
Index name: run_id
run_date is datetime: True
Total nulls: 3
Nulls per column: {'run_date': 0, 'model': 0, 'val_loss': 2, 'gpu_hours': 1}
val_loss mean: 0.3833
```

**Explanation & Takeaway:** Handling sentinels, date parsing, and index selection inside `pd.read_csv` lets the parser infer numeric dtypes (`float64`) on the first pass instead of falling back to `object`. **Gotcha:** Note `na_values` extends Pandas' default NA tokens (`""`, `"NaN"`, etc.); pass `keep_default_na=False` only when strings like `"NA"` or `"None"` are valid domain codes (e.g., North America).

---

## Solution 5 — Parsing JSONL Serving Logs & Flattening Nested Metrics

```python
import io
import pandas as pd

jsonl_logs = """{"req_id": "Q1", "model": "llm-small", "status": 200, "metrics": {"latency_ms": 120, "tokens": 256}}
{"req_id": "Q2", "model": "llm-large", "status": 200, "metrics": {"latency_ms": 480, "tokens": 512}}
{"req_id": "Q3", "model": "llm-small", "status": 429, "metrics": {"latency_ms": 15, "tokens": 0}}
{"req_id": "Q4", "model": "llm-large", "status": 200, "metrics": {"latency_ms": 390, "tokens": 384}}
"""

raw = pd.read_json(io.StringIO(jsonl_logs), lines=True)
metrics_df = pd.json_normalize(raw["metrics"])
df = pd.concat([raw.drop(columns=["metrics"]), metrics_df], axis=1)

print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(df)
print(f"Total tokens: {int(df['tokens'].sum())}")
```

**Output:**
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

**Explanation & Takeaway:** `lines=True` streams newline-delimited JSON directly into a DataFrame, and `pd.json_normalize()` flattens nested dicts into columnar features. **Gotcha:** If `raw` had a non-default index (after filtering), pass `metrics_df.set_axis(raw.index)` before `pd.concat(..., axis=1)` to avoid misaligned rows filled with `NaN`.

---

## Solution 6 — Modern Dtypes: `StringDtype`, `Int64` & Ordered `category`

```python
import pandas as pd

registry = pd.DataFrame({
    "exp_name": ["embed_v2", "rerank_v1", "rag_v3", "ocr_v1", "classify_v4"],
    "retry_count": [0, None, 2, 1, None],
    "priority": ["low", "high", "medium", "high", "low"],
})

priority_dtype = pd.CategoricalDtype(categories=["low", "medium", "high"], ordered=True)

typed = registry.astype({
    "exp_name": "string",
    "retry_count": "Int64",
    "priority": priority_dtype,
})

urgent = (
    typed.loc[typed["priority"] > "medium"]
    .sort_values(by=["priority", "exp_name"], ascending=[False, True])
)

print(f"exp_name is StringDtype: {isinstance(typed['exp_name'].dtype, pd.StringDtype)}")
print(f"retry_count dtype: {typed['retry_count'].dtype}")
print(f"priority ordered: {typed['priority'].cat.ordered}")
print(f"priority categories: {typed['priority'].cat.categories.tolist()}")
print("Rows with priority > 'medium':")
print(urgent)
```

**Output:**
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

**Explanation & Takeaway:** Ordered `CategoricalDtype` enables meaningful ordinal comparisons (`"high" > "medium" > "low"`) instead of lexicographical sorting (`"high" < "low" < "medium"`). **Gotcha:** Note `"Int64"` (capital `I`, nullable extension dtype) vs `"int64"` (lowercase, NumPy — cannot hold `pd.NA`).

---

## Solution 7 — Nullable `Int64` Arithmetic vs `<NA>` Propagation

```python
import pandas as pd

eval_runs = pd.DataFrame({
    "suite": ["unit", "smoke", "safety", "latency"],
    "passed": pd.array([45, pd.NA, 18, 30], dtype="Int64"),
    "failed": pd.array([5, 2, pd.NA, 0], dtype="Int64"),
})

out = eval_runs.assign(
    total=lambda d: d["passed"] + d["failed"],
    pass_rate=lambda d: d["passed"] / d["total"],
    total_filled=lambda d: (d["passed"].fillna(0) + d["failed"].fillna(0)).astype("int64"),
)

print(f"total dtype: {out['total'].dtype}")
print(f"total null count: {int(out['total'].isna().sum())}")
print(f"pass_rate dtype: {out['pass_rate'].dtype}")
print(f"total_filled dtype: {out['total_filled'].dtype}")
print(out)
```

**Output:**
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

**Explanation & Takeaway:** Nullable arithmetic follows Kleene/SQL three-valued null propagation (`<NA> + 2 == <NA>`). When you want missing counts treated as `0` for a total, call `.fillna(0)` *before* adding so partial known counts (`2`, `18`) are preserved rather than wiped to `0`.

---

## Solution 8 — Numeric & Categorical Downcasting Memory Audit

```python
import pandas as pd

logs = pd.DataFrame({
    "req_id": pd.Series([1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008], dtype="int64"),
    "status_code": pd.Series([200, 200, 429, 200, 500, 200, 200, 400], dtype="int64"),
    "batch_size": pd.Series([1, 4, 8, 16, 2, 4, 32, 8], dtype="int64"),
    "latency_ms": pd.Series([12.5, 18.0, 42.5, 65.0, 90.5, 19.0, 110.0, 31.5], dtype="float64"),
    "region": ["us-east", "eu-west", "us-east", "ap-south", "us-east", "eu-west", "us-east", "ap-south"],
})

opt = logs.astype({
    "req_id": "int16",
    "status_code": "int16",
    "batch_size": "int8",
    "latency_ms": "float32",
    "region": "category",
})

bytes_before = int(logs.select_dtypes(include="number").memory_usage(index=False).sum())
bytes_after = int(opt.select_dtypes(include="number").memory_usage(index=False).sum())
bytes_saved = bytes_before - bytes_after
pct_saved = bytes_saved / bytes_before * 100

print(f"Numeric bytes before: {bytes_before}")
print(f"Numeric bytes after: {bytes_after}")
print(f"Numeric bytes saved: {bytes_saved} ({pct_saved:.2f}%)")
print(f"region dtype is category: {isinstance(opt['region'].dtype, pd.CategoricalDtype)}")
print(f"region codes dtype: {opt['region'].cat.codes.dtype}")
```

**Output:**
```text
Numeric bytes before: 256
Numeric bytes after: 72
Numeric bytes saved: 184 (71.88%)
region dtype is category: True
region codes dtype: int8
```

**Explanation & Takeaway:** Checking value ranges before downcasting saves ~72% on numeric columns immediately. **Gotcha:** Verify bounds (`int8`: -128..127, `int16`: -32,768..32,767) — silent integer wrap-around occurs in NumPy/Pandas if a future batch exceeds the chosen bit width!

---

## Solution 9 — Lossless CSV Round-Trip with Schema Re-Hydration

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

buf = io.StringIO()
summary.to_csv(buf, index=False)
buf.seek(0)

reloaded = pd.read_csv(
    buf,
    dtype={
        "exp_id": "string",
        "tier": tier_dtype,
        "gpu_count": "Int64",
        "f1_score": "float64",
    },
)

pd.testing.assert_frame_equal(reloaded, summary, check_categorical=True)

print("Round-trip exact match: True")
print(f"exp_id dtype is StringDtype: {isinstance(reloaded['exp_id'].dtype, pd.StringDtype)}")
print(f"tier ordered: {reloaded['tier'].cat.ordered}")
print(f"gpu_count dtype: {reloaded['gpu_count'].dtype}")
print(f"f1_score dtype: {reloaded['f1_score'].dtype}")
```

**Output:**
```text
Round-trip exact match: True
exp_id dtype is StringDtype: True
tier ordered: True
gpu_count dtype: Int64
f1_score dtype: float64
```

**Explanation & Takeaway:** Passing the schema dict directly to `pd.read_csv(..., dtype=...)` avoids losing nullable integers or categorical ordering across CSV serialization. **Gotcha:** For production pipelines where Parquet is available (`to_parquet`/`read_parquet`), Parquet stores schema metadata natively—CSV does not.

---

## Solution 10 — Defensive Schema Audit Helper

```python
import pandas as pd


def audit_schema(df: pd.DataFrame, required_cols: list[str]) -> pd.DataFrame:
    missing = sorted(set(required_cols) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    non_null = df.notna().sum()
    null_count = df.isna().sum()
    n_unique = df.nunique(dropna=True)

    return pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).to_numpy(),
        "non_null": non_null.to_numpy(),
        "null_count": null_count.to_numpy(),
        "n_unique": n_unique.to_numpy(),
        "is_constant": (n_unique == 1).to_numpy(),
    })


metrics_df = pd.DataFrame({
    "run_id": ["R1", "R2", "R3", "R4"],
    "env": ["prod", "prod", "prod", "prod"],
    "val_auc": [0.88, 0.91, None, 0.91],
    "notes": [None, None, None, None],
})

print("Happy-path audit:")
print(audit_schema(metrics_df, ["run_id", "val_auc"]))

try:
    audit_schema(metrics_df, ["run_id", "missing_b", "missing_a"])
except ValueError as exc:
    print(f"Caught ValueError: {exc}")
```

**Output:**
```text
Happy-path audit:
    column    dtype  non_null  null_count  n_unique  is_constant
0   run_id   object         4           0         4        False
1      env   object         4           0         1         True
2  val_auc  float64         3           1         2        False
3    notes   object         0           4         0        False
Caught ValueError: Missing required columns: ['missing_a', 'missing_b']
```

**Explanation & Takeaway:** Computing `notna().sum()`, `isna().sum()`, and `nunique(dropna=True)` vectorized across the whole frame keeps schema checks fast even on wide feature tables. Calling `.to_numpy()` avoids index mismatch when building the summary table with a clean `RangeIndex`. **Gotcha:** An all-null column has `n_unique == 0`, so checking `n_unique == 1` distinguishes true constants from completely empty columns.
