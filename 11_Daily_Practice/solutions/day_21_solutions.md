# Day 21 Solutions — ML Data Preprocessing & Splits

> **Environment:** `scikit-learn>=1.6`, `pandas>=2.2`, `numpy>=2.0`  
> [← Back to Day 21 Problems](../day_21.md)

---

## Solution 1 — Sentinel Normalization, Deduplication & Constant-Column Drop

```python
import numpy as np
import pandas as pd

raw = pd.DataFrame({
    "customer_id": [101, 102, 102, 103, 104, 105],
    "age": [25, 34, 34, -999, 41, 29],
    "plan": ["free", "pro", "pro", "N/A", "basic", "?"],
    "region": ["APAC", "APAC", "APAC", "APAC", "APAC", "APAC"],
    "churn": [0, 1, 1, 0, 1, 0],
})

# 1. Replace sentinel missing values (returns a new DataFrame; raw is untouched)
df = raw.replace({"age": {-999: np.nan}, "plan": {"N/A": np.nan, "?": np.nan}})

# 2. Drop duplicate customer rows and reset index
df = df.drop_duplicates(subset=["customer_id"], keep="first").reset_index(drop=True)

# 3. Extract target y and drop ID + target from X
y = df["churn"].to_numpy(dtype=np.int64)  # [N]
X = df.drop(columns=["churn", "customer_id"])

# 4. Drop constant columns (on X_train only in production pipelines!)
dropped_constants = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
X = X.drop(columns=dropped_constants)

assert X.shape == (5, 2)
assert list(X.columns) == ["age", "plan"]
assert dropped_constants == ["region"]
assert X.isna().sum().to_dict() == {"age": 1, "plan": 2}
assert y.tolist() == [0, 1, 0, 1, 0] and y.dtype == np.int64
assert X.index.tolist() == [0, 1, 2, 3, 4]
print("Dropped constants:", dropped_constants)
print(X)
```

**Key Takeaway:** Always convert sentinel markers (`-999`, `"N/A"`, `"?"`) to `np.nan` before running missingness audits or imputers, and remove exact ingestion duplicates **before** splitting so duplicates never leak across train and test.

---

## Solution 2 — Stratified Train/Test Split on Imbalanced Fraud Data

```python
import numpy as np
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
X = rng.normal(size=(200, 5))
y = np.array([0] * 180 + [1] * 20, dtype=np.int64)
rng.shuffle(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

assert X_train.shape == (160, 5) and X_test.shape == (40, 5)
assert np.bincount(y_train).tolist() == [144, 16]
assert np.bincount(y_test).tolist() == [36, 4]
assert np.isclose(y_train.mean(), 0.10) and np.isclose(y_test.mean(), 0.10)
assert np.array_equal(X_train, X_train2) and np.array_equal(y_test, y_test2)
print("Train counts:", np.bincount(y_train), "| Test counts:", np.bincount(y_test))
```

**Key Takeaway:** For imbalanced classification, unstratified splits can randomly starve the test set of positives. Always pass `stratify=y` and a fixed `random_state` (note: stratification is incompatible with grouped or time-ordered splits).

---

## Solution 3 — Safe Pandas → NumPy Typed Handoff

```python
import numpy as np
import pandas as pd

df = pd.DataFrame({
    "user_id": [10, 20, 30, 40],
    "sessions": [5, 12, 3, 9],
    "avg_duration": [4.5, 11.2, 1.8, 7.6],
    "is_vip": [False, True, False, True],
    "retained": [0, 1, 0, 1],
})
feature_cols = ["sessions", "avg_duration", "is_vip"]

X = np.ascontiguousarray(df[feature_cols].to_numpy(dtype=np.float64))  # [N, D]
y = df["retained"].to_numpy(dtype=np.int64)                            # [N]

assert X.shape == (4, 3)
assert X.dtype == np.float64 and X.dtype != object
assert X.flags["C_CONTIGUOUS"] is True
assert y.shape == (4,) and y.dtype == np.int64
assert X[1].tolist() == [12.0, 11.2, 1.0]
print("X:\n", X, "\ndtype:", X.dtype, "C-contiguous:", X.flags["C_CONTIGUOUS"])
```

**Key Takeaway:** Legacy `.values` silently produces `object` arrays on mixed-dtype DataFrames and offers no dtype guarantee. Explicit `.to_numpy(dtype=np.float64)` + `np.ascontiguousarray` avoids slow Fortran-order copies in downstream C/CUDA kernels.

---

## Solution 4 — Leakage-Free `SimpleImputer(add_indicator=True)`

```python
import numpy as np
from sklearn.impute import SimpleImputer

X_train = np.array([
    [10.0, 100.0],
    [20.0, np.nan],
    [30.0, 200.0],
    [np.nan, 300.0],
    [40.0, np.nan],
])
X_test = np.array([
    [np.nan, 9999.0],
    [10000.0, np.nan],
])

imp = SimpleImputer(strategy="median", add_indicator=True)
X_train_imp = imp.fit_transform(X_train)  # [5, 4] — fits medians on train ONLY
X_test_imp = imp.transform(X_test)        # [2, 4] — applies train medians

expected_test = np.array([
    [25.0, 9999.0, 1.0, 0.0],
    [10000.0, 200.0, 0.0, 1.0],
])
assert imp.statistics_.tolist() == [25.0, 200.0]
assert X_train_imp.shape == (5, 4) and X_test_imp.shape == (2, 4)
assert np.allclose(X_test_imp, expected_test)
assert not np.isnan(X_train_imp).any() and not np.isnan(X_test_imp).any()
assert imp.get_feature_names_out(["f0", "f1"]).tolist() == [
    "f0", "f1", "missingindicator_f0", "missingindicator_f1"
]
print("Learned train medians:", imp.statistics_)
print("X_test_imp:\n", X_test_imp)
```

**Leakage Takeaway:** Fitting `SimpleImputer` before `train_test_split` leaks test distribution extremes (here `9999.0` and `10000.0`) into training medians. Adding indicators (`add_indicator=True`) preserves *informative missingness* (MNAR/MAR signals).

---

## Solution 5 — Schema-Safe `MissingIndicator` (`features="all"` vs `"missing-only"`)

```python
import numpy as np
from sklearn.impute import MissingIndicator

X_train = np.array([
    [1.0, 10.0, 100.0],
    [2.0, np.nan, 200.0],
    [3.0, 30.0, 300.0],
])
X_test = np.array([
    [np.nan, 40.0, 400.0],
    [5.0, np.nan, 500.0],
])

# 1. Strict mode catches unexpected missingness in production
strict_ind = MissingIndicator(features="missing-only", error_on_new=True)
train_strict = strict_ind.fit_transform(X_train)  # [3, 1]
raised_value_error = False
try:
    strict_ind.transform(X_test)
except ValueError:
    raised_value_error = True

# 2. Schema-safe mode locks output width to all 3 columns
safe_ind = MissingIndicator(features="all")
train_safe = safe_ind.fit_transform(X_train)  # [3, 3]
test_safe = safe_ind.transform(X_test)        # [2, 3]

assert train_strict.shape == (3, 1)
assert raised_value_error is True
assert train_safe.shape == (3, 3) and test_safe.shape == (2, 3)
assert test_safe.astype(int).tolist() == [[1, 0, 0], [0, 1, 0]]
print("Strict raised ValueError:", raised_value_error)
print("Safe test indicators:\n", test_safe.astype(int))
```

**Production Takeaway:** In serving pipelines, a column with zero missing values during training can suddenly receive `NaN`s after an upstream schema outage. `features="all"` guarantees fixed column width; `error_on_new=True` acts as an automated data-drift alarm when you want to fail loudly.

---

## Solution 6 — Train-Only IQR Clipping (Winsorizer)

```python
import numpy as np

def iqr_clip_train_test(
    train_col: np.ndarray,
    test_col: np.ndarray,
    factor: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    q1, q3 = np.percentile(train_col, [25, 75])
    iqr = float(q3 - q1)
    lower = float(q1 - factor * iqr)
    upper = float(q3 + factor * iqr)
    return (
        np.clip(train_col, lower, upper),
        np.clip(test_col, lower, upper),
        lower,
        upper,
    )

train_col = np.array([10.0, 12.0, 12.0, 13.0, 14.0, 15.0, 16.0, 18.0, 19.0, 20.0])
test_col = np.array([-5.0, 12.0, 15.0, 26.0, 100.0])

train_clipped, test_clipped, lower, upper = iqr_clip_train_test(train_col, test_col)

assert np.isclose(lower, 4.375) and np.isclose(upper, 25.375)
assert np.allclose(train_clipped, train_col)
assert np.allclose(test_clipped, [4.375, 12.0, 15.0, 25.375, 25.375])
assert len(test_clipped) == 5
print(f"Fences: [{lower}, {upper}] | Clipped test: {test_clipped.tolist()}")
```

**Leakage Takeaway:** Quartiles are `q1 = 12.25`, `q3 = 17.5`, `iqr = 5.25` → fences `[4.375, 25.375]`. Computing fences on the combined dataset lets test spike `100.0` shift the upper fence outward and leaks test scale into training.

---

## Solution 7 — Deterministic 3-Way Stratified Split (70 / 15 / 15)

```python
import numpy as np
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(7)
X = rng.normal(size=(200, 4))
y = np.array([0] * 100 + [1] * 60 + [2] * 40, dtype=np.int64)
idx = np.arange(len(y))
rng.shuffle(y)

# Step 1: 70% train / 30% temp
X_train, X_temp, y_train, y_temp, idx_train, idx_temp = train_test_split(
    X, y, idx, test_size=0.30, stratify=y, random_state=42
)
# Step 2: Split 30% temp in half -> 15% val / 15% test
X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split(
    X_temp, y_temp, idx_temp, test_size=0.50, stratify=y_temp, random_state=42
)

s_tr, s_va, s_te = set(idx_train), set(idx_val), set(idx_test)
assert len(s_tr) == 140 and len(s_va) == 30 and len(s_te) == 30
assert np.bincount(y_train).tolist() == [70, 42, 28]
assert np.bincount(y_val).tolist() == [15, 9, 6]
assert np.bincount(y_test).tolist() == [15, 9, 6]
assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)
assert (s_tr | s_va | s_te) == set(range(200))
print("Class counts -> train:", np.bincount(y_train), "val:", np.bincount(y_val), "test:", np.bincount(y_test))
```

**Key Takeaway:** Keep `test` completely locked away during model selection and threshold tuning; use `val` for early stopping, hyperparameter comparison, and decision-threshold selection.

---

## Solution 8 — Patient-Leakage Guard with `GroupKFold`

```python
import numpy as np
from sklearn.model_selection import GroupKFold

rng = np.random.default_rng(123)
patients = np.repeat(np.arange(6), 5)  # 6 patients x 5 visits = 30 rows
X = rng.normal(size=(30, 4))
y = (rng.random(30) > 0.6).astype(np.int64)

gkf = GroupKFold(n_splits=3)
all_val: list[int] = []

for fold, (tr, va) in enumerate(gkf.split(X, y, groups=patients)):
    tr_patients = set(patients[tr])
    va_patients = set(patients[va])
    assert len(tr) == 20 and len(va) == 10
    assert len(tr_patients) == 4 and len(va_patients) == 2
    assert tr_patients.isdisjoint(va_patients), f"Leakage in fold {fold}!"
    all_val.extend(va.tolist())
    print(f"Fold {fold}: val patients = {sorted(va_patients)}, rows = {len(va)}")

assert sorted(all_val) == list(range(30))
```

**Leakage Takeaway:** Whenever multiple rows share an entity (patient, customer, store, document, device), random K-fold inflates CV scores dramatically because the model effectively sees the test entity during training.

---

## Solution 9 — Imbalanced Grouped CV with `StratifiedGroupKFold`

```python
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

rng = np.random.default_rng(99)
users = np.repeat(np.arange(12), 5)  # 12 users x 5 txns = 60 rows
X = rng.normal(size=(60, 6))
y = np.zeros(60, dtype=np.int64)
for u in range(0, 12, 2):
    y[u * 5 : u * 5 + 2] = 1

# Compare naive StratifiedKFold (leaks users!)
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
skf_overlap_folds = sum(
    len(set(users[tr]) & set(users[va])) > 0
    for tr, va in skf.split(X, y)
)

# Proper StratifiedGroupKFold (zero user overlap + balanced positives)
sgkf = StratifiedGroupKFold(n_splits=3)
sgkf_overlap_folds = 0
val_pos_counts: list[int] = []
all_val: list[int] = []

for fold, (tr, va) in enumerate(sgkf.split(X, y, groups=users)):
    if set(users[tr]) & set(users[va]):
        sgkf_overlap_folds += 1
    assert len(set(users[va])) == 4 and len(va) == 20
    val_pos_counts.append(int(y[va].sum()))
    all_val.extend(va.tolist())

assert skf_overlap_folds > 0
assert sgkf_overlap_folds == 0
assert val_pos_counts == [4, 4, 4]
assert sorted(all_val) == list(range(60))
print(f"SKF leaking folds: {skf_overlap_folds}/3 | SGKF leaking folds: {sgkf_overlap_folds}/3")
print("SGKF val positive counts:", val_pos_counts)
```

**Key Takeaway:** `StratifiedGroupKFold` is the default choice when you have **both** entity grouping (users/patients/accounts) **and** imbalanced classes. Plain `GroupKFold` can accidentally put all positive events into one fold.

---

## Solution 10 — Purged Forecasting Splits with `TimeSeriesSplit(gap=...)`

```python
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

timestamps = np.arange(30)
X = np.column_stack([timestamps, np.sin(2 * np.pi * timestamps / 24)])
y = 100.0 + 0.5 * timestamps

tscv = TimeSeriesSplit(n_splits=4, test_size=4, gap=2)
expected_bounds = [
    ((0, 11), (14, 17)),
    ((0, 15), (18, 21)),
    ((0, 19), (22, 25)),
    ((0, 23), (26, 29)),
]

for fold, (tr, te) in enumerate(tscv.split(X)):
    exp_tr, exp_te = expected_bounds[fold]
    assert (int(tr.min()), int(tr.max())) == exp_tr
    assert (int(te.min()), int(te.max())) == exp_te
    assert tr.max() < te.min()
    assert int(te.min() - tr.max() - 1) == 2
    print(f"Fold {fold}: train=[{tr.min()}..{tr.max()}] (len={len(tr)}), "
          f"gap={te.min() - tr.max() - 1}, test=[{te.min()}..{te.max()}] (len={len(te)})")
```

**Leakage Takeaway:** Even without shuffling, forecasting labels built from future windows (`t+1..t+h`) or overlapping rolling features leak across the train/test boundary. Setting `gap` to at least the label horizon enforces clean temporal separation.

---

[← Back to Day 21 Problems](../day_21.md) · [30-Day Index](../README.md) · [Day 22 Problems →](../day_22.md)
