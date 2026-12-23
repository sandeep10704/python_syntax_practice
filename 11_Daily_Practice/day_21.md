# Day 21 — ML Data Preprocessing & Splits

> **Environment:** `scikit-learn>=1.6`, `pandas>=2.2`, `numpy>=2.0` (Python 3.11+ recommended)  
> **Target Time:** 30–45 min · **Difficulty:** 3 Easy / 4 Medium / 3 Advanced  
> **Focus:** Leakage-free imputation, `MissingIndicator`, train-only IQR clipping, stratified splits, 3-way splits, `GroupKFold`, `StratifiedGroupKFold`, `TimeSeriesSplit(gap=...)`, Pandas → NumPy handoff

> **No spoilers:** Attempt all 10 problems cold before opening any hint or solution.

---

## Problem 1 (Easy) — Sentinel Normalization, Deduplication & Constant-Column Drop

### Problem Statement
An ingestion pipeline exported customer churn records containing sentinel missing values (`-999` for `age`, `"N/A"` and `"?"` for `plan`), a duplicate customer record, an identifier column (`customer_id`), a constant column (`region`), and the binary target (`churn`). Clean the table for downstream ML preprocessing:
1. Replace sentinel markers with `np.nan`.
2. Deduplicate on `customer_id`, keeping the first occurrence, and reset the index.
3. Separate target `y` (`churn`) and drop `customer_id` and `churn` from `X`.
4. Identify and drop constant columns (where `nunique(dropna=False) <= 1`).

### Input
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
```

### Expected Output
- `X.shape == (5, 2)` with columns `["age", "plan"]`
- `dropped_constants == ["region"]`
- `X.isna().sum().to_dict() == {"age": 1, "plan": 2}`
- `y.tolist() == [0, 1, 0, 1, 0]` and `y.dtype == np.int64`
- `X.index.tolist() == [0, 1, 2, 3, 4]`

### Constraints
- Do not modify `raw` in place.
- Normalize sentinels before counting missing values or checking constants.
- Convert `y` using `.to_numpy(dtype=np.int64)` (not legacy `.values`).
- Note: On a real dataset, constant-column detection must run **after** splitting, using `X_train` only.

<details><summary>Hint</summary>

Pass a nested dict to `raw.replace({"age": {-999: np.nan}, "plan": {"N/A": np.nan, "?": np.nan}})`, then call `.drop_duplicates(subset=["customer_id"], keep="first").reset_index(drop=True)`. Check `X[c].nunique(dropna=False) <= 1`.

</details>

---

## Problem 2 (Easy) — Stratified Train/Test Split on Imbalanced Fraud Data

### Problem Statement
You have a 200-transaction binary fraud dataset where exactly 10% of rows (`20` rows) are fraudulent (`y = 1`). Create a reproducible 80/20 train/test split that preserves the exact fraud prevalence in both splits.

### Input
```python
import numpy as np
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
X = rng.normal(size=(200, 5))
y = np.array([0] * 180 + [1] * 20, dtype=np.int64)
rng.shuffle(y)
```

### Expected Output
- `X_train.shape == (160, 5)`, `X_test.shape == (40, 5)`
- `y_train` counts: `144` zeros and `16` ones (`y_train.mean() == 0.10`)
- `y_test` counts: `36` zeros and `4` ones (`y_test.mean() == 0.10`)
- Calling the split twice yields identical arrays (`np.array_equal`).

### Constraints
- Use `sklearn.model_selection.train_test_split` with `test_size=0.2`, `stratify=y`, and `random_state=42`.
- Do not write a manual shuffling or slicing loop.

<details><summary>Hint</summary>

Pass `stratify=y` directly into `train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)`. Verify counts with `np.bincount(y_train)`.

</details>

---

## Problem 3 (Easy) — Safe Pandas → NumPy Typed Handoff

### Problem Statement
Given a cleaned Pandas DataFrame containing numeric features (`int64` and `float64`), an identifier column, and a binary target column, extract a C-contiguous `float64` feature matrix `X` and a 1D `int64` target vector `y` suitable for downstream scikit-learn/PyTorch routines.

### Input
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
```

### Expected Output
- `X.shape == (4, 3)`, `X.dtype == np.float64`, `X.flags["C_CONTIGUOUS"] is True`
- `y.shape == (4,)`, `y.dtype == np.int64`
- `X[1].tolist() == [12.0, 11.2, 1.0]`
- `X.dtype != object` and `"user_id"` / `"retained"` are excluded.

### Constraints
- Use `.to_numpy(dtype=...)` (not `.values` or `np.array(df)`).
- Ensure `X` is C-contiguous via `np.ascontiguousarray(...)` or verify `X.flags["C_CONTIGUOUS"]`.
- Preserve `feature_cols` ordering exactly.

<details><summary>Hint</summary>

`df[feature_cols].to_numpy(dtype=np.float64)` automatically casts numeric and boolean columns to `float64`. Use `np.ascontiguousarray(...)` if your DataFrame column ordering might produce Fortran-contiguous memory (note: Pandas often stores columns block-by-block in Fortran order!).

</details>

---

## Problem 4 (Medium) — Leakage-Free `SimpleImputer(add_indicator=True)`

### Problem Statement
You receive pre-split numeric training and test matrices containing `np.nan` values. The test matrix has extreme values in one column that **must not** pollute the imputation statistic. Impute missing values using **train-only medians** and append binary missingness indicator columns so a downstream model can learn whether a value was missing.

### Input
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
```

### Expected Output
- Learned train medians: `imp.statistics_.tolist() == [25.0, 200.0]`
- `X_train_imp.shape == (5, 4)` and `X_test_imp.shape == (2, 4)`
- `X_test_imp` equals:
  ```text
  [[   25.  9999.     1.     0.]
   [10000.   200.     0.     1.]]
  ```
- Zero `NaN`s remain in `X_train_imp` or `X_test_imp`.
- `imp.get_feature_names_out(["f0", "f1"]).tolist() == ["f0", "f1", "missingindicator_f0", "missingindicator_f1"]`

### Constraints
- Use `sklearn.impute.SimpleImputer(strategy="median", add_indicator=True)`.
- Fit strictly on `X_train` (`fit_transform(X_train)` and `transform(X_test)`).
- Do not refit on `X_test` or concatenate train and test before fitting.

<details><summary>Hint</summary>

`SimpleImputer(strategy="median", add_indicator=True)` appends one binary column per feature that had at least one `NaN` during `fit`. Verify the imputed values come from `[25.0, 200.0]`, untouched by `9999.0` and `10000.0`.

</details>

---

## Problem 5 (Medium) — Schema-Safe `MissingIndicator` (`features="all"` vs `"missing-only"`)

### Problem Statement
In training data, only column `1` has missing values. In production (`X_test`), column `0` suddenly arrives with a missing value!
1. Show that `MissingIndicator(features="missing-only", error_on_new=True)` catches this drift by raising `ValueError`.
2. Build a schema-safe `MissingIndicator(features="all")` that emits a fixed 3-column binary missingness matrix for both `X_train` and `X_test` without crashing.

### Input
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
```

### Expected Output
- Strict mode (`features="missing-only", error_on_new=True`):
  - `strict_ind.fit_transform(X_train).shape == (3, 1)`
  - `strict_ind.transform(X_test)` raises `ValueError` (caught and recorded as `raised_value_error = True`).
- Schema-safe mode (`features="all"`):
  - `safe_ind.fit_transform(X_train).shape == (3, 3)`
  - `safe_ind.transform(X_test).shape == (2, 3)`
  - `safe_ind.transform(X_test).astype(int).tolist() == [[1, 0, 0], [0, 1, 0]]`

### Constraints
- Use `sklearn.impute.MissingIndicator`.
- Do not modify `X_train` or `X_test`.
- Fit both indicators on `X_train` only.

<details><summary>Hint</summary>

Wrap `strict_ind.transform(X_test)` in `try ... except ValueError: raised_value_error = True`. For the schema-safe indicator, pass `features="all"` so `.features_` includes indices `[0, 1, 2]` regardless of which columns contained `NaN` in training.

</details>

---

## Problem 6 (Medium) — Train-Only IQR Clipping (Winsorizer)

### Problem Statement
An IoT temperature sensor produces occasional extreme spikes in production (`-5.0`, `26.0`, `100.0`). Write a function `iqr_clip_train_test(train_col, test_col, factor=1.5)` that computes `Q1`, `Q3`, `IQR = Q3 - Q1`, and Tukey fences `[Q1 - factor * IQR, Q3 + factor * IQR]` **strictly on `train_col`**, then clips both `train_col` and `test_col` using those exact bounds (preserving row counts).

### Input
```python
import numpy as np

train_col = np.array([10.0, 12.0, 12.0, 13.0, 14.0, 15.0, 16.0, 18.0, 19.0, 20.0])
test_col = np.array([-5.0, 12.0, 15.0, 26.0, 100.0])
```

### Expected Output
- `q1 == 12.25`, `q3 == 17.5`, `iqr == 5.25`
- `lower == 4.375`, `upper == 25.375`
- `train_clipped` equals `train_col` (all training points lie inside fences)
- `test_clipped.tolist() == [4.375, 12.0, 15.0, 25.375, 25.375]`
- Row counts are preserved (`len(test_clipped) == 5`).

### Constraints
- Use `np.percentile(..., [25, 75])` (linear interpolation, NumPy default).
- Never concatenate `train_col` and `test_col` when computing quartiles.
- Return `(train_clipped, test_clipped, lower, upper)`.

<details><summary>Hint</summary>

`q1, q3 = np.percentile(train_col, [25, 75])`, then `iqr = q3 - q1`, `lower = q1 - factor * iqr`, `upper = q3 + factor * iqr`. Apply `np.clip(arr, lower, upper)` to both arrays.

</details>

---

## Problem 7 (Medium) — Deterministic 3-Way Stratified Split (70 / 15 / 15)

### Problem Statement
Split a 200-sample multiclass dataset (class counts: `100`, `60`, `40`) into **70% train (140)**, **15% validation (30)**, and **15% test (30)** using two chained stratified splits. Verify exact class distributions and zero index overlap across all three splits.

### Input
```python
import numpy as np
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(7)
X = rng.normal(size=(200, 4))
y = np.array([0] * 100 + [1] * 60 + [2] * 40, dtype=np.int64)
idx = np.arange(len(y))
rng.shuffle(y)
```

### Expected Output
- Sizes: `len(idx_train) == 140`, `len(idx_val) == 30`, `len(idx_test) == 30`
- Exact class counts via `np.bincount`:
  - `y_train`: `[70, 42, 28]`
  - `y_val`: `[15, 9, 6]`
  - `y_test`: `[15, 9, 6]`
- Pairwise intersections of `idx_train`, `idx_val`, `idx_test` are all empty sets.
- Union of all three index sets equals `set(range(200))`.

### Constraints
- First split: `test_size=0.30, stratify=y, random_state=42` → `(train, temp)`.
- Second split: `test_size=0.50, stratify=y_temp, random_state=42` → `(val, test)`.
- Pass `idx` through `train_test_split` alongside `X` and `y` so you can prove zero overlap directly.

<details><summary>Hint</summary>

`0.30 * 0.50 = 0.15`. Split `(X, y, idx)` into `train` and `temp`, then split `(X_temp, y_temp, idx_temp)` in half while stratifying on `y_temp`.

</details>

---

## Problem 8 (Advanced) — Patient-Leakage Guard with `GroupKFold`

### Problem Statement
A clinical dataset contains 30 hospital visits from 6 patients (`5` visits per patient). A naive random split puts visits from the same patient in both train and validation, causing the model to memorize patient IDs instead of generalizing. Build a 3-fold `GroupKFold` validator and programmatically verify zero patient overlap across every fold and complete row coverage.

### Input
```python
import numpy as np
from sklearn.model_selection import GroupKFold

rng = np.random.default_rng(123)
patients = np.repeat(np.arange(6), 5)          # 6 patients x 5 visits = 30 rows
X = rng.normal(size=(30, 4))
y = (rng.random(30) > 0.6).astype(np.int64)
```

### Expected Output
- Exactly `3` folds generated.
- Each fold has `len(train_idx) == 20` and `len(val_idx) == 10` (`4` train patients, `2` val patients).
- For every fold: `set(patients[train_idx]).isdisjoint(set(patients[val_idx]))` is `True`.
- Concatenated validation indices across all 3 folds cover `0..29` with zero duplicates (`sorted(all_val) == list(range(30))`).

### Constraints
- Use `sklearn.model_selection.GroupKFold(n_splits=3)`.
- Pass `groups=patients` into `gkf.split(X, y, groups=patients)`.
- Do not use `KFold` or `train_test_split`.

<details><summary>Hint</summary>

Check `set(patients[tr]).isdisjoint(patients[va])` inside the fold loop, and accumulate `all_val.extend(va.tolist())` to verify every row appears in validation exactly once.

</details>

---

## Problem 9 (Advanced) — Imbalanced Grouped CV with `StratifiedGroupKFold`

### Problem Statement
Fraud logs contain 60 transactions across 12 users (`5` events each) with a 20% fraud rate (`12` positive events concentrated unevenly across users). Compare naive `StratifiedKFold(n_splits=3)` against `StratifiedGroupKFold(n_splits=3)` and verify that `StratifiedGroupKFold` eliminates user leakage while maintaining balanced positive counts across folds.

### Input
```python
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

rng = np.random.default_rng(99)
users = np.repeat(np.arange(12), 5)  # 12 users x 5 txns = 60 rows
X = rng.normal(size=(60, 6))
# Assign 12 positives unevenly across 6 users (2 positives each in even users)
y = np.zeros(60, dtype=np.int64)
for u in range(0, 12, 2):
    y[u * 5 : u * 5 + 2] = 1
```

### Expected Output
- Naive `StratifiedKFold(n_splits=3)`: **has user overlap** (`skf_overlap_folds > 0`).
- `StratifiedGroupKFold(n_splits=3)`:
  - `sgkf_overlap_folds == 0` across all 3 folds
  - Every row appears in validation exactly once (`sorted(all_val) == list(range(60))`)
  - Every fold validation set contains **exactly 4** positive events (`val_pos_counts == [4, 4, 4]`, positive rate `0.20` per fold).
  - Each fold validates on `4` distinct users (`20` rows).

### Constraints
- Use `StratifiedGroupKFold(n_splits=3)` and `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`.
- Pass `groups=users` to `sgkf.split(X, y, groups=users)`.
- Check overlap strictly with `len(set(users[tr]) & set(users[va])) > 0`.

<details><summary>Hint</summary>

With 6 even users (each having 2 positives, 3 negatives) and 6 odd users (0 positives, 5 negatives), `StratifiedGroupKFold(n_splits=3)` places 2 even + 2 odd users in each fold — giving exact `[4, 4, 4]` positives and zero user overlap!

</details>

---

## Problem 10 (Advanced) — Purged Forecasting Splits with `TimeSeriesSplit(gap=...)`

### Problem Statement
An hourly energy demand forecasting model predicts `4` hours ahead and uses a `2`-hour feature lookahead label window. To avoid target leakage near the train/test boundary, you must insert a **purge gap of 2 timestamps** between the end of every training window and the start of the corresponding validation window. Generate 4 expanding-window splits on 30 hourly timestamps and verify exact boundaries.

### Input
```python
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

timestamps = np.arange(30)  # hours 0..29
X = np.column_stack([timestamps, np.sin(2 * np.pi * timestamps / 24)])
y = 100.0 + 0.5 * timestamps
```

### Expected Output
Exact fold index boundaries:
- Fold 0: `train = [0..11]` (`len=12`), `test = [14..17]` (`len=4`), gap indices `{12, 13}`
- Fold 1: `train = [0..15]` (`len=16`), `test = [18..21]` (`len=4`), gap indices `{16, 17}`
- Fold 2: `train = [0..19]` (`len=20`), `test = [22..25]` (`len=4`), gap indices `{20, 21}`
- Fold 3: `train = [0..23]` (`len=24`), `test = [26..29]` (`len=4`), gap indices `{24, 25}`

And for every fold:
- `test_idx.min() - train_idx.max() - 1 == 2`
- `train_idx.max() < test_idx.min()` (strictly chronological — zero future leakage)

### Constraints
- Use `sklearn.model_selection.TimeSeriesSplit(n_splits=4, test_size=4, gap=2)`.
- Never shuffle time-series data.

<details><summary>Hint</summary>

For `n_samples=30`, `n_splits=4`, `test_size=4`, sklearn places test windows ending at index `29`: `[14..17]`, `[18..21]`, `[22..25]`, `[26..29]`, and truncates each training slice `gap=2` steps before `test_start`.

</details>

---

**Navigation:** [← Day 20](./day_20.md) · [30-Day Index](./README.md) · [Day 22 →](./day_22.md)  
**[Check Solutions](./solutions/day_21_solutions.md)**
