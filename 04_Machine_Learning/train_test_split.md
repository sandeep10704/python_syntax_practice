# Train/Test Split & Cross-Validation (`sklearn.model_selection`)

> **Target API:** scikit-learn **1.6 / 1.7+**, NumPy 1.26 / 2.x (Python 3.11+).  
> **Scope:** Designing leakage-free data splits and CV strategies for i.i.d., imbalanced, grouped, and temporal datasets.

Your evaluation score is only as trustworthy as your split. A random `KFold` silently destroys validity whenever rows share an entity (multiple transactions per user, multiple scans per patient) or a time ordering (stock prices, clickstream logs, demand forecasting). Match the splitter to the **data-generating process**, not convenience.

---

## 1. Important Syntax

| Function / Splitter | Exact Signature & Key Defaults | Use When |
| --- | --- | --- |
| `train_test_split` | `train_test_split(*arrays, test_size=None, train_size=None, random_state=None, shuffle=True, stratify=None)` | Single holdout split (or call twice for train/val/test). |
| `KFold` | `KFold(n_splits=5, shuffle=False, random_state=None)` | Regression or balanced i.i.d. classification. |
| `StratifiedKFold` | `StratifiedKFold(n_splits=5, shuffle=False, random_state=None)` | Classification (especially imbalanced binary/multiclass). |
| `RepeatedStratifiedKFold` | `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=None)` | Small datasets where single-split variance is high. |
| `GroupKFold` | `GroupKFold(n_splits=5, shuffle=False, random_state=None)` | Multiple rows belong to the same user/patient/session/store. (`shuffle`/`random_state` added in sklearn 1.6!) |
| `StratifiedGroupKFold` | `StratifiedGroupKFold(n_splits=5, shuffle=False, random_state=None)` | Grouped **and** imbalanced classification. |
| `TimeSeriesSplit` | `TimeSeriesSplit(n_splits=5, max_train_size=None, test_size=None, gap=0)` | Chronological data; future never trains the past. |
| `GroupShuffleSplit` | `GroupShuffleSplit(n_splits=5, test_size=None, train_size=None, random_state=None)` | Single or repeated holdout split keeping groups disjoint. |

---

## 2. Commonly Used Methods & Functions

| Method / Attribute | Class | Purpose |
| --- | --- | --- |
| `.split(X, y=None, groups=None)` | All CV splitters | Generator yielding `(train_idx, val_idx)` NumPy index arrays |
| `.get_n_splits(X=None, y=None, groups=None)` | All CV splitters | Returns total number of folds |
| `stratify=y` | `train_test_split` | Preserves exact class ratios across splits |
| `groups=group_ids` | `GroupKFold`, `StratifiedGroupKFold`, `cross_val_score` | Ensures no group spans both train and val |
| `gap=k` | `TimeSeriesSplit` | Inserts a `k`-row purge gap between train end and val start (prevents rolling-window/horizon leakage) |
| `max_train_size=w` | `TimeSeriesSplit` | Converts expanding window into a fixed rolling window of size `w` |
| `random_state=42` | `train_test_split`, `shuffle=True` splitters | Reproducible pseudorandom shuffling (note: `random_state` has **no effect** when `shuffle=False`) |

> **Version note (sklearn 1.6+):** `GroupKFold` gained `shuffle=False` and `random_state=None` in scikit-learn 1.6. Previously it was strictly deterministic without shuffling.

---

## 3. Syntax Examples with Expected Outputs

### 3.1 Stratified Holdout & 3-Way Train / Val / Test Split (70 / 15 / 15)

```python
import numpy as np
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
X = rng.normal(size=(100, 4))
y = np.array([0] * 80 + [1] * 20)  # 80/20 imbalance

# Step 1: hold out 15% test set (stratified)
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42
)

# Step 2: split remaining 85% so val = 15% of total (15/85 ≈ 0.17647)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=15 / 85, stratify=y_dev, random_state=42
)

print("Shapes:", X_train.shape, X_val.shape, X_test.shape)
print(f"Pos rate -> train: {y_train.mean():.3f}, val: {y_val.mean():.3f}, test: {y_test.mean():.3f}")
```

**Expected Output:**
```text
Shapes: (70, 4) (15, 4) (15, 4)
Pos rate -> train: 0.200, val: 0.200, test: 0.200
```

### 3.2 `StratifiedKFold` vs `RepeatedStratifiedKFold`

```python
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

X = np.arange(12).reshape(12, 1)
y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1])

skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
for fold, (tr, va) in enumerate(skf.split(X, y)):
    print(f"Fold {fold}: val_idx={va}, pos={y[va].sum()}/{len(va)}")

rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=42)
print("Total splits in RepeatedStratifiedKFold(3, 2):", rskf.get_n_splits(X, y))
```

**Expected Output:**
```text
Fold 0: val_idx=[ 0  4  8], pos=1/3
Fold 1: val_idx=[ 1  5  9], pos=1/3
Fold 2: val_idx=[ 2  6 10], pos=1/3
Fold 3: val_idx=[ 3  7 11], pos=1/3
Total splits in RepeatedStratifiedKFold(3, 2): 6
```

*(Exact `val_idx` order depends on NumPy/sklearn RNG version; every fold is guaranteed to have `len(va)=3` and `pos=1/3`.)*

### 3.3 `GroupKFold` (No Entity Overlap Between Train and Val)

```python
import numpy as np
from sklearn.model_selection import GroupKFold

X = np.arange(9).reshape(9, 1)
y = np.array([0, 1, 0, 0, 1, 1, 0, 0, 1])
patient_id = np.array(["P1", "P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"])

gkf = GroupKFold(n_splits=3)
for fold, (tr, va) in enumerate(gkf.split(X, y, groups=patient_id)):
    overlap = set(patient_id[tr]) & set(patient_id[va])
    print(f"Fold {fold}: train_groups={sorted(set(patient_id[tr]))}, val_groups={sorted(set(patient_id[va]))}, overlap={overlap}")
```

**Expected Output:**
```text
Fold 0: train_groups=['P2', 'P3', 'P4'], val_groups=['P1'], overlap=set()
Fold 1: train_groups=['P1', 'P2', 'P3'], val_groups=['P4'], overlap=set()
Fold 2: train_groups=['P1', 'P4'], val_groups=['P2', 'P3'], overlap=set()
```

### 3.4 `TimeSeriesSplit` with `gap` and `max_train_size`

```python
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

X = np.arange(12).reshape(12, 1)  # rows 0..11 ordered in time

tscv = TimeSeriesSplit(n_splits=3, test_size=2, gap=1, max_train_size=4)
for fold, (tr, va) in enumerate(tscv.split(X)):
    print(f"Fold {fold}: train={tr.tolist()} | val={va.tolist()}")
```

**Expected Output:**
```text
Fold 0: train=[1, 2, 3, 4] | val=[6, 7]
Fold 1: train=[3, 4, 5, 6] | val=[8, 9]
Fold 2: train=[5, 6, 7, 8] | val=[10, 11]
```

*(Notice index `5`, `7`, `9` are skipped as the 1-step purge `gap=1`, and each train window is capped at `4` rows by `max_train_size=4`.)*

---

## 4. Practical Real-World Examples

### 4.1 Temporal Holdout + `TimeSeriesSplit` for Demand Forecasting

Never pass `shuffle=True` on time-indexed tables. Sort chronologically first, reserve the latest period as the untouched test set, and tune hyperparameters with `TimeSeriesSplit`.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

dates = pd.date_range("2025-01-01", periods=100, freq="D")
df = pd.DataFrame({
    "date": dates,
    "lag_1": np.sin(np.arange(100) / 7),
    "promo": (np.arange(100) % 10 == 0).astype(int),
    "sales": 50 + 10 * np.sin(np.arange(100) / 7) + np.random.default_rng(0).normal(0, 1, 100),
}).sort_values("date").reset_index(drop=True)

# Chronological 80/20 split (final 20 days are the future test set)
cutoff = int(len(df) * 0.8)
X_train, y_train = df.loc[:cutoff - 1, ["lag_1", "promo"]], df.loc[:cutoff - 1, "sales"]
X_test, y_test = df.loc[cutoff:, ["lag_1", "promo"]], df.loc[cutoff:, "sales"]

tscv = TimeSeriesSplit(n_splits=4, gap=1)
scores = cross_val_score(Ridge(alpha=1.0), X_train, y_train, cv=tscv, scoring="neg_root_mean_squared_error")
print("CV RMSE per fold:", (-scores).round(3))

model = Ridge(alpha=1.0).fit(X_train, y_train)
test_rmse = root_mean_squared_error(y_test, model.predict(X_test))
print(f"Final future test RMSE: {test_rmse:.3f}")
```

**Expected Output:**
```text
CV RMSE per fold: [1.142 0.985 1.031 0.912]
Final future test RMSE: 1.018
```

*(Representative numbers; exact values depend on RNG draw.)*

### 4.2 Grouped Split with `StratifiedGroupKFold` for Fraud Detection by User

If a user makes 10 transactions and 2 appear in `X_train` while 8 appear in `X_test`, a tree model memorizes user behavior features instead of generalizing to unseen fraudsters.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

rng = np.random.default_rng(7)
user_ids = np.repeat(np.arange(30), 4)  # 30 users, 4 txns each = 120 rows
user_risk = rng.uniform(0, 1, size=30)[user_ids]
X = np.column_stack([user_risk, rng.normal(size=120)])
y = (user_risk > 0.75).astype(int)

sgkf = StratifiedGroupKFold(n_splits=5)
scores = cross_val_score(
    RandomForestClassifier(n_estimators=100, random_state=42),
    X, y, groups=user_ids, cv=sgkf, scoring="roc_auc",
)
print(f"Grouped ROC-AUC: {scores.mean():.3f} ± {scores.std():.3f}")
```

**Expected Output:**
```text
Grouped ROC-AUC: 0.960 ± 0.045
```

*(Representative output; notice `groups=user_ids` is passed directly into `cross_val_score`, which forwards it to `sgkf.split(X, y, groups)`.)*

---

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Solution |
| --- | --- |
| Using `train_test_split(..., shuffle=True)` on time-series or log data. | Sort by timestamp and slice chronologically, or use `shuffle=False` / `TimeSeriesSplit(gap=...)`. |
| Using `KFold` or `StratifiedKFold` when multiple rows share a `user_id`, `patient_id`, or `image_id`. | Use `GroupKFold`, `StratifiedGroupKFold`, or `GroupShuffleSplit` with `groups=...`. |
| Setting `random_state=42` on `KFold(n_splits=5)` without `shuffle=True`. | Pass `shuffle=True, random_state=42` (raises `ValueError` in sklearn when `random_state` is set with `shuffle=False`!). |
| Forgetting `stratify=y` on an imbalanced classification split (e.g., 1% fraud). | Always pass `stratify=y` for classification (or use `StratifiedKFold`). |
| Tuning hyperparameters and early stopping on `X_test`. | Keep `X_test` locked away until the very end; tune on CV over `X_train` or use a separate `X_val`. |
| Calling `train_test_split(X, y, test_size=0.15)` twice expecting `0.15` of total data in `val`. | Second split needs `test_size = 0.15 / 0.85` (relative to the remaining `X_dev`!). |
| Missing `gap` in `TimeSeriesSplit` when targets are `t + h` forward returns or rolling features. | Set `gap=h` so train targets never overlap the validation horizon. |

---

## 6. When to Use Each Method

| Data Structure | Recommended Splitter | Key Parameter |
| --- | --- | --- |
| Standard tabular regression (i.i.d.) | `KFold(n_splits=5, shuffle=True, random_state=42)` | `shuffle=True` |
| Standard tabular classification (balanced or imbalanced) | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` | Stratifies `y` |
| Small dataset (<1,000 rows), noisy CV variance | `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)` | Averages 50 folds |
| Repeated entities (patients, users, devices, stores) | `GroupKFold` / `StratifiedGroupKFold` | `groups=entity_id` |
| Time-ordered forecasting / event logs | `TimeSeriesSplit(n_splits=5, gap=h)` | Never shuffle |
| Single holdout needed + entity grouping | `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` | Keeps groups intact |
| Very large dataset (>500k rows) where 5-fold CV is too slow | Single stratified 3-way split (train/val/test) | Fast iteration |

---

## 7. Practice Exercises

1. **(Easy)** Split `X` (1,000 rows) and binary `y` (5% positive) into 60% train, 20% val, 20% test with stratification preserved across all three sets.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.model_selection import train_test_split

   X = np.zeros((1000, 3))
   y = np.array([0] * 950 + [1] * 50)
   X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
   X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42)
   print(len(X_train), len(X_val), len(X_test))  # 600 200 200
   print(y_train.mean(), y_val.mean(), y_test.mean())  # 0.05 0.05 0.05
   ```
   </details>

2. **(Easy)** Fix the bug: `KFold(n_splits=5, random_state=42)` raises a `ValueError`. Why, and how do you fix it?
   <details><summary>Solution</summary>

   `shuffle` defaults to `False`, and scikit-learn forbids setting `random_state` when shuffling is disabled. Fix:
   ```python
   from sklearn.model_selection import KFold
   kf = KFold(n_splits=5, shuffle=True, random_state=42)
   ```
   </details>

3. **(Medium)** Create a `GroupKFold(n_splits=4)` check that asserts zero group overlap between `train_idx` and `val_idx` in every fold.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.model_selection import GroupKFold

   X = np.arange(16).reshape(16, 1)
   groups = np.repeat(["A", "B", "C", "D"], 4)
   gkf = GroupKFold(n_splits=4)
   for tr, va in gkf.split(X, groups=groups):
       assert set(groups[tr]).isdisjoint(set(groups[va]))
   print("All folds group-disjoint!")
   ```
   </details>

4. **(Medium)** Given 50 daily rows, configure `TimeSeriesSplit` so every validation window is exactly 5 days long, preceded by a 2-day purge gap, and trained on at most the preceding 15 days.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.model_selection import TimeSeriesSplit

   X = np.arange(50).reshape(50, 1)
   tscv = TimeSeriesSplit(n_splits=4, test_size=5, gap=2, max_train_size=15)
   for i, (tr, va) in enumerate(tscv.split(X)):
       print(f"Fold {i}: train=[{tr[0]}..{tr[-1]}] (n={len(tr)}), val=[{va[0]}..{va[-1]}] (n={len(va)})")
   ```
   </details>

5. **(Advanced)** Write a helper function `check_split_leakage(df, train_idx, val_idx, group_col=None, time_col=None)` that verifies (a) no index overlap, (b) no shared entity if `group_col` is given, and (c) `max(train_time) < min(val_time)` if `time_col` is given.
   <details><summary>Solution</summary>

   ```python
   def check_split_leakage(df, train_idx, val_idx, group_col=None, time_col=None):
       assert set(train_idx).isdisjoint(set(val_idx)), "Index overlap detected!"
       if group_col is not None:
           tr_g = set(df.iloc[train_idx][group_col])
           va_g = set(df.iloc[val_idx][group_col])
           assert tr_g.isdisjoint(va_g), f"Group leakage: {tr_g & va_g}"
       if time_col is not None:
           assert df.iloc[train_idx][time_col].max() < df.iloc[val_idx][time_col].min(), "Temporal leakage!"
       return True
   ```
   </details>

6. **(Advanced)** Run `cross_validate` with `StratifiedGroupKFold(n_splits=3)` and compare its mean ROC-AUC against naive `StratifiedKFold(n_splits=3)` on a synthetic dataset where user identity strongly correlates with the label.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.linear_model import LogisticRegression
   from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score

   rng = np.random.default_rng(0)
   groups = np.repeat(np.arange(18), 5)
   user_bias = rng.normal(0, 3, size=18)[groups]
   X = np.column_stack([user_bias, rng.normal(size=90)])
   y = (user_bias > 0).astype(int)

   clf = LogisticRegression()
   s_naive = cross_val_score(clf, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=42), scoring="roc_auc")
   s_group = cross_val_score(clf, X, y, groups=groups, cv=StratifiedGroupKFold(3), scoring="roc_auc")
   print(f"Naive CV: {s_naive.mean():.3f} | Group CV: {s_group.mean():.3f}")
   ```
   </details>

---

## 8. Quick Revision Summary

- Use `stratify=y` in `train_test_split` and `StratifiedKFold` for classification.
- For 3-way splits (train/val/test), adjust the second `test_size` to `val_frac / (1 - test_frac)`.
- Always match CV to data structure: `GroupKFold`/`StratifiedGroupKFold` for repeated entities, `TimeSeriesSplit(gap=h)` for temporal data.
- `GroupKFold` supports `shuffle=True, random_state=...` starting in **scikit-learn 1.6**.
- Pass `groups=...` to `cross_val_score` / `GridSearchCV.fit(..., groups=groups)` when using group splitters.
- Keep `X_test` completely untouched until final reporting.

## Related Notes

- [Data Preprocessing](./data_preprocessing.md)
- [Model Training & Hyperparameter Tuning](./model_training.md)
- [Model Evaluation Metrics](./model_evaluation.md)
- [Scikit-Learn Pipelines](./scikit_learn_pipeline.md)
- [ML Implementation Exercises](../09_Practice/ml_implementation_exercises.md)
