# Day 23 — Model Training, Evaluation & Pipelines

> **Environment:** `scikit-learn>=1.6`, `pandas>=2.2`, `numpy>=2.0`, `joblib>=1.4` (Python 3.11+ recommended)  
> **Target Time:** 30–45 min · **Difficulty:** 3 Easy / 4 Medium / 3 Advanced  
> **Focus:** `Pipeline`, `set_output(transform="pandas")`, nested `GridSearchCV`, custom `BaseEstimator`+`TransformerMixin`, `cross_validate`, `classification_report`, `roc_auc_score`/`average_precision_score`, F1 threshold tuning, **`root_mean_squared_error`**, `joblib` round-trip

> **No spoilers:** Attempt all 10 problems cold before opening any hint or solution.

---

## Problem 1 (Easy) — End-to-End `Pipeline` with `set_output(transform="pandas")`

### Problem Statement
Wrap a `ColumnTransformer` (median imputation + scaling for `age`; constant fill + dense `OneHotEncoder` for `plan`) and `LogisticRegression` into a single `Pipeline`, enabling `set_output(transform="pandas")` so that inspecting `pipe[:-1].transform(X_test)` returns a named Pandas DataFrame instead of an anonymous NumPy array.

### Input
```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

X_train = pd.DataFrame({
    "age": [22.0, 35.0, np.nan, 48.0, 29.0, 52.0, 31.0, 44.0],
    "plan": ["free", "pro", "free", "pro", "free", "pro", "free", "pro"],
})
y_train = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
X_test = pd.DataFrame({
    "age": [np.nan, 40.0],
    "plan": ["pro", "enterprise"],
})
```

### Expected Output
- `X_test_df = pipe[:-1].transform(X_test)` is a `pd.DataFrame` (`isinstance(X_test_df, pd.DataFrame) is True`).
- `X_test_df.columns.tolist() == ["num__age", "cat__plan_free", "cat__plan_pro"]`.
- `X_test_df.shape == (2, 3)` with zero `NaN`s.
- `X_test_df.loc[1, ["cat__plan_free", "cat__plan_pro"]].tolist() == [0.0, 0.0]` (`"enterprise"` unseen).
- `pipe.predict_proba(X_test).shape == (2, 2)` and rows sum to `1.0`.

### Constraints
- Use `OneHotEncoder(sparse_output=False, handle_unknown="ignore")` (required for pandas output!).
- Call `.set_output(transform="pandas")` on the `Pipeline` (or preprocessor).
- Fit strictly via `pipe.fit(X_train, y_train)`.

<details><summary>Hint</summary>

`pipe = Pipeline([("pre", pre), ("clf", LogisticRegression())]).set_output(transform="pandas")`. Slice `pipe[:-1]` to run every preprocessing step without invoking `LogisticRegression`.

</details>

---

## Problem 2 (Easy) — Modern Regression Metrics (`root_mean_squared_error`)

### Problem Statement
Given deterministic ground-truth and predicted house prices (in $100k units), compute MAE, MSE, **RMSE**, and R² using modern scikit-learn 1.6+ metric functions. Verify every metric matches the exact hand-derived formula.

### Input
```python
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)

y_true = np.array([3.0, 5.0, 7.0, 9.0], dtype=np.float64)
y_pred = np.array([2.5, 5.0, 8.0, 11.0], dtype=np.float64)
```

### Expected Output
- `mae == 0.8750`
- `mse == 1.3125`
- `rmse == 1.1456` (rounded to 4 decimals; `np.isclose(rmse, np.sqrt(mse))` is `True`)
- `r2 == 0.7375`

### Constraints
- **Must** use `sklearn.metrics.root_mean_squared_error(y_true, y_pred)`.
- Do **not** use `mean_squared_error(y_true, y_pred, squared=False)` — the `squared` parameter was removed in scikit-learn 1.6!

<details><summary>Hint</summary>

Errors are `[0.5, 0.0, -1.0, -2.0]`, squared errors are `[0.25, 0.0, 1.0, 4.0]` (sum = `5.25`, MSE = `5.25 / 4 = 1.3125`). Total variance around mean `6.0` is `SS_tot = 20.0`, so `R² = 1 - 5.25 / 20.0 = 0.7375`.

</details>

---

## Problem 3 (Easy) — `classification_report` & `zero_division=0` Safety

### Problem Statement
Evaluate a binary classifier on 10 deterministic predictions using both `confusion_matrix` and `classification_report(..., output_dict=True)`. Then verify that an edge-case predictor that outputs **all zeros** (`y_pred_none`) produces `precision == 0.0` and `f1 == 0.0` cleanly without raising a warning when `zero_division=0` is set.

### Input
```python
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64)
y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0], dtype=np.int64)
y_pred_none = np.zeros_like(y_true)
```

### Expected Output
- `confusion_matrix(y_true, y_pred).ravel().tolist() == [5, 1, 1, 3]` (`tn, fp, fn, tp`)
- `report["accuracy"] == 0.8`
- Class `"1"`: `precision == 0.75`, `recall == 0.75`, `f1-score == 0.75`, `support == 4.0`
- Class `"0"`: `precision ≈ 0.8333`, `recall ≈ 0.8333`, `f1-score ≈ 0.8333`, `support == 6.0`
- Macro avg F1 `≈ 0.7917`, weighted avg F1 `== 0.8000`
- For `y_pred_none` with `zero_division=0`: `report_none["1"]["precision"] == 0.0` and `report_none["1"]["f1-score"] == 0.0`.

### Constraints
- Use `classification_report(..., output_dict=True, zero_division=0)`.
- Unpack `tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()`.

<details><summary>Hint</summary>

`output_dict=True` keys classes as strings (`"0"`, `"1"`) when labels are integers, alongside `"accuracy"`, `"macro avg"`, and `"weighted avg"`.

</details>

---

## Problem 4 (Medium) — Leakage-Free Multi-Metric `cross_validate`

### Problem Statement
Evaluate a full preprocessing + classification `Pipeline` (`SimpleImputer` → `StandardScaler` → `LogisticRegression`) with 5-fold cross-validation across three metrics simultaneously (`roc_auc`, `average_precision`, `f1`), returning training scores as well so you can monitor overfitting.

### Input
```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=150,
    n_features=6,
    n_informative=4,
    n_redundant=1,
    weights=[0.75, 0.25],
    random_state=42,
)
rng = np.random.default_rng(42)
mask = rng.random(X.shape) < 0.05
X[mask] = np.nan
```

### Expected Output
- Required keys exist in `cv_results`:
  `test_roc_auc`, `test_average_precision`, `test_f1`, `train_roc_auc`, `train_average_precision`, `train_f1`
- Every score array has length `5` and all finite values in `[0.0, 1.0]`.
- Mean `test_roc_auc > 0.70` and `mean_train_roc_auc >= mean_test_roc_auc - 0.10`.
- Preprocessing is fitted **5 independent times** (once per training fold — zero leakage!).

### Constraints
- Wrap `SimpleImputer`, `StandardScaler`, and `LogisticRegression(max_iter=500)` inside a `Pipeline`.
- Use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Pass `scoring=["roc_auc", "average_precision", "f1"]` and `return_train_score=True`.

<details><summary>Hint</summary>

`cross_validate` prefixes each metric key with `test_` and (when `return_train_score=True`) `train_`. Never fit `SimpleImputer` or `StandardScaler` on `X` before calling `cross_validate`.

</details>

---

## Problem 5 (Medium) — ROC-AUC vs PR-AUC (`average_precision_score`) on Imbalanced Labels

### Problem Statement
You have 10 transactions where only 2 are fraudulent (`y = 1`). One false positive receives the highest risk score (`0.90`), while the second fraud scores `0.30`. Compute **exact** `roc_auc_score` and `average_precision_score` (PR-AUC) and verify why PR-AUC penalizes the high-scoring false positive much more harshly than ROC-AUC.

### Input
```python
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int64)
y_score = np.array([0.05, 0.10, 0.12, 0.15, 0.20, 0.40, 0.60, 0.90, 0.80, 0.30])
```

### Expected Output
- `roc_auc == 0.7500` (12 out of 16 `(pos, neg)` pairs ranked correctly: `0.8` beats 7/8 negatives, `0.3` beats 5/8 negatives → `12/16 = 0.75`).
- `pr_auc == 0.4500` (`0.5 * (1/2) + 0.5 * (2/5) = 0.25 + 0.20 = 0.45`).
- `roc_auc - pr_auc == 0.3000` (exact gap proving why PR-AUC is preferred under severe imbalance).

### Constraints
- Use `sklearn.metrics.roc_auc_score` and `sklearn.metrics.average_precision_score`.
- Verify exact match with a 4-line assertion against `0.75` and `0.45`.

<details><summary>Hint</summary>

Sorting by descending score gives labels `[0 (0.9), 1 (0.8), 0 (0.6), 0 (0.4), 1 (0.3), ...]`. The two positives land at ranks `2` and `5`, so precisions at recall jumps are `1/2 = 0.50` and `2/5 = 0.40`, giving `AP = 0.5 * 0.50 + 0.5 * 0.40 = 0.45`.

</details>

---

## Problem 6 (Medium) — Custom `BaseEstimator` + `TransformerMixin` (`IQRClipper`)

### Problem Statement
Build a scikit-learn–compatible custom transformer `IQRClipper(factor=1.5)` inheriting from `BaseEstimator` and `TransformerMixin` that:
1. Stores `factor` unmodified in `__init__`.
2. In `fit(X, y=None)`, validates `X` as a 2D float array, computes column-wise `lower_` and `upper_` Tukey fences (`Q1 - factor * IQR`, `Q3 + factor * IQR`), sets `n_features_in_`, and returns `self`.
3. In `transform(X)`, clips every column using `self.lower_` / `self.upper_` (without refitting!).
4. Works seamlessly with `sklearn.base.clone`, `set_params`, and `Pipeline`.

### Input
```python
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone

X_train = np.array([
    [10.0, 100.0],
    [12.0, 110.0],
    [12.0, 120.0],
    [13.0, 130.0],
    [14.0, 140.0],
    [15.0, 150.0],
    [16.0, 160.0],
    [18.0, 170.0],
    [19.0, 180.0],
    [20.0, 190.0],
])
X_test = np.array([
    [-5.0, 500.0],
    [100.0, 150.0],
])
```

### Expected Output
- `clipper.lower_[0] == 4.375` and `clipper.upper_[0] == 25.375`
- `X_test_clipped[:, 0].tolist() == [4.375, 25.375]`
- `X_test_clipped.shape == (2, 2)` and original `X_test` is NOT mutated.
- `cloned = clone(clipper)` succeeds, has `cloned.factor == 1.5`, and does NOT carry `lower_` yet (`hasattr(cloned, "lower_") is False`).
- `clipper.set_params(factor=3.0).get_params() == {"factor": 3.0}`.

### Constraints
- Do **not** compute `lower_` or `upper_` inside `__init__` or `transform`.
- Do **not** mutate input array `X` in place (`np.clip` returns a new array).
- Trailing underscores on learned attributes (`lower_`, `upper_`, `n_features_in_`).

<details><summary>Hint</summary>

Use `q1, q3 = np.percentile(X, [25, 75], axis=0)` inside `fit`, store `self.lower_ = q1 - self.factor * iqr` and `self.upper_ = q3 + self.factor * iqr`, and return `self`. Remember `self.factor = factor` must not be modified or wrapped in `__init__` so `clone()` works!

</details>

---

## Problem 7 (Medium) — F1 Decision-Threshold Tuning via `precision_recall_curve`

### Problem Statement
An imbalanced validation set has well-ranked probabilities that are all below `0.50`, so the default `t = 0.50` threshold achieves `F1 = 0.0`! Sweep thresholds from `precision_recall_curve(y_val, y_prob)` to find the exact F1-maximizing threshold `t*`, guarding against the trailing dummy element of `precision`/`recall` and zero denominators.

### Input
```python
import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve

y_val = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
y_prob = np.array([0.45, 0.38, 0.28, 0.42, 0.31, 0.20, 0.15, 0.10, 0.08, 0.02])
```

### Expected Output
- Default threshold `t = 0.50`: `f1_default == 0.0` (`0` predicted positives).
- Optimal threshold: `best_t == 0.28`
- Optimal F1: `best_f1 == 0.75` (`TP=3, FP=2, FN=0`, `P=0.60, R=1.00, F1=0.75`)
- Applying `t* = 0.28` reproduces `f1_score(y_val, (y_prob >= best_t).astype(int)) == 0.75`.

### Constraints
- Use `precision_recall_curve(y_val, y_prob)`.
- Remember `precision` and `recall` have length `len(thresholds) + 1` — slice `[:-1]` before indexing!
- Use `np.divide(..., out=np.zeros_like(...), where=denom > 0)` to prevent division-by-zero warnings.
- Never tune the decision threshold on `X_test` — tune on `val`, evaluate once on `test`.

<details><summary>Hint</summary>

`prec, rec, thresh = precision_recall_curve(y_val, y_prob)`. Slice `prec_t, rec_t = prec[:-1], rec[:-1]`, compute `denom = prec_t + rec_t`, then `f1s = np.divide(2 * prec_t * rec_t, denom, out=np.zeros_like(denom), where=denom > 0)`. Pick `thresh[np.argmax(f1s)]`.

</details>

---

## Problem 8 (Advanced) — Nested `GridSearchCV` Param Grid (`step__branch__param`)

### Problem Statement
Build a `Pipeline` combining a `ColumnTransformer` (`num`: `SimpleImputer` + scaler; `cat`: `OneHotEncoder(sparse_output=False, handle_unknown="ignore")`) with `LogisticRegression(max_iter=500)`. Use `GridSearchCV` to search jointly over:
- `preprocessor__num__imputer__strategy`: `["mean", "median"]`
- `preprocessor__num__scaler`: `[StandardScaler(), RobustScaler()]`
- `clf__C`: `[0.1, 1.0]`

Evaluate with `cv=3`, multi-metric scoring `["roc_auc", "average_precision"]`, and `refit="average_precision"`.

### Input
```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

rng = np.random.default_rng(42)
n = 60
y = np.array([0] * 40 + [1] * 20, dtype=np.int64)
rng.shuffle(y)
X = pd.DataFrame({
    "amount": y * 40.0 + rng.normal(100.0, 15.0, size=n),
    "age": rng.integers(20, 65, size=n).astype(float),
    "city": rng.choice(["BLR", "DEL", "MUM"], size=n),
})
X.loc[[0, 5, 11], "amount"] = np.nan
X_new = pd.DataFrame({"amount": [np.nan, 160.0], "age": [35.0, 42.0], "city": ["HYD", "BLR"]})
```

### Expected Output
- Total candidate parameter combos: `len(grid.cv_results_["params"]) == 8` (`2 * 2 * 2`).
- Total model fits across 3 folds: `24` (plus 1 refit on full `X, y`).
- `set(grid.best_params_.keys()) == {"preprocessor__num__imputer__strategy", "preprocessor__num__scaler", "clf__C"}`.
- `grid.best_score_ > 0.70` (AP metric, because `refit="average_precision"`).
- `grid.best_estimator_.predict_proba(X_new).shape == (2, 2)` (handles `NaN` and unseen `"HYD"` cleanly).

### Constraints
- Use double-underscore (`__`) nested parameter keys matching step names exactly.
- Pass `refit="average_precision"` when `scoring` is a list/dict of multiple metrics.

<details><summary>Hint</summary>

Yes — scikit-learn lets you pass **estimator instances** like `[StandardScaler(), RobustScaler()]` directly as hyperparameter grid values to swap transformers inside a `Pipeline`!

</details>

---

## Problem 9 (Advanced) — Cost-Sensitive Threshold Selection & Expected Loss

### Problem Statement
In fraud screening, a missed fraud (`FN`) costs **$100** while a false alarm (`FP`) costs **$10** (a 10:1 asymmetric cost ratio). Given validation probabilities, evaluate total expected cost across candidate thresholds `[0.05, 0.10, 0.20, 0.25, 0.28, 0.30, 0.40, 0.50]` in pure vectorized NumPy, find the cost-minimizing threshold, and quantify dollar savings versus default `t = 0.50`.

### Input
```python
import numpy as np

y_val = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
y_prob = np.array([0.45, 0.38, 0.28, 0.42, 0.31, 0.20, 0.15, 0.10, 0.08, 0.02])
thresholds = np.array([0.05, 0.10, 0.20, 0.25, 0.28, 0.30, 0.40, 0.50])
FP_COST, FN_COST = 10, 100
```

### Expected Output
- Exact costs across `thresholds`: `[60, 50, 30, 20, 20, 120, 210, 300]`
- Minimum cost: `min_cost == 20` (achieved at `t = 0.25` and `t = 0.28`, where `FP = 2, FN = 0`)
- Baseline cost at `t = 0.50`: `baseline_cost == 300` (`FP = 0, FN = 3`)
- Dollar savings: `300 - 20 == 280` (a **93.33%** cost reduction!)

### Constraints
- Vectorize predictions across all thresholds at once using broadcasting: `preds = y_prob[:, None] >= thresholds[None, :]` (shape `[N, T]`).
- No Python loop over thresholds.

<details><summary>Hint</summary>

With `preds` of shape `[N, T]` and `y_true = y_val[:, None]`, `fp = ((preds == 1) & (y_true == 0)).sum(axis=0)` and `fn = ((preds == 0) & (y_true == 1)).sum(axis=0)`. Total cost is `fp * FP_COST + fn * FN_COST`.

</details>

---

## Problem 10 (Advanced) — Atomic `joblib` Round-Trip Serialization & Parity

### Problem Statement
Persist a fitted preprocessing + `LogisticRegression` `Pipeline` to disk using `joblib.dump(..., compress=3)` inside a temporary directory, reload it with `joblib.load`, and assert exact numerical parity on both `predict_proba` and `predict` for a test DataFrame containing missing values and an unseen category.

### Input
```python
from pathlib import Path
import tempfile
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

X_train = pd.DataFrame({
    "age": [22.0, 35.0, np.nan, 48.0, 29.0, 52.0, 31.0, 44.0],
    "city": ["BLR", "DEL", "BLR", "MUM", "DEL", "BLR", "MUM", "DEL"],
})
y_train = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
X_test = pd.DataFrame({
    "age": [np.nan, 39.0],
    "city": ["HYD", "BLR"],
})
```

### Expected Output
- Artifact file exists on disk and `artifact_path.stat().st_size > 0`.
- `np.allclose(orig_proba, loaded_proba, atol=1e-12)` is `True`.
- `np.array_equal(orig_pred, loaded_pred)` is `True`.
- Reloaded pipeline still handles `NaN` and unseen `"HYD"` identically without separate preprocessing scripts.

### Constraints
- Save the **entire `Pipeline`** as a single artifact (never dump scaler and model separately!).
- Use `pathlib.Path` + `tempfile.TemporaryDirectory()`.
- Include a brief note on pickle security (never call `joblib.load` on untrusted external artifacts).

<details><summary>Hint</summary>

`artifact_path = Path(tmpdir) / "churn_pipeline.joblib"`, `joblib.dump(pipe, artifact_path, compress=3)`, and `loaded = joblib.load(artifact_path)`.

</details>

---

**Navigation:** [← Day 22](./day_22.md) · [30-Day Index](./README.md) · [Day 24 →](./day_24.md)  
**[Check Solutions](./solutions/day_23_solutions.md)**
