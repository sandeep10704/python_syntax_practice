# Day 23 Solutions — Model Training, Evaluation & Pipelines

> **Environment:** `scikit-learn>=1.6`, `pandas>=2.2`, `numpy>=2.0`, `joblib>=1.4`  
> [← Back to Day 23 Problems](../day_23.md)

---

## Solution 1 — End-to-End `Pipeline` with `set_output(transform="pandas")`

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

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ["age"]),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
    ]), ["plan"]),
])
pipe = Pipeline([
    ("pre", pre),
    ("clf", LogisticRegression()),
]).set_output(transform="pandas")

pipe.fit(X_train, y_train)
X_test_df = pipe[:-1].transform(X_test)  # [2, 3] DataFrame
probs = pipe.predict_proba(X_test)       # [2, 2]

assert isinstance(X_test_df, pd.DataFrame)
assert X_test_df.columns.tolist() == ["num__age", "cat__plan_free", "cat__plan_pro"]
assert X_test_df.shape == (2, 3) and not X_test_df.isna().any().any()
assert X_test_df.loc[1, ["cat__plan_free", "cat__plan_pro"]].tolist() == [0.0, 0.0]
assert probs.shape == (2, 2) and np.allclose(probs.sum(axis=1), 1.0)
print(X_test_df.round(3))
```

**Key Takeaway:** `set_output(transform="pandas")` preserves column provenance all the way through preprocessing pipelines, making debugging, feature audits, and SHAP inspection effortless.

---

## Solution 2 — Modern Regression Metrics (`root_mean_squared_error`)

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

mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = root_mean_squared_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)

assert np.isclose(mae, 0.8750)
assert np.isclose(mse, 1.3125)
assert np.isclose(rmse, 1.1456, atol=1e-4)
assert np.isclose(rmse, np.sqrt(mse))
assert np.isclose(r2, 0.7375)
print(f"MAE={mae:.4f} | MSE={mse:.4f} | RMSE={rmse:.4f} | R2={r2:.4f}")
```

**API Takeaway:** `mean_squared_error(..., squared=False)` was deprecated in sklearn 1.4 and **removed in sklearn 1.6**. Always import `root_mean_squared_error` directly.

---

## Solution 3 — `classification_report` & `zero_division=0` Safety

```python
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64)
y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0], dtype=np.int64)
y_pred_none = np.zeros_like(y_true)

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
report_none = classification_report(y_true, y_pred_none, output_dict=True, zero_division=0)

assert [tn, fp, fn, tp] == [5, 1, 1, 3]
assert np.isclose(report["accuracy"], 0.8)
assert np.isclose(report["1"]["precision"], 0.75)
assert np.isclose(report["1"]["recall"], 0.75)
assert np.isclose(report["1"]["f1-score"], 0.75)
assert np.isclose(report["0"]["precision"], 5 / 6)
assert np.isclose(report["0"]["recall"], 5 / 6)
assert np.isclose(report["0"]["f1-score"], 5 / 6)
assert np.isclose(report["macro avg"]["f1-score"], 0.7917, atol=1e-4)
assert np.isclose(report["weighted avg"]["f1-score"], 0.8000)
assert report_none["1"]["precision"] == 0.0 and report_none["1"]["f1-score"] == 0.0
print("Macro F1:", round(report["macro avg"]["f1-score"], 4), "| Weighted F1:", report["weighted avg"]["f1-score"])
```

**Key Takeaway:** Always pass `zero_division=0` in automated evaluation scripts; degenerate models (or early training checkpoints) frequently predict zero samples for a minority class.

---

## Solution 4 — Leakage-Free Multi-Metric `cross_validate`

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
X[rng.random(X.shape) < 0.05] = np.nan

pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=500)),
])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = cross_validate(
    pipe,
    X,
    y,
    cv=cv,
    scoring=["roc_auc", "average_precision", "f1"],
    return_train_score=True,
)

for split in ("test", "train"):
    for metric in ("roc_auc", "average_precision", "f1"):
        key = f"{split}_{metric}"
        scores = cv_results[key]
        assert len(scores) == 5
        assert np.all(np.isfinite(scores)) and np.all((scores >= 0.0) & (scores <= 1.0))

mean_test_auc = float(cv_results["test_roc_auc"].mean())
mean_train_auc = float(cv_results["train_roc_auc"].mean())
assert mean_test_auc > 0.70
assert mean_train_auc >= mean_test_auc - 0.10
print(f"CV ROC-AUC: {mean_test_auc:.4f} ± {cv_results['test_roc_auc'].std():.4f}")
print(f"CV PR-AUC : {cv_results['test_average_precision'].mean():.4f}")
print(f"CV F1     : {cv_results['test_f1'].mean():.4f}")
```

**Leakage Takeaway:** Because imputation and scaling live inside the `Pipeline`, each fold fits them strictly on its 4 training folds (120 rows) and transforms its 1 validation fold (30 rows) without peeking.

---

## Solution 5 — ROC-AUC vs PR-AUC (`average_precision_score`) on Imbalanced Labels

```python
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int64)
y_score = np.array([0.05, 0.10, 0.12, 0.15, 0.20, 0.40, 0.60, 0.90, 0.80, 0.30])

roc_auc = roc_auc_score(y_true, y_score)
pr_auc = average_precision_score(y_true, y_score)

assert np.isclose(roc_auc, 0.7500)
assert np.isclose(pr_auc, 0.4500)
assert np.isclose(roc_auc - pr_auc, 0.3000)
print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC (AP): {pr_auc:.4f} | Gap: {roc_auc - pr_auc:.4f}")
```

**Key Takeaway:** ROC-AUC scales false positives by the huge count of true negatives (`TN`), masking alert fatigue under heavy class imbalance. PR-AUC compares `FP` directly against `TP`, immediately exposing top-ranked false alarms.

---

## Solution 6 — Custom `BaseEstimator` + `TransformerMixin` (`IQRClipper`)

```python
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone

class IQRClipper(BaseEstimator, TransformerMixin):
    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    def fit(self, X: np.ndarray, y=None) -> "IQRClipper":
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {X_arr.shape}")
        q1, q3 = np.percentile(X_arr, [25, 75], axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        self.n_features_in_ = X_arr.shape[1]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        return np.clip(X_arr, self.lower_, self.upper_)

X_train = np.array([
    [10.0, 100.0], [12.0, 110.0], [12.0, 120.0], [13.0, 130.0], [14.0, 140.0],
    [15.0, 150.0], [16.0, 160.0], [18.0, 170.0], [19.0, 180.0], [20.0, 190.0],
])
X_test = np.array([[-5.0, 500.0], [100.0, 150.0]])
X_test_orig = X_test.copy()

clipper = IQRClipper(factor=1.5).fit(X_train)
X_test_clipped = clipper.transform(X_test)
cloned = clone(clipper)

assert np.isclose(clipper.lower_[0], 4.375) and np.isclose(clipper.upper_[0], 25.375)
assert np.allclose(X_test_clipped[:, 0], [4.375, 25.375])
assert X_test_clipped.shape == (2, 2)
assert np.array_equal(X_test, X_test_orig)  # input not mutated
assert cloned.factor == 1.5 and not hasattr(cloned, "lower_")
assert clipper.set_params(factor=3.0).get_params() == {"factor": 3.0}
print("Clipped test:\n", X_test_clipped)
```

**Key Takeaway:** Scikit-learn's `clone()` inspects `__init__` signatures and compares `getattr(est, param)` verbatim. Never validate, cast, or derive attributes inside `__init__`.

---

## Solution 7 — F1 Decision-Threshold Tuning via `precision_recall_curve`

```python
import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve

y_val = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
y_prob = np.array([0.45, 0.38, 0.28, 0.42, 0.31, 0.20, 0.15, 0.10, 0.08, 0.02])

f1_default = f1_score(y_val, (y_prob >= 0.50).astype(int), zero_division=0)

prec, rec, thresh = precision_recall_curve(y_val, y_prob)
prec_t, rec_t = prec[:-1], rec[:-1]  # align with thresholds (drop final P=1, R=0 sentinel)
denom = prec_t + rec_t
f1s = np.divide(2.0 * prec_t * rec_t, denom, out=np.zeros_like(denom), where=denom > 0)

best_idx = int(np.argmax(f1s))
best_t = float(thresh[best_idx])
best_f1 = float(f1s[best_idx])

assert f1_default == 0.0
assert np.isclose(best_t, 0.28)
assert np.isclose(best_f1, 0.75)
assert np.isclose(f1_score(y_val, (y_prob >= best_t).astype(int)), 0.75)
print(f"Default F1@0.50: {f1_default:.2f} | Best t*={best_t:.2f} -> F1={best_f1:.2f}")
```

**Leakage Takeaway:** Tuning threshold `t*` on the test set inflates reported F1 via post-hoc overfitting. Choose `t*` on validation (or out-of-fold predictions), freeze it, and apply it once to the locked test set.

---

## Solution 8 — Nested `GridSearchCV` Param Grid (`step__branch__param`)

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

pre = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer()), ("scaler", StandardScaler())]), ["amount", "age"]),
    ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["city"]),
])
pipe = Pipeline([
    ("preprocessor", pre),
    ("clf", LogisticRegression(max_iter=500)),
])

param_grid = {
    "preprocessor__num__imputer__strategy": ["mean", "median"],
    "preprocessor__num__scaler": [StandardScaler(), RobustScaler()],
    "clf__C": [0.1, 1.0],
}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
grid = GridSearchCV(
    pipe,
    param_grid=param_grid,
    cv=cv,
    scoring=["roc_auc", "average_precision"],
    refit="average_precision",
).fit(X, y)

assert len(grid.cv_results_["params"]) == 8
assert set(grid.best_params_.keys()) == set(param_grid.keys())
assert grid.best_score_ > 0.70
assert grid.best_estimator_.predict_proba(X_new).shape == (2, 2)
print("Best params:", grid.best_params_)
print(f"Best CV AP: {grid.best_score_:.4f}")
```

**Key Takeaway:** Nested `__` keys let `GridSearchCV` tune preprocessing choices *and* model hyperparameters simultaneously inside each CV fold — even swapping entire transformer objects!

---

## Solution 9 — Cost-Sensitive Threshold Selection & Expected Loss

```python
import numpy as np

y_val = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
y_prob = np.array([0.45, 0.38, 0.28, 0.42, 0.31, 0.20, 0.15, 0.10, 0.08, 0.02])
thresholds = np.array([0.05, 0.10, 0.20, 0.25, 0.28, 0.30, 0.40, 0.50])
FP_COST, FN_COST = 10, 100

preds = y_prob[:, None] >= thresholds[None, :]  # [N, T] = [10, 8]
y_col = y_val[:, None]                          # [N, 1] = [10, 1]

fp = ((preds == 1) & (y_col == 0)).sum(axis=0)  # [8]
fn = ((preds == 0) & (y_col == 1)).sum(axis=0)  # [8]
costs = fp * FP_COST + fn * FN_COST             # [8]

best_idx = int(np.argmin(costs))
best_t = float(thresholds[best_idx])
min_cost = int(costs[best_idx])
baseline_cost = int(costs[thresholds == 0.50][0])

assert costs.tolist() == [60, 50, 30, 20, 20, 120, 210, 300]
assert min_cost == 20 and best_t in (0.25, 0.28)
assert baseline_cost == 300
assert baseline_cost - min_cost == 280
print("Costs:", dict(zip(thresholds.tolist(), costs.tolist())))
print(f"Best t={best_t:.2f} | Cost=${min_cost} vs baseline=${baseline_cost} (saved ${baseline_cost - min_cost})")
```

**Key Takeaway:** F1 treats `FP` and `FN` symmetrically; real business decisions rarely do. Optimizing expected dollar loss aligns model cutoffs directly with operational cost.

---

## Solution 10 — Atomic `joblib` Round-Trip Serialization & Parity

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

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ["age"]),
    ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["city"]),
])
pipe = Pipeline([("pre", pre), ("clf", LogisticRegression())]).fit(X_train, y_train)

orig_proba = pipe.predict_proba(X_test)
orig_pred = pipe.predict(X_test)

with tempfile.TemporaryDirectory() as tmpdir:
    artifact_path = Path(tmpdir) / "churn_pipeline.joblib"
    joblib.dump(pipe, artifact_path, compress=3)
    assert artifact_path.exists() and artifact_path.stat().st_size > 0

    loaded = joblib.load(artifact_path)
    loaded_proba = loaded.predict_proba(X_test)
    loaded_pred = loaded.predict(X_test)

    assert np.allclose(orig_proba, loaded_proba, atol=1e-12)
    assert np.array_equal(orig_pred, loaded_pred)
    print(f"Saved {artifact_path.stat().st_size} bytes | Parity verified!")
```

**Security Takeaway:** `joblib` uses Python `pickle` under the hood, which can execute **arbitrary code** when deserializing untrusted files. Only call `joblib.load()` on artifacts created by your own verified build pipeline (and verify SHA-256 checksums or use `skops.io` for untrusted sharing).

---

[← Back to Day 23 Problems](../day_23.md) · [30-Day Index](../README.md) · [Day 24 Problems →](../day_24.md)
