# Model Training & Hyperparameter Tuning (`sklearn` Estimator API)

> **Target API:** scikit-learn **1.6 / 1.7+**, `joblib` 1.4+, NumPy 1.26 / 2.x (Python 3.11+).  
> **Scope:** Exact estimator signatures, unified API methods, cross-validation runners, hyperparameter search, class imbalance handling, and model persistence.

Every supervised estimator in scikit-learn shares a single uniform contract: `fit(X, y)` → `predict(X)` (plus `predict_proba` / `decision_function` and `score`). Third-party libraries like **XGBoost** (`XGBClassifier`, `XGBRegressor`) and **LightGBM** (`LGBMClassifier`, `LGBMRegressor`) mirror this exact interface so they drop directly into `Pipeline`, `cross_validate`, and `GridSearchCV`.

---

## 1. Important Syntax

### Unified Estimator API

| Method | Signature | Returns | Notes |
| --- | --- | --- | --- |
| `fit` | `est.fit(X_train, y_train, **params)` | `self` (fitted estimator) | All learned parameters end with `_` (e.g., `coef_`, `classes_`). |
| `predict` | `est.predict(X)` | Class labels (cls) or continuous values (reg) | Uses threshold `0.5` internally for binary classifiers. |
| `predict_proba` | `est.predict_proba(X)` | Shape `(n_samples, n_classes)` | Positive-class probability is `[:, 1]`. Requires `SVC(probability=True)`. |
| `decision_function` | `est.decision_function(X)` | Signed margin / logit score | Faster & cleaner input for `roc_auc_score` on `SVC`/`LinearSVC`. |
| `score` | `est.score(X, y)` | `accuracy` (cls) or `R²` (reg) | Quick sanity check only; prefer explicit metrics from `sklearn.metrics`. |

### Key Models Quick Reference

| Model | Exact Signature & Key Tuning Params | Needs Scaling? | Imbalance Support |
| --- | --- | --- | --- |
| `LogisticRegression` | `LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=100, class_weight=None, random_state=None)` | Yes | `class_weight="balanced"` |
| `Ridge` | `Ridge(alpha=1.0, solver="auto", random_state=None)` | Yes | N/A (reg) |
| `Lasso` | `Lasso(alpha=1.0, max_iter=1000, random_state=None)` | Yes | N/A (reg) |
| `ElasticNet` | `ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=1000, random_state=None)` | Yes | N/A (reg) |
| `RandomForestClassifier` / `Regressor` | `RandomForestClassifier(n_estimators=100, max_depth=None, min_samples_leaf=1, max_features="sqrt", class_weight=None, n_jobs=-1, random_state=None)` | No | `"balanced"` / `"balanced_subsample"` |
| `HistGradientBoostingClassifier` / `Regressor` | `HistGradientBoostingClassifier(learning_rate=0.1, max_iter=100, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0, categorical_features="from_dtype", class_weight=None, early_stopping="auto", random_state=None)` | No | `class_weight="balanced"` |
| `SVC` / `SVR` | `SVC(C=1.0, kernel="rbf", gamma="scale", probability=False, class_weight=None, random_state=None)` | Yes | `class_weight="balanced"` |
| `KNeighborsClassifier` / `Regressor` | `KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="minkowski", n_jobs=-1)` | Yes | `weights="distance"` (partial) |

> **Version notes (sklearn 1.5–1.7+):**
> - `LogisticRegression(..., multi_class=...)` was **deprecated in 1.5 and removed in 1.7**; multinomial loss is now used automatically for multiclass targets.
> - `HistGradientBoosting*` handles `NaN`s natively and accepts `categorical_features="from_dtype"` for pandas `category` columns.

---

## 2. Commonly Used Methods & Functions

| Function / Class | Exact Key Signature | Purpose |
| --- | --- | --- |
| `cross_val_score` | `cross_val_score(est, X, y, cv=5, scoring=None, groups=None, n_jobs=-1)` | Quick 1-metric CV score array |
| `cross_validate` | `cross_validate(est, X, y, cv=5, scoring=None, return_train_score=False, return_estimator=False, groups=None, n_jobs=-1)` | Multi-metric CV + fit/score times + overfitting check |
| `GridSearchCV` | `GridSearchCV(est, param_grid, scoring=None, cv=5, refit=True, n_jobs=-1, return_train_score=False)` | Exhaustive grid search over small discrete spaces |
| `RandomizedSearchCV` | `RandomizedSearchCV(est, param_distributions, n_iter=10, scoring=None, cv=5, refit=True, random_state=None, n_jobs=-1)` | Fast random sampling over wide/continuous distributions |
| `joblib.dump` / `joblib.load` | `joblib.dump(obj, "model.joblib", compress=3)` / `joblib.load("model.joblib")` | Fast serialization for fitted sklearn Pipelines & NumPy arrays |

> **Drop-in XGBoost / LightGBM note:** Both libraries implement `.fit()`, `.predict()`, `.predict_proba()`, and `.score()`.
> - **XGBoost:** `from xgboost import XGBClassifier` (`n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `scale_pos_weight=n_neg/n_pos`, `eval_metric="logloss"`).
> - **LightGBM:** `from lightgbm import LGBMClassifier` (`n_estimators`, `learning_rate`, `num_leaves`, `min_child_samples`, `subsample`, `class_weight="balanced"`).

---

## 3. Syntax Examples with Expected Outputs

### 3.1 `LogisticRegression` Unified API (`fit`, `predict`, `predict_proba`, `decision_function`)

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X_train = np.array([[-2.0, 0.1], [-1.0, 0.2], [1.0, 0.8], [2.0, 0.9]])
y_train = np.array([0, 0, 1, 1])
X_new = np.array([[0.0, 0.5], [1.5, 0.85]])

model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, random_state=42))
model.fit(X_train, y_train)

print("classes_         :", model.classes_.tolist())
print("predict          :", model.predict(X_new).tolist())
print("predict_proba    :\n", model.predict_proba(X_new).round(3))
print("decision_function:", model.decision_function(X_new).round(3))
print("train score      :", model.score(X_train, y_train))
```

**Expected Output:**
```text
classes_         : [0, 1]
predict          : [0, 1]
predict_proba    :
 [[0.5   0.5  ]
 [0.162 0.838]]
decision_function: [0.    1.644]
train score      : 1.0
```

*(By exact symmetry around `(0.0, 0.5)`, `decision_function([0.0, 0.5]) == 0.0` and `predict_proba([0.0, 0.5]) == [0.5, 0.5]`!)*

### 3.2 `cross_validate` with Multiple Metrics & Train/Val Overfit Check

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

X, y = make_classification(
    n_samples=300, n_features=10, n_informative=4, weights=[0.85, 0.15], random_state=42
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
clf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)

res = cross_validate(
    clf, X, y, cv=cv,
    scoring=["roc_auc", "average_precision", "f1"],
    return_train_score=True,
    n_jobs=-1,
)
for metric in ["roc_auc", "average_precision", "f1"]:
    tr = res[f"train_{metric}"].mean()
    va = res[f"test_{metric}"].mean()
    print(f"{metric:18s} | train={tr:.3f} | val={va:.3f}")
```

**Expected Output:**
```text
roc_auc            | train=1.000 | val=0.928
average_precision  | train=1.000 | val=0.795
f1                 | train=1.000 | val=0.692
```

*(Representative output; notice `train=1.000` vs lower `val` flags unregularized tree memorization — tune `max_depth` / `min_samples_leaf`!)*

### 3.3 `RandomizedSearchCV` with `scipy.stats` Distributions

```python
from scipy.stats import loguniform, randint
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

X, y = make_classification(n_samples=400, n_features=8, n_informative=4, random_state=42)
param_dist = {
    "learning_rate": loguniform(1e-2, 3e-1),
    "max_leaf_nodes": randint(7, 63),
    "min_samples_leaf": randint(5, 50),
    "l2_regularization": loguniform(1e-3, 10.0),
}

search = RandomizedSearchCV(
    estimator=HistGradientBoostingClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=15,
    scoring="roc_auc",
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    random_state=42,
    n_jobs=-1,
)
search.fit(X, y)
print(f"Best CV ROC-AUC: {search.best_score_:.4f}")
print("Best params:", search.best_params_)
```

**Expected Output:**
```text
Best CV ROC-AUC: 0.9412
Best params: {'l2_regularization': 0.142, 'learning_rate': 0.089, 'max_leaf_nodes': 19, 'min_samples_leaf': 14}
```

*(Representative output; `search.best_estimator_` is automatically refitted on the full `X, y` because `refit=True` by default.)*

### 3.4 Saving & Reloading a Trained Model with `joblib`

```python
import joblib
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_regression(n_samples=100, n_features=3, noise=1.0, random_state=42)
pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, y)

# Save the ENTIRE pipeline (scaler + model together!)
joblib.dump(pipe, "ridge_pipeline.joblib", compress=3)

# Load later in inference service
loaded = joblib.load("ridge_pipeline.joblib")
preds = loaded.predict(X[:2])
print("Exact match:", (preds == pipe.predict(X[:2])).all())
```

**Expected Output:**
```text
Exact match: True
```

*(Always record your `sklearn.__version__` alongside saved `.joblib` artifacts — pickles aren't guaranteed compatible across major scikit-learn versions.)*

---

## 4. Practical Real-World Examples

### 4.1 Model Comparison Benchmark (Imbalanced Churn Task)

Compare linear, random forest, and histogram gradient boosting baselines under the **exact same CV folds** before spending time tuning one model.

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=600, n_features=12, n_informative=5, weights=[0.9, 0.1], random_state=42
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
    "RF": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1),
    "HistGB": HistGradientBoostingClassifier(class_weight="balanced", max_iter=200, early_stopping=True, random_state=42),
}

for name, est in models.items():
    out = cross_validate(est, X, y, cv=cv, scoring=["roc_auc", "average_precision"], n_jobs=-1)
    print(f"{name:8s} | ROC-AUC: {out['test_roc_auc'].mean():.3f} | PR-AUC: {out['test_average_precision'].mean():.3f}")
```

**Expected Output:**
```text
LogReg   | ROC-AUC: 0.864 | PR-AUC: 0.562
RF       | ROC-AUC: 0.915 | PR-AUC: 0.728
HistGB   | ROC-AUC: 0.931 | PR-AUC: 0.764
```

*(Representative benchmark output.)*

### 4.2 `GridSearchCV` with Multi-Metric Scoring & Explicit `refit`

```python
from sklearn.datasets import make_regression
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_regression(n_samples=250, n_features=8, n_informative=4, noise=10.0, random_state=42)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", ElasticNet(max_iter=5000, random_state=42)),
])

param_grid = {
    "model__alpha": [0.01, 0.1, 1.0, 10.0],
    "model__l1_ratio": [0.2, 0.5, 0.8],
}

grid = GridSearchCV(
    pipe,
    param_grid=param_grid,
    scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"},
    refit="rmse",  # must name which metric selects best_estimator_ when scoring is a dict!
    cv=KFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1,
)
grid.fit(X, y)
print(f"Best RMSE: {-grid.best_score_:.3f} | Params: {grid.best_params_}")
```

**Expected Output:**
```text
Best RMSE: 10.284 | Params: {'model__alpha': 0.1, 'model__l1_ratio': 0.8}
```

*(Note the `neg_` sign convention: scikit-learn optimizers ALWAYS maximize scores, so loss metrics are negated!)*

---

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Solution |
| --- | --- |
| Passing `scoring="rmse"` (raises `InvalidParameterError`). | Use **`scoring="neg_root_mean_squared_error"`** and negate the returned score. |
| Passing `scoring=["roc_auc", "f1"]` to `GridSearchCV` without specifying `refit="roc_auc"`. | Set `refit` to a single metric name (or `False`) when scoring multiple metrics. |
| Using `LogisticRegression(multi_class="multinomial")`. | Drop `multi_class` (deprecated in 1.5, removed in 1.7; multinomial is automatic). |
| Using `LogisticRegression()` default `max_iter=100` and ignoring `ConvergenceWarning`. | Scale features first and increase `max_iter=1000` (or try `solver="saga"` for huge datasets). |
| Confusing `C` in `LogisticRegression`/`SVC` with `alpha` in `Ridge`/`Lasso`. | `C = 1 / alpha`: **smaller `C`** = stronger regularization; **larger `alpha`** = stronger regularization. |
| Saving only `model` with `joblib.dump` and forgetting the scaler/encoder. | Save the **entire `Pipeline`** (`joblib.dump(pipe, ...)`). |
| Loading untrusted `.joblib` / `.pkl` files from external sources. | `joblib` uses pickle under the hood — never unpickle untrusted files (arbitrary code execution risk). |

---

## 6. When to Use Each Model / Search Method

| Situation | Recommended Choice |
| --- | --- |
| Fast interpretable linear baseline (classification) | `StandardScaler` → `LogisticRegression(C=..., class_weight="balanced")` |
| Linear regression with correlated features | `Ridge` (L2); `ElasticNet` if feature sparsity is also wanted |
| Feature-selection-friendly sparse linear regression | `Lasso` (L1) |
| Tabular data with mixed nonlinear interactions (fast, strong default) | `HistGradientBoosting*` (or `LightGBM` / `XGBoost`) |
| Robust ensemble with minimal tuning (<100k rows) | `RandomForest*` (`max_features="sqrt"`, `min_samples_leaf=2..10`) |
| Small/medium continuous smooth boundaries (<20k rows) | `StandardScaler` → `SVC(kernel="rbf")` / `SVR` |
| Small dataset, 2–3 discrete hyperparameters | `GridSearchCV` |
| Wide / continuous hyperparameter ranges (>30 combos) | `RandomizedSearchCV` (`n_iter=30..100` with `loguniform`) |
| Severe class imbalance (1–10% positive) | `class_weight="balanced"` + threshold tuning on PR curve (`average_precision`) |

---

## 7. Practice Exercises

1. **(Easy)** Fit a `LogisticRegression` on `make_classification` inside a `StandardScaler` pipeline and print `predict_proba` for the first 3 rows alongside `predict`.
   <details><summary>Solution</summary>

   ```python
   from sklearn.datasets import make_classification
   from sklearn.linear_model import LogisticRegression
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler

   X, y = make_classification(n_samples=150, n_features=5, random_state=42)
   pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
   print("Probs:\n", pipe.predict_proba(X[:3]).round(3))
   print("Preds:", pipe.predict(X[:3]).tolist())
   ```
   </details>

2. **(Easy)** Run `cross_val_score` with `Ridge(alpha=1.0)` on `make_regression` and report positive RMSE (remembering the `neg_` convention).
   <details><summary>Solution</summary>

   ```python
   from sklearn.datasets import make_regression
   from sklearn.linear_model import Ridge
   from sklearn.model_selection import cross_val_score

   X, y = make_regression(n_samples=200, n_features=6, noise=8.0, random_state=42)
   neg_rmse = cross_val_score(Ridge(alpha=1.0), X, y, cv=5, scoring="neg_root_mean_squared_error")
   print(f"CV RMSE: {(-neg_rmse).mean():.3f} ± {neg_rmse.std():.3f}")
   ```
   </details>

3. **(Medium)** Compare `train` vs `val` F1 scores of `RandomForestClassifier(max_depth=None)` vs `max_depth=5` using `cross_validate(..., return_train_score=True)`.
   <details><summary>Solution</summary>

   ```python
   from sklearn.datasets import make_classification
   from sklearn.ensemble import RandomForestClassifier
   from sklearn.model_selection import cross_validate

   X, y = make_classification(n_samples=300, n_features=12, n_informative=4, random_state=42)
   for depth in [None, 5]:
       res = cross_validate(
           RandomForestClassifier(n_estimators=100, max_depth=depth, random_state=42),
           X, y, cv=5, scoring="f1", return_train_score=True,
       )
       print(f"depth={str(depth):4s} | train={res['train_score'].mean():.3f} | val={res['test_score'].mean():.3f}")
   ```
   </details>

4. **(Medium)** Tune `SVC` (`C` and `gamma`) using `RandomizedSearchCV` with `loguniform` distributions inside a `StandardScaler` pipeline, optimizing `roc_auc`.
   <details><summary>Solution</summary>

   ```python
   from scipy.stats import loguniform
   from sklearn.datasets import make_classification
   from sklearn.model_selection import RandomizedSearchCV
   from sklearn.pipeline import Pipeline
   from sklearn.preprocessing import StandardScaler
   from sklearn.svm import SVC

   X, y = make_classification(n_samples=250, n_features=6, random_state=42)
   pipe = Pipeline([("sc", StandardScaler()), ("svc", SVC())])
   search = RandomizedSearchCV(
       pipe,
       {"svc__C": loguniform(1e-2, 1e2), "svc__gamma": loguniform(1e-3, 1e0)},
       n_iter=15, scoring="roc_auc", cv=5, random_state=42, n_jobs=-1,
   ).fit(X, y)
   print(search.best_score_.round(3), search.best_params_)
   ```
   </details>

5. **(Advanced)** Train a `HistGradientBoostingClassifier` on a pandas DataFrame containing both a `NaN` numeric column and a `category` dtype column **without** any external imputer or encoder.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import pandas as pd
   from sklearn.ensemble import HistGradientBoostingClassifier

   df = pd.DataFrame({
       "num": [1.0, np.nan, 3.0, 4.0, 2.0, np.nan, 5.0, 6.0],
       "cat": pd.Series(["a", "b", "a", "c", "b", "a", "c", "c"], dtype="category"),
   })
   y = np.array([0, 0, 0, 1, 0, 0, 1, 1])
   clf = HistGradientBoostingClassifier(
       categorical_features="from_dtype", min_samples_leaf=1, random_state=42
   ).fit(df, y)
   print("Preds:", clf.predict(df).tolist())
   ```
   </details>

6. **(Advanced)** Save a tuned `GridSearchCV.best_estimator_` pipeline with `joblib.dump`, reload it, and verify predictions match identically on held-out `X_test`.
   <details><summary>Solution</summary>

   ```python
   import joblib
   import numpy as np
   from sklearn.datasets import make_classification
   from sklearn.linear_model import LogisticRegression
   from sklearn.model_selection import GridSearchCV, train_test_split
   from sklearn.pipeline import Pipeline
   from sklearn.preprocessing import StandardScaler

   X, y = make_classification(n_samples=200, n_features=5, random_state=42)
   X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
   pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression())])
   gs = GridSearchCV(pipe, {"lr__C": [0.1, 1.0, 10.0]}, cv=5).fit(X_tr, y_tr)
   joblib.dump(gs.best_estimator_, "best_clf.joblib")
   reloaded = joblib.load("best_clf.joblib")
   assert np.allclose(gs.predict_proba(X_te), reloaded.predict_proba(X_te))
   print("Verified exact reload match!")
   ```
   </details>

---

## 8. Quick Revision Summary

- All sklearn estimators (and XGBoost/LightGBM wrappers) share `fit` / `predict` / `predict_proba` / `decision_function` / `score`.
- Use `cross_validate(..., return_train_score=True)` to compare multiple metrics and diagnose overfitting simultaneously.
- Remember `neg_` prefixes in `scoring=` (`"neg_root_mean_squared_error"`, `"neg_log_loss"`), and pass `refit="<metric>"` for multi-metric searches.
- Use `C = 1/alpha` mental mapping: smaller `C` = stronger penalty in `LogisticRegression`/`SVC`.
- `multi_class` in `LogisticRegression` was deprecated in 1.5 and removed in 1.7.
- Always serialize the **complete `Pipeline`** with `joblib.dump` / `joblib.load`.

## Related Notes

- [Train / Test Split & Cross-Validation](./train_test_split.md)
- [Model Evaluation Metrics](./model_evaluation.md)
- [Scikit-Learn Pipelines](./scikit_learn_pipeline.md)
- [PyTorch Training Loops](../05_Deep_Learning/training_loops.md)
- [ML Implementation Exercises](../09_Practice/ml_implementation_exercises.md)
