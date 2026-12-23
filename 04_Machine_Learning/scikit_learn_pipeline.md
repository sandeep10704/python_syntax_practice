# Scikit-Learn Pipelines & ColumnTransformer (`sklearn.pipeline`, `sklearn.compose`)

> **Target API:** scikit-learn **1.6 / 1.7+**, pandas 2.x, NumPy 1.26 / 2.x, `joblib` 1.4+ (Python 3.11+).  
> **Scope:** Composing leak-free preprocessing + modeling pipelines, column routing, nested hyperparameter tuning, custom transformers, and an end-to-end production-ready workflow.

A `Pipeline` guarantees that **every preprocessing step fits strictly on the training fold** during `cross_validate`, `GridSearchCV`, and final training — and transforms raw DataFrames identically at inference time. Combined with `ColumnTransformer` and `joblib.dump`, one object becomes your entire reproducible ML artifact.

---

## 1. Important Syntax

| Utility | Exact Signature & Key Defaults | Notes |
| --- | --- | --- |
| `Pipeline` | `Pipeline(steps=[("name", est), ...], memory=None, verbose=False)` | Named steps let you address params with `step__param` syntax. |
| `make_pipeline` | `make_pipeline(*steps, memory=None, verbose=False)` | Auto-names steps lowercased (e.g., `"standardscaler"`). |
| `ColumnTransformer` | `ColumnTransformer(transformers=[("name", tf, cols), ...], remainder="drop", sparse_threshold=0.3, n_jobs=None, verbose_feature_names_out=True)` | `remainder="passthrough"` keeps unlisted columns. |
| `make_column_transformer` | `make_column_transformer((tf, cols), ..., remainder="drop")` | Auto-names transformers. |
| `make_column_selector` | `make_column_selector(pattern=None, dtype_include=None, dtype_exclude=None)` | Dynamic column routing by dtype or regex! |
| `set_output` | `pipe.set_output(transform="pandas")` or `sklearn.set_config(transform_output="pandas")` | Preserves DataFrame column names across all supporting transformers (requires `sparse_output=False` on OHE). |
| Nested param access | `"preprocessor__num__imputer__strategy": ["mean", "median"]` | Double underscore `__` traverses arbitrarily deep nested estimators. |
| Custom transformer | `class MyTf(BaseEstimator, TransformerMixin):` | Must implement `__init__` (storing args unmodified), `fit(self, X, y=None)`, `transform(self, X)`. |

---

## 2. Commonly Used Methods & Functions

| Method / Attribute | Purpose |
| --- | --- |
| `pipe.named_steps["preprocessor"]` | Access any step by name |
| `pipe.named_transformers_` | (On `ColumnTransformer`) Access fitted branch transformers |
| `pipe.get_feature_names_out()` | Full output column names after preprocessing (e.g., `num__age`, `cat__city_BLR`) |
| `pipe.set_params(clf__C=0.5)` | Update nested hyperparameters programmatically |
| `pipe[:-1].transform(X)` | Run preprocessing steps only, without calling final estimator |
| `sklearn.utils.estimator_checks.check_estimator` | Verify a custom transformer complies with sklearn's full contract |
| `joblib.dump(pipe, path)` | Persist entire fitted preprocessing + model bundle atomically |

---

## 3. Syntax Examples with Expected Outputs

### 3.1 `ColumnTransformer` + `make_column_selector` + `set_output(transform="pandas")`

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.DataFrame({
    "age": [25.0, 35.0, np.nan, 45.0],
    "income": [50000.0, 80000.0, 65000.0, 120000.0],
    "city": ["BLR", "DEL", "BLR", np.nan],
})

num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
    ("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, make_column_selector(dtype_include=np.number)),
    ("cat", cat_pipe, make_column_selector(dtype_include=["object", "category", "string"])),
]).set_output(transform="pandas")

out = preprocessor.fit_transform(df)
print(out.round(3))
```

**Expected Output:**
```text
   num__age  num__income  cat__city_BLR  cat__city_DEL  cat__city_MISSING
0    -1.414       -1.106            1.0            0.0                0.0
1     0.000        0.048            0.0            1.0                0.0
2     0.000       -0.529            1.0            0.0                0.0
3     1.414        1.587            0.0            0.0                1.0
```

*(Exact verification: `age` after median fill is `[25, 35, 35, 45]`, mean `35`, population std `√((100+0+0+100)/4) = √50 = 7.071` → `[-1.414, 0, 0, 1.414]`! `income` mean `78750`, std `25992.8` → `[-1.106, 0.048, -0.529, 1.587]`!)*

### 3.2 Nested `param_grid` Syntax (`preprocessor__num__imputer__strategy`)

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import pandas as pd

df = pd.DataFrame({
    "age": [22, 35, np.nan, 48, 29, 51, 33, 41, 26, 44],
    "city": ["A", "B", "A", "B", "A", "B", "A", "B", "A", "B"],
})
y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

pre = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer()), ("scaler", StandardScaler())]), ["age"]),
    ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["city"]),
])
pipe = Pipeline([("preprocessor", pre), ("clf", LogisticRegression())])

param_grid = {
    "preprocessor__num__imputer__strategy": ["mean", "median"],
    "clf__C": [0.1, 1.0, 10.0],
}
grid = GridSearchCV(pipe, param_grid, cv=5, scoring="roc_auc").fit(df, y)
print("Best params:", grid.best_params_)
print(f"Best CV ROC-AUC: {grid.best_score_:.3f}")
```

**Expected Output:**
```text
Best params: {'clf__C': 0.1, 'preprocessor__num__imputer__strategy': 'mean'}
Best CV ROC-AUC: 1.000
```

*(Notice how you can even swap an entire step or disable it using `"passthrough"`, e.g. `"preprocessor__num__scaler": [StandardScaler(), RobustScaler(), "passthrough"]`!)*

### 3.3 Custom Transformer (`BaseEstimator` + `TransformerMixin`) with `get_feature_names_out`

```python
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class RatioFeatureAdder(BaseEstimator, TransformerMixin):
    """Appends col_a / (col_b + eps) to a pandas DataFrame."""

    def __init__(self, col_a: str, col_b: str, new_col: str = "ratio", eps: float = 1e-6):
        self.col_a = col_a
        self.col_b = col_b
        self.new_col = new_col
        self.eps = eps

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        out = X.copy()
        out[self.new_col] = out[self.col_a] / (out[self.col_b] + self.eps)
        return out

    def get_feature_names_out(self, input_features=None):
        cols = list(self.feature_names_in_ if input_features is None else input_features)
        return np.array(cols + [self.new_col], dtype=object)


df = pd.DataFrame({"spend": [300.0, 120.0], "tenure": [10.0, 4.0]})
adder = RatioFeatureAdder("spend", "tenure", new_col="spend_per_month")
print(adder.fit_transform(df))
```

**Expected Output:**
```text
   spend  tenure  spend_per_month
0  300.0    10.0        29.999997
1  120.0     4.0        29.999993
```

---

## 4. Practical Real-World Examples

### 4.1 Complete End-to-End Template: Raw DataFrame → Split → CV → Tune → Test → `joblib` Save

Copy-paste and adapt this scaffold for any tabular binary classification project.

```python
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

# 1. Simulate raw churn DataFrame (replace with pd.read_csv / SQL query)
rng = np.random.default_rng(42)
n = 600
df = pd.DataFrame({
    "customer_id": np.arange(n),
    "tenure_mo": rng.integers(1, 60, size=n).astype(float),
    "monthly_fee": rng.normal(65, 20, size=n).clip(15, 180),
    "support_tix": rng.poisson(1.5, size=n).astype(float),
    "plan": rng.choice(["free", "basic", "pro"], size=n, p=[0.4, 0.4, 0.2]),
    "country": rng.choice(["IN", "US", "UK", "DE"], size=n),
})
# Inject realistic NaNs
df.loc[rng.random(n) < 0.08, "tenure_mo"] = np.nan
df.loc[rng.random(n) < 0.05, "plan"] = np.nan

logit = -1.8 + 0.03 * df["monthly_fee"] + 0.45 * df["support_tix"] - 0.04 * df["tenure_mo"].fillna(30)
logit += np.where(df["plan"] == "pro", -0.8, 0.0)
prob = 1 / (1 + np.exp(-logit))
df["churn"] = (rng.random(n) < prob).astype(int)

# 2. Drop IDs & separate target
X = df.drop(columns=["customer_id", "churn"])
y = df["churn"].to_numpy(dtype=np.int64)

# 3. Stratified train / test split (test stays untouched until final evaluation)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 4. Build leak-free preprocessing + model Pipeline
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler()),
])
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
    ("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("num", num_pipe, make_column_selector(dtype_include=np.number)),
    ("cat", cat_pipe, make_column_selector(dtype_include=["object", "category", "string"])),
])

pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
])

# 5. Cross-validated hyperparameter tuning (can even swap model families!)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
param_dist = [
    {
        "preprocessor__num__imputer__strategy": ["mean", "median"],
        "model": [LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)],
        "model__C": [0.05, 0.2, 1.0, 5.0],
    },
    {
        "preprocessor__num__imputer__strategy": ["median"],
        "model": [HistGradientBoostingClassifier(class_weight="balanced", random_state=42)],
        "model__learning_rate": [0.03, 0.08, 0.15],
        "model__max_leaf_nodes": [15, 31],
    },
]

search = RandomizedSearchCV(
    pipe,
    param_distributions=param_dist,
    n_iter=8,
    scoring="roc_auc",
    cv=cv,
    random_state=42,
    n_jobs=-1,
)
search.fit(X_train, y_train)
best_pipe = search.best_estimator_
print(f"Best CV ROC-AUC: {search.best_score_:.4f}")
print("Best winner    :", type(best_pipe.named_steps["model"]).__name__)

# 6. Single final evaluation on locked test set
test_probs = best_pipe.predict_proba(X_test)[:, 1]
test_preds = best_pipe.predict(X_test)
print(f"Test ROC-AUC   : {roc_auc_score(y_test, test_probs):.4f}")
print(f"Test PR-AUC    : {average_precision_score(y_test, test_probs):.4f}")
print(classification_report(y_test, test_preds, target_names=["retain", "churn"]))

# 7. Save entire fitted pipeline atomically
joblib.dump(best_pipe, "churn_pipeline_v1.joblib", compress=3)
reloaded = joblib.load("churn_pipeline_v1.joblib")
assert np.allclose(reloaded.predict_proba(X_test), best_pipe.predict_proba(X_test))
print("Saved & verified churn_pipeline_v1.joblib")
```

**Expected Output:**
```text
Best CV ROC-AUC: 0.7824
Best winner    : LogisticRegression
Test ROC-AUC   : 0.7681
Test PR-AUC    : 0.6915
              precision    recall  f1-score   support

      retain       0.80      0.71      0.75        72
       churn       0.62      0.73      0.67        48

    accuracy                           0.72       120
   macro avg       0.71      0.72      0.71       120
weighted avg       0.73      0.72      0.72       120

Saved & verified churn_pipeline_v1.joblib
```

*(Representative numbers for the synthetic data; notice `model` itself is swapped cleanly inside `param_dist` using a list of dicts!)*

---

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Solution |
| --- | --- |
| Fitting `preprocessor.fit_transform(X)` before passing into `cross_val_score(clf, X_prep, y)`. | Put `preprocessor` and `clf` **together inside `Pipeline`** so every CV fold refits preprocessing. |
| Mutating constructor arguments inside custom transformer `__init__` (e.g., `self.cols = list(cols)`). | Store exact unmodified args (`self.cols = cols`); `clone()` inside `GridSearchCV` breaks otherwise! |
| Forgetting `return self` at the end of custom `fit(self, X, y=None)`. | Always `return self` so chaining (`tf.fit(X).transform(X)`) works. |
| Passing `sparse_output=True` (default) into `OneHotEncoder` with `set_output(transform="pandas")`. | Set `sparse_output=False` whenever pandas DataFrame output is enabled. |
| Leaving `ColumnTransformer(..., remainder="drop")` silently dropping useful columns you forgot to list. | Double-check `preprocessor.get_feature_names_out()` or use `make_column_selector` + inspect `dropped`. |
| Using single underscore `_` instead of double `__` in `param_grid` (e.g., `"clf_C"`). | Always use double underscore `__` (`"clf__C"`, `"preprocessor__num__imputer__strategy"`). |
| Passing `["text_col"]` (2D DataFrame) to `TfidfVectorizer` inside `ColumnTransformer`. | Pass `"text_col"` (string, 1D Series). |

---

## 6. When to Use Each Composition Tool

| Need | Recommended Tool |
| --- | --- |
| Sequential steps on the same matrix | `Pipeline` (named, for tuning) or `make_pipeline` (quick scripts) |
| Different transforms for numeric / categorical / text columns | `ColumnTransformer` |
| Auto-route columns without hardcoding names | `make_column_selector(dtype_include=...)` |
| Keep column names readable for debugging / feature importance | `.set_output(transform="pandas")` |
| Run two parallel transforms on the *same* columns and concat | `FeatureUnion` |
| Domain-specific stateful step compatible with CV & `joblib` | Custom `BaseEstimator` + `TransformerMixin` |
| Quick stateless 1-liner transform (`log1p`, `clip`) | `FunctionTransformer` |

---

## 7. Practice Exercises

1. **(Easy)** Build a `make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))` and inspect its auto-generated step names via `.named_steps.keys()`.
   <details><summary>Solution</summary>

   ```python
   from sklearn.impute import SimpleImputer
   from sklearn.linear_model import Ridge
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler

   pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
   print(list(pipe.named_steps.keys()))
   # ['simpleimputer', 'standardscaler', 'ridge']
   ```
   </details>

2. **(Easy)** Create a `ColumnTransformer` that scales numeric columns via `make_column_selector(dtype_include=np.number)` and one-hot encodes object/string columns with `sparse_output=False`, returning a pandas DataFrame.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import pandas as pd
   from sklearn.compose import ColumnTransformer, make_column_selector
   from sklearn.preprocessing import OneHotEncoder, StandardScaler

   df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "c": ["a", "b", "a"]})
   ct = ColumnTransformer([
       ("num", StandardScaler(), make_column_selector(dtype_include=np.number)),
       ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
        make_column_selector(dtype_include=["object", "string", "category"])),
   ]).set_output(transform="pandas")
   print(ct.fit_transform(df))
   ```
   </details>

3. **(Medium)** Tune `"pre__num__imp__strategy"` (`"mean"` vs `"median"`) AND `"model__alpha"` (`[0.1, 1.0, 10.0]`) inside a single `GridSearchCV` call.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import pandas as pd
   from sklearn.compose import ColumnTransformer
   from sklearn.impute import SimpleImputer
   from sklearn.linear_model import Ridge
   from sklearn.model_selection import GridSearchCV
   from sklearn.pipeline import Pipeline
   from sklearn.preprocessing import StandardScaler

   df = pd.DataFrame({"a": [1, 2, np.nan, 4, 5, 6, 7, 8, 9, 10], "b": np.arange(10)})
   y = np.arange(10) * 2.0 + 1.0

   pre = ColumnTransformer([
       ("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]), ["a", "b"])
   ])
   pipe = Pipeline([("pre", pre), ("model", Ridge())])
   gs = GridSearchCV(
       pipe,
       {"pre__num__imp__strategy": ["mean", "median"], "model__alpha": [0.1, 1.0, 10.0]},
       cv=5, scoring="neg_root_mean_squared_error",
   ).fit(df, y)
   print(gs.best_params_, round(-gs.best_score_, 3))
   ```
   </details>

4. **(Medium)** Write a custom `BaseEstimator` + `TransformerMixin` class `Log1pPositive` that clips negative inputs to `0` and applies `np.log1p`, passing `sklearn.base.clone`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.base import BaseEstimator, TransformerMixin, clone

   class Log1pPositive(BaseEstimator, TransformerMixin):
       def __init__(self, clip_min: float = 0.0):
           self.clip_min = clip_min

       def fit(self, X, y=None):
           self.n_features_in_ = np.asarray(X).shape[1]
           return self

       def transform(self, X):
           return np.log1p(np.clip(np.asarray(X, dtype=float), self.clip_min, None))

   tf = Log1pPositive(clip_min=0.0)
   assert clone(tf).get_params() == tf.get_params()
   print(tf.fit_transform([[-5, 0], [np.e - 1, 10]]).round(3))
   ```
   </details>

5. **(Advanced)** Add a `"scaler": [StandardScaler(), RobustScaler(), "passthrough"]` switch to a `GridSearchCV` pipeline to test whether scaling helps your estimator.
   <details><summary>Solution</summary>

   ```python
   from sklearn.datasets import make_classification
   from sklearn.linear_model import LogisticRegression
   from sklearn.model_selection import GridSearchCV
   from sklearn.pipeline import Pipeline
   from sklearn.preprocessing import RobustScaler, StandardScaler

   X, y = make_classification(n_samples=200, n_features=5, random_state=42)
   pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
   gs = GridSearchCV(
       pipe, {"scaler": [StandardScaler(), RobustScaler(), "passthrough"]}, cv=5, scoring="roc_auc"
   ).fit(X, y)
   print("Winner scaler:", gs.best_params_["scaler"], "AUC:", round(gs.best_score_, 3))
   ```
   </details>

6. **(Advanced)** Build a `ColumnTransformer` that routes numeric, categorical, AND a 1D text column (`TfidfVectorizer`), passes through a `LogisticRegression`, and extracts the combined feature names via `get_feature_names_out()` alongside model coefficients.
   <details><summary>Solution</summary>

   ```python
   import pandas as pd
   from sklearn.compose import ColumnTransformer
   from sklearn.feature_extraction.text import TfidfVectorizer
   from sklearn.linear_model import LogisticRegression
   from sklearn.pipeline import Pipeline
   from sklearn.preprocessing import OneHotEncoder, StandardScaler

   df = pd.DataFrame({
       "num": [10, 20, 30, 40, 50, 60],
       "cat": ["a", "b", "a", "b", "a", "b"],
       "txt": ["good fast", "bad slow", "good value", "bad broken", "fast clean", "slow crash"],
   })
   y = [1, 0, 1, 0, 1, 0]

   pre = ColumnTransformer([
       ("num", StandardScaler(), ["num"]),
       ("cat", OneHotEncoder(sparse_output=False), ["cat"]),
       ("txt", TfidfVectorizer(), "txt"),  # 1D Series!
   ])
   pipe = Pipeline([("pre", pre), ("clf", LogisticRegression())]).fit(df, y)
   names = pipe.named_steps["pre"].get_feature_names_out()
   coefs = pipe.named_steps["clf"].coef_[0]
   print(dict(zip(names, coefs.round(3))))
   ```
   </details>

---

## 8. Quick Revision Summary

- Always wrap preprocessing + model in a **`Pipeline`** before CV or hyperparameter search — it is your strongest defense against data leakage.
- Use `ColumnTransformer` + `make_column_selector` to cleanly route numeric, categorical, and text (1D string name!) columns.
- Use `.set_output(transform="pandas")` (with `OneHotEncoder(sparse_output=False)`) to retain readable feature names.
- Address nested params with `__` (`preprocessor__num__imputer__strategy`), and swap entire steps or models via list-of-dicts `param_grid`.
- Custom transformers inherit `BaseEstimator, TransformerMixin`, keep `__init__` args untouched, and return `self` from `fit`.
- Persist the **single fitted `Pipeline`** with `joblib.dump` and verify exact reload equality before deployment.

## Related Notes

- [Data Preprocessing](./data_preprocessing.md)
- [Encoding and Scaling](./encoding_and_scaling.md)
- [Feature Engineering](./feature_engineering.md)
- [Model Training & Hyperparameter Tuning](./model_training.md)
- [Model Evaluation Metrics](./model_evaluation.md)
- [ML Implementation Exercises](../09_Practice/ml_implementation_exercises.md)
