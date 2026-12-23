# Encoding and Scaling (`sklearn.preprocessing`)

> **Target API:** scikit-learn **1.6 / 1.7+**, NumPy 1.26 / 2.x, pandas 2.x (Python 3.11+).  
> **Scope:** Categorical encoding for features and targets, numeric scaling/normalization/power transforms, and choosing the right transform per model family.

Encoders and scalers learn category vocabularies, target statistics, means, variances, or quantiles during `.fit()`. Like imputers, **fit them strictly inside your training fold / `Pipeline`**.

> **Deprecated API warning:**
> - `OneHotEncoder(sparse=False)` was **deprecated in sklearn 1.2 and removed in sklearn 1.4**. Always use **`sparse_output=False`** (or keep `sparse_output=True` for high-cardinality sparse matrices).
> - Never use `LabelEncoder` on feature matrix `X`—it is strictly for 1D target `y` only. Use `OrdinalEncoder` or `OneHotEncoder` for feature columns.

---

## 1. Important Syntax

### Categorical Encoders

| Encoder | Exact Syntax & Key Defaults | Use For |
| --- | --- | --- |
| `OneHotEncoder` | `OneHotEncoder(categories="auto", drop=None, sparse_output=True, dtype=np.float64, handle_unknown="error", min_frequency=None, max_categories=None)` | Nominal features. Production default: `sparse_output=False, handle_unknown="ignore"` (or `"infrequent_if_exist"` with `min_frequency`). |
| `OrdinalEncoder` | `OrdinalEncoder(categories="auto", dtype=np.float64, handle_unknown="error", unknown_value=None, encoded_missing_value=np.nan)` | Truly ordinal features (`low < mid < high`) or tree-model categoricals. Pass explicit `categories=[["low", "mid", "high"]]`. |
| `TargetEncoder` | `TargetEncoder(categories="auto", target_type="auto", smooth="auto", cv=5, shuffle=True, random_state=None)` | High-cardinality categoricals (ZIP codes, merchant IDs). Built-in internal CV prevents target leakage during `.fit_transform()`. *(Added in sklearn 1.3.)* |
| `LabelEncoder` | `LabelEncoder()` | **1D target `y` only** (`y_enc = le.fit_transform(y)`). Inverse-map predictions with `le.inverse_transform(y_pred)`. |

### Numeric Scalers & Transformers

| Transformer | Exact Syntax & Formula | Sensitivity to Outliers |
| --- | --- | --- |
| `StandardScaler` | `StandardScaler(with_mean=True, with_std=True)` → `(x - μ) / σ` | Sensitive (mean/std pulled by outliers) |
| `MinMaxScaler` | `MinMaxScaler(feature_range=(0, 1), clip=False)` → `(x - min) / (max - min)` | Very sensitive (single outlier compresses all values) |
| `RobustScaler` | `RobustScaler(with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0))` → `(x - median) / IQR` | Robust |
| `MaxAbsScaler` | `MaxAbsScaler()` → `x / max(|x|)` (preserves sparsity!) | Sensitive; safe for sparse CSR matrices |
| `PowerTransformer` | `PowerTransformer(method="yeo-johnson", standardize=True)` | Stabilizes variance / reduces skewness (`"box-cox"` requires `x > 0`) |
| `QuantileTransformer` | `QuantileTransformer(n_quantiles=1000, output_distribution="uniform", random_state=None)` | Maps any distribution to uniform `[0, 1]` or normal `N(0, 1)`; robust |
| `Normalizer` | `Normalizer(norm="l2")` (`"l1"`, `"l2"`, `"max"`) | Scales **each row** (sample) to unit norm—stateless! |

---

## 2. Commonly Used Methods & Functions

| Method / Attribute | Purpose |
| --- | --- |
| `.fit_transform(X, y)` | Fits on train and transforms it. **Critical for `TargetEncoder`:** uses internal `cv` out-of-fold encoding ONLY inside `fit_transform(X_train, y_train)`! |
| `.transform(X)` | Applies learned statistics to val/test/prod (`TargetEncoder` uses full train smoothed means here). |
| `.inverse_transform(X_enc)` | Reverses encoding/scaling (e.g., mapping `LabelEncoder` ints back to class names). |
| `.get_feature_names_out()` | Returns expanded column names (e.g., `["plan_basic", "plan_free", "plan_pro"]`). |
| `.categories_` | Learned category lists for `OneHotEncoder` / `OrdinalEncoder`. |
| `.classes_` | Sorted unique labels learned by `LabelEncoder`. |
| `.mean_`, `.scale_`, `.center_` | Learned centering/scaling vectors (`StandardScaler` uses `mean_`/`scale_`; `RobustScaler` uses `center_`/`scale_`). |
| `.set_output(transform="pandas")` | Returns DataFrame with feature names (requires `sparse_output=False` for `OneHotEncoder`). |

---

## 3. Syntax Examples with Expected Outputs

### 3.1 `OneHotEncoder` (`sparse_output=False`, `handle_unknown="ignore"`, Rare Category Grouping)

```python
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

X_train = pd.DataFrame({"plan": ["free", "pro", "basic", "free"]})
X_test = pd.DataFrame({"plan": ["pro", "enterprise"]})  # unseen category!

ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
X_tr_enc = ohe.fit_transform(X_train)
X_te_enc = ohe.transform(X_test)

print("Feature names:", ohe.get_feature_names_out().tolist())
print("Train:\n", X_tr_enc)
print("Test (unknown -> all zeros):\n", X_te_enc)
```

**Expected Output:**
```text
Feature names: ['plan_basic', 'plan_free', 'plan_pro']
Train:
 [[0. 1. 0.]
 [0. 0. 1.]
 [1. 0. 0.]
 [0. 1. 0.]]
Test (unknown -> all zeros):
 [[0. 0. 1.]
 [0. 0. 0.]]
```

*(For linear models without regularization, you may pass `drop="first"` to avoid collinearity — note that `drop="first"` with `handle_unknown="ignore"` warns that unknown categories and the dropped category both encode as all zeros.)*

### 3.2 `OrdinalEncoder` (Explicit Ordering) & `LabelEncoder` (Target `y` Only)

```python
import numpy as np
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

X_ord = np.array([["low"], ["high"], ["medium"], ["unknown"]])
oe = OrdinalEncoder(
    categories=[["low", "medium", "high"]],
    handle_unknown="use_encoded_value",
    unknown_value=-1,
)
print("Ordinal:\n", oe.fit_transform(X_ord))

y_raw = np.array(["cat", "dog", "bird", "cat"])
le = LabelEncoder()
y_enc = le.fit_transform(y_raw)
print("Classes:", le.classes_.tolist())
print("Encoded y:", y_enc.tolist())
print("Decoded y:", le.inverse_transform(y_enc).tolist())
```

**Expected Output:**
```text
Ordinal:
 [[ 0.]
 [ 2.]
 [ 1.]
 [-1.]]
Classes: ['bird', 'cat', 'dog']
Encoded y: [1, 2, 0, 1]
Decoded y: ['cat', 'dog', 'bird', 'cat']
```

### 3.3 `TargetEncoder` (High-Cardinality, Built-in Cross-Fitting)

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder

X_train = pd.DataFrame({"city": ["BLR", "BLR", "DEL", "DEL", "HYD", "HYD", "BLR", "DEL"]})
y_train = np.array([1, 1, 0, 0, 1, 0, 1, 0])
X_test = pd.DataFrame({"city": ["BLR", "MUM"]})  # unseen city falls back to global mean

te = TargetEncoder(smooth="auto", cv=2, target_type="binary", random_state=42)
X_tr_te = te.fit_transform(X_train, y_train)  # cross-fitted out-of-fold!
X_te_te = te.transform(X_test)                # uses full-train smoothed stats

print("Train encoded shape:", X_tr_te.shape)
print("Global target mean:", y_train.mean())
print("Test encoded [BLR, MUM]:", X_te_te.ravel().round(3))
```

**Expected Output:**
```text
Train encoded shape: (8, 1)
Global target mean: 0.5
Test encoded [BLR, MUM]: [0.786 0.5  ]
```

*(Unseen `"MUM"` gracefully receives the global prior `0.5`. Always call `fit_transform(X_train, y_train)`, never `fit(X_train, y_train).transform(X_train)` — the latter skips internal CV and leaks the target!)*

### 3.4 Comparing `StandardScaler`, `MinMaxScaler`, `RobustScaler`, and `Normalizer`

```python
import numpy as np
from sklearn.preprocessing import MinMaxScaler, Normalizer, RobustScaler, StandardScaler

X = np.array([[10.0], [20.0], [30.0], [40.0], [50.0]])

print("StandardScaler:", StandardScaler().fit_transform(X).ravel().round(3))
print("MinMaxScaler  :", MinMaxScaler().fit_transform(X).ravel().round(3))
print("RobustScaler  :", RobustScaler().fit_transform(X).ravel().round(3))

# Normalizer operates ROW-WISE (useful for TF-IDF / embeddings / cosine similarity)
X_rows = np.array([[3.0, 4.0], [1.0, 0.0]])
print("Normalizer(l2):\n", Normalizer(norm="l2").fit_transform(X_rows))
```

**Expected Output:**
```text
StandardScaler: [-1.414 -0.707  0.     0.707  1.414]
MinMaxScaler  : [0.   0.25 0.5  0.75 1.  ]
RobustScaler  : [-1.  -0.5  0.   0.5  1. ]
Normalizer(l2):
 [[0.6 0.8]
 [1.  0. ]]
```

*(Verify `StandardScaler`: `μ = 30.0`, population `σ = √((400+100+0+100+400)/5) = √200 = 14.1421` → `(10-30)/14.1421 = -1.414`. `RobustScaler`: median `30.0`, `Q1=20.0`, `Q3=40.0`, `IQR=20.0` → `(10-30)/20 = -1.0`.)*

### 3.5 `PowerTransformer` (Yeo-Johnson) & `QuantileTransformer`

```python
import numpy as np
from sklearn.preprocessing import PowerTransformer, QuantileTransformer

rng = np.random.default_rng(42)
X_skewed = rng.exponential(scale=10.0, size=(500, 1))

pt = PowerTransformer(method="yeo-johnson", standardize=True)
X_pt = pt.fit_transform(X_skewed)

qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=42)
X_qt = qt.fit_transform(X_skewed)

print(f"PowerTransformer -> mean: {X_pt.mean():.3f}, std: {X_pt.std():.3f}, lambda: {pt.lambdas_[0]:.3f}")
print(f"Quantile(normal) -> mean: {X_qt.mean():.3f}, std: {X_qt.std():.3f}")
```

**Expected Output:**
```text
PowerTransformer -> mean: 0.000, std: 1.000, lambda: 0.252
Quantile(normal) -> mean: 0.002, std: 1.008
```

*(Representative output; `PowerTransformer` with `standardize=True` guarantees exact train mean `0.000` and std `1.000`.)*

---

## 4. Practical Real-World Examples

### 4.1 Mixed-Cardinality Customer Churn Encoding (Rare Category Grouping)

Using `min_frequency` keeps one-hot matrix width compact when a column like `country` has 150 rare tail values.

```python
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

X_train = pd.DataFrame({
    "country": ["IN", "IN", "IN", "US", "US", "US", "DE", "FR", "JP"],
})
X_test = pd.DataFrame({"country": ["IN", "BR", "DE"]})

ohe = OneHotEncoder(
    min_frequency=2,
    handle_unknown="infrequent_if_exist",
    sparse_output=False,
)
print("Train enc:\n", ohe.fit_transform(X_train))
print("Cols:", ohe.get_feature_names_out().tolist())
print("Test enc (BR and DE both -> infrequent):\n", ohe.transform(X_test))
```

**Expected Output:**
```text
Train enc:
 [[1. 0. 0.]
 [1. 0. 0.]
 [1. 0. 0.]
 [0. 1. 0.]
 [0. 1. 0.]
 [0. 1. 0.]
 [0. 0. 1.]
 [0. 0. 1.]
 [0. 0. 1.]]
Cols: ['country_IN', 'country_US', 'country_infrequent_sklearn']
Test enc (BR and DE both -> infrequent):
 [[1. 0. 0.]
 [0. 0. 1.]
 [0. 0. 1.]]
```

### 4.2 Scaling Numeric Features for Regularized Logistic Regression

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

X_train = np.array([[22, 18000], [35, 65000], [45, 120000], [28, 950000]])  # income outlier!
y_train = np.array([0, 0, 1, 1])

# RobustScaler prevents the 950k income from squashing typical incomes
pipe = make_pipeline(RobustScaler(), LogisticRegression(C=1.0))
pipe.fit(X_train, y_train)
print("Scaled coefs:", pipe.named_steps["logisticregression"].coef_.round(3))
print("Pred probs:", pipe.predict_proba(np.array([[40, 80000]])).round(3))
```

**Expected Output:**
```text
Scaled coefs: [[0.58  0.299]]
Pred probs: [[0.341 0.659]]
```

*(Representative probabilities; exact coefficients depend on LBFGS stopping tolerance.)*

---

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Solution |
| --- | --- |
| Using deprecated `OneHotEncoder(sparse=False)`. | Use `OneHotEncoder(sparse_output=False)` (`sparse` was removed in sklearn 1.4). |
| Using `LabelEncoder` on categorical feature columns `X`. | Use `OrdinalEncoder` (ordinal/trees) or `OneHotEncoder` (nominal). Reserve `LabelEncoder` for 1D `y` only. |
| Running `TargetEncoder().fit(X_train, y_train).transform(X_train)`. | **Critical leakage bug!** Call `.fit_transform(X_train, y_train)` so sklearn applies internal cross-fitting on train. |
| Calling `StandardScaler` on a sparse CSR matrix (TF-IDF / sparse OHE). | Use `StandardScaler(with_mean=False)` or `MaxAbsScaler()` to avoid densifying and crashing RAM. |
| Fitting `StandardScaler` before `train_test_split`. | Fit strictly on `X_train` inside a `Pipeline`. |
| Using `OneHotEncoder()` default `handle_unknown="error"` in production. | Set `handle_unknown="ignore"` or `"infrequent_if_exist"` so new unseen categories never raise `ValueError`. |
| Forgetting to specify `categories=[...]` in `OrdinalEncoder`. | Alphabetical default (`"high" < "low" < "medium"`) destroys true ordinal meaning—always pass explicit order. |

---

## 6. When to Scale vs Not Scale (Model Family Table)

| Model Family | Need Feature Scaling? | Recommended Scaler |
| --- | --- | --- |
| Linear / Ridge / Lasso / ElasticNet | **Yes (Mandatory)** | `StandardScaler` or `RobustScaler` |
| Logistic Regression | **Yes (Mandatory)** | `StandardScaler` or `RobustScaler` |
| SVM (`SVC`, `SVR`) | **Yes (Mandatory)** | `StandardScaler` (or `RobustScaler`) |
| KNN (`KNeighbors*`), K-Means, PCA | **Yes (Mandatory)** | `StandardScaler` / `MinMaxScaler` |
| Neural Networks / MLP | **Yes (Mandatory)** | `StandardScaler` or `MinMaxScaler` (`[0, 1]` / `[-1, 1]`) |
| Sparse text (TF-IDF + Linear/NB) | Optional / keep sparse | `MaxAbsScaler` or `Normalizer(norm="l2")` |
| Decision Trees / Random Forest | **No** | None (scale-invariant split thresholds) |
| XGBoost / LightGBM / CatBoost / `HistGradientBoosting` | **No** | None (unless adding L1/L2 sensitive post-transforms) |

---

## 7. Practice Exercises

1. **(Easy)** Encode `["red", "green", "blue", "green"]` using `OneHotEncoder(sparse_output=False, handle_unknown="ignore")`, then transform `["yellow", "blue"]` without error.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.preprocessing import OneHotEncoder

   ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
   ohe.fit(np.array([["red"], ["green"], ["blue"], ["green"]]))
   print(ohe.get_feature_names_out())
   print(ohe.transform(np.array([["yellow"], ["blue"]])))
   ```
   </details>

2. **(Easy)** Encode ordinal column `["S", "L", "M", "XL", "S"]` with explicit ordering `S < M < L < XL` using `OrdinalEncoder`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.preprocessing import OrdinalEncoder

   oe = OrdinalEncoder(categories=[["S", "M", "L", "XL"]])
   print(oe.fit_transform(np.array([["S"], ["L"], ["M"], ["XL"], ["S"]])).ravel())
   # [0. 2. 1. 3. 0.]
   ```
   </details>

3. **(Medium)** Compare `StandardScaler` vs `RobustScaler` on `[1, 2, 3, 4, 5, 1000]`. Print the transformed values for the first 5 normal points.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.preprocessing import RobustScaler, StandardScaler

   X = np.array([[1], [2], [3], [4], [5], [1000]], dtype=float)
   print("StandardScaler[:5]:", StandardScaler().fit_transform(X)[:5].ravel().round(3))
   print("RobustScaler[:5]  :", RobustScaler().fit_transform(X)[:5].ravel().round(3))
   ```
   </details>

4. **(Medium)** Use `TargetEncoder(cv=3, random_state=42)` with `.fit_transform()` on a high-cardinality `zip_code` column and `.transform()` on a test DataFrame containing one unseen ZIP code. Verify the unseen ZIP gets the global mean of `y_train`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import pandas as pd
   from sklearn.preprocessing import TargetEncoder

   X_tr = pd.DataFrame({"zip": ["500001", "500001", "500001", "560001", "560001", "560001"]})
   y_tr = np.array([1, 1, 0, 0, 0, 1])
   X_te = pd.DataFrame({"zip": ["500001", "999999"]})

   te = TargetEncoder(cv=3, random_state=42)
   _ = te.fit_transform(X_tr, y_tr)
   out = te.transform(X_te).ravel()
   print("Unseen zip:", out[1], "| Global mean:", y_tr.mean())
   ```
   </details>

5. **(Advanced)** Why does `OneHotEncoder(drop="first")` reduce dimensionality by 1 per column, and when should you **keep** `drop=None` instead?
   <details><summary>Solution</summary>

   `drop="first"` removes exact multicollinearity (dummy variable trap) for **unregularized** linear regression/OLS. With **regularized** models (`Ridge`, `Lasso`, `LogisticRegression(C=...)`), dropping a category penalizes the reference level asymmetrically (intercept is unpenalized, so all other dummies shrink toward the dropped reference). Keeping `drop=None` gives symmetric regularization and cleanly allows `handle_unknown="ignore"` to map unseen categories to all-zeros instead of colliding with the dropped category.
   </details>

6. **(Advanced)** Demonstrate why `StandardScaler()` fails on a SciPy CSR matrix and fix it using `MaxAbsScaler` or `StandardScaler(with_mean=False)`.
   <details><summary>Solution</summary>

   ```python
   from scipy import sparse
   from sklearn.preprocessing import MaxAbsScaler, StandardScaler

   X_sp = sparse.csr_matrix([[0, 2, 0], [4, 0, 0], [0, 0, 5]], dtype=float)
   try:
       StandardScaler().fit_transform(X_sp)
   except ValueError as e:
       print("Default error:", e)

   print("with_mean=False type:", type(StandardScaler(with_mean=False).fit_transform(X_sp)))
   print("MaxAbsScaler type   :", type(MaxAbsScaler().fit_transform(X_sp)))
   ```
   </details>

---

## 8. Quick Revision Summary

- Always use `OneHotEncoder(sparse_output=False, handle_unknown="ignore")` — never deprecated `sparse=False`.
- Use `min_frequency` + `handle_unknown="infrequent_if_exist"` to tame long-tail categories.
- `TargetEncoder`: always call `fit_transform(X_train, y_train)` (not `fit().transform()`) to leverage internal cross-fitting.
- `LabelEncoder` is strictly for 1D target `y`; `OrdinalEncoder` is for feature columns `X`.
- Scale for distance/gradient/margin models (Linear, Logistic, SVM, KNN, MLP); skip scaling for tree ensembles.
- Use `RobustScaler` for outlier-heavy numeric features, `PowerTransformer(method="yeo-johnson")` for skew, `MaxAbsScaler` for sparse matrices, and `Normalizer` for row-wise unit vectors.

## Related Notes

- [Data Preprocessing](./data_preprocessing.md)
- [Feature Engineering](./feature_engineering.md)
- [Scikit-Learn Pipelines](./scikit_learn_pipeline.md)
- [PyTorch Tensors](../05_Deep_Learning/pytorch_tensors.md)
- [ML Implementation Exercises](../09_Practice/ml_implementation_exercises.md)
