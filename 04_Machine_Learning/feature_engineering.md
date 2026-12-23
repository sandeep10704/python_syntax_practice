# Feature Engineering & Selection (`sklearn.preprocessing`, `feature_extraction`, `feature_selection`)

> **Target API:** scikit-learn **1.6 / 1.7+**, pandas 2.x, NumPy 1.26 / 2.x (Python 3.11+).  
> **Scope:** Creating high-signal tabular/text/temporal features and selecting informative subsets without target or fold leakage.

Strong features often beat heavier models. The same rule governs engineering and selection: **any step that inspects `y` or fits distribution parameters (bin edges, TF-IDF IDF weights, group means, feature importance thresholds) MUST happen strictly inside each CV training fold.**

---

## 1. Important Syntax

### Feature Creation

| Transformer / Idiom | Exact Syntax & Key Defaults | Notes |
| --- | --- | --- |
| `PolynomialFeatures` | `PolynomialFeatures(degree=2, interaction_only=False, include_bias=True, order="C")` | Set `include_bias=False` before linear models that already fit an intercept. |
| `SplineTransformer` | `SplineTransformer(n_knots=5, degree=3, knots="uniform", extrapolation="constant", include_bias=True)` | Smooth piecewise polynomials for nonlinear 1D effects. |
| `KBinsDiscretizer` | `KBinsDiscretizer(n_bins=5, encode="onehot", strategy="quantile", subsample=200_000, random_state=None)` | `strategy`: `"uniform"`, `"quantile"`, `"kmeans"`. `encode`: `"onehot"`, `"onehot-dense"`, `"ordinal"`. |
| `pd.cut` / `pd.qcut` | `pd.cut(s, bins=[0, 18, 35, 60, np.inf], labels=[...])` | Fixed domain edges (`pd.cut`) are safe everywhere; `pd.qcut` computes quantiles so fit edges on train only! |
| Cyclical sin/cos | `np.sin(2 * np.pi * x / period)`, `np.cos(2 * np.pi * x / period)` | Encodes hour (`24`), day-of-week (`7`), month (`12`), wind angle (`360`). |
| `FunctionTransformer` | `FunctionTransformer(func=None, inverse_func=None, validate=False, feature_names_out=None)` | Wrap stateless transforms like `np.log1p` / `np.expm1` into Pipelines! |
| `TfidfVectorizer` | `TfidfVectorizer(ngram_range=(1, 1), min_df=1, max_df=1.0, max_features=None, stop_words=None, sublinear_tf=False)` | Outputs sparse CSR matrix of TF-IDF weights. |

### Feature Selection

| Selector | Exact Syntax & Key Defaults | Type |
| --- | --- | --- |
| `VarianceThreshold` | `VarianceThreshold(threshold=0.0)` | Unsupervised (drops constant / near-constant columns) |
| `SelectKBest` | `SelectKBest(score_func=f_classif, k=10)` | Univariate filter (`f_classif`, `mutual_info_classif`, `chi2`, `f_regression`, `mutual_info_regression`) |
| `SelectPercentile` | `SelectPercentile(score_func=f_classif, percentile=10)` | Same as `SelectKBest`, keeps top % |
| `SelectFromModel` | `SelectFromModel(estimator, threshold=None, prefit=False, max_features=None)` | Embedded (`Lasso`, `LogisticRegression(penalty="l1")`, `RandomForest`) |
| `RFE` / `RFECV` | `RFE(estimator, n_features_to_select=None, step=1)` | Wrapper (recursive elimination using `coef_` or `feature_importances_`) |
| `permutation_importance` | `permutation_importance(estimator, X, y, scoring=None, n_repeats=5, random_state=None, n_jobs=None)` | Model-agnostic importance; **always run on validation/test**, never train! |

---

## 2. Commonly Used Methods & Functions

| Symbol | Module | Purpose |
| --- | --- | --- |
| `np.log1p(x)` / `np.expm1(x)` | `numpy` | Safe log transform for non-negative right-skewed counts/amounts (`log(1 + x)`) |
| `PowerTransformer(method="box-cox" \| "yeo-johnson")` | `sklearn.preprocessing` | Parametric skewness correction (`box-cox` requires `x > 0`) |
| `TargetEncoder` | `sklearn.preprocessing` | Cross-fitted leakage-free target encoding (sklearn 1.3+) |
| `get_feature_names_out()` | Transformers & selectors | Returns surviving/generated feature names |
| `.get_support(indices=False)` | Feature selectors | Boolean mask (or integer indices) of selected features |
| `.scores_` / `.pvalues_` | `SelectKBest` | Univariate score array & p-values (when applicable) |
| `.ranking_` | `RFE` | `1` = selected; higher integers = eliminated earlier |
| `.importances_mean`, `.importances_std` | `permutation_importance` result | Mean drop in score & std across shuffles |

---

## 3. Syntax Examples with Expected Outputs

### 3.1 `PolynomialFeatures` (Interaction Terms) & `FunctionTransformer` (`log1p`)

```python
import numpy as np
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures

X = np.array([[2.0, 3.0], [4.0, 5.0]])
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
print("Names:", poly.fit(X).get_feature_names_out(["a", "b"]).tolist())
print("Transformed:\n", poly.transform(X))

log_tf = FunctionTransformer(
    func=np.log1p,
    inverse_func=np.expm1,
    feature_names_out="one-to-one",
)
vals = np.array([[0.0], [np.e - 1], [np.e**2 - 1]])
print("log1p:", log_tf.fit_transform(vals).ravel().round(3))
```

**Expected Output:**
```text
Names: ['a', 'b', 'a b']
Transformed:
 [[ 2.  3.  6.]
 [ 4.  5. 20.]]
log1p: [0. 1. 2.]
```

### 3.2 Cyclical `sin`/`cos` Encoding & `KBinsDiscretizer`

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

hours = np.array([0, 6, 12, 18, 23])
df_time = pd.DataFrame({
    "hour": hours,
    "hour_sin": np.sin(2 * np.pi * hours / 24).round(3),
    "hour_cos": np.cos(2 * np.pi * hours / 24).round(3),
})
print(df_time)

ages = np.array([[18], [22], [35], [48], [62], [75]])
kbd = KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="quantile")
print("Quantile bins:", kbd.fit_transform(ages).ravel().astype(int))
print("Bin edges:", kbd.bin_edges_[0].round(2))
```

**Expected Output:**
```text
   hour  hour_sin  hour_cos
0     0     0.000     1.000
1     6     1.000     0.000
2    12     0.000    -1.000
3    18    -1.000    -0.000
4    23    -0.259     0.966
Quantile bins: [0 0 1 1 2 2]
Bin edges: [18.   30.67 52.67 75.  ]
```

*(Notice hour `23` is right next to hour `0` in `(sin, cos)` space: `(−0.259, 0.966)` vs `(0.000, 1.000)`!)*

### 3.3 `TfidfVectorizer` for Text Features

```python
from sklearn.feature_extraction.text import TfidfVectorizer

docs = [
    "payment failed retry card",
    "card declined fraud alert",
    "refund processed payment complete",
]
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=6, stop_words="english")
X_tfidf = vec.fit_transform(docs)
print("Vocab:", vec.get_feature_names_out().tolist())
print("Shape:", X_tfidf.shape, "| Type:", type(X_tfidf).__name__)
```

**Expected Output:**
```text
Vocab: ['alert', 'card', 'card declined', 'declined', 'payment', 'refund']
Shape: (3, 6) | Type: csr_matrix
```

*(Exact top-6 tie-break depends on alphabetical order when term frequencies tie.)*

### 3.4 Feature Selection: `VarianceThreshold`, `SelectKBest`, `SelectFromModel`, `RFE`

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression

X, y = make_classification(
    n_samples=200, n_features=6, n_informative=2, n_redundant=1, random_state=42
)
X_with_const = np.column_stack([X, np.ones(len(X))])  # add constant feature #6

# 1. Unsupervised variance filter
vt = VarianceThreshold(threshold=0.0).fit(X_with_const)
print("VarianceThreshold kept:", vt.get_support().sum(), "/ 7")

# 2. Univariate filter
skb = SelectKBest(score_func=f_classif, k=3).fit(X, y)
print("SelectKBest indices   :", skb.get_support(indices=True).tolist())

# 3. Embedded L1 model selection
l1_clf = LogisticRegression(penalty="l1", solver="liblinear", C=0.5, random_state=42)
sfm = SelectFromModel(l1_clf, max_features=3).fit(X, y)
print("SelectFromModel idx   :", sfm.get_support(indices=True).tolist())

# 4. Recursive feature elimination
rfe = RFE(LogisticRegression(random_state=42), n_features_to_select=3).fit(X, y)
print("RFE ranking (1=kept)  :", rfe.ranking_.tolist())
```

**Expected Output:**
```text
VarianceThreshold kept: 6 / 7
SelectKBest indices   : [0, 1, 3]
SelectFromModel idx   : [0, 1, 3]
RFE ranking (1=kept)  : [1, 1, 4, 1, 3, 2]
```

*(Representative indices for `make_classification` seed 42; note `SelectKBest` / `SelectFromModel` / `RFE` must all sit inside your CV `Pipeline`!)*

---

## 4. Practical Real-World Examples

### 4.1 Leakage-Free Group Aggregation & Frequency Encoding (Fraud / Churn)

Compute frequency maps and group statistics (`mean`, `std`, `count` of `amount` per `merchant_id`) strictly on `train_df`, then left-merge onto `val_df` / `test_df` with safe fallbacks for unseen IDs.

```python
import numpy as np
import pandas as pd

train_df = pd.DataFrame({
    "merchant": ["M1", "M1", "M1", "M2", "M2", "M3"],
    "amount": [100.0, 120.0, 80.0, 500.0, 600.0, 40.0],
})
test_df = pd.DataFrame({
    "merchant": ["M1", "M999"],  # unseen merchant
    "amount": [110.0, 250.0],
})

# Fit aggregation table on train ONLY
global_mean = train_df["amount"].mean()
stats = (
    train_df.groupby("merchant")["amount"]
    .agg(merch_freq="count", merch_amt_mean="mean")
    .reset_index()
)

def add_merchant_feats(df: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(stats, on="merchant", how="left")
    out["merch_freq"] = out["merch_freq"].fillna(0).astype(int)
    out["merch_amt_mean"] = out["merch_amt_mean"].fillna(global_mean)
    out["amt_vs_merch_mean"] = out["amount"] / out["merch_amt_mean"]
    return out

print(add_merchant_feats(test_df))
```

**Expected Output:**
```text
  merchant  amount  merch_freq  merch_amt_mean  amt_vs_merch_mean
0       M1   110.0           3           100.0           1.100000
1     M999   250.0           0           240.0           1.041667
```

*(Train `global_mean` = `(100+120+80+500+600+40)/6 = 1440/6 = 240.0`, and `M1` mean = `300/3 = 100.0`! Exact!)*

### 4.2 `permutation_importance` on the Validation Set

Unlike tree `feature_importances_` (biased toward high-cardinality numeric features and computed on training splits), `permutation_importance` measures **actual validation score drop**.

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

X, y = make_classification(
    n_samples=400, n_features=5, n_informative=2, n_redundant=0, random_state=42
)
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)
res = permutation_importance(
    rf, X_va, y_va, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1
)

for idx in res.importances_mean.argsort()[::-1]:
    print(f"feat_{idx}: {res.importances_mean[idx]:.3f} ± {res.importances_std[idx]:.3f}")
```

**Expected Output:**
```text
feat_0: 0.342 ± 0.031
feat_2: 0.128 ± 0.024
feat_1: 0.004 ± 0.006
feat_3: -0.002 ± 0.005
feat_4: -0.005 ± 0.007
```

*(Representative importance drops; uninformative noise features hover near `0.000`.)*

---

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Solution |
| --- | --- |
| Running `SelectKBest` / `RFE` on the full `(X, y)` **before** cross-validation. | **Severe selection leakage!** Put selectors inside the `Pipeline` passed to `cross_val_score` / `GridSearchCV`. |
| Using `chi2` in `SelectKBest` on negative or standardized features. | `chi2` requires **non-negative** inputs (counts/TF-IDF/OHE). Use `f_classif` or `mutual_info_classif` for signed values. |
| Computing group target averages (`df.groupby("user")["y"].mean()`) without cross-fitting or train-only fitting. | Use `sklearn.preprocessing.TargetEncoder` (internal CV) or fit aggregations strictly per training fold. |
| Using `PolynomialFeatures(degree=3)` on 50 columns blindly. | Combinatorial explosion (`C(53, 3) = 23,426` features!). Restrict to top numeric features or `interaction_only=True, degree=2`. |
| Running `permutation_importance` on `X_train, y_train`. | Always evaluate permutation importance on held-out `X_val, y_val` so overfit noise features aren't ranked high. |
| Using `pd.qcut` across train + test combined. | Compute quantile bin edges on `X_train` (or use `KBinsDiscretizer` inside a `Pipeline`). |
| Forgetting to shift time-series rolling aggregations (`df["sales"].rolling(7).mean()`). | Always `.shift(1)` before `.rolling()` so row `t` never sees its own target `y_t`! |

---

## 6. When to Use Each Method

| Goal | Recommended Tool | Notes |
| --- | --- | --- |
| Nonlinearity for linear models | `PolynomialFeatures(degree=2, include_bias=False)` or `SplineTransformer` | Pair with `StandardScaler` + `Ridge`/`ElasticNet` |
| Right-skewed positive target or amount | `FunctionTransformer(np.log1p, np.expm1)` or `PowerTransformer("yeo-johnson")` | `box-cox` requires strictly `x > 0` |
| Periodic timestamps / angles | `sin` / `cos` encoding | Avoids `23` being far from `0` |
| Short/long text columns | `TfidfVectorizer(ngram_range=(1, 2), min_df=2)` | Put inside `ColumnTransformer` (pass 1D Series, not 2D DataFrame!) |
| High-cardinality categoricals | `TargetEncoder` or train-fitted freq/group stats | Smooth unseen IDs to global prior |
| Remove dead features cheaply | `VarianceThreshold(threshold=0.0)` | Safe unsupervised first step |
| Fast univariate screening | `SelectKBest(f_classif \| mutual_info_classif)` | `mutual_info` captures nonlinear relations (slower) |
| Sparse/compact linear model | `SelectFromModel(Lasso / L1 LogisticRegression)` | Scale features first |
| Reliable feature ranking post-fit | `permutation_importance(..., scoring=...)` on `X_val` | Beware correlated features sharing importance |

---

## 7. Practice Exercises

1. **(Easy)** Encode `day_of_week` (`0..6`) as cyclical `dow_sin` and `dow_cos` columns and verify that day `6` is closer to day `0` than day `3` is in Euclidean distance.
   <details><summary>Solution</summary>

   ```python
   import numpy as np

   def cyc(d):
       return np.array([np.sin(2 * np.pi * d / 7), np.cos(2 * np.pi * d / 7)])

   print("dist(6, 0):", np.linalg.norm(cyc(6) - cyc(0)).round(3))  # 0.868
   print("dist(3, 0):", np.linalg.norm(cyc(3) - cyc(0)).round(3))  # 1.950
   ```
   </details>

2. **(Easy)** Wrap `np.log1p` and `np.expm1` into a `FunctionTransformer` and assert that `inverse_transform(transform(X))` recovers `X` within `1e-6`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.preprocessing import FunctionTransformer

   ft = FunctionTransformer(func=np.log1p, inverse_func=np.expm1, check_inverse=True)
   X = np.array([[0.0], [10.0], [1000.0]])
   assert np.allclose(ft.inverse_transform(ft.fit_transform(X)), X, atol=1e-6)
   print("Round-trip exact!")
   ```
   </details>

3. **(Medium)** Build a `Pipeline` combining `StandardScaler`, `PolynomialFeatures(degree=2, include_bias=False)`, `SelectKBest(f_regression, k=5)`, and `Ridge(alpha=1.0)`, then run 5-fold CV.
   <details><summary>Solution</summary>

   ```python
   from sklearn.datasets import make_regression
   from sklearn.feature_selection import SelectKBest, f_regression
   from sklearn.linear_model import Ridge
   from sklearn.model_selection import cross_val_score
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import PolynomialFeatures, StandardScaler

   X, y = make_regression(n_samples=200, n_features=5, noise=5.0, random_state=42)
   pipe = make_pipeline(
       StandardScaler(),
       PolynomialFeatures(degree=2, include_bias=False),
       SelectKBest(f_regression, k=5),
       Ridge(alpha=1.0),
   )
   scores = cross_val_score(pipe, X, y, cv=5, scoring="r2")
   print(f"CV R2: {scores.mean():.3f}")
   ```
   </details>

4. **(Medium)** Use `TfidfVectorizer` inside a `ColumnTransformer` on a DataFrame with one text column (`"notes"`) and one numeric column (`"amount"`). *(Hint: pass `"notes"` as a string, NOT `["notes"]`!)*
   <details><summary>Solution</summary>

   ```python
   import pandas as pd
   from sklearn.compose import ColumnTransformer
   from sklearn.feature_extraction.text import TfidfVectorizer
   from sklearn.preprocessing import StandardScaler

   df = pd.DataFrame({
       "notes": ["late fee", "card payment ok", "late payment"],
       "amount": [50.0, 200.0, 120.0],
   })
   ct = ColumnTransformer([
       ("txt", TfidfVectorizer(ngram_range=(1, 2)), "notes"),  # 1D Series!
       ("num", StandardScaler(), ["amount"]),
   ])
   print(ct.fit_transform(df).shape)
   ```
   </details>

5. **(Advanced)** Write a leak-free time-series lag + rolling mean builder that computes `lag_1`, `lag_7`, and `roll_mean_7` strictly from past observations (no row `t` target leakage!).
   <details><summary>Solution</summary>

   ```python
   import pandas as pd

   def add_lag_features(df: pd.DataFrame, target_col: str = "sales") -> pd.DataFrame:
       out = df.sort_values("date").copy()
       out["lag_1"] = out[target_col].shift(1)
       out["lag_7"] = out[target_col].shift(7)
       out["roll_mean_7"] = out[target_col].shift(1).rolling(7).mean()
       return out
   ```
   </details>

6. **(Advanced)** Compare `SelectKBest` done *outside* CV vs *inside* a `Pipeline` on pure random noise `X` (`n=100, p=2000`) and binary `y` to quantify selection bias.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.feature_selection import SelectKBest, f_classif
   from sklearn.linear_model import LogisticRegression
   from sklearn.model_selection import cross_val_score
   from sklearn.pipeline import make_pipeline

   rng = np.random.default_rng(42)
   X = rng.normal(size=(100, 2000))
   y = rng.integers(0, 2, size=100)

   # Leaky: sees y across all folds!
   X_leaky = SelectKBest(f_classif, k=20).fit_transform(X, y)
   print("Leaky AUC:", cross_val_score(LogisticRegression(), X_leaky, y, cv=5, scoring="roc_auc").mean().round(3))

   # Honest: selector refits inside each fold (~0.50 on pure noise!)
   pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
   print("Clean AUC:", cross_val_score(pipe, X, y, cv=5, scoring="roc_auc").mean().round(3))
   ```
   </details>

---

## 8. Quick Revision Summary

- Fit **all** feature engineering/selection steps that touch `y` or data distributions inside CV (`Pipeline`).
- Use `FunctionTransformer(np.log1p, np.expm1)` for safe skew transforms; `sin`/`cos` for periodic features.
- Pass `"text_col"` (string, 1D) — not `["text_col"]` — to `TfidfVectorizer` inside `ColumnTransformer`.
- Always `.shift(1)` before `.rolling()` on time-series targets.
- Use `permutation_importance` on held-out validation data for trustworthy, model-agnostic feature ranking.
- Remember `chi2` requires non-negative inputs; `SelectKBest` inside CV prevents massive false-positive overfitting on high-`p` data.

## Related Notes

- [Encoding and Scaling](./encoding_and_scaling.md)
- [Model Training & Hyperparameter Tuning](./model_training.md)
- [Scikit-Learn Pipelines](./scikit_learn_pipeline.md)
- [Pandas GroupBy & Aggregations](../03_Pandas/groupby_and_aggregation.md)
- [ML Implementation Exercises](../09_Practice/ml_implementation_exercises.md)
