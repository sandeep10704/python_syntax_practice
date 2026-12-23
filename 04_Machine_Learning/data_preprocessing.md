# Data Preprocessing (`sklearn.impute` & Pandas Handoff)

> **Target API:** scikit-learn **1.6 / 1.7+**, pandas 2.x, NumPy 1.26 / 2.x (Python 3.11+).  
> **Scope:** Turning raw tabular data from Pandas EDA into clean, leakage-free feature matrices ready for encoding, scaling, and modeling.

Data preprocessing in scikit-learn centers on **stateful transformers** (`fit` / `transform` / `fit_transform`). The single most important engineering rule is: **never compute statistics (mean, median, IQR bounds, mode, duplicates-driven thresholds, imputation neighbors) on the combined dataset before splitting.** Fit every preprocessor strictly on `X_train` and apply `.transform()` to `X_val` and `X_test`.

---

## 1. Important Syntax

| Operation / Transformer | Exact Syntax & Key Defaults | Notes |
| --- | --- | --- |
| Pandas → NumPy handoff | `X = df[feature_cols].to_numpy(dtype=np.float64)` | Explicit dtype avoids unexpected `object` arrays. Prefer keeping a DataFrame when using `ColumnTransformer`. |
| Drop target & ID columns | `X = df.drop(columns=["target", "customer_id"])` | Never feed identifiers or post-outcome columns into `fit`. |
| Remove duplicate rows | `df = df.drop_duplicates(subset=None, keep="first")` | Run **before** splitting if exact duplicate records represent ingestion bugs (otherwise duplicates leak across train/test). |
| Drop constant / near-constant columns | `nunique = X_train.nunique(dropna=False)` / `VarianceThreshold(threshold=0.0)` | Identify constant columns on `X_train` only, then drop the same list from `X_val`/`X_test`. |
| `SimpleImputer` | `SimpleImputer(missing_values=np.nan, strategy="mean", fill_value=None, add_indicator=False, keep_empty_features=False)` | `strategy`: `"mean"`, `"median"`, `"most_frequent"`, `"constant"`. Works on numeric (`mean`/`median`) and string/categorical (`most_frequent`/`constant`). |
| `KNNImputer` | `KNNImputer(missing_values=np.nan, n_neighbors=5, weights="uniform", metric="nan_euclidean", add_indicator=False, keep_empty_features=False)` | Numeric only; **scale features first** so distance isn't dominated by large-magnitude columns. |
| `MissingIndicator` | `MissingIndicator(missing_values=np.nan, features="missing-only", sparse="auto", error_on_new=True)` | Outputs binary mask of where values were missing. Use `features="all"` to keep output width stable in production. |
| IQR clipping (winsorizing) | `df[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)` | Compute `q1`, `q3`, `iqr` on `X_train` only, then clip `X_train`, `X_val`, `X_test` with those exact bounds. |
| Percentile winsorizing | `df[col].clip(lower=lo, upper=hi)` via `X_train[col].quantile([0.01, 0.99])` | Preserves row count (unlike row deletion) and limits extreme tail leverage. |
| `set_output` (pandas mode) | `imputer.set_output(transform="pandas")` | Available since sklearn 1.2; returns a DataFrame with column names preserved instead of a NumPy ndarray. |

---

## 2. Commonly Used Methods & Functions

| Symbol | Module / Class | Purpose | Key Attributes / Return |
| --- | --- | --- | --- |
| `isna()` / `isnull()` | `pandas.DataFrame` | Boolean missingness mask | `df.isna().mean().sort_values(ascending=False)` |
| `dropna(axis=..., subset=..., thresh=...)` | `pandas.DataFrame` | Drop rows/cols with missing values | Useful for dropping rows with missing `y` or cols with >80% NaN |
| `duplicated(subset=..., keep=...)` | `pandas.DataFrame` | Flag exact or subset duplicate rows | `df.duplicated().sum()` |
| `drop_duplicates(...)` | `pandas.DataFrame` | Deduplicate records | Keep `"first"` or `"last"` (sort by timestamp first if needed) |
| `replace(to_replace, value)` | `pandas.DataFrame` | Convert sentinel strings (`"N/A"`, `-999`, `"?"`) to `np.nan` | Run before any imputer |
| `SimpleImputer` | `sklearn.impute` | Fast univariate imputation | `.statistics_`, `.indicator_`, `.n_features_in_` |
| `KNNImputer` | `sklearn.impute` | Multivariate neighbor-based imputation | `_fit_X`, `.indicator_`, `.n_features_in_` |
| `MissingIndicator` | `sklearn.impute` | Binary missingness flag matrix | `.features_` (indices of columns with NaNs at fit time) |
| `fit(X)` / `transform(X)` / `fit_transform(X)` | All sklearn imputers | Learn stats / apply stats | Fit on train only; transform val/test/prod |
| `get_feature_names_out()` | All sklearn imputers | Output column names (incl. indicator flags) | Works when `add_indicator=True` |
| `to_numpy(dtype=..., copy=...)` | `pandas.DataFrame` / `Series` | Convert tabular object to ndarray | Preferred over legacy `.values` |

> **Version note (sklearn 1.6/1.7+):** `SimpleImputer(keep_empty_features=False)` drops all-NaN columns by default (emitting a warning). Set `keep_empty_features=True` to preserve fixed column count when an optional feature happens to be all-NaN in a fold. Also, `force_all_finite` in internal validation helpers was deprecated in sklearn 1.6 in favor of `ensure_all_finite`.

---

## 3. Syntax Examples with Expected Outputs

### 3.1 Pandas EDA-to-Cleaning Handoff (Sentinels, Duplicates, Constant Columns)

```python
import numpy as np
import pandas as pd

raw = pd.DataFrame({
    "customer_id": [101, 102, 102, 103, 104],
    "age": [25, 34, 34, -999, 41],
    "plan": ["free", "pro", "pro", "N/A", "basic"],
    "country": ["IN", "IN", "IN", "IN", "IN"],  # constant column
    "churn": [0, 1, 1, 0, 1],
})

# 1. Normalize sentinel missing markers to np.nan
df = raw.replace({"age": -999, "plan": "N/A"})

# 2. Remove exact duplicates (ingestion artifact)
df = df.drop_duplicates(subset=["customer_id"], keep="first").reset_index(drop=True)

# 3. Separate target & drop ID
y = df["churn"].to_numpy(dtype=np.int64)
X = df.drop(columns=["churn", "customer_id"])

# 4. Identify constant columns (on X_train in real workflows!)
constant_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
X = X.drop(columns=constant_cols)

print("Constant dropped:", constant_cols)
print(X)
print("Missing counts:\n", X.isna().sum().to_dict())
```

**Expected Output:**
```text
Constant dropped: ['country']
    age   plan
0  25.0   free
1  34.0    pro
2   NaN    NaN
3  41.0  basic
Missing counts: {'age': 1, 'plan': 1}
```

### 3.2 `SimpleImputer` with `add_indicator=True` (Train/Test Safe)

```python
import numpy as np
from sklearn.impute import SimpleImputer

X_train = np.array([
    [10.0, 100.0],
    [20.0, np.nan],
    [30.0, 200.0],
    [np.nan, 300.0],
])
X_test = np.array([
    [np.nan, 150.0],
    [40.0, np.nan],
])

imp = SimpleImputer(strategy="median", add_indicator=True)
X_train_clean = imp.fit_transform(X_train)
X_test_clean = imp.transform(X_test)

print("Learned medians:", imp.statistics_)
print("X_train_clean:\n", X_train_clean)
print("X_test_clean:\n", X_test_clean)
```

**Expected Output:**
```text
Learned medians: [ 20. 200.]
X_train_clean:
 [[ 10. 100.   0.   0.]
 [ 20. 200.   0.   1.]
 [ 30. 200.   0.   0.]
 [ 20. 300.   1.   0.]]
X_test_clean:
 [[ 20. 150.   1.   0.]
 [ 40. 200.   0.   1.]]
```

### 3.3 `SimpleImputer` for Categorical Columns & `set_output(transform="pandas")`

```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

X_train = pd.DataFrame({"city": ["BLR", "DEL", np.nan, "BLR"]})
X_test = pd.DataFrame({"city": [np.nan, "MUM"]})

cat_imp = SimpleImputer(strategy="most_frequent").set_output(transform="pandas")
print(cat_imp.fit_transform(X_train))
print(cat_imp.transform(X_test))

const_imp = SimpleImputer(strategy="constant", fill_value="MISSING").set_output(transform="pandas")
print(const_imp.fit_transform(X_train).T)
```

**Expected Output:**
```text
  city
0  BLR
1  DEL
2  BLR
3  BLR
  city
0  BLR
1  MUM
         0    1        2    3
city   BLR  DEL  MISSING  BLR
```

### 3.4 `KNNImputer` vs `MissingIndicator`

```python
import numpy as np
from sklearn.impute import KNNImputer, MissingIndicator

X_train = np.array([
    [1.0, 10.0],
    [2.0, 20.0],
    [3.0, 30.0],
    [2.0, np.nan],
])

knn_imp = KNNImputer(n_neighbors=2, weights="uniform")
print("KNN imputed:\n", knn_imp.fit_transform(X_train))

# Standalone MissingIndicator (useful inside FeatureUnion)
ind = MissingIndicator(features="all")
print("Indicator (all cols):\n", ind.fit_transform(X_train).astype(int))
```

**Expected Output:**
```text
KNN imputed:
 [[ 1. 10.]
 [ 2. 20.]
 [ 3. 30.]
 [ 2. 20.]]
Indicator (all cols):
 [[0 0]
 [0 0]
 [0 0]
 [0 1]]
```

*(Row 3 has `x0=2.0`, so its two nearest neighbors on the non-missing coordinate `x0` are row 1 (`x0=2.0, x1=20.0`) and either row 0 (`10.0`) or row 2 (`30.0`), averaging to `20.0`.)*

### 3.5 DataFrame → NumPy `.to_numpy()` Handoff & Memory Check

```python
import numpy as np
import pandas as pd

df = pd.DataFrame({"a": [1, 2, 3], "b": [4.5, 5.5, 6.5]})
arr = df.to_numpy(dtype=np.float32, copy=True)
print(arr.dtype, arr.shape, arr.flags["C_CONTIGUOUS"])
print(arr)
```

**Expected Output:**
```text
float32 (3, 2) True
[[1.  4.5]
 [2.  5.5]
 [3.  6.5]]
```

---

## 4. Practical Real-World Examples

### 4.1 Leakage-Free IQR Clipping (Winsorizing) on Housing/Loan Income Data

Compute IQR bounds **only** on `X_train`, then store and apply those exact bounds to validation, test, and production rows.

```python
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric columns to [Q1 - k*IQR, Q3 + k*IQR] learned on train."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=np.float64)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=np.float64)
        return np.clip(arr, self.lower_, self.upper_)


X_train = np.array([[10], [12], [14], [16], [18], [20], [100]], dtype=float)
X_test = np.array([[-50], [15], [500]], dtype=float)

clipper = IQRClipper(factor=1.5).fit(X_train)
print("Bounds:", clipper.lower_, clipper.upper_)
print("Clipped train:", clipper.transform(X_train).ravel())
print("Clipped test :", clipper.transform(X_test).ravel())
```

**Expected Output:**
```text
Bounds: [4.] [28.]
Clipped train: [10. 12. 14. 16. 18. 20. 28.]
Clipped test : [ 4. 15. 28.]
```

*(For `[10, 12, 14, 16, 18, 20, 100]`, linear interpolation gives `Q1 = 13.0`, `Q3 = 19.0`, `IQR = 6.0` → bounds `[13 - 9, 19 + 9] = [4.0, 28.0]`.)*

### 4.2 Full Pre-Split vs Post-Split Tabular Cleaning Pattern (Fraud Detection)

```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

# Assume `raw_df` came from SQL / CSV export
raw_df = pd.DataFrame({
    "txn_id": [1, 2, 3, 4, 5, 6, 7, 8],
    "amount": [20.0, 35.0, np.nan, 9500.0, 42.0, 18.0, 50.0, 27.0],
    "merchant_cat": ["food", "travel", "food", "crypto", np.nan, "food", "travel", "food"],
    "device_os": ["iOS", "Android", "iOS", "Web", "Android", "iOS", "Android", "Web"],
    "is_fraud": [0, 0, 0, 1, 0, 0, 1, 1],
})

# Safe BEFORE split: deterministic row-level cleanup & target separation
df = raw_df.drop_duplicates(subset=["txn_id"]).dropna(subset=["is_fraud"]).copy()
X = df.drop(columns=["txn_id", "is_fraud"])
y = df["is_fraud"].to_numpy(dtype=np.int64)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# Strictly AFTER split: fit imputers on X_train only
num_cols = ["amount"]
cat_cols = ["merchant_cat", "device_os"]

num_imp = SimpleImputer(strategy="median", add_indicator=True)
cat_imp = SimpleImputer(strategy="constant", fill_value="MISSING")

X_train_num = num_imp.fit_transform(X_train[num_cols])
X_test_num = num_imp.transform(X_test[num_cols])

X_train_cat = cat_imp.fit_transform(X_train[cat_cols])
X_test_cat = cat_imp.transform(X_test[cat_cols])

print("Train num shape:", X_train_num.shape, "| Test num shape:", X_test_num.shape)
print("Train median amount:", num_imp.statistics_[0])
```

**Expected Output:**
```text
Train num shape: (6, 2) | Test num shape: (2, 2)
Train median amount: 35.0
```

*(Note: in production, wrap `num_imp` and `cat_imp` inside a `ColumnTransformer` + `Pipeline` so CV folds never leak either.)*

---

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Solution |
| --- | --- |
| **Data leakage:** Calling `df["age"] = df["age"].fillna(df["age"].median())` before `train_test_split`. | Split first, then fit `SimpleImputer(strategy="median")` inside a `Pipeline` on `X_train` only. |
| Calling `imp.fit_transform(X_test)` instead of `imp.transform(X_test)`. | Always call `.fit_transform()` on train and `.transform()` on val/test/inference data. |
| Running `KNNImputer` directly on unscaled columns (e.g., `age` in `[18, 70]` and `salary` in `[2e4, 5e5]`). | Put `StandardScaler()` or `RobustScaler()` **before** `KNNImputer` inside a `Pipeline`. |
| Using `SimpleImputer(strategy="mean")` on skewed features with extreme outliers (income, latency, txn amount). | Use `strategy="median"` (robust to outliers) and add `add_indicator=True` when missingness is informative (MNAR). |
| Dropping rows with `df.dropna()` blindly at test time. | Impute missing values at inference time so production requests never crash or get silently dropped. |
| Leaving sentinel values (`-1`, `9999`, `"unknown"`, `""`) unreplaced before fitting `SimpleImputer`. | Explicitly normalize sentinels to `np.nan` before imputation (`df.replace(..., np.nan)`). |
| Dropping columns with zero variance on the whole dataset or forgetting to apply the dropped-column list to `X_test`. | Fit `VarianceThreshold(threshold=0.0)` on `X_train` inside your `Pipeline`. |

---

## 6. When to Use Each Method

| Scenario | Recommended Method | Why |
| --- | --- | --- |
| Symmetric numeric features, MCAR missingness, fast baseline | `SimpleImputer(strategy="mean")` | Low variance estimate; trivial inference cost. |
| Skewed numeric features or outliers present | `SimpleImputer(strategy="median")` | Resistant to extreme values. |
| Informative missingness (e.g., credit score absent = thin file) | `SimpleImputer(..., add_indicator=True)` or `MissingIndicator` | Preserves the missingness signal for the model. |
| Low-cardinality categoricals with rare NaNs | `SimpleImputer(strategy="most_frequent")` | Keeps category count unchanged. |
| Categoricals where missingness may be a real category | `SimpleImputer(strategy="constant", fill_value="MISSING")` | Prevents conflating missing with the majority class. |
| Small/medium numeric tables with strong feature correlations | `StandardScaler` → `KNNImputer(n_neighbors=5)` | Uses multivariate structure; avoid on >50k rows (slow `O(n²)`). |
| Tree models (XGBoost, LightGBM, `HistGradientBoosting*`) | Leave `NaN`s native (or test `add_indicator`) | Trees learn optimal default branch direction for missing values. |
| Extreme numeric tails hurting linear/NN/KNN models | Train-fitted IQR clipping or 1st/99th percentile winsorizing | Caps leverage without discarding valid training rows. |
| High-cardinality / sparse numeric input with all-NaN fold risk | `SimpleImputer(..., keep_empty_features=True)` | Keeps matrix width identical across CV folds and inference. |

---

## 7. Practice Exercises

1. **(Easy)** Given a DataFrame containing sentinel values (`"?"`, `-999`), replace them with `np.nan`, drop duplicate rows on `user_id`, and print the percentage of missing values per column.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import pandas as pd

   df = pd.DataFrame({
       "user_id": [1, 2, 2, 3, 4],
       "income": [50000, -999, -999, 80000, 60000],
       "city": ["HYD", "BLR", "BLR", "?", "DEL"],
   })
   clean = (
       df.replace({"income": -999, "city": "?"})
         .drop_duplicates(subset=["user_id"], keep="first")
   )
   print((clean.isna().mean() * 100).round(2))
   ```
   </details>

2. **(Easy)** Fit a `SimpleImputer(strategy="median", add_indicator=True)` on `X_train` and transform `X_test`. Print both the imputed values and the learned medians.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.impute import SimpleImputer

   X_train = np.array([[1.0, 10.0], [2.0, np.nan], [3.0, 30.0], [np.nan, 50.0]])
   X_test = np.array([[np.nan, np.nan], [5.0, 20.0]])

   imp = SimpleImputer(strategy="median", add_indicator=True)
   imp.fit(X_train)
   print("Medians:", imp.statistics_)
   print("Transformed test:\n", imp.transform(X_test))
   ```
   </details>

3. **(Medium)** Write a leakage-free percentile winsorizer (`BaseEstimator`, `TransformerMixin`) that clips each column to the `[low_q, high_q]` quantiles learned on `X_train` only. Handle `NaN`s via `np.nanquantile`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.base import BaseEstimator, TransformerMixin

   class QuantileClipper(BaseEstimator, TransformerMixin):
       def __init__(self, low_q: float = 0.01, high_q: float = 0.99):
           self.low_q = low_q
           self.high_q = high_q

       def fit(self, X, y=None):
           arr = np.asarray(X, dtype=np.float64)
           self.low_ = np.nanquantile(arr, self.low_q, axis=0)
           self.high_ = np.nanquantile(arr, self.high_q, axis=0)
           self.n_features_in_ = arr.shape[1]
           return self

       def transform(self, X):
           return np.clip(np.asarray(X, dtype=np.float64), self.low_, self.high_)
   ```
   </details>

4. **(Medium)** Build a small `Pipeline` combining `StandardScaler` and `KNNImputer(n_neighbors=2)` on a numeric train/test split and verify no NaNs remain in `X_test_imp`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.impute import KNNImputer
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler

   X_train = np.array([[20, 20000], [30, 40000], [40, 60000], [30, np.nan]], dtype=float)
   X_test = np.array([[35, np.nan], [np.nan, 50000]], dtype=float)

   pipe = make_pipeline(StandardScaler(), KNNImputer(n_neighbors=2))
   pipe.fit(X_train)
   X_test_imp = pipe.transform(X_test)
   assert not np.isnan(X_test_imp).any()
   print(X_test_imp)
   ```
   </details>

5. **(Advanced)** Why does `SimpleImputer` default to `keep_empty_features=False`, and what breaks in a `Pipeline` during cross-validation when a rare numeric column happens to be 100% NaN in one fold? Fix it using `keep_empty_features=True`.
   <details><summary>Solution</summary>

   When a column is all-NaN in one training fold, `keep_empty_features=False` drops that column in `fit_transform`, shrinking `X.shape[1]` by 1 and mismatching downstream estimators or `get_feature_names_out` expectations (or producing inconsistent shapes across folds). Fix:

   ```python
   import numpy as np
   from sklearn.impute import SimpleImputer

   X_fold = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]])
   imp = SimpleImputer(strategy="median", keep_empty_features=True)
   print(imp.fit_transform(X_fold))  # column 1 kept and filled with 0.0
   ```
   </details>

6. **(Advanced)** Demonstrate why computing `SimpleImputer(strategy="mean")` before `train_test_split` leaks information from `X_test` into `X_train` when `X_test` contains a large outlier.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.impute import SimpleImputer
   from sklearn.model_selection import train_test_split

   X = np.array([[10], [12], [14], [np.nan], [16], [10000]], dtype=float)
   # Leaky: mean includes 10000 from the test row
   leaky_mean = SimpleImputer(strategy="mean").fit(X).statistics_[0]

   X_train, X_test = train_test_split(X, test_size=0.2, shuffle=False)
   clean_mean = SimpleImputer(strategy="mean").fit(X_train).statistics_[0]
   print(f"Leaky mean: {leaky_mean:.2f} | Clean train-only mean: {clean_mean:.2f}")
   ```
   </details>

---

## 8. Quick Revision Summary

- **Golden rule:** Fit imputers, outlier clippers, and constant-column detectors strictly on `X_train`; only call `.transform()` on `X_val` and `X_test`.
- Replace sentinel values (`-999`, `"N/A"`, `"?"`) with `np.nan` **before** imputing; deduplicate ingestion bugs before splitting.
- Use `SimpleImputer(strategy="median", add_indicator=True)` for skewed numeric features when missingness may carry signal.
- Always scale before `KNNImputer` so Euclidean distances aren't skewed by feature units.
- Prefer `keep_empty_features=True` if a feature can ever be completely missing in a CV fold or batch.
- Use `.set_output(transform="pandas")` to keep column names readable during debugging, or `.to_numpy(dtype=np.float32/64)` for explicit ndarray handoffs.

## Related Notes

- [Train / Test Split & Cross-Validation](./train_test_split.md)
- [Encoding and Scaling](./encoding_and_scaling.md)
- [Scikit-Learn Pipelines](./scikit_learn_pipeline.md)
- [Pandas Missing Values](../03_Pandas/missing_values.md)
- [NumPy Indexing and Slicing](../02_NumPy/indexing_and_slicing.md)
- [ML Implementation Exercises](../09_Practice/ml_implementation_exercises.md)
