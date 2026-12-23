# Day 22 — Encoding, Scaling & Feature Engineering

> **Environment:** `scikit-learn>=1.6`, `pandas>=2.2`, `numpy>=2.0` (Python 3.11+ recommended)  
> **Target Time:** 30–45 min · **Difficulty:** 3 Easy / 4 Medium / 3 Advanced  
> **Focus:** `OneHotEncoder(sparse_output=False)`, `OrdinalEncoder`, `TargetEncoder`, `StandardScaler`/`RobustScaler`/`PowerTransformer`, `PolynomialFeatures`, cyclical sin/cos, `TfidfVectorizer`, `VarianceThreshold`, `SelectKBest`, `ColumnTransformer`

> **No spoilers:** Attempt all 10 problems cold before opening any hint or solution.

---

## Problem 1 (Easy) — Dense `OneHotEncoder` with Unseen-Category Safety

### Problem Statement
Fit a dense `OneHotEncoder` on customer cities from training data (`"BLR"`, `"DEL"`, `"MUM"`), then transform a test batch containing an unseen city `"HYD"`. Ensure the output is a dense NumPy array (not a SciPy sparse matrix) and unseen categories become all-zero rows instead of crashing.

### Input
```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

X_train = pd.DataFrame({"city": ["BLR", "DEL", "MUM", "BLR"]})
X_test = pd.DataFrame({"city": ["DEL", "HYD"]})
```

### Expected Output
- `isinstance(X_train_enc, np.ndarray)` is `True` (dense, NOT sparse)
- `X_train_enc.shape == (4, 3)`, `X_test_enc.shape == (2, 3)`
- `ohe.get_feature_names_out(["city"]).tolist() == ["city_BLR", "city_DEL", "city_MUM"]`
- `X_test_enc.tolist() == [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]` (unseen `"HYD"` → all zeros)

### Constraints
- Use `OneHotEncoder(sparse_output=False, handle_unknown="ignore")` (do NOT use legacy `sparse=False`, which was removed in sklearn 1.4+).
- Fit on `X_train` only.

<details><summary>Hint</summary>

`OneHotEncoder` sorts unique training categories alphabetically (`["BLR", "DEL", "MUM"]`). Passing `sparse_output=False` returns a dense `float64` NumPy array directly.

</details>

---

## Problem 2 (Easy) — `OrdinalEncoder` with Explicit Order & Unknown Sentinel

### Problem Statement
Encode subscription tiers in their true business order (`free < basic < pro < enterprise`) rather than alphabetical order (`basic, enterprise, free, pro`), and map any unseen production tier (like `"legacy"`) safely to `-1`.

### Input
```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

tier_order = [["free", "basic", "pro", "enterprise"]]
X_train = pd.DataFrame({"tier": ["free", "pro", "basic", "enterprise"]})
X_test = pd.DataFrame({"tier": ["basic", "legacy", "enterprise"]})
```

### Expected Output
- `X_train_enc.ravel().tolist() == [0.0, 2.0, 1.0, 3.0]`
- `X_test_enc.ravel().tolist() == [1.0, -1.0, 3.0]`
- `X_train_enc.shape == (4, 1)`, `X_test_enc.shape == (3, 1)`

### Constraints
- Use `OrdinalEncoder(categories=tier_order, handle_unknown="use_encoded_value", unknown_value=-1)`.
- Do not use `LabelEncoder` (it is intended only for 1D target `y`, not feature matrices `X`).

<details><summary>Hint</summary>

Notice `categories` must be a **list of lists** (one list per column). Setting `handle_unknown="use_encoded_value"` requires providing `unknown_value=-1`.

</details>

---

## Problem 3 (Easy) — `StandardScaler` vs `RobustScaler` on Outlier-Heavy Data

### Problem Statement
A latency feature contains 5 normal readings (`10, 12, 11, 13, 12`) and 1 extreme spike (`1000`). Fit both `StandardScaler` and `RobustScaler` on this 1D column and compare how tightly `StandardScaler` crushes the 5 inliers versus how `RobustScaler` preserves their spread.

### Input
```python
import numpy as np
from sklearn.preprocessing import RobustScaler, StandardScaler

X = np.array([[10.0], [12.0], [11.0], [13.0], [12.0], [1000.0]])
```

### Expected Output
- `StandardScaler`:
  - `mean_ == [176.3333...]` (`1058 / 6`), `scale_ == [368.3561...]`
  - Scaled values (rounded to 4 decimals): `[-0.4516, -0.4461, -0.4488, -0.4434, -0.4461, 2.2361]`
  - Spread (`max - min`) of the 5 inliers shrinks to `< 0.01`!
- `RobustScaler`:
  - `center_ == [12.0]` (median), `scale_ == [1.5]` (IQR = `12.75 - 11.25`)
  - Scaled values (rounded to 4 decimals): `[-1.3333, 0.0, -0.6667, 0.6667, 0.0, 658.6667]`
  - Spread (`max - min`) of the 5 inliers equals exactly `2.0`.

### Constraints
- Use `StandardScaler()` and `RobustScaler()` with default parameters.
- Verify both exact summary stats (`.mean_`/`.scale_` and `.center_`/`.scale_`) and transformed arrays.

<details><summary>Hint</summary>

`StandardScaler` uses population std (`ddof=0`), so `std([10, 12, 11, 13, 12, 1000]) ≈ 368.3561`. `RobustScaler` defaults to `quantile_range=(25.0, 75.0)` and `with_centering=True, with_scaling=True`.

</details>

---

## Problem 4 (Medium) — Skewness Reduction with `PowerTransformer(method="yeo-johnson")`

### Problem Statement
An API response-time feature is heavily right-skewed and **includes `0.0`** (so `method="box-cox"` would raise `ValueError`). Transform `X_train` and `X_test` with `PowerTransformer(method="yeo-johnson", standardize=True)` and verify that training output is standardized and far less skewed than the raw input.

### Input
```python
import numpy as np
from sklearn.preprocessing import PowerTransformer

rng = np.random.default_rng(42)
X_train = rng.exponential(scale=10.0, size=(300, 1))
X_train[0, 0] = 0.0  # zero value breaks Box-Cox!
X_test = np.array([[0.0], [5.0], [20.0], [80.0]])
```

### Expected Output
- Attempting `PowerTransformer(method="box-cox").fit(X_train)` raises `ValueError`.
- `PowerTransformer(method="yeo-johnson", standardize=True)`:
  - `abs(X_train_pt.mean()) < 1e-12`
  - `abs(X_train_pt.std() - 1.0) < 1e-12`
  - `abs(skew(X_train_pt)) < abs(skew(X_train))` (strong skew reduction; compute skewness cleanly with NumPy `(m3 / m2**1.5)`).
  - `X_test_pt` is strictly monotonically increasing (`np.all(np.diff(X_test_pt.ravel()) > 0)`).

### Constraints
- Use `sklearn.preprocessing.PowerTransformer`.
- Fit strictly on `X_train`, then call `.transform(X_test)`.
- Do not add arbitrary `+ 1` shifts to force Box-Cox; use Yeo-Johnson directly.

<details><summary>Hint</summary>

Compute sample skewness in pure NumPy without needing SciPy:
`z = (x - x.mean()) / x.std(); skew = float(np.mean(z ** 3))`. Confirm `ValueError` for Box-Cox inside a `try ... except ValueError:` block.

</details>

---

## Problem 5 (Medium) — Cyclical Time Encoding (`sin` / `cos`)

### Problem Statement
Linear models treat hour `23` and hour `0` as maximally far apart (`|23 - 0| = 23`), even though they are 1 hour apart on a clock. Implement `encode_cyclical(hours, period=24.0)` returning `sin(2π·h/period)` and `cos(2π·h/period)` columns, and prove the unit-circle and wrap-around proximity invariants.

### Input
```python
import numpy as np

hours = np.array([0, 6, 12, 18, 23], dtype=np.float64)
```

### Expected Output
- `encoded.shape == (5, 2)` (`[sin, cos]` columns)
- Exact values rounded to 4 decimals:
  - `h=0`:  `[0.0000, 1.0000]`
  - `h=6`:  `[1.0000, 0.0000]`
  - `h=12`: `[0.0000, -1.0000]`
  - `h=18`: `[-1.0000, 0.0000]`
  - `h=23`: `[-0.2588, 0.9659]`
- Every row lies on the unit circle: `np.allclose(encoded[:, 0]**2 + encoded[:, 1]**2, 1.0)`
- Euclidean distance `dist(23, 0) ≈ 0.2611` is much smaller than `dist(23, 12) ≈ 1.9829`.

### Constraints
- Pure vectorized NumPy (`np.sin`, `np.cos`, `np.column_stack`, `np.linalg.norm`).
- No Python loops.

<details><summary>Hint</summary>

`angle = 2.0 * np.pi * hours / period`. Stack `[np.sin(angle), np.cos(angle)]` column-wise with `np.column_stack`. Check `np.linalg.norm(encoded[4] - encoded[0])`.

</details>

---

## Problem 6 (Medium) — Pure Interaction Terms via `PolynomialFeatures`

### Problem Statement
Generate pairwise interaction features (without squared terms like `x1²` and without the constant bias column `1`) for a 3-feature numeric table using `PolynomialFeatures`, and verify exact output names and row values.

### Input
```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures

X = pd.DataFrame({
    "x1": [2.0, 1.0],
    "x2": [3.0, 4.0],
    "x3": [5.0, 2.0],
})
```

### Expected Output
- `X_inter.shape == (2, 6)`
- `poly.get_feature_names_out(X.columns).tolist() == ["x1", "x2", "x3", "x1 x2", "x1 x3", "x2 x3"]`
- `X_inter.tolist() == [[2.0, 3.0, 5.0, 6.0, 10.0, 15.0], [1.0, 4.0, 2.0, 4.0, 2.0, 8.0]]`

### Constraints
- Use `PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)`.
- Confirm no `"1"` column and no `"x1^2"` column appear in `get_feature_names_out`.

<details><summary>Hint</summary>

With `interaction_only=True` and `include_bias=False`, `d=3` features produce `C(3, 1) + C(3, 2) = 3 + 3 = 6` columns.

</details>

---

## Problem 7 (Medium) — Leakage-Free `TargetEncoder` (Out-of-Fold Smoothing)

### Problem Statement
A high-cardinality `merchant_id` column includes a rare singleton merchant (`"M_RARE"` appearing once with label `1`) and an unseen merchant (`"M_NEW"`) in `X_test`. Use scikit-learn's built-in `TargetEncoder` with cross-fitting (`cv=3`) and empirical Bayes smoothing (`smooth="auto"`) to encode `X_train` without memorizing `y_train`, and transform `X_test` safely.

### Input
```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder

X_train = pd.DataFrame({
    "merchant_id": [
        "M_A", "M_A", "M_A", "M_A", "M_A", "M_A",
        "M_B", "M_B", "M_B", "M_B", "M_B", "M_B",
        "M_RARE",
    ]
})
y_train = np.array([1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1], dtype=np.int64)
X_test = pd.DataFrame({"merchant_id": ["M_A", "M_B", "M_NEW"]})
```

### Expected Output
- `X_train_te.shape == (13, 1)`, `X_test_te.shape == (3, 1)`
- Global target mean is `y_train.mean() == 6/13 ≈ 0.4615`.
- Every training OOF value in `X_train_te` lies **strictly inside `(0, 1)`** (smoothed — no exact `0.0` or `1.0` memorization!).
- In `X_test_te`:
  - `"M_A"` encodes strictly higher than `"M_B"` (`X_test_te[0, 0] > X_test_te[1, 0]`).
  - Unseen `"M_NEW"` falls back to the exact training global mean (`np.isclose(X_test_te[2, 0], y_train.mean())`).

### Constraints
- Use `TargetEncoder(target_type="binary", smooth="auto", cv=3, random_state=42)`.
- Call `fit_transform(X_train, y_train)` for training (uses internal cross-fitting!) and `transform(X_test)` for test (uses full-train smoothed stats).
- Pass 2D DataFrame `X_train` (not a 1D Series).

<details><summary>Hint</summary>

`TargetEncoder.fit_transform(X, y)` intentionally differs from `fit(X, y).transform(X)`: the former computes out-of-fold estimates to prevent target leakage, while `transform(X_test)` uses `te.target_mean_` for unseen categories.

</details>

---

## Problem 8 (Advanced) — Support-Ticket `TfidfVectorizer` (Train-Only Vocab & N-grams)

### Problem Statement
Build a TF-IDF feature extractor for customer support tickets using unigrams + bigrams (`ngram_range=(1, 2)`), sublinear TF scaling (`sublinear_tf=True`), and L2 row normalization (`norm="l2"`). Fit strictly on 4 training tickets, then transform a test ticket containing an unseen product code `"zx999"` and compute its cosine similarity against every training ticket.

### Input
```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

train_docs = [
    "payment failed checkout error",
    "refund request duplicate payment",
    "password reset login issue",
    "login error account locked",
]
test_docs = ["payment error zx999"]
```

### Expected Output
- `X_train.shape[0] == 4`, `X_test.shape[0] == 1`, and `X_train.shape[1] == X_test.shape[1]` (fixed train vocabulary).
- `"zx999" not in vec.vocabulary_` (unseen test token ignored).
- Every L2 row norm in `X_train` and `X_test` equals `1.0` (`np.allclose(..., 1.0)`).
- Cosine similarities `(X_test @ X_train.T).toarray().ravel()` show ticket 0 (`"payment failed checkout error"`) is the **strictly top match** (`argmax == 0`).

### Constraints
- Use `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, norm="l2")`.
- Fit strictly on `train_docs`; transform `test_docs`.
- Compute cosine similarity via matrix multiplication `X_test @ X_train.T` (valid because rows are L2-normalized!).

<details><summary>Hint</summary>

When `norm="l2"` is enabled, every non-empty row vector has unit Euclidean length, so the dot product equals cosine similarity directly.

</details>

---

## Problem 9 (Advanced) — Train-Only Feature Selection (`VarianceThreshold` → `SelectKBest`)

### Problem Statement
A tabular matrix has 5 columns:
- col `0`: constant (`7.0` everywhere)
- col `1`: informative (strongly positive correlation with `y`)
- col `2`: pure noise
- col `3`: informative (strongly negative correlation with `y`)
- col `4`: pure noise

Chain `VarianceThreshold(threshold=0.0)` → `SelectKBest(score_func=f_classif, k=2)` strictly on `X_train, y_train`, transform `X_test`, and map the surviving indices back to the original column names.

### Input
```python
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif

rng = np.random.default_rng(42)
n_train, n_test = 120, 40
y_train = np.array([0] * 60 + [1] * 60, dtype=np.int64)
y_test = np.array([0] * 20 + [1] * 20, dtype=np.int64)

def make_X(y, seed):
    r = np.random.default_rng(seed)
    return pd.DataFrame({
        "const": np.full(len(y), 7.0),
        "sig_pos": y * 3.0 + r.normal(0, 0.5, size=len(y)),
        "noise_a": r.normal(0, 1.0, size=len(y)),
        "sig_neg": -y * 2.5 + r.normal(0, 0.5, size=len(y)),
        "noise_b": r.normal(0, 1.0, size=len(y)),
    })

X_train = make_X(y_train, 10)
X_test = make_X(y_test, 20)
```

### Expected Output
- After `VarianceThreshold`: `["sig_pos", "noise_a", "sig_neg", "noise_b"]` (`"const"` dropped).
- After `SelectKBest(k=2)`: `X_train_sel.shape == (120, 2)`, `X_test_sel.shape == (40, 2)`.
- Surviving original feature names equal `["sig_pos", "sig_neg"]`.

### Constraints
- Fit both `VarianceThreshold` and `SelectKBest` strictly on training data (never inspect `y_test` or `X_test`).
- Use `get_support()` or `get_feature_names_out()` to recover original feature names cleanly.

<details><summary>Hint</summary>

With `VarianceThreshold` fitted on `X_train`, `cols_after_vt = vt.get_feature_names_out()`, then `selected_names = kbest.get_feature_names_out(cols_after_vt)`. Or wrap both steps in a `Pipeline` and call `pipe.get_feature_names_out()`.

</details>

---

## Problem 10 (Advanced) — Heterogeneous `ColumnTransformer` Routing

### Problem Statement
Build a single leak-free `ColumnTransformer` for a mixed fraud DataFrame that routes:
- `["amount", "age"]` → `SimpleImputer(strategy="median")` + `StandardScaler()`
- `["city"]` → `SimpleImputer(strategy="constant", fill_value="MISSING")` + `OneHotEncoder(sparse_output=False, handle_unknown="ignore")`
- `["tier"]` → `OrdinalEncoder(categories=[["free", "basic", "pro"]], handle_unknown="use_encoded_value", unknown_value=-1)`
- drops `"transaction_id"` via `remainder="drop"`

Fit on `X_train`, transform `X_test` (which contains a missing numeric value, a missing city, an unseen city, and an unseen tier!), and inspect the exact dense output shape and column names.

### Input
```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

X_train = pd.DataFrame({
    "transaction_id": ["T1", "T2", "T3", "T4"],
    "amount": [100.0, 200.0, np.nan, 300.0],
    "age": [25.0, 35.0, 45.0, 55.0],
    "city": ["BLR", "DEL", "BLR", np.nan],
    "tier": ["free", "basic", "pro", "basic"],
})
X_test = pd.DataFrame({
    "transaction_id": ["T5", "T6"],
    "amount": [np.nan, 150.0],
    "age": [30.0, 40.0],
    "city": ["HYD", np.nan],
    "tier": ["legacy", "pro"],
})
```

### Expected Output
- `X_train_out.shape == (4, 6)` and `X_test_out.shape == (2, 6)` (`2 num + 3 city OHE [BLR, DEL, MISSING] + 1 tier`)
- Exact `get_feature_names_out()` (6 names):
  `["num__amount", "num__age", "cat__city_BLR", "cat__city_DEL", "cat__city_MISSING", "ord__tier"]`
- Zero `NaN`s in `X_train_out` and `X_test_out`.
- `X_test_out` row 0: city OHE slice is `[0.0, 0.0, 0.0]` (`"HYD"` unseen) and `ord__tier == -1.0` (`"legacy"` unseen).
- `X_test_out` row 1: city OHE slice is `[0.0, 0.0, 1.0]` (`NaN` → `"MISSING"`) and `ord__tier == 2.0` (`"pro"`).

### Constraints
- Use `ColumnTransformer(..., remainder="drop", sparse_threshold=0.0)` with `Pipeline` sub-branches.
- Use `OneHotEncoder(sparse_output=False, handle_unknown="ignore")`.
- Fit strictly on `X_train`; `"transaction_id"` must not appear in any output feature name.

<details><summary>Hint</summary>

Check `num_cols = ["amount", "age"]`, `cat_cols = ["city"]`, `ord_cols = ["tier"]`. Notice `SimpleImputer(strategy="constant", fill_value="MISSING")` runs **before** `OneHotEncoder`, so `NaN` becomes a dedicated `"MISSING"` category instead of crashing or collapsing with unseen `"HYD"`.

</details>

---

**Navigation:** [← Day 21](./day_21.md) · [30-Day Index](./README.md) · [Day 23 →](./day_23.md)  
**[Check Solutions](./solutions/day_22_solutions.md)**
