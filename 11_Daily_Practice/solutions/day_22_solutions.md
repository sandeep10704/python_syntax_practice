# Day 22 Solutions — Encoding, Scaling & Feature Engineering

> **Environment:** `scikit-learn>=1.6`, `pandas>=2.2`, `numpy>=2.0`  
> [← Back to Day 22 Problems](../day_22.md)

---

## Solution 1 — Dense `OneHotEncoder` with Unseen-Category Safety

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

X_train = pd.DataFrame({"city": ["BLR", "DEL", "MUM", "BLR"]})
X_test = pd.DataFrame({"city": ["DEL", "HYD"]})

ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
X_train_enc = ohe.fit_transform(X_train)  # [4, 3] dense float64
X_test_enc = ohe.transform(X_test)        # [2, 3] dense float64

assert isinstance(X_train_enc, np.ndarray)
assert X_train_enc.shape == (4, 3) and X_test_enc.shape == (2, 3)
assert ohe.get_feature_names_out(["city"]).tolist() == ["city_BLR", "city_DEL", "city_MUM"]
assert X_test_enc.tolist() == [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
print("Features:", ohe.get_feature_names_out(["city"]).tolist())
print("X_test_enc:\n", X_test_enc)
```

**Key Takeaway:** Always use `sparse_output=False` (sklearn 1.2+; legacy `sparse=` was removed in 1.4) when downstream steps like `set_output(transform="pandas")` or dense MLPs require NumPy arrays.

---

## Solution 2 — `OrdinalEncoder` with Explicit Order & Unknown Sentinel

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

tier_order = [["free", "basic", "pro", "enterprise"]]
X_train = pd.DataFrame({"tier": ["free", "pro", "basic", "enterprise"]})
X_test = pd.DataFrame({"tier": ["basic", "legacy", "enterprise"]})

oe = OrdinalEncoder(
    categories=tier_order,
    handle_unknown="use_encoded_value",
    unknown_value=-1,
)
X_train_enc = oe.fit_transform(X_train)  # [4, 1]
X_test_enc = oe.transform(X_test)        # [3, 1]

assert X_train_enc.shape == (4, 1) and X_test_enc.shape == (3, 1)
assert X_train_enc.ravel().tolist() == [0.0, 2.0, 1.0, 3.0]
assert X_test_enc.ravel().tolist() == [1.0, -1.0, 3.0]
print("X_test_enc:", X_test_enc.ravel().tolist())
```

**Key Takeaway:** Explicit `categories=...` preserves true ordinal rank (`free < basic < pro < enterprise`); default alphabetical ordering would corrupt monotonic relationships for linear and tree models.

---

## Solution 3 — `StandardScaler` vs `RobustScaler` on Outlier-Heavy Data

```python
import numpy as np
from sklearn.preprocessing import RobustScaler, StandardScaler

X = np.array([[10.0], [12.0], [11.0], [13.0], [12.0], [1000.0]])

ss = StandardScaler()
X_std = ss.fit_transform(X)  # [6, 1]

rs = RobustScaler()
X_rob = rs.fit_transform(X)  # [6, 1]

assert np.isclose(ss.mean_[0], 1058.0 / 6.0, atol=1e-4)
assert np.isclose(ss.scale_[0], 368.3561, atol=1e-3)
assert np.allclose(X_std.ravel(), [-0.4516, -0.4461, -0.4488, -0.4434, -0.4461, 2.2361], atol=1e-3)
assert (X_std[:5].max() - X_std[:5].min()) < 0.01

assert np.isclose(rs.center_[0], 12.0)
assert np.isclose(rs.scale_[0], 1.5)
assert np.allclose(X_rob.ravel(), [-1.3333, 0.0, -0.6667, 0.6667, 0.0, 658.6667], atol=1e-3)
assert np.isclose(X_rob[:5].max() - X_rob[:5].min(), 2.0)

print("StandardScaler:", np.round(X_std.ravel(), 4).tolist())
print("RobustScaler:  ", np.round(X_rob.ravel(), 4).tolist())
```

**Key Takeaway:** A single extreme outlier blows up mean/std so severely that `StandardScaler` collapses all normal samples into `[−0.452, −0.443]`. `RobustScaler` uses median and IQR, preserving inlier geometry.

---

## Solution 4 — Skewness Reduction with `PowerTransformer(method="yeo-johnson")`

```python
import numpy as np
from sklearn.preprocessing import PowerTransformer

def sample_skew(x: np.ndarray) -> float:
    z = (x - x.mean()) / x.std()
    return float(np.mean(z ** 3))

rng = np.random.default_rng(42)
X_train = rng.exponential(scale=10.0, size=(300, 1))
X_train[0, 0] = 0.0
X_test = np.array([[0.0], [5.0], [20.0], [80.0]])

# Verify Box-Cox fails on zero
boxcox_failed = False
try:
    PowerTransformer(method="box-cox").fit(X_train)
except ValueError:
    boxcox_failed = True

pt = PowerTransformer(method="yeo-johnson", standardize=True)
X_train_pt = pt.fit_transform(X_train)  # [300, 1]
X_test_pt = pt.transform(X_test)        # [4, 1]

raw_skew = sample_skew(X_train)
pt_skew = sample_skew(X_train_pt)
assert boxcox_failed is True
assert abs(X_train_pt.mean()) < 1e-12
assert abs(X_train_pt.std() - 1.0) < 1e-12
assert abs(pt_skew) < abs(raw_skew)
assert np.all(np.diff(X_test_pt.ravel()) > 0)
print(f"Skew: {raw_skew:.3f} -> {pt_skew:.3f} | test_pt: {np.round(X_test_pt.ravel(), 3).tolist()}")
```

**Key Takeaway:** Box-Cox requires strictly positive values (`x > 0`); Yeo-Johnson seamlessly handles zeros and negative values while estimating its power parameter `λ` strictly on `X_train`.

---

## Solution 5 — Cyclical Time Encoding (`sin` / `cos`)

```python
import numpy as np

def encode_cyclical(values: np.ndarray, period: float = 24.0) -> np.ndarray:
    angles = 2.0 * np.pi * values / period
    return np.column_stack([np.sin(angles), np.cos(angles)])  # [N, 2]

hours = np.array([0, 6, 12, 18, 23], dtype=np.float64)
encoded = encode_cyclical(hours, period=24.0)  # [5, 2]

expected = np.array([
    [0.0, 1.0],
    [1.0, 0.0],
    [0.0, -1.0],
    [-1.0, 0.0],
    [-0.2588, 0.9659],
])
dist_23_0 = float(np.linalg.norm(encoded[4] - encoded[0]))
dist_23_12 = float(np.linalg.norm(encoded[4] - encoded[2]))

assert encoded.shape == (5, 2)
assert np.allclose(encoded, expected, atol=1e-4)
assert np.allclose(encoded[:, 0] ** 2 + encoded[:, 1] ** 2, 1.0)
assert np.isclose(dist_23_0, 0.2611, atol=1e-3)
assert np.isclose(dist_23_12, 1.9829, atol=1e-3)
assert dist_23_0 < dist_23_12
print(f"dist(23, 0)={dist_23_0:.4f} << dist(23, 12)={dist_23_12:.4f}")
```

**Key Takeaway:** Both `sin` and `cos` are required to uniquely identify a point on the circle (`sin` alone collides on `h=3` vs `h=9`, and `cos` alone collides on `h=6` vs `h=18`).

---

## Solution 6 — Pure Interaction Terms via `PolynomialFeatures`

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures

X = pd.DataFrame({
    "x1": [2.0, 1.0],
    "x2": [3.0, 4.0],
    "x3": [5.0, 2.0],
})

poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
X_inter = poly.fit_transform(X)  # [2, 6]
names = poly.get_feature_names_out(X.columns).tolist()

assert X_inter.shape == (2, 6)
assert names == ["x1", "x2", "x3", "x1 x2", "x1 x3", "x2 x3"]
assert "1" not in names and "x1^2" not in names
assert X_inter.tolist() == [
    [2.0, 3.0, 5.0, 6.0, 10.0, 15.0],
    [1.0, 4.0, 2.0, 4.0, 2.0, 8.0],
]
print("Names:", names)
print("Values:\n", X_inter)
```

**Key Takeaway:** Setting `include_bias=False` avoids redundant intercept columns in linear models that already fit `fit_intercept=True`, and `interaction_only=True` keeps feature growth linear in self-products.

---

## Solution 7 — Leakage-Free `TargetEncoder` (Out-of-Fold Smoothing)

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

te = TargetEncoder(target_type="binary", smooth="auto", cv=3, random_state=42)
X_train_te = te.fit_transform(X_train, y_train)  # [13, 1] out-of-fold smoothed!
X_test_te = te.transform(X_test)                 # [3, 1] full-train smoothed

global_mean = float(y_train.mean())
assert X_train_te.shape == (13, 1) and X_test_te.shape == (3, 1)
assert np.all((X_train_te > 0.0) & (X_train_te < 1.0))
assert X_test_te[0, 0] > X_test_te[1, 0]
assert np.isclose(X_test_te[2, 0], global_mean)
print("Global mean:", round(global_mean, 4))
print("Test encodings [M_A, M_B, M_NEW]:", np.round(X_test_te.ravel(), 4).tolist())
```

**Leakage Takeaway:** Naive groupby-mean target encoding leaks each row's own label into its feature value, catastrophically overfitting rare/singleton IDs (`M_RARE → 1.0`). Scikit-learn's `TargetEncoder.fit_transform()` uses internal cross-fitting plus empirical Bayes shrinkage toward the prior mean.

---

## Solution 8 — Support-Ticket `TfidfVectorizer` (Train-Only Vocab & N-grams)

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

vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, norm="l2")
X_train = vec.fit_transform(train_docs)  # [4, V] sparse CSR
X_test = vec.transform(test_docs)        # [1, V] sparse CSR

train_norms = np.linalg.norm(X_train.toarray(), axis=1)
test_norms = np.linalg.norm(X_test.toarray(), axis=1)
sims = (X_test @ X_train.T).toarray().ravel()  # [4]

assert X_train.shape[0] == 4 and X_test.shape[0] == 1
assert X_train.shape[1] == X_test.shape[1]
assert "zx999" not in vec.vocabulary_
assert np.allclose(train_norms, 1.0) and np.allclose(test_norms, 1.0)
assert int(np.argmax(sims)) == 0
print("Vocab size:", len(vec.vocabulary_), "| Cosine sims:", np.round(sims, 4).tolist())
```

**Key Takeaway:** Fitting `TfidfVectorizer` on combined train+test leaks test inverse-document frequencies (IDF) and vocabulary presence. Because `norm="l2"` unit-normalizes every row, cosine similarity reduces to a fast sparse dot product `X_test @ X_train.T`.

---

## Solution 9 — Train-Only Feature Selection (`VarianceThreshold` → `SelectKBest`)

```python
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif

rng = np.random.default_rng(42)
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

vt = VarianceThreshold(threshold=0.0)
X_tr_vt = vt.fit_transform(X_train)   # [120, 4]
X_te_vt = vt.transform(X_test)        # [40, 4]
vt_names = vt.get_feature_names_out()

kbest = SelectKBest(score_func=f_classif, k=2)
X_train_sel = kbest.fit_transform(X_tr_vt, y_train)  # [120, 2]
X_test_sel = kbest.transform(X_te_vt)                # [40, 2]
selected_names = kbest.get_feature_names_out(vt_names).tolist()

assert vt_names.tolist() == ["sig_pos", "noise_a", "sig_neg", "noise_b"]
assert X_train_sel.shape == (120, 2) and X_test_sel.shape == (40, 2)
assert selected_names == ["sig_pos", "sig_neg"]
print("After VT:", vt_names.tolist(), "| Selected:", selected_names)
```

**Leakage Takeaway:** Performing supervised feature selection (`SelectKBest`) on the full dataset *before* CV or train/test splitting is one of the most common subtle ML bugs — it gives wildly optimistic scores even on pure noise! Always put feature selection inside the training split or `Pipeline`.

---

## Solution 10 — Heterogeneous `ColumnTransformer` Routing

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

num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
    ("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
])
ord_pipe = Pipeline([
    ("ord", OrdinalEncoder(
        categories=[["free", "basic", "pro"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )),
])

pre = ColumnTransformer(
    transformers=[
        ("num", num_pipe, ["amount", "age"]),
        ("cat", cat_pipe, ["city"]),
        ("ord", ord_pipe, ["tier"]),
    ],
    remainder="drop",
    sparse_threshold=0.0,
)

X_train_out = pre.fit_transform(X_train)  # [4, 6]
X_test_out = pre.transform(X_test)        # [2, 6]
names = pre.get_feature_names_out().tolist()

expected_names = [
    "num__amount", "num__age",
    "cat__city_BLR", "cat__city_DEL", "cat__city_MISSING",
    "ord__tier",
]
assert X_train_out.shape == (4, 6) and X_test_out.shape == (2, 6)
assert names == expected_names
assert not np.isnan(X_train_out).any() and not np.isnan(X_test_out).any()
assert X_test_out[0, 2:5].tolist() == [0.0, 0.0, 0.0] and X_test_out[0, 5] == -1.0
assert X_test_out[1, 2:5].tolist() == [0.0, 0.0, 1.0] and X_test_out[1, 5] == 2.0
print("Features:", names)
print("X_test_out:\n", np.round(X_test_out, 3))
```

**Key Takeaway:** Routing each column type through its own `Pipeline` branch lets you cleanly distinguish genuine missingness (`"MISSING"`) from unseen production categories (`[0, 0, 0]`) while dropping identifier columns automatically.

---

[← Back to Day 22 Problems](../day_22.md) · [30-Day Index](../README.md) · [Day 23 Problems →](../day_23.md)
