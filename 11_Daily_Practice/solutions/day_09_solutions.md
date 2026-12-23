# Day 09 — Solutions (Aggregations, Statistics & Linear Algebra)

> **Environment:** `pip install numpy>=2.0`

---

### Solution 1 — Per-Class & Global Confusion Matrix Metrics

```python
import numpy as np

cm = np.array([
    [8, 1, 1],
    [2, 6, 0],
    [0, 2, 5],
], dtype=np.int64)  # (C=3, C=3) rows=true, cols=pred

tp = np.diag(cm).astype(np.float64)    # (3,)
support = cm.sum(axis=1)               # (3,) true totals
pred_sum = cm.sum(axis=0)              # (3,) predicted totals

precision = np.divide(tp, pred_sum, out=np.zeros_like(tp), where=pred_sum > 0)  # (3,)
recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)       # (3,)
denom_f1 = precision + recall
f1 = np.divide(2.0 * precision * recall, denom_f1, out=np.zeros_like(tp), where=denom_f1 > 0)  # (3,)
accuracy = float(tp.sum() / cm.sum())

print("tp:", tp.astype(int), "support:", support, "pred_sum:", pred_sum)
print("precision:", np.round(precision, 4))
print("recall:", np.round(recall, 4))
print("f1:", np.round(f1, 4))
print("accuracy:", round(accuracy, 4))
```

**Output:**
```text
tp: [8 6 5] support: [10  8  7] pred_sum: [10  9  6]
precision: [0.8    0.6667 0.8333]
recall: [0.8    0.75   0.7143]
f1: [0.8    0.7059 0.7692]
accuracy: 0.76
```

**Explanation:** `cm.sum(axis=1)` collapses predicted classes to yield true class counts (`support`), while `axis=0` collapses true classes to yield predicted counts. `np.divide(..., where=...)` eliminates divide-by-zero warnings cleanly.
**Memory/Speed Takeaway:** Computing metrics straight from the `(C, C)` confusion matrix is O(C²) instead of rescanning O(N) labels per class.

---

### Solution 2 — NaN-Safe Sensor Telemetry Statistics & Imputation

```python
import numpy as np

readings = np.array([
    [10.0, 20.0, np.nan, 40.0, 50.0],
    [12.0, np.nan, 30.0, 42.0, np.nan],
    [14.0, 24.0, 34.0, 44.0, 54.0],
    [np.nan, 22.0, 32.0, 46.0, 52.0],
], dtype=np.float64)  # (4, 5)

col_mean = np.nanmean(readings, axis=0)          # (5,)
col_std = np.nanstd(readings, axis=0, ddof=0)    # (5,)
col_median = np.nanmedian(readings, axis=0)      # (5,)
nan_mask = np.isnan(readings)                    # (4, 5) bool
missing_frac = nan_mask.mean(axis=0)             # (5,)

imputed = np.where(nan_mask, col_mean[None, :], readings)  # (4, 5)

print("col_mean:", np.round(col_mean, 4))
print("col_std:", np.round(col_std, 4))
print("col_median:", np.round(col_median, 4))
print("missing_frac:", missing_frac)
print("any nan left:", bool(np.isnan(imputed).any()))
print("imputed values:", imputed[0, 2], imputed[1, 1], imputed[1, 4], imputed[3, 0])
```

**Output:**
```text
col_mean: [12. 22. 32. 43. 52.]
col_std: [1.633  1.633  1.633  2.2361 1.633 ]
col_median: [12. 22. 32. 43. 52.]
missing_frac: [0.25 0.25 0.25 0.   0.25]
any nan left: False
imputed values: 32.0 22.0 52.0 12.0
```

**Explanation:** `nanmean`/`nanstd`/`nanmedian` mask out `NaN` entries before reducing. Reusing `nan_mask` avoids scanning for `NaN` twice.
**Memory/Speed Takeaway:** `nan*` reductions allocate a boolean mask and are slower than standard reductions when data is clean — run `if np.isnan(x).any():` as a fast-path check on large arrays.

---

### Solution 3 — Vector Norms & Safe Row-Wise L2 Normalization

```python
import numpy as np

E = np.array([
    [3.0, 4.0, 0.0],
    [0.0, 0.0, 0.0],
    [1.0, 2.0, 2.0],
    [-2.0, 0.0, 0.0],
], dtype=np.float64)  # (4, 3)

l1 = np.linalg.norm(E, ord=1, axis=1)                # (4,)
l2_kd = np.linalg.norm(E, ord=2, axis=1, keepdims=True)  # (4, 1)
linf = np.linalg.norm(E, ord=np.inf, axis=1)         # (4,)

E_norm = np.divide(E, l2_kd, out=np.zeros_like(E), where=l2_kd > 0)  # (4, 3)

print("l1:", l1)
print("l2:", l2_kd.ravel())
print("linf:", linf)
print("E_norm:\n", np.round(E_norm, 4))
```

**Output:**
```text
l1: [7. 0. 5. 2.]
l2: [5. 0. 3. 2.]
linf: [4. 0. 2. 2.]
E_norm:
 [[ 0.6     0.8     0.    ]
 [ 0.      0.      0.    ]
 [ 0.3333  0.6667  0.6667]
 [-1.      0.      0.    ]]
```

**Explanation:** Specifying `keepdims=True` produces `(4, 1)` so `np.divide` broadcasts cleanly across the 3 columns while leaving zero-norm row `1` safely at `0.0`.
**Memory/Speed Takeaway:** For L2 norm squared (when you don't need the root), `np.sum(E * E, axis=1)` avoids `sqrt` entirely.

---

### Solution 4 — Pairwise Cosine Similarity Matrix

```python
import numpy as np

Q = np.array([
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 0.0, 0.0],
], dtype=np.float64)  # (3, 3)
K = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0],
], dtype=np.float64)  # (4, 3)

def unit_normalize(A: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(A, axis=1, keepdims=True)  # (N, 1)
    return np.divide(A, norms, out=np.zeros_like(A), where=norms > 0)

cos_sim = unit_normalize(Q) @ unit_normalize(K).T  # (3, 4)

print("cos_sim:\n", np.round(cos_sim, 4))
```

**Output:**
```text
cos_sim:
 [[ 1.      0.      0.7071 -1.    ]
 [ 0.7071  0.7071  1.     -0.7071]
 [ 0.      0.      0.      0.    ]]
```

**Explanation:** Cosine similarity between row vectors reduces to a dot product once rows are unit-normalized. The zero-norm guard ensures row `2` yields zeros instead of `NaN`.
**Memory/Speed Takeaway:** Normalizing `Q` (`O(MD)`) and `K` (`O(ND)`) once before a single BLAS `GEMM` is orders of magnitude faster than computing `||q|| * ||k||` across all `M * N` pairs.

---

### Solution 5 — Sample Covariance Matrix & Pearson Correlation Matrix

```python
import numpy as np

X = np.array([
    [2.0, 4.0, 1.0],
    [4.0, 8.0, 0.0],
    [6.0, 10.0, 2.0],
    [8.0, 14.0, 1.0],
    [10.0, 19.0, 1.0],
], dtype=np.float64)  # (N=5, D=3)

mean = X.mean(axis=0, keepdims=True)            # (1, 3)
X_c = X - mean                                  # (5, 3)
cov = (X_c.T @ X_c) / (X.shape[0] - 1)          # (3, 3) ddof=1

std = np.sqrt(np.diag(cov))                     # (3,)
denom = np.outer(std, std)                      # (3, 3)
corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)  # (3, 3)

print("mean:", mean.ravel())
print("cov:\n", np.round(cov, 4))
print("matches np.cov:", bool(np.allclose(cov, np.cov(X, rowvar=False, ddof=1))))
print("corr:\n", np.round(corr, 4))
```

**Output:**
```text
mean: [ 6. 11.  1.]
cov:
 [[10.  18.   0.5]
 [18.  33.   0.5]
 [ 0.5  0.5  0.5]]
matches np.cov: True
corr:
 [[1.     0.9909 0.2236]
 [0.9909 1.     0.1231]
 [0.2236 0.1231 1.    ]]
```

**Explanation:** Centering columns and dividing `X_c.T @ X_c` by `N - 1` directly implements unbiased sample covariance (`rowvar=False`). Dividing element-wise by `std_i * std_j` yields Pearson correlation in `[-1, 1]`.
**Memory/Speed Takeaway:** `X_c.T @ X_c` uses BLAS SYRK/GEMM directly and avoids `np.cov`'s extra validation/transpose overhead on large batches.

---

### Solution 6 — Tensor Contractions with `np.einsum`

```python
import numpy as np

A = np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], dtype=np.int64)  # (2, 2, 3)
B = np.array([[[1, 0], [0, 1], [1, 1]], [[2, 1], [1, 0], [0, 2]]], dtype=np.int64)  # (2, 3, 2)
M = np.array([[2, 1, 0], [3, 5, 4], [7, 8, 9]], dtype=np.int64)                     # (3, 3)
X = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int64)                              # (3, 2)
W = np.array([[2, 3], [4, 5]], dtype=np.int64)                                      # (2, 2)
Y = np.array([[1, 2], [3, 4], [2, 1]], dtype=np.int64)                              # (3, 2)

bmm = np.einsum("bik,bkj->bij", A, B)          # (2, 2, 2)
trace = int(np.einsum("ii->", M))              # scalar
bilinear = np.einsum("bi,ij,bj->b", X, W, Y)   # (3,)
row_dots = np.einsum("bi,bi->b", X, Y)         # (3,)

print("bmm:\n", bmm)
print("trace:", trace)
print("bilinear:", bilinear)
print("row_dots:", row_dots)
```

**Output:**
```text
bmm:
 [[[ 4  5]
  [10 11]]

 [[22 25]
  [31 34]]]
trace: 16
bilinear: [ 8 32 20]
row_dots: [1 4 3]
```

**Explanation:** Einstein summation notation names every axis explicitly: repeated indices appearing on the input side but omitted from the output side are summed over; indices repeated inside a single operand (`ii`) select the diagonal.
**Memory/Speed Takeaway:** Pass `optimize=True` on multi-operand contractions (`"bi,ij,bj->b"`) so NumPy chooses the lowest-FLOP contraction order and delegates to BLAS.

---

### Solution 7 — OLS & Ridge Regression Normal Equation

```python
import numpy as np

X = np.array([
    [1.0, 0.0],
    [1.0, 1.0],
    [1.0, 2.0],
    [1.0, 3.0],
    [1.0, 4.0],
], dtype=np.float64)  # (5, 2)
y = np.array([1.1, 2.9, 5.2, 6.8, 9.0], dtype=np.float64)  # (5,)
lam = 0.5

XtX = X.T @ X                                     # (2, 2)
Xty = X.T @ y                                     # (2,)
w_ols, _, _, _ = np.linalg.lstsq(X, y, rcond=None)  # (2,)
rmse_ols = float(np.sqrt(np.mean((y - X @ w_ols) ** 2)))

w_ridge = np.linalg.solve(XtX + lam * np.eye(X.shape[1]), Xty)  # (2,)

print("XtX:\n", XtX, "\nXty:", Xty)
print("w_ols:", np.round(w_ols, 4), "rmse_ols:", round(rmse_ols, 4))
print("w_ridge:", np.round(w_ridge, 4))
```

**Output:**
```text
XtX:
 [[ 5. 10.]
 [10. 30.]] 
Xty: [25.  69.7]
w_ols: [1.06 1.97] rmse_ols: 0.1349
w_ridge: [0.9668 1.9683]
```

**Explanation:** `np.linalg.lstsq` uses SVD under the hood (avoiding squaring the condition number $\kappa(X)^2$); `np.linalg.solve` uses LU factorization directly on the regularized symmetric system $(X^\top X + \lambda I)$.
**Memory/Speed Takeaway:** Never invert with `np.linalg.inv(A) @ b` — `solve(A, b)` is both faster and substantially more numerically accurate. (Note: in production Ridge, you typically exclude the intercept column from the $\lambda I$ penalty.)

---

### Solution 8 — PCA via Truncated SVD (`full_matrices=False`)

```python
import numpy as np

X = np.array([
    [2.0, 4.0, 1.0],
    [4.0, 8.0, 0.0],
    [6.0, 10.0, 2.0],
    [8.0, 14.0, 1.0],
    [10.0, 19.0, 1.0],
], dtype=np.float64)  # (N=5, D=3)
k = 2

X_c = X - X.mean(axis=0, keepdims=True)               # (5, 3)
U, s, Vt = np.linalg.svd(X_c, full_matrices=False)    # U:(5,3), s:(3,), Vt:(3,3)

explained_var = (s ** 2) / (X.shape[0] - 1)           # (3,)
explained_var_ratio = explained_var / explained_var.sum()  # (3,)

Z = X_c @ Vt[:k].T                                    # (5, 2) projected scores
X_recon = Z @ Vt[:k]                                  # (5, 3) reconstructed centered data
recon_err = float(np.linalg.norm(X_c - X_recon, ord="fro"))

print("s:", np.round(s, 4))
print("explained_var:", np.round(explained_var, 4))
print("explained_var_ratio:", np.round(explained_var_ratio, 4))
print("top-2 cumulative:", round(float(explained_var_ratio[:k].sum()), 4))
print("Z shape:", Z.shape)
print("recon_err:", round(recon_err, 4), "s[2]:", round(float(s[2]), 4))
```

**Output:**
```text
s: [13.0952  1.5215  0.4489]
explained_var: [42.8709  0.5787  0.0504]
explained_var_ratio: [0.9855 0.0133 0.0012]
top-2 cumulative: 0.9988
Z shape: (5, 2)
recon_err: 0.4489 s[2]: 0.4489
```

**Explanation:** SVD factors centered data directly without forming $X_c^\top X_c$, preserving full numerical precision even for small singular values. The top-2 components capture `99.88%` of total variance.
**Memory/Speed Takeaway:** `full_matrices=False` (economy SVD) returns `U` of shape `(N, min(N, D))` instead of `(N, N)` — critical when `N >> D`!

---

### Solution 9 — Low-Rank Matrix Approximation & Condition Number

```python
import numpy as np

A = np.array([
    [10.0, 0.0, 2.0, 0.0],
    [0.0, 5.0, 0.0, 0.0],
    [2.0, 0.0, 0.5, 0.0],
    [0.0, 0.0, 0.0, 0.01],
], dtype=np.float64)  # (4, 4)
rank = 2

U, s, Vt = np.linalg.svd(A, full_matrices=False)   # U:(4,4), s:(4,), Vt:(4,4)
cond = float(s[0] / s[-1])
A2 = (U[:, :rank] * s[:rank]) @ Vt[:rank, :]       # (4, 4) broadcast scaling
fro_err = float(np.linalg.norm(A - A2, ord="fro"))
tail_err = float(np.sqrt(np.sum(s[rank:] ** 2)))

print("s:", np.round(s, 4))
print("cond:", round(cond, 4), "np.linalg.cond:", round(float(np.linalg.cond(A)), 4))
print("fro_err:", round(fro_err, 4), "tail_err:", round(tail_err, 4))
```

**Output:**
```text
s: [10.4039  5.      0.0961  0.01  ]
cond: 1040.3882 np.linalg.cond: 1040.3882
fro_err: 0.0966 tail_err: 0.0966
```

**Explanation:** By the Eckart–Young–Mirsky theorem, truncating SVD to `rank=2` achieves the globally minimal Frobenius approximation error among all rank-2 matrices, equal exactly to the Euclidean norm of the discarded singular values.
**Memory/Speed Takeaway:** `U[:, :r] * s[:r]` scales columns in O(Mr) without allocating an `r × r` diagonal matrix.

---

### Solution 10 — Batch Squared Mahalanobis Distance via `np.linalg.solve`

```python
import numpy as np

X = np.array([
    [0.0, 0.0],
    [2.0, 0.0],
    [0.0, 2.0],
    [2.0, 2.0],
], dtype=np.float64)  # (N=4, D=2)
mu = np.array([1.0, 1.0], dtype=np.float64)             # (2,)
cov = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float64)  # (2, 2)

diff = X - mu                             # (4, 2)
z = np.linalg.solve(cov, diff.T)          # (2, 4) solves cov @ z = diff.T
maha2 = np.einsum("ij,ji->i", diff, z)    # (4,) = (diff.T * z).sum(axis=0)

print("maha2:", np.round(maha2, 4))
```

**Output:**
```text
maha2: [0.6667 2.     2.     0.6667]
```

**Explanation:** Solving `cov @ z = diff.T` computes $\Sigma^{-1}(x_i - \mu)$ for all 4 samples in one LU factorization, and `einsum` computes each sample's dot product with its own residual. Because variance is larger along `(1, 1)` than `(1, -1)`, `[0, 0]` and `[2, 2]` have lower Mahalanobis distance.
**Memory/Speed Takeaway:** Calling `solve` once for the entire `(D, N)` RHS amortizes the $O(D^3)$ factorization over all `N` samples, avoiding explicit matrix inversion.

---

[← Back to Day 09 Problems](../day_09.md) | [Next: Day 10 Solutions →](./day_10_solutions.md)
