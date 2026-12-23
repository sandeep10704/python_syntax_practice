# Day 09 — Aggregations (`axis=0/1`, `keepdims`), Statistics & Linear Algebra

> **Environment:** `pip install numpy>=2.0`

**Difficulty Mix:** 3 Easy / 4 Medium / 3 Advanced | **Focus:** Confusion metrics, NaN-safe telemetry stats, norms, cosine similarity, covariance/correlation, `einsum`, OLS/Ridge normal equation, PCA via SVD, low-rank Eckart–Young error, batch Mahalanobis distance.

---

### Problem 1 (Easy) — Per-Class & Global Confusion Matrix Metrics

Given a `(3, 3)` confusion matrix `cm` where **rows = true class** and **columns = predicted class**, compute per-class precision, recall, F1, support, and overall accuracy using axis reductions and safe zero-division guards.

**Input:**
```python
import numpy as np

cm = np.array([
    [8, 1, 1],
    [2, 6, 0],
    [0, 2, 5],
], dtype=np.int64)
```

**Expected Output:**
- `tp`: `[8, 6, 5]`
- `support` (row sums): `[10, 8, 7]`
- `pred_sum` (col sums): `[10, 9, 6]`
- `precision` (rounded to 4 decimals): `[0.8, 0.6667, 0.8333]`
- `recall` (rounded to 4 decimals): `[0.8, 0.75, 0.7143]`
- `f1` (rounded to 4 decimals): `[0.8, 0.7059, 0.7692]`
- `accuracy`: `0.76`

**Constraints:**
- No Python loops.
- Use `np.diag`, `.sum(axis=...)`, and `np.divide(..., out=np.zeros(...), where=denom > 0)` so zero-support classes never emit `nan`/`inf` or warnings.

<details><summary>Hint</summary>
`support = cm.sum(axis=1)` sums across predicted columns; `pred_sum = cm.sum(axis=0)` sums across true rows. Guard both precision/recall and F1 divisions with `np.divide(..., out=..., where=...)`.
</details>

---

### Problem 2 (Easy) — NaN-Safe Sensor Telemetry Statistics & Imputation

A `(4, 5)` sensor matrix (4 timestamps, 5 sensors) contains missing `np.nan` readings. Compute each sensor's `nanmean`, `nanstd` (`ddof=0`), `nanmedian`, and missing-value fraction, then impute every `NaN` with its column's `nanmean` without mutating the original matrix.

**Input:**
```python
import numpy as np

readings = np.array([
    [10.0, 20.0, np.nan, 40.0, 50.0],
    [12.0, np.nan, 30.0, 42.0, np.nan],
    [14.0, 24.0, 34.0, 44.0, 54.0],
    [np.nan, 22.0, 32.0, 46.0, 52.0],
], dtype=np.float64)
```

**Expected Output:**
- `col_mean`: `[12.0, 22.0, 32.0, 43.0, 52.0]`
- `col_std` (rounded to 4 decimals): `[1.633, 1.633, 1.633, 2.2361, 1.633]`
- `col_median`: `[12.0, 22.0, 32.0, 43.0, 52.0]`
- `missing_frac`: `[0.25, 0.25, 0.25, 0.0, 0.25]`
- `imputed` contains zero `NaN`s (`np.isnan(imputed).any() == False`), and `imputed[0, 2] == 32.0`, `imputed[1, 1] == 22.0`, `imputed[1, 4] == 52.0`, `imputed[3, 0] == 12.0`.

**Constraints:**
- No Python loops.
- Use `np.nanmean`, `np.nanstd`, `np.nanmedian`, `np.isnan`, and `np.where` with broadcasting.
- Do NOT mutate `readings`.

<details><summary>Hint</summary>
`np.where(np.isnan(readings), col_mean[None, :], readings)` broadcasts the `(1, 5)` column means cleanly across every missing cell in one expression.
</details>

---

### Problem 3 (Easy) — Vector Norms & Safe Row-Wise L2 Normalization

Given a `(4, 3)` embedding matrix containing an all-zero degenerate vector at row `1`, compute the L1, L2, and L∞ norm of every row, then L2-normalize each row so nonzero rows have unit length and the zero row safely stays `[0.0, 0.0, 0.0]` (no `NaN`!).

**Input:**
```python
import numpy as np

E = np.array([
    [3.0, 4.0, 0.0],
    [0.0, 0.0, 0.0],
    [1.0, 2.0, 2.0],
    [-2.0, 0.0, 0.0],
], dtype=np.float64)
```

**Expected Output:**
- `l1`: `[7.0, 0.0, 5.0, 2.0]`
- `l2`: `[5.0, 0.0, 3.0, 2.0]`
- `linf`: `[4.0, 0.0, 2.0, 2.0]`
- `E_norm` (rounded to 4 decimals):
  ```
  [[ 0.6   ,  0.8   ,  0.    ],
   [ 0.    ,  0.    ,  0.    ],
   [ 0.3333,  0.6667,  0.6667],
   [-1.    ,  0.    ,  0.    ]]
  ```

**Constraints:**
- No Python loops.
- Use `np.linalg.norm(..., ord=..., axis=1)` and `keepdims=True` with safe division (`np.divide(..., out=..., where=...)`).

<details><summary>Hint</summary>
Pass `ord=1`, `ord=2`, and `ord=np.inf` to `np.linalg.norm`. For safe normalization, compute `l2_kd = np.linalg.norm(E, axis=1, keepdims=True)` and call `np.divide(E, l2_kd, out=np.zeros_like(E), where=l2_kd > 0)`.
</details>

---

### Problem 4 (Medium) — Pairwise Cosine Similarity Matrix

Compute the `(3, 4)` cosine similarity matrix between query embeddings `Q (3, 3)` and key embeddings `K (4, 3)`, where row `2` of `Q` is an all-zero vector (its similarity row must safely be all `0.0`, no `NaN`s).

**Input:**
```python
import numpy as np

Q = np.array([
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 0.0, 0.0],
], dtype=np.float64)
K = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0],
], dtype=np.float64)
```

**Expected Output:**
- `cos_sim` (shape `(3, 4)`, rounded to 4 decimals):
  ```
  [[ 1.    ,  0.    ,  0.7071, -1.    ],
   [ 0.7071,  0.7071,  1.    , -0.7071],
   [ 0.    ,  0.    ,  0.    ,  0.    ]]
  ```

**Constraints:**
- No Python loops.
- Normalize `Q` and `K` safely, then use a single matrix multiply `Q_norm @ K_norm.T`.

<details><summary>Hint</summary>
Safe L2-normalization turns cosine similarity into a pure BLAS GEMM: `Q_unit @ K_unit.T`.
</details>

---

### Problem 5 (Medium) — Sample Covariance Matrix & Pearson Correlation Matrix

Given a `(5, 3)` data matrix (`N=5` samples, `D=3` features), compute the unbiased sample covariance matrix (`ddof=1`) manually via centered matrix multiplication `(X_c.T @ X_c) / (N - 1)`, verify it matches `np.cov(X, rowvar=False, ddof=1)`, and derive the `(3, 3)` Pearson correlation matrix directly from the covariance matrix.

**Input:**
```python
import numpy as np

X = np.array([
    [2.0, 4.0, 1.0],
    [4.0, 8.0, 0.0],
    [6.0, 10.0, 2.0],
    [8.0, 14.0, 1.0],
    [10.0, 19.0, 1.0],
], dtype=np.float64)
```

**Expected Output:**
- Feature means: `[6.0, 11.0, 1.0]`
- `cov` (shape `(3, 3)`):
  ```
  [[10. , 18. ,  0.5],
   [18. , 33. ,  0.5],
   [ 0.5,  0.5,  0.5]]
  ```
- `np.allclose(cov, np.cov(X, rowvar=False, ddof=1))` → `True`
- `corr` (shape `(3, 3)`, rounded to 4 decimals):
  ```
  [[1.    , 0.9909, 0.2236],
   [0.9909, 1.    , 0.1231],
   [0.2236, 0.1231, 1.    ]]
  ```

**Constraints:**
- No Python loops.
- Derive `corr` directly from `cov` and `np.sqrt(np.diag(cov))` via outer product broadcasting (not calling `np.corrcoef`).

<details><summary>Hint</summary>
`std = np.sqrt(np.diag(cov))`, then `corr = cov / np.outer(std, std)` (guarding zeros if any feature were constant).
</details>

---

### Problem 6 (Medium) — Tensor Contractions with `np.einsum`

Express four common ML/DL contractions using **`np.einsum`** only:
1. Batched matrix multiply: `A (2, 2, 3)` and `B (2, 3, 2)` → `(2, 2, 2)`.
2. Matrix trace of `M (3, 3)` → scalar.
3. Per-sample bilinear score $x_b^\top W y_b$ for `X (3, 2)`, `W (2, 2)`, `Y (3, 2)` → `(3,)`.
4. Pairwise row dot products between `X (3, 2)` and `Y (3, 2)` → `(3,)`.

**Input:**
```python
import numpy as np

A = np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], dtype=np.int64)
B = np.array([[[1, 0], [0, 1], [1, 1]], [[2, 1], [1, 0], [0, 2]]], dtype=np.int64)
M = np.array([[2, 1, 0], [3, 5, 4], [7, 8, 9]], dtype=np.int64)
X = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int64)
W = np.array([[2, 3], [4, 5]], dtype=np.int64)
Y = np.array([[1, 2], [3, 4], [2, 1]], dtype=np.int64)
```

**Expected Output:**
1. `bmm`:
   ```
   [[[ 4,  5], [10, 11]],
    [[22, 25], [31, 34]]]
   ```
2. `trace`: `16`
3. `bilinear`: `[8, 32, 20]`
4. `row_dots`: `[1, 4, 3]`

**Constraints:**
- Use `np.einsum` for all four contractions (no `@`, `np.trace`, or loops).

<details><summary>Hint</summary>
Subscripts: (1) `'bik,bkj->bij'`, (2) `'ii->'`, (3) `'bi,ij,bj->b'`, (4) `'bi,bi->b'`.
</details>

---

### Problem 7 (Medium) — OLS & Ridge Regression Normal Equation

Fit linear parameters `w = [intercept, slope]` for design matrix `X (5, 2)` (column 0 is `1.0`) and target `y (5,)`:
- **(a) OLS** via `np.linalg.lstsq(X, y, rcond=None)` and compute residual RMSE.
- **(b) Ridge** ($\lambda = 0.5$) solving $(X^\top X + \lambda I) w = X^\top y$ via **`np.linalg.solve`** (NOT `np.linalg.inv`!).

**Input:**
```python
import numpy as np

X = np.array([
    [1.0, 0.0],
    [1.0, 1.0],
    [1.0, 2.0],
    [1.0, 3.0],
    [1.0, 4.0],
], dtype=np.float64)
y = np.array([1.1, 2.9, 5.2, 6.8, 9.0], dtype=np.float64)
lam = 0.5
```

**Expected Output:**
- `X.T @ X`: `[[5.0, 10.0], [10.0, 30.0]]`, `X.T @ y`: `[25.0, 69.7]`
- `w_ols` (rounded to 4 decimals): `[1.06, 1.97]`
- `rmse_ols` (rounded to 4 decimals): `0.1349`
- `w_ridge` (rounded to 4 decimals): `[0.9668, 1.9683]`

**Constraints:**
- Do NOT call `np.linalg.inv`. Use `np.linalg.solve` for Ridge and `np.linalg.lstsq(..., rcond=None)` for OLS.
- No Python loops.

<details><summary>Hint</summary>
Form `A = X.T @ X + lam * np.eye(X.shape[1])` and `b = X.T @ y`, then call `np.linalg.solve(A, b)`.
</details>

---

### Problem 8 (Advanced) — PCA via Truncated SVD (`full_matrices=False`)

Perform Principal Component Analysis on `X (5, 3)` by centering columns and calling `np.linalg.svd(X_c, full_matrices=False)`. Compute singular values, explained variance (`s**2 / (n - 1)`), explained variance ratio, cumulative variance of the top `k=2` components, project `X_c` onto the top `k=2` components, reconstruct back, and verify the Frobenius reconstruction error equals `s[2]`.

**Input:**
```python
import numpy as np

X = np.array([
    [2.0, 4.0, 1.0],
    [4.0, 8.0, 0.0],
    [6.0, 10.0, 2.0],
    [8.0, 14.0, 1.0],
    [10.0, 19.0, 1.0],
], dtype=np.float64)
k = 2
```

**Expected Output:**
- Singular values `s` (rounded to 4 decimals): `[13.0952, 1.5215, 0.4489]`
- `explained_var` (rounded to 4 decimals): `[42.8709, 0.5787, 0.0504]`
- `explained_var_ratio` (rounded to 4 decimals): `[0.9855, 0.0133, 0.0012]`
- Top-2 cumulative variance ratio: `0.9988` (99.88%!)
- `Z.shape == (5, 2)` (projected scores)
- Frobenius reconstruction error `||X_c - X_recon||_F` (rounded to 4 decimals): `0.4489` (matches `s[2]`!)

**Constraints:**
- Use `np.linalg.svd(X_c, full_matrices=False)` (never form the covariance matrix for PCA!).
- No Python loops.

<details><summary>Hint</summary>
Projection is `Z = X_c @ Vt[:k].T` (equivalently `U[:, :k] * s[:k]`); reconstruction is `X_recon = Z @ Vt[:k]`. By Eckart–Young, `||X_c - X_recon||_F == np.sqrt(np.sum(s[k:]**2))`.
</details>

---

### Problem 9 (Advanced) — Low-Rank Matrix Approximation & Condition Number

An ill-conditioned `(4, 4)` matrix `A` models a near-singular feature Jacobian. Compute its singular values, 2-norm condition number $\kappa_2(A) = \sigma_{\max} / \sigma_{\min}$, and its optimal rank-2 approximation $A_2 = U_{:,:2} \operatorname{diag}(\sigma_{:2}) V_{:2,:}^\top$. Verify the Eckart–Young theorem: $\|A - A_2\|_F = \sqrt{\sigma_3^2 + \sigma_4^2}$.

**Input:**
```python
import numpy as np

A = np.array([
    [10.0, 0.0, 2.0, 0.0],
    [0.0, 5.0, 0.0, 0.0],
    [2.0, 0.0, 0.5, 0.0],
    [0.0, 0.0, 0.0, 0.01],
], dtype=np.float64)
rank = 2
```

**Expected Output:**
- Singular values `s` (rounded to 4 decimals): `[10.4039, 5.0, 0.0961, 0.01]`
- Condition number `cond` (rounded to 4 decimals): `1040.3882` (matches `np.linalg.cond(A)`)
- Frobenius error `||A - A_2||_F` (rounded to 4 decimals): `0.0966`
- Tail formula `sqrt(s[2]**2 + s[3]**2)` (rounded to 4 decimals): `0.0966` (exact match!)

**Constraints:**
- Form `A_2` via broadcasting `(U[:, :rank] * s[:rank]) @ Vt[:rank, :]` (do NOT allocate `np.diag(s[:rank])`).
- No Python loops.

<details><summary>Hint</summary>
Multiplying `U[:, :r] * s[:r]` scales each column of `U[:, :r]` by the corresponding singular value via trailing broadcasting before multiplying by `Vt[:r, :]`.
</details>

---

### Problem 10 (Advanced) — Batch Squared Mahalanobis Distance via `np.linalg.solve`

For Gaussian anomaly detection, compute the squared Mahalanobis distance
$$d_M^2(x) = (x - \mu)^\top \Sigma^{-1} (x - \mu)$$
for all `N=4` samples simultaneously without inverting `cov` and without Python loops.

**Input:**
```python
import numpy as np

X = np.array([
    [0.0, 0.0],
    [2.0, 0.0],
    [0.0, 2.0],
    [2.0, 2.0],
], dtype=np.float64)
mu = np.array([1.0, 1.0], dtype=np.float64)
cov = np.array([
    [2.0, 1.0],
    [1.0, 2.0],
], dtype=np.float64)
```

**Expected Output:**
- `maha2` (shape `(4,)`, rounded to 4 decimals): `[0.6667, 2.0, 2.0, 0.6667]`
- Notice `[0, 0]` and `[2, 2]` are **closer** in Mahalanobis distance (`0.6667`) than `[2, 0]` and `[0, 2]` (`2.0`) because `cov` has positive correlation `+1.0` along the diagonal!

**Constraints:**
- Do NOT call `np.linalg.inv`.
- Solve `cov @ z = diff.T` once for the entire batch using `np.linalg.solve`, then contract with `np.einsum` (or `(diff.T * z).sum(axis=0)`).
- No Python loops.

<details><summary>Hint</summary>
Let `diff = X - mu` (`(N, D)`). Call `z = np.linalg.solve(cov, diff.T)` (`(D, N)`), then `maha2 = np.einsum('ij,ji->i', diff, z)`.
</details>

---

[← Previous: Day 08](./day_08.md) | [Check Solutions](./solutions/day_09_solutions.md) | [Next: Day 10 →](./day_10.md)
