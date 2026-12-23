# Linear Algebra in NumPy

NumPy's linear algebra module (`np.linalg`) delegates directly to BLAS/LAPACK routines in C/Fortran. Whether you are implementing attention scores, PCA, ridge regression, cosine similarity search, or geometric transforms in computer vision, choosing the right matrix product (`@` vs `dot` vs `einsum`) and numerically stable solver (`solve` over `inv`, `eigh` over `eig`, `svd` over forming $X^TX$) directly determines correctness, precision, and speed.

> **NumPy 2.x Compatibility Note**
> **`np.mat` / `np.matrix` is discouraged and `np.asmatrix` / legacy matrix-class workflows are deprecated/removed**—always use standard 2D `ndarray` with the `@` operator (`np.matmul`). Also, **`np.linalg.vecdot`** and **`np.linalg.matrix_transpose`** (`.mT`) were standardized in NumPy 2.0 to align with the Python Array API.

---

## Important Syntax

| Syntax | Operation | Shape Rule (Inputs → Output) |
|---|---|---|
| `A @ B` / `np.matmul(A, B)` | Batched matrix multiply (preferred) | `(..., m, k) @ (..., k, n) → (..., m, n)` |
| `np.dot(a, b)` | 1D inner / 2D matmul / N-D sum-product | Differs from `@` for `ndim >= 3`! |
| `np.vdot(a, b)` | Flattened inner product (conjugates first arg) | Any same-size arrays → scalar |
| `np.inner(a, b)` | Sum-product over **last** axes | `(..., k), (..., k) → (..., ...)` |
| `np.outer(a, b)` | Outer product of flattened 1D vectors | `(m,), (n,) → (m, n)` |
| `np.einsum(subscripts, *ops)` | Arbitrary tensor contraction / trace / transpose | Explicit index notation (e.g., `'bij,bjk->bik'`) |
| `np.linalg.norm(x, ord=None, axis=None)` | Vector/matrix norm (default: L2 / Frobenius) | Reduces `axis` (use `keepdims=True` to normalize) |
| `np.linalg.solve(A, b)` | Solve $Ax = b$ via LU factorization | `(n, n), (n,) → (n,)` |
| `np.linalg.lstsq(A, b, rcond=None)` | Least-squares solve for over/under-determined $Ax \approx b$ | Returns `(x, residuals, rank, s)` |
| `np.linalg.inv(A)` / `np.linalg.pinv(A)` | Matrix inverse / Moore-Penrose pseudoinverse | `(n, n)` / `(m, n) → (n, m)` |
| `np.linalg.det(A)` / `np.linalg.slogdet(A)` | Determinant / sign & log|det| (overflow-safe) | `(..., n, n) → (...)` |
| `np.linalg.eig(A)` / `np.linalg.eigh(A)` | General / symmetric-Hermitian eigendecomposition | `eigh`: real eigenvalues, sorted ascending |
| `np.linalg.svd(A, full_matrices=False)` | Singular value decomposition $U \Sigma V^T$ | Compact `full_matrices=False` saves huge RAM |
| `np.linalg.qr(A)` | QR factorization $A = QR$ | Orthonormal `Q`, upper-triangular `R` |
| `np.linalg.matrix_rank(A)` | Numerical rank via SVD singular values | `(..., m, n) → (...)` |

---

## Commonly Used Methods & Functions

| Function | When It Shines | Key Gotcha |
|---|---|---|
| `@` / `np.matmul` | Standard matmul & batched `(B, H, T, d) @ (B, H, d, T)` | Cannot multiply by scalar (use `*` for scalars). |
| `np.dot` | 1D dot product, 2D matmul | For 3D+ tensors, `dot` computes Cartesian product over non-contracted axes instead of batching! |
| `np.einsum` | Multi-head attention, pairwise bilinears, batch trace | Pass `optimize=True` for 3+ operands so contraction order is optimal. |
| `np.linalg.solve` | Exact linear systems $Ax = b$ | **Always** prefer over `inv(A) @ b` (2–3x faster, much lower rounding error). |
| `np.linalg.pinv` | Rank-deficient / rectangular least-squares inverse | Uses SVD internally; respects tolerance `rcond`. |
| `np.linalg.slogdet` | Gaussian log-likelihoods, normalizing flows | Raw `det(A)` underflows to `0.0` or overflows to `inf` for `n > 100`. |
| `np.linalg.eigh` | Covariance, Gram, graph Laplacian matrices | Exploits symmetry: faster, guaranteed real eigenvalues, orthonormal eigenvectors, sorted ascending. |
| `np.linalg.svd(A, full_matrices=False)` | PCA, low-rank approx, pseudoinverse, embeddings | Returns `U, s, Vt` (**note `Vt` is already transposed** $V^T$!). |
| `np.linalg.norm` | L2 normalization, gradient clipping | Pass `ord=2` for spectral norm of a 2D matrix (default `None` gives Frobenius norm). |

---

## Syntax Examples with Expected Outputs

### 1. `@` vs `dot`, `vdot`, `inner`, `outer`, and `einsum`

```python
import numpy as np

u = np.array([1.0, 2.0, 3.0])
v = np.array([4.0, 5.0, 6.0])

print("u @ v:", u @ v, "| vdot:", np.vdot(u, v), "| inner:", np.inner(u, v))
print("outer:\n", np.outer(u, v))

# Crucial difference for 3D batched tensors:
A = np.ones((2, 3, 4))
B = np.ones((2, 4, 5))
print("(A @ B).shape:", (A @ B).shape)               # batched matmul: (2, 3, 5)
print("np.dot(A, B).shape:", np.dot(A, B).shape)     # outer batch:    (2, 3, 2, 5)

# einsum classics
M = np.array([[1, 2], [3, 4]])
print("trace via einsum:", np.einsum("ii->", M))
print("batched matmul einsum shape:", np.einsum("bij,bjk->bik", A, B).shape)
print("diagonal via einsum:", np.einsum("ii->i", M))
```

**Expected Output:**
```text
u @ v: 32.0 | vdot: 32.0 | inner: 32.0
outer:
 [[ 4.  5.  6.]
  [ 8. 10. 12.]
  [12. 15. 18.]]
(A @ B).shape: (2, 3, 5)
np.dot(A, B).shape: (2, 3, 2, 5)
trace via einsum: 5
batched matmul einsum shape: (2, 3, 5)
diagonal via einsum: [1 4]
```

### 2. Norms, `solve`, `det`, `inv`, `pinv`, `matrix_rank`

```python
import numpy as np

A = np.array([[3.0, 1.0],
              [1.0, 2.0]])
b = np.array([9.0, 8.0])

x = np.linalg.solve(A, b)
print("solve x:", x)
print("verify A @ x == b:", np.allclose(A @ x, b))
print("det(A):", round(float(np.linalg.det(A)), 4))
print("inv(A):\n", np.round(np.linalg.inv(A), 4))
print("matrix_rank(A):", np.linalg.matrix_rank(A))

# Singular (rank-1) matrix: inv fails, pinv & rank work!
S = np.array([[1.0, 2.0], [2.0, 4.0]])
print("rank(S):", np.linalg.matrix_rank(S))
print("pinv(S) @ S @ pinv(S) == pinv(S):", np.allclose(np.linalg.pinv(S) @ S @ np.linalg.pinv(S), np.linalg.pinv(S)))
print("L2 norm of [3, 4]:", np.linalg.norm([3.0, 4.0]))
```

**Expected Output:**
```text
solve x: [2. 3.]
verify A @ x == b: True
det(A): 5.0
inv(A):
 [[ 0.4 -0.2]
  [-0.2  0.6]]
matrix_rank(A): 2
rank(S): 1
pinv(S) @ S @ pinv(S) == pinv(S): True
L2 norm of [3, 4]: 5.0
```

### 3. Decompositions: `eigh`, `svd`, and `qr`

```python
import numpy as np

# Symmetric positive-definite matrix -> always use eigh!
C = np.array([[2.0, 1.0],
              [1.0, 2.0]])
eigvals, eigvecs = np.linalg.eigh(C)
print("eigh eigenvalues (sorted asc):", np.round(eigvals, 4))
print("eigvecs orthonormal:", np.allclose(eigvecs.T @ eigvecs, np.eye(2)))

# Reduced SVD: A = U @ diag(s) @ Vt
M = np.array([[3.0, 0.0],
              [0.0, 4.0],
              [0.0, 0.0]])
U, s, Vt = np.linalg.svd(M, full_matrices=False)
print("SVD shapes:", U.shape, s.shape, Vt.shape)
print("singular values:", np.round(s, 4))
print("SVD reconstruction exact:", np.allclose(U @ np.diag(s) @ Vt, M))

# QR factorization
Q, R = np.linalg.qr(M)
print("QR shapes:", Q.shape, R.shape)
print("Q orthonormal:", np.allclose(Q.T @ Q, np.eye(2)))
print("QR reconstruction exact:", np.allclose(Q @ R, M))
```

**Expected Output:**
```text
eigh eigenvalues (sorted asc): [1. 3.]
eigvecs orthonormal: True
SVD shapes: (3, 2) (2,) (2, 2)
singular values: [4. 3.]
SVD reconstruction exact: True
QR shapes: (3, 2) (2, 2)
Q orthonormal: True
QR reconstruction exact: True
```

---

## Practical Real-World Examples

### 1. Batched Cosine Similarity Matrix (Embedding Retrieval)

```python
import numpy as np

def cosine_similarity_matrix(A: np.ndarray, B: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    A_norm = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), eps)
    B_norm = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), eps)
    return A_norm @ B_norm.T

queries = np.array([[1.0, 0.0],
                    [1.0, 1.0]])
docs = np.array([[1.0, 0.0],
                 [0.0, 1.0],
                 [-1.0, 0.0]])

sim = cosine_similarity_matrix(queries, docs)
print("cosine similarity:\n", np.round(sim, 4))
```

**Expected Output:**
```text
cosine similarity:
 [[ 1.      0.     -1.    ]
  [ 0.7071  0.7071 -0.7071]]
```

### 2. PCA via SVD (Numerically Superior to Covariance Eigendecomposition)

```python
import numpy as np

# Data matrix (N=4 samples, D=3 features)
X = np.array([[1.0, 2.0, 3.0],
              [2.0, 4.0, 6.0],
              [3.0, 6.0, 9.0],
              [4.0, 8.0, 12.0]])

# Step 1: Center columns
X_centered = X - X.mean(axis=0, keepdims=True)

# Step 2: Economy SVD -> avoids squaring condition number via X.T @ X
U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)

# Step 3: Project onto top k=1 principal components
k = 1
Z = U[:, :k] * s[:k]           # equivalently: X_centered @ Vt[:k].T
explained_var_ratio = (s ** 2) / np.sum(s ** 2)

print("explained_var_ratio:", np.round(explained_var_ratio, 4))
print("projected shape:", Z.shape)
print("projected coords:", np.round(Z.ravel(), 4))
```

**Expected Output:**
```text
explained_var_ratio: [1. 0. 0.]
projected shape: (4, 1)
projected coords: [ 5.6125  1.8708 -1.8708 -5.6125]
```
*(Exact sign of singular vectors can flip globally `±1`, which leaves subspace & variance ratio identical. Note `s[0] = sqrt(5 * 14) = sqrt(70) ≈ 8.3666` and `1.5 * sqrt(14) ≈ 5.6125`.)*

### 3. OLS Linear Regression Normal Equation (Ridge-Ready)

```python
import numpy as np

# y = 2 * x + 1 exactly
x = np.array([1.0, 2.0, 3.0, 4.0])
y = np.array([3.0, 5.0, 7.0, 9.0])

# Design matrix with intercept column [x, 1]
X = np.column_stack([x, np.ones_like(x)])

# Better than inv(X.T @ X) @ X.T @ y: use solve (or lstsq for ill-conditioned X)
w_solve = np.linalg.solve(X.T @ X, X.T @ y)
w_lstsq, *_ = np.linalg.lstsq(X, y, rcond=None)

# Ridge variant: add lambda * I (do not penalize bias term in production!)
lam = 0.0
reg = lam * np.eye(X.shape[1])
w_ridge = np.linalg.solve(X.T @ X + reg, X.T @ y)

print("w_solve [slope, intercept]:", np.round(w_solve, 4))
print("w_lstsq [slope, intercept]:", np.round(w_lstsq, 4))
print("w_ridge [slope, intercept]:", np.round(w_ridge, 4))
```

**Expected Output:**
```text
w_solve [slope, intercept]: [2. 1.]
w_lstsq [slope, intercept]: [2. 1.]
w_ridge [slope, intercept]: [2. 1.]
```

---

## Common Mistakes & Solutions

### 1. Computing `inv(A) @ b` instead of `solve(A, b)`
```python
# ❌ Slower and numerically inferior (especially when cond(A) is large)
# x = np.linalg.inv(A) @ b

# ✅ Use LU solve directly (or lstsq if rectangular/singular)
x = np.linalg.solve(A, b)
```

### 2. Using `np.dot` on 3D/4D batched tensors
```python
# ❌ Produces (B, m, B, n) instead of batched (B, m, n)!
# out = np.dot(A_3d, B_3d)

# ✅ Use @ (np.matmul) or einsum
out = A_3d @ B_3d
```

### 3. Using `A * B` (Hadamard element-wise product) instead of `A @ B`
```python
# ❌ Element-wise multiply! Does NOT perform matrix multiplication!
# C = A * B

# ✅ Always use @ for matrix multiply
C = A @ B
```

### 4. Using `np.linalg.eig` on a symmetric covariance matrix
```python
# ❌ May return complex numbers with tiny 1e-17j noise and unsorted eigenvalues!
# vals, vecs = np.linalg.eig(cov)

# ✅ Use eigh for symmetric/Hermitian matrices
vals, vecs = np.linalg.eigh(cov)
```

---

## When to Use Each Method

| Need | Best Choice | Avoid |
|---|---|---|
| 2D or batched N-D matmul | `A @ B` / `np.matmul` | `np.dot` on 3D+, `A * B` |
| Complex tensor contractions (attention, bilinear) | `np.einsum(..., optimize=True)` | Manual reshape/transpose chains |
| Solve square full-rank $Ax = b$ | `np.linalg.solve(A, b)` | `np.linalg.inv(A) @ b` |
| Over/under-determined or singular $Ax \approx b$ | `np.linalg.lstsq(A, b, rcond=None)` | `solve(X.T @ X, X.T @ y)` when ill-conditioned |
| Eigenvalues of covariance / Gram matrix | `np.linalg.eigh(C)` | `np.linalg.eig(C)` |
| PCA / low-rank approximation | `np.linalg.svd(X_c, full_matrices=False)` | Full `svd` or `eig(X.T @ X)` |
| Log-determinant of large matrix | `np.linalg.slogdet(A)` | `np.log(np.linalg.det(A))` |
| Vector L2 normalization | `v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)` | Dividing by `0` norm |

---

## Practice Exercises

1. **(Easy)** Verify whether `M = np.array([[2, 1], [4, 2]])` is invertible using `np.linalg.det` and `np.linalg.matrix_rank`, and compute its pseudoinverse `np.linalg.pinv(M)`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   M = np.array([[2.0, 1.0], [4.0, 2.0]])
   print("det:", np.linalg.det(M), "rank:", np.linalg.matrix_rank(M))
   print("pinv:\n", np.linalg.pinv(M))
   ```
   </details>

2. **(Easy)** Compute the batch trace of `B` with shape `(4, 3, 3)` using a single `np.einsum` call.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   B = np.broadcast_to(np.eye(3), (4, 3, 3))
   traces = np.einsum("bii->b", B)
   print(traces)  # [3. 3. 3. 3.]
   ```
   </details>

3. **(Medium)** Implement scaled dot-product attention $\text{softmax}(QK^T / \sqrt{d_k})V$ for batched `Q, K, V` of shape `(B, H, T, d_k)` using `@`, `np.swapaxes`, and numerically stable softmax.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   def sdpa(Q, K, V):
       d_k = Q.shape[-1]
       scores = (Q @ np.swapaxes(K, -1, -2)) / np.sqrt(d_k)
       scores = scores - scores.max(axis=-1, keepdims=True)
       weights = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
       return weights @ V

   rng = np.random.default_rng(0)
   Q, K, V = (rng.normal(size=(2, 4, 6, 8)) for _ in range(3))
   print("out shape:", sdpa(Q, K, V).shape)  # (2, 4, 6, 8)
   ```
   </details>

4. **(Medium)** Reconstruct a rank-2 approximation of a `5 x 4` matrix using `np.linalg.svd(..., full_matrices=False)` and compute the Frobenius reconstruction error via `np.linalg.norm`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   A = np.random.default_rng(42).normal(size=(5, 4))
   U, s, Vt = np.linalg.svd(A, full_matrices=False)
   k = 2
   A_k = (U[:, :k] * s[:k]) @ Vt[:k, :]
   err = np.linalg.norm(A - A_k, ord="fro")
   print("Frobenius error:", round(float(err), 4), "| equals sqrt(sum(s[2:]^2)):",
         np.isclose(err, np.sqrt(np.sum(s[k:] ** 2))))
   ```
   </details>

5. **(Medium)** Compute the Euclidean distance matrix between `X` `(N, D)` and `Y` `(M, D)` using the matrix-multiply expansion $\|x-y\|^2 = \|x\|^2 + \|y\|^2 - 2 x \cdot y$ and verify it matches the broadcasting solution.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   rng = np.random.default_rng(1)
   X, Y = rng.normal(size=(5, 4)), rng.normal(size=(7, 4))
   sq = (np.sum(X**2, axis=1, keepdims=True)
         + np.sum(Y**2, axis=1, keepdims=True).T
         - 2.0 * (X @ Y.T))
   d_fast = np.sqrt(np.clip(sq, 0.0, None))
   d_ref = np.linalg.norm(X[:, None, :] - Y[None, :, :], axis=-1)
   print("matches:", np.allclose(d_fast, d_ref))
   ```
   </details>

6. **(Advanced)** Solve a ridge regression problem on a collinear `(10, 5)` design matrix with an unpenalized bias column (intercept in column `0`) using `np.linalg.solve`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   rng = np.random.default_rng(7)
   X_feat = rng.normal(size=(10, 4))
   X = np.column_stack([np.ones(10), X_feat])  # intercept at col 0
   y = 3.0 + X_feat @ np.array([1.0, -2.0, 0.5, 0.0]) + 0.05 * rng.normal(size=10)
   lam = 1e-2
   reg = lam * np.eye(X.shape[1])
   reg[0, 0] = 0.0  # do NOT regularize intercept
   w = np.linalg.solve(X.T @ X + reg, X.T @ y)
   print("weights [bias, w1..w4]:", np.round(w, 3))
   ```
   </details>

---

## Quick Revision Summary

- Always use `@` (`np.matmul`) for matrix products—`np.dot` breaks on 3D+ batches and `*` is element-wise.
- Prefer `np.linalg.solve` / `np.linalg.lstsq` over `np.linalg.inv(A) @ b`.
- Use `eigh` for symmetric matrices (covariance/Laplacian) and `svd(..., full_matrices=False)` for PCA/low-rank approx.
- Use `slogdet` instead of `det` for high-dimensional matrices to prevent underflow/overflow.
- `np.einsum` is the cleanest tool for traces, batch products, bilinear forms, and attention contractions.

## Related Notes

- [Broadcasting](./broadcasting.md)
- [Reshaping and Dimensions](./reshaping_and_dimensions.md)
- [Aggregation and Statistics](./aggregation_and_statistics.md)
- [NumPy Cheatsheet](./numpy_cheatsheet.md)
- [PyTorch Tensors](../05_Deep_Learning/pytorch_tensors.md)
- [NumPy Exercises](../09_Practice/numpy_exercises.md)
- [NumPy One-Page Cheatsheet](../10_Quick_Revision/numpy_one_page_cheatsheet.md)
