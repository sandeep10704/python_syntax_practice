# NumPy Cheatsheet (Dense Reference & ML/DL Recipes)

A fast, scannable reference for NumPy 2.x covering creation, indexing, broadcasting, reshaping, stats, linear algebra, RNG, breaking changes, and copy-paste ML/DL/CV tensor recipes.

---

## 1. NumPy 2.x Breaking Changes Checklist

| Removed / Changed in 2.x | Old (Avoid) | New / Replacement (Use) |
|---|---|---|
| Default integer dtype on 64-bit Windows | `int32` | **`np.int64`** (consistent on Windows/Linux/macOS) |
| Scalar promotion (NEP 50) | `f32 + 1.5 → float64` | **`f32 + 1.5 → float32`** (weak Python scalars) |
| Set membership on arrays | `np.in1d(a, b)` *(deprecated/removed)* | **`np.isin(a, b)`** (preserves N-D shape) |
| Row stacking | `np.row_stack([a, b])` *(removed 2.0)* | **`np.vstack([a, b])`** |
| Trapezoidal integration | `np.trapz(y, x)` *(deprecated/removed)* | **`np.trapezoid(y, x)`** |
| Copy semantics in `np.array` | `copy=False` silently copied | **`copy=False` raises `ValueError`** if copy needed (`copy=None` default) |
| Legacy aliases removed in 2.0 | `np.product`, `np.cumproduct`, `np.sometrue`, `np.alltrue`, `np.asfarray` | `np.prod`, `np.cumprod`, `np.any`, `np.all`, `np.asarray(..., dtype=float)` |
| Matrix class / RNG | `np.mat(...)`, `np.random.seed(...)` | `ndarray` + `@`, `np.random.default_rng(seed)` |
| String dtype alias | `np.string_`, `np.unicode_` | `np.bytes_`, `np.str_` |

---

## 2. Core Syntax Quick Tables

### Creation & Metadata

| Task | Idiom |
|---|---|
| Typed array | `np.array(x, dtype=np.float32)` |
| Zero-copy convert | `np.asarray(x, dtype=np.float32)` |
| Zeros / Ones / Constant | `np.zeros(shape, np.float32)` / `np.ones(...)` / `np.full(shape, val)` |
| Uninitialized buffer | `np.empty(shape, np.float32)` *(overwrite 100% before read!)* |
| Match shape/dtype | `np.zeros_like(a)` / `np.ones_like(a)` / `np.full_like(a, np.nan)` |
| Ranges & grids | `np.arange(0, 10, 2)` / `np.linspace(0, 1, 5)` / `np.logspace(-4, 0, 5)` |
| Identity / offset diag | `np.eye(N, M, k=0)` / `np.identity(N)` |
| From generator | `np.fromiter(gen, dtype=np.float32, count=N)` |
| Inspect metadata | `a.shape`, `a.ndim`, `a.size`, `a.dtype`, `a.itemsize`, `a.nbytes`, `a.strides` |

### Indexing & Slicing

| Task | Idiom | Copy? |
|---|---|---|
| Slice / negative / step | `a[1:4, ::2, ::-1]`, `a[..., -1]` | **View** |
| Boolean filter | `a[(a > 0) & (a < 1)]` | **Copy** |
| Paired fancy index | `a[rows, cols]` | **Copy** |
| Submatrix grid | `a[np.ix_(rows, cols)]` | **Copy** |
| Ternary select | `np.where(cond, x, y)` | **Copy** |
| Hit coordinates | `np.nonzero(cond)` / `np.argwhere(cond)` | Index / `(K, ndim)` |
| Membership mask | `np.isin(a, [1, 3, 5])` | **Copy** (`bool`) |
| Duplicate-index sum | `np.add.at(out, idx, vals)` | In-place |
| Aliasing check | `np.shares_memory(a, b)` | `bool` |

### Reshaping & Combining

| Task | Idiom | Copy? |
|---|---|---|
| Reshape (infer 1 axis) | `a.reshape(-1, D)` | View if contiguous |
| Flatten | `a.ravel()` (view if possible) vs `a.flatten()` (copy) | Depends / Copy |
| Permute axes | `a.transpose(0, 3, 1, 2)` / `np.moveaxis(a, -1, 1)` / `np.swapaxes(a, -1, -2)` | **View** |
| Add / drop size-1 axis | `a[:, None]` / `np.expand_dims(a, axis=0)` / `np.squeeze(a, axis=-1)` | **View** |
| Join existing axis | `np.concatenate([a, b], axis=0)` / `np.vstack` / `np.hstack` | **Copy** |
| Join new axis | `np.stack([a, b], axis=0)` | **Copy** |
| Split | `np.split(a, [70, 85], axis=0)` / `np.vsplit` / `np.hsplit` | List of Views |
| Force C-contiguous | `np.ascontiguousarray(a)` | View or Copy |

### Reductions, Stats & Ufuncs

| Task | Idiom | Gotcha |
|---|---|---|
| Sum / Mean (keep axis) | `a.mean(axis=1, keepdims=True)` | Needed for safe broadcasting |
| Global Avg Pool (NCHW) | `x.mean(axis=(2, 3))` | Collapses H and W |
| Sample vs pop std | `a.std(ddof=1)` vs `a.std(ddof=0)` | NumPy default is `0`; Pandas is `1` |
| NaN-safe stats | `np.nanmean(a)`, `np.nansum(a)`, `np.nanstd(a)` | Avoids `nan` propagation |
| Top-k indices | `np.argsort(-a)[:k]` or `np.argpartition(-a, k)[:k]` | `argpartition` is `O(N)` |
| Class counts | `np.bincount(y, minlength=C)` | Non-negative ints only |
| Row/feature cov & corr | `np.cov(X, rowvar=False)` / `np.corrcoef(X, rowvar=False)` | Pass `rowvar=False` for `(N, D)` |
| Integral (AUC) | `np.trapezoid(tpr, fpr)` | Replaces removed `np.trapz` |
| Float equality | `np.allclose(a, b, rtol=1e-5, atol=1e-8)` | Never use `==` |
| Clip / ReLU | `np.clip(p, 1e-7, 1 - 1e-7)` / `np.maximum(0, x)` | Not `np.max(0, x)` |

### Linear Algebra & RNG

| Task | Idiom |
|---|---|
| Batched matmul | `A @ B` *(never `np.dot` for 3D+)* |
| Tensor contraction | `np.einsum("bij,bjk->bik", A, B, optimize=True)` |
| Solve $Ax = b$ | `np.linalg.solve(A, b)` *(prefer over `inv(A) @ b`)* |
| Least squares | `np.linalg.lstsq(A, b, rcond=None)` |
| Symmetric eigen | `vals, vecs = np.linalg.eigh(C)` |
| Compact SVD | `U, s, Vt = np.linalg.svd(X_c, full_matrices=False)` |
| Log determinant | `sign, logdet = np.linalg.slogdet(A)` |
| Seeded RNG | `rng = np.random.default_rng(42)` |
| Multi-worker seeds | `np.random.SeedSequence(42).spawn(n_workers)` |
| Shared shuffle | `idx = rng.permutation(len(X)); X, y = X[idx], y[idx]` |

---

## 3. Copy-Paste ML / DL / CV Recipes

```python
import numpy as np

# 1) Image HWC uint8 -> NCHW float32 ImageNet-normalized
img_hwc = np.zeros((224, 224, 3), dtype=np.uint8)
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
chw = np.ascontiguousarray(img_hwc.transpose(2, 0, 1)).astype(np.float32) / 255.0
nchw = ((chw - mean) / std)[None, ...]                         # (1, 3, 224, 224)

# 2) Stable Softmax & Cross-Entropy from logits (N, C)
def softmax(z, axis=-1):
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)

def ce_loss(logits, y_true):
    z = logits - np.max(logits, axis=1, keepdims=True)
    log_p = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
    return -np.mean(log_p[np.arange(len(y_true)), y_true])

# 3) One-hot encoding & fast confusion matrix
one_hot = lambda y, C: np.eye(C, dtype=np.float32)[y]
conf_mat = lambda yt, yp, C: np.bincount(yt * C + yp, minlength=C * C).reshape(C, C)

# 4) Cosine similarity matrix (N, D) x (M, D) -> (N, M)
def cos_sim(A, B, eps=1e-8):
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), eps)
    B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), eps)
    return A @ B.T

# 5) Pairwise Euclidean distance (memory-safe for large N, M)
def pairwise_l2(A, B):
    sq = (np.sum(A**2, axis=1, keepdims=True)
          + np.sum(B**2, axis=1, keepdims=True).T
          - 2.0 * (A @ B.T))
    return np.sqrt(np.clip(sq, 0.0, None))

# 6) Scaled dot-product attention (B, H, T, d_k)
def attention(Q, K, V, causal_mask=None):
    scores = (Q @ np.swapaxes(K, -1, -2)) / np.sqrt(Q.shape[-1])
    if causal_mask is not None:
        scores = scores + causal_mask  # upper tri = -1e9
    return softmax(scores, axis=-1) @ V

# 7) PCA via SVD -> top-k projection
def pca_transform(X, k):
    Xc = X - X.mean(axis=0, keepdims=True)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :k] * s[:k], Vt[:k]

# 8) Reproducible train/val/test split + inverted dropout
rng = np.random.default_rng(42)
perm = rng.permutation(100)
tr, va, te = np.split(perm, [70, 85])
dropout = lambda x, p, r: (x * r.binomial(1, 1 - p, size=x.shape).astype(x.dtype)) / (1 - p)
```

---

## 4. Quick Decision Matrix

| Situation | Use | Don't Use |
|---|---|---|
| Need zero-copy flatten | `ravel()` | `flatten()` |
| Need `HWC → CHW` | `transpose(2, 0, 1)` / `moveaxis(-1, 0)` | `reshape(3, H, W)` |
| Need 3D+ batched matmul | `@` / `np.matmul` / `einsum` | `np.dot` |
| Solve $Ax = b$ | `np.linalg.solve` / `lstsq` | `np.linalg.inv(A) @ b` |
| Eigendecompose covariance | `np.linalg.eigh` | `np.linalg.eig` |
| Element-wise max (ReLU) | `np.maximum(0, x)` | `np.max(0, x)` |
| Accumulate duplicate indices | `np.add.at` / `np.bincount` | `out[idx] += v` |
| Compute loss on `(N,)` vs `(N, 1)` | Squeeze/assert identical shapes first | Blind subtraction (creates `(N, N)`!) |
| Safe `squeeze` on batched data | `np.squeeze(x, axis=-1)` | Bare `np.squeeze(x)` |
| Avoid RAM spikes in ufunc chains | `out=` parameter | `a = a + b + c + d` |

---

## Related Notes

- [Array Creation](./array_creation.md)
- [Indexing and Slicing](./indexing_and_slicing.md)
- [Array Operations](./array_operations.md)
- [Broadcasting](./broadcasting.md)
- [Reshaping and Dimensions](./reshaping_and_dimensions.md)
- [Aggregation and Statistics](./aggregation_and_statistics.md)
- [Linear Algebra](./linear_algebra.md)
- [Random Module](./random_module.md)
- [Pandas Overview](../03_Pandas/pandas_cheatsheet.md)
- [PyTorch Tensors](../05_Deep_Learning/pytorch_tensors.md)
- [NumPy Exercises](../09_Practice/numpy_exercises.md)
- [NumPy One-Page Cheatsheet](../10_Quick_Revision/numpy_one_page_cheatsheet.md)
