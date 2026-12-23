# NumPy 2.x One-Page Cheatsheet

> **5-minute interview & mid-project quick reference.** Targets **NumPy 2.x** (`import numpy as np`).
> Deep dives: [02_NumPy](../02_NumPy/) · [03_Pandas](../03_Pandas/) · [05_Deep_Learning](../05_Deep_Learning/) · [Common Mistakes](common_python_mistakes.md)

---

## 1. Array Creation

| Call | Output |
| :--- | :--- |
| `np.array([1, 2, 3], dtype=np.float32)` | 1D array from Python sequence |
| `np.asarray(x, dtype=np.float64)` | Zero-copy view if already compatible ndarray |
| `np.zeros((2, 3))` / `np.ones((2, 3))` / `np.full((2, 3), -1)` | Constant-filled arrays |
| `np.zeros_like(a)` / `np.empty_like(a)` | Match shape & dtype (`empty` is uninitialized!) |
| `np.arange(0, 10, 2)` | `[0, 2, 4, 6, 8]` (step-based; avoid for floats) |
| `np.linspace(0, 1, 5)` | `[0., 0.25, 0.5, 0.75, 1.]` (count-based, stop **inclusive**) |
| `np.eye(3)` / `np.diag([1, 2, 3])` | Identity / diagonal matrix |
| `np.meshgrid(xs, ys, indexing="ij")` | 2D coordinate grids (use `"ij"` for matrix indexing) |
| `np.triu(m, k=1)` / `np.tril(m)` | Upper / lower triangle (causal masks!) |

---

## 2. Attributes & Dtypes

```python
a.shape     # tuple of dims, e.g. (3, 4)     a.ndim      # number of axes (2)
a.size      # total elements (12)            a.dtype     # e.g. dtype('float32')
a.itemsize  # bytes per element (4)          a.nbytes    # total bytes (size * itemsize)
a.T         # transposed view (for >2D use np.moveaxis or a.transpose(0, 2, 1))
a.flags["C_CONTIGUOUS"]                      # memory layout check
b = a.astype(np.float32, copy=False)         # cast dtype
np.shares_memory(a, b)                       # True if view, False if copy
```

Common dtypes: `bool`, `int8/16/32/64`, `uint8`, `float16/32/64`, `complex64/128`, `np.dtypes.StringDType` *(2.x variable-length UTF-8)*.

---

## 3. Indexing, Masking, `where` & `isin`

```python
a = np.arange(12).reshape(3, 4)
a[1, 2]           # scalar at row 1, col 2 (prefer over a[1][2])
a[:, -1]          # last column -> shape (3,)  (view!)
a[0:2, 1:3]       # submatrix   -> shape (2, 2) (view! mutating edits `a`)
a[[0, 2], [1, 3]] # fancy index -> 1D array [a[0,1], a[2,3]] (COPY!)
a[np.ix_([0, 2], [1, 3])]  # submatrix via fancy indices -> shape (2, 2) (COPY!)

# Boolean masking (ALWAYS a copy; use &, |, ~ with parentheses!)
mask = (a > 3) & (a % 2 == 0)
a[mask]           # 1D array of matching elements
a[mask] = -1      # in-place conditional assignment

np.where(a > 5, a, 0)         # elementwise ternary -> same shape
np.where(a > 5)               # tuple of index arrays (rows, cols)
np.argwhere(a > 5)            # (N, ndim) coordinate array
np.isin(a, [2, 5, 9])         # boolean mask (replaces removed np.in1d)
np.clip(a, 0, 10)             # clamp values to [0, 10]
np.nonzero(a)                 # indices of non-zero elements
```

> **View vs Copy:** basic slices (`a[1:3, :]`) = **view** (shares memory). Fancy indexing (`a[[0,2]]`) & boolean masks (`a[a>0]`) = **copy**. Use `.copy()` explicitly to decouple.

---

## 4. Reshaping, Combining & Layout

```python
a.reshape(2, -1)              # -1 infers dim (view if contiguous; else copy)
np.reshape(a, shape=(4, 3))   # NumPy 2.x keyword is `shape=` (not `newshape=`)
a.ravel()                     # 1D VIEW when possible (fast!)
a.flatten()                   # 1D COPY always (safe to mutate)
x[:, None]  # or np.expand_dims(x, axis=1)  -> (N,) to (N, 1)
np.squeeze(y, axis=1)         # remove size-1 axis

# Joining arrays
np.concatenate([a, b], axis=0)   # join along EXISTING axis (2.x alias: np.concat)
np.stack([a, b], axis=0)         # join along NEW axis (e.g. (3,4)+(3,4) -> (2,3,4))
np.vstack([a, b])                # stack rows (axis=0; replaces np.row_stack)
np.hstack([a, b])                # stack cols (axis=1 for 2D, axis=0 for 1D)
np.split(a, 3, axis=0)           # equal splits (np.array_split for unequal)
np.tile(a, (2, 1))               # repeat whole array; np.repeat(a, 2, axis=0) repeats elements
```

---

## 5. Broadcasting (The 3 Rules)

Align shapes from the **right** (prepend `1`s to the shorter shape). Two dims are compatible iff:
1. They are **equal**, OR
2. One of them is **`1`** (stretched virtually — **no data copy**).
3. Otherwise → `ValueError: operands could not be broadcast together`.

| Shape A | Shape B | Result | Valid? |
| :--- | :--- | :--- | :---: |
| `(3, 4)` | `(4,)` → `(1, 4)` | `(3, 4)` | ✅ |
| `(3, 4)` | `(3, 1)` | `(3, 4)` | ✅ |
| `(3, 4)` | `(3,)` → `(1, 3)` | Error | ❌ use `b[:, None]` |
| `(B, 1, D)` | `(1, S, D)` | `(B, S, D)` | ✅ |

---

## 6. `axis=0` vs `axis=1` & Reductions

> **Mental model:** `axis=k` is the axis that **collapses** (disappears from `.shape`).

```python
m = np.array([[1, 2, 3],
              [4, 5, 6]])       # shape (2, 3)
m.sum(axis=0)                   # [5, 7, 9]   -> shape (3,)    (down rows / per column)
m.sum(axis=1)                   # [6, 15]     -> shape (2,)    (across cols / per row)
m.sum(axis=1, keepdims=True)    # [[6], [15]] -> shape (2, 1)  (broadcast-ready!)
```

- **Aggregations:** `sum`, `prod`, `mean`, `std(ddof=0|1)`, `var`, `min`, `max`, `median`, `percentile`, `quantile`, `ptp(a)` *(function only in 2.x)*.
- **Arg / Logic:** `argmin`, `argmax`, `argsort`, `all`, `any`, `cumsum`, `cumprod`, `diff`.
- **NaN-safe:** `np.nansum`, `np.nanmean`, `np.nanstd`, `np.nanmin`, `np.nanmax`, `np.isnan`, `np.isfinite`, `np.nan_to_num`.
- **Unique (2.x):** `np.unique(a, return_counts=True)` or `np.unique_counts(a)` / `np.unique_values(a)`.

---

## 7. Linear Algebra & `einsum`

```python
A @ B                         # matrix multiply (2D) / batched matmul (ND); same as np.matmul
np.dot(u, v)                  # inner product for 1D
np.linalg.norm(v, ord=2)      # L2 norm (axis=-1, keepdims=True for row norms)
np.linalg.inv(A)              # avoid for solving systems — use solve!
x = np.linalg.solve(A, b)     # solve Ax = b (faster & more stable than inv(A) @ b)
np.linalg.lstsq(A, b, rcond=None)
vals, vecs = np.linalg.eigh(S) # symmetric/Hermitian eigendecomposition
U, S, Vt = np.linalg.svd(A, full_matrices=False)
np.linalg.det(A), np.trace(A), np.linalg.matrix_rank(A)
np.linalg.vecdot(u, v)        # 2.x batched dot product along last axis

# einsum cheat-patterns
np.einsum("i,i->", u, v)          # dot product
np.einsum("i,j->ij", u, v)        # outer product
np.einsum("ij,jk->ik", A, B)      # matmul
np.einsum("bij,bjk->bik", X, Y)   # batched matmul
np.einsum("ij->ji", A)            # transpose
np.einsum("ii->i", A)             # diagonal
np.einsum("ii->", A)              # trace
np.einsum("bhid,bhjd->bhij", Q, K)# attention scores
```

---

## 8. Random Numbers (`default_rng`)

```python
rng = np.random.default_rng(seed=42)       # modern API (prefer over legacy np.random.seed)
rng.random((2, 3))                         # Uniform [0, 1)
rng.uniform(-1, 1, size=5)                 # Uniform [low, high)
rng.normal(loc=0.0, scale=1.0, size=(3, 4))# Gaussian (or rng.standard_normal)
rng.integers(0, 10, size=5)                # [0, 10) (replaces randint)
rng.choice(items, size=3, replace=False, p=probs)
idx = rng.permutation(len(X))              # non-mutating shuffle of indices
rng.shuffle(a, axis=0)                     # in-place shuffle
```

---

## 9. Vectorization Recipes (Interview Gold)

```python
# 1. Z-score standardize columns
X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

# 2. Pairwise Euclidean distance matrix (N, D) x (M, D) -> (N, M)
dists = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)

# 3. Numerically stable softmax (per row)
z = logits - logits.max(axis=-1, keepdims=True)
probs = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)

# 4. Cosine similarity matrix (N, D) x (M, D) -> (N, M)
An = A / np.linalg.norm(A, axis=1, keepdims=True)
Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
cos_sim = An @ Bn.T

# 5. One-hot encode integer labels y in [0, K-1]
one_hot = np.eye(K, dtype=np.float32)[y]

# 6. Floating-point equality check (NEVER use == on floats)
np.allclose(a, b, rtol=1e-5, atol=1e-8)
```

---

## 10. NumPy 1.x → 2.x Breaking Changes

| Removed / Changed in 2.x | Use Instead |
| :--- | :--- |
| `np.float_`, `np.int_`, `np.complex_`, `np.unicode_`, `np.string_` | `np.float64`, `np.int64`, `np.complex128`, `np.str_`, `np.bytes_` |
| `np.NaN`, `np.Inf`, `np.PINF`, `np.NINF` | `np.nan`, `np.inf`, `-np.inf` |
| `np.product` / `np.cumproduct` / `np.row_stack` | `np.prod` / `np.cumprod` / `np.vstack` |
| `np.in1d` / `np.trapz` / `np.asfarray` | `np.isin` / `np.trapezoid` / `np.asarray(x, dtype=float)` |
| `a.ptp()` method | `np.ptp(a)` function |
| `np.array(x, copy=False)` raises if copy needed | `np.asarray(x)` |
| `np.reshape(a, newshape=(2, 3))` | `np.reshape(a, shape=(2, 3))` |
| **NEP 50 scalar promotion:** `np.float32(1) + 2.0` → **`float32`** (was `float64`) | Cast explicitly when higher precision is required |
| **Integer overflow:** `np.uint8(1) - np.uint8(2)` wraps silently (`255`) | Cast to signed/wider dtype (`np.int64`) before subtraction |
| `np.strings.*` | Modern vectorized string ops (e.g. `np.strings.upper`) |
