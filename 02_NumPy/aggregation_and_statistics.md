# Aggregation and Statistics in NumPy

Reductions collapse one or more axes of an array into summary statistics—the exact building blocks of loss functions, softmax probabilities, feature standardization, histograms, and evaluation metrics. The single rule to burn into memory: **`axis=k` specifies the axis that disappears (is collapsed)**, unless you pass `keepdims=True` to keep it as size `1`.

---

## Important Syntax

| Syntax | Axis Collapsed | Output Shape for Input `(B, H, W)` |
|---|---|---|
| `a.sum()` / `a.sum(axis=None)` | All axes | Scalar `()` |
| `a.sum(axis=0)` | Axis `0` (batch / rows) | `(H, W)` |
| `a.sum(axis=1)` | Axis `1` (cols / height) | `(B, W)` |
| `a.sum(axis=-1)` | Last axis (features / width) | `(B, H)` |
| `a.sum(axis=(1, 2))` | Tuple of axes (spatial pool) | `(B,)` |
| `a.sum(axis=1, keepdims=True)` | Axis `1` kept as size `1` | `(B, 1, W)` |

> **Visual Mnemonic for 2D `(rows, cols)`**:
> - `axis=0` collapses **downward across rows** → one result **per column** (shape `(cols,)`).
> - `axis=1` collapses **across columns** → one result **per row** (shape `(rows,)`).

---

## Commonly Used Methods & Functions

| Function | Purpose | Key Parameter / Gotcha |
|---|---|---|
| `np.sum`, `np.prod` | Sum / product | Use `axis=`, `keepdims=True`, or `dtype=np.float64` to prevent accumulator overflow. |
| `np.mean`, `np.std`, `np.var` | Arithmetic mean, std dev, variance | **`ddof=0` by default (population)**! Pass `ddof=1` for unbiased sample std/var (matching Pandas!). |
| `np.min`, `np.max`, `np.ptp` | Min, max, peak-to-peak (`max - min`) | Reductions! For element-wise binary max, use `np.maximum`. |
| `np.argmin`, `np.argmax` | Index of first min / max | Returns **flat index** when `axis=None`! Use `np.unravel_index(idx, a.shape)` for `(r, c)`. |
| `np.median`, `np.percentile`, `np.quantile` | Robust location & quantiles | `percentile` takes `[0, 100]`; `quantile` takes `[0, 1]`. |
| `np.nansum`, `np.nanmean`, `np.nanstd`, `np.nanvar`, `np.nanmedian` | NaN-ignoring aggregations | Standard `mean`/`sum` propagate a single `NaN` to the entire output. |
| `np.corrcoef(x, y=None, rowvar=True)` | Pearson correlation matrix | `rowvar=True` means **each row is a variable** (opposite of sklearn!). |
| `np.cov(m, y=None, rowvar=True, ddof=1)` | Covariance matrix | Defaults to `ddof=1` (sample covariance) and `rowvar=True`. |
| `np.histogram(a, bins=10, range=None, density=False)` | Binned counts & edges | Returns `(counts, bin_edges)` where `len(bin_edges) == len(counts) + 1`. |
| `np.bincount(x, weights=None, minlength=0)` | Fast count of non-negative ints | Ideal for class frequencies, confusion matrices, and weighted sums. |

---

## Syntax Examples with Expected Outputs

### 1. `axis=0`, `axis=1`, `axis=(...)`, `axis=None`, and `keepdims=True`

```python
import numpy as np

m = np.array([[1, 2, 3],
              [4, 5, 6]], dtype=np.float64)

print("sum all (None):", m.sum())
print("sum axis=0 (per col):", m.sum(axis=0))
print("sum axis=1 (per row):", m.sum(axis=1))
print("sum axis=1 keepdims:\n", m.sum(axis=1, keepdims=True))
print("argmax flat:", m.argmax(), "2D coords:", np.unravel_index(m.argmax(), m.shape))
print("argmax axis=1 (per row):", m.argmax(axis=1))

# Tuple axis reduction: global average pooling (B=2, C=2, H=2, W=2) -> (B, C)
feat = np.arange(16, dtype=np.float32).reshape(2, 2, 2, 2)
gap = feat.mean(axis=(2, 3))
print("GAP shape:", gap.shape, "\n", gap)
```

**Expected Output:**
```text
sum all (None): 21.0
sum axis=0 (per col): [5. 7. 9.]
sum axis=1 (per row): [ 6. 15.]
sum axis=1 keepdims:
 [[ 6.]
  [15.]]
argmax flat: 5 2D coords: (np.int64(1), np.int64(2))
argmax axis=1 (per row): [2 2]
GAP shape: (2, 2) 
 [[ 1.5  5.5]
  [ 9.5 13.5]]
```

### 2. `std`/`var` (`ddof=0` vs `ddof=1`), Quantiles & NaN-Safe Reductions

```python
import numpy as np

x = np.array([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
print("mean:", x.mean(), "median:", np.median(x))
print("std ddof=0 (pop):", x.std(ddof=0))
print("std ddof=1 (sample):", round(x.std(ddof=1), 4))
print("percentiles [25, 50, 75]:", np.percentile(x, [25, 50, 75]))
print("quantiles [0.25, 0.5, 0.75]:", np.quantile(x, [0.25, 0.5, 0.75]))

# NaN handling
dirty = np.array([1.0, 2.0, np.nan, 5.0])
print("mean:", np.mean(dirty), "nanmean:", np.nanmean(dirty), "nansum:", np.nansum(dirty))
```

**Expected Output:**
```text
mean: 5.0 median: 4.5
std ddof=0 (pop): 2.0
std ddof=1 (sample): 2.1381
percentiles [25, 50, 75]: [4.  4.5 5.5]
quantiles [0.25, 0.5, 0.75]: [4.  4.5 5.5]
mean: nan nanmean: 2.6666666666666665 nansum: 8.0
```

### 3. `corrcoef`, `cov`, `histogram`, and `bincount`

```python
import numpy as np

# Each ROW is a feature/variable when rowvar=True (default)
a = np.array([1.0, 2.0, 3.0, 4.0])
b = np.array([2.0, 4.0, 6.0, 8.0])
print("corrcoef(a, b):\n", np.round(np.corrcoef(a, b), 4))
print("cov(a, b):\n", np.round(np.cov(a, b), 4))

# Histogram & bincount
vals = np.array([0.1, 0.2, 0.6, 0.8, 0.9, 1.0])
counts, edges = np.histogram(vals, bins=2, range=(0.0, 1.0))
print("histogram counts:", counts, "edges:", edges)

classes = np.array([0, 2, 2, 0, 2, 1])
print("bincount (minlength=4):", np.bincount(classes, minlength=4))
```

**Expected Output:**
```text
corrcoef(a, b):
 [[1. 1.]
  [1. 1.]]
cov(a, b):
 [[1.6667 3.3333]
  [3.3333 6.6667]]
histogram counts: [2 4] edges: [0.  0.5 1. ]
bincount (minlength=4): [2 1 3 0]
```

---

## Practical Real-World Examples

### 1. Numerically Stable Row-Wise Softmax

```python
import numpy as np

def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    # Subtract max per row for numerical stability (prevents exp overflow)
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

logits = np.array([[1000.0, 1001.0, 1002.0],
                   [1.0,    2.0,    3.0]])
probs = softmax(logits, axis=1)
print("probs:\n", np.round(probs, 4))
print("row sums:", probs.sum(axis=1))
```

**Expected Output:**
```text
probs:
 [[0.09   0.2447 0.6652]
  [0.09   0.2447 0.6652]]
row sums: [1. 1.]
```
*(Shift invariance: adding `999` to every logit yields the exact same probabilities with zero overflow!)*

### 2. Z-Score Feature Standardization (Train Stats Applied to Test)

```python
import numpy as np

X_train = np.array([[10.0, 100.0],
                    [20.0, 200.0],
                    [30.0, 300.0]], dtype=np.float32)
X_test = np.array([[15.0, 250.0]], dtype=np.float32)

mu = X_train.mean(axis=0, keepdims=True)
sigma = X_train.std(axis=0, keepdims=True) + 1e-8

X_train_z = (X_train - mu) / sigma
X_test_z = (X_test - mu) / sigma   # NEVER refit on test data!
print("X_train_z:\n", np.round(X_train_z, 4))
print("X_test_z:\n", np.round(X_test_z, 4))
```

**Expected Output:**
```text
X_train_z:
 [[-1.2247 -1.2247]
  [ 0.      0.    ]
  [ 1.2247  1.2247]]
X_test_z:
 [[-0.6124  0.6124]]
```

### 3. Multi-Class Confusion Matrix in One Line with `np.bincount`

```python
import numpy as np

num_classes = 3
y_true = np.array([0, 1, 2, 0, 1, 2, 2])
y_pred = np.array([0, 2, 2, 0, 1, 1, 2])

cm = np.bincount(
    y_true * num_classes + y_pred,
    minlength=num_classes * num_classes,
).reshape(num_classes, num_classes)
print("confusion matrix (rows=true, cols=pred):\n", cm)
```

**Expected Output:**
```text
confusion matrix (rows=true, cols=pred):
 [[2 0 0]
  [0 1 1]
  [0 1 2]]
```

---

## Common Mistakes & Solutions

### 1. Confusing `np.std` default `ddof=0` with Pandas' `ddof=1`
```python
# ❌ Different answers on the same data!
# np.std([1, 2, 3])     -> 0.8165 (ddof=0, population)
# pd.Series([1,2,3]).std() -> 1.0000 (ddof=1, sample)

# ✅ Pass ddof explicitly when matching statistical / Pandas definitions
sample_std = np.std([1, 2, 3], ddof=1)
```

### 2. Forgetting `rowvar=False` on ML feature matrices `(N_samples, N_features)`
```python
# ❌ Computes an (N_samples x N_samples) covariance matrix instead of (N_features x N_features)!
X = np.random.default_rng(0).normal(size=(100, 5))
# bad_cov = np.cov(X)              # shape (100, 100)!

# ✅ Columns are features -> pass rowvar=False
good_cov = np.cov(X, rowvar=False) # shape (5, 5)
```

### 3. Using `np.argmax` without `axis` on a 2D array
```python
# ❌ Returns a single flat integer index instead of per-row class predictions!
probs = np.array([[0.1, 0.9], [0.8, 0.2]])
bad = np.argmax(probs)            # 1 (flat!)

# ✅ Specify axis=1 (or axis=-1) for per-sample predictions
preds = np.argmax(probs, axis=1)  # [1, 0]
```

### 4. Accumulator precision loss with `float16` / `float32` sums
```python
# ❌ Large float32/float16 sums lose low-order precision
# np.sum(huge_f16)  # can saturate at inf (65504)!

# ✅ Accumulate in float64 for numerical accuracy
total = np.sum(huge_f16, dtype=np.float64)
```

---

## When to Use Each Method

| Need | Best Choice | Avoid |
|---|---|---|
| Per-class frequencies (`0..C-1` ints) | `np.bincount(y, minlength=C)` | `np.histogram` (slower, float edges) |
| Continuous distribution binning | `np.histogram(x, bins=...)` | `np.bincount` (ints only) |
| Feature correlation on `(N, D)` matrix | `np.corrcoef(X, rowvar=False)` | Default `rowvar=True` |
| Spatial Global Average Pooling `(B, C, H, W)` | `x.mean(axis=(2, 3))` | Nested `.mean(-1).mean(-1)` |
| Mean ignoring missing sensor values | `np.nanmean(x)` | `np.mean(x)` (returns `nan`) |
| Safe broadcasting after reduction | `keepdims=True` | Manual `reshape` |
| Softmax / log-sum-exp | Shift by `np.max(..., keepdims=True)` | Raw `np.exp(x)` (overflows at `x > 709` in `float64`) |

---

## Practice Exercises

1. **(Easy)** Compute row-wise L2-norms, column-wise means, and the `(row, col)` coordinates of the global minimum of a `4 x 5` matrix.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   M = np.arange(20, dtype=np.float64).reshape(4, 5)
   row_norms = np.sqrt(np.sum(M ** 2, axis=1))
   col_means = M.mean(axis=0)
   min_coord = np.unravel_index(M.argmin(), M.shape)
   print(row_norms, col_means, min_coord)
   ```
   </details>

2. **(Easy)** Given `y = np.array([0, 3, 1, 3, 3, 0])` with 4 total classes (`0..3`), compute normalized class frequencies (probabilities summing to 1) using `np.bincount`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   y = np.array([0, 3, 1, 3, 3, 0])
   freqs = np.bincount(y, minlength=4) / len(y)
   print(freqs)  # [0.3333..., 0.1666..., 0.0, 0.5]
   ```
   </details>

3. **(Medium)** Impute `NaN` entries in each **column** of a `(4, 3)` feature matrix with that column's `nanmean` without using loops.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   X = np.array([[1.0, np.nan, 3.0],
                 [4.0, 2.0,    np.nan],
                 [7.0, 4.0,    6.0],
                 [np.nan, 6.0, 9.0]])
   col_means = np.nanmean(X, axis=0)
   rows, cols = np.where(np.isnan(X))
   X_imp = X.copy()
   X_imp[rows, cols] = col_means[cols]
   print(X_imp)
   ```
   </details>

4. **(Medium)** Implement `cross_entropy_from_logits(logits, y_true)` stably for a batch of logits `(N, C)` and integer class indices `y_true` `(N,)` using the log-sum-exp trick.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   def cross_entropy_from_logits(logits, y_true):
       shifted = logits - logits.max(axis=1, keepdims=True)
       log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
       return -np.mean(log_probs[np.arange(len(y_true)), y_true])

   logits = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]])
   y = np.array([0, 1])
   print("CE loss:", round(float(cross_entropy_from_logits(logits, y)), 4))
   ```
   </details>

5. **(Medium)** Detect outliers in each column of `(N, D)` matrix `X` using the IQR rule (`< Q1 - 1.5*IQR` or `> Q3 + 1.5*IQR`) and return a boolean mask of shape `(N, D)`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   X = np.array([[1.0, 10.0], [2.0, 11.0], [2.5, 12.0], [3.0, 100.0]])
   q1, q3 = np.quantile(X, [0.25, 0.75], axis=0, keepdims=True)
   iqr = q3 - q1
   is_outlier = (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)
   print(is_outlier)
   ```
   </details>

6. **(Advanced)** Given predicted probabilities `p` and binary labels `y`, compute the 10-bin **Expected Calibration Error (ECE)** using `np.histogram` / `np.searchsorted`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   y = np.array([0, 1, 1, 0, 1, 1, 0, 0])
   p = np.array([0.1, 0.9, 0.8, 0.6, 0.7, 0.4, 0.2, 0.3])
   edges = np.linspace(0.0, 1.0, 11)
   ece = 0.0
   n = len(y)
   for lo, hi in zip(edges[:-1], edges[1:]):
       mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
       if np.any(mask):
           ece += (mask.sum() / n) * abs(y[mask].mean() - p[mask].mean())
   print("ECE:", round(float(ece), 4))
   ```
   </details>

---

## Quick Revision Summary

- `axis=k` is the dimension that gets **collapsed**; use `keepdims=True` to keep it as size `1` for broadcasting.
- `np.std`/`np.var` default to **`ddof=0`** (population), whereas `np.cov` and Pandas default to **`ddof=1`** (sample).
- `np.cov` and `np.corrcoef` default to `rowvar=True`; pass **`rowvar=False`** for `(N_samples, N_features)` ML matrices.
- Use `nan*` variants (`nanmean`, `nansum`, `nanstd`) whenever missing values exist.
- Always shift logits by `max(axis=-1, keepdims=True)` before `np.exp` in softmax / cross-entropy.

## Related Notes

- [Array Operations](./array_operations.md)
- [Broadcasting](./broadcasting.md)
- [Linear Algebra](./linear_algebra.md)
- [NumPy Cheatsheet](./numpy_cheatsheet.md)
- [NumPy Exercises](../09_Practice/numpy_exercises.md)
- [NumPy One-Page Cheatsheet](../10_Quick_Revision/numpy_one_page_cheatsheet.md)
