# Array Operations & Vectorization in NumPy

NumPy executes universal functions (**ufuncs**) inside tight compiled C loops (often with SIMD vectorization), eliminating Python bytecode interpretation and per-element object boxing. In ML/DL/CV code, replacing explicit Python loops with ufuncs routinely delivers **20x–200x** speedups while making math read like equations.

> **NumPy 2.x Compatibility Note**
> **`np.trapz` is deprecated in NumPy 2.0 / removed in later 2.x**—use **`np.trapezoid(y, x=None, dx=1.0, axis=-1)`** for trapezoidal numerical integration (e.g., ROC-AUC / PR-AUC curves). Also note **NEP 50** scalar promotion: `arr_f32 * 2.0` stays `float32` instead of silently upcasting to `float64`.

---

## Important Syntax

| Category | Operators / Functions |
|---|---|
| Arithmetic ufuncs | `+`, `-`, `*`, `/`, `//`, `%`, `**` (`np.add`, `np.subtract`, `np.multiply`, `np.divide`, `np.power`) |
| Comparisons | `==`, `!=`, `<`, `<=`, `>`, `>=`, `np.allclose`, `np.isclose`, `np.array_equal` |
| Math ufuncs | `np.exp`, `np.expm1`, `np.log`, `np.log1p`, `np.sqrt`, `np.abs`, `np.sign`, `np.sin`, `np.cos`, `np.floor`, `np.ceil`, `np.round` |
| Clipping & selection | `np.clip(a, a_min, a_max)`, `np.where(cond, x, y)`, `np.maximum(a, b)`, `np.minimum(a, b)` |
| Sorting & search | `np.sort(a, axis=-1)`, `np.argsort(a, axis=-1)`, `np.searchsorted(a, v, side='left')`, `np.partition(a, k)` |
| Uniqueness | `np.unique(a, return_index=False, return_inverse=False, return_counts=False, axis=None)` |
| Differences & cumsum | `np.diff(a, n=1, axis=-1)`, `np.cumsum(a, axis=None)`, `np.cumprod(a, axis=None)` |
| Integration | `np.trapezoid(y, x=None, dx=1.0, axis=-1)` (replaces removed `np.trapz`) |
| NaN / Inf checks | `np.isnan`, `np.isinf`, `np.isfinite`, `np.nan_to_num` |

---

## Commonly Used Methods & Functions

| Function | Behavior | Key Notes |
|---|---|---|
| `np.clip(a, lo, hi)` | Clamps elements to `[lo, hi]` | Supports array bounds; `out=` avoids allocation. Essential for `log(clip(p, 1e-7, 1-1e-7))`. |
| `np.maximum` / `np.minimum` | Element-wise binary max/min | Use `np.maximum(0, x)` for ReLU (`np.max` is a reduction, NOT element-wise!). |
| `np.allclose(a, b, rtol=1e-5, atol=1e-8)` | Floating-point equality check | Use instead of `==` for gradients/logits. Set `equal_nan=True` if needed. |
| `np.unique(a, return_counts=True)` | Sorted unique values + frequencies | Pass `axis=0` to deduplicate rows (e.g., images/feature vectors). |
| `np.sort` vs `a.sort()` | `np.sort` returns copy; `a.sort()` sorts in-place | `np.sort(a)[::-1]` for descending. |
| `np.argsort(a, axis=-1)` | Indices that would sort `a` | `kind='stable'` preserves tie order. Use `np.argsort(-a)[:k]` for top-k indices. |
| `np.searchsorted(sorted_a, v)` | Binary search insertion indices | **O(log N)** per query; requires `sorted_a` to be ascending. |
| `np.diff(a, n=1)` | Discrete forward difference `a[i+1] - a[i]` | Output length along axis shrinks by `n`. Use `prepend=`/`append=` to keep length. |
| `np.cumsum(a, axis=None)` | Running cumulative sum | Great for CDFs, integral images, prefix sums, and sampling distributions. |
| `np.trapezoid(y, x)` | Trapezoidal rule integral | Replaces deprecated/removed `np.trapz`. Pass `x=` sorted ascending (or reverse both). |
| Ufunc `out=` parameter | Writes result into pre-allocated buffer | e.g., `np.add(a, b, out=a)` eliminates intermediate temporary arrays. |

---

## Syntax Examples with Expected Outputs

### 1. Element-Wise Ufuncs, Comparisons & `np.clip`

```python
import numpy as np

x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=np.float32)

print("ReLU:", np.maximum(0.0, x))
print("clipped [-1, 1]:", np.clip(x, -1.0, 1.0))
print("stays float32 (NEP 50):", (x * 2.5).dtype)

p_raw = np.array([0.0, 0.5, 1.0])
p_safe = np.clip(p_raw, 1e-7, 1.0 - 1e-7)
print("safe log:", np.round(np.log(p_safe), 2))

a = np.array([0.1 + 0.2, 1.0])
b = np.array([0.3, 1.0])
print("exact ==:", a == b)
print("allclose:", np.allclose(a, b))
```

**Expected Output:**
```text
ReLU: [0.  0.  0.  0.5 2. ]
clipped [-1, 1]: [-1.  -0.5  0.   0.5  1. ]
stays float32 (NEP 50): float32
safe log: [-16.12  -0.69  -0.  ]
exact ==: [False  True]
allclose: True
```

### 2. `unique`, `sort`, `argsort`, and `searchsorted`

```python
import numpy as np

labels = np.array([2, 0, 2, 1, 2, 0])
vals, counts = np.unique(labels, return_counts=True)
print("unique vals:", vals, "counts:", counts)

probs = np.array([0.15, 0.60, 0.05, 0.20])
order = np.argsort(-probs)  # descending order
print("argsort desc:", order, "sorted:", probs[order])

# Binary search bucket assignment (e.g., quantile / histogram binning)
bins = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
queries = np.array([0.1, 0.5, 0.9])
print("searchsorted (left):", np.searchsorted(bins, queries, side="left"))
print("searchsorted (right):", np.searchsorted(bins, queries, side="right"))
```

**Expected Output:**
```text
unique vals: [0 1 2] counts: [2 1 3]
argsort desc: [1 3 0 2] sorted: [0.6  0.2  0.15 0.05]
searchsorted (left): [1 2 4]
searchsorted (right): [1 3 4]
```

### 3. `diff`, `cumsum`, and `np.trapezoid` (NumPy 2.x)

```python
import numpy as np

series = np.array([10, 13, 12, 18, 20])
print("diff:", np.diff(series))
print("cumsum:", np.cumsum(series))

# Trapezoidal integration: integral of y = x on [0, 4] is 0.5 * 4 * 4 = 8.0
xs = np.array([0.0, 1.0, 2.0, 4.0])
ys = xs.copy()
area = np.trapezoid(ys, xs)
print("trapezoid area:", area)
```

**Expected Output:**
```text
diff: [ 3 -1  6  2]
cumsum: [10 23 35 53 73]
trapezoid area: 8.0
```

---

## Practical Real-World Examples

### 1. Computing ROC-AUC Directly with `np.trapezoid`

```python
import numpy as np

# Sorted thresholds producing (FPR, TPR) points from (0,0) to (1,1)
fpr = np.array([0.0, 0.0, 0.25, 0.25, 0.5, 1.0])
tpr = np.array([0.0, 0.5, 0.5,  0.75, 1.0, 1.0])

roc_auc = np.trapezoid(tpr, fpr)
print(f"ROC-AUC: {roc_auc:.4f}")
```

**Expected Output:**
```text
ROC-AUC: 0.8438
```
*(Trapezoid breakdown: `0.25*0.5 + 0.25*(0.75+1.0)/2 + 0.5*1.0 = 0.125 + 0.21875 + 0.5 = 0.84375`.)*

### 2. Binary Cross-Entropy & Sigmoid (Numerically Stable)

```python
import numpy as np

def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))

def bce_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-7) -> float:
    p = np.clip(y_prob, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))

logits = np.array([2.0, -1.0, 0.0])
y = np.array([1.0, 0.0, 1.0])
probs = sigmoid(logits)
print("probs:", np.round(probs, 4))
print("BCE:", round(bce_loss(y, probs), 4))
```

**Expected Output:**
```text
probs: [0.8808 0.2689 0.5   ]
BCE: 0.3778
```
*(Exact: `-mean(log(0.880797), log(0.731059), log(0.5)) = -(-0.126928 - 0.313262 - 0.693147) / 3 = 0.377779`.)*

### 3. Vectorization vs Python Loop Benchmark Pattern

```python
import time
import numpy as np

N = 1_000_000
a = np.linspace(0.0, 10.0, N, dtype=np.float32)
b = np.linspace(1.0, 5.0, N, dtype=np.float32)

# Python loop (slow: per-element Python overhead + boxing)
a_list, b_list = a.tolist(), b.tolist()
t0 = time.perf_counter()
res_py = [x * x + 2.0 * x * y + y * y for x, y in zip(a_list, b_list)]
t_py = time.perf_counter() - t0

# Vectorized ufunc (fast: contiguous C/SIMD loop)
t0 = time.perf_counter()
res_np = (a + b) ** 2
t_np = time.perf_counter() - t0

print(f"Python loop: {t_py*1000:.1f} ms | NumPy: {t_np*1000:.1f} ms | Speedup: {t_py/t_np:.0f}x")
```

*Typical order of magnitude on modern CPU: Python loop ~100–200 ms vs NumPy ~1–3 ms (~50–100x faster).*

### 4. In-Place Memory-Efficient Normalization (`out=` parameter)

```python
import numpy as np

batch = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
# Avoid allocating intermediate copies on large image batches
np.subtract(batch, 25.0, out=batch)
np.divide(batch, 15.0, out=batch)
print("in-place normalized:\n", np.round(batch, 4))
```

**Expected Output:**
```text
in-place normalized:
 [[-1.     -0.3333]
  [ 0.3333  1.    ]]
```

---

## Common Mistakes & Solutions

### 1. Using `np.max(a, b)` instead of `np.maximum(a, b)`
```python
# ❌ np.max expects `axis` as 2nd argument — raises TypeError with an array!
# relu = np.max(0, x)

# ✅ np.maximum is element-wise; np.max is a reduction
relu = np.maximum(0, x)
```

### 2. Using `np.trapz` in NumPy 2.x
```python
# ❌ Removed/deprecated in NumPy 2.x
# auc = np.trapz(tpr, fpr)

# ✅ NumPy 2.x standard function
auc = np.trapezoid(tpr, fpr)
```

### 3. Comparing floats with `==` instead of `np.isclose` / `np.allclose`
```python
# ❌ IEEE-754 representation makes this False
0.1 + 0.2 == 0.3  # False

# ✅ Always compare floats with tolerance
np.allclose(a, b, rtol=1e-5, atol=1e-8)
```

### 4. Calling `np.searchsorted` on an unsorted array
```python
# ❌ Produces silently wrong insertion indices!
# np.searchsorted([3, 1, 2], 2)

# ✅ Ensure monotonic ascending array (or pass sorter=np.argsort(a))
arr = np.array([3, 1, 2])
order = np.argsort(arr)
idx_in_sorted = np.searchsorted(arr, 2, sorter=order)
```

---

## When to Use Each Method

| Task | Best Choice | Avoid |
|---|---|---|
| Element-wise ReLU | `np.maximum(0, x)` | Python `if`, `np.max` |
| Bound values to `[lo, hi]` | `np.clip(x, lo, hi)` | Double `np.where` |
| Numerical integration | `np.trapezoid(y, x)` | Removed `np.trapz` |
| Top-k largest indices (unsorted `O(N)`) | `np.argpartition(-x, k)[:k]` | Full `np.argsort` for huge `N` |
| Full sorted order | `np.argsort(x)` | Manual bubble/index zip |
| Deduplicate rows / count classes | `np.unique(x, axis=0, return_counts=True)` | Python `set(map(tuple, x))` |
| Bucketize values into sorted edges | `np.searchsorted(edges, vals)` | Nested loop comparisons |
| Remove intermediate RAM spikes | Ufunc `out=` (`np.add(a, b, out=a)`) | Chained `a = a + b + c` on GB tensors |

---

## Practice Exercises

1. **(Easy)** Compute `log(1 + exp(x))` (Softplus) stably for `x = np.array([-100.0, 0.0, 100.0])` using `np.logaddexp(0, x)` and compare with the naive formula.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   x = np.array([-100.0, 0.0, 100.0])
   stable = np.logaddexp(0.0, x)
   print("stable:", stable)  # [0.0, 0.69314718, 100.0] — no overflow!
   ```
   </details>

2. **(Easy)** Given `preds = np.array([0.1, 0.9, 0.4, 0.85, 0.6])`, find the indices of the top 2 predictions in descending order using `np.argsort`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   preds = np.array([0.1, 0.9, 0.4, 0.85, 0.6])
   top2 = np.argsort(-preds)[:2]
   print(top2, preds[top2])  # [1 3] [0.9 0.85]
   ```
   </details>

3. **(Medium)** Compute the discrete derivative (velocity) of position samples `pos = np.array([0, 2, 5, 9, 14])` taken at `dt = 0.5`, then reconstruct the original positions starting from `0` using `np.cumsum`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   pos = np.array([0, 2, 5, 9, 14], dtype=float)
   dt = 0.5
   vel = np.diff(pos) / dt
   reconstructed = np.concatenate([[pos[0]], np.cumsum(vel * dt) + pos[0]])
   print("vel:", vel)
   print("reconstructed:", reconstructed)
   ```
   </details>

4. **(Medium)** Estimate $\int_0^\pi \sin(x)\,dx$ using 1000 points and `np.trapezoid`, verifying the result is close to `2.0` with `np.isclose`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   x = np.linspace(0, np.pi, 1000)
   area = np.trapezoid(np.sin(x), x)
   print("area:", area, "isclose to 2.0:", np.isclose(area, 2.0, atol=1e-4))
   ```
   </details>

5. **(Medium)** Given `scores = np.array([0.12, 0.88, 0.45, 0.72, 0.99])` and bin edges `edges = np.array([0.0, 0.3, 0.7, 1.0])`, assign each score to bin `0, 1, 2` using `np.searchsorted`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   scores = np.array([0.12, 0.88, 0.45, 0.72, 0.99])
   edges = np.array([0.0, 0.3, 0.7, 1.0])
   bin_ids = np.searchsorted(edges, scores, side="right") - 1
   bin_ids = np.clip(bin_ids, 0, len(edges) - 2)
   print(bin_ids)  # [0 2 1 2 2]
   ```
   </details>

6. **(Advanced)** Deduplicate rows of a 2D array `X` representing RGB colors and return each unique color along with how many pixels share it, sorted from most frequent to least frequent.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   X = np.array([[255, 0, 0], [0, 0, 0], [255, 0, 0], [0, 255, 0], [255, 0, 0], [0, 0, 0]])
   colors, counts = np.unique(X, axis=0, return_counts=True)
   order = np.argsort(-counts)
   print("colors:\n", colors[order])
   print("counts:", counts[order])
   ```
   </details>

---

## Quick Revision Summary

- Replace Python loops with NumPy ufuncs for **20x–200x** speedups via C/SIMD execution.
- Use `np.maximum(a, b)` for element-wise max (ReLU), `np.clip` to prevent `log(0)`/`exp` blowups, and `out=` to avoid temporary allocations.
- Compare floating-point arrays with `np.allclose` / `np.isclose`, never `==`.
- Use **`np.trapezoid`** in NumPy 2.x (replaces deprecated/removed `np.trapz`).
- Use `np.searchsorted` on sorted edges for `O(log N)` binning and `np.unique(..., return_counts=True)` for fast class histograms.

## Related Notes

- [Indexing and Slicing](./indexing_and_slicing.md)
- [Broadcasting](./broadcasting.md)
- [Aggregation and Statistics](./aggregation_and_statistics.md)
- [NumPy Cheatsheet](./numpy_cheatsheet.md)
- [PyTorch Tensors](../05_Deep_Learning/pytorch_tensors.md)
- [NumPy Exercises](../09_Practice/numpy_exercises.md)
- [NumPy One-Page Cheatsheet](../10_Quick_Revision/numpy_one_page_cheatsheet.md)
