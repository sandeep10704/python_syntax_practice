# NumPy Vectorization & ML Math Exercises

Hands-on exercises covering array layout, broadcasting, masking, numerically stable ML primitives, similarity/distance matrices, stratified shuffling, and vectorized computer-vision ops (IoU & NMS).

> **How to use this worksheet**
> 1. Run the **Shared Fixture** first (`practice_numpy.py`).
> 2. Avoid Python `for` loops unless a problem explicitly allows an outer greedy loop (like NMS).
> 3. Expand `<details>` in **Solutions** to compare shapes, numerical stability, and vectorization idioms.
>
> **Version note:** Written for **NumPy 2.x** (uses `np.random.default_rng`, `np.linalg.norm`, `np.asarray(..., copy=False)`, explicit `float32`/`float64` dtypes, and `axis` / `keepdims` semantics).

---

## Shared Fixture

```python
import numpy as np

rng = np.random.default_rng(42)

# Tabular feature matrix: (N=6 samples, D=4 features)
X = np.array([
    [1.0,  20.0,  3.0,  0.5],
    [2.0,  25.0,  1.0, -0.2],
    [0.5,  15.0,  5.0,  1.1],
    [4.0,  40.0,  2.0,  0.8],
    [3.5,  35.0,  4.0, -0.5],
    [1.5,  22.0,  2.5,  0.3],
], dtype=np.float64)

# Class labels (imbalanced)
y = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)

# Synthetic image batch in HWC layout: (B=2, H=4, W=5, C=3)
images_hwc = rng.integers(0, 256, size=(2, 4, 5, 3), dtype=np.uint8)

# Embeddings (4 queries, 3 docs, dim=4); note row 3 of docs is a zero vector!
Q = np.array([
    [1.0, 0.0, 2.0, 0.0],
    [0.0, 3.0, 0.0, 4.0],
    [1.0, 1.0, 1.0, 1.0],
], dtype=np.float64)
D = np.array([
    [1.0, 0.0, 2.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],  # zero vector edge case
    [1.0, 1.0, 0.0, 0.0],
], dtype=np.float64)

# Bounding boxes in XYXY format: [x1, y1, x2, y2]
boxes_a = np.array([
    [0, 0, 10, 10],
    [5, 5, 15, 15],
    [20, 20, 30, 30],
    [1, 1, 11, 11],
], dtype=np.float64)
scores_a = np.array([0.9, 0.6, 0.95, 0.85], dtype=np.float64)
boxes_b = np.array([
    [0, 0, 10, 10],
    [20, 20, 30, 30],
], dtype=np.float64)
```

---

## Easy

### Problem 1: Array Creation, Dtype Casting, & Strided Views
- **Goal:** Build a `3×4` matrix of evenly spaced values from `0.0` to `11.0` in `float32`, verify view vs copy behavior when slicing, and extract every other column reversed.
- **Input:** Use `np.arange`.
- **Expected Output:**
  - `A`: shape `(3, 4)`, dtype `float32`.
  - `sub = A[:, ::-2]`: shape `(3, 2)`, first row `[11., 9.]`, and `np.shares_memory(A, sub)` is `True`.
  - Modifying a `.copy()` of `sub` leaves `A` unchanged.
- **Hints:** NumPy basic slicing returns a zero-copy view; inspect `arr.flags.c_contiguous` after striding.

### Problem 2: Boolean Masking, `np.where`, & Safe Clipping
- **Goal:** Clip column 1 (`X[:, 1]`) to `[18.0, 36.0]`, flag rows where column 1 exceeds `24.0`, and replace negative values in column 3 with `0.0` using `np.where` (without mutating `X`).
- **Input:** `X`.
- **Expected Output:**
  - `high_idx`: array of row indices `[1, 3, 4]`.
  - `col3_nonneg`: `[0.5, 0.0, 1.1, 0.8, 0.0, 0.3]`.
  - `col1_clipped`: same length as `X`, with min `18.0` and max `36.0`.
- **Hints:** `np.flatnonzero(cond)` is cleaner than `np.where(cond)[0]` for 1D boolean masks.

### Problem 3: Axis Reductions & Z-Score Standardization
- **Goal:** Compute per-feature (column) mean/std and per-sample (row) L2 norms using `axis` and `keepdims=True`, then produce standardized `X_std`.
- **Input:** `X` of shape `(6, 4)`.
- **Expected Output:**
  - `X_std`: shape `(6, 4)`, `X_std.mean(axis=0)` ≈ `0` and `X_std.std(axis=0)` ≈ `1`.
  - `row_norms`: shape `(6, 1)` so `X / row_norms` broadcasts cleanly without reshaping.
- **Hints:** Always pass `keepdims=True` when dividing/subtracting reductions back into the original tensor.

### Problem 4: HWC ↔ CHW Image Batch Layout Conversion
- **Goal:** Convert `images_hwc` `(B, H, W, C)` `uint8` in `[0, 255]` to PyTorch-ready `float32` CHW `(B, C, H, W)` normalized to `[0.0, 1.0]`, ensure C-contiguity, and convert back to HWC verifying exact equality.
- **Input:** `images_hwc` of shape `(2, 4, 5, 3)`.
- **Expected Output:**
  - `images_chw`: shape `(2, 3, 4, 5)`, dtype `float32`, `images_chw.flags.c_contiguous == True`, values in `[0.0, 1.0]`.
  - Round-trip back to `uint8` HWC matches `images_hwc` elementwise.
- **Hints:** Use `np.transpose(x, (0, 3, 1, 2))` followed by `np.ascontiguousarray(...)`; never use `.reshape()` to swap axes!

---

## Medium

### Problem 5: Broadcasting Per-Class Centroids & Grid Kernel
- **Goal:**
  1. Compute the mean vector (centroid) of class `0` and class `1` in `X`, then calculate each sample's residual vector against its *own* class centroid using fancy indexing + broadcasting.
  2. Build a `5×5` 2D Gaussian kernel centered at `(0, 0)` with `sigma=1.0` normalized to sum to `1.0` (no loops).
- **Input:** `X`, `y`.
- **Expected Output:**
  - `centroids`: shape `(2, 4)`.
  - `residuals`: shape `(6, 4)`, mean of `residuals[y == 0]` ≈ `0`, mean of `residuals[y == 1]` ≈ `0`.
  - `kernel`: shape `(5, 5)`, symmetric, `kernel.sum()` ≈ `1.0`, peak at `kernel[2, 2]`.
- **Hints:** `residuals = X - centroids[y]`; build the 2D Gaussian from a 1D `g` via `g[:, None] * g[None, :]`.

### Problem 6: Numerically Stable Softmax & Log-Softmax
- **Goal:** Implement `softmax(logits, axis=-1)` and `log_softmax(logits, axis=-1)` that do not overflow to `nan`/`inf` even on inputs like `[1000.0, 1001.0, 1002.0]`.
- **Input:** `logits = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, -999.0, -998.0]])`.
- **Expected Output:**
  - Both rows of `softmax(logits)` are identical (`[0.09003, 0.24473, 0.66524]`) and sum to `1.0`.
  - `np.allclose(np.log(softmax(logits)), log_softmax(logits))` is `True`, and `log_softmax` has no `nan`.
- **Hints:** Subtract `logits.max(axis=axis, keepdims=True)` before `np.exp(...)` (shift-invariance trick).

### Problem 7: Vectorized Cosine Similarity Matrix (Zero-Safe)
- **Goal:** Implement `cosine_similarity_matrix(A, B, eps=1e-12) -> np.ndarray` returning shape `(len(A), len(B))`. Rows where either vector has zero norm must yield `0.0` (not `nan`).
- **Input:** `Q` `(3, 4)` and `D` `(3, 4)` (where `D[1]` is all zeros).
- **Expected Output:**
  - Shape `(3, 3)`.
  - `sim[0, 0]` ≈ `1.0` (identical vectors).
  - Entire column `sim[:, 1]` is `0.0` with no `RuntimeWarning` or `nan`.
- **Hints:** Clamp norms with `np.maximum(norms, eps)` before dividing, then multiply unit matrices `A_unit @ B_unit.T`.

### Problem 8: Pairwise L2 Distance Matrix
- **Goal:** Implement `pairwise_l2(A, B) -> np.ndarray` returning Euclidean distances of shape `(len(A), len(B))` using the fast Gram-matrix expansion `||a||² + ||b||² - 2 a·bᵀ`, carefully clipping tiny negative floating-point artifacts before `np.sqrt`. Compare against the exact broadcasting form.
- **Input:** `Q` `(3, 4)`, `D` `(3, 4)`.
- **Expected Output:**
  - Shape `(3, 3)`, `dist[0, 0] == 0.0` (exact, not `nan`), matches `np.linalg.norm(Q[:, None, :] - D[None, :, :], axis=-1)` within `1e-12`.
- **Hints:** Use `np.maximum(sq_dist, 0.0)` before taking `np.sqrt`. Note that for extreme magnitudes the direct broadcast form has better numerical precision.

---

## Advanced

### Problem 9: Mini-Batch LayerNorm & BatchNorm Forward Pass
- **Goal:** Implement `layer_norm(x, gamma, beta, eps=1e-5)` (normalizes across last dim `D`) and `batch_norm_train(x, gamma, beta, running_mean, running_var, momentum=0.1, eps=1e-5)` (normalizes across batch dim `0` and updates running stats).
- **Input:** `X` `(6, 4)`, `gamma = np.ones(4)`, `beta = np.zeros(4)`, `running_mean = np.zeros(4)`, `running_var = np.ones(4)`.
- **Expected Output:**
  - `ln_out`: each **row** has mean ≈ `0` and var ≈ `1`.
  - `bn_out`: each **column** has mean ≈ `0` and var ≈ `1`.
  - Updated `running_mean = 0.9 * 0 + 0.1 * batch_mean`.
- **Hints:** LayerNorm uses `axis=-1, keepdims=True`; BatchNorm uses `axis=0, keepdims=True` (biased variance `ddof=0` for normalizing, unbiased option for running var tracking).

### Problem 10: Stratified Train/Val/Test Split Shuffle in Pure NumPy
- **Goal:** Write `stratified_split(labels, val_frac=0.2, test_frac=0.2, seed=42)` returning `(train_idx, val_idx, test_idx)` with zero overlap, covering all indices, preserving approximate class ratios, and shuffling each split deterministically.
- **Input:** 100 synthetic labels with 80 class-`0` and 20 class-`1`.
- **Expected Output:**
  - Disjoint arrays whose union is `0..99`.
  - Each split has roughly 80% class `0` and 20% class `1` (exact for divisible counts: train=60, val=20, test=20).
  - Calling twice with the same `seed` produces identical arrays.
- **Hints:** Iterate over `np.unique(labels)`, shuffle each class's `np.flatnonzero(labels == c)` with `rng.permutation`, slice counts, concatenate, and shuffle once more.

### Problem 11: Vectorized Pairwise Bounding-Box IoU Matrix
- **Goal:** Write `box_iou(a, b) -> np.ndarray` computing Intersection over Union for XYXY boxes `a` of shape `(N, 4)` and `b` of shape `(M, 4)` with **zero loops**. Handle non-overlapping boxes and degenerate zero-area boxes cleanly.
- **Input:** `boxes_a` `(4, 4)` and `boxes_b` `(2, 4)`.
- **Expected Output:**
  - Shape `(4, 2)`.
  - `iou[0, 0] == 1.0`, `iou[0, 1] == 0.0`, `iou[2, 1] == 1.0`.
  - `iou[1, 0]` = `25 / 175` ≈ `0.142857` (overlap `[5,5,10,10]` = area 25, union = 100+100-25 = 175).
- **Hints:** Broadcast top-left with `np.maximum(a[:, None, :2], b[None, :, :2])` and bottom-right with `np.minimum(...)`, clamp `wh = np.maximum(0.0, rb - lt)`.

### Problem 12: Greedy Non-Maximum Suppression (NMS)
- **Goal:** Write `nms(boxes, scores, iou_threshold=0.5) -> np.ndarray` returning the indices of kept detections ordered by descending score, reusing `box_iou` (or inline vectorized IoU against the highest-scoring remaining box).
- **Input:** `boxes_a` `(4, 4)` and `scores_a = [0.9, 0.6, 0.95, 0.85]`, `iou_threshold = 0.5`.
- **Expected Output:**
  - Kept indices: `[2, 0, 1]` (`box 2` score `0.95` kept; `box 0` score `0.9` kept; `box 3` score `0.85` suppressed because `IoU(box 0, box 3) = 81 / 119 ≈ 0.68 > 0.5`; `box 1` score `0.6` kept because `IoU(box 0, box 1) ≈ 0.14 <= 0.5`).
- **Hints:** Sort once with `order = np.argsort(scores)[::-1]`, pop `i = order[0]`, keep `i`, and filter `order = order[1:][ious <= iou_threshold]`.

---

## Solutions

<details>
<summary>Click to expand Solution #1 (Creation, Dtype & Strided Views)</summary>

```python
A = np.arange(12, dtype=np.float32).reshape(3, 4)
sub = A[:, ::-2]
assert A.shape == (3, 4) and A.dtype == np.float32
assert sub.shape == (3, 2)
assert np.array_equal(sub[0], np.array([11.0, 9.0], dtype=np.float32))
assert np.shares_memory(A, sub) is True
assert sub.flags.c_contiguous is False

sub_copy = sub.copy()
sub_copy[0, 0] = -999.0
assert A[0, 3] == 11.0
```
**Complexity / Takeaway:** Basic slicing is `O(1)` metadata manipulation (no data copy). Use `.copy()` or `np.ascontiguousarray()` whenever you need isolation or contiguous C layout.
</details>

<details>
<summary>Click to expand Solution #2 (Masking, `np.where` & Clipping)</summary>

```python
high_idx = np.flatnonzero(X[:, 1] > 24.0)
col3_nonneg = np.where(X[:, 3] < 0.0, 0.0, X[:, 3])
col1_clipped = np.clip(X[:, 1], 18.0, 36.0)

assert np.array_equal(high_idx, np.array([1, 3, 4]))
assert np.allclose(col3_nonneg, np.array([0.5, 0.0, 1.1, 0.8, 0.0, 0.3]))
assert col1_clipped.min() == 18.0 and col1_clipped.max() == 36.0
```
**Complexity / Takeaway:** `np.flatnonzero` is crisp for 1D masks; `np.where(cond, a, b)` never mutates the input array.
</details>

<details>
<summary>Click to expand Solution #3 (Axis Reductions & Standardization)</summary>

```python
mu = X.mean(axis=0, keepdims=True)
sigma = X.std(axis=0, keepdims=True)
X_std = (X - mu) / sigma

row_norms = np.linalg.norm(X, axis=1, keepdims=True)
X_unit = X / row_norms

assert np.allclose(X_std.mean(axis=0), 0.0)
assert np.allclose(X_std.std(axis=0), 1.0)
assert row_norms.shape == (6, 1)
assert np.allclose(np.linalg.norm(X_unit, axis=1), 1.0)
```
**Complexity / Takeaway:** `O(ND)`. `keepdims=True` eliminates shape mismatches when broadcasting reductions back against the input.
</details>

<details>
<summary>Click to expand Solution #4 (HWC ↔ CHW Layout)</summary>

```python
images_chw = np.ascontiguousarray(
    np.transpose(images_hwc, (0, 3, 1, 2)), dtype=np.float32
) / np.float32(255.0)
assert images_chw.shape == (2, 3, 4, 5)
assert images_chw.dtype == np.float32
assert images_chw.flags.c_contiguous is True

roundtrip = np.rint(np.transpose(images_chw, (0, 2, 3, 1)) * 255.0).astype(np.uint8)
assert np.array_equal(roundtrip, images_hwc)
```
**Complexity / Takeaway:** `transpose` permutes strides lazily (`O(1)`), while `ascontiguousarray` materializes clean contiguous memory required by SIMD/CUDA kernels. Never `reshape` to swap dimensions.
</details>

<details>
<summary>Click to expand Solution #5 (Broadcasting Centroids & 2D Gaussian)</summary>

```python
centroids = np.stack([X[y == c].mean(axis=0) for c in (0, 1)], axis=0)
residuals = X - centroids[y]

assert centroids.shape == (2, 4)
assert np.allclose(residuals[y == 0].mean(axis=0), 0.0)
assert np.allclose(residuals[y == 1].mean(axis=0), 0.0)

coords = np.arange(-2, 3, dtype=np.float64)
g1d = np.exp(-0.5 * (coords / 1.0) ** 2)
kernel = (g1d[:, None] * g1d[None, :])
kernel /= kernel.sum()
assert kernel.shape == (5, 5)
assert np.isclose(kernel.sum(), 1.0)
assert np.allclose(kernel, kernel.T)
assert np.unravel_index(kernel.argmax(), kernel.shape) == (2, 2)
```
**Complexity / Takeaway:** Fancy indexing `centroids[y]` maps class labels to `(N, D)` centroid rows in one shot. Exploiting separability turns a `2D` Gaussian into a cheap outer product.
</details>

<details>
<summary>Click to expand Solution #6 (Stable Softmax & Log-Softmax)</summary>

```python
def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)

def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))

logits = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, -999.0, -998.0]])
probs = softmax(logits)
log_probs = log_softmax(logits)
assert np.allclose(probs.sum(axis=-1), 1.0)
assert np.allclose(probs[0], probs[1])
assert np.allclose(np.log(probs), log_probs)
assert np.isfinite(log_probs).all()
```
**Complexity / Takeaway:** Subtracting the max ensures all exponents are `<= 0`, preventing `exp` overflow. Computing `log_softmax` directly avoids underflow from `log(0.0)`.
</details>

<details>
<summary>Click to expand Solution #7 (Zero-Safe Cosine Similarity Matrix)</summary>

```python
def cosine_similarity_matrix(A: np.ndarray, B: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    a_norm = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), eps)
    b_norm = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), eps)
    return (A / a_norm) @ (B / b_norm).T

sim = cosine_similarity_matrix(Q, D)
assert sim.shape == (3, 3)
assert np.isclose(sim[0, 0], 1.0)
assert np.all(sim[:, 1] == 0.0)
assert np.isfinite(sim).all()
```
**Complexity / Takeaway:** `O(N * M * K)` executed via BLAS `gemm`. Normalizing both matrices once makes zero rows remain zero safely without divide-by-zero warnings.
</details>

<details>
<summary>Click to expand Solution #8 (Pairwise L2 Distance Matrix)</summary>

```python
def pairwise_l2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a_sq = np.sum(A * A, axis=1, keepdims=True)        # (N, 1)
    b_sq = np.sum(B * B, axis=1, keepdims=True).T      # (1, M)
    sq_dist = np.maximum(a_sq + b_sq - 2.0 * (A @ B.T), 0.0)
    return np.sqrt(sq_dist)

dist_gram = pairwise_l2(Q, D)
dist_exact = np.linalg.norm(Q[:, None, :] - D[None, :, :], axis=-1)
assert dist_gram.shape == (3, 3)
assert dist_gram[0, 0] == 0.0
assert np.allclose(dist_gram, dist_exact, atol=1e-12)
```
**Complexity / Takeaway:** Gram expansion uses BLAS (`O(N M D)` compute, `O(NM)` memory instead of `O(NMD)` temporary tensor). Always clamp `sq_dist >= 0` to guard against `-1e-16` cancellation errors.
</details>

<details>
<summary>Click to expand Solution #9 (LayerNorm & BatchNorm)</summary>

```python
def layer_norm(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta

def batch_norm_train(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    running_mean: np.ndarray,
    running_var: np.ndarray,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = x.mean(axis=0, keepdims=True)
    var = x.var(axis=0, keepdims=True)
    out = gamma * (x - mu) / np.sqrt(var + eps) + beta
    new_rm = (1.0 - momentum) * running_mean + momentum * mu.squeeze(0)
    new_rv = (1.0 - momentum) * running_var + momentum * var.squeeze(0)
    return out, new_rm, new_rv

gamma, beta = np.ones(4), np.zeros(4)
ln_out = layer_norm(X, gamma, beta)
bn_out, rm, rv = batch_norm_train(X, gamma, beta, np.zeros(4), np.ones(4))

assert np.allclose(ln_out.mean(axis=-1), 0.0, atol=1e-6)
assert np.allclose(ln_out.var(axis=-1), 1.0, atol=1e-4)
assert np.allclose(bn_out.mean(axis=0), 0.0, atol=1e-6)
assert np.allclose(bn_out.var(axis=0), 1.0, atol=1e-4)
assert np.allclose(rm, 0.1 * X.mean(axis=0))
```
**Complexity / Takeaway:** `O(ND)`. Key distinction: LayerNorm is batch-size independent (`axis=-1`), whereas BatchNorm depends on batch statistics (`axis=0`) during training and uses running stats at inference.
</details>

<details>
<summary>Click to expand Solution #10 (Stratified Split Shuffle)</summary>

```python
def stratified_split(
    labels: np.ndarray,
    val_frac: float = 0.2,
    test_frac: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    local_rng = np.random.default_rng(seed)
    train_parts, val_parts, test_parts = [], [], []
    for cls in np.unique(labels):
        idx = local_rng.permutation(np.flatnonzero(labels == cls))
        n = len(idx)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        test_parts.append(idx[:n_test])
        val_parts.append(idx[n_test : n_test + n_val])
        train_parts.append(idx[n_test + n_val :])
    train_idx = local_rng.permutation(np.concatenate(train_parts))
    val_idx = local_rng.permutation(np.concatenate(val_parts))
    test_idx = local_rng.permutation(np.concatenate(test_parts))
    return train_idx, val_idx, test_idx

labels_100 = np.array([0] * 80 + [1] * 20)
tr, va, te = stratified_split(labels_100, 0.2, 0.2, seed=42)
assert (len(tr), len(va), len(te)) == (60, 20, 20)
assert np.array_equal(np.sort(np.concatenate([tr, va, te])), np.arange(100))
assert np.isclose(labels_100[tr].mean(), 0.2)
assert np.isclose(labels_100[va].mean(), 0.2)
assert np.isclose(labels_100[te].mean(), 0.2)
```
**Complexity / Takeaway:** `O(N)`. Using a local `np.random.default_rng(seed)` guarantees reproducibility without mutating global RNG state.
</details>

<details>
<summary>Click to expand Solution #11 (Vectorized Pairwise IoU)</summary>

```python
def box_iou(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])  # (N,)
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])  # (M,)

    lt = np.maximum(a[:, None, :2], b[None, :, :2])  # (N, M, 2)
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])  # (N, M, 2)
    wh = np.maximum(0.0, rb - lt)                    # (N, M, 2)
    inter = wh[..., 0] * wh[..., 1]                  # (N, M)

    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, eps)

iou = box_iou(boxes_a, boxes_b)
assert iou.shape == (4, 2)
assert np.isclose(iou[0, 0], 1.0)
assert np.isclose(iou[0, 1], 0.0)
assert np.isclose(iou[2, 1], 1.0)
assert np.isclose(iou[1, 0], 25.0 / 175.0)
```
**Complexity / Takeaway:** `O(NM)` vectorized with zero Python loops. Clamp both box widths/heights and intersection `wh` to `>= 0.0` to safely handle non-overlapping or inverted boxes.
</details>

<details>
<summary>Click to expand Solution #12 (Greedy NMS)</summary>

```python
def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> np.ndarray:
    order = np.argsort(scores, kind="mergesort")[::-1]
    keep: list[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        ious = box_iou(boxes[current : current + 1], boxes[rest])[0]
        order = rest[ious <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)

kept = nms(boxes_a, scores_a, iou_threshold=0.5)
assert np.array_equal(kept, np.array([2, 0, 1]))
```
**Complexity / Takeaway:** `O(N²)` worst case, very fast in practice for post-score-thresholded detections. For multi-class NMS, add a large class offset `cls * (boxes.max() + 1)` to coordinates before calling `nms` once.
</details>

---

## Self-Assessment Checklist

- [ ] Can explain when slicing creates a view vs a copy and when `ascontiguousarray` matters.
- [ ] Can use `axis`, `keepdims=True`, and broadcasting rules accurately without guesswork.
- [ ] Can write numerically stable `softmax`, `log_softmax`, zero-safe `cosine_similarity`, and `pairwise_l2`.
- [ ] Can implement LayerNorm/BatchNorm, stratified splits, vectorized IoU, and greedy NMS cleanly.

---

## Related Notes

- [Broadcasting](../02_NumPy/broadcasting.md) & [Reshaping & Dimensions](../02_NumPy/reshaping_and_dimensions.md) — shape rules, HWC↔CHW layout
- [Indexing & Slicing](../02_NumPy/indexing_and_slicing.md) — views vs copies, masking, fancy indexing
- [Aggregation & Statistics](../02_NumPy/aggregation_and_statistics.md) & [Linear Algebra](../02_NumPy/linear_algebra.md) — axis reductions, norms, dot products
- [Random Module](../02_NumPy/random_module.md) — reproducible `default_rng`
- [Array & Matrix Patterns](../08_Practical_Coding_Patterns/array_and_matrix_patterns.md) — vectorized ML/CV recipes
- [NumPy One-Page Cheatsheet](../10_Quick_Revision/numpy_one_page_cheatsheet.md) — quick syntax lookup
