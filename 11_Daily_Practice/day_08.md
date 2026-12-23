# Day 08 — Broadcasting Rules, `newaxis`, Reshaping & Stacking

> **Environment:** `pip install numpy>=2.0`

**Difficulty Mix:** 3 Easy / 4 Medium / 3 Advanced | **Focus:** ImageNet normalization, HWC↔CHW & NHWC↔NCHW, stacking, z-score standardization, pairwise distances, BatchNorm, `broadcast_to`, ViT patchification, multi-head attention reshape, `sliding_window_view`.

---

### Problem 1 (Easy) — Channel-Wise ImageNet Normalization (HWC vs NCHW)

Normalize a `(2, 2, 3)` HWC `float32` image using ImageNet per-channel `mean` and `std` of shape `(3,)`, and verify how to align the same `(3,)` stats to normalize a `(4, 3, 2, 2)` NCHW batch without loops or tiling.

**Input:**
```python
import numpy as np

img_hwc = np.array([
    [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]],
    [[0.714, 0.680, 0.631], [0.000, 0.000, 0.000]],
], dtype=np.float32)
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
batch_nchw = np.broadcast_to(img_hwc.transpose(2, 0, 1)[None, ...], (4, 3, 2, 2)).copy()
```

**Expected Output:**
- `norm_hwc` (shape `(2, 2, 3)`, `float32`, rounded to 4 decimals):
  ```
  [[[ 0.    ,  0.    ,  0.    ],
    [-1.1179, -1.0357, -0.8044]],
   [[ 1.    ,  1.    ,  1.    ],
    [-2.1179, -2.0357, -1.8044]]]
  ```
- `norm_nchw` has shape `(4, 3, 2, 2)`, dtype `float32`, and `norm_nchw[i]` equals `norm_hwc.transpose(2, 0, 1)` for every `i in 0..3`.

**Constraints:**
- No Python loops, no `np.tile`, no `np.repeat`.
- Use trailing alignment for HWC and `np.newaxis` / `None` (or `reshape(1, 3, 1, 1)`) for NCHW.
- Preserve `float32` dtype.

<details><summary>Hint</summary>
For HWC `(H, W, C)`, `(3,)` aligns automatically with the last axis. For NCHW `(N, C, H, W)`, expand to `(1, 3, 1, 1)` using `mean[None, :, None, None]` or `mean[:, None, None]`.
</details>

---

### Problem 2 (Easy) — Image Layout Conversion (`NHWC ↔ NCHW`) & Stride Audit

Convert a `(2, 3, 4, 3)` `float32` NHWC batch to NCHW `(2, 3, 3, 4)` using `np.transpose`, inspect strides and contiguity, and convert back to NHWC confirming exact round-trip equality.

**Input:**
```python
import numpy as np

nhwc = np.arange(2 * 3 * 4 * 3, dtype=np.float32).reshape(2, 3, 4, 3)
```

**Expected Output:**
- Original `nhwc`: `shape=(2, 3, 4, 3)`, `strides=(144, 48, 12, 4)`, `C_CONTIGUOUS=True`
- Converted `nchw`: `shape=(2, 3, 3, 4)`, `strides=(144, 4, 48, 12)`, `C_CONTIGUOUS=False`, `np.shares_memory(nhwc, nchw)=True`
- Round-trip `nhwc_rt`: `shape=(2, 3, 4, 3)`, `strides=(144, 48, 12, 4)`, `C_CONTIGUOUS=True`, `np.array_equal(nhwc, nhwc_rt)=True`

**Constraints:**
- Use `np.transpose` (no copies created during layout conversion).
- Verify `strides`, `flags["C_CONTIGUOUS"]`, and `np.shares_memory`.

<details><summary>Hint</summary>
Map NHWC axes `(0, 1, 2, 3)` → NCHW `(0, 3, 1, 2)`, and invert with `(0, 2, 3, 1)`. Transposing permutes shape and strides in O(1) without moving bytes.
</details>

---

### Problem 3 (Easy) — Batching Samples with `np.stack`, `np.vstack` & `np.concatenate`

Given three `(2, 3)` feature matrices `A`, `B`, `C`, combine them into: (a) a `(3, 2, 3)` batch tensor (`np.stack`), (b) a `(6, 3)` vertically stacked matrix (`np.vstack`), and (c) a `(2, 9)` horizontally concatenated matrix (`np.concatenate`).

**Input:**
```python
import numpy as np

A = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
B = np.array([[7, 8, 9], [10, 11, 12]], dtype=np.int64)
C = np.array([[13, 14, 15], [16, 17, 18]], dtype=np.int64)
```

**Expected Output:**
- `stacked.shape == (3, 2, 3)`, `stacked.sum(axis=0)`:
  ```
  [[21, 24, 27],
   [30, 33, 36]]
  ```
- `vstacked.shape == (6, 3)`, `vstacked.sum(axis=0)`: `[51, 57, 63]`
- `hconcat.shape == (2, 9)`, `hconcat.sum(axis=1)`: `[72, 99]`

**Constraints:**
- Use **`np.vstack`** (NumPy 2.x — do NOT use removed `np.row_stack`!).
- No Python loops.

<details><summary>Hint</summary>
`np.stack` inserts a **new** axis (`axis=0` default); `np.vstack` and `np.concatenate` join along an **existing** axis.
</details>

---

### Problem 4 (Medium) — Feature Standardization (Z-Score) via `keepdims`

Given a `(4, 3)` feature matrix (4 samples, 3 features on different scales: `1s`, `10s`, `100s`), standardize it using population std (`ddof=0`): (a) column-wise (`axis=0`) so each feature has mean `0` and std `1`, and (b) row-wise (`axis=1`) using `keepdims=True`.

**Input:**
```python
import numpy as np

X = np.array([
    [1.0, 10.0, 100.0],
    [2.0, 20.0, 200.0],
    [3.0, 30.0, 300.0],
    [4.0, 40.0, 400.0],
], dtype=np.float64)
```

**Expected Output:**
- Column means: `[2.5, 25.0, 250.0]`, column stds (rounded 4 dec): `[1.118, 11.1803, 111.8034]`
- `Z_col` (rounded to 4 decimals):
  ```
  [[-1.3416, -1.3416, -1.3416],
   [-0.4472, -0.4472, -0.4472],
   [ 0.4472,  0.4472,  0.4472],
   [ 1.3416,  1.3416,  1.3416]]
  ```
- `Z_row` (rounded to 4 decimals): every row equals `[-0.8054, -0.604, 1.4094]`
- `np.allclose(Z_col.mean(axis=0), 0)` and `np.allclose(Z_col.std(axis=0), 1)` are `True`; same along `axis=1` for `Z_row`.

**Constraints:**
- No Python loops.
- Always pass `keepdims=True` so row-wise reduction `(4, 1)` broadcasts cleanly against `(4, 3)` (without accidentally broadcasting across the wrong axis!).

<details><summary>Hint</summary>
Without `keepdims=True`, `X.mean(axis=1)` has shape `(4,)`, which fails to broadcast with `(4, 3)`. Use `keepdims=True` to get `(4, 1)`.
</details>

---

### Problem 5 (Medium) — Vectorized Pairwise Difference & Squared Euclidean Distance Matrix

Given query points `A` of shape `(3, 2)` and key points `B` of shape `(4, 2)`, compute the `(3, 4, 2)` pairwise difference tensor `diff = A - B` and the `(3, 4)` squared Euclidean distance matrix via broadcasting. Cross-check against the expanded identity `||a||^2 + ||b||^2 - 2 a·b`.

**Input:**
```python
import numpy as np

A = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 2.0]], dtype=np.float64)
B = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0], [1.0, 1.0]], dtype=np.float64)
```

**Expected Output:**
- `diff.shape == (3, 4, 2)`
- `dist2` (shape `(3, 4)`, `float64`):
  ```
  [[ 0.,  9., 16.,  2.],
   [25., 16.,  9., 13.],
   [ 5.,  8.,  5.,  1.]]
  ```
- `np.allclose(dist2, dist2_expanded)` → `True`

**Constraints:**
- No Python loops and no `scipy.spatial.distance`.
- Use `A[:, None, :] - B[None, :, :]` for `diff`, and matrix multiplication (`@`) for the expanded identity check.

<details><summary>Hint</summary>
For the expanded identity: `(A**2).sum(axis=1, keepdims=True) + (B**2).sum(axis=1)[None, :] - 2.0 * (A @ B.T)`.
</details>

---

### Problem 6 (Medium) — 2D Batch Normalization Forward Pass (NCHW Inference)

Implement inference-mode BatchNorm2d on an NCHW tensor `X` of shape `(2, 2, 2, 2)` using per-channel affine parameters `gamma`, `beta`, `running_mean`, and `running_var` (each shape `(2,)`) and `eps=1e-5`:
$$y = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta$$

**Input:**
```python
import numpy as np

X = np.arange(2 * 2 * 2 * 2, dtype=np.float64).reshape(2, 2, 2, 2)
gamma = np.array([2.0, 0.5], dtype=np.float64)
beta = np.array([1.0, -1.0], dtype=np.float64)
running_mean = np.array([4.0, 8.0], dtype=np.float64)
running_var = np.array([4.0, 16.0], dtype=np.float64)
eps = 1e-5
```

**Expected Output:**
- `Y.shape == (2, 2, 2, 2)`, rounded to 4 decimals:
  - `Y[0, 0]`: `[[-3.0, -2.0], [-1.0, 0.0]]`
  - `Y[0, 1]`: `[[-1.5, -1.375], [-1.25, -1.125]]`
  - `Y[1, 0]`: `[[5.0, 6.0], [7.0, 8.0]]`
  - `Y[1, 1]`: `[[-0.5, -0.375], [-0.25, -0.125]]`

**Constraints:**
- No Python loops.
- Reshape channel stats to `(1, C, 1, 1)` (or use `[:, None, None]`) for clean NCHW broadcasting.

<details><summary>Hint</summary>
Define a small helper `view_c = lambda v: v.reshape(1, -1, 1, 1)` (or index `v[None, :, None, None]`) so every parameter broadcasts cleanly along `N, H, W`.
</details>

---

### Problem 7 (Medium) — Temperature-Scaled Biased Logits & `np.broadcast_to` Read-Only View

Compute `(logits + bias) / temp` where `logits` is `(2, 3)`, `bias` is `(1, 3)`, and `temp` is `(2, 1)`. Separately, broadcast a 1D row `[10, 20, 30, 40]` to shape `(3, 4)` using `np.broadcast_to` and verify it is a zero-copy, read-only view with stride `0` along axis `0`.

**Input:**
```python
import numpy as np

logits = np.array([[2.0, 4.0, 6.0], [1.0, 3.0, 5.0]], dtype=np.float64)
bias = np.array([[0.5, -0.5, 1.0]], dtype=np.float64)
temp = np.array([[2.0], [0.5]], dtype=np.float64)
row = np.array([10, 20, 30, 40], dtype=np.int64)
```

**Expected Output:**
- `scaled` (shape `(2, 3)`):
  ```
  [[ 1.25,  1.75,  3.5 ],
   [ 3.  ,  5.  , 12.  ]]
  ```
- `b = np.broadcast_to(row, (3, 4))`:
  - `b.shape == (3, 4)`
  - `b.strides == (0, 8)`
  - `b.flags["WRITEABLE"] == False`
  - `np.shares_memory(row, b) == True`

**Constraints:**
- No Python loops, no `np.tile`.
- Verify `WRITEABLE` is `False` (and optionally catch `ValueError` on attempted write `b[0, 0] = 99`).

<details><summary>Hint</summary>
A stride of `0` along axis 0 means every row points to the exact same 4 integers in memory, so NumPy marks the view read-only to prevent aliasing bugs during mutation.
</details>

---

### Problem 8 (Advanced) — Non-Overlapping Vision Transformer (ViT) Patch Extraction

Split an NCHW image tensor `(B=1, C=3, H=4, W=4)` into non-overlapping `2×2` patches flattened per patch as `(B, num_patches, C * P * P) = (1, 4, 12)` in row-major patch order `(top-left, top-right, bottom-left, bottom-right)`, with channel-major order `(C, P, P)` inside each patch.

**Input:**
```python
import numpy as np

img = np.arange(1 * 3 * 4 * 4, dtype=np.int64).reshape(1, 3, 4, 4)
B, C, H, W = img.shape
P = 2
```

**Expected Output:**
- `patches.shape == (1, 4, 12)`
- `patches[0, 0]`: `[0, 1, 4, 5, 16, 17, 20, 21, 32, 33, 36, 37]`
- `patches[0, 1]`: `[2, 3, 6, 7, 18, 19, 22, 23, 34, 35, 38, 39]`
- `patches[0, 2]`: `[8, 9, 12, 13, 24, 25, 28, 29, 40, 41, 44, 45]`
- `patches[0, 3]`: `[10, 11, 14, 15, 26, 27, 30, 31, 42, 43, 46, 47]`

**Constraints:**
- Pure `reshape` + `transpose` only (no loops, no `sliding_window_view`, no `np.concatenate`).

<details><summary>Hint</summary>
Reshape `(B, C, H, W)` → `(B, C, H//P, P, W//P, P)`, transpose axes to `(0, 2, 4, 1, 3, 5)` so `(gh, gw)` come before `(C, P, P)`, then reshape to `(B, (H//P)*(W//P), C*P*P)`.
</details>

---

### Problem 9 (Advanced) — Multi-Head Attention Tensor Reshape & Attention Scores

Given token embeddings `X` of shape `(B=2, T=3, D=4)` and `H=2` attention heads (`d_k = D // H = 2`), split into multi-head layout `(B, H, T, d_k)`, compute scaled dot-product self-attention scores `S = (X_mh @ X_mh.swapaxes(-1, -2)) / sqrt(d_k)` of shape `(2, 2, 3, 3)`, and merge heads back to `(2, 3, 4)` verifying exact round-trip equality.

**Input:**
```python
import numpy as np

X = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
B, T, D = X.shape
H = 2
d_k = D // H
```

**Expected Output:**
- `X_mh.shape == (2, 2, 3, 2)`
- `X_mh[0, 0]`: `[[0.0, 1.0], [4.0, 5.0], [8.0, 9.0]]`
- `scores.shape == (2, 2, 3, 3)`, `scores[0, 0]` (rounded to 4 decimals):
  ```
  [[  0.7071,   3.5355,   6.364 ],
   [  3.5355,  28.9914,  54.4472],
   [  6.364 ,  54.4472, 102.5305]]
  ```
- Merged `X_merged.shape == (2, 3, 4)`, `np.array_equal(X_merged, X)` → `True`

**Constraints:**
- No Python loops.
- Use `reshape` + `transpose` (or `swapaxes`) and batched `@`.

<details><summary>Hint</summary>
Split: `X.reshape(B, T, H, d_k).transpose(0, 2, 1, 3)`. Merge: `X_mh.transpose(0, 2, 1, 3).reshape(B, T, D)`.
</details>

---

### Problem 10 (Advanced) — Overlapping 2×2 Sliding Windows & Valid Pooling

Extract all overlapping `2×2` windows (stride `1`) from a `(4, 4)` feature map using `np.lib.stride_tricks.sliding_window_view`. Verify it is a zero-copy, read-only view of shape `(3, 3, 2, 2)`, then compute valid 2×2 **sum-pooling** and **max-pooling** in a single vectorized reduction each.

**Input:**
```python
import numpy as np

fm = np.arange(16, dtype=np.int64).reshape(4, 4)
```

**Expected Output:**
- `windows.shape == (3, 3, 2, 2)`
- `np.shares_memory(fm, windows) == True`, `windows.flags["WRITEABLE"] == False`
- `sum_pool` (shape `(3, 3)`):
  ```
  [[10, 14, 18],
   [26, 30, 34],
   [42, 46, 50]]
  ```
- `max_pool` (shape `(3, 3)`):
  ```
  [[ 5,  6,  7],
   [ 9, 10, 11],
   [13, 14, 15]]
  ```

**Constraints:**
- Use `np.lib.stride_tricks.sliding_window_view` (do NOT call `as_strided` manually or loop over positions).
- Reduce over the trailing window axes `(-2, -1)`.

<details><summary>Hint</summary>
`windows = np.lib.stride_tricks.sliding_window_view(fm, (2, 2))` returns a safe, read-only view of shape `(3, 3, 2, 2)`. Call `.sum(axis=(-2, -1))` and `.max(axis=(-2, -1))`.
</details>

---

[← Previous: Day 07](./day_07.md) | [Check Solutions](./solutions/day_08_solutions.md) | [Next: Day 09 →](./day_09.md)
