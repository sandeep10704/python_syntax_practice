# Day 08 — Solutions (Broadcasting Rules, `newaxis`, Reshaping & Stacking)

> **Environment:** `pip install numpy>=2.0`

---

### Solution 1 — Channel-Wise ImageNet Normalization (HWC vs NCHW)

```python
import numpy as np

img_hwc = np.array([
    [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]],
    [[0.714, 0.680, 0.631], [0.000, 0.000, 0.000]],
], dtype=np.float32)  # (H=2, W=2, C=3)
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # (3,)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)   # (3,)
batch_nchw = np.broadcast_to(img_hwc.transpose(2, 0, 1)[None, ...], (4, 3, 2, 2)).copy()  # (4, 3, 2, 2)

norm_hwc = (img_hwc - mean) / std  # (2, 2, 3) float32
norm_nchw = (batch_nchw - mean[None, :, None, None]) / std[None, :, None, None]  # (4, 3, 2, 2) float32

print("norm_hwc dtype:", norm_hwc.dtype)
print(np.round(norm_hwc, 4))
print("norm_nchw shape:", norm_nchw.shape, "dtype:", norm_nchw.dtype)
print("all batch items match:", bool(np.allclose(norm_nchw, norm_hwc.transpose(2, 0, 1)[None, ...])))
```

**Output:**
```text
norm_hwc dtype: float32
[[[ 0.      0.      0.    ]
  [-1.1179 -1.0357 -0.8044]]

 [[ 1.      1.      1.    ]
  [-2.1179 -2.0357 -1.8044]]]
norm_nchw shape: (4, 3, 2, 2) dtype: float32
all batch items match: True
```

**Explanation:** NumPy broadcasts shapes from the right: `(2, 2, 3)` matches `(3,)` natively, while `(4, 3, 2, 2)` requires expanding `(3,)` to `(1, 3, 1, 1)` with `np.newaxis` (`None`).
**Memory/Speed Takeaway:** Zero memory replication for `mean`/`std` — broadcasting reads the same 12 bytes across the entire batch tensor.

---

### Solution 2 — Image Layout Conversion (`NHWC ↔ NCHW`) & Stride Audit

```python
import numpy as np

nhwc = np.arange(2 * 3 * 4 * 3, dtype=np.float32).reshape(2, 3, 4, 3)  # (N=2, H=3, W=4, C=3)
nchw = nhwc.transpose(0, 3, 1, 2)                                       # (N=2, C=3, H=3, W=4) view
nhwc_rt = nchw.transpose(0, 2, 3, 1)                                    # (N=2, H=3, W=4, C=3) view

print("nhwc:", nhwc.shape, nhwc.strides, "C_CONTIGUOUS:", nhwc.flags["C_CONTIGUOUS"])
print("nchw:", nchw.shape, nchw.strides, "C_CONTIGUOUS:", nchw.flags["C_CONTIGUOUS"],
      "shares:", np.shares_memory(nhwc, nchw))
print("rt:  ", nhwc_rt.shape, nhwc_rt.strides, "C_CONTIGUOUS:", nhwc_rt.flags["C_CONTIGUOUS"],
      "equal:", bool(np.array_equal(nhwc, nhwc_rt)))
```

**Output:**
```text
nhwc: (2, 3, 4, 3) (144, 48, 12, 4) C_CONTIGUOUS: True
nchw: (2, 3, 3, 4) (144, 4, 48, 12) C_CONTIGUOUS: False shares: True
rt:   (2, 3, 4, 3) (144, 48, 12, 4) C_CONTIGUOUS: True equal: True
```

**Explanation:** `transpose` simply reorders the `shape` and `strides` metadata tuples. Transposing back restores the exact original monotonic strides, so `C_CONTIGUOUS` returns to `True`.
**Memory/Speed Takeaway:** Converting layouts with `transpose` is O(1); only call `np.ascontiguousarray(nchw)` if downstream C/CUDA kernels require contiguous NCHW buffers.

---

### Solution 3 — Batching Samples with `np.stack`, `np.vstack` & `np.concatenate`

```python
import numpy as np

A = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)      # (2, 3)
B = np.array([[7, 8, 9], [10, 11, 12]], dtype=np.int64)   # (2, 3)
C = np.array([[13, 14, 15], [16, 17, 18]], dtype=np.int64)  # (2, 3)

stacked = np.stack([A, B, C], axis=0)          # (3, 2, 3)
vstacked = np.vstack([A, B, C])                # (6, 3) NumPy 2.x (not row_stack)
hconcat = np.concatenate([A, B, C], axis=1)    # (2, 9)

print("stacked shape:", stacked.shape, "\nsum axis=0:\n", stacked.sum(axis=0))
print("vstacked shape:", vstacked.shape, "col sums:", vstacked.sum(axis=0))
print("hconcat shape:", hconcat.shape, "row sums:", hconcat.sum(axis=1))
```

**Output:**
```text
stacked shape: (3, 2, 3) 
sum axis=0:
 [[21 24 27]
 [30 33 36]]
vstacked shape: (6, 3) col sums: [51 57 63]
hconcat shape: (2, 9) row sums: [72 99]
```

**Explanation:** `np.stack` creates a new batch dimension; `np.vstack` joins rows along axis 0 (replacing removed `np.row_stack` in NumPy 2.0); `np.concatenate(..., axis=1)` joins columns side by side.
**Memory/Speed Takeaway:** Never call `np.vstack`/`np.concatenate` inside a loop (O(N²) copying). Collect chunks in a Python list and combine once at the end (O(N)).

---

### Solution 4 — Feature Standardization (Z-Score) via `keepdims`

```python
import numpy as np

X = np.array([
    [1.0, 10.0, 100.0],
    [2.0, 20.0, 200.0],
    [3.0, 30.0, 300.0],
    [4.0, 40.0, 400.0],
], dtype=np.float64)  # (4, 3)

mu_col = X.mean(axis=0, keepdims=True)        # (1, 3)
sd_col = X.std(axis=0, ddof=0, keepdims=True) # (1, 3)
Z_col = (X - mu_col) / sd_col                 # (4, 3)

mu_row = X.mean(axis=1, keepdims=True)        # (4, 1)
sd_row = X.std(axis=1, ddof=0, keepdims=True) # (4, 1)
Z_row = (X - mu_row) / sd_row                 # (4, 3)

print("col means:", mu_col.ravel(), "col stds:", np.round(sd_col.ravel(), 4))
print("Z_col:\n", np.round(Z_col, 4))
print("Z_row:\n", np.round(Z_row, 4))
print("col check:", bool(np.allclose(Z_col.mean(axis=0), 0) and np.allclose(Z_col.std(axis=0), 1)))
print("row check:", bool(np.allclose(Z_row.mean(axis=1), 0) and np.allclose(Z_row.std(axis=1), 1)))
```

**Output:**
```text
col means: [  2.5  25.  250. ] col stds: [  1.118   11.1803 111.8034]
Z_col:
 [[-1.3416 -1.3416 -1.3416]
 [-0.4472 -0.4472 -0.4472]
 [ 0.4472  0.4472  0.4472]
 [ 1.3416  1.3416  1.3416]]
Z_row:
 [[-0.8054 -0.604   1.4094]
 [-0.8054 -0.604   1.4094]
 [-0.8054 -0.604   1.4094]
 [-0.8054 -0.604   1.4094]]
col check: True
row check: True
```

**Explanation:** `keepdims=True` keeps reduced axes as length `1`, ensuring axis-safe broadcasting for both `axis=0` and `axis=1` (even on square `(N, N)` matrices where a missing `keepdims=True` would silently broadcast along the wrong axis!).
**Memory/Speed Takeaway:** Always add an epsilon guard (`sd + 1e-8`) or `np.where(sd == 0, 1.0, sd)` in real pipelines to prevent `NaN` on constant features.

---

### Solution 5 — Vectorized Pairwise Difference & Squared Euclidean Distance Matrix

```python
import numpy as np

A = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 2.0]], dtype=np.float64)                    # (M=3, D=2)
B = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0], [1.0, 1.0]], dtype=np.float64)        # (N=4, D=2)

diff = A[:, None, :] - B[None, :, :]    # (3, 4, 2)
dist2 = np.sum(diff ** 2, axis=-1)      # (3, 4)

dist2_expanded = (
    np.sum(A ** 2, axis=1, keepdims=True)       # (3, 1)
    + np.sum(B ** 2, axis=1)[None, :]           # (1, 4)
    - 2.0 * (A @ B.T)                           # (3, 4)
)

print("diff shape:", diff.shape)
print("dist2:\n", dist2)
print("matches expanded:", bool(np.allclose(dist2, dist2_expanded)))
```

**Output:**
```text
diff shape: (3, 4, 2)
dist2:
 [[ 0.  9. 16.  2.]
 [25. 16.  9. 13.]
 [ 5.  8.  5.  1.]]
matches expanded: True
```

**Explanation:** Inserting singleton axes turns `(3, 2)` and `(4, 2)` into `(3, 1, 2)` and `(1, 4, 2)`, broadcasting cleanly to `(3, 4, 2)`.
**Memory/Speed Takeaway:** For high-dimensional embeddings (`M, N = 10_000, D = 512`), `diff` would allocate `~400 GB`. Use the expanded BLAS identity (clamping tiny negative float errors with `np.maximum(..., 0.0)`) — only `800 MB`!

---

### Solution 6 — 2D Batch Normalization Forward Pass (NCHW Inference)

```python
import numpy as np

X = np.arange(2 * 2 * 2 * 2, dtype=np.float64).reshape(2, 2, 2, 2)  # (N=2, C=2, H=2, W=2)
gamma = np.array([2.0, 0.5], dtype=np.float64)                       # (2,)
beta = np.array([1.0, -1.0], dtype=np.float64)                       # (2,)
running_mean = np.array([4.0, 8.0], dtype=np.float64)                # (2,)
running_var = np.array([4.0, 16.0], dtype=np.float64)                # (2,)
eps = 1e-5

c_view = lambda a: a.reshape(1, -1, 1, 1)  # (1, C, 1, 1)
Y = c_view(gamma) * (X - c_view(running_mean)) / np.sqrt(c_view(running_var) + eps) + c_view(beta)  # (2, 2, 2, 2)

print("Y shape:", Y.shape)
print("Y[0, 0]:\n", np.round(Y[0, 0], 4))
print("Y[0, 1]:\n", np.round(Y[0, 1], 4))
print("Y[1, 0]:\n", np.round(Y[1, 0], 4))
print("Y[1, 1]:\n", np.round(Y[1, 1], 4))
```

**Output:**
```text
Y shape: (2, 2, 2, 2)
Y[0, 0]:
 [[-3. -2.]
 [-1.  0.]]
Y[0, 1]:
 [[-1.5   -1.375]
 [-1.25  -1.125]]
Y[1, 0]:
 [[5. 6.]
 [7. 8.]]
Y[1, 1]:
 [[-0.5   -0.375]
 [-0.25  -0.125]]
```

**Explanation:** In inference mode, BatchNorm2d is a pure per-channel affine transform using frozen running statistics.
**Memory/Speed Takeaway:** At deployment time, BatchNorm is commonly **fused** into the preceding `Conv2d` weights (`scale = gamma / sqrt(var + eps)`), removing the entire BN kernel from inference!

---

### Solution 7 — Temperature-Scaled Biased Logits & `np.broadcast_to` Read-Only View

```python
import numpy as np

logits = np.array([[2.0, 4.0, 6.0], [1.0, 3.0, 5.0]], dtype=np.float64)  # (2, 3)
bias = np.array([[0.5, -0.5, 1.0]], dtype=np.float64)                     # (1, 3)
temp = np.array([[2.0], [0.5]], dtype=np.float64)                         # (2, 1)
row = np.array([10, 20, 30, 40], dtype=np.int64)                          # (4,)

scaled = (logits + bias) / temp                # (2, 3)
b = np.broadcast_to(row, (3, 4))               # (3, 4) read-only zero-stride view

try:
    b[0, 0] = 99
    write_failed = False
except ValueError:
    write_failed = True

print("scaled:\n", scaled)
print("b shape:", b.shape, "strides:", b.strides)
print("WRITEABLE:", b.flags["WRITEABLE"], "shares_memory:", np.shares_memory(row, b))
print("write raised ValueError:", write_failed)
```

**Output:**
```text
scaled:
 [[ 1.25  1.75  3.5 ]
 [ 3.    5.   12.  ]]
b shape: (3, 4) strides: (0, 8)
WRITEABLE: False shares_memory: True
write raised ValueError: True
```

**Explanation:** `bias (1, 3)` stretches vertically while `temp (2, 1)` stretches horizontally. `np.broadcast_to` constructs the `(3, 4)` view purely by setting axis 0's stride to `0` — pointing every row to the same memory addresses.
**Memory/Speed Takeaway:** `np.broadcast_to` uses `32` bytes total regardless of whether the target shape is `(3, 4)` or `(1_000_000, 4)` (unlike `np.tile`, which allocates full memory).

---

### Solution 8 — Non-Overlapping Vision Transformer (ViT) Patch Extraction

```python
import numpy as np

img = np.arange(1 * 3 * 4 * 4, dtype=np.int64).reshape(1, 3, 4, 4)  # (B=1, C=3, H=4, W=4)
B, C, H, W = img.shape
P = 2
gh, gw = H // P, W // P

patches = (
    img.reshape(B, C, gh, P, gw, P)          # (1, 3, 2, 2, 2, 2) view
       .transpose(0, 2, 4, 1, 3, 5)          # (1, 2, 2, 3, 2, 2) -> (B, gh, gw, C, P, P)
       .reshape(B, gh * gw, C * P * P)       # (1, 4, 12) copy to pack patches
)

print("patches shape:", patches.shape)
for i in range(gh * gw):
    print(f"patch {i}:", patches[0, i])
```

**Output:**
```text
patches shape: (1, 4, 12)
patch 0: [ 0  1  4  5 16 17 20 21 32 33 36 37]
patch 1: [ 2  3  6  7 18 19 22 23 34 35 38 39]
patch 2: [ 8  9 12 13 24 25 28 29 40 41 44 45]
patch 3: [10 11 14 15 26 27 30 31 42 43 46 47]
```

**Explanation:** Factoring `H = gh * P` and `W = gw * P` separates coarse patch grid coordinates `(gh, gw)` from local patch coordinates `(P, P)`. Moving `(gh, gw)` together before `(C, P, P)` lets the final `.reshape` flatten patches cleanly without loops.
**Memory/Speed Takeaway:** Equivalent to `torch.nn.functional.unfold` for non-overlapping ViT patches — one contiguous copy instead of `gh * gw` slice calls.

---

### Solution 9 — Multi-Head Attention Tensor Reshape & Attention Scores

```python
import numpy as np

X = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)  # (B=2, T=3, D=4)
B, T, D = X.shape
H = 2
d_k = D // H

X_mh = X.reshape(B, T, H, d_k).transpose(0, 2, 1, 3)         # (B=2, H=2, T=3, d_k=2)
scores = (X_mh @ X_mh.swapaxes(-1, -2)) / np.sqrt(d_k)       # (B=2, H=2, T=3, T=3)
X_merged = X_mh.transpose(0, 2, 1, 3).reshape(B, T, D)       # (B=2, T=3, D=4)

print("X_mh shape:", X_mh.shape)
print("X_mh[0, 0]:\n", X_mh[0, 0])
print("scores shape:", scores.shape)
print("scores[0, 0]:\n", np.round(scores[0, 0], 4))
print("round-trip equal:", bool(np.array_equal(X_merged, X)))
```

**Output:**
```text
X_mh shape: (2, 2, 3, 2)
X_mh[0, 0]:
 [[0. 1.]
 [4. 5.]
 [8. 9.]]
scores shape: (2, 2, 3, 3)
scores[0, 0]:
 [[  0.7071   3.5355   6.364 ]
 [  3.5355  28.9914  54.4472]
 [  6.364   54.4472 102.5305]]
round-trip equal: True
```

**Explanation:** Notice you must **NOT** reshape `(B, T, D)` straight to `(B, H, T, d_k)` — that mixes tokens with head dimensions! Always split `D` into `(H, d_k)` first, then swap `T` and `H`.
**Memory/Speed Takeaway:** NumPy's `@` operator treats leading `(B, H)` axes as batched matrix multiplies, dispatching directly to optimized BLAS kernels per `(T, d_k) @ (d_k, T)` pair.

---

### Solution 10 — Overlapping 2×2 Sliding Windows & Valid Pooling

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

fm = np.arange(16, dtype=np.int64).reshape(4, 4)        # (H=4, W=4)
windows = sliding_window_view(fm, window_shape=(2, 2))  # (3, 3, 2, 2) read-only view

sum_pool = windows.sum(axis=(-2, -1))                   # (3, 3)
max_pool = windows.max(axis=(-2, -1))                   # (3, 3)

print("windows shape:", windows.shape)
print("shares_memory:", np.shares_memory(fm, windows),
      "WRITEABLE:", windows.flags["WRITEABLE"])
print("sum_pool:\n", sum_pool)
print("max_pool:\n", max_pool)
```

**Output:**
```text
windows shape: (3, 3, 2, 2)
shares_memory: True WRITEABLE: False
sum_pool:
 [[10 14 18]
 [26 30 34]
 [42 46 50]]
max_pool:
 [[ 5  6  7]
 [ 9 10 11]
 [13 14 15]]
```

**Explanation:** `sliding_window_view` sets overlapping strides `(32, 8, 32, 8)` so all 9 windows reference the original `16` integers without duplication. Reducing over `(-2, -1)` pools every window simultaneously.
**Memory/Speed Takeaway:** Zero-copy window creation avoids im2col memory blowup; for stride > 1 pooling, simply slice `windows[::s, ::s]` before reducing.

---

[← Back to Day 08 Problems](../day_08.md) | [Next: Day 09 Solutions →](./day_09_solutions.md)
