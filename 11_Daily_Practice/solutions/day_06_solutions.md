# Day 06 — Solutions (Array Creation, Dtypes, Shapes, Views vs Copies & Basic Slicing)

> **Environment:** `pip install numpy>=2.0`

---

### Solution 1 — Zero-Copy Conversion & Batch Memory Budget

```python
import numpy as np

shape = (16, 224, 224, 3)  # (B, H, W, C)
n_elem = int(np.prod(shape))
base_f32 = np.zeros((2, 3), dtype=np.float32)  # (2, 3)
base_u8 = np.zeros((2, 3), dtype=np.uint8)     # (2, 3)

budgets = {
    dt.__name__: (n_elem * np.dtype(dt).itemsize,
                  round(n_elem * np.dtype(dt).itemsize / (1024 ** 2), 4))
    for dt in (np.uint8, np.float16, np.float32)
}

same_dtype_view = np.asarray(base_f32, dtype=np.float32)  # (2, 3) float32
assert np.shares_memory(base_f32, same_dtype_view) is True

try:
    np.array(base_u8, dtype=np.float32, copy=False)
    raised = False
except ValueError:
    raised = True

print("n_elem:", n_elem)
print("budgets (bytes, MiB):", budgets)
print("shares_memory(f32):", np.shares_memory(base_f32, same_dtype_view))
print("copy=False raised ValueError:", raised)
```

**Output:**
```text
n_elem: 2408448
budgets (bytes, MiB): {'uint8': (2408448, 2.2969), 'float16': (4816896, 4.5938), 'float32': (9633792, 9.1875)}
shares_memory(f32): True
copy=False raised ValueError: True
```

**Explanation:** Computing `n_elem * itemsize` avoids materializing multi-megabyte arrays for planning. In NumPy 2.x, `copy=False` is strict and raises `ValueError` instead of silently allocating when a dtype cast is required.
**Memory/Speed Takeaway:** Switching inference activations from `float32` to `float16` halves memory bandwidth (4.59 MiB vs 9.19 MiB), and storing images in `uint8` saves 4× RAM until batch normalization on-device.

---

### Solution 2 — Warmup + Log-Spaced Learning-Rate Schedule Grid

```python
import numpy as np

lr_min_warmup = 0.0
lr_peak = 1e-3
lr_final = 1e-5
n_warmup = 5
n_decay = 5

warmup = np.linspace(lr_min_warmup, lr_peak, n_warmup, dtype=np.float64)  # (5,)
decay = np.logspace(np.log10(lr_peak), np.log10(lr_final), n_decay, dtype=np.float64)  # (5,)
schedule = np.concatenate([warmup, decay[1:]])  # (9,)

print("warmup:", warmup)
print("decay (rounded):", np.round(decay, 6))
print("decay (sci):", [f"{v:.6e}" for v in decay])
print("schedule shape:", schedule.shape, "dtype:", schedule.dtype)
```

**Output:**
```text
warmup: [0.      0.00025 0.0005  0.00075 0.001  ]
decay (rounded): [1.00e-03 3.16e-04 1.00e-04 3.20e-05 1.00e-05]
decay (sci): ['1.000000e-03', '3.162278e-04', '1.000000e-04', '3.162278e-05', '1.000000e-05']
schedule shape: (9,) dtype: float64
```

**Explanation:** `np.linspace` generates evenly spaced additive steps; `np.logspace` generates evenly spaced multiplicative steps in base 10. Dropping `decay[0]` avoids duplicating the peak LR at the phase boundary.
**Memory/Speed Takeaway:** `decay[1:]` is a zero-copy view; `np.concatenate` performs a single allocation for the final `(9,)` schedule.

---

### Solution 3 — BGR ↔ RGB Swap & Geometric Flips as Zero-Copy Views

```python
import numpy as np

img = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)  # (H=4, W=4, C=3)

rgb = img[..., ::-1]     # (4, 4, 3) view, negative channel stride
hflip = img[:, ::-1, :]  # (4, 4, 3) view, negative width stride
vflip = img[::-1, :, :]  # (4, 4, 3) view, negative height stride

for name, view in (("rgb", rgb), ("hflip", hflip), ("vflip", vflip)):
    print(name, "pixel[0,0]:", view[0, 0], "strides:", view.strides,
          "shares_memory:", np.shares_memory(img, view))
```

**Output:**
```text
rgb pixel[0,0]: [2 1 0] strides: (12, 3, -1) shares_memory: True
hflip pixel[0,0]: [ 9 10 11] strides: (12, -3, 1) shares_memory: True
vflip pixel[0,0]: [36 37 38] strides: (-12, 3, 1) shares_memory: True
```

**Explanation:** Basic slices with step `-1` flip the sign of the corresponding axis stride and adjust the base pointer to the end of that axis, without moving any pixel bytes.
**Memory/Speed Takeaway:** O(1) time and O(1) memory — though note that some C/PyTorch extensions (e.g., `torch.from_numpy`) reject negative strides and require `.copy()` or `np.ascontiguousarray()`.

---

### Solution 4 — Deterministic Checkerboard Calibration Pattern

```python
import numpy as np

size = 8
board = np.zeros((size, size), dtype=np.uint8)  # (8, 8)
board[0::2, 1::2] = 255
board[1::2, 0::2] = 255

white_count = int(np.count_nonzero(board))
total_sum = int(board.sum())

print("shape:", board.shape, "dtype:", board.dtype)
print("row 0:", board[0])
print("row 1:", board[1])
print("white_count:", white_count, "sum:", total_sum)
```

**Output:**
```text
shape: (8, 8) dtype: uint8
row 0: [  0 255   0 255   0 255   0 255]
row 1: [255   0 255   0 255   0 255   0]
white_count: 32 sum: 8160
```

**Explanation:** Even rows get white on odd columns, odd rows get white on even columns — covering `(size * size) // 2 = 32` white pixels in two vectorized strided writes.
**Memory/Speed Takeaway:** Zero temporary arrays created, unlike `np.tile` or `np.indices`, keeping peak memory equal to the output array itself (`64` bytes).

---

### Solution 5 — `uint8` Overflow Trap & Safe Image Normalization (NEP 50)

```python
import numpy as np

img = np.array([
    [[240, 250, 255], [0, 128, 200], [100, 235, 245]],
    [[254, 15, 236], [51, 102, 153], [204, 255, 127]],
], dtype=np.uint8)  # (2, 3, 3)

wrapped = img + 20                                  # (2, 3, 3) uint8 — wraps mod 256!
norm = img.astype(np.float32) / 255.0               # (2, 3, 3) float32 (NEP 50)
centered = norm * 2.0 - 1.0                         # (2, 3, 3) float32 (NEP 50)

print("wrapped dtype:", wrapped.dtype)
print(wrapped)
print("norm dtype:", norm.dtype)
print(np.round(norm, 4))
print("centered dtype:", centered.dtype, "min/max:", centered.min(), centered.max())
```

**Output:**
```text
wrapped dtype: uint8
[[[  4  14  19]
  [ 20 148 220]
  [120 255   9]]

 [[ 18  35   0]
  [ 71 122 173]
  [224  19 147]]]
norm dtype: float32
[[[0.9412 0.9804 1.    ]
  [0.     0.502  0.7843]
  [0.3922 0.9216 0.9608]]

 [[0.9961 0.0588 0.9255]
  [0.2    0.4    0.6   ]
  [0.8    1.     0.498 ]]]
centered dtype: float32 min/max: -1.0 1.0
```

**Explanation:** Under NEP 50 (NumPy 2.x), Python scalar literals (`20`, `255.0`, `2.0`, `1.0`) defer to the array's dtype. That silently wraps `uint8` overflow (`250 + 20 == 14`) while helpfully preventing accidental `float32 -> float64` upcasting in deep-learning pipelines.
**Memory/Speed Takeaway:** Preserving `float32` cuts memory traffic and doubles SIMD throughput compared to accidental `float64` promotion.

---

### Solution 6 — Multi-Object ROI Crop & View-Mutation Safety

```python
import numpy as np

feat = np.arange(36, dtype=np.int32).reshape(6, 6)  # (6, 6)
initial_roi = feat[1:4, 2:5]                        # (3, 3) view
print("initial_roi:\n", initial_roi)
print("initial_roi sum:", int(initial_roi.sum()))

safe_roi = feat[1:4, 2:5].copy()                    # (3, 3) independent copy
safe_roi[:] = -1
print("safe shares_memory:", np.shares_memory(feat, safe_roi))
print("feat roi sum after safe edit:", int(feat[1:4, 2:5].sum()))

view_roi = feat[1:4, 2:5]                           # (3, 3) view
view_roi[1, 1] = 999
print("view shares_memory:", np.shares_memory(feat, view_roi))
print("feat[2, 3]:", int(feat[2, 3]))
```

**Output:**
```text
initial_roi:
 [[ 8  9 10]
 [14 15 16]
 [20 21 22]]
initial_roi sum: 135
safe shares_memory: False
feat roi sum after safe edit: 135
view shares_memory: True
feat[2, 3]: 999
```

**Explanation:** Slicing a 2D array along contiguous ranges returns a view pointing into the parent buffer, so `view_roi[1, 1] = 999` writes directly to `feat[2, 3]`. Calling `.copy()` detaches the ROI into its own contiguous buffer.
**Memory/Speed Takeaway:** Read-only ROI inspection should stay a view (zero copy); mutating augmentation pipelines must `.copy()` once per crop to avoid subtle training-data corruption.

---

### Solution 7 — Zero-Border Canvas Padding via Slice Insertion

```python
import numpy as np

patch = np.arange(1, 13, dtype=np.float32).reshape(3, 4)  # (H=3, W=4)
border = 2
H, W = patch.shape

canvas = np.zeros((H + 2 * border, W + 2 * border), dtype=patch.dtype)  # (7, 8)
canvas[border:border + H, border:border + W] = patch

print("shape:", canvas.shape, "dtype:", canvas.dtype, "strides:", canvas.strides)
print("sum:", float(canvas.sum()), "mean:", round(float(canvas.mean()), 4))
print("center matches patch:", np.array_equal(canvas[2:5, 2:6], patch))
print("top border all zero:", bool(np.all(canvas[:2, :] == 0)))
```

**Output:**
```text
shape: (7, 8) dtype: float32 strides: (32, 4)
sum: 78.0 mean: 1.3929
center matches patch: True
top border all zero: True
```

**Explanation:** Preallocating the destination canvas once with `np.zeros` and copying the patch into the interior slice directly matches `np.pad(patch, border, mode="constant")` with lower overhead.
**Memory/Speed Takeaway:** For simple constant-zero padding, direct slice insertion avoids `np.pad`'s wrapper/argument validation overhead and keeps the destination tightly C-contiguous (`strides=(32, 4)`).

---

### Solution 8 — Strided 2×2 Polyphase Subsampling & Contiguity Check

```python
import numpy as np

act = np.arange(36, dtype=np.int32).reshape(6, 6)  # (6, 6)

ee = act[0::2, 0::2]  # (3, 3) view
eo = act[0::2, 1::2]  # (3, 3) view
oe = act[1::2, 0::2]  # (3, 3) view
oo = act[1::2, 1::2]  # (3, 3) view

ee_c = np.ascontiguousarray(ee)  # (3, 3) contiguous copy

print("ee:\n", ee)
print("sums:", int(ee.sum()), int(eo.sum()), int(oe.sum()), int(oo.sum()))
print("ee C_CONTIGUOUS:", ee.flags["C_CONTIGUOUS"], "strides:", ee.strides,
      "shares_memory:", np.shares_memory(act, ee))
print("ee_c C_CONTIGUOUS:", ee_c.flags["C_CONTIGUOUS"], "strides:", ee_c.strides,
      "shares_memory:", np.shares_memory(act, ee_c))
```

**Output:**
```text
ee:
 [[ 0  2  4]
 [12 14 16]
 [24 26 28]]
sums: 126 135 180 189
ee C_CONTIGUOUS: False strides: (48, 8) shares_memory: True
ee_c C_CONTIGUOUS: True strides: (12, 4) shares_memory: False
```

**Explanation:** Step-2 slicing doubles both strides from `(24, 4)` to `(48, 8)`, skipping every other byte/row so the view is non-contiguous. `np.ascontiguousarray` packs it tightly to `(12, 4)`.
**Memory/Speed Takeaway:** Strided views are free to construct, but repeated downstream math (or BLAS/C extensions) benefits from compacting to C-contiguous memory for cache-line locality.

---

### Solution 9 — Zero-Allocation Preprocessing Pipeline with `out=` & `np.empty_like`

```python
import numpy as np

x = (np.arange(16, dtype=np.float32) / 10.0).reshape(4, 4)  # (4, 4) float32
buf = np.empty_like(x)                                       # (4, 4) single allocation
buf_id = id(buf)

np.multiply(x, 0.5, out=buf)       # (4, 4) stage 1: scale
np.subtract(buf, 0.25, out=buf)    # (4, 4) stage 2: shift in place
np.clip(buf, 0.0, 1.0, out=buf)    # (4, 4) stage 3: clamp in place

ref = np.clip(x * 0.5 - 0.25, 0.0, 1.0)
print(np.round(buf, 4))
print("sum:", round(float(buf.sum()), 4), "dtype:", buf.dtype)
print("matches ref:", bool(np.allclose(buf, ref)))
print("same buf id:", id(buf) == buf_id, "shares_memory with x:", np.shares_memory(x, buf))
```

**Output:**
```text
[[0.   0.   0.   0.  ]
 [0.   0.   0.05 0.1 ]
 [0.15 0.2  0.25 0.3 ]
 [0.35 0.4  0.45 0.5 ]]
sum: 2.75 dtype: float32
matches ref: True
same buf id: True shares_memory with x: False
```

**Explanation:** Because every stage writes into `out=buf`, the pipeline never allocates temporary arrays for `x * 0.5` or `(x * 0.5) - 0.25`. Only use `np.empty_like` when you overwrite 100% of elements before reading (which `np.multiply(x, 0.5, out=buf)` guarantees).
**Memory/Speed Takeaway:** Eliminating 2 intermediate allocations cuts peak memory by 3× and improves L1/L2 cache reuse — huge wins on large image batches.

---

### Solution 10 — Streaming `np.fromiter` Loader & Copy/View Audit

```python
import numpy as np

stream = (0.25 * i for i in range(12))
arr = np.fromiter(stream, dtype=np.float32, count=12).reshape(4, 3)  # (4, 3) float32

same_view = np.array(arr, copy=False)  # (4, 3) view
try:
    np.array(arr, dtype=np.float64, copy=False)
    cast_raised = False
except ValueError:
    cast_raised = True

flat_view = arr.ravel()           # (12,) view (C-contiguous source)
flat_t_copy = arr.T.reshape(-1)   # (12,) copy (F-contiguous source reshaped C-order)

print(arr)
print("sum:", float(arr.sum()), "col_sums:", arr.sum(axis=0))
print("same_view shares:", np.shares_memory(arr, same_view))
print("cast copy=False raised:", cast_raised)
print("ravel shares:", np.shares_memory(arr, flat_view))
print("T.reshape(-1) shares:", np.shares_memory(arr, flat_t_copy))
```

**Output:**
```text
[[0.   0.25 0.5 ]
 [0.75 1.   1.25]
 [1.5  1.75 2.  ]
 [2.25 2.5  2.75]]
sum: 16.5 col_sums: [4.5 5.5 6.5]
same_view shares: True
cast copy=False raised: True
ravel shares: True
T.reshape(-1) shares: False
```

**Explanation:** `np.fromiter(..., count=12)` streams directly into one preallocated buffer without creating a Python `list` of boxed floats. Reshaping a transposed array `arr.T` into 1D C-order cannot be represented with a single stride, forcing a copy.
**Memory/Speed Takeaway:** Passing `count=` to `np.fromiter` eliminates geometric buffer doubling; using `arr.T.ravel(order="K")` preserves memory order when you don't strictly need C-order.

---

[← Back to Day 06 Problems](../day_06.md) | [Next: Day 07 Solutions →](./day_07_solutions.md)
