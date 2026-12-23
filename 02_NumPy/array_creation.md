# Array Creation & Metadata in NumPy

NumPy's `ndarray` is a contiguous, homogeneous, fixed-type N-dimensional buffer backed by C memory, making tensor allocation and vectorized compute orders of magnitude faster and leaner than Python lists. Understanding creation routines, memory layout attributes, and explicit `dtype` control prevents silent precision loss, unwanted `float64` bloat in ML/DL pipelines, and OOM errors on large datasets.

> **NumPy 2.x Compatibility Note**
> On **all 64-bit systems** (Linux, macOS, and now Windows — which previously defaulted to `int32`), NumPy 2.x defaults integer arrays to **`np.int64`** (`np.int_` / `np.intp`). NumPy 2.x also enforces **NEP 50** weak-scalar promotion: Python scalars like `1` or `1.5` no longer upcast a `float32` array to `float64` during arithmetic (`arr_f32 + 1.5` stays `float32`). Always specify `dtype=np.float32` explicitly when building ML/DL tensors to match PyTorch/TensorFlow defaults and halve RAM usage.

---

## Important Syntax

| Syntax | Purpose | Example |
|---|---|---|
| `np.array(obj, dtype=None, copy=None, order='K')` | Convert sequence/buffer to `ndarray` (`copy=None` is NumPy 2.x default: copy only if needed) | `np.array([1, 2, 3], dtype=np.float32)` |
| `np.zeros(shape, dtype=float, order='C')` | Allocate zero-initialized array | `np.zeros((2, 3), dtype=np.float32)` |
| `np.ones(shape, dtype=float, order='C')` | Allocate one-initialized array | `np.ones((4, 4), dtype=np.int8)` |
| `np.full(shape, fill_value, dtype=None)` | Allocate array filled with constant | `np.full((2, 3), -1, dtype=np.int32)` |
| `np.empty(shape, dtype=float, order='C')` | Allocate uninitialized memory (fastest; holds garbage!) | `np.empty((1024, 1024), dtype=np.float32)` |
| `np.arange([start,] stop[, step], dtype=None)` | Half-open `[start, stop)` range with step | `np.arange(0, 10, 2)` |
| `np.linspace(start, stop, num=50, endpoint=True, retstep=False)` | `num` evenly spaced values on `[start, stop]` | `np.linspace(0, 1, 5)` |
| `np.logspace(start, stop, num=50, base=10.0)` | `num` values spaced evenly on log scale (`base**linspace`) | `np.logspace(-4, 0, 5)` |
| `np.eye(N, M=None, k=0, dtype=float)` | 2D matrix with ones on the `k`-th diagonal | `np.eye(3, 4, k=1)` |
| `np.identity(n, dtype=float)` | Square `n x n` identity matrix (strictly `k=0`) | `np.identity(3, dtype=np.int64)` |
| `np.zeros_like(a, dtype=None, shape=None)` | Zero array matching `a`'s shape, dtype, and order | `np.zeros_like(x)` |
| `np.ones_like(a, dtype=None, shape=None)` | Ones array matching `a`'s shape, dtype, and order | `np.ones_like(x, dtype=bool)` |
| `np.full_like(a, fill_value, dtype=None)` | Constant-filled array matching `a` | `np.full_like(x, np.nan)` |
| `np.fromiter(iterable, dtype, count=-1)` | Build 1D array directly from generator/iterator | `np.fromiter((i*i for i in range(5)), dtype=np.int64, count=5)` |
| `np.asarray(a, dtype=None)` | Convert without copying if already compatible `ndarray` | `np.asarray(buf, dtype=np.float32)` |

---

## Commonly Used Methods & Functions

### Creation Functions

| Function | Returns | Key Parameters / Gotchas |
|---|---|---|
| `np.array` | New `ndarray` (copies by default if `copy=True`) | In NumPy 2.x, `copy=None` means copy only if required; `copy=False` raises `ValueError` if a copy is unavoidable. |
| `np.asarray` | `ndarray` view if possible | Zero-copy when `a` already matches `dtype` and is an `ndarray`. |
| `np.zeros` / `np.ones` / `np.full` | Initialized `ndarray` | Default `dtype` is `np.float64`. Pass `dtype=np.float32` for DL weights/activations. |
| `np.empty` | Uninitialized `ndarray` | Skips `memset(0)`. Only safe when **every** element is overwritten before reading. |
| `np.zeros_like` / `np.ones_like` | Matching `ndarray` | Inherits `shape`, `dtype`, and memory `order` unless overridden. |
| `np.arange` | 1D `ndarray` | Avoid float steps (e.g., `0.1`) due to IEEE-754 endpoint drift; use `np.linspace`. |
| `np.linspace` | 1D `ndarray` | Predictable exact length `num`. Set `endpoint=False` for periodic grids (FFT/angles). |
| `np.logspace` | 1D `ndarray` | Ideal for learning rate / regularization (`alpha`, `C`) hyperparameter sweeps. |
| `np.eye` | 2D `ndarray` | Supports rectangular `(N, M)` and diagonal offset `k` (`k>0` above, `k<0` below). |
| `np.identity` | Square 2D `ndarray` | Thin wrapper around `eye(n, n, k=0)`. |
| `np.fromiter` | 1D `ndarray` | Requires explicit `dtype`. Passing `count=N` pre-allocates memory in one shot (much faster). |

### Array Metadata Attributes

| Attribute | Meaning | Typical Value (for shape `(2, 3)`, `float32`) |
|---|---|---|
| `arr.shape` | Tuple of dimension sizes | `(2, 3)` |
| `arr.ndim` | Number of dimensions (rank) | `2` |
| `arr.size` | Total number of elements (`prod(shape)`) | `6` |
| `arr.dtype` | Element data type descriptor | `dtype('float32')` |
| `arr.itemsize` | Bytes per single element | `4` |
| `arr.nbytes` | Total buffer bytes (`size * itemsize`) | `24` |
| `arr.strides` | Byte step to advance along each axis | `(12, 4)` (for C-contiguous) |

### Core Numeric Dtypes

| Dtype | Bytes | Range / Precision | Typical ML/CV Use |
|---|---|---|---|
| `bool` | 1 | `True` / `False` | Masks, threshold maps |
| `uint8` | 1 | `[0, 255]` | Raw RGB images, segmentation class IDs (`<256`) |
| `int32` | 4 | `[-2^31, 2^31-1]` | Compact indices, OpenCV ops |
| `int64` | 8 | `[-2^63, 2^63-1]` | Default ints (NumPy 2.x), PyTorch class labels |
| `float16` | 2 | ~3.3 decimal digits | Half-precision inference, storage |
| `float32` | 4 | ~7.2 decimal digits | Standard DL tensors, embeddings |
| `float64` | 8 | ~15.9 decimal digits | Default floats, scientific computing, linear solvers |

---

## Syntax Examples with Expected Outputs

### 1. Core Creation & Metadata Inspection

```python
import numpy as np

a = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
print("shape:", a.shape, "ndim:", a.ndim, "size:", a.size)
print("dtype:", a.dtype, "itemsize:", a.itemsize, "nbytes:", a.nbytes)
print("strides:", a.strides)

# Default int dtype in NumPy 2.x on 64-bit platforms
ints = np.array([10, 20, 30])
print("default int dtype:", ints.dtype)

# Zeros, ones, full, and *_like
z = np.zeros((2, 3), dtype=np.int16)
f = np.full((2, 3), fill_value=-99, dtype=np.int16)
ol = np.ones_like(a, dtype=bool)
print("zeros:\n", z)
print("full:\n", f)
print("ones_like dtype:", ol.dtype, "shape:", ol.shape)
```

**Expected Output:**
```text
shape: (2, 3) ndim: 2 size: 6
dtype: float32 itemsize: 4 nbytes: 24
strides: (12, 4)
default int dtype: int64
zeros:
 [[0 0 0]
  [0 0 0]]
full:
 [[-99 -99 -99]
  [-99 -99 -99]]
ones_like dtype: bool shape: (2, 3)
```

### 2. Ranges, Grids, Diagonal Matrices, and `fromiter`

```python
import numpy as np

print("arange:", np.arange(0, 10, 2))
print("linspace:", np.linspace(0.0, 1.0, 5))
lin_vals, step = np.linspace(0.0, 1.0, 5, endpoint=False, retstep=True)
print("linspace (endpoint=False):", lin_vals, "step:", step)
print("logspace:", np.logspace(-4, 0, 5))

print("eye(3, 4, k=1):\n", np.eye(3, 4, k=1, dtype=int))
print("identity(3):\n", np.identity(3, dtype=int))

# Memory-efficient construction from a generator
gen = (x * x for x in range(1, 6))
squares = np.fromiter(gen, dtype=np.int64, count=5)
print("fromiter:", squares)
```

**Expected Output:**
```text
arange: [0 2 4 6 8]
linspace: [0.   0.25 0.5  0.75 1.  ]
linspace (endpoint=False): [0.  0.2 0.4 0.6 0.8] step: 0.2
logspace: [1.e-04 1.e-03 1.e-02 1.e-01 1.e+00]
eye(3, 4, k=1):
 [[0 1 0 0]
  [0 0 1 0]
  [0 0 0 1]]
identity(3):
 [[1 0 0]
  [0 1 0]
  [0 0 1]]
fromiter: [ 1  4  9 16 25]
```

### 3. `empty` Allocation & `copy=False` (NumPy 2.x)

```python
import numpy as np

# Safe pattern: allocate uninitialized buffer, then fill completely
buf = np.empty((2, 3), dtype=np.float32)
buf[:] = np.arange(6, dtype=np.float32).reshape(2, 3)
print("filled empty buffer:\n", buf)

# NumPy 2.x copy=False fails instead of silently copying when dtype differs
try:
    np.array(buf, dtype=np.float64, copy=False)
except ValueError as e:
    print("ValueError:", e)
```

**Expected Output:**
```text
filled empty buffer:
 [[0. 1. 2.]
  [3. 4. 5.]]
ValueError: Unable to avoid copy while creating an array as requested.
```

*(Exact `ValueError` message wording may include a minor NumPy 2.x hint about using `np.asarray`.)*

---

## Practical Real-World Examples

### 1. Memory Budgeting for an Image Batch & Dtype Selection

```python
import numpy as np

# 64 Full-HD RGB images: (B, H, W, C)
shape = (64, 1080, 1920, 3)
raw_uint8 = np.zeros(shape, dtype=np.uint8)
norm_f32 = np.zeros(shape, dtype=np.float32)
default_f64 = np.empty(shape, dtype=np.float64)  # virtual reservation only if untouched

print(f"uint8   : {raw_uint8.nbytes / 1024**2:.1f} MiB")
print(f"float32 : {norm_f32.nbytes / 1024**2:.1f} MiB")
print(f"float64 : {default_f64.nbytes / 1024**2:.1f} MiB")
```

*(Exact sizes: `64 * 1080 * 1920 * 3 = 398,131,200` bytes ≈ **379.7 MiB** for `uint8`, **1518.8 MiB** for `float32`, **3037.5 MiB** for `float64`.)*

### 2. Hyperparameter Grid & One-Hot Encoding via `np.eye`

```python
import numpy as np

# Learning rates on log scale for cosine/grid sweep
lrs = np.logspace(-5, -1, 5)
print("LRs:", lrs)

# Instant one-hot encoding from class labels using np.eye indexing
labels = np.array([2, 0, 1, 2], dtype=np.int64)
num_classes = 3
one_hot = np.eye(num_classes, dtype=np.float32)[labels]
print("one_hot:\n", one_hot)
```

**Expected Output:**
```text
LRs: [1.e-05 1.e-04 1.e-03 1.e-02 1.e-01]
one_hot:
 [[0. 0. 1.]
  [1. 0. 0.]
  [0. 1. 0.]
  [0. 0. 1.]]
```

### 3. Streaming Feature Matrix Parsing with `np.fromiter`

```python
import numpy as np

raw_lines = ["0.12,1.5,-0.3", "0.45,0.2,0.8", "-0.9,2.1,0.0"]

def flat_values(lines):
    for line in lines:
        for tok in line.split(","):
            yield float(tok)

# Pre-allocate exact count to avoid repeated buffer resizing
features = np.fromiter(flat_values(raw_lines), dtype=np.float32, count=9).reshape(3, 3)
print("features:\n", features)
```

**Expected Output:**
```text
features:
 [[ 0.12  1.5  -0.3 ]
  [ 0.45  0.2   0.8 ]
  [-0.9   2.1   0.  ]]
```

---

## Common Mistakes & Solutions

### 1. Assuming `np.empty` returns zeros
```python
# ❌ Reading uninitialized memory produces NaNs or random garbage
loss_history = np.empty(5)
loss_history[0] = 0.5  # indices 1..4 hold leftover RAM bytes!

# ✅ Use zeros (or full with np.nan to catch unwritten slots)
loss_history = np.full(5, np.nan, dtype=np.float32)
loss_history[0] = 0.5
```

### 2. Using `np.arange` with floating-point steps
```python
# ❌ Floating-point drift can include or omit the stop value unpredictably
bad = np.arange(0.0, 0.3, 0.1)   # [0. , 0.1, 0.2] (sometimes [0., 0.1, 0.2, 0.3] for other stops!)

# ✅ Use np.linspace for deterministic element counts
good = np.linspace(0.0, 0.3, 4)  # [0. , 0.1, 0.2, 0.3]
```

### 3. Silent `uint8` overflow or `float64` bloat
```python
# ❌ uint8 wraps around modulo 256
img = np.array([200, 250], dtype=np.uint8)
print(img + np.uint8(100))  # [44, 94] — silent wraparound!

# ✅ Cast before arithmetic, explicitly choosing float32 for ML/CV
img_f = img.astype(np.float32) / 255.0
```

### 4. Passing a Python list of lists with ragged lengths
```python
# ❌ Raises ValueError in modern NumPy (no silent dtype=object fallback)
# np.array([[1, 2], [3]])  # ValueError: setting an array element with a sequence.

# ✅ Pad to uniform shape or explicitly pass dtype=object if truly ragged
padded = np.array([[1, 2], [3, 0]], dtype=np.int64)
```

---

## When to Use Each Method

| Need | Best Choice | Why |
|---|---|---|
| Existing `ndarray` with possible dtype match | `np.asarray(x, dtype=...)` | Avoids copy when already matching |
| Guaranteed independent copy | `np.array(x, copy=True)` | Never mutates caller's buffer |
| Integer index sequence `[0, N)` | `np.arange(N)` | Exact integer stepping, fast |
| Evenly spaced floats / fixed sample count | `np.linspace(a, b, N)` | No float-step endpoint bugs |
| Hyperparameter / frequency log grid | `np.logspace(a, b, N)` | Exact powers of `base` |
| One-hot matrix or banded diagonal | `np.eye(N, M, k)` | Supports rectangular & offset diagonals |
| Matching another tensor's shape/dtype | `np.zeros_like(x)` / `np.full_like(x, v)` | Preserves dtype/order automatically |
| Large array filled element-by-element via C/loop | `np.empty(shape, dtype)` | Skips redundant zero-fill |
| Building 1D array from generator | `np.fromiter(gen, dtype, count=N)` | Zero intermediate Python list |

---

## Practice Exercises

1. **(Easy)** Create a `4 x 5` `float32` array of zeros, verify its `nbytes` equals `80`, and create a `bool` ones array with the same shape using `*_like`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   x = np.zeros((4, 5), dtype=np.float32)
   assert x.nbytes == 80
   mask = np.ones_like(x, dtype=bool)
   print(x.shape, x.nbytes, mask.dtype, mask.shape)
   ```
   </details>

2. **(Easy)** Generate a 1D array of 8 evenly spaced angles in `[0, 2*pi)` (excluding `2*pi`) suitable for an FFT/DFT basis.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
   print(angles)
   ```
   </details>

3. **(Medium)** Create a `5 x 5` tridiagonal matrix with `-2` on the main diagonal and `1` on the first super- and sub-diagonals using `np.eye`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   L = -2 * np.eye(5, dtype=np.int64) + np.eye(5, k=1, dtype=np.int64) + np.eye(5, k=-1, dtype=np.int64)
   print(L)
   ```
   </details>

4. **(Medium)** Build a `float32` array of 6 learning rates spanning `1e-6` to `1e-1` inclusive, and print the ratio between consecutive rates to confirm geometric spacing.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   lrs = np.logspace(-6, -1, 6, dtype=np.float32)
   ratios = lrs[1:] / lrs[:-1]
   print("lrs:", lrs)
   print("ratios:", ratios)  # all ~10.0
   ```
   </details>

5. **(Medium)** Convert an integer class vector `y = [3, 1, 0, 3, 2]` into a `float32` one-hot matrix of shape `(5, 4)` in one line without loops.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   y = np.array([3, 1, 0, 3, 2], dtype=np.int64)
   one_hot = np.eye(4, dtype=np.float32)[y]
   print(one_hot)
   ```
   </details>

6. **(Advanced)** Given a generator yielding `(row_idx, col_idx, val)` tuples for a `4 x 4` sparse matrix, build the dense `float32` matrix without creating any intermediate Python list of values.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   entries = [(0, 1, 2.5), (2, 3, -1.0), (3, 0, 4.0)]
   mat = np.zeros((4, 4), dtype=np.float32)
   raw = np.fromiter((v for tup in entries for v in tup), dtype=np.float32, count=len(entries) * 3).reshape(-1, 3)
   mat[raw[:, 0].astype(np.int64), raw[:, 1].astype(np.int64)] = raw[:, 2]
   print(mat)
   ```
   </details>

---

## Quick Revision Summary

- Always set `dtype=np.float32` for DL/CV tensors and `dtype=np.int64` for indices/labels (NumPy 2.x default on all 64-bit platforms).
- Prefer `np.linspace` over `np.arange` for floating-point sequences; use `np.logspace` for hyperparameter grids.
- Use `np.empty` **only** when overwriting 100% of elements; otherwise use `np.zeros`, `np.ones`, or `np.full`.
- Check memory footprint instantly with `arr.nbytes` (`size * itemsize`) and layout with `arr.strides`.
- One-hot encoding shortcut: `np.eye(num_classes, dtype=np.float32)[labels]`.

## Related Notes

- [Indexing and Slicing](./indexing_and_slicing.md)
- [Reshaping and Dimensions](./reshaping_and_dimensions.md)
- [NumPy Cheatsheet](./numpy_cheatsheet.md)
- [PyTorch Tensors](../05_Deep_Learning/pytorch_tensors.md)
- [NumPy Exercises](../09_Practice/numpy_exercises.md)
- [NumPy One-Page Cheatsheet](../10_Quick_Revision/numpy_one_page_cheatsheet.md)
