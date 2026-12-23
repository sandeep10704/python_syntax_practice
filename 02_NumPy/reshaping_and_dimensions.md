# Reshaping and Dimensions in NumPy

Computer vision and deep learning pipelines constantly switch layouts: OpenCV/PIL load images as `(H, W, C)`, PyTorch expects `(B, C, H, W)`, RNNs/Transformers expect `(B, T, D)`, and linear layers expect `(N, D)`. Mastering view-preserving reshapes, axis permutations, memory contiguity (`C` vs `F`), and concatenation vs stacking prevents both bugs and hidden full-array copies.

> **NumPy 2.x Compatibility Note**
> **`np.row_stack` was removed in NumPy 2.0**—use **`np.vstack`** instead. Also note `np.ravel` and `np.reshape` use the `order` parameter (`'C'` or `'F'`); in NumPy 2.x, `copy=` was added to `np.reshape(a, shape, copy=...)` (`copy=False` raises `ValueError` if a reshape would force a copy).

---

## Important Syntax

| Syntax | Purpose | View or Copy? |
|---|---|---|
| `a.reshape(new_shape)` | Change shape preserving total `.size` (`-1` infers one axis) | **View** if contiguous, else Copy |
| `a.resize(new_shape)` | Mutate array shape in-place (truncates or zero-pads) | In-place (fails if referenced) |
| `a.ravel()` | Flatten to 1D | **View** if possible, else Copy |
| `a.flatten()` | Flatten to 1D | **Always Copy** |
| `a.T` / `a.transpose(axes)` | Permute axes (`.T` reverses all axes) | **View** (swaps strides) |
| `np.swapaxes(a, ax1, ax2)` | Swap two specific axes | **View** |
| `np.moveaxis(a, src, dst)` | Move axis/axes from `src` to `dst` preserving others | **View** |
| `np.squeeze(a, axis=None)` | Drop dimensions of size `1` | **View** |
| `np.expand_dims(a, axis)` / `a[None]` | Insert dimension of size `1` | **View** |
| `np.concatenate(seq, axis=0)` | Join arrays along an **existing** axis | **Copy** |
| `np.stack(seq, axis=0)` | Join arrays along a **new** axis | **Copy** |
| `np.vstack(seq)` / `np.hstack(seq)` / `np.dstack(seq)` | Stack along axis `0` (rows) / `1` (cols) / `2` (depth) | **Copy** |
| `np.split(a, indices_or_sections, axis=0)` | Split into equal/indexed sub-arrays | List of **Views** |
| `np.vsplit(a, n)` / `np.hsplit(a, n)` | Split along axis `0` / axis `1` | List of **Views** |
| `np.ascontiguousarray(a)` | Force C-contiguous (row-major) copy if needed | View if already C, else Copy |

---

## Commonly Used Methods & Functions

| Function / Method | Behavior | Gotcha |
|---|---|---|
| `reshape(-1, D)` | Infers batch size automatically | At most **one** `-1` allowed; raises `ValueError` if non-divisible. |
| `np.resize` vs `a.resize` | `np.resize(a, s)` repeats data to fill; `a.resize(s)` zero-pads in-place | `a.resize` raises `ValueError` if any view/ref holds `a`. Rarely used in ML. |
| `ravel()` vs `flatten()` | Both return 1D | `ravel()` is zero-copy on C-contiguous arrays; mutating it mutates `a`! |
| `a.T` vs `np.transpose` | `.T` reverses all axes `(0,1,2) -> (2,1,0)` | For 4D tensors `(B, C, H, W)`, `.T` gives `(W, H, C, B)` — almost never what you want! Always pass explicit axes. |
| `np.moveaxis(a, -1, 0)` | Cleanly moves channel axis | More readable than full permutation tuples for N-D tensors. |
| `np.squeeze(a)` | Removes **all** size-1 axes | Dangerous on batch size `B=1`! Always pass explicit `axis=...` (e.g., `axis=-1`). |
| `np.concatenate` vs `np.stack` | Same `ndim` vs `ndim + 1` | `stack([a, b])` of `(3, 4)` gives `(2, 3, 4)`; `concatenate([a, b], axis=0)` gives `(6, 4)`. |
| `np.vstack` | Replaces removed `np.row_stack` | Upgrades 1D `(N,)` arrays to `(1, N)` before concatenating along axis `0`. |
| `np.ascontiguousarray` | Ensures row-major strides | Required before passing transposed arrays to some C/OpenCV/PyTorch APIs. |

---

## Syntax Examples with Expected Outputs

### 1. `reshape`, `-1`, `flatten` vs `ravel`

```python
import numpy as np

a = np.arange(12).reshape(3, 4)
print("reshaped (-1, 6):\n", a.reshape(-1, 6))

r = a.ravel()
f = a.flatten()
print("ravel shares memory:", np.shares_memory(a, r))
print("flatten shares memory:", np.shares_memory(a, f))

r[0] = 99
print("a[0, 0] after mutating ravel:", a[0, 0])
```

**Expected Output:**
```text
reshaped (-1, 6):
 [[ 0  1  2  3  4  5]
  [ 6  7  8  9 10 11]]
ravel shares memory: True
flatten shares memory: False
a[0, 0] after mutating ravel: 99
```

### 2. Memory Order: C-Contiguous (Row-Major) vs F-Contiguous (Column-Major)

```python
import numpy as np

c_arr = np.array([[1, 2, 3], [4, 5, 6]], order="C")
f_arr = np.array([[1, 2, 3], [4, 5, 6]], order="F")

print("C strides:", c_arr.strides, "C_CONTIG:", c_arr.flags["C_CONTIGUOUS"])
print("F strides:", f_arr.strides, "F_CONTIG:", f_arr.flags["F_CONTIGUOUS"])
print("c_arr.ravel(order='C'):", c_arr.ravel(order="C"))
print("c_arr.ravel(order='F'):", c_arr.ravel(order="F"))

# Transposing a C array produces an F-contiguous view (zero copy!)
t_view = c_arr.T
print("c_arr.T C_CONTIG:", t_view.flags["C_CONTIGUOUS"], "F_CONTIG:", t_view.flags["F_CONTIGUOUS"])
print("c_arr.T shares memory:", np.shares_memory(c_arr, t_view))
```

**Expected Output:**
```text
C strides: (24, 8) C_CONTIG: True
F strides: (8, 16) F_CONTIG: True
c_arr.ravel(order='C'): [1 2 3 4 5 6]
c_arr.ravel(order='F'): [1 4 2 5 3 6]
c_arr.T C_CONTIG: False F_CONTIG: True
c_arr.T shares memory: True
```

### 3. `concatenate`, `stack`, `vstack`, `hstack`, `dstack`, and `split`

```python
import numpy as np

x = np.array([[1, 2], [3, 4]])
y = np.array([[5, 6], [7, 8]])

print("concat axis=0 shape:", np.concatenate([x, y], axis=0).shape)
print("stack  axis=0 shape:", np.stack([x, y], axis=0).shape)
print("vstack shape:", np.vstack([x, y]).shape)   # replaces removed np.row_stack
print("hstack shape:", np.hstack([x, y]).shape)
print("dstack shape:", np.dstack([x, y]).shape)

grid = np.arange(12).reshape(4, 3)
top, bot = np.vsplit(grid, 2)
print("vsplit shapes:", top.shape, bot.shape)

# Variable-size split by cut indices
parts = np.split(np.arange(10), [2, 6])
print("split at [2, 6]:", [p.tolist() for p in parts])
```

**Expected Output:**
```text
concat axis=0 shape: (4, 2)
stack  axis=0 shape: (2, 2, 2)
vstack shape: (4, 2)
hstack shape: (2, 4)
dstack shape: (2, 2, 2)
vsplit shapes: (2, 3) (2, 3)
split at [2, 6]: [[0, 1], [2, 3, 4, 5], [6, 7, 8, 9]]
```

---

## Practical Real-World Examples

### 1. Image Layout Conversions: `HWC ↔ CHW` and `NHWC ↔ NCHW`

```python
import numpy as np

# OpenCV/PIL single image: (H=224, W=224, C=3)
img_hwc = np.zeros((224, 224, 3), dtype=np.float32)

# HWC -> CHW (PyTorch layout)
img_chw = np.transpose(img_hwc, (2, 0, 1))        # view: (3, 224, 224)
# Equivalently: np.moveaxis(img_hwc, -1, 0)
img_chw_contig = np.ascontiguousarray(img_chw)    # C-contiguous for C++/CUDA kernels

# Add batch dimension: CHW -> NCHW
batch_nchw = np.expand_dims(img_chw_contig, axis=0)  # (1, 3, 224, 224)

# Convert a list of HWC images into a batched NCHW tensor
imgs = [np.zeros((64, 64, 3), dtype=np.float32) for _ in range(8)]
batch_nhwc = np.stack(imgs, axis=0)                  # (8, 64, 64, 3)
batch_nchw_8 = batch_nhwc.transpose(0, 3, 1, 2)      # (8, 3, 64, 64)

# Convert back: NCHW -> NHWC for Matplotlib plotting
back_nhwc = np.moveaxis(batch_nchw_8, 1, -1)         # (8, 64, 64, 3)

print("img_chw:", img_chw.shape, "C_CONTIG:", img_chw.flags["C_CONTIGUOUS"])
print("img_chw_contig C_CONTIG:", img_chw_contig.flags["C_CONTIGUOUS"])
print("batch_nchw:", batch_nchw.shape, "batch_nchw_8:", batch_nchw_8.shape, "back_nhwc:", back_nhwc.shape)
```

**Expected Output:**
```text
img_chw: (3, 224, 224) C_CONTIG: False
img_chw_contig C_CONTIG: True
batch_nchw: (1, 3, 224, 224) batch_nchw_8: (8, 3, 64, 64) back_nhwc: (8, 64, 64, 3)
```

### 2. Multi-Head Attention Tensor Split (`(B, T, D) → (B, H, T, d_k)`)

```python
import numpy as np

B, T, H, d_k = 2, 10, 4, 8
D = H * d_k  # 32
q = np.arange(B * T * D, dtype=np.float32).reshape(B, T, D)

# Split last axis D into (H, d_k), then swap T and H
q_heads = q.reshape(B, T, H, d_k).transpose(0, 2, 1, 3)
print("q_heads shape:", q_heads.shape)

# Merge heads back: (B, H, T, d_k) -> (B, T, D)
q_merged = np.ascontiguousarray(q_heads.transpose(0, 2, 1, 3)).reshape(B, T, D)
print("round-trip exact match:", np.array_equal(q, q_merged))
```

**Expected Output:**
```text
q_heads shape: (2, 4, 10, 8)
round-trip exact match: True
```

---

## Common Mistakes & Solutions

### 1. Using `.reshape` instead of `.transpose` to convert `HWC → CHW`
```python
# ❌ SCRAMBLES PIXELS — re-wraps flat bytes without moving channel axis!
img_hwc = np.arange(2 * 3 * 3).reshape(2, 3, 3)
bad_chw = img_hwc.reshape(3, 2, 3)  # garbage image!

# ✅ Use transpose / moveaxis to permute axes correctly
good_chw = np.transpose(img_hwc, (2, 0, 1))
```

### 2. Calling `np.squeeze(x)` with no `axis` when `batch_size == 1`
```python
# ❌ Silently drops the batch dimension when B=1!
out = np.zeros((1, 10, 1))
bad = np.squeeze(out)          # shape (10,) — breaks batched downstream code!

# ✅ Always specify the exact axis to squeeze
good = np.squeeze(out, axis=-1)  # shape (1, 10)
```

### 3. Using `np.row_stack` in NumPy 2.x
```python
# ❌ Removed in NumPy 2.0 (AttributeError)
# stacked = np.row_stack([a, b])

# ✅ Use np.vstack
stacked = np.vstack([a, b])
```

### 4. Calling `.T` on a 3D/4D tensor expecting a matrix transpose
```python
# ❌ Reverses ALL axes: (B, T, D) -> (D, T, B), NOT (B, D, T)!
X = np.zeros((16, 10, 64))
bad = X.T                       # shape (64, 10, 16)

# ✅ Use swapaxes or explicit transpose
good = np.swapaxes(X, -1, -2)   # shape (16, 64, 10)
```

---

## When to Use Each Method

| Need | Best Choice | Avoid |
|---|---|---|
| Flatten purely for read-only iteration/ops | `a.ravel()` | `a.flatten()` (extra copy) |
| Flatten and mutate independently | `a.flatten()` | `a.ravel()` (may alias `a`) |
| Switch image layout `HWC ↔ CHW` | `np.transpose(img, (2, 0, 1))` / `np.moveaxis` | `reshape` (scrambles image) |
| Transpose last two axes of N-D batch | `np.swapaxes(x, -1, -2)` | `x.T` |
| Remove trailing singleton axis safely | `np.squeeze(x, axis=-1)` | Bare `np.squeeze(x)` |
| Combine list of images into batch tensor | `np.stack(imgs, axis=0)` | `np.concatenate` (merges heights!) |
| Append rows / stack 1D vectors vertically | `np.vstack([a, b])` | Removed `np.row_stack` |
| Guarantee contiguous buffer for C/CUDA | `np.ascontiguousarray(x)` | Assuming `transpose()` is contiguous |

---

## Practice Exercises

1. **(Easy)** Reshape `np.arange(24)` into `(2, 3, 4)`, then swap axes `1` and `2` to get `(2, 4, 3)`. Verify with `np.shares_memory` that it's a view.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   a = np.arange(24).reshape(2, 3, 4)
   b = np.swapaxes(a, 1, 2)
   print(b.shape, np.shares_memory(a, b))  # (2, 4, 3) True
   ```
   </details>

2. **(Easy)** Combine two 1D arrays `a = [1, 2, 3]` and `b = [4, 5, 6]` into shape `(2, 3)` using `np.vstack` and also using `np.stack`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   a, b = np.array([1, 2, 3]), np.array([4, 5, 6])
   print(np.vstack([a, b]))
   print(np.stack([a, b], axis=0))
   ```
   </details>

3. **(Medium)** Given a batch of 16 RGB images in **NHWC** `(16, 32, 32, 3)`, convert to **NCHW** `(16, 3, 32, 32)`, make it C-contiguous, and verify both `.shape` and `.flags["C_CONTIGUOUS"]`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   nhwc = np.zeros((16, 32, 32, 3), dtype=np.float32)
   nchw = np.ascontiguousarray(np.moveaxis(nhwc, -1, 1))
   print(nchw.shape, nchw.flags["C_CONTIGUOUS"])  # (16, 3, 32, 32) True
   ```
   </details>

4. **(Medium)** Extract non-overlapping `2 x 2` patches from a `4 x 6` grayscale image into shape `(6, 2, 2)` using only `reshape` and `transpose` (no loops).
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   img = np.arange(24).reshape(4, 6)
   patches = img.reshape(2, 2, 3, 2).transpose(0, 2, 1, 3).reshape(-1, 2, 2)
   print(patches.shape)
   print(patches[0], "\n", patches[1])
   ```
   </details>

5. **(Medium)** Split a dataset matrix `X` of shape `(100, 10)` along axis `0` into train (70), val (15), and test (15) splits in one call to `np.split`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   X = np.zeros((100, 10))
   train, val, test = np.split(X, [70, 85], axis=0)
   print(train.shape, val.shape, test.shape)
   ```
   </details>

6. **(Advanced)** Convert a `C`-contiguous matrix `a = np.arange(6).reshape(2, 3)` to `F`-contiguous, transpose it, and explain why `a.T.reshape(6)` returns a **copy** while `a.T.ravel(order='F')` returns a **view**.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   a = np.arange(6).reshape(2, 3)  # C-contiguous, strides (24, 8)
   t = a.T                         # F-contiguous, strides (8, 24)
   r_c = t.reshape(6)              # default order='C' cannot stride over F layout -> copy!
   r_f = t.ravel(order="F")        # matches F layout directly -> view!
   print("reshape(6) shares memory:", np.shares_memory(a, r_c))      # False
   print("ravel('F') shares memory:", np.shares_memory(a, r_f))      # True
   ```
   </details>

---

## Quick Revision Summary

- `reshape` changes logical shape only; `transpose` / `moveaxis` / `swapaxes` permute axes (never confuse them on images!).
- `ravel()` avoids copying whenever layout allows; `flatten()` always copies.
- Prefer `np.swapaxes(x, -1, -2)` over `x.T` for 3D/4D batched tensors.
- Always pass `axis=` to `np.squeeze` so `batch_size == 1` is never accidentally dropped.
- Use `np.vstack` (not removed `np.row_stack`) and `np.stack` when introducing a new batch/channel axis.

## Related Notes

- [Array Creation](./array_creation.md)
- [Broadcasting](./broadcasting.md)
- [Linear Algebra](./linear_algebra.md)
- [NumPy Cheatsheet](./numpy_cheatsheet.md)
- [PyTorch Tensors](../05_Deep_Learning/pytorch_tensors.md)
- [NumPy Exercises](../09_Practice/numpy_exercises.md)
- [NumPy One-Page Cheatsheet](../10_Quick_Revision/numpy_one_page_cheatsheet.md)
