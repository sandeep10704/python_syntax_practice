# Indexing and Slicing in NumPy

Efficient indexing lets you crop images, extract mini-batches, filter outlier samples, and apply attention/padding masks without a single Python loop. The single most important distinction in NumPy indexing is **basic slicing (returns a zero-copy view)** vs **boolean/fancy indexing (returns a copy)**—getting this wrong causes subtle silent bugs when mutating arrays or wasted gigabytes of RAM.

> **NumPy 2.x Compatibility Note**
> **`np.in1d` is deprecated in NumPy 2.0 / removed in 2.x**—always use **`np.isin(element, test_elements)`** instead. `np.isin` works cleanly on N-D arrays and returns a boolean mask of the exact same shape as `element` (whereas `np.in1d` always flattened to 1D).

---

## Important Syntax

| Syntax | Returns | Behavior |
|---|---|---|
| `a[i, j]` | Scalar (or view if fewer indices than `ndim`) | Single-element access (preferred over `a[i][j]`) |
| `a[start:stop:step]` | **View** | Half-open `[start, stop)`; negative indices count from end |
| `a[:, 1:4]` | **View** | Multi-dim slice (`:` keeps full axis) |
| `a[..., -1]` | **View** | Ellipsis `...` expands to as many `:` as needed |
| `a[mask]` | **Copy** | Boolean masking (`mask.dtype == bool`) |
| `a[[0, 2, 4]]` | **Copy** | Fancy (integer array) indexing |
| `a[rows, cols]` | **Copy** | Paired element-wise fancy indexing (`(a[r0, c0], a[r1, c1], ...)`) |
| `np.ix_(rows, cols)` | Tuple of broadcastable indices | Outer/Cartesian grid fancy indexing (submatrix) |
| `np.where(cond, x, y)` | **New array** | Element-wise ternary selection |
| `np.where(cond)` / `np.nonzero(a)` | Tuple of 1D index arrays | Coordinates where condition / value is truthy |
| `np.argwhere(cond)` | 2D array `(K, ndim)` | Row-per-hit coordinates (great for bounding boxes / hits) |
| `np.isin(a, test_elements)` | Boolean array (same shape as `a`) | Membership test (replaces deprecated/removed `np.in1d`) |
| `np.take(a, indices, axis=None)` | **Copy** | Fancy indexing along a specific `axis` |
| `np.put(a, indices, values)` | `None` (in-place) | Writes into flattened `a` at flat `indices` |
| `np.shares_memory(a, b)` | `bool` | Exact (or bounded) check if two arrays share a buffer |

---

## Commonly Used Methods & Functions

| Function / Pattern | Output Shape | View or Copy? | Notes |
|---|---|---|---|
| Basic slice `a[r0:r1, c0:c1]` | Sub-shape | **View** | O(1) metadata operation; mutating modifies `a`. |
| Step slice `a[::2, ::-1]` | Strided sub-shape | **View** | Negative step flips axis via negative stride (no copy!). |
| Boolean mask `a[cond]` | 1D `(K,)` if `cond.shape == a.shape` | **Copy** | Assignment `a[cond] = v` mutates `a` in-place via `__setitem__`. |
| Fancy index `a[idx_list]` | `idx.shape + a.shape[1:]` | **Copy** | Supports duplicate indices; assignment with duplicates keeps **last** write (use `np.add.at` to accumulate). |
| `np.nonzero(a)` | Tuple of `ndim` 1D arrays | Index tuple | Feed directly back into `a[idx]` to gather values. |
| `np.argwhere(cond)` | `(K, ndim)` | **Copy** | Equivalent to `np.transpose(np.nonzero(cond))`. |
| `np.where(cond, x, y)` | Broadcast shape of `(cond, x, y)` | **Copy** | Both `x` and `y` are fully evaluated before selection. |
| `np.isin(a, test, invert=False)` | `a.shape` | **Copy** (`bool`) | Set `assume_unique=True` or `kind="table"` for large int arrays. |
| `np.take(a, idx, axis=k)` | Replaces axis `k` with `idx.shape` | **Copy** | Cleaner than writing `(slice(None), ..., idx)` dynamically. |
| `np.put(a, flat_idx, vals)` | In-place | Mutates `a` | Cycles `vals` if shorter than `flat_idx`; `mode='clip'|'wrap'`. |

---

## Syntax Examples with Expected Outputs

### 1. Basic, Negative, Step, and Multi-Dimensional Slicing

```python
import numpy as np

a = np.arange(16).reshape(4, 4)
print("a:\n", a)
print("submatrix [1:3, 1:3]:\n", a[1:3, 1:3])
print("every 2nd row, reversed cols:\n", a[::2, ::-1])
print("last column via ellipsis:", a[..., -1])
print("bottom-right 2x2:", a[-2:, -2:].ravel())
```

**Expected Output:**
```text
a:
 [[ 0  1  2  3]
  [ 4  5  6  7]
  [ 8  9 10 11]
  [12 13 14 15]]
submatrix [1:3, 1:3]:
 [[ 5  6]
  [ 9 10]]
every 2nd row, reversed cols:
 [[ 3  2  1  0]
  [11 10  9  8]]
last column via ellipsis: [ 3  7 11 15]
bottom-right 2x2: [10 11 14 15]
```

### 2. Views vs Copies & `np.shares_memory`

```python
import numpy as np

base = np.arange(6)
view = base[1:4]
copy_fancy = base[[1, 2, 3]]
copy_mask = base[base % 2 == 0]
explicit_copy = base[1:4].copy()

print("view shares memory:", np.shares_memory(base, view))
print("fancy shares memory:", np.shares_memory(base, copy_fancy))
print("mask shares memory:", np.shares_memory(base, copy_mask))
print("explicit copy shares memory:", np.shares_memory(base, explicit_copy))

view[0] = 999
print("base after mutating view:", base)
```

**Expected Output:**
```text
view shares memory: True
fancy shares memory: False
mask shares memory: False
explicit copy shares memory: False
base after mutating view: [  0 999   2   3   4   5]
```

### 3. Boolean Masking, `np.where`, `np.nonzero`, `np.argwhere`

```python
import numpy as np

scores = np.array([[0.2, 0.9, 0.1],
                   [0.8, 0.4, 0.7]])

# Boolean mask (note: &, |, ~ — NOT and, or, not)
mask = (scores >= 0.7) & (scores < 0.9)
print("mask:\n", mask)
print("masked values:", scores[mask])

# np.nonzero vs np.argwhere
rows, cols = np.nonzero(mask)
print("nonzero -> rows:", rows, "cols:", cols)
print("argwhere:\n", np.argwhere(mask))

# Ternary np.where
binary = np.where(scores >= 0.5, 1, 0)
print("binary:\n", binary)
```

**Expected Output:**
```text
mask:
 [[False False False]
  [ True False  True]]
masked values: [0.8 0.7]
nonzero -> rows: [1 1] cols: [0 2]
argwhere:
 [[1 0]
  [1 2]]
binary:
 [[0 1 0]
  [1 0 1]]
```

### 4. Fancy Indexing, `np.ix_`, `np.isin`, `np.take`, and `np.put`

```python
import numpy as np

m = np.arange(12).reshape(3, 4)

# Paired element selection vs Cartesian submatrix via np.ix_
print("paired (0,1), (2,3):", m[[0, 2], [1, 3]])
print("submatrix rows [0,2] x cols [1,3]:\n", m[np.ix_([0, 2], [1, 3])])

# Membership test: np.isin (NumPy 2.x replacement for np.in1d)
labels = np.array([[0, 2, 5], [3, 1, 2]])
keep_classes = [1, 2]
in_mask = np.isin(labels, keep_classes)
print("isin mask:\n", in_mask)

# np.take along axis=1 & in-place np.put on flattened indices
print("take cols [3, 0]:\n", np.take(m, [3, 0], axis=1))
flat_target = np.zeros((2, 3), dtype=int)
np.put(flat_target, [0, 4, 5], [10, 20])  # values cycle: 10, 20, 10
print("after np.put:\n", flat_target)
```

**Expected Output:**
```text
paired (0,1), (2,3): [ 1 11]
submatrix rows [0,2] x cols [1,3]:
 [[ 1  3]
  [ 9 11]]
isin mask:
 [[False  True False]
  [False  True  True]]
take cols [3, 0]:
 [[ 3  0]
  [ 7  4]
  [11  8]]
after np.put:
 [[10  0  0]
  [ 0 20 10]]
```

---

## Practical Real-World Examples

### 1. Image Cropping, Horizontal Flip & ROI Masking (Zero-Copy Views)

```python
import numpy as np

# Synthetic RGB image (H=6, W=8, C=3)
img = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)

# Center crop (view — zero memory allocated!)
crop = img[1:5, 2:6, :]
# Horizontal flip (negative stride view — zero memory allocated!)
flipped = crop[:, ::-1, :]
# Channel swap RGB -> BGR (fancy indexing on last axis — copy!)
bgr = img[..., [2, 1, 0]]

print("crop shape:", crop.shape, "shares_memory:", np.shares_memory(img, crop))
print("flipped shares_memory:", np.shares_memory(img, flipped))
print("bgr shares_memory:", np.shares_memory(img, bgr))
```

**Expected Output:**
```text
crop shape: (4, 4, 3) shares_memory: True
flipped shares_memory: True
bgr shares_memory: False
```

### 2. Segmentation Mask Filtering & Bounding Box Extraction

```python
import numpy as np

# Class ID map (H=5, W=6); suppose foreground classes are {2, 3}
seg_mask = np.array([
    [0, 0, 0, 0, 0, 0],
    [0, 0, 2, 2, 0, 0],
    [0, 2, 3, 2, 0, 0],
    [0, 0, 3, 3, 0, 0],
    [0, 0, 0, 0, 0, 0],
])

fg = np.isin(seg_mask, [2, 3])
coords = np.argwhere(fg)  # (N, 2) of (y, x)
y_min, x_min = coords.min(axis=0)
y_max, x_max = coords.max(axis=0)
print(f"Bounding box (y_min, x_min, y_max, x_max): ({y_min}, {x_min}, {y_max}, {x_max})")
```

**Expected Output:**
```text
Bounding box (y_min, x_min, y_max, x_max): (1, 1, 3, 3)
```

### 3. Confusion Matrix Counts & Class-Conditional Metrics via Masking

```python
import numpy as np

y_true = np.array([1, 0, 1, 1, 0, 1, 0, 0])
y_pred = np.array([1, 0, 0, 1, 1, 1, 0, 0])

tp = np.sum((y_true == 1) & (y_pred == 1))
fp = np.sum((y_true == 0) & (y_pred == 1))
fn = np.sum((y_true == 1) & (y_pred == 0))
tn = np.sum((y_true == 0) & (y_pred == 0))

precision = tp / (tp + fp)
recall = tp / (tp + fn)
print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}")
print(f"Precision={precision:.4f}, Recall={recall:.4f}")
```

**Expected Output:**
```text
TP=3, FP=1, FN=1, TN=3
Precision=0.7500, Recall=0.7500
```

---

## Common Mistakes & Solutions

### 1. Using Python `and` / `or` / `not` on boolean arrays
```python
# ❌ Raises ValueError: The truth value of an array with more than one element is ambiguous
# mask = (x > 0) and (x < 10)

# ✅ Use bitwise operators with parentheses (higher precedence than comparisons!)
mask = (x > 0) & (x < 10)
```

### 2. Chained indexing `a[i][j]` when mutating a fancy-indexed result
```python
# ❌ Mutates a temporary copy; `a` stays unchanged!
a = np.zeros((3, 3))
a[[0, 2]][:, 1] = 5  # a is STILL all zeros!

# ✅ Combine indices in a single __setitem__ call
a[np.ix_([0, 2], [1])] = 5
```

### 3. Duplicate fancy-index accumulation
```python
# ❌ Duplicate index 0 only adds once (buffer write race)!
counts = np.zeros(3, dtype=int)
idx = np.array([0, 1, 0, 0])
counts[idx] += 1   # [1, 1, 0] — WRONG!

# ✅ Use np.add.at (or np.bincount for non-negative ints)
counts = np.zeros(3, dtype=int)
np.add.at(counts, idx, 1)  # [3, 1, 0] — RIGHT!
```

### 4. Holding a tiny slice of a massive array (memory leak)
```python
# ❌ `patch` keeps the entire 2 GiB `huge_video` alive in RAM!
patch = huge_video[0, :64, :64].copy()  # ✅ call .copy() to release parent buffer
```

---

## When to Use Each Method

| Scenario | Best Choice | Reason |
|---|---|---|
| Contiguous or strided sub-region | Basic slicing `a[r0:r1, c0:c1]` | Zero-copy view, O(1) |
| Filtering elements by condition | Boolean mask `a[cond]` | Concise, vectorized |
| Picking `(row_i, col_i)` pairs | `a[rows, cols]` | Directly pairs coordinates |
| Extracting row/col submatrix | `a[np.ix_(rows, cols)]` | Avoids shape mismatch |
| Replacing values based on condition | `np.where(cond, a, b)` | Vectorized ternary |
| Coordinates of matches | `np.nonzero` / `np.argwhere` | `nonzero` plugs back into `a[...]`; `argwhere` gives `(N, ndim)` points |
| Set membership on N-D array | `np.isin(a, values)` | Preserves shape; replaces removed `np.in1d` |
| Indexing along a dynamic axis integer | `np.take(a, idx, axis=k)` | Avoids building `slice(None)` tuples |
| Checking buffer aliasing | `np.shares_memory(a, b)` | Definitive view vs copy check |

---

## Practice Exercises

1. **(Easy)** Extract the checkerboard elements (even row & even col, or odd row & odd col) from a `6 x 6` array using only slicing (hint: two slices).
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   a = np.arange(36).reshape(6, 6)
   even_even = a[::2, ::2]
   odd_odd = a[1::2, 1::2]
   print(even_even)
   print(odd_odd)
   ```
   </details>

2. **(Easy)** Replace all negative values in `x = np.array([-3, 2, -1, 0, 5, -7])` with `0` without mutating `x` (using `np.where`), and also do it in-place using boolean masking.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   x = np.array([-3, 2, -1, 0, 5, -7])
   relu_copy = np.where(x < 0, 0, x)
   x_inplace = x.copy()
   x_inplace[x_inplace < 0] = 0
   print(relu_copy, x_inplace)
   ```
   </details>

3. **(Medium)** Given a `5 x 5` matrix `m`, extract the submatrix formed by rows `[0, 2, 4]` and columns `[1, 3]` and verify it does **not** share memory with `m`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   m = np.arange(25).reshape(5, 5)
   sub = m[np.ix_([0, 2, 4], [1, 3])]
   print(sub)
   print("shares memory:", np.shares_memory(m, sub))  # False
   ```
   </details>

4. **(Medium)** For a 2D array `logits` of shape `(4, 3)`, select each row's ground-truth logit given `targets = np.array([2, 0, 1, 1])` using paired fancy indexing.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   logits = np.array([[1.0, 2.0, 3.0],
                      [4.0, 1.0, 0.0],
                      [0.5, 2.5, 1.0],
                      [1.2, 3.4, 0.8]])
   targets = np.array([2, 0, 1, 1])
   picked = logits[np.arange(len(targets)), targets]
   print(picked)  # [3.  4.  2.5 3.4]
   ```
   </details>

5. **(Medium)** Given `label_map` with class IDs `0..9`, zero out every pixel whose class is NOT in `{1, 3, 5}` using `np.isin`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   label_map = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 1]])
   keep = np.isin(label_map, [1, 3, 5])
   filtered = np.where(keep, label_map, 0)
   print(filtered)
   ```
   </details>

6. **(Advanced)** Accumulate per-class sums `out` (shape `(4,)`) from `values = np.array([1.5, 2.0, 0.5, 3.0, 1.0])` and duplicate `class_ids = np.array([1, 0, 1, 3, 1])` correctly without a loop.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   values = np.array([1.5, 2.0, 0.5, 3.0, 1.0])
   class_ids = np.array([1, 0, 1, 3, 1])
   out = np.zeros(4, dtype=np.float64)
   np.add.at(out, class_ids, values)
   print(out)  # [2. 3. 0. 3.]
   ```
   </details>

---

## Quick Revision Summary

- Basic slicing (`:`, `start:stop:step`, `...`) creates a **view** (zero-copy); fancy/boolean indexing creates a **copy**.
- Always check buffer aliasing with `np.shares_memory(a, b)` when debugging unintended mutations or RAM bloat.
- Use `&`, `|`, `~` with parentheses for compound boolean masks—never `and`/`or`/`not`.
- Use `np.ix_(rows, cols)` for Cartesian submatrix extraction, `np.add.at` for duplicate-index accumulation, and `np.isin` instead of removed `np.in1d`.
- Combine indices in one bracket expression (`a[r, c] = v`), never chained `a[r][c] = v`.

## Related Notes

- [Array Creation](./array_creation.md)
- [Array Operations](./array_operations.md)
- [Broadcasting](./broadcasting.md)
- [NumPy Cheatsheet](./numpy_cheatsheet.md)
- [PyTorch Tensors](../05_Deep_Learning/pytorch_tensors.md)
- [NumPy Exercises](../09_Practice/numpy_exercises.md)
- [NumPy One-Page Cheatsheet](../10_Quick_Revision/numpy_one_page_cheatsheet.md)
