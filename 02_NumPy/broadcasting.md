# Broadcasting in NumPy

Broadcasting lets NumPy perform arithmetic between arrays of different shapes **without copying data** by virtually stretching size-1 (or missing leading) dimensions via zero-stride views. It is the exact same rule set used by PyTorch, JAX, and TensorFlow, making it foundational for batch normalization, attention biases, image channel scaling, and pairwise distance matrices.

> **The Exact 3-Rule Broadcasting Algorithm**
> Given two arrays `A` and `B`:
> 1. **Prepend `1`s to the shorter shape** (align shapes from the **right** / trailing dimension) until both have the same `ndim`.
> 2. **Check axis compatibility** from right to left: two dimensions `d1` and `d2` are compatible if and only if **`d1 == d2`** OR **`d1 == 1`** OR **`d2 == 1`**. Otherwise, NumPy raises `ValueError: operands could not be broadcast together`.
> 3. **Output shape** along each axis is `max(d1, d2)`. A dimension of size `1` is stretched via **stride `0`** (zero extra RAM).

---

## Visual Shape-Alignment Tables

### Compatible Examples

| Array `A` | Array `B` | Aligned `A` | Aligned `B` | Result Shape | Typical Use Case |
|---|---|---|---|---|---|
| `(4, 3)` | `()` (scalar) | `(4, 3)` | `(1, 1)` | `(4, 3)` | Scaling logits or image pixels |
| `(4, 3)` | `(3,)` | `(4, 3)` | `(1, 3)` | `(4, 3)` | Adding bias vector to batch |
| `(4, 3)` | `(4, 1)` | `(4, 3)` | `(4, 1)` | `(4, 3)` | Row-wise mean/norm subtraction |
| `(32, 3, 224, 224)` | `(3, 1, 1)` | `(32, 3, 224, 224)` | `(1, 3, 1, 1)` | `(32, 3, 224, 224)` | Channel-wise NCHW ImageNet norm |
| `(32, 224, 224, 3)` | `(3,)` | `(32, 224, 224, 3)` | `(1, 1, 1, 3)` | `(32, 224, 224, 3)` | Channel-wise NHWC ImageNet norm |
| `(N, 1, D)` | `(1, M, D)` | `(N, 1, D)` | `(1, M, D)` | `(N, M, D)` | Pairwise difference tensor |
| `(3,)` | `(3, 1)` | `(1, 3)` | `(3, 1)` | `(3, 3)` | Outer grid / **common bug!** |

### Incompatible Examples (Raise `ValueError`)

| Array `A` | Array `B` | Aligned `A` | Aligned `B` | Failing Axis | Fix |
|---|---|---|---|---|---|
| `(4, 3)` | `(4,)` | `(4, 3)` | `(1, 4)` | Last axis: `3 != 4` | `B[:, None]` → `(4, 1)` |
| `(32, 3, 224, 224)` | `(3,)` | `(32, 3, 224, 224)` | `(1, 1, 1, 3)` | Last axis: `224 != 3` | `B[:, None, None]` → `(3, 1, 1)` |
| `(5, 2)` | `(5, 3)` | `(5, 2)` | `(5, 3)` | Last axis: `2 != 3` | Incompatible (reshape/rethink math) |

---

## Important Syntax

| Syntax | Purpose | Example |
|---|---|---|
| `a[:, None]` / `a[:, np.newaxis]` | Insert axis of length `1` (zero-copy view) | `(N,)` → `(N, 1)` |
| `np.expand_dims(a, axis=k)` | Insert axis of length `1` at `axis` (tuple supported) | `np.expand_dims(mu, axis=(1, 2))` |
| `np.broadcast_to(a, shape)` | Read-only zero-copy broadcast view | `np.broadcast_to(bias, (32, 10))` |
| `np.broadcast_arrays(a, b, ...)` | Return broadcast views of all inputs | `A_b, B_b = np.broadcast_arrays(a, b)` |
| `np.broadcast_shapes(s1, s2, ...)` | Compute output shape without allocating arrays | `np.broadcast_shapes((N, 1, D), (M, D))` |
| `sum(axis=..., keepdims=True)` | Preserve size-`1` axis for immediate broadcasting | `x - x.mean(axis=1, keepdims=True)` |

---

## Commonly Used Methods & Functions

| Function / Idiom | Returns | Mutability / Memory | Notes |
|---|---|---|---|
| `np.newaxis` (alias of `None`) | **View** | Zero-copy | Preferred concise idiom: `v[:, None]`, `c[:, None, None]`. |
| `np.expand_dims(a, axis)` | **View** | Zero-copy | Cleaner than `None` when `axis` is computed dynamically or a tuple. |
| `np.broadcast_to(a, shape)` | **Read-only view** | Zero-copy (stride 0) | Writing raises `ValueError: assignment destination is read-only`. |
| `np.broadcast_arrays(*args)` | List of read-only views | Zero-copy | Useful for debugging exact aligned shapes before an op. |
| `np.broadcast_shapes(*shapes)` | Tuple | O(1) metadata | Validate shapes in unit tests without allocating huge tensors. |
| `np.outer(a, b)` | 2D copy | Allocates `(len(a), len(b))` | Same math as `a[:, None] * b[None, :]`. |

---

## Syntax Examples with Expected Outputs

### 1. Axis Insertion (`None` / `np.newaxis` / `expand_dims`)

```python
import numpy as np

v = np.array([10, 20, 30])          # (3,)
row = v[None, :]                    # (1, 3)
col = v[:, np.newaxis]              # (3, 1)
print("row shape:", row.shape, "col shape:", col.shape)
print("row + col:\n", row + col)

# Multi-axis insertion with expand_dims (for NCHW channel stats)
mean_c = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # (3,)
mean_nchw = np.expand_dims(mean_c, axis=(1, 2))             # (3, 1, 1)
print("mean_nchw shape:", mean_nchw.shape)
print("broadcast result shape:", np.broadcast_shapes((8, 3, 224, 224), mean_nchw.shape))
```

**Expected Output:**
```text
row shape: (1, 3) col shape: (3, 1)
row + col:
 [[20 30 40]
  [30 40 50]
  [40 50 60]]
mean_nchw shape: (3, 1, 1)
broadcast result shape: (8, 3, 224, 224)
```

### 2. Zero-Copy `broadcast_to` & Stride Inspection

```python
import numpy as np

bias = np.array([1.0, 2.0, 3.0])
b_view = np.broadcast_to(bias, (4, 3))
print("b_view shape:", b_view.shape)
print("b_view strides:", b_view.strides)  # stride 0 on axis 0 -> zero copy!
print("shares memory:", np.shares_memory(bias, b_view))
print("writeable:", b_view.flags["WRITEABLE"])
```

**Expected Output:**
```text
b_view shape: (4, 3)
b_view strides: (0, 8)
shares memory: True
writeable: False
```

---

## Practical Real-World Examples

### 1. Feature Standardization & Channel-Wise Batch Normalization

```python
import numpy as np

# Tabular batch (N=3 samples, D=2 features)
X = np.array([[1.0, 10.0],
              [3.0, 20.0],
              [5.0, 30.0]], dtype=np.float32)

mu = X.mean(axis=0, keepdims=True)   # (1, 2)
std = X.std(axis=0, keepdims=True)   # (1, 2)
X_norm = (X - mu) / std
print("mu:", mu, "std:", np.round(std, 4))
print("X_norm:\n", np.round(X_norm, 4))

# Image batch normalization (NCHW): shape (B=2, C=3, H=2, W=2)
imgs = np.ones((2, 3, 2, 2), dtype=np.float32) * 0.5
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
sd   = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
imgs_norm = (imgs - mean) / sd
print("imgs_norm shape:", imgs_norm.shape)
print("per-channel normalized values:", np.round(imgs_norm[0, :, 0, 0], 4))
```

**Expected Output:**
```text
mu: [[ 3. 20.]] std: [[1.633  8.165 ]]
X_norm:
 [[-1.2247 -1.2247]
  [ 0.      0.    ]
  [ 1.2247  1.2247]]
imgs_norm shape: (2, 3, 2, 2)
per-channel normalized values: [0.0655 0.1964 0.4178]
```

### 2. Pairwise Euclidean Distance Matrix (k-NN / Clustering)

```python
import numpy as np

A = np.array([[0.0, 0.0],
              [3.0, 4.0]])               # (N=2, D=2)
B = np.array([[0.0, 0.0],
              [3.0, 0.0],
              [0.0, 4.0]])               # (M=3, D=2)

# Expand to (N, 1, D) - (1, M, D) -> (N, M, D)
diff = A[:, None, :] - B[None, :, :]
dists = np.sqrt(np.sum(diff ** 2, axis=-1))  # (N, M)
print("diff shape:", diff.shape)
print("pairwise distances:\n", dists)
```

**Expected Output:**
```text
diff shape: (2, 3, 2)
pairwise distances:
 [[0. 3. 4.]
  [5. 4. 3.]]
```

> **Memory Tip for Large `(N, M, D)`**: Materializing `(N, M, D)` uses `N * M * D * 8` bytes. When `N, M >= 5000`, use the algebraic identity $\|a-b\|^2 = \|a\|^2 + \|b\|^2 - 2 a \cdot b$ with `@` and clip tiny negatives to `0.0` before `np.sqrt`.

---

## Common Mistakes & Solutions

### 1. Silent Broadcasting Bug: `(N,)` + `(N, 1)` → `(N, N)`!
This is the **#1 silent ML bug** (e.g., adding predictions `(N,)` and labels `(N, 1)` in MSE/BCE loss!).

```python
# ❌ NO ERROR RAISED — silently creates an (N, N) matrix of garbage!
y_true = np.array([1.0, 2.0, 3.0])         # (3,)
y_pred = np.array([[1.0], [2.0], [3.0]])   # (3, 1)
loss = np.mean((y_true - y_pred) ** 2)     # 2.0 instead of 0.0!!

# ✅ Squeeze or enforce identical shapes before computing loss
assert y_true.shape == y_pred.squeeze().shape
loss = np.mean((y_true - y_pred.squeeze()) ** 2)  # 0.0
```

### 2. Forgetting `keepdims=True` when subtracting row statistics
```python
# ❌ (3, 4) - (3,) fails because trailing dims 4 != 3!
X = np.ones((3, 4))
# centered = X - X.mean(axis=1)  # ValueError!

# ✅ Keep axis size 1 so it aligns cleanly with (3, 4)
centered = X - X.mean(axis=1, keepdims=True)  # (3, 4) - (3, 1) -> (3, 4)
```

### 3. In-place broadcasting cannot grow the target array
```python
# ❌ Output shape (3,) cannot hold broadcast shape (4, 3)!
a = np.zeros(3)
b = np.ones((4, 3))
# a += b  # ValueError: non-broadcastable output operand with shape (3,)

# ✅ Target must already have the full broadcast shape
b += a  # OK: (4, 3) absorbs (3,)
```

### 4. Trying to mutate a `np.broadcast_to` view
```python
# ❌ Multiple logical elements point to the same byte (stride 0)
v = np.broadcast_to(np.zeros(3), (4, 3))
# v[0, 0] = 1  # ValueError: assignment destination is read-only

# ✅ Call .copy() if you need a writable materialized array
v_mut = np.broadcast_to(np.zeros(3), (4, 3)).copy()
v_mut[0, 0] = 1
```

---

## When to Use Each Method

| Need | Best Choice | Why |
|---|---|---|
| Add/subtract vector along a specific axis | `arr[:, None]` or `keepdims=True` | Zero-copy, readable, matches PyTorch |
| Insert axis programmatically from variable | `np.expand_dims(arr, axis=k)` | Handles dynamic int/tuple `axis` cleanly |
| Channel-wise image normalization (NCHW) | `stats.reshape(1, C, 1, 1)` | Unambiguous explicit 4D alignment |
| Pairwise distance on small/medium sets | `A[:, None, :] - B[None, :, :]` | Exact, readable, no cancellation error |
| Pairwise distance on large sets (`N > 5000`) | `a2 + b2.T - 2*(A @ B.T)` + `np.clip(..., 0, None)` | Avoids O(N·M·D) RAM blowup |
| Pre-check compatibility without RAM cost | `np.broadcast_shapes(s1, s2)` | Pure tuple math |
| Materialize a repeated array to mutate | `np.broadcast_to(x, shape).copy()` | Faster/clearer than nested loops |

---

## Practice Exercises

1. **(Easy)** Without running code first, predict the broadcast output shape (or `ValueError`) for: (a) `(8, 1, 6, 1)` & `(7, 1, 5)`, (b) `(5, 4)` & `(5,)`, (c) `(2, 1)` & `(1, 3, 4)`. Verify with `np.broadcast_shapes`.
   <details><summary>Solution</summary>

   - (a) `(8, 7, 6, 5)`
   - (b) `ValueError` (last axis `4 != 5`)
   - (c) `(1, 2, 4)`? Wait — align from the right: `(1, 2, 1)` and `(1, 3, 4)` → axis 1 has `2 != 3` → **`ValueError`**!
   ```python
   import numpy as np
   print(np.broadcast_shapes((8, 1, 6, 1), (7, 1, 5)))
   for pair in [((5, 4), (5,)), ((2, 1), (1, 3, 4))]:
       try:
           print(pair, "->", np.broadcast_shapes(*pair))
       except ValueError as e:
           print(pair, "-> ValueError:", e)
   ```
   </details>

2. **(Easy)** Normalize each row of a `(4, 3)` matrix `M` to have zero mean and unit variance using `keepdims=True`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   M = np.arange(12, dtype=np.float32).reshape(4, 3)
   M_norm = (M - M.mean(axis=1, keepdims=True)) / M.std(axis=1, keepdims=True)
   print(np.round(M_norm, 4))
   ```
   </details>

3. **(Medium)** Create a `10 x 10` multiplication table using only `np.arange(1, 11)` and broadcasting (no loops, no `np.outer`).
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   r = np.arange(1, 11)
   table = r[:, None] * r[None, :]
   print(table)
   ```
   </details>

4. **(Medium)** Normalize an **NCHW** RGB image batch of shape `(4, 3, 32, 32)` with ImageNet `mean = [0.485, 0.456, 0.406]` and `std = [0.229, 0.224, 0.225]`, then repeat the exact same normalization for **NHWC** shape `(4, 32, 32, 3)`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
   std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

   nchw = np.random.default_rng(0).random((4, 3, 32, 32), dtype=np.float32)
   nchw_norm = (nchw - mean[None, :, None, None]) / std[None, :, None, None]

   nhwc = np.transpose(nchw, (0, 2, 3, 1))
   nhwc_norm = (nhwc - mean) / std
   print(nchw_norm.shape, nhwc_norm.shape)
   ```
   </details>

5. **(Medium)** Compute the pairwise **Manhattan (L1)** distance matrix between `A` `(N, D)` and `B` `(M, D)` using broadcasting.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   A = np.array([[0, 0], [1, 2]])
   B = np.array([[1, 0], [0, 3], [2, 2]])
   l1 = np.sum(np.abs(A[:, None, :] - B[None, :, :]), axis=-1)
   print(l1)  # [[1, 3, 4], [2, 2, 1]]
   ```
   </details>

6. **(Advanced)** Add a causal attention mask (upper triangle set to `-1e9`, diagonal and lower triangle `0`) to a batched attention score tensor `scores` of shape `(B, H, T, T)` via broadcasting without copying the mask `B * H` times.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   B, H, T = 2, 4, 3
   scores = np.zeros((B, H, T, T), dtype=np.float32)
   mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)  # (T, T)
   masked_scores = scores + mask  # broadcasts across (B, H)
   print(masked_scores[0, 0])
   ```
   </details>

---

## Quick Revision Summary

- Align shapes from the **right**; dimensions match if equal or `1`; output dim is `max`.
- Broadcasting uses **stride `0`** (zero-copy view)—fast and memory-free until the binary op materializes its output.
- Always guard against the **`(N,) - (N, 1) -> (N, N)`** silent loss bug by checking shapes explicitly.
- Use `keepdims=True` after reductions when the next line subtracts or divides the original tensor.
- Use `np.broadcast_shapes(...)` to verify tensor pipelines without allocating memory.

## Related Notes

- [Indexing and Slicing](./indexing_and_slicing.md)
- [Reshaping and Dimensions](./reshaping_and_dimensions.md)
- [Aggregation and Statistics](./aggregation_and_statistics.md)
- [Linear Algebra](./linear_algebra.md)
- [NumPy Cheatsheet](./numpy_cheatsheet.md)
- [PyTorch Tensors](../05_Deep_Learning/pytorch_tensors.md)
- [NumPy Exercises](../09_Practice/numpy_exercises.md)
- [NumPy One-Page Cheatsheet](../10_Quick_Revision/numpy_one_page_cheatsheet.md)
