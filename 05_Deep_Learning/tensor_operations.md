# Tensor Operations

> **Version note:** Written for **PyTorch 2.x (2.6+)**. `einsum`, `mT`, `unflatten`, and `torch.matmul` broadcasting follow PyTorch 2.x semantics. Always annotate tensor shapes in your code (e.g., `# [B, C, H, W]`) — most DL bugs are silent shape mismatches.

This guide covers shape manipulation, indexing, linear algebra, reductions, broadcasting, in-place mutation traps, and a side-by-side NumPy ↔ PyTorch API mapping.

---

## Important Syntax

| Operation | Syntax | Shape Effect |
|---|---|---|
| Slice / fancy / boolean mask | `x[:, ::2]`, `x[idx]`, `x[x > 0]` | Bool mask flattens result to 1D |
| Zero-copy reshape | `x.view(B, -1)` | Requires contiguous memory |
| Safe reshape | `x.reshape(B, -1)` | Returns view if contiguous, else copies |
| Make contiguous | `x.contiguous()` | Materializes row-major copy if needed |
| Reorder all dims | `x.permute(0, 3, 1, 2)` | `[B, H, W, C]` → `[B, C, H, W]` (view, non-contiguous) |
| Swap 2 dims | `x.transpose(1, 2)` | Swaps dims 1 & 2 (view, non-contiguous) |
| Matrix transpose | `x.mT` (batched), `x.T` (2D only) | Avoid `.T` on >2D tensors (deprecated warning) |
| Add / remove size-1 dim | `x.unsqueeze(dim)` / `x.squeeze(dim)` | Always pass `dim=` to `squeeze`! |
| Join along existing dim | `torch.cat([a, b], dim=0)` | `[B, D] + [B, D]` → `[2B, D]` |
| Join along **new** dim | `torch.stack([a, b], dim=0)` | `[B, D] + [B, D]` → `[2, B, D]` |
| Split by size / chunks | `torch.split(x, sizes, dim=1)` / `torch.chunk(x, n, dim=1)` | Returns tuple of views |
| Matrix multiplication | `a @ b` / `torch.matmul(a, b)` | Supports 1D, 2D, and batched ND broadcasting |
| Strict 3D batched matmul | `torch.bmm(a, b)` | `[B, M, K] @ [B, K, N]` → `[B, M, N]` (no broadcasting) |
| Einstein summation | `torch.einsum("bhqd,bhkd->bhqk", q, k)` | Attention scores `[B, H, Q, K]` |
| Reduction keeping rank | `x.mean(dim=-1, keepdim=True)` | `[B, T, D]` → `[B, T, 1]` (broadcast-ready) |
| Conditional select | `torch.where(cond, a, b)` | Broadcasts `cond`, `a`, `b` |

---

## Commonly Used Methods & Functions

| Function / Method | Notes |
|---|---|
| `x.flatten(start_dim=1)` | `[B, C, H, W]` → `[B, C*H*W]` (preserves batch dim `B`) |
| `x.unflatten(dim, sizes)` | `[B, 12]` with `dim=1, sizes=(3, 4)` → `[B, 3, 4]` |
| `x.expand(*sizes)` | Zero-copy broadcast view (use `-1` to keep dim; no memory allocated) |
| `x.repeat(*sizes)` | Copies data by tiling along each dim |
| `x.repeat_interleave(k, dim=...)` | Repeats each element `k` times consecutively |
| `torch.gather(x, dim, index)` | Selects values along `dim` using `index` of matching rank |
| `x.scatter_(dim, index, src)` | In-place scatter into `x` (useful for one-hot / masking) |
| `torch.topk(x, k, dim=-1)` | Returns `(values, indices)` namedtuple |
| `torch.sort(x, dim=-1, descending=False)` | Returns `(values, indices)` |
| `x.clamp(min=0.0, max=1.0)` | Element-wise clip (non-mutating; `clamp_` is in-place) |
| `torch.linalg.norm(x, dim=-1, keepdim=True)` | L2 norm (prefer over legacy `torch.norm`) |
| `torch.unbind(x, dim=0)` | Removes dim and returns tuple of slices |
| `torch.einsum(eq, *ops)` | Expressive contractions, outer products, traces, batch matmul |

---

## Syntax Examples with Expected Outputs

### 1. `view` vs `reshape` vs `contiguous` + `permute` / `transpose`

```python
import torch

x = torch.arange(24).reshape(2, 3, 4)  # [B=2, H=3, W=4]
xt = x.transpose(1, 2)                 # [B=2, W=4, H=3] (view, non-contiguous)
print(xt.shape, xt.is_contiguous(), xt.stride())
# Output: torch.Size([2, 4, 3]) False (12, 1, 4)

# xt.view(2, -1)  # RuntimeError: view size is not compatible with input tensor's size and stride
v = xt.contiguous().view(2, -1)        # [2, 12]
r = xt.reshape(2, -1)                  # [2, 12] (auto-copies only if needed)
print(v.shape, torch.equal(v, r))
# Output: torch.Size([2, 12]) True
```

### 2. `squeeze`, `unsqueeze`, `cat`, `stack`, `split`, `chunk`

```python
import torch

a = torch.tensor([[1, 2], [3, 4]])  # [2, 2]
b = torch.tensor([[5, 6], [7, 8]])  # [2, 2]

print(torch.cat([a, b], dim=0).shape)    # [4, 2]
print(torch.cat([a, b], dim=1).shape)    # [2, 4]
print(torch.stack([a, b], dim=0).shape)  # [2, 2, 2]
# Output:
# torch.Size([4, 2])
# torch.Size([2, 4])
# torch.Size([2, 2, 2])

u = a.unsqueeze(1)                       # [2, 1, 2]
s = u.squeeze(1)                         # [2, 2] (explicit dim protects B=1 batches!)
print(u.shape, s.shape)
# Output: torch.Size([2, 1, 2]) torch.Size([2, 2])

big = torch.arange(10)                   # [10]
print(torch.split(big, [2, 3, 5]))       # exact sizes
print(torch.chunk(big, 3))               # up to 3 chunks (last may be smaller)
# Output:
# (tensor([0, 1]), tensor([2, 3, 4]), tensor([5, 6, 7, 8, 9]))
# (tensor([0, 1, 2, 3]), tensor([4, 5, 6, 7]), tensor([8, 9]))
```

### 3. `matmul` / `@`, `bmm`, and `einsum`

```python
import torch

# Batched attention scores via einsum vs matmul
B, H, T, D = 2, 4, 5, 8
q = torch.randn(B, H, T, D)  # [2, 4, 5, 8]
k = torch.randn(B, H, T, D)  # [2, 4, 5, 8]

scores_mm = (q @ k.mT) / (D ** 0.5)                      # [2, 4, 5, 5]
scores_ei = torch.einsum("bhqd,bhkd->bhqk", q, k) / (D ** 0.5)  # [2, 4, 5, 5]
print(scores_mm.shape, torch.allclose(scores_mm, scores_ei, atol=1e-6))
# Output: torch.Size([2, 4, 5, 5]) True

# Strict 3D batched matmul (no broadcasting)
A = torch.ones(3, 2, 4)  # [3, 2, 4]
B_mat = torch.ones(3, 4, 5)  # [3, 4, 5]
print(torch.bmm(A, B_mat).shape)
# Output: torch.Size([3, 2, 5])
```

### 4. Reductions (`dim=`, `keepdim=True`) & Broadcasting

```python
import torch

x = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])  # [2, 3]

mean_keep = x.mean(dim=1, keepdim=True)   # [2, 1]
centered = x - mean_keep                  # [2, 3] - [2, 1] -> [2, 3] (broadcasts cleanly!)
print(mean_keep.shape, centered)
# Output:
# torch.Size([2, 1]) tensor([[-1.,  0.,  1.],
#         [-1.,  0.,  1.]])

# max/min with dim= returns (values, indices)
vals, idxs = x.max(dim=1)  # values: [2], indices: [2]
print(vals, idxs)
# Output: tensor([3., 6.]) tensor([2, 2])
```

### 5. Indexing, boolean masking & `torch.where`

```python
import torch

logits = torch.tensor([[0.1, 2.0, -1.0],
                       [3.0, 0.5, 0.2]])  # [2, 3]
mask = logits > 0.5                       # [2, 3] bool
print(logits[mask])                       # flattened 1D of matching entries
# Output: tensor([2., 3.])

# Clamp negatives to 0 without losing shape
clipped = torch.where(logits > 0, logits, torch.zeros_like(logits))  # [2, 3]
print(clipped)
# Output:
# tensor([[0.1000, 2.0000, 0.0000],
#         [3.0000, 0.5000, 0.2000]])
```

---

## NumPy ↔ PyTorch API Mapping

| NumPy | PyTorch | Key Difference |
|---|---|---|
| `arr.reshape(...)` | `x.reshape(...)` / `x.view(...)` | `view` requires contiguous memory |
| `arr.transpose(0, 3, 1, 2)` | `x.permute(0, 3, 1, 2)` | PyTorch `transpose` only swaps **2** dims |
| `arr.swapaxes(1, 2)` | `x.transpose(1, 2)` / `x.swapaxes(1, 2)` | Same behavior |
| `np.expand_dims(arr, axis=0)` | `x.unsqueeze(dim=0)` | `dim=` instead of `axis=` |
| `np.squeeze(arr, axis=1)` | `x.squeeze(dim=1)` | `dim=` instead of `axis=` |
| `np.concatenate([a, b], axis=0)` | `torch.cat([a, b], dim=0)` | Name: `cat` |
| `np.stack([a, b], axis=0)` | `torch.stack([a, b], dim=0)` | Identical |
| `np.sum(a, axis=1, keepdims=True)` | `x.sum(dim=1, keepdim=True)` | **Singular** `keepdim` (not `keepdims`!) |
| `np.clip(a, 0, 1)` | `x.clamp(0, 1)` | Also `torch.clip` alias exists |
| `np.tile(a, (2, 3))` | `x.repeat(2, 3)` | `repeat` tiles whole tensor |
| `np.repeat(a, 2, axis=0)` | `x.repeat_interleave(2, dim=0)` | Watch out: opposite name from NumPy! |
| `np.linalg.norm(a, axis=-1)` | `torch.linalg.norm(x, dim=-1)` | `dim=` instead of `axis=` |
| `np.copy(a)` | `x.clone()` | Preserves autograd graph in PyTorch |
| `a.astype(np.float32)` | `x.to(torch.float32)` / `x.float()` | `to()` also handles device moves |
| `np.random.seed(42)` | `torch.manual_seed(42)` | Plus CUDA seed / `Generator` |

---

## Practical Real-World Examples

### 1. Splitting a fused QKV projection into multi-head tensors

```python
import torch

B, T, D_model, n_heads = 4, 16, 64, 8
head_dim = D_model // n_heads  # 8

# Output of nn.Linear(D_model, 3 * D_model)
qkv = torch.randn(B, T, 3 * D_model)  # [4, 16, 192]

q, k, v = qkv.chunk(3, dim=-1)  # each [4, 16, 64]
q = q.view(B, T, n_heads, head_dim).transpose(1, 2)  # [4, 8, 16, 8]
k = k.view(B, T, n_heads, head_dim).transpose(1, 2)  # [4, 8, 16, 8]
v = v.view(B, T, n_heads, head_dim).transpose(1, 2)  # [4, 8, 16, 8]

attn = torch.softmax((q @ k.mT) / (head_dim ** 0.5), dim=-1)  # [4, 8, 16, 16]
out = attn @ v                                                 # [4, 8, 16, 8]

# Merge heads back: transpose -> contiguous -> view
out = out.transpose(1, 2).contiguous().view(B, T, D_model)     # [4, 16, 64]
print(out.shape)
# Output: torch.Size([4, 16, 64])
```

### 2. Gathering predicted class log-probabilities (RL / label indexing)

```python
import torch

log_probs = torch.tensor([[-0.2, -2.0, -3.5],
                          [-1.8, -0.3, -1.5]])  # [B=2, C=3]
actions = torch.tensor([0, 1])                  # [B=2]

# gather requires same rank as source: [B] -> [B, 1]
chosen = torch.gather(log_probs, dim=1, index=actions.unsqueeze(1)).squeeze(1)  # [2]
print(chosen)
# Output: tensor([-0.2000, -0.3000])
```

### 3. Patchifying an image `[B, C, H, W]` → ViT tokens `[B, N_patches, P*P*C]`

```python
import torch

B, C, H, W, P = 2, 3, 32, 32, 8
imgs = torch.randn(B, C, H, W)  # [2, 3, 32, 32]

patches = (
    imgs.view(B, C, H // P, P, W // P, P)     # [2, 3, 4, 8, 4, 8]
        .permute(0, 2, 4, 1, 3, 5)            # [2, 4, 4, 3, 8, 8]
        .reshape(B, (H // P) * (W // P), -1)  # [2, 16, 192]
)
print(patches.shape)
# Output: torch.Size([2, 16, 192])
```

---

## Common Mistakes & Solutions

| Mistake | ❌ Wrong | ✅ Right |
|---|---|---|
| Bare `.squeeze()` wipes batch dim when `B=1` | `out = logits.squeeze()` (`[1, 10]` → `[10]`, breaks loss!) | `out = logits.squeeze(-1)` or `squeeze(dim=1)` |
| Calling `.view()` after `.permute()`/`.transpose()` | `x.permute(0, 2, 1).view(B, -1)` → `RuntimeError` | `x.permute(0, 2, 1).contiguous().view(B, -1)` or `.reshape(B, -1)` |
| **In-place ops `_` breaking autograd** | `y = x.relu(); y.add_(1.0)` (or `h[:, 0] = 0`) → `RuntimeError: modified by an inplace operation` | Use out-of-place: `y = x.relu() + 1.0` |
| Confusing `repeat` vs `repeat_interleave` | `x.repeat(2)` expecting `[a, a, b, b]` (gives `[a, b, a, b]`) | `x.repeat_interleave(2)` for `[a, a, b, b]` |
| Missing `keepdim=True` before subtracting mean | `x - x.mean(dim=1)` (`[2, 3] - [2]` → shape error or wrong broadcast!) | `x - x.mean(dim=1, keepdim=True)` (`[2, 3] - [2, 1]`) |
| Calling `x.T` on a 3D/4D tensor | `k.T` (reverses ALL dims `[B, H, T, D]` → `[D, T, H, B]`!) | `k.mT` (transposes only last 2 dims `[B, H, D, T]`) |
| Using `dim=` mismatch in `torch.cat` vs `torch.stack` | `torch.cat([img1, img2], dim=0)` on `[3, H, W]` → `[6, H, W]` | `torch.stack([img1, img2], dim=0)` → `[2, 3, H, W]` |
| Passing `keepdims=True` (NumPy habit) | `x.sum(dim=1, keepdims=True)` → `TypeError` | `x.sum(dim=1, keepdim=True)` |
| Unintended broadcasting `[B, 1] - [B]` | `pred - target` when shapes are `[32, 1]` and `[32]` → **`[32, 32]`**! | Ensure matching shapes: `pred.squeeze(-1) - target` (`[32]`) |

> **In-place ops warning (`_` suffix):** Methods ending in `_` (`add_`, `mul_`, `relu_`, `zero_`, `copy_`, `fill_`, `clamp_`, `masked_fill_`) mutate storage directly. PyTorch increments the tensor's `_version` counter; if autograd saved that tensor for backward (e.g., `relu`, `sigmoid`, `batchnorm`, matmul inputs), backward crashes. Reserve in-place ops for `torch.no_grad()` / `inference_mode()`, initialization, or optimizer updates.

---

## When to Use Each Method

| Need | Prefer | Over | Reason |
|---|---|---|---|
| Reshape unknown contiguity | `x.reshape(...)` | `x.view(...)` | Safe on transposed/permuted tensors; still zero-copy if contiguous |
| Assert zero-copy reshape | `x.view(...)` | `x.reshape(...)` | Fails loudly instead of silently allocating a copy |
| Swap last 2 dims in batched tensors | `x.mT` | `x.T` | `x.T` reverses every axis; `x.mT` only swaps `(-2, -1)` |
| Combine existing batch dimension | `torch.cat(ts, dim=0)` | `torch.stack` | Keeps rank unchanged |
| Form a batch from individual samples | `torch.stack(ts, dim=0)` | `torch.cat` | Adds new leading batch axis |
| Broadcast without allocating memory | `x.expand(...)` | `x.repeat(...)` | Zero-copy virtual strides (don't mutate expanded view) |
| Complex multi-axis contractions | `torch.einsum(...)` | nested `permute`/`bmm` | Self-documenting shapes; less transpose clutter |

---

## Practice Exercises

1. **(Easy)** Given `x = torch.arange(1, 7).reshape(2, 3)`, subtract each row's sum from its elements using `keepdim=True` so the output stays `[2, 3]`.
   <details><summary>Solution</summary>

   ```python
   import torch

   x = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)  # [2, 3]
   out = x - x.sum(dim=1, keepdim=True)                       # [2, 3]
   print(out)
   # tensor([[-5., -4., -3.],
   #         [-8., -7., -6.]])
   ```
   </details>

2. **(Easy)** Stack three `[3, 64, 64]` image tensors into a `[3, 3, 64, 64]` batch, then concatenate two such batches along the batch dimension to get `[6, 3, 64, 64]`.
   <details><summary>Solution</summary>

   ```python
   import torch

   imgs = [torch.randn(3, 64, 64) for _ in range(3)]
   b1 = torch.stack(imgs, dim=0)        # [3, 3, 64, 64]
   b2 = torch.stack(imgs, dim=0)        # [3, 3, 64, 64]
   combined = torch.cat([b1, b2], dim=0)  # [6, 3, 64, 64]
   print(combined.shape)
   ```
   </details>

3. **(Medium)** Compute pairwise squared Euclidean distances between `A` (`[M, D]`) and `B` (`[N, D]`) purely with broadcasting or matrix multiplication (no Python loops), producing shape `[M, N]`.
   <details><summary>Solution</summary>

   ```python
   import torch

   A = torch.randn(5, 8)  # [M=5, D=8]
   B = torch.randn(7, 8)  # [N=7, D=8]

   # Broadcasting: [M, 1, D] - [1, N, D] -> [M, N, D] -> sum -> [M, N]
   dists_sq = ((A.unsqueeze(1) - B.unsqueeze(0)) ** 2).sum(dim=-1)  # [5, 7]

   # Equivalent matmul identity (lower memory for large M, N):
   a2 = (A ** 2).sum(dim=1, keepdim=True)  # [M, 1]
   b2 = (B ** 2).sum(dim=1, keepdim=True).mT  # [1, N]
   dists_sq_mm = (a2 + b2 - 2.0 * (A @ B.mT)).clamp(min=0.0)  # [5, 7]
   print(dists_sq.shape, torch.allclose(dists_sq, dists_sq_mm, atol=1e-4))
   ```
   </details>

4. **(Medium)** Using `torch.einsum`, compute: (a) batch matrix multiplication `[B, M, K], [B, K, N] -> [B, M, N]`, (b) batch trace `[B, N, N] -> [B]`, and (c) outer product `[M], [N] -> [M, N]`.
   <details><summary>Solution</summary>

   ```python
   import torch

   A = torch.randn(4, 3, 5)
   B_mat = torch.randn(4, 5, 6)
   bmm_out = torch.einsum("bmk,bkn->bmn", A, B_mat)       # [4, 3, 6]

   sq = torch.randn(4, 5, 5)
   traces = torch.einsum("bii->b", sq)                    # [4]

   u, v = torch.randn(3), torch.randn(7)
   outer = torch.einsum("i,j->ij", u, v)                  # [3, 7]
   print(bmm_out.shape, traces.shape, outer.shape)
   ```
   </details>

5. **(Advanced)** Given logits `[B, C]` and a target vector `targets` of shape `[B]`, construct a one-hot mask with `scatter_` (no `F.one_hot`) and compute the cosine similarity matrix between rows of `X` (`[B, D]`) with shape `[B, B]`.
   <details><summary>Solution</summary>

   ```python
   import torch

   B, C, D = 4, 5, 16
   targets = torch.tensor([0, 2, 4, 1])                       # [4]
   one_hot = torch.zeros(B, C).scatter_(1, targets.unsqueeze(1), 1.0)  # [4, 5]

   X = torch.randn(B, D)                                      # [4, 16]
   X_norm = X / torch.linalg.norm(X, dim=-1, keepdim=True).clamp(min=1e-8)
   cos_sim = X_norm @ X_norm.mT                               # [4, 4]
   print(one_hot.shape, cos_sim.shape)
   ```
   </details>

6. **(Advanced)** Explain and fix this silent broadcasting bug: `pred = model(x)` has shape `[32, 1]` and `y` has shape `[32]`; `loss = ((pred - y) ** 2).mean()` runs with no error yet produces completely wrong gradients.
   <details><summary>Solution</summary>

   ```python
   import torch

   pred = torch.randn(32, 1)  # [32, 1]
   y = torch.randn(32)        # [32]

   # BUG: [32, 1] - [32] broadcasts to [32, 32] (all pairs!)
   print("buggy shape:", (pred - y).shape)          # torch.Size([32, 32])

   # FIX: align shapes explicitly before subtracting
   diff = pred.squeeze(-1) - y                      # [32]
   loss = (diff ** 2).mean()                        # []
   print("fixed shape:", diff.shape)                # torch.Size([32])
   ```
   </details>

---

## Quick Revision Summary

- Always annotate shapes (`# [B, C, H, W]`, `# [B, T, D]`). Most silent bugs are `[B, 1] - [B] → [B, B]` broadcasts.
- `reshape()` is safe on non-contiguous tensors; `view()` requires contiguous memory.
- `permute()` reorders all dims; `transpose()` swaps 2 dims; `mT` transposes the last 2 dims safely.
- `cat()` joins on an existing dim; `stack()` creates a **new** dim.
- Always use `dim=` with `squeeze()` and `keepdim=True` before broadcasting reductions back.
- Avoid in-place ops (`_` suffix) inside autograd graphs.

## Related Notes

- Prev: [PyTorch Tensors](./pytorch_tensors.md)
- Next: [Autograd and Gradients](./autograd_and_gradients.md)
- Next: [Neural Networks](./neural_networks.md)
- Cross-ref: [NumPy Array Operations](../02_NumPy/array_operations.md) · [NumPy Indexing and Slicing](../02_NumPy/indexing_and_slicing.md)
