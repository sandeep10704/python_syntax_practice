# Day 24 Solutions — PyTorch Tensors, Shapes & Vectorized Ops

> **Environment:** `torch>=2.6`, `numpy>=2.0`  
> [← Back to Day 24 Problems](../day_24.md)

---

## Solution 1 — `torch.from_numpy` Zero-Copy Shared Memory Check

```python
import numpy as np
import torch

arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)      # [2, 2]
arr_f64 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)  # [2, 2]

t_shared = torch.from_numpy(arr)               # [2, 2] zero-copy view
t_copy = torch.tensor(arr)                     # [2, 2] independent copy
t_cast = torch.from_numpy(arr_f64).to(torch.float32)  # [2, 2] copy due to cast

assert t_shared.data_ptr() == arr.ctypes.data
assert t_copy.data_ptr() != arr.ctypes.data
assert t_cast.data_ptr() != arr_f64.ctypes.data

arr[0, 0] = 99.0
assert t_shared[0, 0].item() == 99.0
assert t_copy[0, 0].item() == 1.0
print("Shared[0,0]:", t_shared[0, 0].item(), "| Copy[0,0]:", t_copy[0, 0].item())
```

**Key Takeaway:** `torch.from_numpy` is zero-copy on CPU **only** when the dtype stays identical. Always prefer `torch.tensor(arr)` when you must isolate a tensor from later NumPy buffer mutations (e.g., reused dataloader buffers).

---

## Solution 2 — Embedding Table Byte Footprints & Dtype Promotion

```python
import torch

V, D = 1000, 64

def tensor_bytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()

emb_fp32 = torch.zeros(V, D, dtype=torch.float32)  # [1000, 64]
emb_bf16 = torch.zeros(V, D, dtype=torch.bfloat16) # [1000, 64]
ids_i64 = torch.zeros(V, D, dtype=torch.int64)     # [1000, 64]
mask_b = torch.zeros(V, D, dtype=torch.bool)       # [1000, 64]

assert tensor_bytes(emb_fp32) == 256000
assert tensor_bytes(emb_bf16) == 128000
assert tensor_bytes(ids_i64) == 512000
assert tensor_bytes(mask_b) == 64000
assert tensor_bytes(emb_bf16) * 2 == tensor_bytes(emb_fp32)

promoted = torch.ones(2, dtype=torch.float32) + torch.ones(2, dtype=torch.int64)
assert promoted.dtype == torch.float32
print("Bytes -> fp32:", tensor_bytes(emb_fp32), "bf16:", tensor_bytes(emb_bf16),
      "int64:", tensor_bytes(ids_i64), "bool:", tensor_bytes(mask_b))
```

**Key Takeaway:** Storing model weights and activations in `bfloat16` cuts VRAM footprint in half with the same exponent range as `float32` (no `GradScaler` required on modern GPUs).

---

## Solution 3 — `squeeze`, `unsqueeze` & Last-Dim Normalization

```python
import torch

torch.manual_seed(0)
x = torch.randn(4, 6, 8)                      # [B, T, D]
scales = torch.tensor([0.5, 1.0, 2.0, 4.0])   # [B]

scales_aligned = scales.unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1] (zero-copy view)
scaled = x * scales_aligned                          # [B, T, D]
mu = scaled.mean(dim=-1, keepdim=True)               # [B, T, 1]
centered = scaled - mu                               # [B, T, D]

assert scales_aligned.shape == torch.Size([4, 1, 1])
assert scales_aligned.squeeze(dim=(1, 2)).shape == torch.Size([4])
assert scaled.shape == torch.Size([4, 6, 8])
assert centered.shape == torch.Size([4, 6, 8])
assert torch.allclose(centered.mean(dim=-1), torch.zeros(4, 6), atol=1e-6)
print("centered shape:", tuple(centered.shape), "| max |mean|:", centered.mean(dim=-1).abs().max().item())
```

**Key Takeaway:** Avoid bare `.squeeze()` in production models — if `B == 1`, bare `.squeeze()` accidentally collapses the batch dimension too! Always specify `dim=...`.

---

## Solution 4 — `permute` vs `contiguous().view` vs `reshape` (NHWC → NCHW)

```python
import torch

torch.manual_seed(7)
imgs = torch.arange(2 * 3 * 4 * 3, dtype=torch.float32).reshape(2, 3, 4, 3)  # [B, H, W, C]

imgs_nchw = imgs.permute(0, 3, 1, 2)  # [B, C, H, W] = [2, 3, 3, 4]
assert imgs_nchw.shape == torch.Size([2, 3, 3, 4])
assert imgs_nchw.is_contiguous() is False

view_failed = False
try:
    _ = imgs_nchw.view(2, -1)
except RuntimeError:
    view_failed = True

flat_view = imgs_nchw.contiguous().view(2, -1)  # [2, 36]
flat_reshape = imgs_nchw.reshape(2, -1)         # [2, 36]

assert view_failed is True
assert flat_view.shape == torch.Size([2, 36])
assert torch.equal(flat_view, flat_reshape)
assert torch.equal(imgs_nchw[1, 2, 0, 3], imgs[1, 0, 3, 2])
print("view failed as expected:", view_failed, "| flat shape:", tuple(flat_reshape.shape))
```

**Key Takeaway:** `permute()` only changes tensor strides (O(1), zero-copy), leaving memory non-contiguous. `.contiguous()` copies into row-major order so `.view()` succeeds; `.reshape()` handles that automatically when needed.

---

## Solution 5 — `torch.stack` vs `torch.cat` (Batching vs Concatenation)

```python
import torch

torch.manual_seed(1)
c0 = torch.randn(4, 8)  # [T, D]
c1 = torch.randn(4, 8)  # [T, D]
c2 = torch.randn(4, 8)  # [T, D]
chunks = [c0, c1, c2]

batched = torch.stack(chunks, dim=0)  # [3, 4, 8] — new batch axis
seq_cat = torch.cat(chunks, dim=0)    # [12, 8]   — concat along T
feat_cat = torch.cat(chunks, dim=-1)  # [4, 24]   — concat along D

assert batched.shape == torch.Size([3, 4, 8]) and torch.equal(batched[1], c1)
assert seq_cat.shape == torch.Size([12, 8]) and torch.equal(seq_cat[4:8], c1)
assert feat_cat.shape == torch.Size([4, 24]) and torch.equal(feat_cat[:, 8:16], c1)
print("stack:", tuple(batched.shape), "| cat dim=0:", tuple(seq_cat.shape), "| cat dim=-1:", tuple(feat_cat.shape))
```

**Key Takeaway:** Use `torch.stack` when building a batch from identically shaped examples (`[T, D]` → `[B, T, D]`), and `torch.cat` when merging sequences or concatenating multi-branch features.

---

## Solution 6 — Token-Level Log-Prob Indexing with `torch.gather`

```python
import torch
import torch.nn.functional as F

log_probs = torch.tensor([
    [[-0.2, -2.0, -3.0], [-1.5, -0.3, -2.5]],
    [[-2.2, -0.4, -1.8], [-0.1, -3.0, -4.0]],
], dtype=torch.float32)  # [B=2, T=2, V=3]
targets = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)  # [B=2, T=2]

picked = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # [B, T]
nll = -picked.mean()
nll_ref = F.nll_loss(log_probs.reshape(-1, 3), targets.reshape(-1))

assert picked.shape == torch.Size([2, 2])
assert torch.allclose(picked, torch.tensor([[-0.2, -0.3], [-0.4, -0.1]]))
assert torch.isclose(nll, torch.tensor(0.25))
assert torch.isclose(nll, nll_ref)
print("picked:\n", picked, "\nNLL:", nll.item())
```

**Key Takeaway:** `torch.gather` along `dim=-1` is the exact vectorized building block behind cross-entropy loss, DPO/RLHF log-prob scoring, and top-k candidate gathering.

---

## Solution 7 — Label Smoothing via `scatter_`

```python
import torch

labels = torch.tensor([0, 2, 4, 1], dtype=torch.long)  # [B=4]
B, C, eps = labels.size(0), 5, 0.1

off_val = eps / C
on_val = (1.0 - eps) + off_val

smooth = torch.full((B, C), off_val, dtype=torch.float32)        # [4, 5]
smooth.scatter_(dim=1, index=labels.unsqueeze(1), value=on_val)  # [4, 5]

assert smooth.shape == torch.Size([4, 5])
assert torch.allclose(smooth.sum(dim=-1), torch.ones(B))
assert torch.allclose(smooth[torch.arange(B), labels], torch.full((B,), 0.92))
# Confirm every non-gold entry equals 0.02
mask = torch.ones_like(smooth, dtype=torch.bool)
mask.scatter_(dim=1, index=labels.unsqueeze(1), value=False)
assert torch.allclose(smooth[mask], torch.tensor(0.02))
print(smooth)
```

**Key Takeaway:** `scatter_` requires `dim`, `index` (dtype `int64`, matching rank), and `src` or scalar `value`. Remember: in-place `scatter_` on leaf tensors requiring grad raises an error in autograd — use out-of-place `.scatter(...)` if differentiating through the destination tensor.

---

## Solution 8 — Multi-Head Attention Scores via `torch.einsum`

```python
import math
import torch
import torch.nn.functional as F

torch.manual_seed(42)
B, H, T, Dh = 2, 4, 5, 8
Q = torch.randn(B, H, T, Dh)  # [B, H, T, Dh]
K = torch.randn(B, H, T, Dh)  # [B, H, T, Dh]
V = torch.randn(B, H, T, Dh)  # [B, H, T, Dh]

scores = torch.einsum("bhid,bhjd->bhij", Q, K) / math.sqrt(Dh)  # [B, H, T, T]
attn = F.softmax(scores, dim=-1)                                # [B, H, T, T]
out = torch.einsum("bhij,bhjd->bhid", attn, V)                  # [B, H, T, Dh]

scores_ref = (Q @ K.transpose(-2, -1)) / math.sqrt(Dh)          # [B, H, T, T]
out_ref = F.softmax(scores_ref, dim=-1) @ V                     # [B, H, T, Dh]

assert scores.shape == torch.Size([2, 4, 5, 5])
assert attn.shape == torch.Size([2, 4, 5, 5])
assert out.shape == torch.Size([2, 4, 5, 8])
assert torch.allclose(attn.sum(dim=-1), torch.ones(B, H, T), atol=1e-6)
assert torch.allclose(out, out_ref, atol=1e-5)
print("out shape:", tuple(out.shape), "| max diff vs matmul:", (out - out_ref).abs().max().item())
```

**Key Takeaway:** `einsum` documents exact axis semantics right in the formula string. For maximum GPU throughput on modern PyTorch 2.x, prefer `F.scaled_dot_product_attention(Q, K, V)` (dispatches FlashAttention/SDPA kernels automatically).

---

## Solution 9 — Causal Self-Attention Mask + Padding Mask Composition

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, H, T = 2, 2, 4
scores = torch.randn(B, H, T, T)  # [B, H, T, T]
pad_mask = torch.tensor([
    [True, True, True, True],
    [True, True, False, False],
], dtype=torch.bool)              # [B, T]

causal = torch.tril(torch.ones(T, T, dtype=torch.bool))          # [T, T]
allowed = causal[None, None, :, :] & pad_mask[:, None, None, :]  # [B, 1, T, T]

masked_scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)  # [B, H, T, T]
attn = F.softmax(masked_scores, dim=-1)                                      # [B, H, T, T]

upper_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
assert allowed.shape == torch.Size([2, 1, 4, 4])
assert torch.all(attn[:, :, upper_mask] == 0.0)
assert torch.all(attn[1, :, :, 2:] == 0.0)
assert torch.isfinite(attn).all()
assert torch.allclose(attn.sum(dim=-1), torch.ones(B, H, T), atol=1e-6)
print("Seq 1 head 0 attn:\n", attn[1, 0].round(decimals=3))
```

**Key Takeaway:** Always use `torch.finfo(scores.dtype).min` rather than hardcoded `-1e9` (which overflows in `float16`, max magnitude `65504`). Beware of rows where *every* key is masked (all-pad sequence): softmax over all `-inf` produces `NaN`.

---

## Solution 10 — Shape-Bug Autopsy: Fix 3 Classic Tensor Bugs

```python
import torch

torch.manual_seed(9)
x = torch.randn(2, 3, 4)                             # [B, T, D]
preds = torch.tensor([[1.0], [2.0], [3.0], [4.0]])   # [B, 1]
targets = torch.tensor([1.0, 2.0, 3.0, 4.0])         # [B]
fmap = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)  # [B, C, H, W]

# Demonstrate silent bug #2
bad_loss = ((preds - targets) ** 2).mean()           # broadcasts [4,1] - [4] -> [4,4]!
assert torch.isclose(bad_loss, torch.tensor(2.5))

# Fix 1: preserve last axis with keepdim=True
x_centered = x - x.mean(dim=-1, keepdim=True)        # [2, 3, 4] - [2, 3, 1]
assert x_centered.shape == torch.Size([2, 3, 4])
assert torch.allclose(x_centered.mean(dim=-1), torch.zeros(2, 3), atol=1e-6)

# Fix 2: align [B, 1] and [B] explicitly before subtracting
good_loss = ((preds.squeeze(-1) - targets) ** 2).mean()  # [4] - [4] -> scalar 0.0
assert good_loss.item() == 0.0

# Fix 3: permute NHWC before flattening spatial grid H*W
B, C, H, W = fmap.shape
good_tokens = fmap.permute(0, 2, 3, 1).reshape(B, H * W, C)  # [2, 20, 3]
assert good_tokens.shape == torch.Size([2, 20, 3])
assert torch.equal(good_tokens[1, 0, :], fmap[1, :, 0, 0])
print(f"bad_loss={bad_loss.item():.2f} vs good_loss={good_loss.item():.2f} | tokens={tuple(good_tokens.shape)}")
```

**Key Takeaway:** Always add inline `# [B, T, D]` shape comments and `assert preds.shape == targets.shape` around loss calculations — silent broadcasting bugs degrade models without ever raising an exception!

---

[← Back to Day 24 Problems](../day_24.md) · [30-Day Index](../README.md) · [Day 25 Problems →](../day_25.md)
