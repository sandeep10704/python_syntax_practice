# Day 24 — PyTorch Tensors, Shapes & Vectorized Ops

> **Environment:** `torch>=2.6`, `numpy>=2.0` (Python 3.11+ recommended)  
> **Target Time:** 30–45 min · **Difficulty:** 3 Easy / 4 Medium / 3 Advanced  
> **Focus:** `from_numpy` zero-copy check, dtypes, `view`/`reshape`/`contiguous`, `permute`/`transpose`, `squeeze`/`unsqueeze`, `cat`/`stack`, `gather`/`scatter_`, `einsum` attention scores, causal mask, broadcasting, shape debugging

> **No spoilers:** Attempt all 10 problems cold before opening any hint or solution.

---

## Problem 1 (Easy) — `torch.from_numpy` Zero-Copy Shared Memory Check

### Problem Statement
Convert a C-contiguous `float32` NumPy array into two PyTorch tensors:
1. `t_shared = torch.from_numpy(arr)` (zero-copy view over NumPy memory)
2. `t_copy = torch.tensor(arr)` (independent copy)

Mutate `arr[0, 0] = 99.0` and verify that `t_shared` reflects the mutation while `t_copy` stays unchanged. Also verify that calling `torch.from_numpy(arr_f64).to(torch.float32)` breaks shared memory.

### Input
```python
import numpy as np
import torch

arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
arr_f64 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
```

### Expected Output
- Before mutation: `t_shared.data_ptr() == arr.ctypes.data` and `t_copy.data_ptr() != arr.ctypes.data`.
- After `arr[0, 0] = 99.0`:
  - `t_shared[0, 0].item() == 99.0`
  - `t_copy[0, 0].item() == 1.0`
- For `t_cast = torch.from_numpy(arr_f64).to(torch.float32)`:
  - `t_cast.data_ptr() != arr_f64.ctypes.data` (dtype conversion allocates new storage).

### Constraints
- Do not modify `t_shared` directly to verify NumPy→PyTorch aliasing.
- Include `# [2, 2]` shape comments on created tensors.

<details><summary>Hint</summary>

Compare CPU memory addresses via `t.data_ptr()` and `arr.ctypes.data`. `torch.from_numpy` preserves dtype and shares the underlying buffer on CPU only; `.to(torch.float32)` copies whenever the dtype changes.

</details>

---

## Problem 2 (Easy) — Embedding Table Byte Footprints & Dtype Promotion

### Problem Statement
A small vocabulary embedding table has shape `[V=1000, D=64]`. Create tensors of this exact shape in `float32`, `bfloat16`, `int64`, and `bool`, compute each tensor's exact byte footprint (`numel() * element_size()`), and verify PyTorch's dtype promotion rule when adding a `float32` tensor and an `int64` tensor.

### Input
```python
import torch

V, D = 1000, 64
```

### Expected Output
Exact byte footprints:
- `float32`: `256000` bytes (`4` bytes/elem)
- `bfloat16`: `128000` bytes (`2` bytes/elem)
- `int64`: `512000` bytes (`8` bytes/elem)
- `bool`: `64000` bytes (`1` byte/elem)

Promotion check:
- `(torch.ones(2, dtype=torch.float32) + torch.ones(2, dtype=torch.int64)).dtype == torch.float32`
- `torch.bfloat16` uses **half** the memory of `float32` (`bytes_bf16 * 2 == bytes_fp32`).

### Constraints
- Pass explicit `dtype=...` on every `torch.zeros(...)` creation.
- Compute bytes programmatically using `.numel() * .element_size()` (do not hardcode `4`, `2`, `8`, `1`).

<details><summary>Hint</summary>

`def tensor_bytes(t: torch.Tensor) -> int: return t.numel() * t.element_size()`.

</details>

---

## Problem 3 (Easy) — `squeeze`, `unsqueeze` & Last-Dim Normalization

### Problem Statement
Given a batch of token activations `x` (`[B=4, T=6, D=8]`) and per-sample scalar gains `scales` (`[B=4]`):
1. Align `scales` to `[4, 1, 1]` using `unsqueeze` (or `view`) and multiply into `x`.
2. Center each token vector by subtracting its own feature mean computed along `dim=-1` with `keepdim=True`.
3. Verify the extra singleton dims can be squeezed back cleanly on a `[4, 1, 1]` tensor.

### Input
```python
import torch

torch.manual_seed(0)
x = torch.randn(4, 6, 8)            # [B, T, D]
scales = torch.tensor([0.5, 1.0, 2.0, 4.0])  # [B]
```

### Expected Output
- `scales_aligned.shape == torch.Size([4, 1, 1])`
- `scales_aligned.squeeze().shape == torch.Size([4])`
- `scaled.shape == torch.Size([4, 6, 8])`
- `centered.shape == torch.Size([4, 6, 8])`
- `torch.allclose(centered.mean(dim=-1), torch.zeros(4, 6), atol=1e-6)` is `True` (zero mean per token vector!).

### Constraints
- Use `unsqueeze` (do **not** use `expand` or `repeat` to materialize `[4, 6, 8]` copies of `scales`).
- Always pass an explicit `dim=` to `.squeeze(dim=...)` when batch size might be `1` in production!

<details><summary>Hint</summary>

`scales_aligned = scales.unsqueeze(-1).unsqueeze(-1)` (or `scales[:, None, None]`). For centering: `mu = scaled.mean(dim=-1, keepdim=True)` → `[4, 6, 1]`, then `centered = scaled - mu`.

</details>

---

## Problem 4 (Medium) — `permute` vs `contiguous().view` vs `reshape` (NHWC → NCHW)

### Problem Statement
PyTorch vision layers expect channel-first **`[B, C, H, W]`**, while OpenCV/NumPy/PIL images arrive channel-last **`[B, H, W, C]`**.
1. Permute `imgs` from `[2, 3, 4, 3]` to `[2, 3, 3, 4]` (`NCHW`).
2. Prove `imgs_nchw.is_contiguous()` is `False` and calling `.view(2, -1)` directly raises `RuntimeError`.
3. Flatten cleanly using both `.contiguous().view(2, -1)` and `.reshape(2, -1)` and verify exact equality plus pixel correspondence.

### Input
```python
import torch

torch.manual_seed(7)
imgs = torch.arange(2 * 3 * 4 * 3, dtype=torch.float32).reshape(2, 3, 4, 3)  # [B, H, W, C]
```

### Expected Output
- `imgs_nchw.shape == torch.Size([2, 3, 3, 4])`
- `imgs_nchw.is_contiguous() is False`
- `imgs_nchw.view(2, -1)` raises `RuntimeError` (`view_failed = True`).
- `flat_view = imgs_nchw.contiguous().view(2, -1)` and `flat_reshape = imgs_nchw.reshape(2, -1)` both have shape `torch.Size([2, 36])` and `torch.equal(flat_view, flat_reshape)` is `True`.
- Pixel check: `imgs_nchw[b, c, h, w] == imgs[b, h, w, c]` holds for every index (`torch.equal` check at `imgs_nchw[1, 2, 0, 3] == imgs[1, 0, 3, 2]`).

### Constraints
- Use `.permute(0, 3, 1, 2)` for `NHWC → NCHW`.
- Never fix layout mismatches by calling `.reshape(B, C, H, W)` without permuting first (that scrambles spatial axes!).

<details><summary>Hint</summary>

`.view()` requires contiguous memory and raises `RuntimeError` on strided `permute()` outputs. `.reshape()` returns a view if possible and silently copies when non-contiguous.

</details>

---

## Problem 5 (Medium) — `torch.stack` vs `torch.cat` (Batching vs Concatenation)

### Problem Statement
You have 3 transformer chunk tensors, each of shape `[T=4, D=8]`. Contrast all three combination patterns:
1. Batch them into a new leading dimension → `[3, 4, 8]`
2. Concatenate them end-to-end along sequence time → `[12, 8]`
3. Fuse them side-by-side along feature dimension → `[4, 24]`

### Input
```python
import torch

torch.manual_seed(1)
c0 = torch.randn(4, 8)  # [T, D]
c1 = torch.randn(4, 8)  # [T, D]
c2 = torch.randn(4, 8)  # [T, D]
chunks = [c0, c1, c2]
```

### Expected Output
- `batched.shape == torch.Size([3, 4, 8])` and `torch.equal(batched[1], c1)`
- `seq_cat.shape == torch.Size([12, 8])` and `torch.equal(seq_cat[4:8], c1)`
- `feat_cat.shape == torch.Size([4, 24])` and `torch.equal(feat_cat[:, 8:16], c1)`

### Constraints
- Use `torch.stack` for creating a new axis and `torch.cat` for joining along an existing axis.
- No Python copying loops.

<details><summary>Hint</summary>

Rule of thumb: `stack` increases rank (`ndim + 1`), while `cat` preserves rank (`ndim`) by growing one existing dimension.

</details>

---

## Problem 6 (Medium) — Token-Level Log-Prob Indexing with `torch.gather`

### Problem Statement
Given normalized log-probabilities `log_probs` (`[B=2, T=2, V=3]`) and target token IDs `targets` (`[B=2, T=2]`), use `torch.gather` (no Python loops!) to extract the log-probability assigned to every gold target token and compute the mean negative log-likelihood (NLL).

### Input
```python
import torch
import torch.nn.functional as F

log_probs = torch.tensor([
    [[-0.2, -2.0, -3.0], [-1.5, -0.3, -2.5]],
    [[-2.2, -0.4, -1.8], [-0.1, -3.0, -4.0]],
], dtype=torch.float32)  # [B=2, T=2, V=3]
targets = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)  # [B=2, T=2]
```

### Expected Output
- `picked.shape == torch.Size([2, 2])`
- `picked` equals `[[-0.2, -0.3], [-0.4, -0.1]]`
- `nll == 0.25` (exact: `(0.2 + 0.3 + 0.4 + 0.1) / 4`)
- Matches `F.nll_loss(log_probs.reshape(-1, 3), targets.reshape(-1))` (`torch.isclose`).

### Constraints
- Must use `torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)`.
- `targets` must have dtype `torch.long` (`int64`).

<details><summary>Hint</summary>

`gather` requires `index` to have the **same number of dimensions** as the source tensor (`[B, T, 1]` matching `[B, T, V]`), then `.squeeze(-1)` removes the trailing size-1 axis.

</details>

---

## Problem 7 (Medium) — Label Smoothing via `scatter_`

### Problem Statement
Create a label-smoothed target distribution matrix of shape `[B=4, C=5]` from integer class indices `labels` (`[4]`) with smoothing factor `eps = 0.1` — using `scatter_` (no `F.one_hot`, no loops). Every off-target class gets `eps / C = 0.02`, and the gold class gets `(1 - eps) + eps / C = 0.92`.

### Input
```python
import torch

labels = torch.tensor([0, 2, 4, 1], dtype=torch.long)  # [B=4]
C, eps = 5, 0.1
```

### Expected Output
- `smooth.shape == torch.Size([4, 5])`
- `torch.allclose(smooth.sum(dim=-1), torch.ones(4))` is `True` (valid probability rows).
- Gold entries equal `0.92` (`smooth[torch.arange(4), labels] == 0.92`).
- Off-target entries all equal `0.02`.

### Constraints
- Initialize with `torch.full((B, C), eps / C, dtype=torch.float32)` and call `.scatter_(dim=1, index=labels.unsqueeze(1), value=(1.0 - eps) + eps / C)`.

<details><summary>Hint</summary>

Note the trailing underscore in `.scatter_()` denotes an **in-place** mutation. Passing a scalar `value=` lets you write the gold probability cleanly without allocating a tensor of ones.

</details>

---

## Problem 8 (Advanced) — Multi-Head Attention Scores via `torch.einsum`

### Problem Statement
Given query, key, and value tensors `Q`, `K`, `V` each of shape `[B=2, H=4, T=5, Dh=8]`, implement scaled dot-product multi-head attention using **`torch.einsum`** (without reshaping or calling `.transpose`). Verify exact numerical parity with the standard `@` / `.transpose(-2, -1)` formula and confirm every attention row sums to `1.0`.

### Input
```python
import math
import torch
import torch.nn.functional as F

torch.manual_seed(42)
B, H, T, Dh = 2, 4, 5, 8
Q = torch.randn(B, H, T, Dh)  # [B, H, T, Dh]
K = torch.randn(B, H, T, Dh)  # [B, H, T, Dh]
V = torch.randn(B, H, T, Dh)  # [B, H, T, Dh]
```

### Expected Output
- `scores.shape == torch.Size([2, 4, 5, 5])` (scaled by `1 / sqrt(8) ≈ 0.353553`)
- `attn.shape == torch.Size([2, 4, 5, 5])` with `torch.allclose(attn.sum(dim=-1), torch.ones(B, H, T))`
- `out.shape == torch.Size([2, 4, 5, 8])`
- `torch.allclose(out, out_ref, atol=1e-5)` where `out_ref = F.softmax((Q @ K.transpose(-2, -1)) / math.sqrt(Dh), dim=-1) @ V`.

### Constraints
- Use `torch.einsum("bhid,bhjd->bhij", Q, K)` for scores and `torch.einsum("bhij,bhjd->bhid", attn, V)` for weighted values.
- Divide by `math.sqrt(Dh)` before softmax to prevent logit saturation as `Dh` grows.

<details><summary>Hint</summary>

Query index `i` attends over key index `j` while contracting head dimension `d`: `"bhid,bhjd->bhij"`.

</details>

---

## Problem 9 (Advanced) — Causal Self-Attention Mask + Padding Mask Composition

### Problem Statement
Build a combined boolean attention mask for a decoder batch `[B=2, T=4]` where:
- Sequence 0 has all 4 tokens valid: `[True, True, True, True]`
- Sequence 1 has 2 valid tokens + 2 right-padded tokens: `[True, True, False, False]`

Combine a lower-triangular causal mask `[T, T]` (`torch.tril`) with the padding mask (`[B, T]`) so that **query `i` may attend to key `j` only if `j <= i` AND key `j` is valid (not padding)**. Apply the mask using `torch.finfo(scores.dtype).min` (numeric-safe for fp16/bf16!) and compute softmax weights.

### Input
```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, H, T = 2, 2, 4
scores = torch.randn(B, H, T, T)  # [B, H, T, T]
pad_mask = torch.tensor([
    [True, True, True, True],    # seq 0: length 4
    [True, True, False, False],  # seq 1: length 2
], dtype=torch.bool)             # [B, T]
```

### Expected Output
- `allowed.shape == torch.Size([2, 1, 4, 4])` (broadcasts across `H`)
- Upper triangle (`j > i`) of `attn` is strictly `0.0` for both sequences.
- For sequence 1 (`b=1`), key columns `2` and `3` have strictly `0.0` attention weight for all queries.
- No `NaN`s exist anywhere in `attn`, and **all rows sum to `1.0`** (`torch.allclose(attn.sum(dim=-1), torch.ones(B, H, T))`).
  *(Because query `0` is valid in both sequences, every row has at least `j=0` unmasked!)*

### Constraints
- Fill disallowed positions (`~allowed`) with `torch.finfo(scores.dtype).min` (works even if converted to `float16` where `-1e9` would overflow to `-inf`!).
- Do not modify `scores` in place (use `.masked_fill(...)`).

<details><summary>Hint</summary>

`causal = torch.tril(torch.ones(T, T, dtype=torch.bool))` (`[T, T]`). Combine via `allowed = causal.unsqueeze(0).unsqueeze(0) & pad_mask[:, None, None, :]` → `[B, 1, T, T]`. Then `masked_scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)`.

</details>

---

## Problem 10 (Advanced) — Shape-Bug Autopsy: Fix 3 Classic Tensor Bugs

### Problem Statement
The snippet below contains **3 classic silent/crashing PyTorch shape bugs**:
1. **Missing `keepdim=True`:** Subtracting feature mean `x.mean(dim=-1)` (`[2, 3]`) from `x` (`[2, 3, 4]`) crashes (or broadcasts wrongly if `T == D`!).
2. **Accidental `[B, B]` broadcasting loss:** Computing MSE between `preds` (`[4, 1]`) and `targets` (`[4]`) silently broadcasts to `[4, 4]` instead of elementwise `[4]`, producing a completely wrong scalar loss!
3. **Wrong spatial flatten:** Flattening `fmap` (`[B=2, C=3, H=4, W=5]`) into token sequence `[B, H*W, C]` via `fmap.reshape(2, 20, 3)` scrambles channels and spatial pixels instead of permuting first!

Fix all 3 bugs and assert every invariant passes.

### Input
```python
import torch

torch.manual_seed(9)
# Bug 1: centering token vectors
x = torch.randn(2, 3, 4)            # [B, T, D]
# Bug 2: regression target shape mismatch
preds = torch.tensor([[1.0], [2.0], [3.0], [4.0]])  # [B, 1]
targets = torch.tensor([1.0, 2.0, 3.0, 4.0])        # [B]  -> exact loss MUST be 0.0!
# Bug 3: NCHW -> sequence tokens [B, H*W, C]
fmap = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)  # [B, C, H, W]

# --- BUGGY CODE (DO NOT KEEP!) ---
# x_centered = x - x.mean(dim=-1)
# bad_loss = ((preds - targets) ** 2).mean()   # broadcasts to [4, 4] != 0.0!
# bad_tokens = fmap.reshape(2, 20, 3)          # mixes C, H, W!
```

### Expected Output
- Bug 1 fix: `x_centered.shape == torch.Size([2, 3, 4])` and `torch.allclose(x_centered.mean(dim=-1), torch.zeros(2, 3), atol=1e-6)`
- Bug 2 fix: `good_loss.item() == 0.0` (while buggy broadcast loss is `2.5`!)
- Bug 3 fix: `good_tokens.shape == torch.Size([2, 20, 3])` and pixel token `0` of batch `1` equals channel vector across `C`: `torch.equal(good_tokens[1, 0, :], fmap[1, :, 0, 0])`

### Constraints
- Fix Bug 1 with `keepdim=True`.
- Fix Bug 2 with `.squeeze(-1)` (or `targets.unsqueeze(-1)` / explicit shape assertion).
- Fix Bug 3 with `.permute(0, 2, 3, 1).reshape(B, H * W, C)`.

<details><summary>Hint</summary>

Notice why Bug 2 is so terrifying in real training: PyTorch emits **no error**, just silently computes pairwise differences `(preds[i] - targets[j])²` for all `i, j`! For `[1, 2, 3, 4]`, the average squared difference across all 16 pairs is `40 / 16 = 2.5` instead of `0.0`.

</details>

---

**Navigation:** [← Day 23](./day_23.md) · [30-Day Index](./README.md) · [Day 25 →](./day_25.md)  
**[Check Solutions](./solutions/day_24_solutions.md)**
