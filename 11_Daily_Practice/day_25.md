# Day 25 — PyTorch Autograd, `Dataset`/`DataLoader`, Modules & Training Loops

> **Environment:** `torch>=2.6` (Python 3.11+ recommended)  
> **Target Time:** 30–45 min · **Difficulty:** 3 Easy / 4 Medium / 3 Advanced  
> **Focus:** `requires_grad`, `.backward()`, `zero_grad(set_to_none=True)`, `torch.inference_mode`, `clip_grad_norm_`, custom `Dataset`, `collate_fn` + `pad_sequence`, `CrossEntropyLoss` vs `BCEWithLogitsLoss`, parameter counting/freezing, modern **`torch.amp.autocast`**, **`weights_only=True`** checkpointing

> **No spoilers:** Attempt all 10 problems cold before opening any hint or solution.

---

## Problem 1 (Easy) — Autograd Basics & the Gradient Accumulation Trap

### Problem Statement
Compute the scalar squared error loss `L = (w * x + b - y) ** 2` using PyTorch autograd with leaf parameters `w` and `b` (`requires_grad=True`).
1. Run `.backward()` once and verify `w.grad` and `b.grad` match exact calculus.
2. Recompute `L` and call `.backward()` a second time **without** clearing grads — prove gradients silently double!
3. Reset gradients to `None` (equivalent to `optimizer.zero_grad(set_to_none=True)`), run a fresh `.backward()`, and verify exact analytical values return.

### Input
```python
import torch

x = torch.tensor(2.0)
y = torch.tensor(5.0)
w = torch.tensor(1.5, requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)
```

### Expected Output
- Forward pass: `pred == 3.5`, `loss == 2.25`
- First `.backward()`: `w.grad == -6.0`, `b.grad == -3.0` (`2 * (3.5 - 5.0) * [2.0, 1.0]`)
- Second `.backward()` without reset: `w.grad == -12.0`, `b.grad == -6.0`
- After `w.grad = None; b.grad = None` and third `.backward()`: `w.grad == -6.0`, `b.grad == -3.0`.

### Constraints
- Do not call `.detach()` on `w` or `b` when computing `L`.
- Reset gradients via `= None` (not `.zero_()`).

<details><summary>Hint</summary>

By design, PyTorch **adds** new gradients into `.grad` during `.backward()` (which enables gradient accumulation across micro-batches). Setting `.grad = None` releases the tensor memory and avoids a redundant zero-fill kernel.

</details>

---

## Problem 2 (Easy) — Parameter Counting & Backbone Freezing

### Problem Statement
Construct a 3-layer MLP (`Linear(16, 32) -> ReLU -> Linear(32, 16) -> ReLU -> Linear(16, 4)`). Freeze the first two linear layers (`requires_grad = False`) for linear-probe fine-tuning, count total vs trainable vs frozen parameters, and run one `AdamW` step proving the backbone stays bit-identical while only the classification head updates.

### Input
```python
import torch
import torch.nn as nn

torch.manual_seed(42)
model = nn.Sequential(
    nn.Linear(16, 32),  # 16*32 + 32 = 544
    nn.ReLU(),
    nn.Linear(32, 16),  # 32*16 + 16 = 528
    nn.ReLU(),
    nn.Linear(16, 4),   # 16*4 + 4   = 68
)
x = torch.randn(8, 16)          # [B=8, D=16]
y = torch.randint(0, 4, (8,))   # [B=8]
```

### Expected Output
- `total_params == 1140` (`544 + 528 + 68`)
- `trainable_params == 68`
- `frozen_params == 1072`
- After one optimizer step:
  - `model[0].weight.grad is None` and `torch.equal(model[0].weight, w0_before)`
  - `model[2].weight.grad is None` and `torch.equal(model[2].weight, w2_before)`
  - `not torch.equal(model[4].weight, w4_before)` (head updated!).

### Constraints
- Pass only trainable parameters to the optimizer: `filter(lambda p: p.requires_grad, model.parameters())`.
- Use `torch.optim.AdamW` and `optimizer.zero_grad(set_to_none=True)`.

<details><summary>Hint</summary>

`total = sum(p.numel() for p in model.parameters())` and `trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)`. Clone initial weights with `.detach().clone()` before stepping!

</details>

---

## Problem 3 (Easy) — `model.eval()` & `torch.inference_mode()`

### Problem Statement
Build a small block containing `nn.BatchNorm1d(8)` and `nn.Dropout(p=0.5)`. Demonstrate the exact behavioral difference between training mode and inference mode:
1. In `model.train()`, two forward passes on the same batch produce **different** outputs (dropout randomness) and update `BatchNorm1d.running_mean`.
2. In `model.eval()` inside `with torch.inference_mode():`, two forward passes are **bit-identical**, `out.requires_grad` is `False`, and `running_mean` does **not** change.

### Input
```python
import torch
import torch.nn as nn

torch.manual_seed(0)
net = nn.Sequential(
    nn.Linear(8, 8),
    nn.BatchNorm1d(8),
    nn.Dropout(p=0.5),
)
x = torch.randn(16, 8)  # [B=16, D=8]
```

### Expected Output
- Train mode: `not torch.allclose(y_train_1, y_train_2)` and `running_mean` changed from initial zeros.
- Eval + `torch.inference_mode()`:
  - `torch.equal(y_eval_1, y_eval_2)` is `True`
  - `y_eval_1.requires_grad is False`
  - `torch.equal(rm_after_eval, rm_before_eval)` is `True` (no stats drift!).

### Constraints
- Use `torch.inference_mode()` (PyTorch 2.x modern standard — faster than legacy `torch.no_grad()`).
- Remember `torch.inference_mode()` does **not** disable Dropout or freeze BatchNorm — you still must call `net.eval()`!

<details><summary>Hint</summary>

Clone `net[1].running_mean.detach().clone()` before and after each block to verify exact mutation vs immutability.

</details>

---

## Problem 4 (Medium) — Custom Map-Style `Dataset` & Seeded `DataLoader`

### Problem Statement
Implement a custom map-style `TabularDataset(Dataset)` storing feature tensor `X` (`[N, D]`, `float32`) and label tensor `y` (`[N]`, `int64`) with length validation (`len(X) == len(y)`). Wrap it in two `DataLoader` instances using `batch_size=10`, `shuffle=True`, and identically seeded `torch.Generator().manual_seed(42)`. Verify exact batch shapes (including partial last batch!) and deterministic shuffling parity.

### Input
```python
import torch
from torch.utils.data import DataLoader, Dataset

torch.manual_seed(0)
X = torch.randn(25, 6)          # [N=25, D=6]
y = torch.randint(0, 3, (25,))  # [N=25]
```

### Expected Output
- `len(ds) == 25` and `ds[0]` returns `(x_i [6], y_i [])`.
- With `drop_last=False`: `len(loader) == 3`, batch sizes are `[10, 10, 5]`.
- With `drop_last=True`: `len(loader_drop) == 2`, batch sizes are `[10, 10]`.
- Two `DataLoader`s seeded with `torch.Generator().manual_seed(42)` yield **bit-identical** first batches (`torch.equal`).

### Constraints
- Subclass `torch.utils.data.Dataset` and implement `__len__` and `__getitem__`.
- Pass `generator=torch.Generator().manual_seed(42)` to `DataLoader`.

<details><summary>Hint</summary>

Raise `ValueError` in `__init__` if `X.size(0) != y.size(0)`. Passing a dedicated `torch.Generator` keeps DataLoader shuffling isolated from global RNG state.

</details>

---

## Problem 5 (Medium) — Variable-Length Sequence Batching (`collate_fn` + `pad_sequence`)

### Problem Statement
NLP sequences inside a batch have different lengths (`[3]`, `[5]`, `[2]`, `[4]`). Write a custom `collate_fn(batch)` using `torch.nn.utils.rnn.pad_sequence(..., batch_first=True, padding_value=0)` that returns:
- `padded_ids`: `[B, T_max]` (`torch.long`)
- `attention_mask`: `[B, T_max]` (`torch.bool`, `True` for real tokens, `False` for pad)
- `lengths`: `[B]` (`torch.long`)
- `labels`: `[B]` (`torch.long`)

### Input
```python
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

samples = [
    (torch.tensor([11, 12, 13]), 1),
    (torch.tensor([21, 22, 23, 24, 25]), 0),
    (torch.tensor([31, 32]), 1),
    (torch.tensor([41, 42, 43, 44]), 0),
]
```

### Expected Output
- `padded_ids.shape == torch.Size([4, 5])`, `dtype == torch.long`
- `attention_mask.shape == torch.Size([4, 5])`, `dtype == torch.bool`
- `lengths.tolist() == [3, 5, 2, 4]`
- `labels.tolist() == [1, 0, 1, 0]`
- `torch.equal(attention_mask.sum(dim=1), lengths)` is `True`
- Every padded position satisfies `padded_ids[~attention_mask] == 0`.

### Constraints
- Do not pad in Python loops; use `pad_sequence(..., batch_first=True, padding_value=0)`.
- Build `attention_mask` vectorized via `torch.arange(T_max).unsqueeze(0) < lengths.unsqueeze(1)`.

<details><summary>Hint</summary>

Unpack `seqs, lbls = zip(*batch)`, record `lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)`, pad with `pad_sequence(seqs, batch_first=True, padding_value=0)`, and broadcast `arange[None, :] < lengths[:, None]` to create `attention_mask`.

</details>

---

## Problem 6 (Medium) — `CrossEntropyLoss` vs `BCEWithLogitsLoss` (Exact Parity & Stability)

### Problem Statement
Verify the exact math and numerical stability of PyTorch's two core classification losses:
1. Multiclass: show `nn.CrossEntropyLoss()(logits, targets)` matches manual `-F.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).mean()`.
2. Binary: show `nn.BCEWithLogitsLoss()(z, t)` matches `nn.BCELoss()(torch.sigmoid(z), t)` on extreme logits `[-50.0, 0.0, 50.0]` without producing `NaN`, and verify the exact analytical mean loss (`log(2) / 3 ≈ 0.231049`).

### Input
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

logits_mc = torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]], dtype=torch.float32)  # [2, 3]
targets_mc = torch.tensor([0, 1], dtype=torch.long)                                # [2]

logits_bin = torch.tensor([-50.0, 0.0, 50.0], dtype=torch.float32).unsqueeze(-1)   # [3, 1]
targets_bin = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32).unsqueeze(-1)     # [3, 1]
```

### Expected Output
- Multiclass: `ce_loss ≈ 0.31854` and `torch.isclose(ce_loss, ce_manual, atol=1e-5)` is `True`.
- Binary: `bce_logits ≈ 0.231049` (exact `ln(2) / 3`), finite (`torch.isfinite(bce_logits)`), and matches `nn.BCELoss()(torch.sigmoid(logits_bin), targets_bin)`.
- Note: `targets_bin` must be `float32` matching `logits_bin.shape` (`[B, 1]`), while `targets_mc` must be `int64` (`[B]`).

### Constraints
- Always pass **raw unnormalized logits** to `CrossEntropyLoss` and `BCEWithLogitsLoss` — never apply `softmax` or `sigmoid` beforehand!

<details><summary>Hint</summary>

`CrossEntropyLoss` fuses `log_softmax + nll_loss` using the log-sum-exp trick; `BCEWithLogitsLoss` fuses `sigmoid + bce` so large `|z|` never causes `log(0) = -inf` or `NaN` gradients.

</details>

---

## Problem 7 (Medium) — Gradient Clipping (`clip_grad_norm_`) & `zero_grad(set_to_none=True)`

### Problem Statement
Simulate an exploding gradient on a single parameter vector (`grad = [3.0, 4.0]`, exact L2 norm = `5.0`). Apply `torch.nn.utils.clip_grad_norm_(..., max_norm=1.0)` and verify:
1. Returned `total_norm` is the **pre-clip** norm (`5.0`).
2. Post-clip norm equals `1.0` and gradient direction is preserved (`[0.6, 0.8]`).
3. Calling `optimizer.zero_grad(set_to_none=True)` sets `param.grad` to `None`.

### Input
```python
import torch

w = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
w.grad = torch.tensor([3.0, 4.0], dtype=torch.float32)  # exact L2 norm = 5.0
optimizer = torch.optim.SGD([w], lr=0.1)
```

### Expected Output
- `total_norm.item() == 5.0` (returned value is norm **before** clipping!)
- Post-clip `w.grad.tolist() == [0.6, 0.8]` (rounded to 1e-6)
- Post-clip `w.grad.norm().item() == 1.0`
- After `optimizer.zero_grad(set_to_none=True)`: `w.grad is None`.

### Constraints
- Use `torch.nn.utils.clip_grad_norm_([w], max_norm=1.0)`.
- Use `optimizer.zero_grad(set_to_none=True)`.

<details><summary>Hint</summary>

Logging `total_norm` returned by `clip_grad_norm_` is one of the best health signals in LLM/Transformer training — spikes reveal learning-rate or bad-batch instability *before* loss diverges!

</details>

---

## Problem 8 (Advanced) — Device-Agnostic Mixed-Precision Step (`torch.amp.autocast`)

### Problem Statement
Implement a modern PyTorch 2.6+ training step using the unified **`torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp)`** API (zero deprecated `torch.cuda.amp.*` calls!). Run it cleanly on **CPU** (where `bfloat16` autocast is natively supported in PyTorch 2.6+), verify the forward linear output runs in `torch.bfloat16` inside the autocast block, compute the loss safely, backpropagate, clip gradients, and step `AdamW`.

### Input
```python
import torch
import torch.nn as nn

torch.manual_seed(42)
device = torch.device("cpu")  # works identically if switched to "cuda"
model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
criterion = nn.CrossEntropyLoss()

x = torch.randn(8, 16, device=device)          # [B=8, D=16]
y = torch.randint(0, 4, (8,), device=device)   # [B=8]
```

### Expected Output
- Inside `torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True)`:
  - `logits.dtype == torch.bfloat16`
  - `logits.shape == torch.Size([8, 4])`
- `torch.isfinite(loss)` is `True` (compute loss outside autocast in `float32`, or verify finite scalar).
- Optimizer step runs cleanly with `scaler = torch.amp.GradScaler("cuda", enabled=False)` (or `None` on CPU).
- Model weights change after the step (`not torch.equal(w_before, model[0].weight)`).

### Constraints
- **Must** use unified `torch.amp.autocast(device_type=..., dtype=...)` and `torch.amp.GradScaler(...)`.
- **Forbidden:** legacy `torch.cuda.amp.autocast` or `torch.cuda.amp.GradScaler` (deprecated in PyTorch 2.4+).
- Call `scaler.unscale_(optimizer)` before `clip_grad_norm_` whenever `scaler` is enabled (fp16 CUDA).

<details><summary>Hint</summary>

Casting `loss = criterion(logits.float(), y)` ensures numerically rock-solid cross-entropy accumulation even when `logits` come out of `bfloat16` autocast. Use `use_fp16 = (device.type == "cuda") and (amp_dtype == torch.float16)`.

</details>

---

## Problem 9 (Advanced) — Modular Train/Eval Loop with Gradient Accumulation

### Problem Statement
Write two clean reusable functions:
1. `train_one_epoch(model, loader, optimizer, criterion, grad_accum_steps=2, max_grad_norm=1.0)` returning `(avg_loss, num_optimizer_steps)`
2. `@torch.inference_mode() def evaluate(model, loader, criterion)` returning `(avg_loss, accuracy)`

Key correctness requirements:
- Scale each micro-batch loss by `loss / grad_accum_steps` before `.backward()`.
- Flush remaining accumulated gradients on the final batch (`(step + 1) == len(loader)`).
- Compute **sample-weighted** epoch average loss (`total_loss / total_seen`), NOT mean-of-batch-means (which misweights a smaller final batch!).

### Input
```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(7)
X = torch.randn(50, 8)                               # [50, 8]
true_w = torch.randn(8, 2)
y = (X @ true_w).argmax(dim=-1)                      # linearly separable [50]

# 5 batches of size 10 -> with grad_accum_steps=2, expect exactly 3 optimizer updates!
loader = DataLoader(TensorDataset(X, y), batch_size=10, shuffle=False)
model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-2)
criterion = nn.CrossEntropyLoss()
```

### Expected Output
- `num_optimizer_steps == 3` per epoch (updates after batches `1`, `3`, and final batch `4`!).
- Across 8 epochs: `final_train_loss < first_train_loss`.
- `evaluate(model, loader, criterion)` runs under `torch.inference_mode()` and returns `eval_acc >= 0.80`.

### Constraints
- Decorate `evaluate` with `@torch.inference_mode()` and call `model.eval()` inside it.
- Call `model.train()` and `optimizer.zero_grad(set_to_none=True)` at the start of `train_one_epoch`.
- Accumulate `loss.item() * bs` (unscaled `loss`, NOT `scaled_loss`!) for exact epoch average reporting.

<details><summary>Hint</summary>

Trigger the update on `is_update = ((step + 1) % grad_accum_steps == 0) or ((step + 1) == len(loader))`. Inside `if is_update:`, clip gradients, step optimizer, call `optimizer.zero_grad(set_to_none=True)`, and increment `num_steps += 1`.

</details>

---

## Problem 10 (Advanced) — PyTorch 2.6+ Safe Resumable Checkpointing (`weights_only=True`)

### Problem Statement
Build `save_checkpoint` and `load_checkpoint` helpers compatible with PyTorch 2.6+'s strict **`weights_only=True`** default:
1. Unwrap `model.module` (DDP) or `model._orig_mod` (`torch.compile`) if present before calling `.state_dict()`.
2. Store only pure tensors and Python primitives (`model`, `optimizer`, `scheduler`, `epoch`, `best_val_loss`).
3. Reload with `torch.load(path, map_location="cpu", weights_only=True)` into a freshly instantiated model/optimizer/scheduler and prove exact bit-for-bit prediction & epoch/loss parity.
4. Confirm that loading a file containing a custom Python class fails safely under `weights_only=True` unless explicitly scoped via `torch.serialization.safe_globals([CustomMeta])`.

### Input
```python
from dataclasses import dataclass
from pathlib import Path
import tempfile
import torch
import torch.nn as nn

@dataclass
class CustomMeta:
    tag: str

torch.manual_seed(123)
model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
x_probe = torch.randn(4, 8)

# Run one fake step so optimizer state (exp_avg, exp_avg_sq) is populated
loss = model(x_probe).sum()
loss.backward()
optimizer.step()
scheduler.step()
optimizer.zero_grad(set_to_none=True)
```

### Expected Output
- Safe checkpoint reload with `weights_only=True`:
  - Returns `(epoch=3, best_val_loss=0.42)`
  - `torch.equal(model(x_probe), reloaded_model(x_probe))` is `True` (in `eval()` + `inference_mode()`)
  - Optimizer state keys and scheduler `last_epoch` match exactly.
- Untrusted custom class file:
  - `torch.load(bad_path, weights_only=True)` raises an error (`UnpicklingError` / `Exception`).
  - Inside `with torch.serialization.safe_globals([CustomMeta]):`, loading succeeds cleanly.

### Constraints
- Save `state_dict()`, **never** `torch.save(model, path)`.
- Always pass `map_location=...` and `weights_only=True` explicitly.

<details><summary>Hint</summary>

Check `raw = model.module if hasattr(model, "module") else model`, then `raw = raw._orig_mod if hasattr(raw, "_orig_mod") else raw`. Make sure `best_val_loss` is cast to `float(...)` (not a 0-D NumPy scalar, which `weights_only=True` rejects!).

</details>

---

**Navigation:** [← Day 24](./day_24.md) · [30-Day Index](./README.md) · [Day 26 →](./day_26.md)  
**[Check Solutions](./solutions/day_25_solutions.md)**
