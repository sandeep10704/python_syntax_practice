# Training Loops

> **Version note:** Written for **PyTorch 2.x (2.6+)**. Use the unified **`torch.amp.autocast("cuda", dtype=...)`** and **`torch.amp.GradScaler("cuda")`** APIs. The older `torch.cuda.amp.autocast()` and `torch.cuda.amp.GradScaler()` are **deprecated** in PyTorch 2.4+ and emit `FutureWarning`.

A clean, modular training loop separates `train_one_epoch()` and `evaluate()`, toggles `model.train()` vs `model.eval()`, wraps evaluation in `torch.inference_mode()`, handles mixed precision cleanly, and keeps every hyperparameter deterministic and logged via scalar `.item()` values.

---

## Important Syntax

| Component | Modern PyTorch 2.x Syntax | Legacy (Avoid) |
|---|---|---|
| Optimizer | `torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-2)` | `Adam` with L2 decay |
| Clear gradients | `optimizer.zero_grad(set_to_none=True)` | `optimizer.zero_grad()` |
| AMP context (bf16) | `with torch.amp.autocast("cuda", dtype=torch.bfloat16):` | `torch.cuda.amp.autocast()` |
| AMP scaler (fp16 only) | `scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)` | `torch.cuda.amp.GradScaler()` |
| Eval context | `with torch.inference_mode():` | `with torch.no_grad():` |
| Cosine schedule | `torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)` | Manual decay loop |
| OneCycle schedule | `torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=...)` | — |
| Plateau schedule | `torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=3)` | — |
| Graph compiler (2.x) | `model = torch.compile(model)` | — |

---

## Commonly Used Methods & Functions

| Function / Class | When to Step | Key Notes |
|---|---|---|
| `model.train()` | Start of train epoch | Enables Dropout; BatchNorm updates running stats |
| `model.eval()` | Start of val/test | Disables Dropout; BatchNorm uses running stats |
| `scaler.scale(loss).backward()` | Every train step (fp16 AMP) | Scales loss to prevent fp16 gradient underflow |
| `scaler.unscale_(optimizer)` | Before `clip_grad_norm_` (fp16 AMP) | Unscales grads so clipping threshold stays meaningful |
| `scaler.step(optimizer)` / `scaler.update()` | Every optimizer update (fp16 AMP) | Skips step automatically on inf/nan overflow |
| `CosineAnnealingLR.step()` | Once per **epoch** (or per step if `T_max=total_steps`) | Smooth cosine decay to `eta_min` |
| `OneCycleLR.step()` | Once per **optimizer step (batch)**! | Fast warmup + annealing; strong default for CNNs/Transformers |
| `ReduceLROnPlateau.step(val_loss)` | Once per **validation epoch** | Requires metric argument! |
| `torch.optim.lr_scheduler.SequentialLR` | Per step/epoch | Chain `LinearLR` warmup → `CosineAnnealingLR` |
| `torch.compile(model, mode="default")` | Once **after** `.to(device)` and weight loading | Fuses kernels via TorchInductor (`"reduce-overhead"`, `"max-autotune"`) |

---

## Syntax Examples with Expected Outputs

### 1. Complete modular train / eval loop template (modern AMP + accumulation + clipping)

```python
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    amp_dtype: torch.dtype | None = torch.bfloat16,
    scaler: torch.amp.GradScaler | None = None,
    grad_accum_steps: int = 1,
    max_grad_norm: float = 1.0,
    batch_scheduler=None,
) -> tuple[float, float]:
    model.train()
    use_amp = (device.type == "cuda") and (amp_dtype is not None)
    use_scaler = (scaler is not None) and scaler.is_enabled()

    total_loss, total_correct, total_seen = 0.0, 0, 0
    optimizer.zero_grad(set_to_none=True)

    for step, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)                  # [B, C]
            loss = criterion(logits, y)        # []

        scaled_loss = loss / grad_accum_steps
        if use_scaler:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        is_update_step = ((step + 1) % grad_accum_steps == 0) or ((step + 1) == len(loader))
        if is_update_step:
            if use_scaler:
                scaler.unscale_(optimizer)
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if batch_scheduler is not None:
                batch_scheduler.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_seen += bs

    return total_loss / total_seen, total_correct / total_seen


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None = torch.bfloat16,
) -> tuple[float, float]:
    model.eval()
    use_amp = (device.type == "cuda") and (amp_dtype is not None)
    total_loss, total_correct, total_seen = 0.0, 0, 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)                  # [B, C]
            loss = criterion(logits, y)

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_seen += bs

    return total_loss / total_seen, total_correct / total_seen
```

### 2. Reproducible seeding helper

```python
import os
import random
import numpy as np
import torch

def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True  # faster for fixed input shapes

seed_everything(42)
```

### 3. Early Stopping helper

```python
import copy
import torch.nn as nn

class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.bad_epochs = 0
        self.best_state: dict | None = None

    def step(self, val_loss: float, model: nn.Module) -> bool:
        """Returns True when training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.bad_epochs = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def restore(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
```

---

## Practical Real-World Examples

### 1. End-to-end runnable loop with `AdamW`, `OneCycleLR`, and `EarlyStopping`

```python
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

# Synthetic classification dataset
X_tr, y_tr = torch.randn(256, 16), torch.randint(0, 4, (256,))
X_va, y_va = torch.randn(64, 16), torch.randint(0, 4, (64,))
train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=64, shuffle=False)

model = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 4)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

epochs = 5
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=5e-3, epochs=epochs, steps_per_epoch=len(train_loader)
)
# Choose bf16 on Ampere+ (no scaler needed), else fp16 with GradScaler
use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
stopper = EarlyStopping(patience=3)

for epoch in range(1, epochs + 1):
    tr_loss, tr_acc = train_one_epoch(
        model, train_loader, optimizer, criterion, device,
        amp_dtype=amp_dtype, scaler=scaler, batch_scheduler=scheduler,
    )
    va_loss, va_acc = evaluate(model, val_loader, criterion, device, amp_dtype=amp_dtype)
    lr_now = optimizer.param_groups[0]["lr"]
    print(f"Epoch {epoch:02d} | lr={lr_now:.2e} | tr {tr_loss:.3f}/{tr_acc:.2%} | va {va_loss:.3f}/{va_acc:.2%}")
    if stopper.step(va_loss, model):
        print("Early stopping triggered.")
        break

stopper.restore(model)
```

### 2. Linear Warmup → Cosine Decay (`SequentialLR`)

```python
import torch
import torch.nn as nn

model = nn.Linear(16, 4)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

total_steps = 100
warmup_steps = 10
warmup = torch.optim.lr_scheduler.LinearLR(
    optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
)
cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6
)
scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
)

lrs = []
for _ in range(total_steps):
    optimizer.step()
    lrs.append(optimizer.param_groups[0]["lr"])
    scheduler.step()
print(f"start={lrs[0]:.2e}, peak={max(lrs):.2e}, end={lrs[-1]:.2e}")
# Output: start=3.00e-05, peak=3.00e-04, end=1.00e-06
```

### 3. PyTorch 2.x `torch.compile()` pattern

```python
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 10)).to(device)

# Load any pretrained state_dict BEFORE calling torch.compile()!
# model.load_state_dict(torch.load("weights.pt", weights_only=True))

if device.type == "cuda" and hasattr(torch, "compile"):
    # Modes: "default" (safe), "reduce-overhead" (CUDA graphs), "max-autotune" (slow compile, fastest run)
    model = torch.compile(model, mode="default")
```

> **Note:** The very first forward+backward step triggers JIT compilation (seconds to a minute), so always warm up 1–2 steps before benchmarking step latency!

---

## Common Mistakes & Solutions

| Mistake | ❌ Wrong | ✅ Right |
|---|---|---|
| Using legacy AMP namespace | `torch.cuda.amp.autocast()` / `torch.cuda.amp.GradScaler()` | `torch.amp.autocast("cuda", dtype=torch.bfloat16)` / `torch.amp.GradScaler("cuda")` |
| Using `GradScaler` with `bfloat16` | Enabling `GradScaler` when `dtype=torch.bfloat16` (unnecessary overhead) | Use `GradScaler` only for `float16`; disable for `bfloat16` |
| Clipping scaled gradients in fp16 AMP | `scaler.scale(loss).backward(); clip_grad_norm_(...)` (clips scaled norms!) | Call `scaler.unscale_(optimizer)` **before** `clip_grad_norm_` |
| Forgetting `model.eval()` / `model.train()` | Leaving model in `eval()` after validation (Dropout stays off, BN stops updating!) | Call `model.train()` at top of train epoch, `model.eval()` at top of eval |
| Stepping `OneCycleLR` once per epoch | `scheduler.step()` after the epoch loop (barely warms up!) | Step `OneCycleLR` after **every optimizer update step** |
| Calling `ReduceLROnPlateau.step()` with no args | `scheduler.step()` → `TypeError` | `scheduler.step(val_loss)` |
| Storing `total_loss += loss` instead of `.item()` | Leaks graph memory every batch → OOM | `total_loss += loss.item() * bs` |
| Unscaled last partial window in grad accumulation | Dividing by `grad_accum_steps` while ignoring remainder batch | Flush when `(step + 1) == len(loader)` (or scale final partial window accurately) |
| Averaging batch means unequally | `total_loss / len(loader)` when last batch is smaller | Weight by `bs = y.size(0)` and divide by `total_seen` |

---

## When to Use Each Method

| Need | Best Choice | Why |
|---|---|---|
| Default optimizer for Transformers/CNNs | `AdamW` | Decoupled weight decay beats `Adam` |
| Modern Ampere/Hopper/Blackwell GPU AMP | `autocast("cuda", dtype=torch.bfloat16)` | Same dynamic range as fp32; no `GradScaler` needed |
| Older Turing/Volta GPU (T4, V100) AMP | `autocast("cuda", dtype=torch.float16)` + `GradScaler("cuda")` | Hardware fp16 Tensor Cores without bf16 support |
| Short/fast training with strong convergence | `OneCycleLR` (step per batch) | Warmup + cosine decay in one call |
| Large LLM/ViT runs | `SequentialLR` (`LinearLR` → `CosineAnnealingLR`) | Explicit warmup control |
| Exploratory runs where plateau time is unknown | `ReduceLROnPlateau(mode="min")` | Adapts directly to validation metric |
| Simulate larger batch size on limited VRAM | Gradient accumulation (`grad_accum_steps`) | Exact same effective math with $1/K$ activation memory |
| Speed up long static-shape training | `torch.compile(model)` | Kernel fusion via TorchInductor (1.2×–2× speedup) |

---

## Practice Exercises

1. **(Easy)** Write a minimal 20-line training step that fits `y = 3x + 2` on synthetic data using `AdamW`, `MSELoss`, and `zero_grad(set_to_none=True)`. Print loss at epoch 1 and epoch 200.
   <details><summary>Solution</summary>

   ```python
   import torch
   import torch.nn as nn

   torch.manual_seed(0)
   x = torch.randn(128, 1)
   y = 3.0 * x + 2.0 + 0.05 * torch.randn_like(x)
   model = nn.Linear(1, 1)
   opt = torch.optim.AdamW(model.parameters(), lr=0.05)
   crit = nn.MSELoss()

   for ep in range(1, 201):
       opt.zero_grad(set_to_none=True)
       loss = crit(model(x), y)
       loss.backward()
       opt.step()
       if ep in (1, 200):
           print(f"ep {ep}: loss={loss.item():.4f}")
   ```
   </details>

2. **(Easy)** Fix this validation function so it uses minimal VRAM, disables Dropout, and accurately weights a smaller final batch:
   `def val(m, dl, crit): return sum(crit(m(x), y) for x, y in dl) / len(dl)`
   <details><summary>Solution</summary>

   ```python
   import torch

   @torch.inference_mode()
   def val(model, loader, criterion, device):
       model.eval()
       total_loss, total_seen = 0.0, 0
       for x, y in loader:
           x, y = x.to(device), y.to(device)
           bs = y.size(0)
           total_loss += criterion(model(x), y).item() * bs
           total_seen += bs
       return total_loss / total_seen
   ```
   </details>

3. **(Medium)** Demonstrate why `optimizer.step()` with `grad_accum_steps=4` produces the **same gradient** as a single batch of `4 * B` (with `reduction="mean"` and no BatchNorm).
   <details><summary>Solution</summary>

   ```python
   import torch
   import torch.nn as nn

   torch.manual_seed(0)
   X, y = torch.randn(16, 4), torch.randint(0, 2, (16,))
   crit = nn.CrossEntropyLoss()

   m1 = nn.Linear(4, 2)
   m2 = nn.Linear(4, 2)
   m2.load_state_dict(m1.state_dict())

   # Single full batch
   crit(m1(X), y).backward()

   # 4 micro-batches of 4
   for i in range(4):
       loss = crit(m2(X[i*4:(i+1)*4]), y[i*4:(i+1)*4]) / 4
       loss.backward()

   print(torch.allclose(m1.weight.grad, m2.weight.grad, atol=1e-6))  # True
   ```
   </details>

4. **(Medium)** Configure `ReduceLROnPlateau(mode="min", factor=0.5, patience=2)` and feed it a fake validation loss list `[1.0, 0.9, 0.91, 0.92, 0.93]` to confirm the LR halves after 3 non-improving epochs.
   <details><summary>Solution</summary>

   ```python
   import torch
   import torch.nn as nn

   opt = torch.optim.AdamW(nn.Linear(2, 1).parameters(), lr=1e-2)
   sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
   for ep, vloss in enumerate([1.0, 0.9, 0.91, 0.92, 0.93], 1):
       sched.step(vloss)
       print(f"ep {ep}: vloss={vloss}, lr={opt.param_groups[0]['lr']:.5f}")
   ```
   </details>

5. **(Advanced)** Add a clean `LinearLR` warmup (5% of steps) + `CosineAnnealingLR` decay via `SequentialLR` to the `train_one_epoch` helper, keeping `scaler.unscale_` + `clip_grad_norm_` properly ordered for `float16`.
   <details><summary>Solution</summary>

   ```python
   import torch
   import torch.nn as nn

   opt = torch.optim.AdamW(nn.Linear(8, 2).parameters(), lr=1e-3)
   total, warm = 200, 10
   sched = torch.optim.lr_scheduler.SequentialLR(
       opt,
       schedulers=[
           torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.05, total_iters=warm),
           torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warm, eta_min=1e-5),
       ],
       milestones=[warm],
   )
   # Pass `batch_scheduler=sched` to `train_one_epoch` (which already unscales before clipping!)
   print("initial lr:", opt.param_groups[0]["lr"])
   ```
   </details>

6. **(Advanced)** Write a tiny timing wrapper using `torch.cuda.Event` (falling back to `time.perf_counter()` on CPU) to benchmark eager vs `torch.compile()` after 3 warmup iterations.
   <details><summary>Solution</summary>

   ```python
   import time
   import torch

   def bench(fn, warmup: int = 3, iters: int = 20) -> float:
       for _ in range(warmup):
           fn()
       if torch.cuda.is_available():
           torch.cuda.synchronize()
           s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
           s.record()
           for _ in range(iters):
               fn()
           e.record()
           torch.cuda.synchronize()
           return s.elapsed_time(e) / iters  # ms
       t0 = time.perf_counter()
       for _ in range(iters):
           fn()
       return (time.perf_counter() - t0) * 1000.0 / iters  # ms
   ```
   </details>

---

## Quick Revision Summary

- Always pair `model.train()` with training and `model.eval()` + `@torch.inference_mode()` with evaluation.
- Modern AMP uses `torch.amp.autocast("cuda", dtype=torch.bfloat16)` (no scaler) or `float16` + `torch.amp.GradScaler("cuda")`.
- For `float16` AMP: `scaler.scale(loss).backward()` → `scaler.unscale_(opt)` → `clip_grad_norm_` → `scaler.step(opt)` → `scaler.update()`.
- `OneCycleLR` steps **per batch**; `CosineAnnealingLR` usually steps **per epoch**; `ReduceLROnPlateau` steps with **`val_loss`**.
- Load weights **before** calling `torch.compile(model)` and log `loss.item()`, never `loss`.

## Related Notes

- Prev: [Neural Networks](./neural_networks.md)
- Next: [GPU and CUDA](./gpu_and_cuda.md)
- Next: [Model Saving and Loading](./model_saving_loading.md)
- Cross-ref: [Autograd and Gradients](./autograd_and_gradients.md)
