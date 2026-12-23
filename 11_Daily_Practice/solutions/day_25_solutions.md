# Day 25 Solutions — PyTorch Autograd, `Dataset`/`DataLoader`, Modules & Training Loops

> **Environment:** `torch>=2.6`  
> [← Back to Day 25 Problems](../day_25.md)

---

## Solution 1 — Autograd Basics & the Gradient Accumulation Trap

```python
import torch

x = torch.tensor(2.0)
y = torch.tensor(5.0)
w = torch.tensor(1.5, requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)

# 1. First backward pass
pred = w * x + b
loss = (pred - y) ** 2
loss.backward()
assert pred.item() == 3.5 and loss.item() == 2.25
assert w.grad.item() == -6.0 and b.grad.item() == -3.0

# 2. Second backward WITHOUT clearing -> gradients accumulate (double!)
loss2 = (w * x + b - y) ** 2
loss2.backward()
assert w.grad.item() == -12.0 and b.grad.item() == -6.0

# 3. Clear gradients like optimizer.zero_grad(set_to_none=True)
w.grad = None
b.grad = None
loss3 = (w * x + b - y) ** 2
loss3.backward()
assert w.grad.item() == -6.0 and b.grad.item() == -3.0
print(f"Clean grads -> dL/dw={w.grad.item()}, dL/db={b.grad.item()}")
```

**Key Takeaway:** Always clear gradients before each independent optimizer step with `optimizer.zero_grad(set_to_none=True)` — forgetting this silently multiplies gradients across epochs/batches and destabilizes training.

---

## Solution 2 — Parameter Counting & Backbone Freezing

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
model = nn.Sequential(
    nn.Linear(16, 32),  # 544
    nn.ReLU(),
    nn.Linear(32, 16),  # 528
    nn.ReLU(),
    nn.Linear(16, 4),   # 68
)
x = torch.randn(8, 16)          # [B, D]
y = torch.randint(0, 4, (8,))   # [B]

# Freeze backbone layers (indices 0 and 2)
for idx in (0, 2):
    for p in model[idx].parameters():
        p.requires_grad = False

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen_params = total_params - trainable_params
assert (total_params, trainable_params, frozen_params) == (1140, 68, 1072)

w0_before = model[0].weight.detach().clone()
w2_before = model[2].weight.detach().clone()
w4_before = model[4].weight.detach().clone()

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()), lr=1e-2
)
optimizer.zero_grad(set_to_none=True)
loss = nn.CrossEntropyLoss()(model(x), y)  # logits [8, 4] vs y [8]
loss.backward()
optimizer.step()

assert model[0].weight.grad is None and torch.equal(model[0].weight, w0_before)
assert model[2].weight.grad is None and torch.equal(model[2].weight, w2_before)
assert not torch.equal(model[4].weight, w4_before)
print(f"Params -> total={total_params}, trainable={trainable_params}, frozen={frozen_params}")
```

**Key Takeaway:** Passing frozen parameters into `AdamW` wastes optimizer state memory and can still drift weights via decoupled weight decay (`weight_decay > 0`)! Always filter to `p.requires_grad`.

---

## Solution 3 — `model.eval()` & `torch.inference_mode()`

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
net = nn.Sequential(
    nn.Linear(8, 8),
    nn.BatchNorm1d(8),
    nn.Dropout(p=0.5),
)
x = torch.randn(16, 8)  # [B, D]

# Train mode: Dropout is stochastic & BatchNorm updates running stats
net.train()
rm_init = net[1].running_mean.detach().clone()
y_train_1 = net(x)
y_train_2 = net(x)
rm_after_train = net[1].running_mean.detach().clone()
assert not torch.allclose(y_train_1, y_train_2)
assert not torch.equal(rm_init, rm_after_train)

# Eval + inference_mode: deterministic, no autograd graph, frozen running stats
net.eval()
with torch.inference_mode():
    y_eval_1 = net(x)
    y_eval_2 = net(x)
rm_after_eval = net[1].running_mean.detach().clone()

assert torch.equal(y_eval_1, y_eval_2)
assert y_eval_1.requires_grad is False
assert torch.equal(rm_after_train, rm_after_eval)
print("Eval deterministic & running stats untouched!")
```

**Key Takeaway:** Both `model.eval()` **and** `torch.inference_mode()` are required at validation/test time: `eval()` fixes Dropout & BatchNorm behavior, while `inference_mode()` disables autograd bookkeeping and cuts memory/latency.

---

## Solution 4 — Custom Map-Style `Dataset` & Seeded `DataLoader`

```python
import torch
from torch.utils.data import DataLoader, Dataset

class TabularDataset(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor) -> None:
        if X.size(0) != y.size(0):
            raise ValueError(f"Mismatched lengths: X={X.size(0)} vs y={y.size(0)}")
        self.X = X.to(dtype=torch.float32)  # [N, D]
        self.y = y.to(dtype=torch.long)     # [N]

    def __len__(self) -> int:
        return self.X.size(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]     # ([D], [])

torch.manual_seed(0)
X = torch.randn(25, 6)
y = torch.randint(0, 3, (25,))
ds = TabularDataset(X, y)

loader_a = DataLoader(ds, batch_size=10, shuffle=True, drop_last=False,
                      generator=torch.Generator().manual_seed(42))
loader_b = DataLoader(ds, batch_size=10, shuffle=True, drop_last=False,
                      generator=torch.Generator().manual_seed(42))
loader_drop = DataLoader(ds, batch_size=10, shuffle=True, drop_last=True,
                         generator=torch.Generator().manual_seed(42))

assert len(ds) == 25
assert [bx.size(0) for bx, _ in loader_a] == [10, 10, 5]
assert [bx.size(0) for bx, _ in loader_drop] == [10, 10]

first_a = next(iter(loader_a))
first_b = next(iter(loader_b))
assert torch.equal(first_a[0], first_b[0]) and torch.equal(first_a[1], first_b[1])
print("Batch sizes:", [10, 10, 5], "| Deterministic shuffle verified!")
```

**Key Takeaway:** Using a local `torch.Generator().manual_seed(42)` makes batch ordering reproducible regardless of how many random calls happened earlier in your script.

---

## Solution 5 — Variable-Length Sequence Batching (`collate_fn` + `pad_sequence`)

```python
import torch
from torch.nn.utils.rnn import pad_sequence

def collate_sequences(
    batch: list[tuple[torch.Tensor, int]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, raw_labels = zip(*batch)
    lengths = torch.tensor([s.size(0) for s in seqs], dtype=torch.long)     # [B]
    padded_ids = pad_sequence(seqs, batch_first=True, padding_value=0)      # [B, T_max]
    t_max = padded_ids.size(1)
    attention_mask = torch.arange(t_max).unsqueeze(0) < lengths.unsqueeze(1)  # [B, T_max] bool
    labels = torch.tensor(raw_labels, dtype=torch.long)                     # [B]
    return padded_ids, attention_mask, lengths, labels

samples = [
    (torch.tensor([11, 12, 13]), 1),
    (torch.tensor([21, 22, 23, 24, 25]), 0),
    (torch.tensor([31, 32]), 1),
    (torch.tensor([41, 42, 43, 44]), 0),
]

padded_ids, attention_mask, lengths, labels = collate_sequences(samples)

assert padded_ids.shape == torch.Size([4, 5]) and padded_ids.dtype == torch.long
assert attention_mask.shape == torch.Size([4, 5]) and attention_mask.dtype == torch.bool
assert lengths.tolist() == [3, 5, 2, 4]
assert labels.tolist() == [1, 0, 1, 0]
assert torch.equal(attention_mask.sum(dim=1), lengths)
assert torch.all(padded_ids[~attention_mask] == 0)
print("padded_ids:\n", padded_ids)
print("attention_mask:\n", attention_mask.int())
```

**Key Takeaway:** Always build an explicit `attention_mask` alongside `pad_sequence` so Transformer attention layers and mean-pooling steps exclude padded tokens accurately.

---

## Solution 6 — `CrossEntropyLoss` vs `BCEWithLogitsLoss` (Exact Parity & Stability)

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

logits_mc = torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]], dtype=torch.float32)  # [2, 3]
targets_mc = torch.tensor([0, 1], dtype=torch.long)                                # [2]

ce_loss = nn.CrossEntropyLoss()(logits_mc, targets_mc)
log_probs = F.log_softmax(logits_mc, dim=-1)                                       # [2, 3]
ce_manual = -log_probs.gather(dim=1, index=targets_mc.unsqueeze(1)).mean()         # []

logits_bin = torch.tensor([-50.0, 0.0, 50.0], dtype=torch.float32).unsqueeze(-1)   # [3, 1]
targets_bin = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32).unsqueeze(-1)     # [3, 1]

bce_logits = nn.BCEWithLogitsLoss()(logits_bin, targets_bin)
bce_manual = nn.BCELoss()(torch.sigmoid(logits_bin), targets_bin)

assert torch.isclose(ce_loss, torch.tensor(0.31854), atol=1e-4)
assert torch.isclose(ce_loss, ce_manual, atol=1e-5)
assert torch.isfinite(bce_logits)
assert torch.isclose(bce_logits, torch.tensor(math.log(2.0) / 3.0), atol=1e-6)
assert torch.isclose(bce_logits, bce_manual, atol=1e-5)
print(f"CE={ce_loss.item():.5f} | BCEWithLogits={bce_logits.item():.6f}")
```

**Key Takeaway:** Passing `softmax`/`sigmoid` outputs into `CrossEntropyLoss`/`BCEWithLogitsLoss` silently applies the nonlinearity **twice**, flattening gradients and sabotaging convergence. Always pass raw logits.

---

## Solution 7 — Gradient Clipping (`clip_grad_norm_`) & `zero_grad(set_to_none=True)`

```python
import torch

w = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
w.grad = torch.tensor([3.0, 4.0], dtype=torch.float32)  # exact L2 norm = 5.0
optimizer = torch.optim.SGD([w], lr=0.1)

total_norm = torch.nn.utils.clip_grad_norm_([w], max_norm=1.0)

assert torch.isclose(total_norm, torch.tensor(5.0))
assert torch.allclose(w.grad, torch.tensor([0.6, 0.8]), atol=1e-6)
assert torch.isclose(w.grad.norm(), torch.tensor(1.0), atol=1e-6)

optimizer.zero_grad(set_to_none=True)
assert w.grad is None
print(f"Pre-clip norm={total_norm.item():.1f} | Clipped -> cleared to None")
```

**Key Takeaway:** `clip_grad_norm_` rescales all parameter gradients jointly by the same scalar factor so the update *direction* stays exact while bounding step magnitude.

---

## Solution 8 — Device-Agnostic Mixed-Precision Step (`torch.amp.autocast`)

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
device = torch.device("cpu")
amp_dtype = torch.bfloat16
use_amp = device.type in ("cpu", "cuda")
use_fp16_scaler = (device.type == "cuda") and (amp_dtype == torch.float16)

model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler) if device.type == "cuda" else None
criterion = nn.CrossEntropyLoss()

x = torch.randn(8, 16, device=device)          # [B, D]
y = torch.randint(0, 4, (8,), device=device)   # [B]
w_before = model[0].weight.detach().clone()

optimizer.zero_grad(set_to_none=True)
with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
    logits = model(x)                          # [8, 4] in bfloat16
assert logits.dtype == torch.bfloat16 and logits.shape == torch.Size([8, 4])

# Compute loss in float32 outside autocast for maximal numerical precision
loss = criterion(logits.float(), y)            # []
assert torch.isfinite(loss)

if scaler is not None and scaler.is_enabled():
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()
else:
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

assert not torch.equal(w_before, model[0].weight)
print(f"AMP dtype={logits.dtype} | loss={loss.item():.4f} | weights updated!")
```

**API Takeaway:** Legacy `torch.cuda.amp.autocast()` and `torch.cuda.amp.GradScaler()` are deprecated in PyTorch 2.4+. Always use the unified `torch.amp.*` API with explicit `device_type`.

---

## Solution 9 — Modular Train/Eval Loop with Gradient Accumulation

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    *,
    grad_accum_steps: int = 2,
    max_grad_norm: float = 1.0,
) -> tuple[float, int]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss, total_seen, num_steps = 0.0, 0, 0

    for step, (x, y) in enumerate(loader):
        logits = model(x)                      # [B, C]
        loss = criterion(logits, y)            # []
        (loss / grad_accum_steps).backward()

        is_update = ((step + 1) % grad_accum_steps == 0) or ((step + 1) == len(loader))
        if is_update:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            num_steps += 1

        bs = y.size(0)
        total_loss += loss.item() * bs         # unscaled loss weighted by batch size
        total_seen += bs

    return total_loss / total_seen, num_steps

@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple[float, float]:
    model.eval()
    total_loss, total_correct, total_seen = 0.0, 0, 0
    for x, y in loader:
        logits = model(x)                      # [B, C]
        loss = criterion(logits, y)            # []
        bs = y.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(dim=-1) == y).sum().item()
        total_seen += bs
    return total_loss / total_seen, total_correct / total_seen

torch.manual_seed(7)
X = torch.randn(50, 8)
true_w = torch.randn(8, 2)
y = (X @ true_w).argmax(dim=-1)
loader = DataLoader(TensorDataset(X, y), batch_size=10, shuffle=False)

model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-2)
criterion = nn.CrossEntropyLoss()

losses = []
for epoch in range(8):
    tr_loss, n_steps = train_one_epoch(model, loader, optimizer, criterion, grad_accum_steps=2)
    assert n_steps == 3
    losses.append(tr_loss)

eval_loss, eval_acc = evaluate(model, loader, criterion)
assert losses[-1] < losses[0]
assert eval_acc >= 0.80
print(f"Loss: {losses[0]:.4f} -> {losses[-1]:.4f} | Eval acc: {eval_acc:.2%}")
```

**Key Takeaway:** Always multiply `loss.item()` by actual batch size `bs` and divide by `total_seen` at epoch end — averaging batch means skews the reported loss whenever the final batch is smaller.

---

## Solution 10 — PyTorch 2.6+ Safe Resumable Checkpointing (`weights_only=True`)

```python
from dataclasses import dataclass
from pathlib import Path
import tempfile
import torch
import torch.nn as nn

@dataclass
class CustomMeta:
    tag: str

def _unwrap_model(model: nn.Module) -> nn.Module:
    raw = model.module if hasattr(model, "module") else model
    raw = raw._orig_mod if hasattr(raw, "_orig_mod") else raw
    return raw

def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    best_val_loss: float,
) -> None:
    ckpt = {
        "model": _unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
    }
    torch.save(ckpt, path)

def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    map_location: str = "cpu",
) -> tuple[int, float]:
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(ckpt["model"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return int(ckpt["epoch"]), float(ckpt["best_val_loss"])

torch.manual_seed(123)
model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
x_probe = torch.randn(4, 8)

model(x_probe).sum().backward()
optimizer.step()
scheduler.step()
optimizer.zero_grad(set_to_none=True)

model.eval()
with torch.inference_mode():
    ref_out = model(x_probe)

with tempfile.TemporaryDirectory() as tmpdir:
    ckpt_path = Path(tmpdir) / "ckpt.pt"
    save_checkpoint(ckpt_path, model, optimizer, scheduler, epoch=3, best_val_loss=0.42)

    reloaded = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    reloaded_opt = torch.optim.AdamW(reloaded.parameters(), lr=1e-3)
    reloaded_sched = torch.optim.lr_scheduler.CosineAnnealingLR(reloaded_opt, T_max=10)
    epoch, best_val = load_checkpoint(ckpt_path, reloaded, reloaded_opt, reloaded_sched)

    reloaded.eval()
    with torch.inference_mode():
        reloaded_out = reloaded(x_probe)

    assert (epoch, best_val) == (3, 0.42)
    assert torch.equal(ref_out, reloaded_out)
    assert reloaded_sched.last_epoch == scheduler.last_epoch

    # Demonstrate weights_only=True blocks arbitrary pickled objects
    meta_path = Path(tmpdir) / "meta.pt"
    torch.save(CustomMeta(tag="exp-1"), meta_path)
    blocked = False
    try:
        torch.load(meta_path, map_location="cpu", weights_only=True)
    except Exception:
        blocked = True
    assert blocked is True

    with torch.serialization.safe_globals([CustomMeta]):
        loaded_meta = torch.load(meta_path, map_location="cpu", weights_only=True)
    assert loaded_meta.tag == "exp-1"
    print("Safe checkpoint parity verified | Custom class blocked by default:", blocked)
```

**Security Takeaway:** Starting in **PyTorch 2.6**, `weights_only=True` is the default to prevent arbitrary code execution via malicious pickle payloads inside `.pt` checkpoints. Always pass `weights_only=True` explicitly, store pure tensors + primitives, and use scoped `torch.serialization.safe_globals([...])` only for trusted custom types.

---

[← Back to Day 25 Problems](../day_25.md) · [30-Day Index](../README.md) · [Day 26 Problems →](../day_26.md)
