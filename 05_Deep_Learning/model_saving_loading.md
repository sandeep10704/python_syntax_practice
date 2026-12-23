# Model Saving and Loading

> **Version note (CRITICAL — PyTorch 2.6+):** Starting in **PyTorch 2.6**, `torch.load()` changed its default from `weights_only=False` to **`weights_only=True`**! Pickle-based loading can execute arbitrary Python code when unpickling untrusted files, so `weights_only=True` restricts deserialization to tensors, primitives, dicts/lists/tuples, and explicitly allowlisted safe globals.

Always save **`state_dict()`** (not pickled `nn.Module` objects), store full **checkpoint dicts** for resumable training, and load pretrained weights **before** calling `torch.compile()`.

---

## Important Syntax

| Task | Syntax (PyTorch 2.6+) | Notes |
|---|---|---|
| Save weights only (recommended) | `torch.save(model.state_dict(), "model.pt")` | Small, portable across refactors |
| Load weights safely (2.6+ default) | `sd = torch.load("model.pt", map_location=device, weights_only=True)` | Safe against arbitrary pickle execution |
| Apply weights | `model.load_state_dict(sd, strict=True)` | Returns `IncompatibleKeys(missing_keys, unexpected_keys)` |
| Transfer learning (partial load) | `model.load_state_dict(sd, strict=False)` | Ignores mismatched head/new layers |
| Load trusted custom class/obj | `torch.serialization.add_safe_globals([MyConfig])` or `weights_only=False` | Use `weights_only=False` **ONLY** on files you created/trust |
| Full resumable checkpoint | `torch.save({"model": ..., "optimizer": ..., "scheduler": ..., "scaler": ..., "epoch": ..., "best_val_loss": ...}, path)` | Pure tensors + primitives → works with `weights_only=True`! |
| Safe zero-copy alternative | `safetensors.torch.save_file(sd, "model.safetensors")` | No pickle, mmap-fast, standard on Hugging Face |

---

## Commonly Used Methods & Functions

| Function / Method | Purpose | Key Gotcha |
|---|---|---|
| `model.state_dict()` | OrderedDict mapping layer names → param/buffer tensors | Contains `_orig_mod.` prefix if called on compiled model! |
| `model.load_state_dict(sd, strict=True)` | Copies weights into instantiated model | Always call `model.eval()` afterward for inference |
| `torch.save(obj, path)` | Serializes tensor/dict via zip+pickle | Prefer CPU tensors or pure dicts of tensors + Python scalars |
| `torch.load(path, map_location=..., weights_only=True)` | Safe deserializer (PyTorch 2.6+ default) | Pass `map_location="cpu"` or target `device` when moving GPU↔CPU |
| `torch.serialization.add_safe_globals([...])` | Global allowlist for `weights_only=True` | Prefer scoped `with torch.serialization.safe_globals([...]):` |
| `torch.serialization.safe_globals([...])` | Context-manager allowlist | Safer than mutating global allowlist |
| `safetensors.torch.save_file` / `load_file` | Pickle-free tensor format | Rejects shared tensors (e.g., tied embeddings) unless cloned/configured |

---

## Syntax Examples with Expected Outputs

### 1. Save & load `state_dict()` (recommended standard)

```python
import torch
import torch.nn as nn

model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
torch.save(model.state_dict(), "weights.pt")

# Recreate architecture first, then load safely
reloaded = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
state = torch.load("weights.pt", map_location="cpu", weights_only=True)
res = reloaded.load_state_dict(state, strict=True)
reloaded.eval()
print(res)
# Output: <All keys matched successfully>
```

### 2. Full resumable training checkpoint (PyTorch 2.6+ `weights_only=True` compatible!)

```python
import torch
import torch.nn as nn

def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    best_val_loss: float,
) -> None:
    # Unwrap DDP (.module) and torch.compile (_orig_mod) if present
    raw_model = model
    if hasattr(raw_model, "module"):
        raw_model = raw_model.module
    if hasattr(raw_model, "_orig_mod"):
        raw_model = raw_model._orig_mod

    ckpt = {
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if (scaler is not None and scaler.is_enabled()) else None,
        "epoch": epoch,
        "best_val_loss": float(best_val_loss),
    }
    torch.save(ckpt, path)

def load_checkpoint(
    path: str,
    model: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[int, float]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt["optimizer"] is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt["scheduler"] is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt["scaler"] is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return int(ckpt["epoch"]), float(ckpt["best_val_loss"])
```

### 3. Loading across devices (`map_location`)

```python
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = nn.Linear(8, 2).to(device)

# Checkpoint originally saved on cuda:0 → load cleanly on CPU or another GPU
# state = torch.load("gpu_weights.pt", map_location="cpu", weights_only=True)
# OR directly onto target device:
# state = torch.load("gpu_weights.pt", map_location=device, weights_only=True)
# model.load_state_dict(state)
```

### 4. Handling `torch.compile()` `_orig_mod.` prefix

```python
import torch
import torch.nn as nn

# BEST PRACTICE: Save raw model (or unwrap _orig_mod) & load weights BEFORE torch.compile()!
def strip_prefix(state_dict: dict, prefix: str = "_orig_mod.") -> dict:
    return {
        (k.removeprefix(prefix)): v
        for k, v in state_dict.items()
    }

# Example: simulate a state_dict saved directly from a compiled model
raw_sd = {"_orig_mod.weight": torch.randn(2, 4), "_orig_mod.bias": torch.randn(2)}
clean_sd = strip_prefix(raw_sd, "_orig_mod.")
# Also works for DDP checkpoints with prefix="module."!

model = nn.Linear(4, 2)
print(model.load_state_dict(clean_sd))
# Output: <All keys matched successfully>

# NOW compile after loading:
# model = torch.compile(model)
```

### 5. `strict=False` for transfer learning (swapping classification head)

```python
import torch
import torch.nn as nn

# Pretrained 1000-class model checkpoint
pretrained = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1000))
sd = pretrained.state_dict()

# Drop head keys whose shape changed (1000 -> 5), or keep matching backbone keys
filtered_sd = {k: v for k, v in sd.items() if not k.startswith("2.")}

finetune = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 5))
incompatible = finetune.load_state_dict(filtered_sd, strict=False)
print("missing:", incompatible.missing_keys)
print("unexpected:", incompatible.unexpected_keys)
# Output:
# missing: ['2.weight', '2.bias']
# unexpected: []
```

### 6. PyTorch 2.6+ `safe_globals` / `add_safe_globals` for custom metadata

```python
from dataclasses import dataclass
import torch

@dataclass
class RunConfig:
    lr: float
    hidden: int

cfg = RunConfig(lr=3e-4, hidden=64)
torch.save({"config": cfg, "w": torch.randn(2, 2)}, "with_cfg.pt")

# Fails under PyTorch 2.6+ default weights_only=True unless allowlisted!
with torch.serialization.safe_globals([RunConfig]):
    loaded = torch.load("with_cfg.pt", weights_only=True)
print(loaded["config"])
# Output: RunConfig(lr=0.0003, hidden=64)

# Or globally (once per process):
# torch.serialization.add_safe_globals([RunConfig])
```

> **Tip:** To avoid `safe_globals` altogether, save configs as plain `dict`s (`dataclasses.asdict(cfg)`) or a companion `config.json`!

---

## Practical Real-World Examples

### 1. Atomic best-checkpoint save (never corrupts last good file if killed mid-write)

```python
import os
from pathlib import Path
import torch

def atomic_save(obj: dict, path: str | Path) -> None:
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)  # atomic rename on POSIX filesystems
```

### 2. Using `safetensors` (Hugging Face ecosystem standard)

```python
# pip install safetensors
from safetensors.torch import save_file, load_file
import torch.nn as nn

model = nn.Linear(16, 4)
# save_file(model.state_dict(), "model.safetensors")
# state = load_file("model.safetensors", device="cpu")
# model.load_state_dict(state)
```

Why `safetensors` is popular:
- **Zero arbitrary code execution** (no pickle at all).
- **Zero-copy memory mapping (`mmap`)** for instant LLM/VLM weight loading.
- Header stores exact shapes/dtypes so you can inspect tensors without reading full weights.

---

## Common Mistakes & Solutions

| Mistake | ❌ Wrong | ✅ Right |
|---|---|---|
| Blindly saving full model | `torch.save(model, "m.pt")` (breaks on class rename/move & requires `weights_only=False`!) | `torch.save(model.state_dict(), "m.pt")` |
| `UnpicklingError` on PyTorch 2.6+ | Panicking and blindly setting `weights_only=False` on untrusted `.pt` files | Inspect error; allowlist specific class via `safe_globals([...])` (use `weights_only=False` only for trusted own files) |
| Calling `load_state_dict` on compiled model | Saving raw `compiled.state_dict()` then loading into eager model → `Unexpected key(s): _orig_mod.*` | Load weights **before** `torch.compile()`, or strip `"_orig_mod."` prefix |
| Passing mismatched shape with `strict=False` | `load_state_dict(full_1000cls_sd, strict=False)` → STILL raises **`size mismatch`** `RuntimeError`! | Filter out keys whose shapes differ (`if v.shape == model_sd[k].shape`) before `strict=False` |
| Loading GPU checkpoint on CPU-only machine | `torch.load("cuda.pt")` → `RuntimeError: Attempting to deserialize object on a CUDA device` | `torch.load("cuda.pt", map_location="cpu", weights_only=True)` |
| Forgetting `model.eval()` after loading for inference | BatchNorm/Dropout remain active → noisy predictions! | Call `model.eval()` right after `load_state_dict` |
| Saving only weights when intending to resume | Loses AdamW moments, LR scheduler step, scaler state & epoch | Save full checkpoint dict (`model`, `optimizer`, `scheduler`, `scaler`, `epoch`, `best_val_loss`) |
| Loading `state_dict` with `model.load_state_dict("weights.pt")` | Passing file path string directly → `TypeError` | Call `torch.load()` first, then pass the resulting dict |

---

## When to Use Each Method

| Need | Best Choice | Why |
|---|---|---|
| Standard PyTorch model sharing / inference | `model.state_dict()` + `weights_only=True` | Safe, minimal, survives code refactors |
| Resuming interrupted long training | Full checkpoint dict (`model`, `opt`, `sched`, `scaler`, `epoch`) | Exact continuation of training dynamics |
| Transfer learning with new head | Filter shape-mismatched keys + `strict=False` | Reuses backbone cleanly; prints missing/unexpected keys |
| Compiled (`torch.compile`) or DDP model | Unwrap `._orig_mod` / `.module` when saving; load **before** compiling | Keeps keys canonical (`layer.weight`, not `_orig_mod.module.layer.weight`) |
| Publishing/loading large LLM/CV weights | `safetensors` | No pickle risk, mmap-fast, cross-framework |
| Legacy trusted checkpoint with custom objects | `with torch.serialization.safe_globals([Cls]): torch.load(...)` | Minimal security relaxation |

---

## Practice Exercises

1. **(Easy)** Save a `nn.Sequential` model's `state_dict()` to a temporary file, reload it into a fresh instance using `map_location="cpu", weights_only=True`, and verify identical outputs on the same input tensor (in `eval()` mode).
   <details><summary>Solution</summary>

   ```python
   import tempfile, torch, torch.nn as nn

   m1 = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.5), nn.Linear(8, 2)).eval()
   m2 = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.5), nn.Linear(8, 2)).eval()
   x = torch.randn(3, 4)

   with tempfile.NamedTemporaryFile(suffix=".pt") as f:
       torch.save(m1.state_dict(), f.name)
       m2.load_state_dict(torch.load(f.name, map_location="cpu", weights_only=True))

   print(torch.allclose(m1(x), m2(x)))  # True
   ```
   </details>

2. **(Easy)** Given a `state_dict` whose keys start with `"_orig_mod.module."`, strip both prefixes cleanly so it loads into a regular single-GPU eager model.
   <details><summary>Solution</summary>

   ```python
   def clean_keys(sd: dict) -> dict:
       out = {}
       for k, v in sd.items():
           for p in ("_orig_mod.", "module."):
               if k.startswith(p):
                   k = k[len(p):]
           out[k] = v
       return out

   sample = {"_orig_mod.module.fc.weight": 1, "_orig_mod.module.fc.bias": 2}
   print(clean_keys(sample))  # {'fc.weight': 1, 'fc.bias': 2}
   ```
   </details>

3. **(Medium)** Write a shape-safe `load_pretrained_partial(model, sd)` helper that drops keys with mismatched shapes, loads with `strict=False`, and prints loaded vs skipped keys.
   <details><summary>Solution</summary>

   ```python
   import torch.nn as nn

   def load_pretrained_partial(model: nn.Module, sd: dict) -> None:
       target = model.state_dict()
       compatible = {k: v for k, v in sd.items() if k in target and v.shape == target[k].shape}
       skipped = [k for k in sd if k not in compatible]
       res = model.load_state_dict(compatible, strict=False)
       print(f"Loaded {len(compatible)} | Skipped {len(skipped)} | Missing {res.missing_keys}")
   ```
   </details>

4. **(Medium)** Demonstrate saving and resuming a full checkpoint containing `model`, `AdamW`, `CosineAnnealingLR`, `epoch`, and `best_val_loss` using **only** `weights_only=True` (no `safe_globals` needed).
   <details><summary>Solution</summary>

   ```python
   import tempfile, torch, torch.nn as nn

   m = nn.Linear(4, 2)
   opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
   sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
   opt.step(); sched.step()

   with tempfile.NamedTemporaryFile(suffix=".pt") as f:
       torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": 1, "best": 0.42}, f.name)
       ckpt = torch.load(f.name, map_location="cpu", weights_only=True)
       print(ckpt["epoch"], ckpt["best"], list(ckpt.keys()))
   ```
   </details>

5. **(Advanced)** Reproduce the PyTorch 2.6+ `weights_only=True` behavior with a custom `@dataclass`, then fix loading using `with torch.serialization.safe_globals([...]):` without falling back to `weights_only=False`.
   <details><summary>Solution</summary>

   ```python
   import tempfile
   from dataclasses import dataclass
   import torch

   @dataclass
   class Meta:
       name: str
       epochs: int

   with tempfile.NamedTemporaryFile(suffix=".pt") as f:
       torch.save({"meta": Meta("resnet", 50), "w": torch.zeros(2)}, f.name)
       try:
           torch.load(f.name, weights_only=True)
       except Exception as e:
           print("Blocked as expected:", type(e).__name__)
       with torch.serialization.safe_globals([Meta]):
           data = torch.load(f.name, weights_only=True)
           print("Allowed:", data["meta"])
   ```
   </details>

6. **(Advanced)** Implement a rolling checkpoint manager that keeps only the `last.pt` and `best.pt` checkpoints using atomic writes (`tmp` + `os.replace`) so a crash never corrupts `best.pt`.
   <details><summary>Solution</summary>

   ```python
   import os
   from pathlib import Path
   import torch

   class CheckpointManager:
       def __init__(self, out_dir: str | Path) -> None:
           self.dir = Path(out_dir)
           self.dir.mkdir(parents=True, exist_ok=True)
           self.best = float("inf")

       def _atomic(self, ckpt: dict, path: Path) -> None:
           tmp = path.with_suffix(".pt.tmp")
           torch.save(ckpt, tmp)
           os.replace(tmp, path)

       def save(self, ckpt: dict, val_loss: float) -> bool:
           self._atomic(ckpt, self.dir / "last.pt")
           if val_loss < self.best:
               self.best = val_loss
               self._atomic(ckpt, self.dir / "best.pt")
               return True
           return False
   ```
   </details>

---

## Quick Revision Summary

- **PyTorch 2.6+ default:** `torch.load(..., weights_only=True)`. Only allows tensors & safe primitives unless allowlisted via `safe_globals([...])`.
- Always save **`model.state_dict()`**, not the full pickled model object.
- Store resumable checkpoints as plain dicts (`model`, `optimizer`, `scheduler`, `scaler`, `epoch`, `best_val_loss`).
- Always pass `map_location=device` when moving checkpoints across machines/GPUs.
- Unwrap `_orig_mod.` / `module.` when saving; load weights **before** calling `torch.compile(model)`.
- Consider `safetensors` for sharing/loading weights with zero pickle risk.

## Related Notes

- Prev: [GPU and CUDA](./gpu_and_cuda.md)
- Prev: [Training Loops](./training_loops.md)
- Cross-ref: [Neural Networks](./neural_networks.md) · [Data Loading and Saving](../03_Pandas/data_loading_and_saving.md)
