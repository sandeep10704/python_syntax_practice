# GPU and CUDA

> **Version note:** Written for **PyTorch 2.x (2.6+)**. Supports NVIDIA CUDA (`"cuda"`), Apple Silicon Metal (`"mps"`), and CPU (`"cpu"`). Use `torch.set_float32_matmul_precision("high")` on Ampere+ GPUs (RTX 30xx/40xx, A100, H100) to unlock TF32 tensor-core speedups.

Most GPU bugs fall into three buckets: **device mismatch** (CPU vs CUDA tensors in the same op), **out-of-memory (OOM)** from leaked graphs or oversized batches, and **silent bottlenecks** from CPU→GPU syncs or unpinned DataLoaders.

---

## Important Syntax

| Task | Syntax | Notes |
|---|---|---|
| Check CUDA | `torch.cuda.is_available()` | Returns `bool` |
| Check Apple MPS | `torch.backends.mps.is_available()` | macOS M1–M4 acceleration |
| Check bf16 support | `torch.cuda.is_bf16_supported()` | True on Ampere+ GPUs |
| Move model (in-place!) | `model.to(device)` | Mutates params/buffers in place |
| Move tensor (returns new!) | `x = x.to(device, non_blocking=True)` | Must **reassign** `x = ...`! |
| Async host→device transfer | `DataLoader(..., pin_memory=True)` + `non_blocking=True` | Overlaps copy with GPU compute |
| Active tensor VRAM | `torch.cuda.memory_allocated()` | Bytes currently held by live tensors |
| Caching allocator VRAM | `torch.cuda.memory_reserved()` | Bytes reserved from GPU driver (shown by `nvidia-smi`) |
| Peak VRAM watermark | `torch.cuda.max_memory_allocated()` | Reset with `reset_peak_memory_stats()` |
| Release unused cached blocks | `torch.cuda.empty_cache()` | Does NOT free live tensors! |
| Accurate GPU timing | `torch.cuda.synchronize()` / `torch.cuda.Event` | CUDA kernels are **asynchronous** |
| TF32 matmul speedup | `torch.set_float32_matmul_precision("high")` | ~1.5×–3× faster fp32 matmuls on Ampere+ |
| NHWC memory layout | `model.to(memory_format=torch.channels_last)` | Faster Conv2d on Tensor Cores |

---

## Commonly Used Methods & Functions

| Function | Return / Purpose |
|---|---|
| `torch.cuda.device_count()` | Number of visible CUDA GPUs |
| `torch.cuda.get_device_name(0)` | e.g., `"NVIDIA A100-SXM4-80GB"` |
| `torch.cuda.get_device_capability(0)` | `(major, minor)`, e.g., `(8, 0)` for Ampere |
| `torch.cuda.mem_get_info(0)` | `(free_bytes, total_bytes)` from driver |
| `torch.cuda.reset_peak_memory_stats()` | Resets `max_memory_allocated()` counter |
| `torch.cuda.memory_summary()` | Detailed human-readable allocator dump |
| `torch.cuda.set_device(local_rank)` | Pin current process to one GPU (DDP) |
| `x.get_device()` | Returns GPU index (`0`, `1`, ...) or `-1` for CPU |
| `x.is_cuda` | Quick `bool` check |

---

## Syntax Examples with Expected Outputs

### 1. Device-agnostic helper (`cuda` → `mps` → `cpu`)

```python
import torch

def get_device(prefer_mps: bool = True) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

device = get_device()
print("Using device:", device)
# Output (example):
# Using device: cuda   (or mps / cpu)
```

### 2. Moving models vs tensors (critical difference!)

```python
import torch
import torch.nn as nn

device = get_device()

model = nn.Linear(16, 4)
model.to(device)                 # IN-PLACE (also returns self, so chaining works)

x = torch.randn(8, 16)           # [8, 16] on cpu
x_bad = x
x_bad.to(device)                 # BUG: return value discarded! x_bad is still on CPU!
x = x.to(device, non_blocking=True)  # RIGHT: reassign!

print(x_bad.device, x.device, next(model.parameters()).device)
# Output (on CUDA): cpu cuda:0 cuda:0
```

### 3. CUDA memory inspection helper

```python
import torch

def print_gpu_mem(tag: str = "") -> None:
    if not torch.cuda.is_available():
        print(f"[{tag}] CUDA not available")
        return
    mb = 1024 ** 2
    alloc = torch.cuda.memory_allocated() / mb
    res = torch.cuda.memory_reserved() / mb
    peak = torch.cuda.max_memory_allocated() / mb
    free, total = (b / mb for b in torch.cuda.mem_get_info())
    print(f"[{tag}] alloc={alloc:.1f}MB | reserved={res:.1f}MB | peak={peak:.1f}MB | free={free:.0f}/{total:.0f}MB")

# Example usage around a heavy step:
# torch.cuda.reset_peak_memory_stats()
# print_gpu_mem("before")
# out = model(x)
# out.sum().backward()
# print_gpu_mem("after bwd")
# torch.cuda.empty_cache()
```

### 4. TF32 & `channels_last` for CNN throughput on Tensor Cores

```python
import torch
import torch.nn as nn

if torch.cuda.is_available():
    # Enables TF32 for fp32 matmuls/convs on Ampere+ GPUs
    torch.set_float32_matmul_precision("high")

conv_net = nn.Sequential(
    nn.Conv2d(3, 64, kernel_size=3, padding=1),
    nn.ReLU(),
)
x = torch.randn(8, 3, 224, 224)  # logical shape STILL [B, C, H, W]!

conv_net = conv_net.to(memory_format=torch.channels_last)
x = x.to(memory_format=torch.channels_last)
out = conv_net(x)
print(out.shape, out.is_contiguous(memory_format=torch.channels_last))
# Output: torch.Size([8, 64, 224, 224]) True
```

---

## Practical Real-World Examples

### 1. Debugging `CUDA out of memory` (systematic checklist)

When you hit `torch.OutOfMemoryError: CUDA out of memory`:

1. **Delete stray references & inspect peak memory:**
   ```python
   import gc, torch
   # Make sure no `loss`, `out`, or `logits` list holds computation graphs!
   gc.collect()
   torch.cuda.empty_cache()
   print(torch.cuda.memory_summary(abbreviated=True))
   ```
2. **Switch to `bfloat16` / `float16` AMP** — halves activation memory.
3. **Halve `batch_size` and double `grad_accum_steps`** — identical effective batch size.
4. **Wrap validation/inference in `@torch.inference_mode()`** — stops saving activations.
5. **Use activation/gradient checkpointing** (`torch.utils.checkpoint.checkpoint`) for very deep Transformers.
6. **Reduce fragmentation** with env var before launching Python:
   ```bash
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py
   ```
7. **Check zombie processes** holding VRAM:
   ```bash
   nvidia-smi
   ```

### 2. Brief DDP (`DistributedDataParallel`) + `torchrun` overview

Single-node multi-GPU training uses **1 process per GPU** launched via `torchrun` (prefer DDP over legacy `DataParallel`):

```python
# train_ddp.py (minimal skeleton)
import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

def main() -> None:
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    ds = TensorDataset(torch.randn(1024, 16), torch.randint(0, 4, (1024,)))
    sampler = DistributedSampler(ds, shuffle=True)
    loader = DataLoader(ds, batch_size=32, sampler=sampler, num_workers=2, pin_memory=True)

    model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 4)).to(device)
    ddp_model = DDP(model, device_ids=[local_rank])
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    for epoch in range(2):
        sampler.set_epoch(epoch)  # MUST call so shards reshuffle each epoch!
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = crit(ddp_model(x), y)
            loss.backward()
            opt.step()

    if local_rank == 0:
        torch.save(ddp_model.module.state_dict(), "model.pt")  # unwrap .module!
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

Launch on 4 GPUs:
```bash
torchrun --standalone --nproc_per_node=4 train_ddp.py
```

---

## Common Mistakes & Solutions

| Mistake | ❌ Wrong | ✅ Right |
|---|---|---|
| Not reassigning `tensor.to(device)` | `x.to(device); model(x)` → `RuntimeError: Expected all tensors to be on the same device` | `x = x.to(device)` |
| Creating helper tensors on CPU inside `forward()` | `pe = torch.arange(T)` inside CUDA model | `pe = torch.arange(T, device=x.device)` or `self.register_buffer(...)` |
| Storing plain tensor attribute on `nn.Module` | `self.scale = torch.tensor([2.0])` (stays on CPU after `model.to("cuda")`!) | `self.register_buffer("scale", torch.tensor([2.0]))` |
| Calling `empty_cache()` expecting OOM fix | `torch.cuda.empty_cache()` inside every batch (slows training & doesn't free live tensors) | Delete live references (`loss.item()`), shrink batch size, use AMP |
| Timing CUDA ops with bare `time.perf_counter()` | Measures only async kernel **launch** latency! | Call `torch.cuda.synchronize()` before start/end or use `torch.cuda.Event` |
| Saving `ddp_model.state_dict()` directly | Adds `"module."` prefix to every key | Save `ddp_model.module.state_dict()` on `rank == 0` |
| Forgetting `sampler.set_epoch(epoch)` in DDP | Every epoch repeats the exact same shard order | Call `sampler.set_epoch(epoch)` at top of every epoch |
| Passing `cuda` device index without checking MPS | `torch.cuda.set_device(0)` on Mac crashes | Guard CUDA-only APIs with `if device.type == "cuda":` |

---

## When to Use Each Method

| Scenario | Best Choice | Reason |
|---|---|---|
| Portable laptop / Colab / server code | `get_device()` (`cuda` → `mps` → `cpu`) | Zero code edits across machines |
| Fast host→GPU batch loading | `pin_memory=True` + `.to(device, non_blocking=True)` | Overlaps PCIe transfer with compute |
| Ampere+ fp32 training speedup | `torch.set_float32_matmul_precision("high")` | Free TF32 speedup on RTX 30xx+/A100/H100 |
| Vision CNNs on CUDA Tensor Cores | `memory_format=torch.channels_last` | Layout matches Tensor Core expectations |
| Multi-GPU training | DDP + `torchrun` | Linear scaling, no GIL bottleneck (unlike `DataParallel`) |
| Diagnosing slow memory growth | `max_memory_allocated()` + `memory_summary()` | Distinguishes real leaks from allocator cache |

---

## Practice Exercises

1. **(Easy)** Write a helper `describe_device()` that prints the selected device (`cuda`/`mps`/`cpu`), and if CUDA is available, prints GPU name, compute capability, and bf16 support.
   <details><summary>Solution</summary>

   ```python
   import torch

   def describe_device() -> torch.device:
       if torch.cuda.is_available():
           print("GPU:", torch.cuda.get_device_name(0))
           print("Capability:", torch.cuda.get_device_capability(0))
           print("bf16 supported:", torch.cuda.is_bf16_supported())
           return torch.device("cuda")
       if torch.backends.mps.is_available():
           print("Device: Apple MPS")
           return torch.device("mps")
       print("Device: CPU")
       return torch.device("cpu")

   describe_device()
   ```
   </details>

2. **(Easy)** Fix this device-mismatch bug in a custom module that multiplies input `x` by a fixed vector `self.weights`:
   `self.weights = torch.ones(4)` → crashes when `model.to("cuda")` and `x` is on CUDA.
   <details><summary>Solution</summary>

   ```python
   import torch
   import torch.nn as nn

   class FixedScale(nn.Module):
       def __init__(self) -> None:
           super().__init__()
           self.register_buffer("weights", torch.ones(4))  # moves with .to(device)!

       def forward(self, x: torch.Tensor) -> torch.Tensor:
           return x * self.weights
   ```
   </details>

3. **(Medium)** Write a helper `move_batch(batch, device)` that recursively moves arbitrarily nested `dict`, `list`, `tuple`, and `torch.Tensor` batches to `device` with `non_blocking=True`.
   <details><summary>Solution</summary>

   ```python
   import torch

   def move_batch(batch, device: torch.device):
       if torch.is_tensor(batch):
           return batch.to(device, non_blocking=True)
       if isinstance(batch, dict):
           return {k: move_batch(v, device) for k, v in batch.items()}
       if isinstance(batch, tuple):
           return tuple(move_batch(v, device) for v in batch)
       if isinstance(batch, list):
           return [move_batch(v, device) for v in batch]
       return batch

   b = {"x": torch.randn(2, 4), "meta": (torch.tensor([1, 2]), "ok")}
   print(move_batch(b, torch.device("cpu"))["x"].device)
   ```
   </details>

4. **(Medium)** Benchmark a `[2048, 2048] @ [2048, 2048]` matmul accurately using `torch.cuda.Event` (or `perf_counter` on CPU) and compare `"highest"` vs `"high"` float32 matmul precision on CUDA.
   <details><summary>Solution</summary>

   ```python
   import time, torch

   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   a = torch.randn(2048, 2048, device=device)
   b = torch.randn(2048, 2048, device=device)

   for prec in ("highest", "high"):
       torch.set_float32_matmul_precision(prec)
       _ = a @ b  # warmup
       if device.type == "cuda":
           torch.cuda.synchronize()
           s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
           s.record()
           for _ in range(10):
               _ = a @ b
           e.record()
           torch.cuda.synchronize()
           print(f"{prec}: {s.elapsed_time(e)/10:.2f} ms")
       else:
           t0 = time.perf_counter()
           _ = a @ b
           print(f"{prec} (CPU): {(time.perf_counter()-t0)*1000:.2f} ms")
   ```
   </details>

5. **(Advanced)** Simulate an activation memory spike vs `torch.utils.checkpoint.checkpoint` on a 10-layer MLP and print `max_memory_allocated()` difference on CUDA.
   <details><summary>Solution</summary>

   ```python
   import torch
   import torch.nn as nn
   from torch.utils.checkpoint import checkpoint

   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   layers = nn.ModuleList([nn.Sequential(nn.Linear(1024, 1024), nn.GELU()) for _ in range(10)]).to(device)
   x = torch.randn(128, 1024, device=device, requires_grad=True)

   def run(use_ckpt: bool):
       if device.type == "cuda":
           torch.cuda.reset_peak_memory_stats()
       h = x
       for blk in layers:
           h = checkpoint(blk, h, use_reentrant=False) if use_ckpt else blk(h)
       h.sum().backward()
       if device.type == "cuda":
           print(f"ckpt={use_ckpt}: peak={torch.cuda.max_memory_allocated()/1024**2:.1f} MB")

   run(False)
   run(True)
   ```
   </details>

6. **(Advanced)** Selectively disable `channels_last` only for non-4D layers or verify that a 4D Conv2d model outputs valid shape and gradients under `torch.channels_last`.
   <details><summary>Solution</summary>

   ```python
   import torch
   import torch.nn as nn

   m = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 4, 1))
   m = m.to(memory_format=torch.channels_last)
   x = torch.randn(2, 3, 32, 32).to(memory_format=torch.channels_last)
   out = m(x)
   out.sum().backward()
   print(out.shape, out.is_contiguous(memory_format=torch.channels_last))
   ```
   </details>

---

## Quick Revision Summary

- Always write device-agnostic code via `cuda` → `mps` → `cpu`.
- `model.to(device)` is **in-place**; `x = x.to(device)` must be **reassigned**.
- Register non-trainable module tensors with `self.register_buffer(...)`.
- Pair `pin_memory=True` with `non_blocking=True` for async CPU→GPU copies.
- `memory_allocated()` = live tensors; `memory_reserved()` = allocator pool; `empty_cache()` only frees unused pool blocks.
- Use `torch.set_float32_matmul_precision("high")` on Ampere+ and `DDP` + `torchrun` for multi-GPU training.

## Related Notes

- Prev: [Training Loops](./training_loops.md)
- Next: [Model Saving and Loading](./model_saving_loading.md)
- Cross-ref: [PyTorch Tensors](./pytorch_tensors.md) · [Datasets and DataLoaders](./datasets_and_dataloaders.md)
