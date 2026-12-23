# PyTorch Tensors

> **Version note:** Written for **PyTorch 2.x (2.6+)**. Core tensor APIs are stable across PyTorch 2.x; `torch.bfloat16` CPU/GPU support and `torch.from_numpy` behavior reflect modern 2.6+ defaults.

Tensors are PyTorch's fundamental N-dimensional array container: identical in spirit to `numpy.ndarray`, with two additions—**accelerator placement** (`cpu`, `cuda`, `mps`) and **autograd tracking** (`requires_grad`). Because PyTorch and NumPy share raw C memory layouts on CPU, converting between them can be zero-copy when dtypes and strides cooperate.

---

## Important Syntax

| Task | Syntax | Notes / Shape |
|---|---|---|
| Copy from Python/NumPy | `torch.tensor(data, dtype=..., device=...)` | Always copies data |
| **Zero-copy from NumPy** | `torch.from_numpy(arr)` | **Shared memory** on CPU; rejects non-writable arrays (PyTorch 2.x warns) |
| Zero-copy when possible | `torch.as_tensor(data, dtype=..., device=...)` | Avoids copy if `data` is already a matching CPU tensor or ndarray |
| Constant / empty alloc | `torch.zeros(*shape)`, `torch.ones(*shape)`, `torch.full(shape, val)`, `torch.empty(*shape)` | Shape tuple or unpacked ints |
| Match existing tensor | `torch.zeros_like(x)`, `torch.randn_like(x)` | Inherits `dtype`, `device`, `layout` |
| Ranges & identity | `torch.arange(start, end, step)`, `torch.linspace(start, end, steps)`, `torch.eye(n)` | `arange` excludes `end`; `linspace` includes both |
| Random sampling | `torch.rand(*s)`, `torch.randn(*s)`, `torch.randint(lo, hi, shape)` | Uniform $[0,1)$, $\mathcal{N}(0,1)$, integer $[lo, hi)$ |
| Cast dtype / move device | `x.to(dtype=torch.bfloat16, device="cuda")` | Non-mutating; returns self if unchanged |
| Export to NumPy | `x.detach().cpu().numpy()` | Shares memory once on CPU |
| Extract Python scalar | `x.item()` | Only valid for 1-element tensors |
| Reproducible RNG | `g = torch.Generator().manual_seed(42)` | Pass `generator=g` to rand/split calls |

---

## Commonly Used Methods & Functions

| Method / Attribute | Purpose | Return / Effect |
|---|---|---|
| `x.shape` / `x.size()` | Dimension sizes | `torch.Size([...])` (`x.size(d)` gets one dim) |
| `x.ndim` / `x.dim()` | Number of dimensions (rank) | `int` |
| `x.numel()` | Total element count | `int` |
| `x.dtype` | Element type | e.g., `torch.float32`, `torch.int64` |
| `x.device` | Memory location | e.g., `device(type='cpu')`, `device(type='cuda', index=0)` |
| `x.requires_grad` | Autograd tracking flag | `bool` |
| `x.stride()` | Step sizes in memory per dim | `tuple[int, ...]` |
| `x.is_contiguous()` | Row-major C-contiguous check | `bool` |
| `x.is_floating_point()` | Float/bfloat16/half check | `bool` |
| `x.clone()` | Deep copy (preserves autograd graph) | New tensor with own storage |
| `x.detach()` | Same storage, cut from autograd graph | View tensor with `requires_grad=False` |
| `x.float()` / `.long()` / `.bool()` / `.bfloat16()` / `.half()` | Shorthand dtype casts | Same as `x.to(torch.<dtype>)` |
| `x.tolist()` | Convert to nested Python lists | `list` (always copies to CPU) |
| `x.new_zeros(*shape)` | Create tensor matching `x`'s dtype & device | Avoids hardcoding `device=x.device` |
| `torch.frombuffer(buf, dtype=...)` | Zero-copy view from Python bytes/buffer | 1D tensor sharing buffer memory |

### Common Dtypes & Typical Uses

| PyTorch `dtype` | Alias | Bits | Typical Role |
|---|---|---|---|
| `torch.float32` | `torch.float` | 32 | Default weights, activations, CPU/general training |
| `torch.bfloat16` | — | 16 | Modern AMP on Ampere+/TPU; same exponent range as fp32 (no GradScaler needed) |
| `torch.float16` | `torch.half` | 16 | Legacy/T4 AMP; narrower range (requires `GradScaler`) |
| `torch.float64` | `torch.double` | 64 | Numerical checks (`gradcheck`), scientific computing |
| `torch.int64` | `torch.long` | 64 | Class indices (`CrossEntropyLoss`), token IDs (`nn.Embedding`), indexing |
| `torch.int32` | `torch.int` | 32 | Integer counters, box coords, lightweight IDs |
| `torch.uint8` | — | 8 | Raw image pixels `[0, 255]` before scaling |
| `torch.bool` | — | 8 | Masks, attention masks, boolean indexing |

---

## Syntax Examples with Expected Outputs

### 1. Creating tensors & inspecting metadata

```python
import torch

a = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)  # [2, 3]
print(a.shape, a.ndim, a.numel(), a.dtype, a.device, a.requires_grad)
# Output: torch.Size([2, 3]) 2 6 torch.float32 cpu False

z = torch.zeros_like(a, dtype=torch.bool)  # [2, 3]
print(z)
# Output:
# tensor([[False, False, False],
#         [False, False, False]])

idx = torch.arange(0, 10, 2)  # [5]
grid = torch.linspace(0.0, 1.0, 5)  # [5]
print(idx, grid)
# Output: tensor([0, 2, 4, 6, 8]) tensor([0.0000, 0.2500, 0.5000, 0.7500, 1.0000])

g = torch.Generator().manual_seed(42)
w = torch.randn(2, 3, generator=g)  # [2, 3]
print(w.stride(), w.is_contiguous())
# Output: (3, 1) True
```

### 2. Shared-memory bridge: `torch.from_numpy()` vs `torch.tensor()`

```python
import numpy as np
import torch

np_arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)  # (3,)

t_shared = torch.from_numpy(np_arr)   # zero-copy view (shares CPU buffer)
t_copy = torch.tensor(np_arr)         # deep copy (independent buffer)

np_arr[0] = 99.0
print("shared:", t_shared)            # mutated!
print("copy:  ", t_copy)              # untouched
# Output:
# shared: tensor([99.,  2.,  3.])
# copy:   tensor([1., 2., 3.])

t_shared[1] = -5.0
print("numpy: ", np_arr)              # reverse mutation also visible!
# Output:
# numpy:  [99. -5.  3.]
```

> **Note:** `torch.from_numpy(np_arr)` preserves NumPy's dtype (`float64` by default in NumPy!). Always cast to `np.float32` on the NumPy side (or `.float()` in PyTorch, which **breaks** shared memory by allocating a new fp32 tensor).

### 3. `.detach().cpu().numpy()` and `.item()`

```python
import torch

logits = torch.tensor([0.2, 1.5, -0.4], requires_grad=True)  # [3]
loss = logits.sum()                                           # [] scalar

print(type(loss.item()), round(loss.item(), 4))
# Output: <class 'float'> 1.3

# Safe conversion back to NumPy (works on CPU/GPU and with autograd)
arr = logits.detach().cpu().numpy()  # (3,) float32
print(type(arr), arr.dtype, arr)
# Output: <class 'numpy.ndarray'> float32 [ 0.2  1.5 -0.4]
```

### 4. `torch.as_tensor()` vs `torch.from_numpy()` vs `torch.tensor()`

```python
import numpy as np
import torch

x_np = np.arange(4, dtype=np.int64)  # (4,)
t1 = torch.as_tensor(x_np)           # shares memory (already int64 ndarray)
t2 = torch.as_tensor(x_np, dtype=torch.float32)  # copies (dtype mismatch)

x_np[0] = 77
print("t1 (shared):", t1)
print("t2 (copied):", t2)
# Output:
# t1 (shared): tensor([77,  1,  2,  3])
# t2 (copied): tensor([0., 1., 2., 3.])
```

---

## Practical Real-World Examples

### 1. Pandas → NumPy → PyTorch tabular pipeline

```python
import numpy as np
import pandas as pd
import torch

df = pd.DataFrame({
    "age": [25.0, 32.0, 41.0, 29.0],
    "income": [50000.0, 82000.0, 120000.0, 64000.0],
    "label": [0, 1, 1, 0],
})

feature_cols = ["age", "income"]

# Explicit float32 cast avoids silent float64 slowdowns & dtype mismatch with nn.Linear
X_np = df[feature_cols].to_numpy(dtype=np.float32, copy=True)  # (N, F) = (4, 2)
y_cls_np = df["label"].to_numpy(dtype=np.int64, copy=True)     # (N,)   = (4,) for CrossEntropyLoss
y_bin_np = df["label"].to_numpy(dtype=np.float32, copy=True).reshape(-1, 1)  # (N, 1) for BCEWithLogitsLoss

X = torch.from_numpy(X_np)          # [4, 2] torch.float32 (zero-copy)
y_cls = torch.from_numpy(y_cls_np)  # [4]    torch.int64
y_bin = torch.from_numpy(y_bin_np)  # [4, 1] torch.float32

print(X.shape, X.dtype, "|", y_cls.shape, y_cls.dtype, "|", y_bin.shape, y_bin.dtype)
# Output: torch.Size([4, 2]) torch.float32 | torch.Size([4]) torch.int64 | torch.Size([4, 1]) torch.float32
```

### 2. Preparing an OpenCV/NumPy image (`[H, W, C]` uint8 → `[B, C, H, W]` float32)

```python
import numpy as np
import torch

# Simulated HWC uint8 image (e.g., from cv2.imread after BGR->RGB)
img_hwc = np.zeros((224, 224, 3), dtype=np.uint8)  # (H, W, C)

# HWC -> CHW, uint8 [0, 255] -> float32 [0, 1], add batch dim B=1
img_t = (
    torch.from_numpy(img_hwc)     # [H, W, C] uint8 (zero-copy)
    .permute(2, 0, 1)             # [C, H, W] uint8 (view)
    .float()                      # [C, H, W] float32 (allocates copy)
    .div_(255.0)                  # [C, H, W] float32 in [0.0, 1.0]
    .unsqueeze(0)                 # [1, C, H, W] float32
)
print(img_t.shape, img_t.dtype, img_t.min().item(), img_t.max().item())
# Output: torch.Size([1, 3, 224, 224]) torch.float32 0.0 0.0
```

### 3. Safe NumPy metrics extraction during validation

```python
import numpy as np
import torch

# Simulated model logits [B, num_classes]
logits = torch.tensor([[2.1, -0.5, 0.3], [-1.0, 0.2, 3.4]], requires_grad=True)  # [2, 3]
preds = logits.argmax(dim=1)  # [2] int64

# Always detach + move to cpu before converting to numpy (works with sklearn metrics)
probs_np = torch.softmax(logits, dim=1).detach().cpu().numpy()  # (2, 3) float32
preds_np = preds.detach().cpu().numpy()                         # (2,) int64
print(preds_np, np.round(probs_np.sum(axis=1), 4))
# Output: [0 2] [1. 1.]
```

---

## Common Mistakes & Solutions

| Mistake | ❌ Wrong | ✅ Right |
|---|---|---|
| Passing NumPy `float64` straight to `nn.Linear` | `X = torch.from_numpy(df.to_numpy())` → `RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float` | `X = torch.from_numpy(df.to_numpy(dtype=np.float32))` |
| Assuming `from_numpy()` copies | `t = torch.from_numpy(arr); arr[:] = 0` (silently wipes `t`) | `t = torch.tensor(arr)` or `t = torch.from_numpy(arr.copy())` |
| Calling `.numpy()` on grad/CUDA tensor | `logits.numpy()` → `RuntimeError: Can't call numpy() on Tensor that requires grad` (or CUDA device) | `logits.detach().cpu().numpy()` |
| Using `torch.tensor(existing_tensor)` to cast/move | `y = torch.tensor(x, dtype=torch.float32)` (triggers `UserWarning`, copies & breaks autograd) | `y = x.to(dtype=torch.float32)` |
| Forgetting `uint8` / float scaling on images | `img.float()` leaves pixel values in `[0, 255]` | `img.float().div_(255.0)` (or `torchvision.transforms.v2.ToDtype(torch.float32, scale=True)`) |
| Wrong dtype for `CrossEntropyLoss` targets | `y = torch.tensor([0, 1], dtype=torch.float32)` → `RuntimeError: expected scalar type Long` | `y = torch.tensor([0, 1], dtype=torch.long)` (i.e., `torch.int64`) |
| `torch.empty()` assuming zeros | `acc = torch.empty(10)` (contains uninitialized garbage memory!) | `acc = torch.zeros(10)` |
| Negative-stride NumPy arrays (`arr[::-1]`) | `torch.from_numpy(arr[:, :, ::-1])` (BGR→RGB slice!) → `ValueError: At least one stride in the given numpy array is negative` | `torch.from_numpy(arr[:, :, ::-1].copy())` |
| Calling `.item()` on multi-element tensor | `logits.item()` → `RuntimeError: a Tensor with 3 elements cannot be converted to Scalar` | Use `.tolist()` or index first (`logits[0].item()`) |

---

## When to Use Each Method

| Need | Best Choice | Why |
|---|---|---|
| Fast zero-copy CPU bridge from NumPy | `torch.from_numpy(arr)` | Shares memory; zero allocation overhead |
| Independent tensor from Python list or NumPy | `torch.tensor(data, dtype=...)` | Explicit copy; no accidental aliasing |
| Accept list, ndarray, or tensor uniformly | `torch.as_tensor(data)` | Zero-copy when possible; handles all input types |
| Allocate buffer on same device/dtype as `x` | `torch.zeros_like(x)` / `x.new_zeros(shape)` | Device-agnostic; avoids hardcoded `"cuda"` |
| Lower memory / faster matmul on Ampere+ GPUs | `dtype=torch.bfloat16` | Same exponent range as fp32, half the VRAM |
| Class indices or `nn.Embedding` tokens | `dtype=torch.long` (`int64`) | Required by PyTorch indexing & loss kernels |
| Read-only NumPy export for sklearn/matplotlib | `x.detach().cpu().numpy()` | Safe regardless of `requires_grad` or device |
| Python scalar for logging loss | `loss.item()` | Detaches scalar value without holding graph alive |

---

## Practice Exercises

1. **(Easy)** Create a `[3, 4]` `float32` tensor filled with `7.5`, then create a `bool` tensor of the same shape filled with `False` using a `*_like` function. Print both shapes, dtypes, and strides.
   <details><summary>Solution</summary>

   ```python
   import torch

   a = torch.full((3, 4), 7.5, dtype=torch.float32)  # [3, 4]
   b = torch.zeros_like(a, dtype=torch.bool)         # [3, 4]
   print(a.shape, a.dtype, a.stride())  # torch.Size([3, 4]) torch.float32 (4, 1)
   print(b.shape, b.dtype, b.stride())  # torch.Size([3, 4]) torch.bool (4, 1)
   ```
   </details>

2. **(Easy)** Given `x = torch.arange(12, dtype=torch.float32)`, convert it to a NumPy array, mutate element index `3` in NumPy to `-99.0`, and verify whether `x` changed. Then repeat with `x.clone()`.
   <details><summary>Solution</summary>

   ```python
   import torch

   x = torch.arange(12, dtype=torch.float32)  # [12]
   arr = x.numpy()
   arr[3] = -99.0
   print("x mutated:", x[3].item())  # -99.0

   x2 = x.clone()
   arr2 = x2.numpy()
   arr2[3] = 500.0
   print("x untouched after clone:", x[3].item())  # -99.0
   ```
   </details>

3. **(Medium)** A BGR OpenCV image is a NumPy array of shape `(128, 256, 3)` and dtype `uint8`. Convert it safely to a normalized RGB `float32` PyTorch tensor of shape `[1, 3, 128, 256]` in `[0.0, 1.0]` without hitting the negative-stride error.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import torch

   bgr = np.random.randint(0, 256, size=(128, 256, 3), dtype=np.uint8)
   rgb = np.ascontiguousarray(bgr[:, :, ::-1])  # fix negative stride from ::-1
   tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
   print(tensor.shape, tensor.dtype)  # torch.Size([1, 3, 128, 256]) torch.float32
   ```
   </details>

4. **(Medium)** Convert a Pandas DataFrame with numeric feature columns `["f1", "f2", "f3"]` and a string class column `["cat", "dog", "bird"]` into `X` (`[N, 3] float32`) and `y` (`[N] int64`) tensors suitable for `nn.CrossEntropyLoss`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import pandas as pd
   import torch

   df = pd.DataFrame({
       "f1": [1.0, 2.0, 3.0],
       "f2": [4.0, 5.0, 6.0],
       "f3": [0.1, 0.2, 0.3],
       "target": ["cat", "dog", "bird"],
   })
   X = torch.from_numpy(df[["f1", "f2", "f3"]].to_numpy(dtype=np.float32, copy=True))  # [3, 3]
   codes = pd.Categorical(df["target"]).codes.astype(np.int64)                        # (3,)
   y = torch.from_numpy(codes)                                                        # [3] int64
   print(X.shape, X.dtype, y, y.dtype)
   ```
   </details>

5. **(Advanced)** Write a function `to_numpy_safe(x)` that handles any tensor (CPU/GPU, `requires_grad=True/False`, `bfloat16`) and returns a NumPy `float32` array if `x` is floating-point, or preserves its integer/bool dtype otherwise. *(Hint: NumPy does not natively support `bfloat16`!)*
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import torch

   def to_numpy_safe(x: torch.Tensor) -> np.ndarray:
       if x.dtype == torch.bfloat16:
           x = x.float()  # NumPy lacks bfloat16 dtype
       elif x.is_floating_point() and x.dtype != torch.float32:
           x = x.float()
       return x.detach().cpu().numpy()

   t_bf16 = torch.randn(2, 3, dtype=torch.bfloat16, requires_grad=True)
   arr = to_numpy_safe(t_bf16)
   print(arr.shape, arr.dtype)  # (2, 3) float32
   ```
   </details>

6. **(Advanced)** Demonstrate why calling `torch.from_numpy(arr).float()` breaks shared memory, whereas `torch.from_numpy(arr.astype(np.float32, copy=False))` keeps shared memory only if `arr` was already `float32`. Verify using `data_ptr()` and `arr.__array_interface__["data"][0]`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   import torch

   arr64 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
   t_cast = torch.from_numpy(arr64).float()
   print("float64 cast shares ptr:", arr64.__array_interface__["data"][0] == t_cast.data_ptr())  # False

   arr32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
   t_same = torch.from_numpy(arr32.astype(np.float32, copy=False))
   print("float32 astype shares ptr:", arr32.__array_interface__["data"][0] == t_same.data_ptr())  # True
   ```
   </details>

---

## Quick Revision Summary

- `torch.from_numpy(arr)` = **zero-copy shared memory** on CPU (fast, beware mutual mutation & negative strides). `torch.tensor(data)` = **always copies**.
- Default NumPy floats are `float64`; default PyTorch model weights are `float32`. Cast explicitly (`np.float32` / `.float()`).
- Use `long` (`int64`) for class targets & token IDs; `float32` for features & `BCEWithLogitsLoss` targets; `bfloat16` for modern GPU AMP.
- Always export tensors via `x.detach().cpu().numpy()` (and cast `bfloat16` to `float32` first).
- Use `loss.item()` for scalar logging so you don't accidentally keep computation graphs alive in a Python list.

## Related Notes

- Next: [Tensor Operations](./tensor_operations.md)
- Next: [Autograd and Gradients](./autograd_and_gradients.md)
- Next: [GPU and CUDA](./gpu_and_cuda.md)
- Cross-ref: [NumPy Array Creation](../02_NumPy/array_creation.md) · [Pandas Series and DataFrames](../03_Pandas/series_and_dataframes.md) · [Data Preprocessing](../04_Machine_Learning/data_preprocessing.md)
