# Autograd and Gradients

> **Version note:** Written for **PyTorch 2.x (2.6+)**. `optimizer.zero_grad(set_to_none=True)` has been the default since PyTorch 2.0, and `torch.inference_mode()` is the recommended context manager for evaluation/inference.

PyTorch uses a **dynamic (define-by-run) computation graph**: every differentiable op on a tensor with `requires_grad=True` records a `grad_fn` node during the forward pass. Calling `.backward()` walks that graph in reverse-mode automatic differentiation, accumulates gradients into `.grad` on leaf tensors, and **immediately frees the graph** unless `retain_graph=True`.

---

## Important Syntax

| Task | Syntax | Behavior |
|---|---|---|
| Track leaf tensor | `x = torch.randn(3, requires_grad=True)` | Leaf tensor; `.grad` populated on backward |
| Enable on existing leaf | `x.requires_grad_(True)` | In-place flag flip on leaf tensor |
| Reverse-mode backprop | `loss.backward()` | Scalar output; accumulates into `leaf.grad` |
| Non-scalar backprop (JVP/VJP) | `y.backward(gradient=v)` | Computes $v^T J$; `v` must match `y.shape` |
| Clear gradients (preferred) | `opt.zero_grad(set_to_none=True)` | Sets `.grad = None` (avoids memset, faster) |
| Disable grad tracking | `with torch.no_grad():` | Skips building graph; allows normal tensor reuse |
| Fastest eval mode | `with torch.inference_mode():` | Disables autograd + version counter tracking |
| Cut from graph (view) | `z = y.detach()` | Shares storage; `requires_grad=False` |
| Keep intermediate `.grad` | `h.retain_grad()` | Non-leaf tensors discard `.grad` otherwise |
| Functional gradient | `grads = torch.autograd.grad(y, x, ...)` | Returns tuple of grads; does **not** touch `.grad` |
| Clip grad L2 norm | `torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)` | Scales all grads together; returns pre-clip norm |
| Clip grad by value | `torch.nn.utils.clip_grad_value_(params, clip_value=0.5)` | Element-wise clamp of `.grad` |

---

## Commonly Used Methods & Functions

| Method / Attribute | Purpose | Notes |
|---|---|---|
| `t.requires_grad` | Whether ops on `t` are recorded | `bool` |
| `t.is_leaf` | True if created by user or `requires_grad=False` | Only leaf tensors keep `.grad` by default |
| `t.grad_fn` | Backward function that created `t` | `None` for leaf tensors and under `no_grad` |
| `t.grad` | Accumulated gradient tensor | `None` until first `.backward()` (or after `set_to_none=True`) |
| `t.register_hook(fn)` | Inspect/modify gradient flowing through `t` | `fn(grad) -> new_grad \| None` |
| `torch.is_grad_enabled()` | Query current autograd state | `bool` |
| `torch.set_grad_enabled(flag)` | Conditional grad toggle | Useful inside unified train/val helpers |
| `torch.autograd.gradcheck(fn, inputs)` | Finite-difference sanity check | Run in `float64` on custom autograd ops |
| `torch.autograd.Function` | Define custom forward + backward op | Subclass with `@staticmethod forward/backward` |
| `torch.autograd.detect_anomaly()` | Pinpoint NaN/Inf backward op | Slow — debugging only! |

---

## Syntax Examples with Expected Outputs

### 1. Computation graph, leaf vs non-leaf, and `.grad` accumulation

```python
import torch

x = torch.tensor([2.0, 3.0], requires_grad=True)  # [2] leaf
w = torch.tensor([4.0, -1.0], requires_grad=True) # [2] leaf
y = x * w                                         # [2] non-leaf
z = y.sum()                                       # []  scalar

print("is_leaf:", x.is_leaf, y.is_leaf, z.grad_fn is not None)
# Output: is_leaf: True False True

z.backward()
print("x.grad:", x.grad, "| w.grad:", w.grad, "| y.grad:", y.grad)
# Output: x.grad: tensor([ 4., -1.]) | w.grad: tensor([2., 3.]) | y.grad: None

# Second backward WITHOUT zeroing ACCUMULATES gradients!
z2 = (x * w).sum()
z2.backward()
print("accumulated x.grad:", x.grad)
# Output: accumulated x.grad: tensor([ 8., -2.])

# Proper reset
x.grad = None  # equivalent to zero_grad(set_to_none=True)
```

### 2. `retain_grad()` for inspecting intermediate gradients

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
h = x ** 2       # non-leaf: 9.0
h.retain_grad()  # keep dh/dh -> dz/dh in h.grad
z = 5.0 * h      # 45.0
z.backward()

print("dh (dz/dh):", h.grad.item(), "| dx (dz/dx):", x.grad.item())
# Output: dh (dz/dh): 5.0 | dx (dz/dx): 30.0
```

### 3. `torch.no_grad()` vs `torch.inference_mode()` vs `.detach()`

```python
import torch

w = torch.tensor([1.0, 2.0], requires_grad=True)  # [2]

with torch.no_grad():
    out_ng = w * 3.0
    print("no_grad:", out_ng.requires_grad, out_ng.is_inference())

with torch.inference_mode():
    out_im = w * 3.0
    print("inference_mode:", out_im.requires_grad, out_im.is_inference())

out_det = (w * 3.0).detach()
print("detach:", out_det.requires_grad, out_det.is_inference())
# Output:
# no_grad: False False
# inference_mode: False True
# detach: False False
```

### 4. `torch.autograd.grad` and higher-order derivatives (`create_graph=True`)

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = x ** 4  # y = 16, dy/dx = 4x^3 = 32, d2y/dx2 = 12x^2 = 48

(dy_dx,) = torch.autograd.grad(y, x, create_graph=True)
(d2y_dx2,) = torch.autograd.grad(dy_dx, x)

print("dy/dx:", dy_dx.item(), "| d2y/dx2:", d2y_dx2.item(), "| x.grad:", x.grad)
# Output: dy/dx: 32.0 | d2y/dx2: 48.0 | x.grad: None
```

### 5. Vector-Jacobian Product (non-scalar `.backward(v)`)

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)  # [3]
y = x ** 2                                             # [3] = [1, 4, 9]
v = torch.tensor([1.0, 0.5, 2.0])                      # [3] upstream weights
y.backward(gradient=v)
# dy_i/dx_i = 2*x_i -> [2, 4, 6]; multiplied by v -> [2, 2, 12]
print(x.grad)
# Output: tensor([ 2.,  2., 12.])
```

### 6. Gradient clipping (`clip_grad_norm_`)

```python
import torch
import torch.nn as nn

layer = nn.Linear(4, 2)
x = torch.randn(8, 4)  # [8, 4]
loss = (layer(x) ** 2).sum() * 100.0
loss.backward()

total_norm_before = torch.nn.utils.clip_grad_norm_(layer.parameters(), max_norm=1.0)
total_norm_after = torch.nn.utils.clip_grad_norm_(layer.parameters(), max_norm=float("inf"))
print(f"before={total_norm_before.item():.2f}, after={total_norm_after.item():.2f}")
# Output (example): before=123.45, after=1.00
```

---

## Practical Real-World Examples

### 1. Freezing a backbone vs detaching an adversarial / EMA target

```python
import torch
import torch.nn as nn

backbone = nn.Sequential(nn.Linear(16, 32), nn.ReLU())
head = nn.Linear(32, 10)

# Option A: Freeze backbone params permanently (optimizer skips them, no .grad allocated)
for p in backbone.parameters():
    p.requires_grad = False

x = torch.randn(4, 16)          # [4, 16]
with torch.no_grad():
    feats = backbone(x)         # [4, 32] (also skips saving activations for backward!)
logits = head(feats)            # [4, 10] (only head tracks grad)
loss = logits.pow(2).mean()
loss.backward()

print("backbone grad:", backbone[0].weight.grad)
print("head grad shape:", head.weight.grad.shape)
# Output:
# backbone grad: None
# head grad shape: torch.Size([10, 32])
```

### 2. WGAN-GP style gradient penalty using `torch.autograd.grad`

```python
import torch
import torch.nn as nn

def gradient_penalty(critic: nn.Module, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    B = real.size(0)
    alpha = torch.rand(B, 1, device=real.device)               # [B, 1]
    interp = (alpha * real + (1.0 - alpha) * fake).detach().requires_grad_(True)  # [B, D]
    scores = critic(interp)                                    # [B, 1]

    grads = torch.autograd.grad(
        outputs=scores,
        inputs=interp,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,   # needed so critic.backward() differentiates through penalty
        retain_graph=True,
    )[0]  # [B, D]
    grad_norm = torch.linalg.norm(grads.reshape(B, -1), dim=1)  # [B]
    return ((grad_norm - 1.0) ** 2).mean()

critic = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
gp = gradient_penalty(critic, torch.randn(4, 8), torch.randn(4, 8))
print(gp.shape, gp.requires_grad)
# Output: torch.Size([]) True
```

### 3. NaN/Inf gradient check with `clip_grad_norm_` return value

```python
import torch
import torch.nn as nn

model = nn.Linear(4, 2)
x = torch.randn(8, 4)
loss = model(x).pow(2).mean()
loss.backward()

grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
if not torch.isfinite(grad_norm):
    print("Skipping step due to non-finite gradient norm!")
    model.zero_grad(set_to_none=True)
else:
    print(f"Finite grad_norm={grad_norm.item():.4f} (clipped <= 1.0)")
```

---

## Common Mistakes & Solutions

| Error / Bug | ❌ Wrong | ✅ Right |
|---|---|---|
| **Graph freed twice** | `loss.backward(); loss.backward()` → `RuntimeError: Trying to backward through the graph a second time` | Recompute forward pass, or pass `retain_graph=True` on the first call (rarely needed) |
| **Leaf variable in-place op** | `w = torch.randn(3, requires_grad=True); w += 1` → `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation` | Use `w = w + 1`, or wrap manual parameter updates in `with torch.no_grad(): w -= lr * w.grad` |
| **In-place op breaks saved tensor** | `h = x.relu(); h[0] = 0; h.sum().backward()` → `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation` | Use out-of-place `h = h.masked_fill(mask, 0)` or clone |
| **Storing `loss` tensor in a list** | `losses.append(loss)` (holds entire graph in VRAM → OOM!) | `losses.append(loss.item())` (or `loss.detach()`) |
| **Using `inference_mode` tensors in autograd** | Create `x` inside `inference_mode()`, then pass to a trainable layer requiring saved version counter → `RuntimeError: Inference tensors cannot be saved for backward` | Use `torch.no_grad()` or `.clone()` outside `inference_mode()` |
| **Forgetting to zero gradients** | Training loop omits `optimizer.zero_grad()` → grads sum across every epoch | `optimizer.zero_grad(set_to_none=True)` before each update step |
| **Assuming `torch.autograd.grad` writes `.grad`** | Checking `x.grad` after `torch.autograd.grad(y, x)` (it stays `None`) | Capture the returned tuple `(gx,) = torch.autograd.grad(y, x)` |
| **Calling `backward()` on non-scalar** | `logits.backward()` → `RuntimeError: grad can be implicitly created only for scalar outputs` | Reduce to scalar (`loss = ...mean()`) or pass `gradient=torch.ones_like(logits)` |

---

## When to Use Each Method

| Scenario | Best Choice | Reason |
|---|---|---|
| Standard training step | `loss.backward()` + `optimizer.zero_grad(set_to_none=True)` | Lowest boilerplate; populates `.grad` for optimizer |
| Validation / test / inference | `with torch.inference_mode():` | Fastest; skips autograd & version-counter overhead |
| Custom manual weight update (SGD/EMA) | `with torch.no_grad():` | Permits in-place param mutation without inference-tensor restrictions |
| Stop gradient from flowing into target branch | `target.detach()` | Cuts graph on one tensor without disabling global autograd |
| Gradient penalty / MAML / input sensitivity | `torch.autograd.grad(..., create_graph=True)` | Returns clean grad tensor without polluting `.grad` |
| Exploding gradients (RNNs, Transformers) | `clip_grad_norm_(params, max_norm=1.0)` | Preserves gradient direction while capping total norm |
| Debugging NaN gradients | `torch.autograd.detect_anomaly()` | Prints exact forward line that produced bad backward op |

---

## Practice Exercises

1. **(Easy)** Compute $\frac{df}{dx}$ at $x = 3$ for $f(x) = 2x^3 - 5x + 1$ using `.backward()` and verify it equals $49$.
   <details><summary>Solution</summary>

   ```python
   import torch

   x = torch.tensor(3.0, requires_grad=True)
   f = 2 * x**3 - 5 * x + 1
   f.backward()
   print(x.grad.item())  # 6*9 - 5 = 49.0
   ```
   </details>

2. **(Easy)** Show that running `.backward()` twice on two separate forward passes doubles `x.grad` unless `x.grad = None` is set in between.
   <details><summary>Solution</summary>

   ```python
   import torch

   x = torch.tensor(2.0, requires_grad=True)
   (x ** 2).backward()
   print("after 1st:", x.grad.item())  # 4.0
   (x ** 2).backward()
   print("accumulated:", x.grad.item())  # 8.0
   x.grad = None
   (x ** 2).backward()
   print("after reset:", x.grad.item())  # 4.0
   ```
   </details>

3. **(Medium)** Perform 10 steps of manual gradient descent (no `torch.optim`) to minimize $L(w) = (w - 4.0)^2$ starting from $w = 0.0$ with learning rate `0.1`. Remember to wrap the update in `torch.no_grad()` and clear `w.grad`.
   <details><summary>Solution</summary>

   ```python
   import torch

   w = torch.tensor(0.0, requires_grad=True)
   lr = 0.1
   for _ in range(10):
       loss = (w - 4.0) ** 2
       loss.backward()
       with torch.no_grad():
           w -= lr * w.grad
       w.grad = None
   print(f"w={w.item():.4f}, loss={((w - 4.0) ** 2).item():.6f}")
   ```
   </details>

4. **(Medium)** Compute the gradient of $y = \sin(x) \cdot x^2$ up to the **second derivative** $\frac{d^2y}{dx^2}$ at $x = 1.0$ using `torch.autograd.grad`.
   <details><summary>Solution</summary>

   ```python
   import torch

   x = torch.tensor(1.0, requires_grad=True)
   y = torch.sin(x) * (x ** 2)
   (dy,) = torch.autograd.grad(y, x, create_graph=True)
   (d2y,) = torch.autograd.grad(dy, x)
   print(f"dy={dy.item():.4f}, d2y={d2y.item():.4f}")
   ```
   </details>

5. **(Advanced)** Given a tiny 2-layer MLP, register a backward hook on the hidden activation `h` that prints its gradient L2 norm, and clip all model gradients to `max_norm=0.5`.
   <details><summary>Solution</summary>

   ```python
   import torch
   import torch.nn as nn

   l1, l2 = nn.Linear(4, 8), nn.Linear(8, 1)
   x = torch.randn(5, 4)
   h = torch.relu(l1(x))
   h.register_hook(lambda g: print(f"hidden grad norm: {torch.linalg.norm(g).item():.4f}"))
   loss = l2(h).pow(2).mean()
   loss.backward()
   pre = torch.nn.utils.clip_grad_norm_(list(l1.parameters()) + list(l2.parameters()), max_norm=0.5)
   print(f"pre-clip total norm: {pre.item():.4f}")
   ```
   </details>

6. **(Advanced)** Compute the full $2 \times 3$ Jacobian matrix of $f(x) = [x_0 x_1,\; x_1^2 + x_2]$ at $x = [1, 2, 3]$ using `torch.autograd.functional.jacobian` (or looped `torch.autograd.grad`).
   <details><summary>Solution</summary>

   ```python
   import torch

   def f(x: torch.Tensor) -> torch.Tensor:
       return torch.stack([x[0] * x[1], x[1] ** 2 + x[2]])

   x = torch.tensor([1.0, 2.0, 3.0])
   J = torch.autograd.functional.jacobian(f, x)  # [2, 3]
   print(J)
   # tensor([[2., 1., 0.],
   #         [0., 4., 1.]])
   ```
   </details>

---

## Quick Revision Summary

- Gradients **accumulate** into `.grad` on leaf tensors; always call `optimizer.zero_grad(set_to_none=True)` before backward (unless doing gradient accumulation).
- The computation graph is **freed** after `.backward()`. Never store `loss` itself in logs — use `loss.item()`.
- Non-leaf `.grad` is discarded unless `retain_grad()` is called.
- Use `torch.inference_mode()` for eval/inference, `torch.no_grad()` for manual param updates, and `.detach()` to cut one branch.
- Use `torch.autograd.grad(..., create_graph=True)` for higher-order derivatives & gradient penalties.
- Never do in-place ops on leaf `requires_grad=True` tensors or tensors needed by saved backward ops.

## Related Notes

- Prev: [Tensor Operations](./tensor_operations.md)
- Next: [Neural Networks](./neural_networks.md)
- Next: [Training Loops](./training_loops.md)
- Cross-ref: [GPU and CUDA](./gpu_and_cuda.md)
