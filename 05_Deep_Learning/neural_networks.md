# Neural Networks (`torch.nn`)

> **Version note:** Written for **PyTorch 2.x (2.6+)**. Always pass `batch_first=True` to `nn.MultiheadAttention`, `nn.TransformerEncoderLayer`, and RNN layers so tensor layouts stay consistent (`[B, T, D]`).

Every neural network in PyTorch subclasses `nn.Module`. Submodules and `nn.Parameter` attributes assigned inside `__init__` are automatically tracked for parameter listing, `.to(device)`, `.train()`/`.eval()`, and `state_dict()` serialization.

---

## Important Syntax

| Layer / Container | Syntax | Input Shape → Output Shape |
|---|---|---|
| Linear (FC) | `nn.Linear(in_f, out_f, bias=True)` | `[..., in_f]` → `[..., out_f]` |
| 2D Convolution | `nn.Conv2d(C_in, C_out, k, stride=1, padding=0)` | `[B, C_in, H, W]` → `[B, C_out, H', W']` |
| BatchNorm 1D / 2D | `nn.BatchNorm1d(C)` / `nn.BatchNorm2d(C)` | `[B, C]` or `[B, C, L]` / `[B, C, H, W]` |
| LayerNorm | `nn.LayerNorm(D)` | `[..., D]` → `[..., D]` |
| Dropout | `nn.Dropout(p=0.1)` | Same shape (active only in `model.train()`) |
| Embedding lookup | `nn.Embedding(vocab_size, D, padding_idx=0)` | `[B, T]` (`long`) → `[B, T, D]` |
| Multi-head Attention | `nn.MultiheadAttention(D, n_heads, batch_first=True)` | `q,k,v: [B, T, D]` → `(out [B, T, D], attn)` |
| Transformer Block | `nn.TransformerEncoderLayer(D, n_heads, dim_ff, batch_first=True, norm_first=True)` | `[B, T, D]` → `[B, T, D]` |
| Adaptive Pool | `nn.AdaptiveAvgPool2d((1, 1))` | `[B, C, H, W]` → `[B, C, 1, 1]` |
| Sequential pipe | `nn.Sequential(l1, l2, ...)` | Single-input chained forward |
| Dynamic list of layers | `nn.ModuleList([layer for _ in range(N)])` | Indexed/iterated in `forward()`; registers params |
| Named dict of layers | `nn.ModuleDict({"head": ..., "aux": ...})` | Keyed lookup in `forward()`; registers params |
| Non-param buffer | `self.register_buffer("mask", tensor)` | Moves with `.to(device)`, saved in `state_dict` |

---

## Commonly Used Methods & Functions

| Item | Purpose | Notes |
|---|---|---|
| `nn.ReLU()`, `nn.GELU()`, `nn.SiLU()`, `nn.LeakyReLU(0.1)` | Nonlinearities | `GELU`/`SiLU` standard in Transformers & modern CNNs |
| `nn.CrossEntropyLoss(label_smoothing=0.0, ignore_index=-100)` | Multi-class loss | Expects **raw logits** `[B, C]` + `long` target `[B]` |
| `nn.BCEWithLogitsLoss(pos_weight=...)` | Binary / multi-label loss | Expects **raw logits** `[B, 1]` or `[B, C]` + **float** targets |
| `nn.MSELoss()` / `nn.HuberLoss(delta=1.0)` | Regression losses | `HuberLoss` is robust to outliers |
| `model.parameters()` / `model.named_parameters()` | Iterator over trainable/frozen params | Pass to optimizer or freeze loop |
| `model.modules()` / `model.named_modules()` | Recursive module walk | Used for weight init (`apply`) or layer inspection |
| `model.apply(init_fn)` | Apply function recursively to all submodules | Classic Kaiming/Xavier init pattern |
| `nn.init.kaiming_normal_` / `nn.init.xavier_uniform_` | Weight initialization | Use inside `torch.no_grad()` / `__init__` |
| `torch.nn.functional as F` | Stateless ops (`F.relu`, `F.scaled_dot_product_attention`, `F.softmax`) | Prefer `F.*` when there are no learnable params |

### Logits vs Probabilities Rule

| Task | Final Layer Activation | Loss Function | Target Shape & Dtype |
|---|---|---|---|
| Multi-class (mutually exclusive) | **None** (raw logits `[B, C]`) | `nn.CrossEntropyLoss()` | `[B]` `torch.long` (class IDs `0..C-1`) |
| Binary classification | **None** (raw logits `[B, 1]` or `[B]`) | `nn.BCEWithLogitsLoss()` | Same shape as logits, `torch.float32` (`0.0`/`1.0`) |
| Multi-label classification | **None** (raw logits `[B, C]`) | `nn.BCEWithLogitsLoss()` | `[B, C]` `torch.float32` (`0.0`/`1.0`) |
| Regression | **None** (linear `[B, 1]` or `[B]`) | `nn.MSELoss()` / `nn.HuberLoss()` | Same shape as output, `torch.float32` |

> **Why never put `Softmax` / `Sigmoid` before `CrossEntropyLoss` / `BCEWithLogitsLoss`?** Both loss functions fuse `log-softmax` / `log-sigmoid` internally via the log-sum-exp trick for numerical stability. Applying them beforehand applies them **twice** and silently ruins gradients. Only apply `torch.softmax(logits, dim=-1)` / `torch.sigmoid(logits)` at **inference** when you need probabilities.

---

## Syntax Examples with Expected Outputs

### 1. Subclassing `nn.Module` (modern CNN classifier)

```python
import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),  # bias redundant before BN
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # [B, c_out, H, W]

class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),      # [B, 32, H, W]
            nn.MaxPool2d(2),       # [B, 32, H/2, W/2]
            ConvBlock(32, 64),     # [B, 64, H/2, W/2]
            nn.AdaptiveAvgPool2d((1, 1)),  # [B, 64, 1, 1] — resolution-agnostic!
        )
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),   # [B, 64]
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),  # [B, num_classes] raw logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

model = SmallCNN(num_classes=10)
x = torch.randn(4, 3, 64, 64)  # [B=4, C=3, H=64, W=64]
logits = model(x)              # [4, 10]
print(logits.shape)
# Output: torch.Size([4, 10])
```

### 2. `nn.Embedding` + `nn.MultiheadAttention` + `nn.TransformerEncoderLayer`

```python
import torch
import torch.nn as nn

B, T, V, D, H = 2, 8, 1000, 64, 4
emb = nn.Embedding(V, D, padding_idx=0)
tokens = torch.tensor([
    [5, 12, 7, 3, 0, 0, 0, 0],
    [9, 4, 21, 8, 2, 6, 0, 0],
])  # [B=2, T=8] int64

pad_mask = tokens == 0            # [B=2, T=8] bool (True = IGNORE in PyTorch MHA!)
h = emb(tokens)                   # [2, 8, 64]

block = nn.TransformerEncoderLayer(
    d_model=D, nhead=H, dim_feedforward=4 * D,
    dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
)
out = block(h, src_key_padding_mask=pad_mask)  # [2, 8, 64]

mha = nn.MultiheadAttention(embed_dim=D, num_heads=H, batch_first=True)
attn_out, attn_weights = mha(h, h, h, key_padding_mask=pad_mask, need_weights=True)
print(out.shape, attn_out.shape, attn_weights.shape)
# Output: torch.Size([2, 8, 64]) torch.Size([2, 8, 64]) torch.Size([2, 8, 8])
```

### 3. `nn.Sequential` vs `nn.ModuleList` vs `nn.ModuleDict`

```python
import torch
import torch.nn as nn

class MultiTaskMLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, n_layers: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU())
        self.blocks = nn.ModuleList([nn.Linear(d_hidden, d_hidden) for _ in range(n_layers)])
        self.heads = nn.ModuleDict({
            "cls": nn.Linear(d_hidden, 5),
            "reg": nn.Linear(d_hidden, 1),
        })

    def forward(self, x: torch.Tensor, task: str = "cls") -> torch.Tensor:
        h = self.stem(x)              # [B, d_hidden]
        for blk in self.blocks:
            h = h + torch.relu(blk(h))  # residual connection impossible in nn.Sequential!
        return self.heads[task](h)

net = MultiTaskMLP(16, 32, n_layers=3)
x = torch.randn(4, 16)
print(net(x, "cls").shape, net(x, "reg").shape)
# Output: torch.Size([4, 5]) torch.Size([4, 1])
```

### 4. Loss functions (exact usage & shapes)

```python
import torch
import torch.nn as nn

logits_mc = torch.randn(4, 5)                        # [B=4, C=5] raw logits
y_mc = torch.tensor([0, 3, 2, 4], dtype=torch.long)  # [B=4]
ce = nn.CrossEntropyLoss(label_smoothing=0.1)(logits_mc, y_mc)

logits_bin = torch.randn(4, 1)                       # [B=4, 1] raw logits
y_bin = torch.tensor([[1.], [0.], [1.], [0.]])       # [B=4, 1] float32
bce = nn.BCEWithLogitsLoss()(logits_bin, y_bin)

pred_reg = torch.randn(4, 1)
y_reg = torch.randn(4, 1)
huber = nn.HuberLoss(delta=1.0)(pred_reg, y_reg)

print(ce.shape, bce.shape, huber.shape)
# Output: torch.Size([]) torch.Size([]) torch.Size([])
```

---

## Practical Real-World Examples

### 1. Parameter counting & layer freezing for transfer learning

```python
import torch
import torch.nn as nn

def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

# Simulate a pretrained backbone + new classification head
backbone = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 64))
head = nn.Linear(64, 5)
model = nn.Sequential(backbone, head)

# Freeze backbone; train only new head
for p in model[0].parameters():
    p.requires_grad = False

total, trainable = count_params(model)
print(f"Total: {total:,} | Trainable: {trainable:,}")
# Output: Total: 49,797 | Trainable: 325

# Pass ONLY trainable params to optimizer (or use differential LRs when unfreezing)
optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
```

### 2. Differential learning rates & no weight decay on bias / LayerNorm

```python
import torch
import torch.nn as nn

def build_optimizer(model: nn.Module, lr: float = 3e-4, weight_decay: float = 0.01):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in name or "norm" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr)

net = nn.Sequential(nn.Linear(16, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 4))
opt = build_optimizer(net)
print("param groups:", [len(g["params"]) for g in opt.param_groups])
# Output: param groups: [2, 4]
```

---

## Common Mistakes & Solutions

| Mistake | ❌ Wrong | ✅ Right |
|---|---|---|
| Putting `Softmax` before `CrossEntropyLoss` | `return torch.softmax(self.fc(x), dim=1)` | Return raw logits `self.fc(x)`; apply `softmax` only at inference |
| Using plain Python `list` for layers | `self.layers = [nn.Linear(16, 16) for _ in range(3)]` (params NOT registered, not moved to GPU, not trained!) | `self.layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(3)])` |
| Forgetting `super().__init__()` | `class Net(nn.Module): def __init__(self): self.fc = nn.Linear(4, 2)` → `AttributeError` | Always call `super().__init__()` as line 1 of `__init__` |
| Forgetting `batch_first=True` | `nn.MultiheadAttention(64, 4)` expects **`[T, B, D]`** (silently mixes batch & time!) | `nn.MultiheadAttention(64, 4, batch_first=True)` (`[B, T, D]`) |
| Wrong mask polarity in `key_padding_mask` | Passing `True` for valid tokens (masks out all real tokens!) | In `nn.MultiheadAttention`, `True` = **ignore/pad** (`tokens == PAD_ID`) |
| Calling `loss_fn` with mismatched shapes in `BCEWithLogitsLoss` | logits `[B, 1]`, target `[B]` → `ValueError` | Match shapes: `target.unsqueeze(1).float()` or `logits.squeeze(-1)` |
| Hardcoding `Linear` input size after Conv layers | Guessing flattened size when input resolution changes | Use `nn.AdaptiveAvgPool2d((1, 1))` before flattening |
| `bias=True` right before `BatchNorm2d` | Redundant bias (BN subtracts channel mean immediately) | Set `bias=False` on `Conv2d`/`Linear` directly followed by `BatchNorm` |

---

## When to Use Each Method

| Need | Best Choice | Why |
|---|---|---|
| Linear chain of single-input layers | `nn.Sequential` | Minimal boilerplate |
| Residual skips, loops, multiple inputs/outputs | `nn.ModuleList` | Full Python control in `forward()` + param tracking |
| Conditional / multi-task branches selected by name | `nn.ModuleDict` | Clean dictionary dispatch + param tracking |
| Normalization in CNNs (large batches) | `nn.BatchNorm2d` | Fast & effective when `B >= 16` |
| Normalization in Transformers / RNNs / small `B` | `nn.LayerNorm` | Independent of batch size; same train/eval behavior |
| Non-trainable constant tensor inside module | `self.register_buffer(...)` | Automatically moves with `.to(device)` & saves in `state_dict` |
| Multi-class classification | Raw logits + `nn.CrossEntropyLoss` | Numerically stable fused log-softmax + NLL |
| Binary / multi-label classification | Raw logits + `nn.BCEWithLogitsLoss` | Numerically stable fused sigmoid + BCE |

---

## Practice Exercises

1. **(Easy)** Build an `nn.Sequential` MLP for 20 tabular features → 64 → `LayerNorm` → `SiLU` → `Dropout(0.2)` → 3 raw class logits. Verify output shape for batch size `16`.
   <details><summary>Solution</summary>

   ```python
   import torch
   import torch.nn as nn

   mlp = nn.Sequential(
       nn.Linear(20, 64),
       nn.LayerNorm(64),
       nn.SiLU(),
       nn.Dropout(0.2),
       nn.Linear(64, 3),
   )
   print(mlp(torch.randn(16, 20)).shape)  # torch.Size([16, 3])
   ```
   </details>

2. **(Easy)** Write a one-liner helper to count total and trainable parameters in any `nn.Module`, then verify after freezing the first linear layer of a 2-layer MLP.
   <details><summary>Solution</summary>

   ```python
   import torch.nn as nn

   m = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))
   for p in m[0].parameters():
       p.requires_grad = False
   total = sum(p.numel() for p in m.parameters())
   trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
   print(total, trainable)  # 325 105
   ```
   </details>

3. **(Medium)** Implement a residual `ResBlock2d(channels)` using two `3×3` conv+BN blocks with `bias=False`, `padding=1`, and a skip connection `out = relu(x + block(x))`. Verify `[4, 32, 16, 16]` stays `[4, 32, 16, 16]`.
   <details><summary>Solution</summary>

   ```python
   import torch
   import torch.nn as nn

   class ResBlock2d(nn.Module):
       def __init__(self, channels: int) -> None:
           super().__init__()
           self.block = nn.Sequential(
               nn.Conv2d(channels, channels, 3, padding=1, bias=False),
               nn.BatchNorm2d(channels),
               nn.ReLU(inplace=True),
               nn.Conv2d(channels, channels, 3, padding=1, bias=False),
               nn.BatchNorm2d(channels),
           )
           self.act = nn.ReLU(inplace=True)

       def forward(self, x: torch.Tensor) -> torch.Tensor:
           return self.act(x + self.block(x))

   blk = ResBlock2d(32)
   print(blk(torch.randn(4, 32, 16, 16)).shape)  # torch.Size([4, 32, 16, 16])
   ```
   </details>

4. **(Medium)** Build a tiny Transformer text classifier: `Embedding(500, 64, padding_idx=0)` → 2-layer `TransformerEncoder(batch_first=True, norm_first=True)` → masked mean pooling (ignoring pad tokens!) → `Linear(64, 4)`.
   <details><summary>Solution</summary>

   ```python
   import torch
   import torch.nn as nn

   class TinyTextClassifier(nn.Module):
       def __init__(self, vocab: int = 500, d: int = 64, n_classes: int = 4) -> None:
           super().__init__()
           self.emb = nn.Embedding(vocab, d, padding_idx=0)
           enc_layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=128, batch_first=True, norm_first=True)
           self.enc = nn.TransformerEncoder(enc_layer, num_layers=2)
           self.head = nn.Linear(d, n_classes)

       def forward(self, ids: torch.Tensor) -> torch.Tensor:
           pad_mask = ids == 0                             # [B, T] True = pad
           h = self.enc(self.emb(ids), src_key_padding_mask=pad_mask)  # [B, T, D]
           valid = (~pad_mask).unsqueeze(-1).float()       # [B, T, 1]
           pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)  # [B, D]
           return self.head(pooled)                        # [B, n_classes]

   ids = torch.tensor([[3, 5, 2, 0, 0], [9, 4, 1, 7, 8]])
   print(TinyTextClassifier()(ids).shape)  # torch.Size([2, 4])
   ```
   </details>

5. **(Advanced)** Register a fixed sinusoidal positional encoding table `[1, max_len, d_model]` inside an `nn.Module` using `register_buffer` (non-persistent optional) so it moves automatically with `.to(device)` without appearing in `model.parameters()`.
   <details><summary>Solution</summary>

   ```python
   import math
   import torch
   import torch.nn as nn

   class SinusoidalPE(nn.Module):
       def __init__(self, d_model: int, max_len: int = 512) -> None:
           super().__init__()
           pos = torch.arange(max_len).unsqueeze(1).float()                   # [max_len, 1]
           div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
           pe = torch.zeros(1, max_len, d_model)
           pe[0, :, 0::2] = torch.sin(pos * div)
           pe[0, :, 1::2] = torch.cos(pos * div)
           self.register_buffer("pe", pe, persistent=False)

       def forward(self, x: torch.Tensor) -> torch.Tensor:
           return x + self.pe[:, :x.size(1)]  # [B, T, D]

   pe_mod = SinusoidalPE(32)
   print("params:", sum(p.numel() for p in pe_mod.parameters()), "out:", pe_mod(torch.randn(2, 10, 32)).shape)
   ```
   </details>

6. **(Advanced)** Compute `nn.BCEWithLogitsLoss` with `pos_weight` for a 9:1 imbalanced binary problem, and confirm mathematically that `F.binary_cross_entropy_with_logits(logits, y)` equals `F.binary_cross_entropy(torch.sigmoid(logits), y)` on well-scaled inputs.
   <details><summary>Solution</summary>

   ```python
   import torch
   import torch.nn.functional as F

   logits = torch.tensor([[1.5], [-0.8], [0.2], [-2.0]])
   y = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
   l1 = F.binary_cross_entropy_with_logits(logits, y)
   l2 = F.binary_cross_entropy(torch.sigmoid(logits), y)
   print(torch.allclose(l1, l2, atol=1e-6))  # True

   # Positive class weight = n_neg / n_pos
   l_weighted = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor([9.0]))
   print(f"unweighted={l1.item():.4f}, weighted={l_weighted.item():.4f}")
   ```
   </details>

---

## Quick Revision Summary

- Always call `super().__init__()` first in `nn.Module.__init__`.
- Use `nn.ModuleList` / `nn.ModuleDict` instead of plain Python `list` / `dict` so parameters are registered.
- Never apply `Softmax`/`Sigmoid` before `CrossEntropyLoss`/`BCEWithLogitsLoss` — pass **raw logits**.
- Always pass `batch_first=True` to attention/Transformer/RNN modules; in `key_padding_mask`, `True` means **ignore/pad**.
- Use `self.register_buffer` for constant tensors that must follow `.to(device)`.

## Related Notes

- Prev: [Datasets and DataLoaders](./datasets_and_dataloaders.md)
- Next: [Training Loops](./training_loops.md)
- Next: [Model Saving and Loading](./model_saving_loading.md)
- Cross-ref: [Autograd and Gradients](./autograd_and_gradients.md)
