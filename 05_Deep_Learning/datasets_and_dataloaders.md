# Datasets and DataLoaders

> **Version note:** Written for **PyTorch 2.x (2.6+)** and **`torchvision.transforms.v2`** (the modern v2 transform API that natively supports tensors, bounding boxes, and masks). For variable-length NLP batches, use `pad_sequence(..., batch_first=True)`.

PyTorch cleanly separates **data access** (`Dataset`: how to fetch one sample `i`) from **batching & parallelism** (`DataLoader`: shuffling, multiprocessing workers, pinning memory, and collating samples into batched tensors).

---

## Important Syntax

| Component | Syntax | Notes |
|---|---|---|
| Map-style Dataset | Subclass `Dataset`, implement `__len__` & `__getitem__` | Returns a single sample `(x, y)` or dict |
| Wrap aligned tensors | `TensorDataset(X, y)` | Fastest option for small in-memory tabular/tensor data |
| Index slice of Dataset | `Subset(dataset, indices)` | Zero-copy wrapper referencing parent dataset |
| Random split | `random_split(ds, [0.8, 0.2], generator=g)` | Fractional or integer lengths |
| Standard DataLoader | `DataLoader(ds, batch_size=64, shuffle=True, ...)` | Yields batched tensors `[B, ...]` |
| Pad variable sequences | `pad_sequence(seqs, batch_first=True, padding_value=0)` | `[T_i, ...]` list → `[B, T_max, ...]` |
| Seeded worker RNG | `worker_init_fn=seed_worker` | Keeps NumPy/random deterministic per worker |
| v2 CV transform | `torchvision.transforms.v2.Compose([...])` | Fast tensor-native augmentations |

### Key `DataLoader` Parameters

| Parameter | Default | Practical Setting | Purpose |
|---|---|---|---|
| `batch_size` | `1` | `32`–`256` (power of 2) | Samples per batch |
| `shuffle` | `False` | `True` (train), `False` (val/test) | Randomizes sample order each epoch |
| `num_workers` | `0` | `2`–`8` (Linux GPU); `0` for tiny RAM datasets | Subprocess prefetches batches in parallel |
| `pin_memory` | `False` | `True` when target is **CUDA** | Page-locked CPU RAM enables async `.to(device, non_blocking=True)` |
| `persistent_workers` | `False` | `True` if `num_workers > 0` | Reuses worker processes across epochs (avoids fork overhead) |
| `prefetch_factor` | `2` | `2`–`4` (only valid if `num_workers > 0`) | Batches queued per worker |
| `drop_last` | `False` | `True` for train with BatchNorm / DDP | Drops final partial batch (prevents `B=1` BatchNorm crash!) |
| `collate_fn` | default | Custom fn for variable-length/dict batches | Combines `list[sample]` into one batch |

---

## Commonly Used Methods & Functions

| Utility | Package | Purpose |
|---|---|---|
| `torch.utils.data.Dataset` | `torch.utils.data` | Base map-style dataset (`__len__`, `__getitem__`) |
| `torch.utils.data.IterableDataset` | `torch.utils.data` | Streaming / massive shard datasets (`__iter__`) |
| `torch.utils.data.TensorDataset` | `torch.utils.data` | Tuples of tensors sharing dim `0` |
| `torch.utils.data.ConcatDataset` | `torch.utils.data` | Concatenate multiple datasets virtually |
| `torch.utils.data.WeightedRandomSampler` | `torch.utils.data` | Oversample minority classes (mutually exclusive with `shuffle=True`) |
| `torch.utils.data.DistributedSampler` | `torch.utils.data` | Shard dataset across DDP ranks |
| `pad_sequence` | `torch.nn.utils.rnn` | Pad list of `[T_i, ...]` tensors into `[B, T_max, ...]` |
| `pack_padded_sequence` | `torch.nn.utils.rnn` | Packed format for RNNs to skip padding compute |
| `v2.ToImage` + `v2.ToDtype(torch.float32, scale=True)` | `torchvision.transforms.v2` | Replaces legacy `ToTensor()` |
| `v2.Normalize(mean, std)` | `torchvision.transforms.v2` | Per-channel `(x - mean) / std` on `[C, H, W]` |

---

## Syntax Examples with Expected Outputs

### 1. Custom `Dataset` + `DataLoader` (tabular / generic)

```python
import torch
from torch.utils.data import Dataset, DataLoader

class TabularDataset(Dataset):
    def __init__(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        assert len(features) == len(labels)
        self.X = features  # [N, F]
        self.y = labels    # [N]

    def __len__(self) -> int:
        return self.X.size(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]  # ([F], [])

X = torch.randn(10, 4)                  # [10, 4]
y = torch.randint(0, 3, (10,))          # [10]
ds = TabularDataset(X, y)
loader = DataLoader(ds, batch_size=4, shuffle=False, drop_last=False)

for batch_idx, (xb, yb) in enumerate(loader):
    print(f"batch {batch_idx}: X={tuple(xb.shape)}, y={tuple(yb.shape)}")
# Output:
# batch 0: X=(4, 4), y=(4,)
# batch 1: X=(4, 4), y=(4,)
# batch 2: X=(2, 4), y=(2,)
```

### 2. `TensorDataset`, `Subset`, and reproducible `random_split`

```python
import torch
from torch.utils.data import TensorDataset, Subset, random_split

X = torch.randn(100, 16)         # [100, 16]
y = torch.randint(0, 2, (100,))  # [100]
full_ds = TensorDataset(X, y)

g = torch.Generator().manual_seed(42)
train_ds, val_ds, test_ds = random_split(full_ds, [0.7, 0.15, 0.15], generator=g)
print(len(train_ds), len(val_ds), len(test_ds))
# Output: 70 15 15

# Keep only a subset by explicit indices (e.g., K-fold CV split)
fold_ds = Subset(full_ds, indices=[0, 2, 4, 6, 8])
print(len(fold_ds))
# Output: 5
```

### 3. Custom `collate_fn` for variable-length sequences (`pad_sequence`)

```python
import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

PAD_ID = 0
samples = [
    (torch.tensor([11, 22, 33]), torch.tensor(1)),          # len 3
    (torch.tensor([44, 55, 66, 77, 88]), torch.tensor(0)),  # len 5
    (torch.tensor([99]), torch.tensor(1)),                  # len 1
]

def collate_padded(batch):
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)            # [B]
    padded = pad_sequence(seqs, batch_first=True, padding_value=PAD_ID)         # [B, T_max]
    attn_mask = padded != PAD_ID                                                # [B, T_max] bool
    labels_t = torch.stack(labels)                                              # [B]
    return padded, attn_mask, lengths, labels_t

loader = DataLoader(samples, batch_size=3, collate_fn=collate_padded)
padded, mask, lengths, labels = next(iter(loader))

print("padded shape:", padded.shape)
print(padded)
print("mask:\n", mask)
print("lengths:", lengths, "| labels:", labels)
# Output:
# padded shape: torch.Size([3, 5])
# tensor([[11, 22, 33,  0,  0],
#         [44, 55, 66, 77, 88],
#         [99,  0,  0,  0,  0]])
# mask:
#  tensor([[ True,  True,  True, False, False],
#         [ True,  True,  True,  True,  True],
#         [ True, False, False, False, False]])
# lengths: tensor([3, 5, 1]) | labels: tensor([1, 0, 1])
```

---

## Practical Real-World Examples

### 1. Computer Vision `Dataset` + `torchvision.transforms.v2` (`[B, C, H, W]`)

```python
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

train_tfms = v2.Compose([
    v2.ToImage(),                                    # PIL/ndarray -> tv_tensors.Image [C, H, W] uint8
    v2.RandomResizedCrop(224, antialias=True),       # [C, 224, 224]
    v2.RandomHorizontalFlip(p=0.5),
    v2.ToDtype(torch.float32, scale=True),           # [0, 255] uint8 -> [0.0, 1.0] float32
    v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_tfms = v2.Compose([
    v2.ToImage(),
    v2.Resize(256, antialias=True),
    v2.CenterCrop(224),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

class ImageFolderListDataset(Dataset):
    def __init__(self, paths: list[Path], labels: list[int], transform=None) -> None:
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)  # [3, 224, 224] float32
        return img, self.labels[idx]

# Production CUDA DataLoader pattern (wrap in `if __name__ == "__main__":` on macOS/Windows!)
def make_loader(ds: Dataset, batch_size: int, is_train: bool, num_workers: int = 4) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        drop_last=is_train,
    )
# Yields batches: imgs [B, 3, 224, 224] float32, labels [B] int64
```

### 2. Reproducible multiprocessing `worker_init_fn`

```python
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

g = torch.Generator().manual_seed(42)
ds = TensorDataset(torch.randn(32, 8), torch.randint(0, 2, (32,)))
loader = DataLoader(
    ds,
    batch_size=8,
    shuffle=True,
    num_workers=0,  # set >0 on Linux scripts with __main__ guard
    worker_init_fn=seed_worker,
    generator=g,
)
xb, yb = next(iter(loader))
print(xb.shape, yb.shape)
# Output: torch.Size([8, 8]) torch.Size([8])
```

### 3. Avoid data leakage when splitting + transforming!

```python
import torch
from torch.utils.data import Dataset, random_split

class TransformedSubset(Dataset):
    """Apply distinct train vs val transforms AFTER random_split."""
    def __init__(self, subset, transform=None) -> None:
        self.subset = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int):
        x, y = self.subset[idx]
        if self.transform is not None:
            x = self.transform(x)
        return x, y
```

---

## Common Mistakes & Solutions

| Mistake | ❌ Wrong | ✅ Right |
|---|---|---|
| Applying train augmentations to val split | `train_ds, val_ds = random_split(aug_ds, ...)` (val gets random flips/crops!) | Split raw dataset first, then wrap with `TransformedSubset(val_ds, val_tfms)` |
| `RuntimeError: stack expects each tensor to be equal size` | Default `collate_fn` on variable-length sequences or unresized images | Resize images in transforms, or write a `collate_fn` using `pad_sequence` |
| `ValueError: Expected more than 1 value per channel` in BatchNorm | Last train batch has size `B=1` | Set `drop_last=True` on train `DataLoader` |
| `shuffle=True` + `sampler=...` | `DataLoader(ds, shuffle=True, sampler=ws)` → `ValueError` | Remove `shuffle=True` when passing a `sampler` |
| Setting `persistent_workers=True` with `num_workers=0` | `DataLoader(ds, num_workers=0, persistent_workers=True)` → `ValueError` | `persistent_workers=(num_workers > 0)` |
| Missing `if __name__ == "__main__":` with `num_workers > 0` | Spawns recursive worker processes on macOS/Windows | Guard script entrypoint with `if __name__ == "__main__":` |
| Moving tensors to CUDA inside `__getitem__` | Returns CUDA tensor when `num_workers > 0` → `CUDA error: re-init in forked subprocess` | Keep `__getitem__` on CPU; move entire batch in loop with `xb.to(device, non_blocking=True)` |
| Scaling twice with `ToTensor()` + `div(255)` | `ToTensor()` already scales to `[0, 1]`; dividing again yields `[0, 0.0039]` | Use `v2.ToImage()` → `v2.ToDtype(torch.float32, scale=True)` once |

---

## When to Use Each Method

| Scenario | Best Choice | Why |
|---|---|---|
| Small dataset already in RAM (`X`, `y` tensors) | `TensorDataset(X, y)` | Zero boilerplate; fast indexing |
| Files on disk (images, audio, CSV shards) | Custom map-style `Dataset` | Lazy loading keeps RAM low |
| Petabyte/streaming data (WebDataset, Kafka) | `IterableDataset` | Doesn't require `__len__` or random seeks |
| Class imbalance | `WeightedRandomSampler` | Balances batches without duplicating files |
| Variable-length text/time-series | Custom `collate_fn` + `pad_sequence` | Pads only to longest sequence in **that batch** |
| CUDA training throughput | `num_workers>=2`, `pin_memory=True`, `persistent_workers=True` | Overlaps CPU decoding with GPU compute |

---

## Practice Exercises

1. **(Easy)** Wrap two tensors `X` (`[50, 10]`) and `y` (`[50]`) in a `TensorDataset`, split 80/20 reproducibly with `random_split`, and create train (`batch_size=8, shuffle=True, drop_last=True`) and val (`batch_size=16, shuffle=False`) loaders.
   <details><summary>Solution</summary>

   ```python
   import torch
   from torch.utils.data import TensorDataset, random_split, DataLoader

   ds = TensorDataset(torch.randn(50, 10), torch.randint(0, 3, (50,)))
   g = torch.Generator().manual_seed(0)
   train_ds, val_ds = random_split(ds, [40, 10], generator=g)

   train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, drop_last=True)
   val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
   print(len(train_loader), len(val_loader))  # 5 1
   ```
   </details>

2. **(Easy)** Write a custom `Dataset` returning a dict `{"features": x, "target": y}` and print the shape of the batched dict returned by `DataLoader` (default `collate_fn` handles dicts automatically!).
   <details><summary>Solution</summary>

   ```python
   import torch
   from torch.utils.data import Dataset, DataLoader

   class DictDS(Dataset):
       def __init__(self, n=12):
           self.x = torch.randn(n, 6)
           self.y = torch.randint(0, 2, (n,))
       def __len__(self):
           return len(self.x)
       def __getitem__(self, idx):
           return {"features": self.x[idx], "target": self.y[idx]}

   batch = next(iter(DataLoader(DictDS(), batch_size=4)))
   print(batch["features"].shape, batch["target"].shape)  # [4, 6] [4]
   ```
   </details>

3. **(Medium)** Write a `collate_fn` for variable-length 2D time-series samples `(seq [T_i, D], label [])` that returns `padded [B, T_max, D]`, `lengths [B]`, and `labels [B]`.
   <details><summary>Solution</summary>

   ```python
   import torch
   from torch.nn.utils.rnn import pad_sequence
   from torch.utils.data import DataLoader

   def collate_ts(batch):
       seqs, labels = zip(*batch)
       lengths = torch.tensor([s.size(0) for s in seqs], dtype=torch.long)
       padded = pad_sequence(seqs, batch_first=True, padding_value=0.0)  # [B, T_max, D]
       return padded, lengths, torch.stack(labels)

   items = [(torch.randn(3, 4), torch.tensor(0)), (torch.randn(7, 4), torch.tensor(1))]
   x, lens, y = next(iter(DataLoader(items, batch_size=2, collate_fn=collate_ts)))
   print(x.shape, lens, y)  # torch.Size([2, 7, 4]) tensor([3, 7]) tensor([0, 1])
   ```
   </details>

4. **(Medium)** Construct a `WeightedRandomSampler` for an imbalanced dataset with 90 class-0 samples and 10 class-1 samples so each class is drawn ~50/50.
   <details><summary>Solution</summary>

   ```python
   import torch
   from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

   labels = torch.cat([torch.zeros(90, dtype=torch.long), torch.ones(10, dtype=torch.long)])
   counts = torch.bincount(labels).float()            # [90., 10.]
   class_weights = 1.0 / counts                       # [0.0111, 0.1]
   sample_weights = class_weights[labels]             # [100]

   sampler = WeightedRandomSampler(sample_weights, num_samples=len(labels), replacement=True)
   loader = DataLoader(TensorDataset(torch.randn(100, 4), labels), batch_size=20, sampler=sampler)
   _, yb = next(iter(loader))
   print("class-1 count in sample batch:", (yb == 1).sum().item())
   ```
   </details>

5. **(Advanced)** Build a `torchvision.transforms.v2` pipeline that converts a random `uint8` tensor image `[3, 300, 400]` into a normalized `float32` tensor `[3, 224, 224]` suitable for a pretrained ImageNet backbone, then batch 4 images into `[4, 3, 224, 224]`.
   <details><summary>Solution</summary>

   ```python
   import torch
   from torchvision.transforms import v2

   tfms = v2.Compose([
       v2.Resize(256, antialias=True),
       v2.CenterCrop(224),
       v2.ToDtype(torch.float32, scale=True),
       v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
   ])
   imgs = [tfms(torch.randint(0, 256, (3, 300, 400), dtype=torch.uint8)) for _ in range(4)]
   batch = torch.stack(imgs, dim=0)  # [4, 3, 224, 224]
   print(batch.shape, batch.dtype)
   ```
   </details>

6. **(Advanced)** Implement a custom `collate_fn` that supports **object detection** samples where every image has a fixed shape `[3, H, W]` but a **variable number of bounding boxes** `[N_i, 4]`.
   <details><summary>Solution</summary>

   ```python
   import torch
   from torch.utils.data import DataLoader

   def collate_detection(batch):
       imgs, targets = zip(*batch)
       return torch.stack(imgs, dim=0), list(targets)  # ([B, 3, H, W], list[dict])

   samples = [
       (torch.randn(3, 64, 64), {"boxes": torch.randn(2, 4), "labels": torch.tensor([1, 3])}),
       (torch.randn(3, 64, 64), {"boxes": torch.randn(5, 4), "labels": torch.tensor([0, 1, 2, 2, 4])}),
   ]
   imgs_b, targets_b = next(iter(DataLoader(samples, batch_size=2, collate_fn=collate_detection)))
   print(imgs_b.shape, [t["boxes"].shape for t in targets_b])
   ```
   </details>

---

## Quick Revision Summary

- Custom `Dataset` needs only `__len__` and `__getitem__`; keep GPU transfers **out** of `__getitem__`.
- Use `torchvision.transforms.v2` (`ToImage` + `ToDtype(torch.float32, scale=True)` + `Normalize`) for CV pipelines producing `[B, C, H, W]`.
- For variable-length sequences, use a custom `collate_fn` with `pad_sequence(..., batch_first=True)` and return an attention mask or lengths.
- On CUDA: `pin_memory=True`, `num_workers>0`, `persistent_workers=True`, and `drop_last=True` on train loaders.
- Always split raw data **before** attaching training augmentations to avoid validation leakage.

## Related Notes

- Prev: [PyTorch Tensors](./pytorch_tensors.md)
- Next: [Neural Networks](./neural_networks.md)
- Next: [Training Loops](./training_loops.md)
- Cross-ref: [GPU and CUDA](./gpu_and_cuda.md) · [Train/Test Split](../04_Machine_Learning/train_test_split.md) · [Encoding and Scaling](../04_Machine_Learning/encoding_and_scaling.md)
