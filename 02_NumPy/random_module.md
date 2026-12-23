# Random Module in NumPy (`Generator` API)

Modern NumPy uses the **`Generator` API** (`np.random.default_rng(seed)`) backed by the **PCG64** PRNG—faster, statistically superior, and **isolated per object** (no hidden global state leaking across modules or threads). Reproducibility in ML/DL experiments depends on passing an explicit `rng` object (and using `SeedSequence` for parallel workers) rather than mutating the legacy global `np.random.seed(...)`.

> **Modern vs Legacy API**
> - ✅ **Modern (recommended)**: `rng = np.random.default_rng(42)` → `rng.integers(...)`, `rng.random(...)`, `rng.normal(...)`.
> - ⚠️ **Legacy (frozen / avoid in new code)**: `np.random.seed(42)` → `np.random.randint(...)`, `np.random.rand(...)`, `np.random.randn(...)`. Uses older Mersenne Twister (MT19937) and mutates global process state.

---

## Important Syntax

| Modern `Generator` API | Legacy Equivalent | Distribution / Behavior |
|---|---|---|
| `rng = np.random.default_rng(seed=None)` | `np.random.seed(seed)` | Local PCG64 generator (no global state) |
| `rng.integers(low, high=None, size=None, endpoint=False)` | `np.random.randint` | Uniform ints on `[low, high)` (or `[low, high]` if `endpoint=True`) |
| `rng.random(size=None, dtype=np.float64)` | `np.random.rand` | Uniform floats on `[0.0, 1.0)` (supports `dtype=np.float32`!) |
| `rng.uniform(low=0.0, high=1.0, size=None)` | `np.random.uniform` | Continuous uniform on `[low, high)` |
| `rng.normal(loc=0.0, scale=1.0, size=None)` | `np.random.normal` | Gaussian $\mathcal{N}(\text{loc}, \text{scale}^2)$ |
| `rng.standard_normal(size=None, dtype=np.float64)` | `np.random.randn` | Standard Gaussian $\mathcal{N}(0, 1)$ (supports `float32`!) |
| `rng.choice(a, size=None, replace=True, p=None, axis=0)` | `np.random.choice` | Sample elements or **rows** (`axis=0`) with/without replacement |
| `rng.permutation(x, axis=0)` | `np.random.permutation` | Returns **new shuffled copy** (or permuted `arange(x)` if int) |
| `rng.shuffle(x, axis=0)` | `np.random.shuffle` | Shuffles `x` **in-place** along `axis` (returns `None`) |
| `rng.permuted(x, axis=None)` | *(new in Generator)* | Independently shuffles **each** row/slice along `axis` (copy) |
| `rng.binomial(n, p, size=None)` | `np.random.binomial` | Binomial draws (mask / dropout / coin flips) |
| `rng.multivariate_normal(mean, cov, size=None)` | `np.random.multivariate_normal` | Correlated Gaussian vectors |
| `np.random.SeedSequence(entropy)` | *(none)* | Spawns independent, reproducible child seeds for workers |

---

## Commonly Used Methods & Functions

| Method | Return / Mutation | ML/DL Use Case |
|---|---|---|
| `rng.integers(0, N, size=k)` | New `int64` array | Random batch/token indices, data aug params |
| `rng.random(size, dtype=np.float32)` | New `float32` array | Dropout masks, uniform weights, noise |
| `rng.standard_normal(size, dtype=np.float32)` | New `float32` array | He/Xavier weight init, Gaussian augmentation |
| `rng.choice(N, size=k, replace=False)` | New array | Subsampling without duplicates (train/val split, hard negatives) |
| `rng.permutation(N)` | New `int64` array | Shared index permutation to shuffle `(X, y)` together |
| `rng.shuffle(idx)` | In-place (`None`) | Epoch-level reshuffling of an index array |
| `rng.permuted(X, axis=1)` | New copy | Independently shuffling tokens/pixels inside every sample |
| `SeedSequence.spawn(n_workers)` | List of child `SeedSequence` | Deterministic parallel DataLoader / multi-process experiments |

---

## Syntax Examples with Expected Outputs

### 1. Reproducibility & Core Distributions (`Generator` API)

```python
import numpy as np

rng1 = np.random.default_rng(42)
rng2 = np.random.default_rng(42)

a = rng1.standard_normal((2, 3), dtype=np.float32)
b = rng2.standard_normal((2, 3), dtype=np.float32)
print("reproducible exact match:", np.array_equal(a, b))
print("dtype:", a.dtype, "shape:", a.shape)

# Integer draws: half-open [0, 10) vs closed [0, 10]
ints = rng1.integers(0, 10, size=5)
ints_incl = rng1.integers(0, 10, size=5, endpoint=True)
print("ints shape:", ints.shape, "in [0, 10):", bool(((ints >= 0) & (ints < 10)).all()))
print("ints_incl in [0, 10]:", bool(((ints_incl >= 0) & (ints_incl <= 10)).all()))

# Multivariate normal
mean = np.array([0.0, 0.0])
cov = np.array([[1.0, 0.8], [0.8, 1.0]])
samples = rng1.multivariate_normal(mean, cov, size=500)
print("samples shape:", samples.shape)
```

**Expected Output:**
```text
reproducible exact match: True
dtype: float32 shape: (2, 3)
ints shape: (5,) in [0, 10): True
ints_incl in [0, 10]: True
samples shape: (500, 2)
```

### 2. `choice`, `permutation`, `shuffle`, and `permuted`

```python
import numpy as np

rng = np.random.default_rng(0)

# Weighted sampling without replacement
items = np.array(["cat", "dog", "bird", "fish"])
picked = rng.choice(items, size=2, replace=False)
print("picked unique count:", len(np.unique(picked)))

# permutation returns a copy; original is untouched
arr = np.array([10, 20, 30, 40])
perm = rng.permutation(arr)
print("original unchanged:", np.array_equal(arr, [10, 20, 30, 40]))
print("same elements:", set(perm.tolist()) == set(arr.tolist()))

# shuffle mutates in-place and returns None
ret = rng.shuffle(arr)
print("shuffle return value:", ret)

# permuted shuffles EACH row independently along axis=1
mat = np.tile(np.arange(5), (3, 1))
row_shuffled = rng.permuted(mat, axis=1)
print("every row sums to 10:", bool(np.all(row_shuffled.sum(axis=1) == 10)))
```

**Expected Output:**
```text
picked unique count: 2
original unchanged: True
same elements: True
shuffle return value: None
every row sums to 10: True
```

### 3. `SeedSequence` for Parallel / Multi-Worker Reproducibility

```python
import numpy as np

# Master experiment seed spawns statistically independent child generators
master = np.random.SeedSequence(2025)
child_seeds = master.spawn(4)
worker_rngs = [np.random.default_rng(s) for s in child_seeds]

draws = [r.random(3) for r in worker_rngs]
print("num independent workers:", len(draws))
print("worker 0 != worker 1:", not np.array_equal(draws[0], draws[1]))

# Re-running with the same master seed produces identical worker streams
master_replay = np.random.SeedSequence(2025)
worker0_replay = np.random.default_rng(master_replay.spawn(4)[0]).random(3)
print("worker 0 replay exact match:", np.array_equal(draws[0], worker0_replay))
```

**Expected Output:**
```text
num independent workers: 4
worker 0 != worker 1: True
worker 0 replay exact match: True
```

---

## Practical Real-World Examples

### 1. Reproducible Train / Val / Test Split

```python
import numpy as np

def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
):
    assert np.isclose(sum(ratios), 1.0)
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)

    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])

    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]

    return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx]), (X[test_idx], y[test_idx])

X = np.arange(200).reshape(100, 2)
y = np.arange(100)
(X_tr, y_tr), (X_va, y_va), (X_te, y_te) = train_val_test_split(X, y)
print("shapes:", X_tr.shape, X_va.shape, X_te.shape)
print("X/y aligned:", bool(np.all(X_tr[:, 0] == y_tr * 2)))
```

**Expected Output:**
```text
shapes: (70, 2) (15, 2) (15, 2)
X/y aligned: True
```

### 2. Mini-Batch Epoch Shuffler Generator

```python
import numpy as np

def iter_minibatches(X: np.ndarray, y: np.ndarray, batch_size: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        batch_idx = idx[start : start + batch_size]
        yield X[batch_idx], y[batch_idx]

X = np.zeros((10, 4), dtype=np.float32)
y = np.arange(10)
batch_sizes = [len(yb) for _, yb in iter_minibatches(X, y, batch_size=4, seed=1)]
print("batch sizes:", batch_sizes)
```

**Expected Output:**
```text
batch sizes: [4, 4, 2]
```

### 3. Inverted Dropout Mask (Training Forward Pass)

```python
import numpy as np

def inverted_dropout(x: np.ndarray, drop_prob: float, rng: np.random.Generator) -> np.ndarray:
    keep_prob = 1.0 - drop_prob
    # Bernoulli(keep_prob) scaled by 1/keep_prob so E[out] == x (no test-time scaling!)
    mask = rng.binomial(1, keep_prob, size=x.shape).astype(x.dtype)
    return (x * mask) / keep_prob

rng = np.random.default_rng(7)
activations = np.ones((1000, 100), dtype=np.float32)
dropped = inverted_dropout(activations, drop_prob=0.2, rng=rng)
print("zero fraction ~0.2:", round(float(np.mean(dropped == 0.0)), 2))
print("mean preserved ~1.0:", round(float(np.mean(dropped)), 2))
```

*(Sample output with `100,000` elements: zero fraction ≈ `0.20`, mean preserved ≈ `1.00`.)*

---

## Common Mistakes & Solutions

### 1. Shuffling `X` and `y` separately (breaks feature-label pairing!)
```python
# ❌ Destroys alignment between inputs and labels!
# rng.shuffle(X)
# rng.shuffle(y)

# ✅ Permute a shared index array once
idx = rng.permutation(len(X))
X, y = X[idx], y[idx]
```

### 2. Assigning the return value of `rng.shuffle(x)`
```python
# ❌ rng.shuffle mutates in-place and returns None!
# arr = rng.shuffle(arr)  # arr is now None!

# ✅ Either call in-place without assigning, or use rng.permutation
rng.shuffle(arr)          # in-place
shuffled = rng.permutation(arr)  # copy
```

### 3. Calling `np.random.seed(42)` inside libraries / DataLoader workers
```python
# ❌ Global state gets overwritten by other libraries; workers inherit identical seeds!
# np.random.seed(42)

# ✅ Pass explicit Generator instances spawned via SeedSequence
child_rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(42).spawn(4)]
```

### 4. Using `rng.choice(N, size=k)` forgetting `replace=False`
```python
# ❌ Defaults to replace=True -> duplicate samples leak between train and val!
# idx = rng.choice(100, size=20)

# ✅ Pass replace=False for unique subsampling
idx = rng.choice(100, size=20, replace=False)
```

---

## When to Use Each Method

| Need | Best Choice | Avoid |
|---|---|---|
| Initialize reproducible RNG | `rng = np.random.default_rng(seed)` | `np.random.seed(seed)` |
| Multi-worker / parallel seeds | `np.random.SeedSequence(seed).spawn(k)` | `seed + worker_id` (correlation risk) |
| Uniform integers `[a, b)` | `rng.integers(a, b, size=...)` | Legacy `np.random.randint` |
| Standard normal `float32` weights | `rng.standard_normal(shape, dtype=np.float32)` | `randn().astype(np.float32)` (2x peak RAM) |
| Shuffle paired `(X, y)` | `idx = rng.permutation(len(X)); X[idx], y[idx]` | Separate `shuffle(X); shuffle(y)` |
| Shuffle each row independently | `rng.permuted(X, axis=1)` | `rng.permutation(X)` (only permutes rows) |
| Bernoulli / Dropout mask | `rng.binomial(1, keep_p, size=x.shape)` | `rng.random(...) < keep_p` (also works & slightly faster for floats!) |

---

## Practice Exercises

1. **(Easy)** Create a `float32` He-initialized weight matrix of shape `(512, 256)` drawn from $\mathcal{N}(0, \sqrt{2 / \text{fan\_in}})$ using `default_rng`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   rng = np.random.default_rng(42)
   fan_in, fan_out = 512, 256
   W = rng.standard_normal((fan_in, fan_out), dtype=np.float32) * np.sqrt(2.0 / fan_in, dtype=np.float32)
   print(W.shape, W.dtype, round(float(W.std()), 4))  # ~0.0625
   ```
   </details>

2. **(Easy)** Simulate 10,000 rolls of two fair 6-sided dice using `rng.integers(..., endpoint=True)` and count frequencies of sums `2..12` with `np.bincount`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   rng = np.random.default_rng(0)
   rolls = rng.integers(1, 6, size=(10_000, 2), endpoint=True).sum(axis=1)
   counts = np.bincount(rolls)[2:]
   print(dict(zip(range(2, 13), counts.tolist())))
   ```
   </details>

3. **(Medium)** Perform a **stratified** 80/20 split on binary labels `y` (80 zeros, 20 ones) so both splits keep the exact 80/20 class ratio using `default_rng`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   rng = np.random.default_rng(123)
   y = np.array([0] * 80 + [1] * 20)
   train_idx, val_idx = [], []
   for cls in np.unique(y):
       c_idx = rng.permutation(np.flatnonzero(y == cls))
       cut = int(0.8 * len(c_idx))
       train_idx.append(c_idx[:cut])
       val_idx.append(c_idx[cut:])
   train_idx = rng.permutation(np.concatenate(train_idx))
   val_idx = rng.permutation(np.concatenate(val_idx))
   print("train pos:", y[train_idx].sum(), "val pos:", y[val_idx].sum())  # 16, 4
   ```
   </details>

4. **(Medium)** Use `rng.choice` with probability weights `p = [0.7, 0.2, 0.1]` to draw 1,000 class samples and verify empirical frequencies match `p`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   rng = np.random.default_rng(9)
   draws = rng.choice([0, 1, 2], size=1000, replace=True, p=[0.7, 0.2, 0.1])
   print(np.bincount(draws, minlength=3) / 1000)
   ```
   </details>

5. **(Medium)** Generate 4 reproducible, independent random streams using `np.random.SeedSequence(99).spawn(4)` and confirm resetting the `SeedSequence` replays identical streams.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   s1 = [np.random.default_rng(s).normal(size=5) for s in np.random.SeedSequence(99).spawn(4)]
   s2 = [np.random.default_rng(s).normal(size=5) for s in np.random.SeedSequence(99).spawn(4)]
   print("all exact match:", all(np.array_equal(a, b) for a, b in zip(s1, s2)))
   ```
   </details>

6. **(Advanced)** Implement vectorized **Mixup** augmentation on a batch `(X, y_onehot)` where `lam ~ Beta(alpha, alpha)` per sample, pairing each sample with a randomly permuted partner.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   def mixup(X, y_oh, alpha=0.4, rng=None):
       rng = np.random.default_rng() if rng is None else rng
       B = len(X)
       lam = rng.beta(alpha, alpha, size=B).astype(np.float32)
       perm = rng.permutation(B)
       lam_x = lam.reshape((B,) + (1,) * (X.ndim - 1))
       lam_y = lam[:, None]
       return lam_x * X + (1.0 - lam_x) * X[perm], lam_y * y_oh + (1.0 - lam_y) * y_oh[perm]

   rng = np.random.default_rng(0)
   X = rng.normal(size=(8, 3, 16, 16)).astype(np.float32)
   y_oh = np.eye(5, dtype=np.float32)[rng.integers(0, 5, size=8)]
   Xm, ym = mixup(X, y_oh, rng=rng)
   print(Xm.shape, ym.shape, np.allclose(ym.sum(axis=1), 1.0))
   ```
   </details>

---

## Quick Revision Summary

- Always use `rng = np.random.default_rng(seed)`—never global `np.random.seed`.
- Use `SeedSequence(seed).spawn(n)` for independent, reproducible multi-worker RNGs.
- Use `rng.integers`, `rng.random(..., dtype=np.float32)`, and `rng.standard_normal(..., dtype=np.float32)`.
- `rng.shuffle(x)` mutates in-place (`None`); `rng.permutation(x)` returns a copy; `rng.permuted(x, axis=k)` shuffles each slice independently.
- Permute a **shared index array** to keep `(X, y)` aligned during shuffling and splitting.

## Related Notes

- [Array Creation](./array_creation.md)
- [Indexing and Slicing](./indexing_and_slicing.md)
- [NumPy Cheatsheet](./numpy_cheatsheet.md)
- [PyTorch Tensors](../05_Deep_Learning/pytorch_tensors.md)
- [NumPy Exercises](../09_Practice/numpy_exercises.md)
- [NumPy One-Page Cheatsheet](../10_Quick_Revision/numpy_one_page_cheatsheet.md)
