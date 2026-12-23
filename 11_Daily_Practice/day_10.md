# Day 10 — Random (`default_rng`), Vectorization & CV/ML Kernels

> **Environment:** `pip install numpy>=2.0`

**Difficulty Mix:** 3 Easy / 4 Medium / 3 Advanced | **Focus:** Reproducible mini-batch shuffling, inverted dropout, numerically stable sigmoid/BCE/softmax/log-softmax, `bincount` confusion matrix, pairwise IoU matrix, stratified split, greedy NMS, ROC-AUC via `np.trapezoid`, batched k-NN.

---

### Problem 1 (Easy) — Reproducible `default_rng` Mini-Batch Shuffler

Write a mini-batch index generator using `np.random.default_rng(42)` that shuffles `N=10` sample indices and splits them into batches of size `batch_size=3` (final partial batch of size `1`). Verify all deterministic invariants without assuming specific PCG64 draw values.

**Input:**
```python
import numpy as np

n_samples = 10
batch_size = 3
seed = 42
```

**Expected Output (Deterministic Invariants):**
- Number of batches: `4`
- Batch sizes: `[3, 3, 3, 1]`
- Concatenated indices sorted equal `np.arange(10)` (every sample appears **exactly once**)
- Calling the function twice with `seed=42` produces identical batch lists (`all(np.array_equal(a, b) ...) == True`)
- Shuffled order differs from `np.arange(10)` (`not np.array_equal(np.concatenate(batches), np.arange(10))`).

**Constraints:**
- Use **`np.random.default_rng(seed)`** (NumPy 2.x — never legacy `np.random.seed()`!).
- Use `rng.permutation(n_samples)` and `np.array_split` (or slice steps).

<details><summary>Hint</summary>
Generate `perm = np.random.default_rng(seed).permutation(n_samples)` and split at boundaries `range(batch_size, n_samples, batch_size)` via `np.array_split` or `[perm[i:i + batch_size] for i in range(0, n_samples, batch_size)]`.
</details>

---

### Problem 2 (Easy) — Inverted Dropout Mask (Training vs Evaluation)

Implement inverted dropout (`p_drop=0.25`, scale factor `1 / (1 - p_drop)`) on a `(4, 5)` `float32` activation tensor:
- When `training=True` with `rng = np.random.default_rng(42)`, sample a random boolean `keep_mask` and scale surviving activations.
- When `training=False`, return `x` unmodified.
- Also verify the exact output against the explicit literal `keep_mask` provided below.

**Input:**
```python
import numpy as np

X = np.arange(1, 21, dtype=np.float32).reshape(4, 5)
p_drop = 0.25
rng = np.random.default_rng(42)
literal_mask = np.array([
    [True, False, True, True, False],
    [False, True, True, False, True],
    [True, True, False, True, True],
    [True, False, True, True, True],
], dtype=bool)
```

**Expected Output:**
- Random-mask invariants (`training=True`, `rng`):
  - `out.shape == (4, 5)`, `out.dtype == np.float32`
  - Every nonzero entry satisfies `np.isclose(out[nz], X[nz] / 0.75)`
  - Every dropped entry equals `0.0`
  - `training=False` returns exact `X` (`np.array_equal(out_eval, X) == True`).
- Exact output using `literal_mask` (rounded to 4 decimals):
  ```
  [[ 1.3333,  0.    ,  4.    ,  5.3333,  0.    ],
   [ 0.    ,  9.3333, 10.6667,  0.    , 13.3333],
   [14.6667, 16.    ,  0.    , 18.6667, 20.    ],
   [21.3333,  0.    , 24.    , 25.3333, 26.6667]]
  ```
  - Mean of dropped/scaled output: `10.5333` (close to original mean `10.5`!).

**Constraints:**
- Use `np.random.default_rng` (never legacy global RNG).
- Preserve `float32` dtype (remember NEP 50!).
- No Python loops.

<details><summary>Hint</summary>
Compute `keep_prob = 1.0 - p_drop` and `keep_mask = rng.random(X.shape) < keep_prob`. Apply `out = (X * keep_mask) / keep_prob` (or `np.where(keep_mask, X / keep_prob, 0.0)` with explicit `float32` preservation).
</details>

---

### Problem 3 (Easy) — Numerically Stable Sigmoid & Binary Cross-Entropy with Logits

Implement overflow-free `sigmoid(z)` and `bce_with_logits(z, y)` on logits containing extreme magnitudes (`-1000.0`, `+1000.0`). Naive `1 / (1 + np.exp(-z))` overflows `float64` at `z = -1000.0`!

**Input:**
```python
import numpy as np

logits = np.array([-1000.0, -2.0, 0.0, 2.0, 1000.0], dtype=np.float64)
targets = np.array([0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
```

**Expected Output:**
- `sigmoid(logits)` (rounded to 6 decimals): `[0.0, 0.119203, 0.5, 0.880797, 1.0]`
- Per-sample `bce` (rounded to 6 decimals): `[0.0, 0.126928, 0.693147, 0.126928, 0.0]`
- Mean `bce` (rounded to 6 decimals): `0.189401`
- Zero `NaN`, zero `inf`, zero `RuntimeWarning`!

**Constraints:**
- No Python loops.
- Branch cleanly without evaluating overflowing `np.exp(1000.0)` (do NOT evaluate both branches inside `np.where`!).
- Use the identity $\text{BCE}(z, y) = \max(z, 0) - z y + \ln(1 + e^{-|z|})$.

<details><summary>Hint</summary>
For warning-free sigmoid: allocate `out = np.empty_like(z)`, split with `pos = z >= 0`, compute `1.0 / (1.0 + np.exp(-z[pos]))` on `pos` and `ez = np.exp(z[~pos]); out[~pos] = ez / (1.0 + ez)` on `~pos`. For BCE, `-np.abs(z)` is always `<= 0`, so `np.log1p(np.exp(-np.abs(z)))` never overflows!
</details>

---

### Problem 4 (Medium) — Numerically Stable Row-Wise Softmax & Log-Softmax

Implement shift-invariant, overflow-safe `softmax(Z)` and `log_softmax(Z)` along `axis=-1` on a `(3, 4)` logit matrix containing huge positive (`+1000`) and negative (`-1000`) offsets.

**Input:**
```python
import numpy as np

Z = np.array([
    [1000.0, 1001.0, 1002.0, 999.0],
    [-1000.0, -999.0, -1001.0, -1000.0],
    [0.0, 0.0, 0.0, 0.0],
], dtype=np.float64)
```

**Expected Output:**
- `softmax(Z)` (rounded to 4 decimals):
  ```
  [[0.0871, 0.2369, 0.6439, 0.0321],
   [0.1966, 0.5344, 0.0723, 0.1966],
   [0.25  , 0.25  , 0.25  , 0.25  ]]
  ```
- `log_softmax(Z)` (rounded to 4 decimals):
  ```
  [[-2.4402, -1.4402, -0.4402, -3.4402],
   [-1.6265, -0.6265, -2.6265, -1.6265],
   [-1.3863, -1.3863, -1.3863, -1.3863]]
  ```
- Every row of `softmax(Z)` sums to `1.0` (`np.allclose(sm.sum(axis=-1), 1.0) == True`).
- `np.allclose(np.exp(log_softmax(Z)), softmax(Z)) == True`.

**Constraints:**
- No Python loops.
- Subtract row-wise max with `keepdims=True` before calling `np.exp`.
- Zero `NaN` or `inf`.

<details><summary>Hint</summary>
`shift = Z - Z.max(axis=-1, keepdims=True)`. Then `exp_z = np.exp(shift)` and `log_sum_exp = np.log(exp_z.sum(axis=-1, keepdims=True))`. Return `exp_z / exp_z.sum(axis=-1, keepdims=True)` and `shift - log_sum_exp`.
</details>

---

### Problem 5 (Medium) — Vectorized Confusion Matrix & Macro-F1 via `np.bincount`

Build a `(3, 3)` confusion matrix (`rows = true, cols = pred`) directly from 1D prediction arrays `y_true` and `y_pred` in **one `np.bincount` expression** (no loops!), then compute accuracy, per-class precision, recall, F1, and macro-F1.

**Input:**
```python
import numpy as np

y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
y_pred = np.array([0, 0, 1, 0, 1, 1, 2, 0, 2, 2, 2, 1], dtype=np.int64)
n_classes = 3
```

**Expected Output:**
- `cm` (shape `(3, 3)`, `int64`):
  ```
  [[3, 1, 0],
   [1, 2, 1],
   [0, 1, 3]]
  ```
- `accuracy` (rounded to 4 decimals): `0.6667`
- `precision`: `[0.75, 0.5, 0.75]`
- `recall`: `[0.75, 0.5, 0.75]`
- `f1`: `[0.75, 0.5, 0.75]`
- `macro_f1` (rounded to 4 decimals): `0.6667`

**Constraints:**
- Use `np.bincount(y_true * n_classes + y_pred, minlength=n_classes ** 2).reshape(n_classes, n_classes)`.
- No Python loops and no `sklearn`.

<details><summary>Hint</summary>
Flattening `(true, pred)` coordinates to `true * C + pred` maps every confusion-matrix cell to a unique integer bin in `0..C²-1`.
</details>

---

### Problem 6 (Medium) — Vectorized Pairwise Bounding-Box IoU Matrix

Given `boxes_a` `(3, 4)` and `boxes_b` `(4, 4)` in `[x1, y1, x2, y2]` format, compute the complete `(3, 4)` Intersection-over-Union (IoU) matrix via broadcasting (no loops), handling disjoint boxes (`0.0`) and guarding against zero-area unions.

**Input:**
```python
import numpy as np

boxes_a = np.array([
    [0, 0, 10, 10],
    [5, 5, 15, 15],
    [20, 20, 30, 30],
], dtype=np.float64)
boxes_b = np.array([
    [0, 0, 10, 10],
    [5, 0, 15, 10],
    [10, 10, 20, 20],
    [25, 25, 35, 35],
], dtype=np.float64)
```

**Expected Output:**
- `iou` (shape `(3, 4)`, rounded to 4 decimals):
  ```
  [[1.    , 0.3333, 0.    , 0.    ],
   [0.1429, 0.3333, 0.1429, 0.    ],
   [0.    , 0.    , 0.    , 0.1429]]
  ```

**Constraints:**
- No Python loops.
- Use `np.maximum` / `np.minimum` broadcasting on `(M, 1, 2)` vs `(1, N, 2)`.
- Guard union division with `np.divide(..., out=np.zeros_like(inter), where=union > 0)`.

<details><summary>Hint</summary>
Top-left intersection: `np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])`. Bottom-right intersection: `np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])`. Clamp width/height with `np.maximum(..., 0.0)` before multiplying.
</details>

---

### Problem 7 (Medium) — Reproducible Stratified Train/Val Split (`default_rng`)

Implement a stratified train/validation split (`val_ratio=0.25`, `seed=42`) over `N=20` samples with imbalanced binary labels (`12` of class `0`, `8` of class `1`). Verify all deterministic invariants without assuming specific PCG64 draw values.

**Input:**
```python
import numpy as np

y = np.array([0] * 12 + [1] * 8, dtype=np.int64)
val_ratio = 0.25
seed = 42
```

**Expected Output (Deterministic Invariants):**
- `len(train_idx) == 15`, `len(val_idx) == 5`
- Disjoint and complete: `np.array_equal(np.sort(np.concatenate([train_idx, val_idx])), np.arange(20)) == True`
- Exact stratified counts:
  - `train`: `9` of class `0`, `6` of class `1`
  - `val`: `3` of class `0`, `2` of class `1`
- Reproducible: two runs with `seed=42` yield identical `train_idx` and `val_idx`.

**Constraints:**
- Use `np.random.default_rng(seed)`.
- Iterating over the **unique class IDs** (`for c in np.unique(y):`) is allowed; do NOT loop over individual samples.
- No `sklearn`.

<details><summary>Hint</summary>
For each class `c`, collect `cls_idx = np.flatnonzero(y == c)`, permute with `rng.permutation(cls_idx)`, slice the first `round(len(cls_idx) * val_ratio)` indices into `val_parts` and the rest into `train_parts`, then concatenate once.
</details>

---

### Problem 8 (Advanced) — Vectorized Greedy Non-Maximum Suppression (NMS)

Implement greedy Non-Maximum Suppression (NMS) in `[x1, y1, x2, y2]` format with `iou_threshold=0.5`. Keep the highest-scoring box at each step and suppress all remaining candidates whose IoU with it is **strictly greater than** `iou_threshold` (`> 0.5`).

**Input:**
```python
import numpy as np

boxes = np.array([
    [0, 0, 10, 10],
    [1, 1, 11, 11],
    [2, 2, 12, 12],
    [20, 20, 30, 30],
    [21, 20, 31, 30],
], dtype=np.float64)
scores = np.array([0.90, 0.85, 0.60, 0.95, 0.75], dtype=np.float64)
iou_threshold = 0.5
```

**Expected Output:**
- `kept_indices`: `[3, 0, 2]` (scores `[0.95, 0.9, 0.6]`)
- Why:
  - Box `3` (`0.95`) suppresses box `4` (`IoU = 0.8182 > 0.5`).
  - Box `0` (`0.90`) suppresses box `1` (`IoU = 0.6807 > 0.5`), but **keeps** box `2` (`IoU = 0.4706 <= 0.5`).

**Constraints:**
- Inside the outer greedy loop (which executes once per surviving box), compute IoU against **all remaining candidates in one vectorized step** (no inner loop over boxes!).
- Return indices referring back to the original `boxes` array in descending score order.

<details><summary>Hint</summary>
Start with `order = np.argsort(-scores)`. While `order.size > 0`: take `i = order[0]`, append `i`, compute vectorized IoU between `boxes[i]` and `boxes[order[1:]]`, and update `order = order[1:][ious <= iou_threshold]`.
</details>

---

### Problem 9 (Advanced) — ROC Curve & Exact ROC-AUC via `np.trapezoid` (NumPy 2.x)

Given binary labels `y_true` and predicted probability scores `y_score` (all distinct), compute the exact ROC curve coordinates `(fpr, tpr)` starting at `(0.0, 0.0)` and ending at `(1.0, 1.0)`, then compute ROC-AUC using **`np.trapezoid`** (NumPy 2.x). Cross-check against the exact Mann–Whitney U pairwise ranking probability.

**Input:**
```python
import numpy as np

y_true = np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=np.int64)
y_score = np.array([0.10, 0.25, 0.35, 0.45, 0.60, 0.75, 0.80, 0.95], dtype=np.float64)
```

**Expected Output:**
- `fpr`: `[0.0, 0.0, 0.25, 0.25, 0.25, 0.5, 0.5, 0.75, 1.0]`
- `tpr`: `[0.0, 0.25, 0.25, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0]`
- `auc = float(np.trapezoid(tpr, fpr))` → `0.75`
- Mann–Whitney U cross-check → `0.75`

**Constraints:**
- Use **`np.trapezoid(tpr, fpr)`** (NumPy 2.x — do NOT use removed/deprecated `np.trapz`!).
- No Python loops (use `np.argsort` + `np.cumsum`).

<details><summary>Hint</summary>
Sort descending by `y_score`: `y_sorted = y_true[np.argsort(-y_score)]`. Then `tps = np.cumsum(y_sorted)`, `fps = np.cumsum(1 - y_sorted)`. Prepend `0.0` with `np.concatenate([[0.0], ...])` before calling `np.trapezoid(tpr, fpr)`.
</details>

---

### Problem 10 (Advanced) — Batched k-NN Classification (`argpartition` + Vote Count)

Given training points `X_train (6, 2)`, binary labels `y_train (6,)`, and query points `X_test (3, 2)`, build a fully vectorized `k=3` nearest-neighbor classifier:
1. Compute the `(3, 6)` squared Euclidean distance matrix via broadcasting.
2. Find the `k=3` nearest neighbor indices per query using `np.argpartition`, sorted closest-first among those `k`.
3. Predict the majority class per query without Python loops.

**Input:**
```python
import numpy as np

X_train = np.array([
    [0.0, 0.0],
    [1.0, 0.0],
    [0.0, 1.0],
    [5.0, 5.0],
    [6.0, 5.0],
    [5.0, 6.0],
], dtype=np.float64)
y_train = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
X_test = np.array([
    [0.5, 0.5],
    [4.5, 5.0],
    [2.5, 2.5],
], dtype=np.float64)
k = 3
```

**Expected Output:**
- `dist2` (shape `(3, 6)`):
  ```
  [[ 0.5 ,  0.5 ,  0.5 , 40.5 , 50.5 , 50.5 ],
   [45.25, 37.25, 36.25,  0.25,  2.25,  1.25],
   [12.5 ,  8.5 ,  8.5 , 12.5 , 18.5 , 18.5 ]]
  ```
- Sorted top-3 neighbor indices per query (shape `(3, 3)`):
  - Query 0: `[0, 1, 2]` (all distance `0.5`)
  - Query 1: `[3, 5, 4]` (distances `0.25, 1.25, 2.25`)
  - Query 2: `[1, 2, 0]` (distances `8.5, 8.5, 12.5`)
- Predicted classes (shape `(3,)`): `[0, 1, 0]`

**Constraints:**
- No Python loops.
- Use `np.argpartition` (O(N) average!) followed by sorting only the `k` selected distances.
- Vectorized majority vote via one-hot encoding (`np.eye(n_classes)[nn_labels].sum(axis=1).argmax(axis=1)`).

<details><summary>Hint</summary>
`cand = np.argpartition(dist2, k, axis=1)[:, :k]`, gather `cand_d = np.take_along_axis(dist2, cand, axis=1)`, sort locally with `local_ord = np.argsort(cand_d, axis=1)`, and gather `nn_idx = np.take_along_axis(cand, local_ord, axis=1)`.
</details>

---

[← Previous: Day 09](./day_09.md) | [Check Solutions](./solutions/day_10_solutions.md) | [Next: Day 11 →](./day_11.md)
