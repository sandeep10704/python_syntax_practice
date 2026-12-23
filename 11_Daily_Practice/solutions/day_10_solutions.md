# Day 10 — Solutions (Random `default_rng`, Vectorization & CV/ML Kernels)

> **Environment:** `pip install numpy>=2.0`

---

### Solution 1 — Reproducible `default_rng` Mini-Batch Shuffler

```python
import numpy as np

def make_batches(n_samples: int, batch_size: int, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)  # (n_samples,)
    return [perm[i:i + batch_size] for i in range(0, n_samples, batch_size)]

b1 = make_batches(10, 3, seed=42)
b2 = make_batches(10, 3, seed=42)
flat = np.concatenate(b1)  # (10,)

print("batch sizes:", [len(b) for b in b1])
print("reproducible:", all(np.array_equal(a, b) for a, b in zip(b1, b2)))
print("exact coverage 0..9:", bool(np.array_equal(np.sort(flat), np.arange(10))))
print("is shuffled:", not np.array_equal(flat, np.arange(10)))
```

**Output:**
```text
batch sizes: [3, 3, 3, 1]
reproducible: True
exact coverage 0..9: True
is shuffled: True
```

**Explanation:** `np.random.default_rng(seed)` instantiates an isolated PCG64 generator (never touching global state). Slicing `perm` returns zero-copy views for each batch.
**Memory/Speed Takeaway:** Passing a dedicated `rng` object per worker guarantees reproducible data loaders even under multithreading/multiprocessing.

---

### Solution 2 — Inverted Dropout Mask (Training vs Evaluation)

```python
import numpy as np

def inverted_dropout(
    x: np.ndarray,
    p_drop: float,
    training: bool,
    rng: np.random.Generator | None = None,
    keep_mask: np.ndarray | None = None,
) -> np.ndarray:
    if not training or p_drop == 0.0:
        return x
    keep_prob = 1.0 - p_drop
    if keep_mask is None:
        if rng is None:
            rng = np.random.default_rng()
        keep_mask = rng.random(x.shape) < keep_prob  # (4, 5) bool
    scale = x.dtype.type(1.0 / keep_prob)
    return np.where(keep_mask, x * scale, x.dtype.type(0.0))  # preserves float32

X = np.arange(1, 21, dtype=np.float32).reshape(4, 5)  # (4, 5) float32
p_drop = 0.25
rng = np.random.default_rng(42)
literal_mask = np.array([
    [True, False, True, True, False],
    [False, True, True, False, True],
    [True, True, False, True, True],
    [True, False, True, True, True],
], dtype=bool)

out_rand = inverted_dropout(X, p_drop, training=True, rng=rng)
out_eval = inverted_dropout(X, p_drop, training=False)
out_lit = inverted_dropout(X, p_drop, training=True, keep_mask=literal_mask)

nz = out_rand != 0.0
print("rand shape/dtype:", out_rand.shape, out_rand.dtype)
print("kept scaled ok:", bool(np.allclose(out_rand[nz], X[nz] / 0.75)))
print("eval matches X:", bool(np.array_equal(out_eval, X)))
print("literal mask out:\n", np.round(out_lit, 4))
print("literal mean:", round(float(out_lit.mean()), 4), "orig mean:", round(float(X.mean()), 4))
```

**Output:**
```text
rand shape/dtype: (4, 5) float32
kept scaled ok: True
eval matches X: True
literal mask out:
 [[ 1.3333  0.      4.      5.3333  0.    ]
 [ 0.      9.3333 10.6667  0.     13.3333]
 [14.6667 16.      0.     18.6667 20.    ]
 [21.3333  0.     24.     25.3333 26.6667]]
literal mean: 10.5333 orig mean: 10.5
```

**Explanation:** Inverted dropout divides surviving activations by `1 - p_drop` during training so expected activation magnitude stays invariant and **no scaling is needed at inference time**.
**Memory/Speed Takeaway:** Casting the scalar multiplier via `x.dtype.type(...)` prevents `np.where` from promoting `float32` to `float64` (important when mixing with NumPy scalars).

---

### Solution 3 — Numerically Stable Sigmoid & Binary Cross-Entropy with Logits

```python
import numpy as np

def stable_sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out

def bce_with_logits(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))

logits = np.array([-1000.0, -2.0, 0.0, 2.0, 1000.0], dtype=np.float64)  # (5,)
targets = np.array([0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)          # (5,)

sig = stable_sigmoid(logits)           # (5,)
bce = bce_with_logits(logits, targets) # (5,)

print("sigmoid:", np.round(sig, 6))
print("bce:", np.round(bce, 6))
print("mean bce:", round(float(bce.mean()), 6))
print("finite:", bool(np.all(np.isfinite(sig)) and np.all(np.isfinite(bce))))
```

**Output:**
```text
sigmoid: [0.       0.119203 0.5      0.880797 1.      ]
bce: [0.       0.126928 0.693147 0.126928 0.      ]
mean bce: 0.189401
finite: True
```

**Explanation:** Splitting on `pos = z >= 0` guarantees `np.exp` only ever receives non-positive exponents (`<= 0`), eliminating overflow warnings entirely. Likewise, `-np.abs(z) <= 0` keeps `bce_with_logits` exact and finite for arbitrarily large logits.
**Memory/Speed Takeaway:** Avoid computing `np.log(sigmoid(z))` separately — fusing sigmoid + log into `bce_with_logits` removes catastrophic cancellation near `0` and `1`.

---

### Solution 4 — Numerically Stable Row-Wise Softmax & Log-Softmax

```python
import numpy as np

def stable_softmax(Z: np.ndarray, axis: int = -1) -> np.ndarray:
    shift = Z - Z.max(axis=axis, keepdims=True)         # (3, 4) <= 0 everywhere
    exp_z = np.exp(shift)                               # (3, 4) in (0, 1]
    return exp_z / exp_z.sum(axis=axis, keepdims=True)  # (3, 4)

def stable_log_softmax(Z: np.ndarray, axis: int = -1) -> np.ndarray:
    shift = Z - Z.max(axis=axis, keepdims=True)                      # (3, 4)
    lse = np.log(np.exp(shift).sum(axis=axis, keepdims=True))        # (3, 1)
    return shift - lse                                               # (3, 4)

Z = np.array([
    [1000.0, 1001.0, 1002.0, 999.0],
    [-1000.0, -999.0, -1001.0, -1000.0],
    [0.0, 0.0, 0.0, 0.0],
], dtype=np.float64)  # (3, 4)

sm = stable_softmax(Z)
lsm = stable_log_softmax(Z)

print("softmax:\n", np.round(sm, 4))
print("log_softmax:\n", np.round(lsm, 4))
print("rows sum to 1:", bool(np.allclose(sm.sum(axis=-1), 1.0)))
print("exp(lsm) == sm:", bool(np.allclose(np.exp(lsm), sm)))
```

**Output:**
```text
softmax:
 [[0.0871 0.2369 0.6439 0.0321]
 [0.1966 0.5344 0.0723 0.1966]
 [0.25   0.25   0.25   0.25  ]]
log_softmax:
 [[-2.4402 -1.4402 -0.4402 -3.4402]
 [-1.6265 -0.6265 -2.6265 -1.6265]
 [-1.3863 -1.3863 -1.3863 -1.3863]]
rows sum to 1: True
exp(lsm) == sm: True
```

**Explanation:** Subtracting the row maximum leaves softmax unchanged mathematically (shift invariance) while clamping the largest exponent to `0` (`exp(0) == 1`).
**Memory/Speed Takeaway:** In cross-entropy loss training, compute `log_softmax` directly rather than `np.log(softmax(Z))` to prevent underflow to `-inf`.

---

### Solution 5 — Vectorized Confusion Matrix & Macro-F1 via `np.bincount`

```python
import numpy as np

y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)  # (12,)
y_pred = np.array([0, 0, 1, 0, 1, 1, 2, 0, 2, 2, 2, 1], dtype=np.int64)  # (12,)
n_classes = 3

cm = np.bincount(
    y_true * n_classes + y_pred,
    minlength=n_classes ** 2,
).reshape(n_classes, n_classes)  # (3, 3)

tp = np.diag(cm).astype(np.float64)
support = cm.sum(axis=1)
pred_sum = cm.sum(axis=0)
precision = np.divide(tp, pred_sum, out=np.zeros_like(tp), where=pred_sum > 0)
recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
f1 = np.divide(2.0 * precision * recall, precision + recall,
               out=np.zeros_like(tp), where=(precision + recall) > 0)
accuracy = float(tp.sum() / cm.sum())
macro_f1 = float(f1.mean())

print("cm:\n", cm)
print("accuracy:", round(accuracy, 4))
print("precision:", np.round(precision, 4), "recall:", np.round(recall, 4))
print("f1:", np.round(f1, 4), "macro_f1:", round(macro_f1, 4))
```

**Output:**
```text
cm:
 [[3 1 0]
 [1 2 1]
 [0 1 3]]
accuracy: 0.6667
precision: [0.75 0.5  0.75] recall: [0.75 0.5  0.75]
f1: [0.75 0.5  0.75] macro_f1: 0.6667
```

**Explanation:** Encoding each `(y_true, y_pred)` pair as `y_true * C + y_pred` lets `np.bincount` tabulate the entire confusion matrix in a single O(N) C pass.
**Memory/Speed Takeaway:** ~20–50× faster than Python loops or `pd.crosstab` on multi-million-pixel semantic segmentation masks.

---

### Solution 6 — Vectorized Pairwise Bounding-Box IoU Matrix

```python
import numpy as np

def pairwise_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    tl = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])  # (M, N, 2)
    br = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])  # (M, N, 2)
    wh = np.maximum(br - tl, 0.0)                                # (M, N, 2)
    inter = wh[..., 0] * wh[..., 1]                              # (M, N)

    area_a = np.maximum(boxes_a[:, 2] - boxes_a[:, 0], 0.0) * np.maximum(boxes_a[:, 3] - boxes_a[:, 1], 0.0)  # (M,)
    area_b = np.maximum(boxes_b[:, 2] - boxes_b[:, 0], 0.0) * np.maximum(boxes_b[:, 3] - boxes_b[:, 1], 0.0)  # (N,)
    union = area_a[:, None] + area_b[None, :] - inter            # (M, N)
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=np.float64), where=union > 0)

boxes_a = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]], dtype=np.float64)            # (3, 4)
boxes_b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [10, 10, 20, 20], [25, 25, 35, 35]], dtype=np.float64)  # (4, 4)

iou = pairwise_iou(boxes_a, boxes_b)  # (3, 4)
print("iou:\n", np.round(iou, 4))
```

**Output:**
```text
iou:
 [[1.     0.3333 0.     0.    ]
 [0.1429 0.3333 0.1429 0.    ]
 [0.     0.     0.     0.1429]]
```

**Explanation:** Broadcasting `(M, 1, 2)` vs `(1, N, 2)` computes every intersection rectangle at once. Clamping `br - tl` at `0.0` cleanly zeros out touching/disjoint pairs (e.g., `(0, 2)` touching at `(10, 10)`).
**Memory/Speed Takeaway:** Core building block for anchor matching in YOLO/Faster R-CNN and mAP evaluation — computes thousands of box pairs in microseconds.

---

### Solution 7 — Reproducible Stratified Train/Val Split (`default_rng`)

```python
import numpy as np

def stratified_split(y: np.ndarray, val_ratio: float = 0.25, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_parts, val_parts = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_val = int(round(len(idx) * val_ratio))
        val_parts.append(idx[:n_val])
        train_parts.append(idx[n_val:])
    return np.concatenate(train_parts), np.concatenate(val_parts)

y = np.array([0] * 12 + [1] * 8, dtype=np.int64)  # (20,)
tr1, va1 = stratified_split(y, val_ratio=0.25, seed=42)
tr2, va2 = stratified_split(y, val_ratio=0.25, seed=42)

print("sizes (train, val):", len(tr1), len(va1))
print("complete & disjoint:", bool(np.array_equal(np.sort(np.concatenate([tr1, va1])), np.arange(len(y)))))
print("train class counts:", np.bincount(y[tr1], minlength=2))
print("val class counts:", np.bincount(y[va1], minlength=2))
print("reproducible:", bool(np.array_equal(tr1, tr2) and np.array_equal(va1, va2)))
```

**Output:**
```text
sizes (train, val): 15 5
complete & disjoint: True
train class counts: [9 6]
val class counts: [3 2]
reproducible: True
```

**Explanation:** Shuffling inside each class independently preserves exact class proportions (`60% / 40%`) in both splits.
**Memory/Speed Takeaway:** Collecting per-class slices in lists and calling `np.concatenate` once avoids repeated O(N) array copies. (Optionally shuffle `train_idx` once after concatenation so mini-batches aren't grouped by class.)

---

### Solution 8 — Vectorized Greedy Non-Maximum Suppression (NMS)

```python
import numpy as np

def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> np.ndarray:
    areas = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0) * np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)  # (N,)
    order = np.argsort(-scores)  # (N,) descending score
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        tl = np.maximum(boxes[i, :2], boxes[rest, :2])      # (R, 2)
        br = np.minimum(boxes[i, 2:], boxes[rest, 2:])      # (R, 2)
        wh = np.maximum(br - tl, 0.0)                       # (R, 2)
        inter = wh[:, 0] * wh[:, 1]                         # (R,)
        union = areas[i] + areas[rest] - inter              # (R,)
        ious = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[ious <= iou_threshold]

    return np.array(keep, dtype=np.int64)

boxes = np.array([
    [0, 0, 10, 10],
    [1, 1, 11, 11],
    [2, 2, 12, 12],
    [20, 20, 30, 30],
    [21, 20, 31, 30],
], dtype=np.float64)  # (5, 4)
scores = np.array([0.90, 0.85, 0.60, 0.95, 0.75], dtype=np.float64)  # (5,)

kept = nms(boxes, scores, iou_threshold=0.5)
print("kept indices:", kept)
print("kept scores:", scores[kept])
```

**Output:**
```text
kept indices: [3 0 2]
kept scores: [0.95 0.9  0.6 ]
```

**Explanation:** Precomputing `areas` once avoids recomputing box areas on every step. Each iteration compares the current highest-scoring survivor against all remaining candidates in one vectorized pass and keeps only those with `IoU <= 0.5`.
**Memory/Speed Takeaway:** Shrinking `order` aggressively at each iteration avoids the O(N²) memory footprint of materializing a full `(N, N)` IoU matrix when `N = 10_000`.

---

### Solution 9 — ROC Curve & Exact ROC-AUC via `np.trapezoid` (NumPy 2.x)

```python
import numpy as np

y_true = np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=np.int64)                            # (8,)
y_score = np.array([0.10, 0.25, 0.35, 0.45, 0.60, 0.75, 0.80, 0.95], dtype=np.float64) # (8,)

desc_idx = np.argsort(-y_score)
y_sorted = y_true[desc_idx]                      # (8,)
n_pos = int(y_true.sum())
n_neg = int(len(y_true) - n_pos)

tpr = np.concatenate([[0.0], np.cumsum(y_sorted) / n_pos])        # (9,)
fpr = np.concatenate([[0.0], np.cumsum(1 - y_sorted) / n_neg])    # (9,)
auc = float(np.trapezoid(tpr, fpr))                               # NumPy 2.x (not trapz!)

pos_s = y_score[y_true == 1][:, None]  # (P, 1)
neg_s = y_score[y_true == 0][None, :]  # (1, N)
mwu = float(np.mean((pos_s > neg_s) + 0.5 * (pos_s == neg_s)))

print("fpr:", fpr)
print("tpr:", tpr)
print("auc (trapezoid):", auc, "mwu:", mwu)
```

**Output:**
```text
fpr: [0.   0.   0.25 0.25 0.25 0.5  0.5  0.75 1.  ]
tpr: [0.   0.25 0.25 0.5  0.75 0.75 1.   1.   1.  ]
auc (trapezoid): 0.75 mwu: 0.75
```

**Explanation:** `np.trapezoid(tpr, fpr)` is the NumPy 2.x API replacing deprecated/removed `np.trapz`. For tied scores in production data, filter indices to the last occurrence of each distinct score threshold (`np.r_[np.where(np.diff(y_score[desc_idx]))[0], len(y_sorted) - 1]`) so ties produce diagonal steps matching Mann–Whitney U.
**Memory/Speed Takeaway:** Sort + `cumsum` + `np.trapezoid` runs in O(N log N) time and O(N) memory, versus O(P × N) for the pairwise Mann–Whitney U cross-check.

---

### Solution 10 — Batched k-NN Classification (`argpartition` + Vote Count)

```python
import numpy as np

X_train = np.array([
    [0.0, 0.0],
    [1.0, 0.0],
    [0.0, 1.0],
    [5.0, 5.0],
    [6.0, 5.0],
    [5.0, 6.0],
], dtype=np.float64)  # (6, 2)
y_train = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)  # (6,)
X_test = np.array([
    [0.5, 0.5],
    [4.5, 5.0],
    [2.5, 2.5],
], dtype=np.float64)  # (3, 2)
k = 3
n_classes = int(y_train.max()) + 1

dist2 = np.sum((X_test[:, None, :] - X_train[None, :, :]) ** 2, axis=-1)  # (3, 6)
cand = np.argpartition(dist2, k, axis=1)[:, :k]                           # (3, 3) unsorted top-k
cand_d = np.take_along_axis(dist2, cand, axis=1)                          # (3, 3)
local_ord = np.argsort(cand_d, axis=1)                                    # (3, 3)
nn_idx = np.take_along_axis(cand, local_ord, axis=1)                      # (3, 3) closest-first

nn_labels = y_train[nn_idx]                                               # (3, 3)
votes = np.eye(n_classes, dtype=np.int64)[nn_labels].sum(axis=1)          # (3, 2)
preds = votes.argmax(axis=1)                                              # (3,)

print("dist2:\n", dist2)
print("nn_idx:\n", nn_idx)
print("preds:", preds)
```

**Output:**
```text
dist2:
 [[ 0.5   0.5   0.5  40.5  50.5  50.5 ]
 [45.25 37.25 36.25  0.25  2.25  1.25]
 [12.5   8.5   8.5  12.5  18.5  18.5 ]]
nn_idx:
 [[0 1 2]
 [3 5 4]
 [1 2 0]]
preds: [0 1 0]
```

**Explanation:** `np.argpartition` selects the `k` smallest distances per query without sorting all `N` training points, and one-hot encoding (`np.eye(C)[nn_labels].sum(axis=1)`) tallies votes cleanly across the entire batch in one step.
**Memory/Speed Takeaway:** Using squared distances avoids `sqrt` (monotonic transform preserves exact neighbor ordering!). For massive `N`, swap broadcasting for the BLAS expanded identity `||a||² + ||b||² - 2 a·b` (Day 08).

---

[← Back to Day 10 Problems](../day_10.md) | [Next: Day 11 Solutions →](./day_11_solutions.md)
