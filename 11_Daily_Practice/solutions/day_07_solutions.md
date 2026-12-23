# Day 07 — Solutions (Boolean Masking, Fancy Indexing, `where`, `isin`, `sort`, `argsort` & `searchsorted`)

> **Environment:** `pip install numpy>=2.0`

---

### Solution 1 — Confidence Threshold Detection Filtering

```python
import numpy as np

boxes = np.array([
    [10, 20, 50, 60],
    [5, 5, 25, 25],
    [30, 40, 90, 100],
    [0, 0, 15, 15],
    [60, 10, 120, 70],
    [12, 18, 44, 50],
], dtype=np.int32)  # (6, 4)
classes = np.array([1, 0, 2, 1, 2, 0], dtype=np.int64)           # (6,)
scores = np.array([0.85, 0.42, 0.50, 0.18, 0.93, 0.49], dtype=np.float32)  # (6,)

mask = scores >= 0.50                     # (6,) bool
kept_idx = np.flatnonzero(mask)           # (3,) int64
kept_boxes = boxes[mask]                  # (3, 4) int32
kept_classes = classes[mask]              # (3,) int64
kept_scores = scores[mask]                # (3,) float32

print("count:", len(kept_idx), "kept_idx:", kept_idx)
print("kept_classes:", kept_classes)
print("kept_scores:", kept_scores)
print("kept_boxes:\n", kept_boxes)
```

**Output:**
```text
count: 3 kept_idx: [0 2 4]
kept_classes: [1 2 2]
kept_scores: [0.85 0.5  0.93]
kept_boxes:
 [[ 10  20  50  60]
 [ 30  40  90 100]
 [ 60  10 120  70]]
```

**Explanation:** Computing `mask` once avoids evaluating the threshold comparison three times and guarantees identical row alignment across boxes, classes, and scores.
**Memory/Speed Takeaway:** Boolean indexing returns newly allocated contiguous copies, which is ideal after aggressive filtering (e.g., keeping 3 of 10,000 anchor boxes) so downstream NMS reads tightly packed memory.

---

### Solution 2 — Outlier Clipping & Sentinel Replacement

```python
import numpy as np

raw = np.array([1.2, -999.0, 4.7, -3.5, 0.0, 3.0, -999.0, -0.8, 5.1, -2.9], dtype=np.float64)  # (10,)

cleaned = np.where(raw == -999.0, np.nan, np.clip(raw, -3.0, 3.0))  # (10,) float64
valid_mean = float(np.nanmean(cleaned))

print("cleaned:", cleaned)
print("valid_mean:", round(valid_mean, 4))
print("raw[1] untouched:", raw[1])
```

**Output:**
```text
cleaned: [ 1.2  nan  3.  -3.   0.   3.   nan -0.8  3.  -2.9]
valid_mean: 0.4375
raw[1] untouched: -999.0
```

**Explanation:** `np.clip` returns a new array clamping spikes into `[-3.0, 3.0]`, and `np.where` swaps the `-999.0` sentinels to `np.nan` so `np.nanmean` ignores missing values.
**Memory/Speed Takeaway:** To avoid the extra allocation on massive arrays, you can do `cleaned = raw.copy()` followed by `np.clip(cleaned, -3.0, 3.0, out=cleaned)` and `cleaned[raw == -999.0] = np.nan`.

---

### Solution 3 — Class-Subset Filtering with `np.isin` (NumPy 2.x)

```python
import numpy as np

labels = np.array([1, 2, 4, 7, 5, 2, 0, 8, 7, 3], dtype=np.int64)  # (10,)
allowed = np.array([2, 5, 7], dtype=np.int64)                       # (3,)

mask = np.isin(labels, allowed)                 # (10,) bool
kept_idx = np.flatnonzero(mask)                 # (5,)
kept_labels = labels[mask]                      # (5,)
excluded_count = int(np.count_nonzero(~mask))

print("kept_idx:", kept_idx)
print("kept_labels:", kept_labels)
print("excluded_count:", excluded_count)
```

**Output:**
```text
kept_idx: [1 3 4 5 8]
kept_labels: [2 7 5 2 7]
excluded_count: 5
```

**Explanation:** `np.isin` is the NumPy 2.x replacement for removed/deprecated `np.in1d` and preserves N-D input shapes automatically.
**Memory/Speed Takeaway:** For small integer ranges (`0..1000`), a boolean lookup table `lut = np.zeros(max_id + 1, dtype=bool); lut[allowed] = True; mask = lut[labels]` runs in O(N) instead of `np.isin`'s sort/search overhead.

---

### Solution 4 — Sparse Category-ID Remapping via Lookup Table

```python
import numpy as np

raw_ids = np.array([17, 1, 42, 3, 1, 99, 17, 42], dtype=np.int64)  # (8,)
src_ids = np.array([1, 3, 17, 42], dtype=np.int64)                  # (4,)
dst_ids = np.array([0, 1, 2, 3], dtype=np.int64)                    # (4,)

lut_size = int(max(raw_ids.max(), src_ids.max())) + 1
lut = np.full(lut_size, -1, dtype=np.int64)  # (100,)
lut[src_ids] = dst_ids
mapped = lut[raw_ids]                        # (8,)

print("mapped:", mapped, "dtype:", mapped.dtype)
```

**Output:**
```text
mapped: [ 2  0  3  1  0 -1  2  3] dtype: int64
```

**Explanation:** Fancy indexing into a dense LUT replaces arbitrary dict lookups with a single vectorized memory gather, automatically mapping every unmapped ID (like `99`) to `-1`.
**Memory/Speed Takeaway:** O(N) gather with tiny L1-resident LUT — often 50–100× faster than Python dict comprehension on millions of segmentation mask pixels. (If IDs are huge/sparse like 64-bit hashes, use `np.searchsorted` on sorted `src_ids` instead.)

---

### Solution 5 — Exact Top-K Predictions per Row (`argsort` + `take_along_axis`)

```python
import numpy as np

probs = np.array([
    [0.05, 0.30, 0.10, 0.45, 0.08, 0.02],
    [0.60, 0.05, 0.25, 0.03, 0.04, 0.03],
    [0.10, 0.12, 0.08, 0.15, 0.50, 0.05],
], dtype=np.float64)  # (3, 6)
k = 2

top2_idx = np.argsort(-probs, axis=1)[:, :k]          # (3, 2) int64
top2_val = np.take_along_axis(probs, top2_idx, axis=1)  # (3, 2) float64

print("top2_idx:\n", top2_idx)
print("top2_val:\n", top2_val)
```

**Output:**
```text
top2_idx:
 [[3 1]
 [0 2]
 [4 3]]
top2_val:
 [[0.45 0.3 ]
 [0.6  0.25]
 [0.5  0.15]]
```

**Explanation:** Negating `probs` turns ascending `np.argsort` into descending order. `np.take_along_axis` gathers per-row indices cleanly across any number of dimensions.
**Memory/Speed Takeaway:** For small class counts (`C <= 1000`), `argsort` is simple and fast. For large LLM vocabularies (`V = 50_000`), use `np.argpartition(-probs, k, axis=1)[:, :k]` (O(V) average) and sort only the `k` candidates.

---

### Solution 6 — Ground-Truth Probability Gathering, Cross-Entropy & Margin Analysis

```python
import numpy as np

probs = np.array([
    [0.10, 0.70, 0.15, 0.05],
    [0.60, 0.20, 0.10, 0.10],
    [0.05, 0.15, 0.20, 0.60],
    [0.35, 0.40, 0.15, 0.10],
    [0.05, 0.05, 0.80, 0.10],
], dtype=np.float64)  # (5, 4)
y_true = np.array([1, 0, 3, 0, 2], dtype=np.int64)  # (5,)

rows = np.arange(probs.shape[0])          # (5,)
p_true = probs[rows, y_true]              # (5,)
ce_loss = float(-np.mean(np.log(p_true)))

wrong = probs.copy()                      # (5, 4) protect original
wrong[rows, y_true] = -np.inf
margins = p_true - wrong.max(axis=1)      # (5,)

print("p_true:", p_true)
print("ce_loss:", round(ce_loss, 6))
print("margins:", np.round(margins, 4))
```

**Output:**
```text
p_true: [0.7  0.6  0.6  0.35 0.8 ]
ce_loss: 0.530258
margins: [ 0.55  0.4   0.4  -0.05  0.7 ]
```

**Explanation:** Paired integer indexing `probs[rows, y_true]` extracts one element per row. Masking out the true class with `-np.inf` on a copy guarantees `wrong.max(axis=1)` always returns the highest competing class score.
**Memory/Speed Takeaway:** In production loss functions, guard against `log(0)` using `np.clip(p_true, 1e-12, 1.0)` or compute directly from logits via `log_softmax` (Day 10).

---

### Solution 7 — Calibration Bin Assignment with `np.searchsorted`

```python
import numpy as np

confs = np.array([0.00, 0.12, 0.25, 0.30, 0.49, 0.50, 0.68, 0.75, 0.82, 0.91, 0.99, 1.00], dtype=np.float64)  # (12,)
edges = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)  # (5,)

n_bins = len(edges) - 1
bin_ids = np.clip(np.searchsorted(edges, confs, side="right") - 1, 0, n_bins - 1)  # (12,) int64
bin_counts = np.bincount(bin_ids, minlength=n_bins)                                 # (4,) int64

print("bin_ids:", bin_ids)
print("bin_counts:", bin_counts)
```

**Output:**
```text
bin_ids: [0 0 1 1 1 2 2 3 3 3 3 3]
bin_counts: [2 3 2 5]
```

**Explanation:** With `side="right"`, `searchsorted` returns the index strictly after equal edge values, so subtracting `1` places `0.25` in bin `1`, `0.50` in bin `2`, and `0.75` in bin `3`. Clipping clamps `1.00` (which maps to `4`) into bin `3`.
**Memory/Speed Takeaway:** O(N log B) vectorized binary search with O(N) `bincount` — ideal for computing Expected Calibration Error (ECE) over millions of predictions.

---

### Solution 8 — Multi-Key Detection Ranking with `np.lexsort`

```python
import numpy as np

class_ids = np.array([2, 0, 1, 0, 2, 1, 0, 1], dtype=np.int64)                    # (8,)
scores = np.array([0.70, 0.85, 0.60, 0.92, 0.95, 0.60, 0.40, 0.88], dtype=np.float64)  # (8,)

order = np.lexsort((-scores, class_ids))  # (8,) primary=class_ids asc, secondary=scores desc

print("order:", order)
print("sorted class_ids:", class_ids[order])
print("sorted scores:", scores[order])
```

**Output:**
```text
order: [3 1 6 7 2 5 4 0]
sorted class_ids: [0 0 0 1 1 1 2 2]
sorted scores: [0.92 0.85 0.4  0.88 0.6  0.6  0.95 0.7 ]
```

**Explanation:** `np.lexsort((secondary, primary))` sorts stably from right to left, placing `class_ids` ascending as primary key and `-scores` ascending (= `scores` descending) as tie-breaker.
**Memory/Speed Takeaway:** Operates directly on primitive typed columns with zero Python tuple construction (`zip`/`sorted`).

---

### Solution 9 — Masked In-Place Update, Chained-Indexing Pitfall & Coordinate Extraction

```python
import numpy as np

mat = np.array([
    [1.0, 2.0, -1.0, 3.0],
    [0.5, -2.0, 4.0, 1.5],
    [2.5, 0.0, 1.0, -0.5],
    [-3.0, 1.2, 2.8, 0.4],
], dtype=np.float64)  # (4, 4)
pad_mask = np.array([
    [False, False, True, True],
    [False, False, False, True],
    [False, False, False, False],
    [False, True, False, False],
], dtype=bool)  # (4, 4)

masked = mat.copy()          # (4, 4)
masked[pad_mask] = -1e9

broken = mat.copy()
broken[pad_mask][0] = -1e9   # modifies temporary copy, NOT broken!

coords = np.argwhere((~pad_mask) & (mat > 0))  # (8, 2) int64

print("masked[0,2], masked[1,1], masked[3,0]:", masked[0, 2], masked[1, 1], masked[3, 0])
print("broken[0,2] unchanged:", broken[0, 2])
print("coords count:", len(coords))
print("coords:", [tuple(int(v) for v in row) for row in coords])
```

**Output:**
```text
masked[0,2], masked[1,1], masked[3,0]: -1000000000.0 -2.0 -3.0
broken[0,2] unchanged: -1.0
coords count: 8
coords: [(0, 0), (0, 1), (1, 0), (1, 2), (2, 0), (2, 2), (3, 2), (3, 3)]
```

**Explanation:** `broken[pad_mask]` triggers a copy because boolean indexing produces non-strided selections; assigning `[0] = -1e9` mutates that temporary copy and discards it. Combining conditions into one mask `(~pad_mask) & (mat > 0)` applies both filters in one pass.
**Memory/Speed Takeaway:** Use `np.nonzero(cond)` (returns a tuple of 1D arrays) when you want to index straight back into an array (`mat[rows, cols]`), and `np.argwhere(cond)` when you need `(K, ndim)` coordinate pairs.

---

### Solution 10 — Token Deduplication, Reconstruction & Frequency Filtering

```python
import numpy as np

tokens = np.array([4, 7, 2, 4, 9, 2, 4, 1, 7, 3, 2, 9, 5, 4, 7], dtype=np.int64)  # (15,)
min_freq = 2

uniq, first_idx, inverse, counts = np.unique(
    tokens,
    return_index=True,
    return_inverse=True,
    return_counts=True,
)
frequent_tokens = uniq[counts >= min_freq]  # (4,)

print("uniq:", uniq)
print("first_idx:", first_idx)
print("counts:", counts)
print("inverse:", inverse)
print("reconstructed exact:", bool(np.array_equal(uniq[inverse], tokens)))
print("frequent_tokens:", frequent_tokens)
```

**Output:**
```text
uniq: [1 2 3 4 5 7 9]
first_idx: [ 7  2  9  0 12  1  4]
counts: [1 3 1 4 1 3 2]
inverse: [3 5 1 3 6 1 3 0 5 2 1 6 4 3 5]
reconstructed exact: True
frequent_tokens: [2 4 7 9]
```

**Explanation:** A single sort-based pass inside `np.unique` computes sorted unique values, earliest occurrence positions, reconstruction indices (`uniq[inverse] == tokens`), and exact frequencies simultaneously.
**Memory/Speed Takeaway:** Calling `np.unique` once with all flags is ~3–4× faster than calling it separately for counts and inverses, because it sorts the input only once.

---

[← Back to Day 07 Problems](../day_07.md) | [Next: Day 08 Solutions →](./day_08_solutions.md)
