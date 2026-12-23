# Day 07 — Boolean Masking, Fancy Indexing, `where`, `isin`, `sort`, `argsort` & `searchsorted`

> **Environment:** `pip install numpy>=2.0`

**Difficulty Mix:** 4 Easy / 4 Medium / 2 Advanced | **Focus:** Detection filtering, outlier clipping, top-k extraction, label remapping, calibration bins, multi-key sorting, masked updates, deduplication.

---

### Problem 1 (Easy) — Confidence Threshold Detection Filtering

An object detector outputs 6 candidate bounding boxes (`[x1, y1, x2, y2]`), predicted class IDs, and confidence scores. Keep only detections with `score >= 0.50` and report the kept indices, boxes, classes, scores, and count.

**Input:**
```python
import numpy as np

boxes = np.array([
    [10, 20, 50, 60],
    [5, 5, 25, 25],
    [30, 40, 90, 100],
    [0, 0, 15, 15],
    [60, 10, 120, 70],
    [12, 18, 44, 50],
], dtype=np.int32)
classes = np.array([1, 0, 2, 1, 2, 0], dtype=np.int64)
scores = np.array([0.85, 0.42, 0.50, 0.18, 0.93, 0.49], dtype=np.float32)
threshold = 0.50
```

**Expected Output:**
- Kept count: `3`
- Kept indices: `[0, 2, 4]`
- `kept_classes`: `[1, 2, 2]`
- `kept_scores`: `[0.85, 0.5, 0.93]`
- `kept_boxes.shape == (3, 4)` (first row `[10, 20, 50, 60]`, last row `[60, 10, 120, 70]`)

**Constraints:**
- No Python loops.
- Use a single boolean mask reused across `boxes`, `classes`, and `scores`.
- Preserve each array's original dtype.

<details><summary>Hint</summary>
Compute `mask = scores >= threshold` once, index all three arrays with `mask`, and use `np.flatnonzero(mask)` for the kept indices.
</details>

---

### Problem 2 (Easy) — Outlier Clipping & Sentinel Replacement

A telemetry stream encodes missing sensor values as `-999.0` and contains extreme spikes outside `[-3.0, 3.0]`. Produce a cleaned copy where `-999.0` becomes `np.nan` and all other values are clipped to `[-3.0, 3.0]`, without mutating `raw`. Compute the mean of valid readings.

**Input:**
```python
import numpy as np

raw = np.array([1.2, -999.0, 4.7, -3.5, 0.0, 3.0, -999.0, -0.8, 5.1, -2.9], dtype=np.float64)
```

**Expected Output:**
- `cleaned`: `[1.2, nan, 3.0, -3.0, 0.0, 3.0, nan, -0.8, 3.0, -2.9]`
- Valid mean (`np.nanmean(cleaned)`): `0.4375`
- `raw[1]` remains `-999.0` (unmodified!)

**Constraints:**
- No Python loops.
- Use `np.where` and `np.clip`.
- Do NOT mutate `raw` in place.

<details><summary>Hint</summary>
First clip a copy (or pass `np.clip(raw, -3.0, 3.0)` inside `np.where(raw == -999.0, np.nan, np.clip(raw, -3.0, 3.0))`).
</details>

---

### Problem 3 (Easy) — Class-Subset Filtering with `np.isin` (NumPy 2.x)

Filter a dataset's labels to retain only vehicle classes `[2, 5, 7]`. Return the kept indices, kept labels, and the count of excluded samples.

**Input:**
```python
import numpy as np

labels = np.array([1, 2, 4, 7, 5, 2, 0, 8, 7, 3], dtype=np.int64)
allowed = np.array([2, 5, 7], dtype=np.int64)
```

**Expected Output:**
- Kept indices: `[1, 3, 4, 5, 8]`
- Kept labels: `[2, 7, 5, 2, 7]`
- Excluded count: `5`

**Constraints:**
- Use **`np.isin`** (NumPy 2.x — do NOT use deprecated/removed `np.in1d`!).
- No Python loops or sets.

<details><summary>Hint</summary>
`mask = np.isin(labels, allowed)` preserves the shape of `labels`. Use `np.count_nonzero(np.isin(labels, allowed, invert=True))` or `int((~mask).sum())` for the excluded count.
</details>

---

### Problem 4 (Easy) — Sparse Category-ID Remapping via Lookup Table

COCO-style annotations use sparse category IDs (`1, 3, 17, 42`). Remap them to contiguous training IDs (`0, 1, 2, 3`), mapping any unknown category ID (e.g., `99`) to `-1`, using vectorized fancy indexing on a lookup table.

**Input:**
```python
import numpy as np

raw_ids = np.array([17, 1, 42, 3, 1, 99, 17, 42], dtype=np.int64)
src_ids = np.array([1, 3, 17, 42], dtype=np.int64)
dst_ids = np.array([0, 1, 2, 3], dtype=np.int64)
```

**Expected Output:**
- `mapped`: `[2, 0, 3, 1, 0, -1, 2, 3]` (shape `(8,)`, `int64`)

**Constraints:**
- No Python loops or dict lookups over `raw_ids`.
- Construct a dense 1D LUT filled with `-1`, populate `lut[src_ids] = dst_ids`, and index `lut[raw_ids]`.

<details><summary>Hint</summary>
Allocate `lut = np.full(max(raw_ids.max(), src_ids.max()) + 1, -1, dtype=np.int64)`. Then `lut[src_ids] = dst_ids` and `mapped = lut[raw_ids]`.
</details>

---

### Problem 5 (Medium) — Exact Top-K Predictions per Row (`argsort` + `take_along_axis`)

Given a `(3, 6)` matrix of predicted class probabilities (3 samples, 6 classes), extract the exact **Top-2** class indices and corresponding probabilities in descending order for every row.

**Input:**
```python
import numpy as np

probs = np.array([
    [0.05, 0.30, 0.10, 0.45, 0.08, 0.02],
    [0.60, 0.05, 0.25, 0.03, 0.04, 0.03],
    [0.10, 0.12, 0.08, 0.15, 0.50, 0.05],
], dtype=np.float64)
k = 2
```

**Expected Output:**
- `top2_idx` (shape `(3, 2)`, `int64`):
  ```
  [[3, 1],
   [0, 2],
   [4, 3]]
  ```
- `top2_val` (shape `(3, 2)`, `float64`):
  ```
  [[0.45, 0.3 ],
   [0.6 , 0.25],
   [0.5 , 0.15]]
  ```

**Constraints:**
- No Python loops.
- Use `np.argsort` + `np.take_along_axis` (works for arbitrary batch sizes!).
- Sort strictly descending per row.

<details><summary>Hint</summary>
Compute `top2_idx = np.argsort(-probs, axis=1)[:, :k]`, then gather values via `np.take_along_axis(probs, top2_idx, axis=1)`. For very large vocabularies (`V=50000`), `np.argpartition` finds the unsorted top-k in O(N) average time before sorting only those `k` entries.
</details>

---

### Problem 6 (Medium) — Ground-Truth Probability Gathering, Cross-Entropy & Margin Analysis

Given `(5, 4)` class probabilities and `(5,)` ground-truth class indices, extract `p_true` (probability assigned to the true class per sample), compute average cross-entropy loss `-mean(log(p_true))`, and compute each sample's classification margin `p_true - max_wrong_prob` (negative values indicate misclassified samples!).

**Input:**
```python
import numpy as np

probs = np.array([
    [0.10, 0.70, 0.15, 0.05],
    [0.60, 0.20, 0.10, 0.10],
    [0.05, 0.15, 0.20, 0.60],
    [0.35, 0.40, 0.15, 0.10],
    [0.05, 0.05, 0.80, 0.10],
], dtype=np.float64)
y_true = np.array([1, 0, 3, 0, 2], dtype=np.int64)
```

**Expected Output:**
- `p_true`: `[0.7, 0.6, 0.6, 0.35, 0.8]`
- Cross-entropy loss (rounded to 6 decimals): `0.530258`
- `margins` (rounded to 4 decimals): `[0.55, 0.4, 0.4, -0.05, 0.7]`
- Notice sample `3` has negative margin `-0.05` (misclassified: predicted class 1 with `0.40` vs true class 0 with `0.35`).

**Constraints:**
- No Python loops.
- Do NOT mutate `probs` when zeroing out the true class to find `max_wrong_prob`.
- Use paired integer fancy indexing `probs[row_idx, y_true]`.

<details><summary>Hint</summary>
Make `wrong = probs.copy()`, set `wrong[rows, y_true] = -np.inf` (or `0.0`), take `wrong.max(axis=1)`, and subtract from `p_true`.
</details>

---

### Problem 7 (Medium) — Calibration Bin Assignment with `np.searchsorted`

Bucket 12 model confidence scores into 4 equal-width calibration bins defined by sorted edges `[0.0, 0.25, 0.50, 0.75, 1.0]` (`[0.0, 0.25)`, `[0.25, 0.50)`, `[0.50, 0.75)`, `[0.75, 1.0]`). Ensure exact edge value `1.00` lands in bin `3` (not out-of-bounds bin `4`), and count samples per bin.

**Input:**
```python
import numpy as np

confs = np.array([0.00, 0.12, 0.25, 0.30, 0.49, 0.50, 0.68, 0.75, 0.82, 0.91, 0.99, 1.00], dtype=np.float64)
edges = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
```

**Expected Output:**
- `bin_ids` (shape `(12,)`, `int64`): `[0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3]`
- `bin_counts` (shape `(4,)`, `int64`): `[2, 3, 2, 5]`

**Constraints:**
- No Python loops and do NOT call `np.histogram` (use `np.searchsorted` directly for per-sample bin IDs).
- Use `np.clip` to clamp boundary values `0.0` / `1.0` and `np.bincount(..., minlength=4)` for counts.

<details><summary>Hint</summary>
`np.searchsorted(edges, confs, side="right") - 1` maps `[0.0, 0.25)` → `0`, `[0.25, 0.50)` → `1`, ..., and `1.00` → `4`. Clip to `[0, len(edges) - 2]`.
</details>

---

### Problem 8 (Medium) — Multi-Key Detection Ranking with `np.lexsort`

Rank 8 object detections by **`class_id` ascending**, breaking ties by **`score` descending** (keeping original relative order when both `class_id` and `score` tie).

**Input:**
```python
import numpy as np

class_ids = np.array([2, 0, 1, 0, 2, 1, 0, 1], dtype=np.int64)
scores = np.array([0.70, 0.85, 0.60, 0.92, 0.95, 0.60, 0.40, 0.88], dtype=np.float64)
```

**Expected Output:**
- `order`: `[3, 1, 6, 7, 2, 5, 4, 0]`
- `class_ids[order]`: `[0, 0, 0, 1, 1, 1, 2, 2]`
- `scores[order]`: `[0.92, 0.85, 0.4, 0.88, 0.6, 0.6, 0.95, 0.7]`
- Note stability: indices `2` and `5` both have `(class_id=1, score=0.60)`, and `2` stays before `5`.

**Constraints:**
- Use **`np.lexsort`** (single call — no Python `sorted` or loops).
- Remember `np.lexsort` reads keys **from last to first** (primary sort key goes last!).

<details><summary>Hint</summary>
Pass `(-scores, class_ids)` to `np.lexsort`: `class_ids` is the primary key (ascending) and `-scores` is the secondary key (descending). `np.lexsort` is guaranteed stable.
</details>

---

### Problem 9 (Advanced) — Masked In-Place Update, Chained-Indexing Pitfall & Coordinate Extraction

Given a `(4, 4)` attention/weight matrix `mat` and a boolean padding mask `pad_mask` (`True` = padded token), produce a copy where padded entries are replaced by `-1e9` (without affecting valid negative entries!). Then prove why chained boolean assignment fails silently on copies, and extract all `(row, col)` coordinates of **unmasked strictly positive** entries.

**Input:**
```python
import numpy as np

mat = np.array([
    [1.0, 2.0, -1.0, 3.0],
    [0.5, -2.0, 4.0, 1.5],
    [2.5, 0.0, 1.0, -0.5],
    [-3.0, 1.2, 2.8, 0.4],
], dtype=np.float64)
pad_mask = np.array([
    [False, False, True, True],
    [False, False, False, True],
    [False, False, False, False],
    [False, True, False, False],
], dtype=bool)
```

**Expected Output:**
- `masked[pad_mask]` are all `-1e9`; unmasked negative entries (e.g., `masked[1, 1] == -2.0`, `masked[3, 0] == -3.0`) remain unchanged.
- `broken = mat.copy(); broken[pad_mask][0] = -1e9` leaves `broken[0, 2] == -1.0` (silent no-op because `broken[pad_mask]` is a copy!).
- Unmasked strictly positive coordinates (`(~pad_mask) & (mat > 0)`), count `8`:
  ```
  [(0, 0), (0, 1), (1, 0), (1, 2), (2, 0), (2, 2), (3, 2), (3, 3)]
  ```

**Constraints:**
- No Python loops.
- Combine masks directly with `&` / `~` and use `np.argwhere` (or `np.nonzero`) for coordinates.
- Do NOT mutate `mat`.

<details><summary>Hint</summary>
Boolean indexing on the RHS (`broken[pad_mask]`) always returns a **copy**. Assigning into that temporary copy throws away the update. Always put a single combined boolean mask directly inside `arr[mask] = value`.
</details>

---

### Problem 10 (Advanced) — Token Deduplication, Reconstruction & Frequency Filtering

Given a `(15,)` array of predicted token IDs: (1) find sorted unique IDs, (2) first-occurrence indices, (3) occurrence counts, (4) inverse indices that reconstruct the original array (`unique[inverse] == tokens`), and (5) keep only frequent tokens appearing at least `2` times (in sorted order).

**Input:**
```python
import numpy as np

tokens = np.array([4, 7, 2, 4, 9, 2, 4, 1, 7, 3, 2, 9, 5, 4, 7], dtype=np.int64)
min_freq = 2
```

**Expected Output:**
- `uniq`: `[1, 2, 3, 4, 5, 7, 9]`
- `first_idx`: `[7, 2, 9, 0, 12, 1, 4]`
- `counts`: `[1, 3, 1, 4, 1, 3, 2]`
- `inverse`: `[3, 5, 1, 3, 6, 1, 3, 0, 5, 2, 1, 6, 4, 3, 5]`
- `np.array_equal(uniq[inverse], tokens)` → `True`
- `frequent_tokens` (`count >= 2`): `[2, 4, 7, 9]`

**Constraints:**
- Single call to `np.unique` with `return_index=True, return_inverse=True, return_counts=True`.
- No Python loops, `Counter`, or sets.

<details><summary>Hint</summary>
Unpack `uniq, first_idx, inverse, counts = np.unique(tokens, return_index=True, return_inverse=True, return_counts=True)`, then mask `uniq[counts >= min_freq]`.
</details>

---

[← Previous: Day 06](./day_06.md) | [Check Solutions](./solutions/day_07_solutions.md) | [Next: Day 08 →](./day_08.md)
