# Day 06 — NumPy Array Creation, Dtypes, Shapes, Views vs Copies & Basic Slicing

> **Environment:** `pip install numpy>=2.0`

**Difficulty Mix:** 4 Easy / 4 Medium / 2 Advanced | **Focus:** Image batches, memory budgets, NEP 50 scalar promotion, ROI crops, flips, BGR↔RGB, views vs copies, zero-allocation buffers.

---

### Problem 1 (Easy) — Zero-Copy Conversion & Batch Memory Budget

You are preparing a video-frame batch tensor of shape `(16, 224, 224, 3)` (`B, H, W, C`) and need to calculate its exact memory footprint in `uint8`, `float16`, and `float32` before deciding batch size on a GPU/CPU worker. You also need to verify zero-copy conversion rules in NumPy 2.x.

**Input:**
```python
import numpy as np

shape = (16, 224, 224, 3)
n_elem = int(np.prod(shape))
base_f32 = np.zeros((2, 3), dtype=np.float32)
base_u8 = np.zeros((2, 3), dtype=np.uint8)
```

**Expected Output:**
- Element count: `2408448`
- `uint8`: `2408448` bytes (`2.2969` MiB)
- `float16`: `4816896` bytes (`4.5938` MiB)
- `float32`: `9633792` bytes (`9.1875` MiB)
- `np.shares_memory(base_f32, np.asarray(base_f32, dtype=np.float32))` → `True`
- `np.array(base_u8, dtype=np.float32, copy=False)` raises `ValueError`

**Constraints:**
- Use `np.dtype(...).itemsize` (do not hardcode byte sizes or allocate the 9 MiB array just to measure it).
- Use NumPy 2.x `copy=False` semantics to trigger and catch `ValueError`.
- No Python loops over array elements.

<details><summary>Hint</summary>
Multiply `n_elem` by `np.dtype(dt).itemsize` and divide by `1024 ** 2` for MiB. In NumPy 2.0+, `np.array(x, dtype=..., copy=False)` raises `ValueError` whenever a copy is strictly required.
</details>

---

### Problem 2 (Easy) — Warmup + Log-Spaced Learning-Rate Schedule Grid

Build a two-phase learning-rate schedule for training a vision backbone: a linear warmup of 5 points from `0.0` to `1e-3` (inclusive), followed by a logarithmically spaced decay of 5 points from `1e-3` (`10**-3`) down to `1e-5` (`10**-5`) (inclusive).

**Input:**
```python
import numpy as np

lr_min_warmup = 0.0
lr_peak = 1e-3
lr_final = 1e-5
n_warmup = 5
n_decay = 5
```

**Expected Output:**
- `warmup` (shape `(5,)`, `float64`): `[0.0, 0.00025, 0.0005, 0.00075, 0.001]`
- `decay` (shape `(5,)`, `float64`, rounded to 6 decimals): `[0.001, 0.000316, 0.0001, 3.2e-05, 1e-05]`
  - Exact scientific values: `[1.000000e-03, 3.162278e-04, 1.000000e-04, 3.162278e-05, 1.000000e-05]`
- Combined schedule (without duplicating the peak `1e-3`) shape `(9,)`: `warmup` concatenated with `decay[1:]`.

**Constraints:**
- No Python loops or list comprehensions.
- Use `np.linspace`, `np.logspace`, and `np.concatenate`.
- Preserve `float64` dtype.

<details><summary>Hint</summary>
Pass base-10 exponents `-3` and `-5` to `np.logspace(-3, -5, 5)`, and slice `decay[1:]` before calling `np.concatenate` so the peak learning rate appears only once.
</details>

---

### Problem 3 (Easy) — BGR ↔ RGB Swap & Geometric Flips as Zero-Copy Views

OpenCV loads images in BGR channel order, whereas PyTorch/PIL expect RGB. Given a `(4, 4, 3)` `uint8` HWC image, produce: (1) BGR↔RGB channel-reversed image, (2) horizontal flip, and (3) vertical flip — all as zero-copy views.

**Input:**
```python
import numpy as np

img = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
```

**Expected Output:**
- `img[0, 0]` → `[0, 1, 2]`, `img[0, 3]` → `[9, 10, 11]`, `img[3, 0]` → `[36, 37, 38]`
- `rgb[0, 0]` → `[2, 1, 0]` (shape `(4, 4, 3)`, `uint8`, `strides=(12, 3, -1)`, `shares_memory=True`)
- `hflip[0, 0]` → `[9, 10, 11]` (shape `(4, 4, 3)`, `uint8`, `strides=(12, -3, 1)`, `shares_memory=True`)
- `vflip[0, 0]` → `[36, 37, 38]` (shape `(4, 4, 3)`, `uint8`, `strides=(-12, 3, 1)`, `shares_memory=True`)

**Constraints:**
- Basic slicing only (`::-1`).
- Zero copies allocated (`np.shares_memory(img, view)` must be `True` for all three).
- Preserve `uint8` dtype.

<details><summary>Hint</summary>
Use `img[..., ::-1]` for channel reversal, `img[:, ::-1, :]` for horizontal flip, and `img[::-1, :, :]` for vertical flip. Negative strides indicate reversed traversal without copying bytes.
</details>

---

### Problem 4 (Easy) — Deterministic Checkerboard Calibration Pattern

Generate an `(8, 8)` `uint8` camera-calibration checkerboard where `(0, 0)` is black (`0`), `(0, 1)` is white (`255`), alternating across every row and column. Report the count of white pixels and the total array sum.

**Input:**
```python
import numpy as np

size = 8
```

**Expected Output:**
- `board.shape == (8, 8)`, `board.dtype == np.uint8`
- Row 0: `[0, 255, 0, 255, 0, 255, 0, 255]`
- Row 1: `[255, 0, 255, 0, 255, 0, 255, 0]`
- White pixel count: `32`
- Total sum (`int64`): `8160`

**Constraints:**
- No Python loops, no `np.tile`, no `np.fromfunction`.
- Use `np.zeros` and strided slice assignment.
- Ensure the sum uses an integer type wide enough not to overflow `uint8` (`int(board.sum())` or `np.sum(board)` which promotes in NumPy).

<details><summary>Hint</summary>
Two strided slices cover all white squares: `board[0::2, 1::2] = 255` and `board[1::2, 0::2] = 255`.
</details>

---

### Problem 5 (Medium) — `uint8` Overflow Trap & Safe Image Normalization (NEP 50)

In NumPy 2.x (NEP 50), weak Python scalars no longer upcast fixed-width array dtypes. Given a `(2, 3, 3)` `uint8` image patch with highlights near `255`, demonstrate: (a) naive `img + 20` wraps modulo 256 while remaining `uint8`, and (b) safe conversion to `float32` and scaling to `[0.0, 1.0]` preserves `float32` even when multiplied/shifted by Python float scalars (`* 2.0 - 1.0`).

**Input:**
```python
import numpy as np

img = np.array([
    [[240, 250, 255], [0, 128, 200], [100, 235, 245]],
    [[254, 15, 236], [51, 102, 153], [204, 255, 127]],
], dtype=np.uint8)
```

**Expected Output:**
- `wrapped = img + 20` (dtype `uint8`):
  ```
  [[[  4,  14,  19], [ 20, 148, 220], [120, 255,   9]],
   [[ 18,  35,   0], [ 71, 122, 173], [224,  19, 147]]]
  ```
- `norm = img.astype(np.float32) / 255.0` (dtype `float32`, rounded to 4 decimals):
  ```
  [[[0.9412, 0.9804, 1.0   ], [0.0,    0.502,  0.7843], [0.3922, 0.9216, 0.9608]],
   [[0.9961, 0.0588, 0.9255], [0.2,    0.4,    0.6   ], [0.8,    1.0,    0.498 ]]]
  ```
- `centered = norm * 2.0 - 1.0` keeps `dtype == np.float32` (NEP 50) with range `[-1.0, 1.0]`.

**Constraints:**
- Use NumPy 2.x NEP 50 scalar semantics (do not wrap scalars in `np.float64`).
- No Python loops.
- Explicitly check `.dtype` on `wrapped`, `norm`, and `centered`.

<details><summary>Hint</summary>
In NumPy 2.0+, `uint8_arr + 20` keeps `uint8` (wrapping overflow), and `float32_arr * 2.0 - 1.0` keeps `float32`. Cast with `.astype(np.float32)` before dividing by `255.0`.
</details>

---

### Problem 6 (Medium) — Multi-Object ROI Crop & View-Mutation Safety

During object-detection post-processing, you extract a `(3, 3)` Region of Interest (ROI) from rows `1..3` and cols `2..4` of a `(6, 6)` feature map. Demonstrate that modifying a slice view mutates the parent feature map, whereas modifying `.copy()` leaves the parent untouched.

**Input:**
```python
import numpy as np

feat = np.arange(36, dtype=np.int32).reshape(6, 6)
```

**Expected Output:**
- Initial ROI `feat[1:4, 2:5]`:
  ```
  [[ 8,  9, 10],
   [14, 15, 16],
   [20, 21, 22]]
  ```
- Initial ROI sum: `135`
- After `safe_roi = feat[1:4, 2:5].copy(); safe_roi[:] = -1`:
  - `np.shares_memory(feat, safe_roi)` → `False`
  - `feat[1:4, 2:5].sum()` → `135` (unchanged!)
- After `view_roi = feat[1:4, 2:5]; view_roi[1, 1] = 999`:
  - `np.shares_memory(feat, view_roi)` → `True`
  - `feat[2, 3]` → `999` (parent mutated!)

**Constraints:**
- Use basic slicing and `.copy()`.
- Verify both isolation and aliasing with `np.shares_memory`.

<details><summary>Hint</summary>
Basic slicing always produces a view sharing the parent's data buffer. Call `.copy()` before applying destructive in-place augmentation to a cropped ROI.
</details>

---

### Problem 7 (Medium) — Zero-Border Canvas Padding via Slice Insertion

Place a `(3, 4)` `float32` image patch in the center of a `(7, 8)` zero-initialized canvas (border width `2` on all four sides) using slice insertion instead of `np.pad`. Verify the canvas sum, mean, dtype, and `strides`.

**Input:**
```python
import numpy as np

patch = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
border = 2
```

**Expected Output:**
- `canvas.shape == (7, 8)`, `canvas.dtype == np.float32`
- `canvas.strides == (32, 4)`
- `canvas.sum()` → `78.0`
- `canvas.mean()` (rounded to 4 decimals) → `1.3929`
- `canvas[2:5, 2:6]` equals `patch`
- Top border slice `canvas[:2, :]` is all zeros.

**Constraints:**
- Do NOT use `np.pad`.
- Preallocate once with `np.zeros(..., dtype=patch.dtype)` and insert via slice assignment.
- Preserve `float32` dtype.

<details><summary>Hint</summary>
Allocate shape `(H + 2 * border, W + 2 * border)` and assign `canvas[border:border + H, border:border + W] = patch`. For a `(7, 8)` C-contiguous `float32` array, row stride is `8 * 4 = 32` bytes and column stride is `4` bytes.
</details>

---

### Problem 8 (Medium) — Strided 2×2 Polyphase Subsampling & Contiguity Check

Before a space-to-depth (pixel-unshuffle) layer, decompose a `(6, 6)` `int32` activation map into its four polyphase `(3, 3)` sub-grids: `(even, even)`, `(even, odd)`, `(odd, even)`, and `(odd, odd)`. Verify the strided views are non-contiguous, then materialize a C-contiguous copy of `(even, even)`.

**Input:**
```python
import numpy as np

act = np.arange(36, dtype=np.int32).reshape(6, 6)
```

**Expected Output:**
- `ee` (`act[0::2, 0::2]`):
  ```
  [[ 0,  2,  4],
   [12, 14, 16],
   [24, 26, 28]]
  ```
- Sums: `ee=126`, `eo=135`, `oe=180`, `oo=189`
- `ee.flags["C_CONTIGUOUS"]` → `False`, `ee.strides` → `(48, 8)`, `np.shares_memory(act, ee)` → `True`
- `ee_c = np.ascontiguousarray(ee)`: `ee_c.flags["C_CONTIGUOUS"]` → `True`, `ee_c.strides` → `(12, 4)`, `np.shares_memory(act, ee_c)` → `False`

**Constraints:**
- Extract sub-grids via basic step slicing only (`::2`).
- Use `np.ascontiguousarray` (not manual loop copying) to materialize `ee_c`.
- Verify both `flags["C_CONTIGUOUS"]` and `strides`.

<details><summary>Hint</summary>
Each row in a `(6, 6)` `int32` array spans `6 * 4 = 24` bytes, so stepping by 2 rows gives stride `48` and stepping by 2 columns gives stride `8`. `np.ascontiguousarray` allocates a tightly packed `(3, 3)` buffer with strides `(12, 4)` only if the input is not already C-contiguous.
</details>

---

### Problem 9 (Advanced) — Zero-Allocation Preprocessing Pipeline with `out=` & `np.empty_like`

An edge-inference loop applies `clip(x * 0.5 - 0.25, 0.0, 1.0)` on a `(4, 4)` `float32` tensor. Rewrite it using a single preallocated `np.empty_like(x)` buffer and NumPy ufunc `out=` arguments so zero temporary intermediate arrays are allocated during computation.

**Input:**
```python
import numpy as np

x = (np.arange(16, dtype=np.float32) / 10.0).reshape(4, 4)
```

**Expected Output:**
- `buf` (shape `(4, 4)`, `float32`, rounded to 4 decimals):
  ```
  [[0.0 , 0.0 , 0.0 , 0.0 ],
   [0.0 , 0.0 , 0.05, 0.1 ],
   [0.15, 0.2 , 0.25, 0.3 ],
   [0.35, 0.4 , 0.45, 0.5 ]]
  ```
- `buf.sum()` (rounded to 4 decimals) → `2.75`
- Exact match against naive expression: `np.allclose(buf, np.clip(x * 0.5 - 0.25, 0.0, 1.0))` → `True`
- Same output buffer object retained across all three stages (`id(buf)` unchanged; `np.shares_memory(x, buf)` → `False`).

**Constraints:**
- Do NOT overwrite `x`.
- Use `np.empty_like(x)` and explicit `out=buf` with `np.multiply`, `np.subtract`, and `np.clip`.
- Preserve `float32` dtype (NEP 50).

<details><summary>Hint</summary>
Every NumPy ufunc accepts `out=buf` and safely supports aliasing `buf` as both input and output: `np.multiply(x, 0.5, out=buf)`, `np.subtract(buf, 0.25, out=buf)`, `np.clip(buf, 0.0, 1.0, out=buf)`.
</details>

---

### Problem 10 (Advanced) — Streaming `np.fromiter` Loader & Copy/View Audit

You receive a Python generator yielding 12 sensor readings (`0.0, 0.25, 0.5, ..., 2.75`). Load them in a single allocation into a `(4, 3)` `float32` matrix using `np.fromiter(..., count=12)`, then audit NumPy 2.x copy/view semantics across: (a) `np.array(arr, copy=False)`, (b) `np.array(arr, dtype=np.float64, copy=False)` catching `ValueError`, (c) `arr.ravel()` vs (d) `arr.T.reshape(-1)`.

**Input:**
```python
import numpy as np

stream = (0.25 * i for i in range(12))
```

**Expected Output:**
- `arr` (shape `(4, 3)`, `float32`):
  ```
  [[0.  , 0.25, 0.5 ],
   [0.75, 1.  , 1.25],
   [1.5 , 1.75, 2.  ],
   [2.25, 2.5 , 2.75]]
  ```
- `arr.sum()` → `16.5`, column sums `arr.sum(axis=0)` → `[4.5, 5.5, 6.5]`
- `np.shares_memory(arr, np.array(arr, copy=False))` → `True`
- `np.array(arr, dtype=np.float64, copy=False)` raises `ValueError`
- `np.shares_memory(arr, arr.ravel())` → `True`
- `np.shares_memory(arr, arr.T.reshape(-1))` → `False` (C-order reshape of a transposed non-C-contiguous array must copy!)

**Constraints:**
- Do NOT convert the generator to an intermediate Python `list`.
- Pass `count=12` to `np.fromiter` so NumPy preallocates exact storage once.
- Use NumPy 2.x `copy=False` rules.

<details><summary>Hint</summary>
Call `np.fromiter(stream, dtype=np.float32, count=12).reshape(4, 3)`. `arr.T` is Fortran-contiguous, so `.reshape(-1)` with default `order='C'` cannot view the transposed buffer and returns a copy.
</details>

---

[← Previous: Day 05](./day_05.md) | [Check Solutions](./solutions/day_06_solutions.md) | [Next: Day 07 →](./day_07.md)
