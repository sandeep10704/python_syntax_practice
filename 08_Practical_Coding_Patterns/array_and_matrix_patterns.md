# Array and Matrix Patterns

High-frequency DSA interview idioms paired with their vectorized NumPy equivalents for ML engineering. Master the pure-Python templates for LeetCode/interviews and switch to the NumPy versions inside feature engineering, attention masks, and numerical pipelines.

---

## 1. Important Syntax / Pattern Overview

| Pattern | Pure Python Idiom | NumPy Equivalent | Time Complexity |
| --- | --- | --- | --- |
| Safe 2D grid init | `[[0] * cols for _ in range(rows)]` | `np.zeros((rows, cols), dtype=int)` | $O(R \cdot C)$ |
| 4-dir / 8-dir neighbors | `DIRS = [(0,1),(1,0),(0,-1),(-1,0)]` | `scipy.ndimage` / shifted slices | $O(1)$ per cell |
| Transpose matrix | `[list(r) for r in zip(*mat)]` | `arr.T` (view, $O(1)$) | $O(R \cdot C)$ / $O(1)$ |
| Rotate 90° clockwise | `[list(r) for r in zip(*mat[::-1])]` | `np.rot90(arr, k=-1)` | $O(R \cdot C)$ |
| 1D Prefix sum | `list(accumulate(nums, initial=0))` | `np.cumsum(arr)` | $O(N)$ build, $O(1)$ query |
| 2D Prefix sum | Padded `(R+1) x (C+1)` table | `arr.cumsum(0).cumsum(1)` | $O(RC)$ build, $O(1)$ query |
| Sliding window | Two indices `left`/`right` | `np.lib.stride_tricks.sliding_window_view` | $O(N)$ |
| Two pointers | Converging `l, r` or fast/slow | Masking / vectorized compare | $O(N)$ |
| Binary search | `bisect.bisect_left` / `bisect_right` | `np.searchsorted(arr, x)` | $O(\log N)$ |
| Top-k elements | `heapq.nlargest` / min-heap of size `k` | `np.argpartition(arr, -k)[-k:]` | $O(N \log k)$ / $O(N)$ avg |

---

## 2. Core Pattern Templates

### 2.1 Safe Grid Creation & BFS/DFS Neighbor Traversal

```python
from collections import deque

DIRS: list[tuple[int, int]] = [(0, 1), (1, 0), (0, -1), (-1, 0)]
DIRS_8: list[tuple[int, int]] = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
]


def make_grid(rows: int, cols: int, fill: int = 0) -> list[list[int]]:
    """Create independent rows — never use [[fill] * cols] * rows."""
    return [[fill] * cols for _ in range(rows)]


def bfs_shortest_path(
    grid: list[list[int]],
    start: tuple[int, int],
    goal: tuple[int, int],
) -> int:
    """Shortest path in a binary grid (0 = open, 1 = wall). Returns -1 if unreachable."""
    rows, cols = len(grid), len(grid[0])
    sr, sc = start
    if grid[sr][sc] == 1 or grid[goal[0]][goal[1]] == 1:
        return -1

    queue: deque[tuple[int, int, int]] = deque([(sr, sc, 0)])
    visited: set[tuple[int, int]] = {start}

    while queue:
        r, c, dist = queue.popleft()
        if (r, c) == goal:
            return dist
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if (
                0 <= nr < rows
                and 0 <= nc < cols
                and grid[nr][nc] == 0
                and (nr, nc) not in visited
            ):
                visited.add((nr, nc))
                queue.append((nr, nc, dist + 1))
    return -1
```

### 2.2 Transpose & Rotate 90°

```python
def transpose(matrix: list[list[int]]) -> list[list[int]]:
    """Transpose any R x C matrix."""
    return [list(row) for row in zip(*matrix, strict=True)]


def rotate_90_cw(matrix: list[list[int]]) -> list[list[int]]:
    """Return a new matrix rotated 90 degrees clockwise."""
    return [list(row) for row in zip(*matrix[::-1], strict=True)]


def rotate_90_ccw(matrix: list[list[int]]) -> list[list[int]]:
    """Return a new matrix rotated 90 degrees counter-clockwise."""
    return [list(row) for row in zip(*matrix, strict=True)][::-1]


def rotate_90_cw_inplace(matrix: list[list[int]]) -> None:
    """In-place 90-degree clockwise rotation for an N x N matrix."""
    n = len(matrix)
    # Step 1: transpose across main diagonal
    for i in range(n):
        for j in range(i + 1, n):
            matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]
    # Step 2: reverse each row
    for row in matrix:
        row.reverse()
```

### 2.3 Prefix Sums (1D & 2D)

```python
from itertools import accumulate


def build_prefix_1d(nums: list[int]) -> list[int]:
    """Build padded prefix sum where range_sum(l, r) = pref[r+1] - pref[l]."""
    return list(accumulate(nums, initial=0))


class PrefixSum2D:
    """O(R*C) build, O(1) inclusive submatrix sum query."""

    def __init__(self, matrix: list[list[int]]) -> None:
        rows, cols = len(matrix), len(matrix[0]) if matrix else 0
        self.pref = [[0] * (cols + 1) for _ in range(rows + 1)]
        for r in range(rows):
            for c in range(cols):
                self.pref[r + 1][c + 1] = (
                    matrix[r][c]
                    + self.pref[r][c + 1]
                    + self.pref[r + 1][c]
                    - self.pref[r][c]
                )

    def query(self, r1: int, c1: int, r2: int, c2: int) -> int:
        """Sum of rectangle with corners (r1, c1) and (r2, c2), inclusive."""
        return (
            self.pref[r2 + 1][c2 + 1]
            - self.pref[r1][c2 + 1]
            - self.pref[r2 + 1][c1]
            + self.pref[r1][c1]
        )
```

### 2.4 Sliding Window (Fixed & Variable)

```python
def max_window_sum(nums: list[int], k: int) -> int:
    """Fixed-size window: maximum sum of any contiguous subarray of length k."""
    if k <= 0 or k > len(nums):
        raise ValueError("Invalid window size k")
    window = sum(nums[:k])
    best = window
    for right in range(k, len(nums)):
        window += nums[right] - nums[right - k]
        if window > best:
            best = window
    return best


def min_subarray_len(target: int, nums: list[int]) -> int:
    """Variable window (positive ints): shortest subarray with sum >= target."""
    left = 0
    window_sum = 0
    best = len(nums) + 1
    for right, val in enumerate(nums):
        window_sum += val
        while window_sum >= target:
            best = min(best, right - left + 1)
            window_sum -= nums[left]
            left += 1
    return 0 if best == len(nums) + 1 else best
```

### 2.5 Two Pointers

```python
def two_sum_sorted(nums: list[int], target: int) -> tuple[int, int] | None:
    """Return 0-based indices (l, r) in a sorted list summing to target."""
    l, r = 0, len(nums) - 1
    while l < r:
        total = nums[l] + nums[r]
        if total == target:
            return (l, r)
        if total < target:
            l += 1
        else:
            r -= 1
    return None


def dedup_sorted_inplace(nums: list[int]) -> int:
    """Fast/slow pointer: overwrite sorted list with uniques, return new length."""
    if not nums:
        return 0
    write = 1
    for read in range(1, len(nums)):
        if nums[read] != nums[write - 1]:
            nums[write] = nums[read]
            write += 1
    return write
```

### 2.6 Binary Search with `bisect`

```python
from bisect import bisect_left, bisect_right


def count_in_range(sorted_nums: list[int], low: int, high: int) -> int:
    """Count elements x satisfying low <= x <= high in O(log N)."""
    return bisect_right(sorted_nums, high) - bisect_left(sorted_nums, low)


def first_ge(sorted_nums: list[int], target: int) -> int:
    """Index of first element >= target, or -1 if none exists."""
    idx = bisect_left(sorted_nums, target)
    return idx if idx < len(sorted_nums) else -1


def bucket_score(thresholds: list[float], score: float) -> int:
    """Map score to sorted bin index in O(log B) (e.g., [0.5, 0.8] -> 0/1/2)."""
    return bisect_right(thresholds, score)
```

### 2.7 Top-K with `heapq`

```python
import heapq
from collections.abc import Iterable


def top_k_streaming(items: Iterable[tuple[float, str]], k: int) -> list[tuple[float, str]]:
    """Keep top-k (score, id) pairs from an unbounded stream in O(N log k) time, O(k) RAM."""
    if k <= 0:
        return []
    heap: list[tuple[float, str]] = []
    for pair in items:
        if len(heap) < k:
            heapq.heappush(heap, pair)
        elif pair > heap[0]:
            heapq.heapreplace(heap, pair)
    return sorted(heap, reverse=True)
```

### 2.8 Side-by-Side NumPy Vectorized Equivalents

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

mat = np.array([[1, 2, 3], [4, 5, 6]])

# Transpose & rotate 90° clockwise (views, zero copy!)
t_mat = mat.T
r_mat = np.rot90(mat, k=-1)

# 1D & 2D prefix sums (padded)
nums = np.array([2, 1, 5, 3])
pref_1d = np.pad(np.cumsum(nums), (1, 0))
pref_2d = np.pad(mat.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))

# Fixed sliding window sums (length k=2)
win_sums = sliding_window_view(nums, window_shape=2).sum(axis=-1)

# Binary search / bucketization
thresholds = np.array([0.5, 0.8])
bins = np.searchsorted(thresholds, np.array([0.2, 0.5, 0.9]), side="right")

# Fast O(N) average top-k indices (unsorted, then sort just the k winners)
scores = np.array([0.1, 0.9, 0.4, 0.8, 0.7])
k = 2
top_idx = np.argpartition(scores, -k)[-k:]
top_idx_sorted = top_idx[np.argsort(scores[top_idx])[::-1]]
```

---

## 3. Examples with Expected Outputs

### Pure Python Patterns

```python
grid = [
    [0, 0, 1],
    [1, 0, 0],
    [0, 0, 0],
]
print("shortest path:", bfs_shortest_path(grid, (0, 0), (2, 2)))

m = [[1, 2, 3], [4, 5, 6]]
print("transpose:", transpose(m))
print("rotate 90 cw:", rotate_90_cw(m))

ps = PrefixSum2D([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print("submatrix (1,1)-(2,2):", ps.query(1, 1, 2, 2))  # 5 + 6 + 8 + 9

print("max_window_sum:", max_window_sum([2, 1, 5, 1, 3, 2], 3))
print("min_subarray_len:", min_subarray_len(7, [2, 3, 1, 2, 4, 3]))
print("two_sum_sorted:", two_sum_sorted([1, 2, 4, 6, 10], 8))
print("count_in_range [2..5]:", count_in_range([1, 2, 2, 4, 5, 8], 2, 5))

stream = [(0.2, "d1"), (0.9, "d2"), (0.5, "d3"), (0.8, "d4")]
print("top_2:", top_k_streaming(stream, 2))
```

**Expected Output:**
```text
shortest path: 4
transpose: [[1, 4], [2, 5], [3, 6]]
rotate 90 cw: [[4, 1], [5, 2], [6, 3]]
submatrix (1,1)-(2,2): 28
max_window_sum: 9
min_subarray_len: 2
two_sum_sorted: (1, 3)
count_in_range [2..5]: 4
top_2: [(0.9, 'd2'), (0.8, 'd4')]
```

### NumPy Equivalents Output

```python
print("pref_1d:", pref_1d.tolist())
print("win_sums:", win_sums.tolist())
print("bins:", bins.tolist())
print("top_idx_sorted:", top_idx_sorted.tolist())
```

**Expected Output:**
```text
pref_1d: [0, 2, 3, 8, 11]
win_sums: [3, 6, 8]
bins: [0, 1, 2]
top_idx_sorted: [1, 3]
```

---

## 4. Practical Real-World / Project Use Cases

- **RAG Top-K Retrieval & Reranking:** Use `heapq` (streaming docs) or `np.argpartition` (dense cosine similarity matrix) to pull top-10 chunks without sorting 1M vectors ($O(N)$ vs $O(N \log N)$).
- **Attention Masks & Image Augmentation:** `np.rot90`, `np.cumsum`, and `sliding_window_view` underpin causal masks, integral images, and rolling time-series features.
- **SDE Interviews:** Grid BFS (`DIRS`), 2D prefix sum, variable sliding window, and `bisect` account for a huge share of medium LeetCode problems.
- **Time-Series Feature Engineering:** Fixed sliding windows compute moving averages/volatility in $O(N)$ instead of naive $O(N \cdot k)$ slicing.

---

## 5. Common Mistakes & Solutions

```python
# ❌ Bad: row aliasing! Modifying one row mutates all rows
grid = [[0] * 3] * 3
grid[0][0] = 1  # [[1, 0, 0], [1, 0, 0], [1, 0, 0]]

# ✅ Good: independent rows
grid = [[0] * 3 for _ in range(3)]
grid[0][0] = 1  # [[1, 0, 0], [0, 0, 0], [0, 0, 0]]
```

```python
# ❌ Bad: marking BFS node visited on pop (causes duplicate queue entries / TLE)
# while queue:
#     r, c = queue.popleft()
#     visited.add((r, c))

# ✅ Good: mark visited when ENQUEUING
visited.add((nr, nc))
queue.append((nr, nc, dist + 1))
```

```python
# ❌ Bad: full sort just to grab top 5 of 100k scores
top5 = sorted(scores, reverse=True)[:5]

# ✅ Good: heap (Python) or argpartition (NumPy)
top5 = heapq.nlargest(5, scores)
# Or NumPy: scores[np.argpartition(scores, -5)[-5:]]
```

| Mistake | Fix |
| --- | --- |
| `zip(*matrix)` returning tuples when mutation is needed | Wrap with `[list(row) for row in zip(*matrix)]` |
| Using variable sliding window with negative numbers | Window monotonicity breaks; use prefix sums + hash map |
| Confusing `np.rot90(m, k=1)` direction | `k=1` is **counter-clockwise**; use `k=-1` for clockwise |
| Using `heapq` expecting a max-heap | Python's `heapq` is strictly a **min-heap** (negate numbers or keep size-`k` min-heap for top-`k`) |

---

## 6. When to Use Which Pattern

| Problem Clue | Pattern |
| --- | --- |
| "Shortest path in unweighted grid" | BFS + `deque` + `DIRS` |
| "Connected components / flood fill" | DFS / BFS + `DIRS` |
| "Many range sum queries, static array" | 1D / 2D Prefix Sum |
| "Subarray sum == k (may have negatives)" | Prefix sum + frequency dict |
| "Shortest/longest contiguous subarray (non-negative)" | Sliding window |
| "Sorted array, find pair or partition" | Two pointers or `bisect` |
| "Top-K from stream / large array" | Size-`k` min-heap (`heapq`) / `np.argpartition` |
| "Large numeric arrays (>10k items)" | NumPy vectorized equivalents |

---

## 7. Practice Exercises

1. **(Easy) Count Islands:** Given a 2D grid of `"1"` (land) and `"0"` (water), count connected islands (4-directional).
   <details><summary>Solution</summary>

   ```python
   def num_islands(grid: list[list[str]]) -> int:
       if not grid:
           return 0
       rows, cols = len(grid), len(grid[0])
       visited: set[tuple[int, int]] = set()
       count = 0

       def dfs(r: int, c: int) -> None:
           stack = [(r, c)]
           visited.add((r, c))
           while stack:
               cr, cc = stack.pop()
               for dr, dc in DIRS:
                   nr, nc = cr + dr, cc + dc
                   if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == "1" and (nr, nc) not in visited:
                       visited.add((nr, nc))
                       stack.append((nr, nc))

       for r in range(rows):
           for c in range(cols):
               if grid[r][c] == "1" and (r, c) not in visited:
                   count += 1
                   dfs(r, c)
       return count
   ```
   </details>

2. **(Easy) Spiral Matrix Traversal:** Return all elements of an $R \times C$ matrix in clockwise spiral order.
   <details><summary>Solution</summary>

   ```python
   def spiral_order(matrix: list[list[int]]) -> list[int]:
       res: list[int] = []
       top, bottom = 0, len(matrix) - 1
       left, right = 0, len(matrix[0]) - 1
       while top <= bottom and left <= right:
           res.extend(matrix[top][left : right + 1])
           top += 1
           for r in range(top, bottom + 1):
               res.append(matrix[r][right])
           right -= 1
           if top <= bottom:
               res.extend(matrix[bottom][left : right + 1][::-1])
               bottom -= 1
           if left <= right:
               for r in range(bottom, top - 1, -1):
                   res.append(matrix[r][left])
               left += 1
       return res
   ```
   </details>

3. **(Medium) Subarray Sum Equals K (with Negatives):** Count contiguous subarrays summing to `k`.
   <details><summary>Solution</summary>

   ```python
   from collections import defaultdict

   def subarray_sum(nums: list[int], k: int) -> int:
       seen: dict[int, int] = defaultdict(int)
       seen[0] = 1
       prefix = 0
       count = 0
       for x in nums:
           prefix += x
           count += seen[prefix - k]
           seen[prefix] += 1
       return count
   ```
   </details>

4. **(Medium) Binary Search on Answer (Koko-style Rate):** Find the smallest integer `rate` so `sum(ceil(p / rate) for p in piles) <= hours`.
   <details><summary>Solution</summary>

   ```python
   def min_rate(piles: list[int], hours: int) -> int:
       lo, hi = 1, max(piles)
       while lo < hi:
           mid = (lo + hi) // 2
           needed = sum((p + mid - 1) // mid for p in piles)
           if needed <= hours:
               hi = mid
           else:
               lo = mid + 1
       return lo
   ```
   </details>

5. **(Medium) Sliding Window Maximum:** Return the maximum of every contiguous window of length `k` in $O(N)$ using a monotonic deque.
   <details><summary>Solution</summary>

   ```python
   from collections import deque

   def sliding_window_max(nums: list[int], k: int) -> list[int]:
       dq: deque[int] = deque()  # stores indices in decreasing value order
       out: list[int] = []
       for i, x in enumerate(nums):
           while dq and dq[0] <= i - k:
               dq.popleft()
           while dq and nums[dq[-1]] <= x:
               dq.pop()
           dq.append(i)
           if i >= k - 1:
               out.append(nums[dq[0]])
       return out
   ```
   </details>

6. **(Advanced) Vectorized Pairwise L2 Distances:** Given `A` of shape `(M, D)` and `B` of shape `(N, D)`, compute `(M, N)` squared Euclidean distances in NumPy without Python loops.
   <details><summary>Solution</summary>

   ```python
   import numpy as np

   def pairwise_sq_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
       # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b
       a_norm = np.sum(a * a, axis=1, keepdims=True)
       b_norm = np.sum(b * b, axis=1, keepdims=True).T
       return np.maximum(a_norm + b_norm - 2.0 * (a @ b.T), 0.0)
   ```
   </details>

---

## 8. Quick Revision Summary

- **2D grids:** Always use list comprehension `[[0] * C for _ in range(R)]`.
- **BFS/DFS:** Mark `visited` on enqueue in BFS; keep `DIRS` constant at top of file.
- **Rotate 90° CW:** `zip(*mat[::-1])` (Python) vs `np.rot90(arr, k=-1)` (NumPy).
- **Range sums:** Prefix sum for static arrays; prefix sum + hashmap when negatives exist.
- **Binary search:** `bisect_left` = first `>=`, `bisect_right` = first `>`; NumPy uses `np.searchsorted`.
- **Top-K:** Size-`k` min-heap (`heapq`) for streams; `np.argpartition` for arrays.

---

## Related Notes

- [Data Manipulation Patterns](./data_manipulation.md)
- [Dictionary Patterns](./dictionary_patterns.md)
- [Lists](../01_Python_Collections/lists.md)
- [NumPy Array Operations](../02_NumPy/array_operations.md)
- [NumPy Broadcasting](../02_NumPy/broadcasting.md)
- [Common Python Mistakes](../10_Quick_Revision/common_python_mistakes.md)
