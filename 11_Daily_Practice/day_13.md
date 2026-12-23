# Day 13 — `loc` vs `iloc` vs `.at`/`.iat` Mastery & Copy-on-Write Safe Assignment

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Theme:** Medical Triage & Clinical ICU Monitoring
> **Difficulty Split:** 4 Easy · 4 Medium · 2 Advanced
> **Navigation:** [← Day 12](./day_12.md) · [Day 14 →](./day_14.md)

**Rules for all problems today:**
- Idiomatic **Pandas 2.2+ / 3.0** — **Copy-on-Write (CoW) safe**!
- **Zero chained assignment**: never write `df[mask]["col"] = val` or `df.loc[mask]["col"] = val`.
- Always use explicit `.loc[row, col] = val`, `.at[label, col]`, `.iat[pos, pos]`, and `.copy()` when branching a subset.

---

## Problem 1 (Easy) — Inclusive `.loc` vs Exclusive `.iloc` Slicing

**Problem Statement**
On the ICU vitals table indexed by `patient_id`:
1. Use `.loc` to slice rows `"P102"` through `"P104"` and columns `"hr_bpm"` through `"spo2"`.
2. Use `.iloc` to slice row positions `1:3` and column positions `0:2`.

Print the `shape`, index list, and DataFrame for both.

**Input**
```python
import pandas as pd

vitals = pd.DataFrame(
    {
        "hr_bpm": [72, 98, 115, 84, 66],
        "spo2": [99, 94, 89, 97, 98],
        "temp_c": [36.8, 37.9, 39.4, 37.1, 36.5],
        "ward": ["A", "A", "ICU", "B", "B"],
    },
    index=pd.Index(["P101", "P102", "P103", "P104", "P105"], name="patient_id"),
)
```

**Expected Output**
```text
loc shape: (3, 2) | index: ['P102', 'P103', 'P104']
            hr_bpm  spo2
patient_id              
P102            98    94
P103           115    89
P104            84    97
iloc shape: (2, 2) | index: ['P102', 'P103']
            hr_bpm  spo2
patient_id              
P102            98    94
P103           115    89
```

**Constraints**
- Use slice syntax in both `.loc` and `.iloc` (do not pass explicit lists).

<details><summary>Hint</summary>

`.loc[start:stop]` is **inclusive** of both endpoints (`P102`, `P103`, `P104` and `hr_bpm`, `spo2`). `.iloc[start:stop]` follows standard Python slicing: **exclusive** of `stop`.

</details>

---

## Problem 2 (Easy) — Unsorted Integer Index Trap

**Problem Statement**
When a DataFrame has a non-default integer index (here admission IDs `[405, 408, 401, 402, 403]`), `.loc[401:403]` and `.iloc[1:4]` behave completely differently! Execute both slices and print the resulting row IDs and shapes.

**Input**
```python
import pandas as pd

admissions = pd.DataFrame(
    {
        "hr_bpm": [80, 110, 92, 74, 88],
        "triage": ["yellow", "red", "yellow", "green", "green"],
    },
    index=pd.Index([405, 408, 401, 402, 403], name="admit_id"),
)
```

**Expected Output**
```text
loc[401:403] shape: (3, 2) | admit_ids: [401, 402, 403]
iloc[1:4] shape: (3, 2) | admit_ids: [408, 401, 402]
```

**Constraints**
- Do **not** reset or sort the index before slicing.

<details><summary>Hint</summary>

`.loc[401:403]` finds the position of label `401` (pos 2) and label `403` (pos 4) and returns every row between them inclusively (`401, 402, 403`). `.iloc[1:4]` always returns positional rows `1, 2, 3` (`408, 401, 402`).

</details>

---

## Problem 3 (Easy) — Fast Scalar Read & Update with `.at` / `.iat`

**Problem Statement**
On a copy of `beds`:
1. Read `"B3"`'s `temp_c` using `.at`, then update it to `38.6` using `.at`.
2. Read the cell at row position `0`, column position `1` (`spo2` of `"B1"`) using `.iat`, then update it to `97` using `.iat`.

Print the old/new scalar values and the updated table.

**Input**
```python
import pandas as pd

beds = pd.DataFrame(
    {
        "hr_bpm": [78, 95, 108],
        "spo2": [99, 93, 91],
        "temp_c": [36.9, 37.8, 38.2],
    },
    index=pd.Index(["B1", "B2", "B3"], name="bed_id"),
)
```

**Expected Output**
```text
B3 temp_c: 38.2 -> 38.6
(0, 1) spo2: 99 -> 97
        hr_bpm  spo2  temp_c
bed_id                      
B1          78    97    36.9
B2          95    93    37.8
B3         108    91    38.6
```

**Constraints**
- Work on `updated = beds.copy()` so `beds` stays untouched.
- Use `.at` and `.iat` exclusively for reads and writes (never `.loc` or chained indexing).

<details><summary>Hint</summary>

`.at` and `.iat` only access **single scalar values** and skip alignment/slicing overhead, making them faster than `.loc`/`.iloc` for scalar lookups.

</details>

---

## Problem 4 (Easy) — Controlling Return Types (Scalar vs Series vs DataFrame)

**Problem Statement**
Using `.loc` on `beds`, extract four views of bed `"B2"` and report each object's Python type name (`type(x).__name__`) and shape:
1. Single row as a `Series`
2. Single row as a 1-row `DataFrame`
3. Single cell (`"temp_c"`) as a scalar
4. Single cell (`"temp_c"`) as a `1x1 DataFrame`

**Input**
```python
import pandas as pd

beds = pd.DataFrame(
    {
        "hr_bpm": [78, 95, 108],
        "spo2": [99, 93, 91],
        "temp_c": [36.9, 37.8, 38.2],
    },
    index=pd.Index(["B1", "B2", "B3"], name="bed_id"),
)
```

**Expected Output**
```text
row_series: Series | shape=(3,)
row_df: DataFrame | shape=(1, 3)
cell_scalar: float | value=37.8
cell_df: DataFrame | shape=(1, 1)
```
*(Note: `cell_scalar` may be `float64` or `float` depending on NumPy display; cast with `float(...)` or print `isinstance(cell_scalar, (float, np.floating))` — compare value `37.8` cleanly.)*

**Constraints**
- Use only `.loc` with scalar vs single-element list indexers (`"B2"` vs `["B2"]`).

<details><summary>Hint</summary>

Passing a **list** indexer (`["B2"]`, `["temp_c"]`) preserves the corresponding axis in the output, guaranteeing a `DataFrame` even for 1 row or 1 cell.

</details>

---

## Problem 5 (Medium) — Duplicate Index Labels & Safe Label Slicing

**Problem Statement**
An ER intake queue is indexed by `triage_code`, which contains **duplicate labels** (`"RED"` and `"YELLOW"` appear twice; `"GREEN"` appears once):
1. Extract all `"RED"` rows using `.loc["RED"]` and verify it returns a `DataFrame` of shape `(2, 2)`.
2. Extract `"GREEN"` safely as a **1-row `DataFrame`** (not a `Series`!) using `.loc[["GREEN"]]`.
3. Sort the index and perform a safe label slice `loc["GREEN":"RED"]` (remember: label slicing on an *unsorted* index with duplicate endpoints raises `KeyError`!).

**Input**
```python
import pandas as pd

er_queue = pd.DataFrame(
    {
        "patient": ["Alice", "Bob", "Carlos", "Diana", "Evan"],
        "wait_min": [2, 18, 4, 45, 22],
    },
    index=pd.Index(["RED", "YELLOW", "RED", "GREEN", "YELLOW"], name="triage_code"),
)
```

**Expected Output**
```text
RED type: DataFrame | shape: (2, 2) | patients: ['Alice', 'Carlos']
GREEN type: DataFrame | shape: (1, 2) | patients: ['Diana']
Sorted slice GREEN:RED shape: (3, 2)
            patient  wait_min
triage_code                  
GREEN         Diana        45
RED           Alice         2
RED          Carlos         4
```

**Constraints**
- Do **not** reset the index.
- Call `.sort_index()` before slicing `"GREEN":"RED"`.

<details><summary>Hint</summary>

In Pandas, `df.loc["RED"]` returns a DataFrame only because `"RED"` happens to appear >1 time. In production code with potentially duplicate indexes, always use `df.loc[["label"]]` when downstream code expects a DataFrame.

</details>

---

## Problem 6 (Medium) — Eliminating Chained Assignment (CoW-Safe Multi-Column Update)

**Problem Statement**
The legacy snippet below fails silently under Copy-on-Write / Pandas 3.0 (and emits `ChainedAssignmentError` in Pandas 2.2+):
```python
# BUGGY - DO NOT USE:
# vitals[vitals["spo2"] < 92]["alert"] = "CRITICAL"
```
Fix it on a copy `updated = vitals.copy()` so that in **one single `.loc` assignment**, every row with `spo2 < 92` gets:
- `alert = "CRITICAL"`
- `priority = 1`

And verify that rows with `spo2 >= 92` keep their original `"OK"` / `3` values.

**Input**
```python
import pandas as pd

vitals = pd.DataFrame({
    "patient_id": ["P1", "P2", "P3", "P4", "P5"],
    "spo2": [98, 90, 95, 88, 92],
    "alert": ["OK", "OK", "OK", "OK", "OK"],
    "priority": [3, 3, 3, 3, 3],
})
```

**Expected Output**
```text
Critical count: 2
  patient_id  spo2     alert  priority
0         P1    98        OK         3
1         P2    90  CRITICAL         1
2         P3    95        OK         3
3         P4    88  CRITICAL         1
4         P5    92        OK         3
```

**Constraints**
- Update both `"alert"` and `"priority"` in a **single** `updated.loc[mask, ["alert", "priority"]] = [...]` statement.
- Zero chained indexing and zero `inplace=True`.

<details><summary>Hint</summary>

`updated.loc[updated["spo2"] < 92, ["alert", "priority"]] = ["CRITICAL", 1]` broadcasts the 2-element list cleanly across all matching rows (here `P2` and `P4`; note `P5` is exactly `92`, not `< 92`).

</details>

---

## Problem 7 (Medium) — Explicit Copy Isolation When Branching Subsets

**Problem Statement**
You want to create a separate escalation DataFrame for high-fever patients (`temp_c >= 39.0`), update their `status` to `"escalated"`, and confirm that the original `vitals` DataFrame is **completely unaffected** (even on Pandas 2.x without global CoW enabled!).

**Input**
```python
import pandas as pd

vitals = pd.DataFrame({
    "patient_id": ["P1", "P2", "P3", "P4"],
    "temp_c": [36.8, 39.2, 37.5, 40.1],
    "status": ["monitoring", "monitoring", "monitoring", "monitoring"],
})
```

**Expected Output**
```text
escalated:
  patient_id  temp_c     status
1         P2    39.2  escalated
3         P4    40.1  escalated
Original vitals status values: ['monitoring', 'monitoring', 'monitoring', 'monitoring']
Original unchanged: True
```

**Constraints**
- Call `.copy()` explicitly when creating `escalated` from `vitals.loc[...]`.
- Mutate `escalated` via `.loc[:, "status"] = "escalated"`.

<details><summary>Hint</summary>

Calling `.copy()` guarantees zero `SettingWithCopyWarning` on Pandas 2.x default mode AND zero ambiguity under Copy-on-Write in Pandas 3.0.

</details>

---

## Problem 8 (Medium) — Strided, Reversed & Hybrid Label-to-Position `.iloc`

**Problem Statement**
Using `.iloc` (and `columns.get_loc` — no hard-coded column numbers!):
1. Extract every 2nd row (`0, 2, 4`) with `.iloc[::2]`.
2. Reverse the row order with `.iloc[::-1]`.
3. Select row positions `[1, 3]` and columns `["hr_bpm", "temp_c"]` by resolving their integer positions via `df.columns.get_loc(...)`.

**Input**
```python
import pandas as pd

vitals = pd.DataFrame(
    {
        "hr_bpm": [72, 98, 115, 84, 66],
        "spo2": [99, 94, 89, 97, 98],
        "temp_c": [36.8, 37.9, 39.4, 37.1, 36.5],
    },
    index=pd.Index(["P1", "P2", "P3", "P4", "P5"], name="patient_id"),
)
```

**Expected Output**
```text
Every 2nd row: ['P1', 'P3', 'P5']
Reversed order: ['P5', 'P4', 'P3', 'P2', 'P1']
Hybrid subset:
            hr_bpm  temp_c
patient_id                
P2              98    37.9
P4              84    37.1
```

**Constraints**
- Do **not** hard-code integer column positions `0` and `2`; use `vitals.columns.get_loc(col)`.

<details><summary>Hint</summary>

`col_pos = [vitals.columns.get_loc(c) for c in ["hr_bpm", "temp_c"]]`, then `vitals.iloc[[1, 3], col_pos]`.

</details>

---

## Problem 9 (Advanced) — Dtype-Safe Conditional Reassignment (`int64` → `float64`)

**Problem Statement**
A medication table stores `dosage_mg` as `int64`. Under Pandas 2.2+, assigning floats (`* 0.5`) directly into an `int64` column via `.loc` raises a `FutureWarning` (and raises `TypeError`/`LossySetitemError` in Pandas 3.0!).

On a new DataFrame (leaving `meds` unchanged):
1. Widen `dosage_mg` to `"float64"` first so fractional doses are lossless.
2. For pediatric patients (`age < 12`), halve `dosage_mg` (`* 0.5`) AND set `review_flag = True` using CoW-safe `.loc`.
3. Print final `dosage_mg` dtype, pediatric row count, and the full updated DataFrame.

**Input**
```python
import pandas as pd

meds = pd.DataFrame({
    "patient_id": ["M1", "M2", "M3", "M4", "M5"],
    "age": [34, 8, 11, 52, 12],
    "dosage_mg": pd.Series([400, 300, 250, 500, 100], dtype="int64"),
    "review_flag": [False, False, False, False, False],
})
```

**Expected Output**
```text
dosage_mg dtype: float64
Pediatric rows updated: 2
  patient_id  age  dosage_mg  review_flag
0         M1   34      400.0        False
1         M2    8      150.0         True
2         M3   11      125.0         True
3         M4   52      500.0        False
4         M5   12      100.0        False
```

**Constraints**
- Zero warnings on Pandas 2.2+ and zero errors on Pandas 3.0 (`astype({"dosage_mg": "float64"})` before `.loc` assignment).
- Note `M5` has `age == 12`, which is **not** `< 12`.

<details><summary>Hint</summary>

`out = meds.astype({"dosage_mg": "float64"})` returns a brand-new copy with `dosage_mg` widened to `float64`. Then update `out.loc[ped_mask, "dosage_mg"] = out.loc[ped_mask, "dosage_mg"] * 0.5` and `out.loc[ped_mask, "review_flag"] = True`.

</details>

---

## Problem 10 (Advanced) — Dynamic Batch Cell Patching with Audit

**Problem Statement**
Write a function `apply_patches(df: pd.DataFrame, patches: list[tuple[str, str, float]]) -> tuple[pd.DataFrame, int, list[tuple[str, str]]]` that:
1. Works on a copy of `df` (never mutates the input!).
2. For each `(patient_id, metric, new_value)`:
   - If `patient_id` exists in `df.index` **and** `metric` exists in `df.columns`, update the cell via `.at[patient_id, metric] = new_value` and increment `applied_count`.
   - Otherwise, skip it and append `(patient_id, metric)` to `skipped`.
3. Returns `(updated_df, applied_count, skipped)`.

**Input**
```python
import pandas as pd

vitals = pd.DataFrame(
    {
        "hr_bpm": [72.0, 98.0, 115.0],
        "spo2": [99.0, 94.0, 89.0],
        "temp_c": [36.8, 37.9, 39.4],
    },
    index=pd.Index(["P1", "P2", "P3"], name="patient_id"),
)

patches = [
    ("P2", "spo2", 96.0),
    ("P3", "temp_c", 38.8),
    ("P99", "hr_bpm", 80.0),
    ("P1", "bp_sys", 120.0),
    ("P1", "hr_bpm", 75.0),
]
```

**Expected Output**
```text
Applied: 3
Skipped: [('P99', 'hr_bpm'), ('P1', 'bp_sys')]
Updated vitals:
            hr_bpm  spo2  temp_c
patient_id                      
P1            75.0  99.0    36.8
P2            98.0  96.0    37.9
P3           115.0  89.0    38.8
Original P2 spo2 intact: 94.0
```

**Constraints**
- Must use `.at` for valid single-cell updates and `.copy()` so `vitals` is untouched.
- Check membership against `updated.index` and `updated.columns` before calling `.at`.

<details><summary>Hint</summary>

Because `updated.index` and `updated.columns` are hash-backed `Index` objects, `pid in updated.index and col in updated.columns` is $O(1)$ per patch!

</details>

---

[Check Solutions](./solutions/day_13_solutions.md)
