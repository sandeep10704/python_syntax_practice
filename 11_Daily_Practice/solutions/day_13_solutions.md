# Day 13 — Solutions

> **Environment:** `pip install pandas>=2.2 numpy>=2.0`
> **Back to Problems:** [Day 13 Problems](../day_13.md)

---

## Solution 1 — Inclusive `.loc` vs Exclusive `.iloc` Slicing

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

loc_sub = vitals.loc["P102":"P104", "hr_bpm":"spo2"]
iloc_sub = vitals.iloc[1:3, 0:2]

print(f"loc shape: {loc_sub.shape} | index: {loc_sub.index.tolist()}")
print(loc_sub)
print(f"iloc shape: {iloc_sub.shape} | index: {iloc_sub.index.tolist()}")
print(iloc_sub)
```

**Output:**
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

**Explanation & Takeaway:** `.loc` slices by **label** inclusively on both axes; `.iloc` slices by **zero-based position** exclusively on stop. Mixing up stop inclusivity is one of the most common off-by-one bugs in Pandas.

---

## Solution 2 — Unsorted Integer Index Trap

```python
import pandas as pd

admissions = pd.DataFrame(
    {
        "hr_bpm": [80, 110, 92, 74, 88],
        "triage": ["yellow", "red", "yellow", "green", "green"],
    },
    index=pd.Index([405, 408, 401, 402, 403], name="admit_id"),
)

loc_slice = admissions.loc[401:403]
iloc_slice = admissions.iloc[1:4]

print(f"loc[401:403] shape: {loc_slice.shape} | admit_ids: {loc_slice.index.tolist()}")
print(f"iloc[1:4] shape: {iloc_slice.shape} | admit_ids: {iloc_slice.index.tolist()}")
```

**Output:**
```text
loc[401:403] shape: (3, 2) | admit_ids: [401, 402, 403]
iloc[1:4] shape: (3, 2) | admit_ids: [408, 401, 402]
```

**Explanation & Takeaway:** Even when index labels are integers, `.loc` **always** treats them as labels (never positions) and `.iloc` **always** treats them as positions (never labels). **Gotcha:** Note `loc[401:403]` only works here because both endpoints exist and are unique; if `401` were missing on an unsorted index, Pandas would raise `KeyError`.

---

## Solution 3 — Fast Scalar Read & Update with `.at` / `.iat`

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

updated = beds.copy()

old_temp = updated.at["B3", "temp_c"]
updated.at["B3", "temp_c"] = 38.6

old_spo2 = updated.iat[0, 1]
updated.iat[0, 1] = 97

print(f"B3 temp_c: {old_temp} -> {updated.at['B3', 'temp_c']}")
print(f"(0, 1) spo2: {old_spo2} -> {updated.iat[0, 1]}")
print(updated)
```

**Output:**
```text
B3 temp_c: 38.2 -> 38.6
(0, 1) spo2: 99 -> 97
        hr_bpm  spo2  temp_c
bed_id                      
B1          78    97    36.9
B2          95    93    37.8
B3         108    91    38.6
```

**Explanation & Takeaway:** `.at` and `.iat` are specialized scalar accessors that bypass Pandas' slice/list dispatch machinery, making single-cell reads/writes significantly faster inside unavoidable patch loops.

---

## Solution 4 — Controlling Return Types (Scalar vs Series vs DataFrame)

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

row_series = beds.loc["B2"]
row_df = beds.loc[["B2"]]
cell_scalar = beds.loc["B2", "temp_c"]
cell_df = beds.loc[["B2"], ["temp_c"]]

print(f"row_series: {type(row_series).__name__} | shape={row_series.shape}")
print(f"row_df: {type(row_df).__name__} | shape={row_df.shape}")
print(f"cell_scalar: {type(float(cell_scalar)).__name__} | value={cell_scalar}")
print(f"cell_df: {type(cell_df).__name__} | shape={cell_df.shape}")
```

**Output:**
```text
row_series: Series | shape=(3,)
row_df: DataFrame | shape=(1, 3)
cell_scalar: float | value=37.8
cell_df: DataFrame | shape=(1, 1)
```

**Explanation & Takeaway:** Scalar indexers collapse dimensions; single-element list indexers (`["B2"]`, `["temp_c"]`) preserve dimensions. Use list indexers whenever downstream functions expect a `DataFrame`.

---

## Solution 5 — Duplicate Index Labels & Safe Label Slicing

```python
import pandas as pd

er_queue = pd.DataFrame(
    {
        "patient": ["Alice", "Bob", "Carlos", "Diana", "Evan"],
        "wait_min": [2, 18, 4, 45, 22],
    },
    index=pd.Index(["RED", "YELLOW", "RED", "GREEN", "YELLOW"], name="triage_code"),
)

red_df = er_queue.loc["RED"]
green_df = er_queue.loc[["GREEN"]]
sliced = er_queue.sort_index().loc["GREEN":"RED"]

print(f"RED type: {type(red_df).__name__} | shape: {red_df.shape} | patients: {red_df['patient'].tolist()}")
print(f"GREEN type: {type(green_df).__name__} | shape: {green_df.shape} | patients: {green_df['patient'].tolist()}")
print(f"Sorted slice GREEN:RED shape: {sliced.shape}")
print(sliced)
```

**Output:**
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

**Explanation & Takeaway:** With duplicate index labels, `df.loc[label]` has a *data-dependent return type* (`DataFrame` for duplicates, `Series` for unique). Always wrap in a list (`df.loc[[label]]`) for predictable types, and call `.sort_index()` before label range slicing.

---

## Solution 6 — Eliminating Chained Assignment (CoW-Safe Multi-Column Update)

```python
import pandas as pd

vitals = pd.DataFrame({
    "patient_id": ["P1", "P2", "P3", "P4", "P5"],
    "spo2": [98, 90, 95, 88, 92],
    "alert": ["OK", "OK", "OK", "OK", "OK"],
    "priority": [3, 3, 3, 3, 3],
})

updated = vitals.copy()
crit_mask = updated["spo2"] < 92
updated.loc[crit_mask, ["alert", "priority"]] = ["CRITICAL", 1]

print(f"Critical count: {int(crit_mask.sum())}")
print(updated)
```

**Output:**
```text
Critical count: 2
  patient_id  spo2     alert  priority
0         P1    98        OK         3
1         P2    90  CRITICAL         1
2         P3    95        OK         3
3         P4    88  CRITICAL         1
4         P5    92        OK         3
```

**Explanation & Takeaway:** Combining row mask and column list inside a **single** `.loc[mask, cols] = vals` call performs one direct `__setitem__` on `updated`, eliminating chained indexing bugs completely under both Pandas 2.2 and 3.0 CoW.

---

## Solution 7 — Explicit Copy Isolation When Branching Subsets

```python
import pandas as pd

vitals = pd.DataFrame({
    "patient_id": ["P1", "P2", "P3", "P4"],
    "temp_c": [36.8, 39.2, 37.5, 40.1],
    "status": ["monitoring", "monitoring", "monitoring", "monitoring"],
})

escalated = vitals.loc[vitals["temp_c"] >= 39.0].copy()
escalated.loc[:, "status"] = "escalated"

print("escalated:")
print(escalated)
print(f"Original vitals status values: {vitals['status'].tolist()}")
print(f"Original unchanged: {(vitals['status'] == 'monitoring').all()}")
```

**Output:**
```text
escalated:
  patient_id  temp_c     status
1         P2    39.2  escalated
3         P4    40.1  escalated
Original vitals status values: ['monitoring', 'monitoring', 'monitoring', 'monitoring']
Original unchanged: True
```

**Explanation & Takeaway:** Under Copy-on-Write (Pandas 3.0 default), slicing shares underlying memory lazily and forks on write automatically. Calling `.copy()` explicitly guarantees identical warning-free isolation on Pandas 2.x without CoW enabled too.

---

## Solution 8 — Strided, Reversed & Hybrid Label-to-Position `.iloc`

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

every_second = vitals.iloc[::2]
reversed_df = vitals.iloc[::-1]
col_pos = [vitals.columns.get_loc(c) for c in ["hr_bpm", "temp_c"]]
hybrid = vitals.iloc[[1, 3], col_pos]

print(f"Every 2nd row: {every_second.index.tolist()}")
print(f"Reversed order: {reversed_df.index.tolist()}")
print("Hybrid subset:")
print(hybrid)
```

**Output:**
```text
Every 2nd row: ['P1', 'P3', 'P5']
Reversed order: ['P5', 'P4', 'P3', 'P2', 'P1']
Hybrid subset:
            hr_bpm  temp_c
patient_id                
P2              98    37.9
P4              84    37.1
```

**Explanation & Takeaway:** Resolving column names via `columns.get_loc()` keeps positional `.iloc` code resilient to column reordering upstream.

---

## Solution 9 — Dtype-Safe Conditional Reassignment (`int64` → `float64`)

```python
import pandas as pd

meds = pd.DataFrame({
    "patient_id": ["M1", "M2", "M3", "M4", "M5"],
    "age": [34, 8, 11, 52, 12],
    "dosage_mg": pd.Series([400, 300, 250, 500, 100], dtype="int64"),
    "review_flag": [False, False, False, False, False],
})

out = meds.astype({"dosage_mg": "float64"})
ped_mask = out["age"] < 12
out.loc[ped_mask, "dosage_mg"] = out.loc[ped_mask, "dosage_mg"] * 0.5
out.loc[ped_mask, "review_flag"] = True

print(f"dosage_mg dtype: {out['dosage_mg'].dtype}")
print(f"Pediatric rows updated: {int(ped_mask.sum())}")
print(out)
```

**Output:**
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

**Explanation & Takeaway:** Pandas 2.2+ warns and Pandas 3.0 forbids silently upcasting an `int64` column via partial `.loc` assignment of floats. Explicitly widening via `.astype({"dosage_mg": "float64"})` before `.loc` mutation keeps schemas strict and warning-free.

---

## Solution 10 — Dynamic Batch Cell Patching with Audit

```python
import pandas as pd


def apply_patches(
    df: pd.DataFrame,
    patches: list[tuple[str, str, float]],
) -> tuple[pd.DataFrame, int, list[tuple[str, str]]]:
    updated = df.copy()
    applied = 0
    skipped: list[tuple[str, str]] = []

    for pid, col, val in patches:
        if pid in updated.index and col in updated.columns:
            updated.at[pid, col] = val
            applied += 1
        else:
            skipped.append((pid, col))

    return updated, applied, skipped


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

updated_vitals, n_applied, skipped_patches = apply_patches(vitals, patches)

print(f"Applied: {n_applied}")
print(f"Skipped: {skipped_patches}")
print("Updated vitals:")
print(updated_vitals)
print(f"Original P2 spo2 intact: {vitals.at['P2', 'spo2']}")
```

**Output:**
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

**Explanation & Takeaway:** Guarding `.at` with `O(1)` index/column membership checks prevents accidental label insertion (`.at["P99", "hr_bpm"] = 80.0` would otherwise silently append a brand-new row with `NaN`s in other columns!) while keeping the source DataFrame immutable.
