# 11. 30-Day Active Recall Practice System

A structured **30-day, 300-problem** coding sprint built to lock Python, NumPy, Pandas, scikit-learn, PyTorch, and RAG syntax into muscle memory—through writing code, **not** rereading notes.

> **No spoilers rule:** Every `day_XX.md` file contains **problems, runnable inputs, expected outputs, constraints, and collapsible hints only**. All solutions live separately inside [`solutions/`](./solutions/).

---

## Active Recall Protocol (30–45 min / day)

1. **Attempt cold (no docs, no hints):** Write runnable Python for all 10 problems in a scratch file or notebook.
2. **Timebox:** Easy ~2–3 min · Medium ~4–6 min · Advanced ~7–10 min.
3. **Use hints only after 3 minutes stuck:** Expand `<details><summary>Hint</summary>` one problem at a time.
4. **Compare against `solutions/`:** Focus on *why* your solution differs (vectorization, modern API, Copy-on-Write safety, time/space complexity).
5. **Spaced re-drill:** Mark any problem where you needed a hint or got tripped up with `🔁` in your notes and redo it **3 days later** from scratch.

---

## Environment Setup (100% Offline — No API Keys Required)

Every problem uses self-contained Python fixtures (no external CSV downloads, no paid LLM endpoints).

```bash
# Python 3.11+ recommended
pip install "numpy>=2.0" "pandas>=2.2" "scikit-learn>=1.6" "torch>=2.6" "pydantic>=2.0"

# Optional for Days 29–30 LangChain / LangGraph stubs (works offline with fake/stub models)
pip install "langchain-core>=1.0" "langgraph"
```

| Phase | Days | Dependencies |
| :--- | :--- | :--- |
| Python Core & Collections | 01–05 | Python 3.11+ stdlib only |
| NumPy Vectorization | 06–10 | `numpy>=2.0` |
| Pandas Wrangling | 11–20 | `pandas>=2.2`, `numpy>=2.0` |
| ML & PyTorch | 21–25 | `scikit-learn>=1.6`, `pandas>=2.2`, `numpy>=2.0`, `torch>=2.6` |
| RAG & Capstone | 26–30 | Python stdlib + `numpy` + `pydantic>=2.0` (+ optional `langchain-core`/`langgraph`/`pandas`/`scikit-learn`/`torch` on Day 30) |

---

## 30-Day Progress Tracker

Edit `[ ]` → `[x]` as you finish each day.

| Done | Day | Theme | Focus Areas | Difficulty (E/M/A) | Score (`/10`) | Time | Date |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| [ ] | [Day 01](./day_01.md) | Lists, Tuples, Slicing & Comprehensions | Sequences, batching, nested comps | 4 / 4 / 2 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 02](./day_02.md) | Dictionaries, Sets & Nested JSON | Maps, views, deduplication, schemas | 4 / 4 / 2 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 03](./day_03.md) | `Counter`, `defaultdict` & `deque` | NLP n-grams, sliding windows, BFS | 4 / 4 / 2 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 04](./day_04.md) | `heapq`, `bisect`, Sorting & `itertools` | Top-k, CDF sampling, tie-breaking | 4 / 4 / 2 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 05](./day_05.md) | Mixed Python Core Mini-Sprints | Dataclasses, generators, decorators, regex | 4 / 4 / 2 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 06](./day_06.md) | NumPy Creation, Dtypes & Slicing | Views vs copies, ROI crops, memory | 4 / 4 / 2 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 07](./day_07.md) | NumPy Masking, Fancy Indexing & Sorting | `where`, `isin`, `argsort`, `searchsorted` | 4 / 4 / 2 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 08](./day_08.md) | Broadcasting, Reshaping & Stacking | `newaxis`, HWC↔CHW, patches, batch norm | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 09](./day_09.md) | Aggregations, Stats & Linear Algebra | `axis`, `keepdims`, `einsum`, SVD, cosine | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 10](./day_10.md) | `default_rng`, Vectorization & CV/ML Kernels | IoU, NMS, softmax, BCE, `trapezoid` | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 11](./day_11.md) | Pandas Creation, Dtypes & In-Memory I/O | `StringDtype`, `category`, `Int64`, JSONL | 4 / 4 / 2 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 12](./day_12.md) | Boolean Filtering & Column Selection | `isin`, `between`, `query`, `nlargest` | 4 / 4 / 2 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 13](./day_13.md) | `loc` vs `iloc` & Safe Assignment | `.at`/`.iat`, duplicate index, CoW | 4 / 4 / 2 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 14](./day_14.md) | Adding, Updating, Deleting & Casting | `assign`, `np.select`, `cut`/`qcut`, dedup | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 15](./day_15.md) | Missing Values & Data Cleaning | `dropna`, `ffill`/`bfill`, `interpolate`, audits | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 16](./day_16.md) | `groupby().agg()` & Named Aggregations | Multi-key, `observed=True`, `dropna=False` | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 17](./day_17.md) | `transform()` vs `filter()` vs `apply()` | Z-scores, shares, ranks, running totals | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 18](./day_18.md) | `merge()`, `join()`, `concat()` & `merge_asof()` | `validate=`, `indicator=`, anti-joins | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 19](./day_19.md) | `apply` vs `map` vs Vectorized Ops & `pipe` | `DataFrame.map`, refactoring loops | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 20](./day_20.md) | `.str`, `.dt` Time-Series & Reshaping | `resample`, `rolling`, `shift`, `pivot_table`, `melt` | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 21](./day_21.md) | ML Data Preprocessing & Splits | Leakage-free impute, `GroupKFold`, `TimeSeriesSplit` | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 22](./day_22.md) | Encoding, Scaling & Feature Engineering | `OHE`, `TargetEncoder`, cyclical, `Tfidf`, `CT` | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 23](./day_23.md) | Model Training, Evaluation & Pipelines | `GridSearchCV`, `RMSE`, threshold tuning, `joblib` | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 24](./day_24.md) | PyTorch Tensors, Shapes & Vectorized Ops | `from_numpy`, `permute`, `gather`, `einsum`, masks | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 25](./day_25.md) | Autograd, DataLoaders & Training Loops | `backward`, `collate_fn`, AMP, `weights_only=True` | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 26](./day_26.md) | RAG Document Cleaning & Metadata | PDF cleanup, hashing, JSONL streaming | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 27](./day_27.md) | Text Splitting & Chunking Algorithms | Recursive, token, markdown, code, semantic | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 28](./day_28.md) | Embeddings, Dense Retrieval & Vector Stores | Cosine, top-k, MMR, pre-filter, upsert | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 29](./day_29.md) | Hybrid Retrieval, Citations & Structured Outputs | BM25, RRF, Recall@k/MRR, Pydantic v2, LCEL | 3 / 4 / 3 | `__ / 10` | `__ min` | `____-__-__` |
| [ ] | [Day 30](./day_30.md) | Capstone Mixed End-to-End AI Sprints | Python + NumPy + Pandas + ML + PyTorch + RAG | 2 / 5 / 3 | `__ / 10` | `__ min` | `____-__-__` |

**Overall Target:** `___ / 300` problems solved cold · Streak best: `__` days

---

## Weak-Spot Log (Fill In As You Go)

| Date | Day / Problem # | Syntax / API Forgotten | Link to Review | Redo Date (+3 days) | Fixed? |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `____-__-__` | `Day __ #__` | | | `____-__-__` | [ ] |
| `____-__-__` | `Day __ #__` | | | `____-__-__` | [ ] |
| `____-__-__` | `Day __ #__` | | | `____-__-__` | [ ] |

---

## Solutions Index (Open Only After Solving!)

<details>
<summary>Expand links to all 30 solution files</summary>

- **Days 01–05 (Python Core):** [Day 01](./solutions/day_01_solutions.md) · [Day 02](./solutions/day_02_solutions.md) · [Day 03](./solutions/day_03_solutions.md) · [Day 04](./solutions/day_04_solutions.md) · [Day 05](./solutions/day_05_solutions.md)
- **Days 06–10 (NumPy):** [Day 06](./solutions/day_06_solutions.md) · [Day 07](./solutions/day_07_solutions.md) · [Day 08](./solutions/day_08_solutions.md) · [Day 09](./solutions/day_09_solutions.md) · [Day 10](./solutions/day_10_solutions.md)
- **Days 11–15 (Pandas Core):** [Day 11](./solutions/day_11_solutions.md) · [Day 12](./solutions/day_12_solutions.md) · [Day 13](./solutions/day_13_solutions.md) · [Day 14](./solutions/day_14_solutions.md) · [Day 15](./solutions/day_15_solutions.md)
- **Days 16–20 (Pandas Advanced):** [Day 16](./solutions/day_16_solutions.md) · [Day 17](./solutions/day_17_solutions.md) · [Day 18](./solutions/day_18_solutions.md) · [Day 19](./solutions/day_19_solutions.md) · [Day 20](./solutions/day_20_solutions.md)
- **Days 21–25 (ML & PyTorch):** [Day 21](./solutions/day_21_solutions.md) · [Day 22](./solutions/day_22_solutions.md) · [Day 23](./solutions/day_23_solutions.md) · [Day 24](./solutions/day_24_solutions.md) · [Day 25](./solutions/day_25_solutions.md)
- **Days 26–30 (RAG & Capstone):** [Day 26](./solutions/day_26_solutions.md) · [Day 27](./solutions/day_27_solutions.md) · [Day 28](./solutions/day_28_solutions.md) · [Day 29](./solutions/day_29_solutions.md) · [Day 30](./solutions/day_30_solutions.md)

</details>

---

## Related Notes

- [Master Handbook README](../README.md)
- [Quick Revision Cheatsheets](../10_Quick_Revision/python_one_page_cheatsheet.md) · [NumPy](../10_Quick_Revision/numpy_one_page_cheatsheet.md) · [Pandas](../10_Quick_Revision/pandas_one_page_cheatsheet.md) · [Common Mistakes](../10_Quick_Revision/common_python_mistakes.md)
- [Topic Practice Worksheets](../09_Practice/python_syntax_exercises.md)
