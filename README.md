# Python Syntax & Practical Reference Handbook

A concise, project-first Python reference handbook built for fast syntax recall, interview preparation, and day-to-day ML, Deep Learning, Computer Vision, and Generative AI implementation.

> **Who this is for:** Developers who already know programming, OOP, DSA, and basic Python—no absolute-beginner walkthroughs or textbook theory dumps. Open the exact file you need, grab the idiom, check the gotcha, and keep building.

---

## Target Versions & Modern API Standards

| Stack Component | Target Version | Key Modern API Highlights |
| :--- | :--- | :--- |
| **Python** | **3.11+** | Built-in generics (`list[str]`), union `X \| Y`, `match`/`case`, `Self`, `ExceptionGroup`, `tomllib`, f-string `f"{x=}"` |
| **NumPy** | **2.x** | Default `int64` on 64-bit OS, `np.random.default_rng()`, `np.isin` (replaces `np.in1d`), `np.vstack` (replaces `np.row_stack`), `np.trapezoid` (replaces `np.trapz`) |
| **Pandas** | **2.x / 3.0** | Copy-on-Write (mandatory in 3.0), `StringDtype`/`"string"` default in 3.0, `DataFrame.map()` (replaces deprecated/removed `applymap()`), `ffill()`/`bfill()`, `observed=True` |
| **scikit-learn** | **1.6 / 1.7+** | `OneHotEncoder(sparse_output=False)`, `root_mean_squared_error` (replaces `squared=False`), `ColumnTransformer` + `Pipeline`, `set_output(transform="pandas")` |
| **PyTorch** | **2.x (2.6+)** | `torch.load(..., weights_only=True)` default, `torch.amp.autocast("cuda", dtype=torch.bfloat16)`, `torch.amp.GradScaler("cuda")`, `torch.compile()` |
| **LangChain** | **v1.0+** | Modular packages (`langchain-core`, `langchain-openai`, `langchain-chroma`, `langchain-huggingface`, `langchain-text-splitters`), LCEL (`\|`), `create_agent`, `with_structured_output`; legacy chains moved to `langchain-classic` |
| **LangGraph** | **Current** | `StateGraph`, `START`/`END`, `MessagesState`, `add_messages`, `ToolNode`, `tools_condition`, `MemorySaver`, `interrupt()` & `Command()` |
| **OpenAI SDK** | **Current** | `client.responses.create()` / `client.responses.parse()` alongside `client.chat.completions.create()` |

---

## Quick Jump by Goal

| Goal | Start Here |
| :--- | :--- |
| **5-minute interview refresh** | [Python One-Page](10_Quick_Revision/python_one_page_cheatsheet.md) · [NumPy One-Page](10_Quick_Revision/numpy_one_page_cheatsheet.md) · [Pandas One-Page](10_Quick_Revision/pandas_one_page_cheatsheet.md) · [Common Mistakes](10_Quick_Revision/common_python_mistakes.md) |
| **DSA & Pythonic coding** | [Collections Module](01_Python_Collections/collections_module.md) · [Sorting & Custom Keys](01_Python_Collections/sorting_and_custom_keys.md) · [Time Complexity](01_Python_Collections/time_complexity.md) · [Array & Matrix Patterns](08_Practical_Coding_Patterns/array_and_matrix_patterns.md) |
| **Data wrangling sprint** | [loc vs iloc](03_Pandas/loc_iloc.md) · [GroupBy & Agg](03_Pandas/groupby_and_aggregation.md) · [Merge, Join, Concat](03_Pandas/merge_join_concat.md) · [apply vs map vs Vectorized](03_Pandas/apply_map_lambda.md) · [Pandas Cheatsheet](03_Pandas/pandas_cheatsheet.md) |
| **Tabular ML pipeline** | [Preprocessing](04_Machine_Learning/data_preprocessing.md) · [Encoding & Scaling](04_Machine_Learning/encoding_and_scaling.md) · [Evaluation](04_Machine_Learning/model_evaluation.md) · [Pipelines](04_Machine_Learning/scikit_learn_pipeline.md) |
| **PyTorch DL training** | [Tensors](05_Deep_Learning/pytorch_tensors.md) · [Dataset & DataLoader](05_Deep_Learning/datasets_and_dataloaders.md) · [Training Loops](05_Deep_Learning/training_loops.md) · [Saving & Loading](05_Deep_Learning/model_saving_loading.md) |
| **RAG & Agentic AI apps** | [LangChain Basics](06_Generative_AI/langchain_basics.md) · [RAG Pipeline](06_Generative_AI/rag_pipeline.md) · [LangGraph Basics](06_Generative_AI/langgraph_basics.md) · [Structured Outputs & Tools](06_Generative_AI/structured_outputs_and_tools.md) |
| **Hands-on drills** | [30-Day Active Recall](11_Daily_Practice/README.md) · [Syntax](09_Practice/python_syntax_exercises.md) · [Collections](09_Practice/collections_exercises.md) · [NumPy](09_Practice/numpy_exercises.md) · [Pandas](09_Practice/pandas_exercises.md) · [ML](09_Practice/ml_implementation_exercises.md) · [RAG](09_Practice/rag_implementation_exercises.md) |

---

## Recommended Learning & Revision Sequence

```text
Phase 1: Core Speed & Recall (1–2 days)
  00_Python_Refresher → 01_Python_Collections → 07_Python_Utilities

Phase 2: Numerical & Tabular Mastery (3–4 days)  [HIGH PRIORITY]
  02_NumPy → 03_Pandas → 09_Practice (numpy + pandas)

Phase 3: ML & Deep Learning Workflows (2–3 days)
  04_Machine_Learning → 05_Deep_Learning → 09_Practice (ml)

Phase 4: Modern GenAI & Engineering Patterns (2–3 days)
  06_Generative_AI → 08_Practical_Coding_Patterns → 09_Practice (rag)

Phase 5: Rapid Revision & Active Recall (ongoing / 30-day sprint)
  10_Quick_Revision → 11_Daily_Practice (300 runnable coding drills)
```

---

## Complete Table of Contents

### 00. Python Refresher
Core Python 3.11+ syntax, idioms, and object-oriented features.

- [variables_and_data_types.md](00_Python_Refresher/variables_and_data_types.md) — mutability, identity vs equality, unpacking, truthiness, numeric types
- [strings.md](00_Python_Refresher/strings.md) — f-strings, slicing, formatting specs, encoding, core string methods
- [operators_and_comprehensions.md](00_Python_Refresher/operators_and_comprehensions.md) — walrus operator, `match`/`case`, list/dict/set comprehensions, generator expressions
- [functions_and_lambda.md](00_Python_Refresher/functions_and_lambda.md) — `*args`/`**kwargs`, positional-only & keyword-only params, closures, lambdas
- [oop.md](00_Python_Refresher/oop.md) — dataclasses, dunder methods, properties, `__slots__`, inheritance, ABC & `Protocol`
- [iterators_generators_decorators.md](00_Python_Refresher/iterators_generators_decorators.md) — iterator protocol, `yield`/`yield from`, decorators, context managers
- [file_handling.md](00_Python_Refresher/file_handling.md) — `open()` modes, encodings, streaming large files, context managers, `pathlib` bridge
- [exception_handling.md](00_Python_Refresher/exception_handling.md) — `try`/`except`/`else`/`finally`, custom exceptions, chaining, `ExceptionGroup`, `add_note()`

### 01. Python Collections
Built-in containers, `collections` module, `heapq`, `bisect`, custom sorting, and Big-O lookup.

- [lists.md](01_Python_Collections/lists.md) — slicing, mutating methods, shallow vs deep copy, nested list pitfalls
- [tuples.md](01_Python_Collections/tuples.md) — immutability, unpacking, dict keys, tuple vs list vs dataclass
- [dictionaries.md](01_Python_Collections/dictionaries.md) — `get`, `setdefault`, `update`, merge (`|`, `|=`), dict views, nested dicts
- [sets.md](01_Python_Collections/sets.md) — set algebra, `frozenset`, deduplication, hashability rules
- [collections_module.md](01_Python_Collections/collections_module.md) — `Counter`, `defaultdict`, `deque`, `OrderedDict`, `namedtuple`, `ChainMap`, plus `heapq` & `bisect`
- [sorting_and_custom_keys.md](01_Python_Collections/sorting_and_custom_keys.md) — stability, multi-key sorting, `itemgetter`/`attrgetter`, `cmp_to_key`, top-k
- [time_complexity.md](01_Python_Collections/time_complexity.md) — Big-O reference across `list`, `tuple`, `dict`, `set`, `deque`, `heapq`, `bisect`

### 02. NumPy *(Special Priority)*
Modern NumPy 2.x vectorization, broadcasting, dimensions, linear algebra, and ML/CV preprocessing.

- [array_creation.md](02_NumPy/array_creation.md) — `array`, `zeros`, `ones`, `arange`, `linspace`, `dtype`, `shape`, `ndim`, `size`
- [indexing_and_slicing.md](02_NumPy/indexing_and_slicing.md) — views vs copies, boolean masking, fancy indexing, `where`, `isin`
- [array_operations.md](02_NumPy/array_operations.md) — ufuncs, `unique`, `sort`, `argsort`, `clip`, `trapezoid`, vectorization vs loops
- [broadcasting.md](02_NumPy/broadcasting.md) — the 3 broadcasting rules, shape alignment tables, `newaxis`, pairwise distances
- [reshaping_and_dimensions.md](02_NumPy/reshaping_and_dimensions.md) — `reshape`, `flatten` vs `ravel`, `transpose`, `concatenate`, `stack`, `vstack`, `hstack`, HWC↔CHW
- [aggregation_and_statistics.md](02_NumPy/aggregation_and_statistics.md) — `axis=0` vs `axis=1`, `keepdims`, `mean`, `std`, `argmax`, NaN-safe ops, softmax
- [linear_algebra.md](02_NumPy/linear_algebra.md) — `@`, `matmul`, `dot`, `einsum`, `norm`, `solve`, `svd`, cosine similarity, PCA
- [random_module.md](02_NumPy/random_module.md) — `default_rng()` Generator API, reproducibility, sampling, shuffling, splits
- [numpy_cheatsheet.md](02_NumPy/numpy_cheatsheet.md) — compact NumPy 2.x lookup & ML preprocessing recipes

### 03. Pandas *(Special Priority)*
Deep, practical Pandas 2.x / 3.0 handbook with realistic datasets and ML preprocessing workflows.

- [series_and_dataframes.md](03_Pandas/series_and_dataframes.md) — creation, inspection (`head`, `info`, `describe`), dtypes, `StringDtype`, `category`
- [data_loading_and_saving.md](03_Pandas/data_loading_and_saving.md) — CSV, Excel, JSON/JSONL, Parquet, Feather, SQL, chunked reads
- [indexing_and_filtering.md](03_Pandas/indexing_and_filtering.md) — boolean masks, `isin`, `between`, `query`, `nlargest`/`nsmallest`, CoW
- [loc_iloc.md](03_Pandas/loc_iloc.md) — `loc` vs `iloc` deep dive, `.at`/`.iat`, safe assignment without chained indexing
- [adding_updating_deleting.md](03_Pandas/adding_updating_deleting.md) — `assign`, `np.where`/`np.select`, `cut`/`qcut`, `drop`, duplicates, type conversion
- [missing_values.md](03_Pandas/missing_values.md) — `isna`, `dropna`, `fillna`, `ffill`/`bfill`, `interpolate`, `pd.NA` vs `np.nan`
- [groupby_and_aggregation.md](03_Pandas/groupby_and_aggregation.md) — `agg` vs `transform` vs `filter` vs `apply`, named aggregations, `observed=True`
- [merge_join_concat.md](03_Pandas/merge_join_concat.md) — `merge` vs `join` vs `concat`, `validate`, `indicator`, `merge_asof`
- [sorting_and_ranking.md](03_Pandas/sorting_and_ranking.md) — `sort_values`, `sort_index`, `rank`, `value_counts`, deduping latest records
- [apply_map_lambda.md](03_Pandas/apply_map_lambda.md) — `apply` vs `Series.map` vs `DataFrame.map` (replaces `applymap`) vs vectorized ops, `pipe`
- [string_and_datetime_operations.md](03_Pandas/string_and_datetime_operations.md) — `.str` accessor, `.dt` accessor, timezones, `resample`, `rolling`, lag features
- [pivot_tables.md](03_Pandas/pivot_tables.md) — `pivot`, `pivot_table`, `crosstab`, `melt`, `stack`/`unstack`, `explode`
- [performance_optimization.md](03_Pandas/performance_optimization.md) — vectorization, downcasting, `category`, chunking, Parquet pruning, avoiding fragmentation
- [pandas_cheatsheet.md](03_Pandas/pandas_cheatsheet.md) — dense Pandas 2.x/3.0 lookup & key comparison matrices

### 04. Machine Learning (scikit-learn 1.6/1.7+)
Leakage-free tabular ML workflows from raw DataFrames to saved pipelines.

- [data_preprocessing.md](04_Machine_Learning/data_preprocessing.md) — imputation, outlier clipping, missing indicators, leakage prevention
- [train_test_split.md](04_Machine_Learning/train_test_split.md) — stratified splits, 3-way splits, `KFold`, `GroupKFold`, `TimeSeriesSplit`
- [encoding_and_scaling.md](04_Machine_Learning/encoding_and_scaling.md) — `OneHotEncoder(sparse_output=False)`, `OrdinalEncoder`, `TargetEncoder`, scalers
- [feature_engineering.md](04_Machine_Learning/feature_engineering.md) — polynomials, binning, cyclical features, `TfidfVectorizer`, feature selection
- [model_training.md](04_Machine_Learning/model_training.md) — estimator API, CV, `GridSearchCV`/`RandomizedSearchCV`, `class_weight`, `joblib`
- [model_evaluation.md](04_Machine_Learning/model_evaluation.md) — classification metrics, ROC/PR, threshold tuning, `root_mean_squared_error`
- [scikit_learn_pipeline.md](04_Machine_Learning/scikit_learn_pipeline.md) — `Pipeline`, `ColumnTransformer`, custom transformers, end-to-end template

### 05. Deep Learning (PyTorch 2.x / 2.6+)
Shape-annotated PyTorch patterns for CV, NLP, and tabular deep learning.

- [pytorch_tensors.md](05_Deep_Learning/pytorch_tensors.md) — creation, `from_numpy()` zero-copy bridge, dtypes, devices, Pandas→Tensor
- [tensor_operations.md](05_Deep_Learning/tensor_operations.md) — `view`/`reshape`/`contiguous`, `permute`, `cat`/`stack`, `einsum`, NumPy↔PyTorch map
- [autograd_and_gradients.md](05_Deep_Learning/autograd_and_gradients.md) — `requires_grad`, `backward`, `no_grad` vs `inference_mode`, gradient clipping
- [datasets_and_dataloaders.md](05_Deep_Learning/datasets_and_dataloaders.md) — custom `Dataset`, `DataLoader` tuning, `collate_fn`, padding, CV transforms
- [neural_networks.md](05_Deep_Learning/neural_networks.md) — `nn.Module`, layers, `Sequential`/`ModuleList`, losses & logits rules, freezing
- [training_loops.md](05_Deep_Learning/training_loops.md) — train/eval template, `AdamW`, schedulers, `torch.amp.autocast`, `torch.compile`
- [gpu_and_cuda.md](05_Deep_Learning/gpu_and_cuda.md) — device-agnostic `cuda`/`mps`/`cpu`, memory debugging, OOM fixes, TF32, DDP overview
- [model_saving_loading.md](05_Deep_Learning/model_saving_loading.md) — `weights_only=True`, `state_dict`, full checkpoints, `map_location`, `safetensors`

### 06. Generative AI (LangChain v1.0+, LangGraph, OpenAI SDK)
Verified modern APIs with clear Current vs Deprecated migration notes.

- [embeddings.md](06_Generative_AI/embeddings.md) — OpenAI & HuggingFace embeddings, batching, cosine similarity, normalization
- [llm_api_patterns.md](06_Generative_AI/llm_api_patterns.md) — Responses API & Chat Completions, streaming, async, retries, timeouts
- [langchain_basics.md](06_Generative_AI/langchain_basics.md) — v1.0 package split, LCEL (`|`), messages, `init_chat_model`, deprecated chain table
- [document_loaders.md](06_Generative_AI/document_loaders.md) — `Document`, PDF/CSV/JSON/Web loaders, `lazy_load()`, metadata enrichment
- [text_splitters.md](06_Generative_AI/text_splitters.md) — `langchain-text-splitters`, recursive/token/markdown/code splitters, overlap tuning
- [vector_databases.md](06_Generative_AI/vector_databases.md) — `InMemoryVectorStore`, `Chroma`, `FAISS`, metadata filtering, upserts
- [retrievers.md](06_Generative_AI/retrievers.md) — `as_retriever`, MMR, score thresholds, hybrid BM25 + dense RRF, reranking
- [rag_pipeline.md](06_Generative_AI/rag_pipeline.md) — modern LCEL RAG with citations, conversational RAG, streaming, eval checklist
- [langgraph_basics.md](06_Generative_AI/langgraph_basics.md) — `StateGraph`, `MessagesState`, `ToolNode`, `MemorySaver`, `interrupt` & `Command`
- [structured_outputs_and_tools.md](06_Generative_AI/structured_outputs_and_tools.md) — Pydantic v2, `with_structured_output`, `responses.parse`, `@tool`, `create_agent`

### 07. Python Utilities
Standard library power tools for clean, fast production code.

- [itertools.md](07_Python_Utilities/itertools.md) — `chain`, `islice`, `groupby`, `product`, `combinations`, `pairwise`, batching
- [functools.md](07_Python_Utilities/functools.md) — `lru_cache`, `cache`, `partial`, `reduce`, `wraps`, `singledispatch`, `cached_property`
- [collections.md](07_Python_Utilities/collections.md) — practical recipes combining `collections`, `heapq`, `bisect`, `itertools`
- [pathlib_and_os.md](07_Python_Utilities/pathlib_and_os.md) — `Path` vs `os.path`, `rglob`, `shutil`, env vars, `tempfile`
- [json_and_csv.md](07_Python_Utilities/json_and_csv.md) — custom JSON serializers, streaming JSONL, `DictReader`/`DictWriter`, `tomllib`
- [regex.md](07_Python_Utilities/regex.md) — `re` API, named groups, lookarounds, lazy matching, log/markdown cleaning
- [typing.md](07_Python_Utilities/typing.md) — Python 3.11+ generics, `TypedDict`, `Protocol`, `TypeVar`, `Self`, `Annotated`, `ParamSpec`
- [logging.md](07_Python_Utilities/logging.md) — module loggers, rotating handlers, formatters, `logger.exception()`, JSON logs

### 08. Practical Coding Patterns
Copy-pasteable engineering and interview patterns across data, files, APIs, and debugging.

- [data_manipulation.md](08_Practical_Coding_Patterns/data_manipulation.md) — grouping, flattening, order-preserving dedup, streaming pipelines
- [array_and_matrix_patterns.md](08_Practical_Coding_Patterns/array_and_matrix_patterns.md) — grids, BFS/DFS, prefix sums, sliding window, two pointers, NumPy equivalents
- [dictionary_patterns.md](08_Practical_Coding_Patterns/dictionary_patterns.md) — inverted index, deep merge, dispatch tables, bijections, dot-key flattening
- [file_processing.md](08_Practical_Coding_Patterns/file_processing.md) — atomic writes, multi-GB streaming, parallel workers, JSONL batches, hashing
- [api_and_json_processing.md](08_Practical_Coding_Patterns/api_and_json_processing.md) — pagination, exponential backoff, `429` handling, Pydantic validation, async fan-out
- [debugging_patterns.md](08_Practical_Coding_Patterns/debugging_patterns.md) — `f"{x=}"`, `pdb`, timing context manager, `tracemalloc`, PyTorch/Pandas hooks

### 09. Practice Worksheets
Structured Easy / Medium / Advanced problems with separate collapsible solutions.

- [python_syntax_exercises.md](09_Practice/python_syntax_exercises.md) — 12 core Python 3.11+ problems
- [collections_exercises.md](09_Practice/collections_exercises.md) — 12 collections, `heapq`, `bisect`, and interview problems
- [numpy_exercises.md](09_Practice/numpy_exercises.md) — 12 broadcasting, linear algebra, and CV vectorization problems
- [pandas_exercises.md](09_Practice/pandas_exercises.md) — 12 realistic analytics & ML preprocessing problems
- [ml_implementation_exercises.md](09_Practice/ml_implementation_exercises.md) — 10 scikit-learn & PyTorch implementation problems
- [rag_implementation_exercises.md](09_Practice/rag_implementation_exercises.md) — 10 chunking, retrieval, LCEL, structured output & LangGraph problems

### 10. Quick Revision
Dense single-page cheatsheets and the highest-impact bug field guide.

- [python_one_page_cheatsheet.md](10_Quick_Revision/python_one_page_cheatsheet.md) — core Python 3.11+ on one screen
- [numpy_one_page_cheatsheet.md](10_Quick_Revision/numpy_one_page_cheatsheet.md) — NumPy 2.x on one screen
- [pandas_one_page_cheatsheet.md](10_Quick_Revision/pandas_one_page_cheatsheet.md) — Pandas 2.x/3.0 on one screen
- [common_python_mistakes.md](10_Quick_Revision/common_python_mistakes.md) — top 30+ ❌ vs ✅ bugs across Python, NumPy, Pandas, ML, PyTorch, and GenAI

### 11. 30-Day Active Recall Practice System
300 unique, runnable coding problems (30 days × 10 problems) with hints, progress tracker, and separate `solutions/` directory.

- [11_Daily_Practice/README.md](11_Daily_Practice/README.md) — 30-day progress tracker, active recall protocol, offline setup, and day/solution index
- **Days 01–05:** Python collections, comprehensions, `Counter`/`defaultdict`/`deque`, `heapq`/`bisect`/`itertools`, core mini-sprints
- **Days 06–10:** NumPy creation, masking, broadcasting, reshaping, linalg, `default_rng`, CV/ML kernels
- **Days 11–20:** Pandas dtypes, filtering, `loc`/`iloc`, cleaning, `groupby().agg()`/`transform()`, `merge`/`concat`/`merge_asof`, `apply`/`map`/vectorized, `.str`/`.dt`/`pivot_table`
- **Days 21–25:** scikit-learn preprocessing, splits, encoding, pipelines, evaluation, PyTorch tensors, autograd, DataLoaders, training loops
- **Days 26–30:** RAG document cleaning, chunking, dense/hybrid retrieval, citations, structured outputs, and capstone mixed sprints

---

## How Each File Is Organized

1. **Brief introduction** + version compatibility note (where relevant)
2. **Important syntax** reference table
3. **Commonly used methods & functions** table
4. **Syntax examples with expected outputs** (copy-pasteable Python 3.11+)
5. **Practical real-world examples** (ML, DL, CV, RAG, backend)
6. **Common mistakes & solutions** (`❌` vs `✅`)
7. **When to use each method** decision matrix
8. **Practice exercises** (Easy / Medium / Advanced with collapsible solutions)
9. **Quick revision summary** + **Related notes** links
# python_syntax_practice
