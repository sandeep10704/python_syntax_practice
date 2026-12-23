# Common Python, Data & AI Mistakes (Field Guide)

> **Top 35 real-world & interview bugs** across Core Python, Collections, NumPy 2.x, Pandas 2.x/3.0, scikit-learn, PyTorch 2.6+, and LangChain v1.0+ / LangGraph.
> Related: [Python Cheatsheet](python_one_page_cheatsheet.md) · [NumPy Cheatsheet](numpy_one_page_cheatsheet.md) · [Pandas Cheatsheet](pandas_one_page_cheatsheet.md) · [00_Python_Refresher](../00_Python_Refresher/) · [01_Python_Collections](../01_Python_Collections/) · [02_NumPy](../02_NumPy/) · [03_Pandas](../03_Pandas/) · [04_Machine_Learning](../04_Machine_Learning/) · [05_Deep_Learning](../05_Deep_Learning/) · [06_Generative_AI](../06_Generative_AI/)

---

## Core Python (1–6)

### 1. Mutable default argument
- ❌ `def add_item(x, items=[]): items.append(x); return items`
- ✅ `def add_item(x, items=None): items = [] if items is None else items; items.append(x); return items`
- **Why:** Default values are evaluated once at function definition, so every call shares the same list.

### 2. Late-binding closures in loops / comprehensions
- ❌ `fns = [lambda x: x + i for i in range(3)]  # all return x + 2`
- ✅ `fns = [lambda x, i=i: x + i for i in range(3)]`
- **Why:** Closures look up `i` when called (after the loop ends), unless captured as a default arg.

### 3. Using `==` instead of `is` for `None` (or `is` for values)
- ❌ `if x == None:` / `if s is "hello":`
- ✅ `if x is None:` / `if s == "hello":`
- **Why:** Custom `__eq__` can lie about `None`; `is` checks memory identity, not equality (interning is unreliable).

### 4. Shallow copy aliasing on nested structures
- ❌ `grid = [[0] * 3] * 3; grid[0][0] = 1  # mutates all 3 rows!`
- ✅ `grid = [[0] * 3 for _ in range(3)]` (or `copy.deepcopy(obj)`)
- **Why:** Multiplying a list duplicates references to the exact same inner list object.

### 5. Floating-point equality with `==`
- ❌ `if 0.1 + 0.2 == 0.3:` *(evaluates `False`!)*
- ✅ `if math.isclose(0.1 + 0.2, 0.3):`
- **Why:** Binary IEEE-754 floats cannot represent most decimal fractions exactly.

### 6. Bare `except:` swallowing bugs & `Ctrl+C`
- ❌ `try: run() except: pass`
- ✅ `try: run() except (ValueError, KeyError) as e: log.exception(e)`
- **Why:** Bare `except:` catches `KeyboardInterrupt`, `SystemExit`, and hides real typos/logic errors.

---

## Collections & Iteration (7–11)

### 7. Mutating a list/dict while iterating over it
- ❌ `for x in nums: if x < 0: nums.remove(x)  # skips elements!`
- ✅ `nums = [x for x in nums if x >= 0]` (or iterate `list(d.keys())`)
- **Why:** Removing shifts indices mid-loop in lists and raises `RuntimeError` in dicts/sets.

### 8. Empty set literal confusion (`{}` is a dict)
- ❌ `seen = {}; seen.add("a")  # AttributeError!`
- ✅ `seen = set()`
- **Why:** `{}` always creates an empty `dict`; only non-empty `{1, 2}` creates a `set`.

### 9. Single-element tuple missing trailing comma
- ❌ `t = ("only")  # str, not tuple!`
- ✅ `t = ("only",)`
- **Why:** Parentheses only group expressions; the comma is what creates a tuple.

### 10. O(n²) membership test or string concatenation in a loop
- ❌ `if x in big_list:` / `s += chunk` inside a loop
- ✅ `big_set = set(big_list); if x in big_set:` / `s = "".join(chunks)`
- **Why:** `list` lookup is O(n) vs `set` O(1); immutable `str` concatenation copies the whole buffer each step.

### 11. Reusing an exhausted generator / iterator
- ❌ `g = (x*2 for x in nums); s = sum(g); m = max(g)  # ValueError!`
- ✅ Materialize once: `vals = [x*2 for x in nums]`
- **Why:** Iterators yield each element exactly once and are empty afterward.

---

## NumPy 2.x (12–16)

### 12. Assuming a slice is a copy (silent aliasing)
- ❌ `sub = a[1:3]; sub[:] = 0  # silently zeroes `a`!`
- ✅ `sub = a[1:3].copy()`
- **Why:** Basic slicing returns a view sharing memory; only fancy/boolean indexing returns a copy.

### 13. Python `and`/`or`/`not` on boolean arrays
- ❌ `a[(a > 0) and (a < 5)]  # ValueError: truth value ambiguous`
- ✅ `a[(a > 0) & (a < 5)]`
- **Why:** Elementwise array logic requires bitwise `&`, `|`, `~` with parentheses due to precedence.

### 14. Broadcasting trap: `(N,)` vs `(N, 1)`
- ❌ `y_pred = np.ones((32, 1)); diff = y_pred - y_true  # where y_true is (32,) -> (32, 32)!`
- ✅ Explicitly check `.shape` and use `keepdims=True` or `x[:, None]`
- **Why:** Combining `(N, 1)` and `(N,)` silently broadcasts into an `(N, N)` matrix instead of `(N, 1)`.

### 15. Using removed NumPy 1.x aliases or ignoring NEP 50
- ❌ `np.float_`, `np.NaN`, `np.row_stack`, `np.in1d`, `np.array(x, copy=False)`
- ✅ `np.float64`, `np.nan`, `np.vstack`, `np.isin`, `np.asarray(x)`
- **Why:** NumPy 2.0 removed deprecated aliases, raises in `copy=False` if copy is forced, and preserves weak scalar precision (e.g., `np.float32(1) + 2.0` stays `float32`).

### 16. Unsigned integer underflow
- ❌ `np.uint8(3) - np.uint8(5)  # returns 254!`
- ✅ `np.uint8(3).astype(np.int16) - np.uint8(5).astype(np.int16)  # -2`
- **Why:** NumPy unsigned integers wrap modulo 2ⁿ instead of promoting to signed types.

---

## Pandas 2.x / 3.0 (17–21)

### 17. Chained assignment (breaks under Copy-on-Write / 3.0)
- ❌ `df[df["age"] > 30]["tier"] = "senior"` *(no-op / `ChainedAssignmentError` in 3.0)*
- ✅ `df.loc[df["age"] > 30, "tier"] = "senior"`
- **Why:** `df[mask]` returns a copy under CoW (always on in 3.0), so mutating it never updates `df`.

### 18. `inplace=True` on a column slice
- ❌ `df["col"].fillna(0, inplace=True)` *(deprecated / fails in 3.0)*
- ✅ `df["col"] = df["col"].fillna(0)` (or `df.fillna({"col": 0})`)
- **Why:** Under Copy-on-Write, mutating a selected Series reference does not propagate back to the DataFrame.

### 19. `loc` vs `iloc` slice end confusion
- ❌ Expecting `df.loc[0:5]` to return 5 rows *(returns **6** rows: labels 0..5!)*
- ✅ Use `df.iloc[0:5]` for positional exclusive slicing (5 rows)
- **Why:** `.loc` slices are label-based and inclusive on both ends; `.iloc` is 0-based and exclusive.

### 20. Row-by-row `df.apply(..., axis=1)` when vectorized exists
- ❌ `df["total"] = df.apply(lambda r: r["p"] * r["q"], axis=1)`
- ✅ `df["total"] = df["p"] * df["q"]` (or `np.where`, `.str`, `.dt`, `Series.map(dict)`)
- **Why:** `axis=1` runs a Python loop per row (10–100× slower than C-level vectorized ops).

### 21. Silent many-to-many join explosion in `pd.merge`
- ❌ `pd.merge(orders, users, on="user_id")` *(duplicates silently multiply rows)*
- ✅ `pd.merge(orders, users, on="user_id", how="left", validate="m:1")`
- **Why:** Duplicate keys in the lookup table silently explode row count and skew aggregations; `validate=` fails fast.

---

## scikit-learn & ML (22–26)

### 22. Data leakage: fitting scaler/imputer/encoder before splitting
- ❌ `X_scaled = StandardScaler().fit_transform(X); train_test_split(X_scaled, y)`
- ✅ Split first, then wrap preprocessing + model in a `Pipeline` and call `.fit(X_train, y_train)`
- **Why:** Computing stats/encodings on test data leaks future distribution info and inflates CV scores.

### 23. Calling `fit_transform` on test data
- ❌ `X_test = scaler.fit_transform(X_test)`
- ✅ `X_test = scaler.transform(X_test)`
- **Why:** Refitting rescales test features to a different mean/std than the trained model expects.

### 24. Evaluating imbalanced classification with accuracy
- ❌ `accuracy_score(y_true, y_pred)` on 99%/1% fraud data *(constant 0 gets 99%!)*
- ✅ Use `average_precision_score`, `f1_score`, `roc_auc_score` + `StratifiedKFold` / `stratify=y`
- **Why:** Accuracy ignores minority class performance and is dominated by the majority class.

### 25. Passing hard labels instead of probabilities to ROC-AUC / log-loss
- ❌ `roc_auc_score(y_true, model.predict(X_test))`
- ✅ `roc_auc_score(y_true, model.predict_proba(X_test)[:, 1])`
- **Why:** Ranking metrics require continuous scores/probabilities across thresholds, not binary `0/1` predictions.

### 26. Using removed `sparse=False` or missing `handle_unknown` in `OneHotEncoder`
- ❌ `OneHotEncoder(sparse=False)` *(raises `TypeError` in sklearn 1.4+)*
- ✅ `OneHotEncoder(sparse_output=False, handle_unknown="ignore")`
- **Why:** `sparse` was replaced by `sparse_output`, and unseen categories at inference crash without `handle_unknown="ignore"`.

---

## PyTorch 2.6+ & Deep Learning (27–31)

### 27. Forgetting `optimizer.zero_grad()` (or leaving grads around)
- ❌ Running `loss.backward(); optimizer.step()` without zeroing grads
- ✅ `optimizer.zero_grad(set_to_none=True)` at the start of every training step
- **Why:** PyTorch **accumulates** gradients in `.grad` by default across batches.

### 28. Forgetting `model.eval()` and `torch.inference_mode()` during evaluation
- ❌ Running validation directly in train mode without context manager
- ✅ `model.eval()` + `with torch.inference_mode():` (remember `model.train()` afterward)
- **Why:** Otherwise Dropout stays active, BatchNorm updates running stats, and autograd wastes VRAM.

### 29. Applying `softmax` before `nn.CrossEntropyLoss`
- ❌ `probs = F.softmax(logits, dim=-1); loss = nn.CrossEntropyLoss()(probs, y)`
- ✅ `loss = nn.CrossEntropyLoss()(logits, y)` *(raw logits + `y` of dtype `torch.long`)*
- **Why:** `CrossEntropyLoss` fuses `LogSoftmax + NLLLoss` internally; adding `softmax` applies it twice and kills gradients.

### 30. GPU memory leak from accumulating raw loss tensors
- ❌ `losses.append(loss)` inside the training loop
- ✅ `losses.append(loss.item())` (or `loss.detach()`)
- **Why:** Storing the live tensor retains a reference to the entire backward computation graph every batch.

### 31. `torch.load` failing in PyTorch 2.6+ (`weights_only=True` default)
- ❌ `torch.save(entire_model, "m.pt"); m = torch.load("m.pt")` *(raises `UnpicklingError`)*
- ✅ Save/load weights: `torch.save(model.state_dict(), "w.pt")` → `model.load_state_dict(torch.load("w.pt", weights_only=True))`
- **Why:** PyTorch 2.6 changed `weights_only=True` as the safe default to block arbitrary pickle execution.

---

## LangChain v1.0+ & LangGraph (32–35)

### 32. Using deprecated legacy chains / `AgentExecutor` / old imports
- ❌ `from langchain.chains import LLMChain` / `from langchain.chat_models import ChatOpenAI` / `AgentExecutor`
- ✅ Use LCEL (`prompt | model | parser`), `langchain_core.*`, `init_chat_model(...)` / provider packages (`langchain_openai`), and `langchain.agents.create_agent` (LangGraph-backed)
- **Why:** LangChain v1.0+ moved orchestration to LangGraph and removed legacy `LLMChain`/`AgentExecutor` from the core path.

### 33. Overwriting LangGraph message state instead of reducing
- ❌ `class State(TypedDict): messages: list` *(each node wipes prior messages!)*
- ✅ `class State(TypedDict): messages: Annotated[list[AnyMessage], add_messages]`
- **Why:** Without a reducer annotation like `add_messages`, returning `{"messages": [msg]}` replaces the entire list.

### 34. Expecting multi-turn memory or HITL without a checkpointer + `thread_id`
- ❌ `graph = builder.compile(); graph.invoke({"messages": [...]})`
- ✅ `graph = builder.compile(checkpointer=InMemorySaver())` + `config={"configurable": {"thread_id": "u1"}}`
- **Why:** LangGraph is stateless per invocation unless a checkpointer persists state keyed by `thread_id`.

### 35. Parsing raw LLM text with regex or blocking async endpoints with `.invoke()`
- ❌ `json.loads(llm.invoke(prompt).content)` inside `async def endpoint():`
- ✅ Use `model.with_structured_output(MyPydanticSchema)` + `await chain.ainvoke(...)` (with `recursion_limit` on agents)
- **Why:** Structured output enforces tool/JSON schemas reliably, and sync `.invoke()` freezes the `asyncio` event loop.
