# Machine Learning & PyTorch Implementation Exercises

Practical engineering exercises covering leakage-free scikit-learn pipelines, custom transformers, stratified CV + hyperparameter tuning, threshold optimization, PyTorch `Dataset` / dynamic-padding `collate_fn`, modern training loops with `inference_mode` & AMP, and safe checkpointing.

> **How to use this worksheet**
> 1. Run the **Shared Fixture** below (`practice_ml.py`). Notice both tabular (scikit-learn) and sequence (PyTorch) fixtures are lightweight and run on CPU in seconds.
> 2. Solve each exercise focusing on **zero data leakage**, clean API contracts, and reproducibility.
> 3. Expand `<details>` in **Solutions** to inspect modern idioms and subtle pitfalls.
>
> **Version note:** Targets **scikit-learn 1.6+** (`root_mean_squared_error`, `get_feature_names_out`, `check_is_fitted`) and **PyTorch 2.6+** (`torch.inference_mode()`, unified `torch.amp.autocast` / `torch.amp.GradScaler`, and `torch.load(..., weights_only=True)`).

---

## Shared Fixture

```python
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import make_classification

# 1) Realistic mixed-type tabular churn dataset (imbalanced, with missing values & unseen test category)
rng = np.random.default_rng(42)
X_num, y_bin = make_classification(
    n_samples=300, n_features=4, n_informative=3, n_redundant=1,
    weights=[0.78, 0.22], random_state=42,
)
df_ml = pd.DataFrame(X_num, columns=["tenure_m", "spend", "tickets", "logins"])
df_ml["plan"] = rng.choice(["free", "pro", "enterprise"], size=300, p=[0.5, 0.35, 0.15])
df_ml["region"] = rng.choice(["us", "eu", "apac"], size=300)
# Inject missingness
df_ml.loc[[3, 17, 42, 120], "spend"] = np.nan
df_ml.loc[[5, 88], "plan"] = None
# Regression target for RMSE exercise
y_reg = 100.0 + 15.0 * df_ml["tenure_m"].to_numpy() + rng.normal(0, 5.0, size=300)

# 2) Variable-length integer token sequences for PyTorch Dataset/collate_fn
torch.manual_seed(42)
RAW_SEQS = [
    (torch.tensor([5, 12, 9]), 0),
    (torch.tensor([2, 7, 15, 3, 11]), 1),
    (torch.tensor([8, 4]), 0),
    (torch.tensor([1, 6, 14, 10]), 1),
    (torch.tensor([9, 3, 12, 8, 2, 13]), 1),
    (torch.tensor([4]), 0),
]
```

---

## Easy

### Problem 1: Leakage-Free Stratified Split & Manual Scaler Check
- **Goal:** Split `(df_ml, y_bin)` into train (70%), validation (15%), and test (15%) preserving class ratios, then fit `StandardScaler` on numeric columns using **train only** and verify train mean ≈ 0 while test mean is *not* forced to 0.
- **Input:** `df_ml[["tenure_m", "spend", "tickets", "logins"]]`, `y_bin`.
- **Expected Output:**
  - Disjoint splits of sizes `210 / 45 / 45`, each with ~22% positive class.
  - `X_train_scaled` has mean ≈ 0 (ignoring imputed `NaN`s); `X_test_scaled` is transformed with train stats.
- **Hints:** Call `train_test_split(..., stratify=y, random_state=42)` twice; never call `fit_transform` on validation or test sets.

### Problem 2: `ColumnTransformer` + `Pipeline` for Mixed Features
- **Goal:** Build a single end-to-end scikit-learn `Pipeline` handling numeric imputation + scaling and categorical imputation + one-hot encoding (`handle_unknown="ignore"`), ending with `LogisticRegression(class_weight="balanced", max_iter=1000)`. Test it on a row containing an **unseen category** `"latam"`.
- **Input:** `df_ml`, `y_bin`.
- **Expected Output:**
  - Fits cleanly on training split and predicts probabilities of shape `(N, 2)` on validation/test.
  - Row with `region="latam"` produces valid probabilities without raising `ValueError`.
- **Hints:** Wrap each branch in its own `Pipeline` inside `ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])`.

### Problem 3: Modern Evaluation Metrics (`root_mean_squared_error`, ROC-AUC, PR-AUC)
- **Goal:** Compute:
  1. Regression RMSE using modern `sklearn.metrics.root_mean_squared_error` (sklearn 1.4+/1.6+, replacing deprecated `mean_squared_error(..., squared=False)`).
  2. Binary classifier `roc_auc_score`, `average_precision_score` (PR-AUC, better for imbalanced data!), and `classification_report`.
- **Input:** `y_reg` with a dummy noisy prediction; pipeline predicted probabilities `y_prob` on `X_val`.
- **Expected Output:**
  - Float RMSE matching `np.sqrt(np.mean((y_true - y_pred) ** 2))`.
  - Valid `roc_auc` and `pr_auc` in `[0, 1]`.
- **Hints:** Always pass **positive-class probabilities** (`predict_proba(X)[:, 1]`), not hard `0/1` predictions, to `roc_auc_score` and `average_precision_score`.

---

## Medium

### Problem 4: Custom scikit-learn Transformer (with `get_feature_names_out`)
- **Goal:** Implement `IQRClipper(BaseEstimator, TransformerMixin)` that learns per-column `[Q1 - k*IQR, Q3 + k*IQR]` bounds during `fit()`, clips values during `transform()`, validates fitted state via `check_is_fitted`, and supports `get_feature_names_out`.
- **Input:** Numeric matrix with extreme outlier `999.0` in validation/test.
- **Expected Output:**
  - Outlier `999.0` is clipped to the train-learned upper bound.
  - Calling `transform()` before `fit()` raises `NotFittedError`.
  - Passes cleanly inside a `Pipeline` and returns matching column names.
- **Hints:** Store fitted attributes with a trailing underscore (`self.lower_`, `self.upper_`, `self.feature_names_in_`) and do not mutate `X` in place.

### Problem 5: Stratified K-Fold CV + `GridSearchCV` on a `Pipeline`
- **Goal:** Tune both the numeric imputer strategy (`"mean"` vs `"median"`) and classifier regularization (`C` in `[0.1, 1.0, 10.0]`) inside a `Pipeline` using 5-fold `StratifiedKFold` and `scoring="average_precision"`.
- **Input:** `df_ml` train split, `y_train`.
- **Expected Output:**
  - `search.best_params_` reports optimal `prep__num__imputer__strategy` and `clf__C`.
  - `search.best_score_` reflects mean CV PR-AUC; `search.best_estimator_` is automatically refitted on the full train split.
- **Hints:** Double-underscore (`__`) routes grid parameters cleanly down nested `Pipeline` → `ColumnTransformer` → step names.

### Problem 6: Out-of-Fold Probability Threshold Tuning for F1
- **Goal:** Instead of using the default `0.5` cutoff on imbalanced data, generate **out-of-fold** predicted probabilities using `cross_val_predict(..., method="predict_proba")`, sweep thresholds via `precision_recall_curve`, pick `best_t` maximizing F1, and evaluate once on the held-out test set.
- **Input:** Fitted best `Pipeline`, `(X_train, y_train)`, `(X_test, y_test)`.
- **Expected Output:**
  - `best_t` in `(0, 1)` and `best_oof_f1` computed strictly on train OOF predictions.
  - Final test F1 reported using `best_t` (no test-set snooping!).
- **Hints:** `precision_recall_curve` returns `len(thresholds) == len(precisions) - 1`; align arrays using `prec[:-1]` and `rec[:-1]`.

### Problem 7: PyTorch `Dataset` + Dynamic Padding `collate_fn`
- **Goal:** Wrap `RAW_SEQS` in a custom `torch.utils.data.Dataset` and write a `collate_fn(batch)` that right-pads sequences only to the **longest sequence in the current batch**, returning `(input_ids, attention_mask, labels)`.
- **Input:** `RAW_SEQS` with `DataLoader(..., batch_size=3, collate_fn=pad_collate)`.
- **Expected Output:**
  - Batch 1 shape adapts to its local max length (`input_ids` dtype `long`, `attention_mask` `1` for real tokens / `0` for padding, `labels` dtype `long`).
  - Padding value (`pad_id=0`) never confuses the model when paired with `attention_mask`.
- **Hints:** `torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=pad_id)` handles padding cleanly in C++.

---

## Advanced

### Problem 8: Tiny PyTorch Training & Validation Loop (`inference_mode` + Clipping)
- **Goal:** Implement a compact classification training loop over a `nn.EmbeddingBag`-style or pooled sequence classifier with:
  - `model.train()` / `model.eval()` toggling,
  - `optimizer.zero_grad(set_to_none=True)`,
  - `clip_grad_norm_(model.parameters(), max_norm=1.0)`,
  - Validation inside `with torch.inference_mode():`,
  - `CosineAnnealingLR` stepped once per epoch.
- **Input:** `DataLoader` from Problem 7.
- **Expected Output:**
  - Training loss decreases over 15 epochs; validation returns finite loss and accuracy in `[0, 1]`.
  - No gradients are tracked during validation (`not torch.is_grad_enabled()` inside `inference_mode()`).
- **Hints:** Prefer `torch.inference_mode()` over `torch.no_grad()` for pure evaluation—it skips view-tracking overhead too.

### Problem 9: Device-Agnostic AMP (Mixed Precision) Training Step
- **Goal:** Write a reusable `train_one_step(model, batch, optimizer, criterion, scaler, device)` using **PyTorch 2.6+ unified `torch.amp`** APIs (`torch.amp.autocast` and `torch.amp.GradScaler`), handling CUDA (`float16`/`bfloat16`), MPS, and CPU safely without crashing on non-CUDA machines.
- **Input:** Small `nn.Sequential` linear classifier on CPU (or CUDA if available).
- **Expected Output:**
  - Executes cleanly on CPU (with `enabled=False` or `bfloat16` autocast and disabled scaler) and CUDA (with `GradScaler` unscaling before gradient clipping!).
  - Returns detached float scalar loss (`loss.item()`).
- **Hints:** Always call `scaler.unscale_(optimizer)` **before** `clip_grad_norm_`, then `scaler.step(optimizer)` and `scaler.update()`.

### Problem 10: Reproducible Model Checkpointing & Safe Resume (`weights_only=True`)
- **Goal:** Implement `save_checkpoint(path, model, optimizer, scheduler, epoch, best_val_loss)` and `load_checkpoint(path, model, optimizer, scheduler, device)` using PyTorch 2.6+'s safe `weights_only=True` loading, verifying exact restoration of weights, optimizer step state, and epoch counter.
- **Input:** A tiny trained model + `AdamW` + `CosineAnnealingLR`, saved to a temporary path (`tmp_path` or `tempfile.TemporaryDirectory`).
- **Expected Output:**
  - After reloading into fresh model/optimizer/scheduler instances, `torch.allclose` holds for all parameters and `start_epoch == saved_epoch + 1`.
  - Loads with `weights_only=True` (no arbitrary pickle execution risk!).
- **Hints:** Save only plain tensors and Python primitives (`int`, `float`, `dict`) inside the checkpoint dict so `weights_only=True` works out of the box.

---

## Solutions

<details>
<summary>Click to expand Solution #1 (Leakage-Free Stratified Split)</summary>

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

num_cols = ["tenure_m", "spend", "tickets", "logins"]
X_train_df, X_temp_df, y_train, y_temp = train_test_split(
    df_ml, y_bin, test_size=0.30, stratify=y_bin, random_state=42
)
X_val_df, X_test_df, y_val, y_test = train_test_split(
    X_temp_df, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_df[num_cols])
X_test_sc = scaler.transform(X_test_df[num_cols])

assert (len(X_train_df), len(X_val_df), len(X_test_df)) == (210, 45, 45)
assert np.isclose(np.nanmean(X_train_sc, axis=0), 0.0, atol=1e-7).all()
assert np.isclose(y_train.mean(), y_test.mean(), atol=0.03)
```
**Key Takeaway:** Fit *every* stateful transform (imputers, scalers, encoders, feature selectors) on train only. Always split *before* preprocessing.
</details>

<details>
<summary>Click to expand Solution #2 (`ColumnTransformer` + `Pipeline`)</summary>

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

num_cols = ["tenure_m", "spend", "tickets", "logins"]
cat_cols = ["plan", "region"]

prep = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]), cat_cols),
])

pipe = Pipeline([
    ("prep", prep),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
])
pipe.fit(X_train_df, y_train)
probs_val = pipe.predict_proba(X_val_df)
assert probs_val.shape == (45, 2)

unseen = X_val_df.iloc[[0]].assign(region="latam")
assert pipe.predict_proba(unseen).shape == (1, 2)
```
**Key Takeaway:** Putting preprocessing inside `Pipeline` guarantees identical transformations during CV, inference, and deployment—and prevents accidental leakage.
</details>

<details>
<summary>Click to expand Solution #3 (Modern sklearn 1.6+ Metrics)</summary>

```python
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
    root_mean_squared_error,
)

y_reg_pred = y_reg + rng.normal(0, 3.0, size=len(y_reg))
rmse = root_mean_squared_error(y_reg, y_reg_pred)
assert np.isclose(rmse, np.sqrt(np.mean((y_reg - y_reg_pred) ** 2)))

p_pos = pipe.predict_proba(X_val_df)[:, 1]
roc_auc = roc_auc_score(y_val, p_pos)
pr_auc = average_precision_score(y_val, p_pos)
report = classification_report(y_val, (p_pos >= 0.5).astype(int), zero_division=0)
assert 0.0 <= roc_auc <= 1.0 and 0.0 <= pr_auc <= 1.0
```
**Key Takeaway:** `root_mean_squared_error` replaced `mean_squared_error(..., squared=False)` in sklearn 1.4/1.6. For imbalanced binary tasks, always inspect PR-AUC alongside ROC-AUC.
</details>

<details>
<summary>Click to expand Solution #4 (Custom sklearn Transformer)</summary>

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

class IQRClipper(BaseEstimator, TransformerMixin):
    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=np.float64)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        self.n_features_in_ = arr.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, ["lower_", "upper_"])
        arr = np.asarray(X, dtype=np.float64)
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "n_features_in_")
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)

clipper = IQRClipper(factor=1.5)
try:
    clipper.transform([[1.0, 2.0]])
except NotFittedError:
    pass
clipper.fit(X_train_df[["tenure_m", "spend"]])
out = clipper.transform([[0.0, 999.0]])
assert out[0, 1] < 999.0
assert list(clipper.get_feature_names_out()) == ["tenure_m", "spend"]
```
**Key Takeaway:** Trailing-underscore fitted attributes + `check_is_fitted` + `get_feature_names_out` make custom transformers first-class citizens inside `Pipeline` and `clone()`.
</details>

<details>
<summary>Click to expand Solution #5 (Stratified CV + `GridSearchCV`)</summary>

```python
from sklearn.model_selection import GridSearchCV, StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
param_grid = {
    "prep__num__imputer__strategy": ["mean", "median"],
    "clf__C": [0.1, 1.0, 10.0],
}
search = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring="average_precision",
    cv=cv,
    refit=True,
)
search.fit(X_train_df, y_train)
assert "clf__C" in search.best_params_
assert 0.0 <= search.best_score_ <= 1.0
```
**Key Takeaway:** `GridSearchCV` runs preprocessing independently inside each CV fold—eliminating fold leakage automatically.
</details>

<details>
<summary>Click to expand Solution #6 (OOF Threshold Tuning for F1)</summary>

```python
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.model_selection import cross_val_predict

oof_probs = cross_val_predict(
    search.best_estimator_, X_train_df, y_train, cv=cv, method="predict_proba"
)[:, 1]
prec, rec, thresholds = precision_recall_curve(y_train, oof_probs)
f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
best_idx = int(np.argmax(f1s))
best_t = float(thresholds[best_idx])
best_oof_f1 = float(f1s[best_idx])

test_probs = search.best_estimator_.predict_proba(X_test_df)[:, 1]
test_f1 = f1_score(y_test, (test_probs >= best_t).astype(int), zero_division=0)
assert 0.0 < best_t < 1.0
assert 0.0 <= best_oof_f1 <= 1.0 and 0.0 <= test_f1 <= 1.0
```
**Key Takeaway:** Threshold choice is a hyperparameter! Tuning it on OOF probabilities preserves an honest, untouched test set estimate.
</details>

<details>
<summary>Click to expand Solution #7 (PyTorch `Dataset` + Dynamic `collate_fn`)</summary>

```python
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

class SeqDataset(Dataset):
    def __init__(self, items: list[tuple[torch.Tensor, int]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.items[idx]

def pad_collate(batch: list[tuple[torch.Tensor, int]], pad_id: int = 0):
    seqs, labels = zip(*batch)
    input_ids = pad_sequence(seqs, batch_first=True, padding_value=pad_id).long()
    attention_mask = (input_ids != pad_id).long()
    labels_t = torch.tensor(labels, dtype=torch.long)
    return input_ids, attention_mask, labels_t

loader = DataLoader(SeqDataset(RAW_SEQS), batch_size=3, shuffle=False, collate_fn=pad_collate)
ids, mask, lbls = next(iter(loader))
assert ids.shape == (3, 5)  # longest in first 3 items is length 5, not 6!
assert mask[2].tolist() == [1, 1, 0, 0, 0]
assert lbls.dtype == torch.long
```
**Key Takeaway:** Dynamic per-batch padding wastes far less compute than padding the entire dataset to the global max sequence length.
</details>

<details>
<summary>Click to expand Solution #8 (Training Loop with `inference_mode`)</summary>

```python
import torch.nn as nn

class MeanPoolClassifier(nn.Module):
    def __init__(self, vocab_size: int = 32, emb_dim: int = 16, num_classes: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.head = nn.Linear(emb_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids)                                 # (B, T, D)
        m = attention_mask.unsqueeze(-1).float()                # (B, T, 1)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1) # (B, D)
        return self.head(pooled)

model = MeanPoolClassifier()
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-2)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)
criterion = nn.CrossEntropyLoss()

for epoch in range(15):
    model.train()
    for ids, mask, lbls in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(ids, mask)
        loss = criterion(logits, lbls)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    scheduler.step()

model.eval()
total_loss, correct, n = 0.0, 0, 0
with torch.inference_mode():
    for ids, mask, lbls in loader:
        logits = model(ids, mask)
        total_loss += criterion(logits, lbls).item() * len(lbls)
        correct += (logits.argmax(dim=-1) == lbls).sum().item()
        n += len(lbls)
val_loss, val_acc = total_loss / n, correct / n
assert np.isfinite(val_loss) and 0.0 <= val_acc <= 1.0
```
**Key Takeaway:** Always mask padded positions before mean pooling, pass `set_to_none=True` to `zero_grad()`, and use `torch.inference_mode()` during evaluation.
</details>

<details>
<summary>Click to expand Solution #9 (Device-Agnostic AMP Skeleton)</summary>

```python
def train_one_step(
    model: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool = True,
) -> float:
    ids, mask, lbls = (t.to(device, non_blocking=True) for t in batch)
    amp_enabled = use_amp and device.type in {"cuda", "cpu"}
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        logits = model(ids, mask)
        loss = criterion(logits, lbls)

    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    return float(loss.detach().item())

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp_model = MeanPoolClassifier().to(dev)
amp_opt = torch.optim.AdamW(amp_model.parameters(), lr=1e-2)
amp_scaler = torch.amp.GradScaler(dev.type, enabled=(dev.type == "cuda"))
step_loss = train_one_step(amp_model, next(iter(loader)), amp_opt, criterion, amp_scaler, dev)
assert np.isfinite(step_loss)
```
**Key Takeaway:** PyTorch 2.6+ unifies `torch.amp.autocast(device_type=...)` and `torch.amp.GradScaler(device_type, enabled=...)`. Note: when using `bfloat16` on modern GPUs, `GradScaler` can usually be disabled because `bfloat16` shares `float32`'s exponent range.
</details>

<details>
<summary>Click to expand Solution #10 (Safe Checkpointing with `weights_only=True`)</summary>

```python
import tempfile
from pathlib import Path

def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_val_loss: float,
) -> None:
    torch.save({
        "epoch": epoch,
        "best_val_loss": float(best_val_loss),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
    }, path)

def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> tuple[int, float]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    scheduler.load_state_dict(ckpt["scheduler_state"])
    return int(ckpt["epoch"]) + 1, float(ckpt["best_val_loss"])

with tempfile.TemporaryDirectory() as tmp:
    ckpt_path = Path(tmp) / "best.pt"
    save_checkpoint(ckpt_path, model, optimizer, scheduler, epoch=14, best_val_loss=val_loss)

    fresh_m = MeanPoolClassifier()
    fresh_o = torch.optim.AdamW(fresh_m.parameters(), lr=5e-2)
    fresh_s = torch.optim.lr_scheduler.CosineAnnealingLR(fresh_o, T_max=15)
    start_epoch, best = load_checkpoint(ckpt_path, fresh_m, fresh_o, fresh_s, torch.device("cpu"))

    assert start_epoch == 15
    assert np.isclose(best, val_loss)
    for p1, p2 in zip(model.parameters(), fresh_m.parameters()):
        assert torch.allclose(p1, p2)
```
**Key Takeaway:** Always checkpoint optimizer + scheduler states (not just `model.state_dict()`) to resume smoothly. `weights_only=True` is the safe default in PyTorch 2.6+—avoid pickling arbitrary custom objects into checkpoints.
</details>

---

## Self-Assessment Checklist

- [ ] Can guarantee zero data leakage using `ColumnTransformer` + `Pipeline` + `StratifiedKFold`.
- [ ] Can build a custom sklearn transformer with `check_is_fitted` and `get_feature_names_out`.
- [ ] Can tune decision thresholds on out-of-fold probabilities rather than the test set.
- [ ] Can implement dynamic-padding `collate_fn`, `inference_mode()`, device-agnostic `torch.amp`, and `weights_only=True` checkpointing.

---

## Related Notes

- [Train/Test Split](../04_Machine_Learning/train_test_split.md) & [Encoding & Scaling](../04_Machine_Learning/encoding_and_scaling.md) — leakage-free splits & transforms
- [Scikit-Learn Pipeline](../04_Machine_Learning/scikit_learn_pipeline.md) & [Feature Engineering](../04_Machine_Learning/feature_engineering.md) — `ColumnTransformer`, custom transformers
- [Model Training](../04_Machine_Learning/model_training.md) & [Model Evaluation](../04_Machine_Learning/model_evaluation.md) — CV, `GridSearchCV`, RMSE, PR-AUC, threshold tuning
- [Datasets & DataLoaders](../05_Deep_Learning/datasets_and_dataloaders.md) & [Neural Networks](../05_Deep_Learning/neural_networks.md) — dynamic padding, training loops, AMP, checkpointing
