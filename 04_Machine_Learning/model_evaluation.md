# Model Evaluation Metrics (`sklearn.metrics`)

> **Target API:** scikit-learn **1.6 / 1.7+**, NumPy 1.26 / 2.x, Matplotlib 3.8+ (Python 3.11+).  
> **Scope:** Classification metrics, probability ranking metrics, threshold tuning, confusion matrices, and regression metrics.

Picking the wrong metric optimizes the wrong behavior (e.g., 99% accuracy on a 1% fraud dataset predicts all zeros). Match your evaluation metric to the **error asymmetry and class balance** of the business problem.

> **Deprecated API warning:**
> - `mean_squared_error(y_true, y_pred, squared=False)` was **deprecated in sklearn 1.4 and removed in sklearn 1.6**. Always call **`root_mean_squared_error(y_true, y_pred)`** directly!
> - Same for log error: use **`root_mean_squared_log_error(y_true, y_pred)`** instead of `mean_squared_log_error(..., squared=False)`.

---

## 1. Important Syntax

### Classification Metrics

| Function | Exact Signature & Key Defaults | Input Type |
| --- | --- | --- |
| `accuracy_score` | `accuracy_score(y_true, y_pred, normalize=True)` | Hard labels |
| `precision_score` | `precision_score(y_true, y_pred, average="binary", zero_division="warn")` | Hard labels |
| `recall_score` | `recall_score(y_true, y_pred, average="binary", zero_division="warn")` | Hard labels |
| `f1_score` | `f1_score(y_true, y_pred, average="binary", zero_division="warn")` | Hard labels |
| `classification_report` | `classification_report(y_true, y_pred, target_names=None, digits=2, output_dict=False, zero_division="warn")` | Hard labels |
| `confusion_matrix` | `confusion_matrix(y_true, y_pred, labels=None, normalize=None)` | Hard labels (`normalize`: `"true"`, `"pred"`, `"all"`) |
| `ConfusionMatrixDisplay` | `ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=None, normalize=None)` | Also `.from_estimator(est, X, y)` |
| `roc_auc_score` | `roc_auc_score(y_true, y_score, average="macro", multi_class="raise")` | **Probabilities / scores** (`predict_proba[:, 1]` or `decision_function`) |
| `average_precision_score` | `average_precision_score(y_true, y_score, average="macro")` | **Probabilities / scores** (PR-AUC summary; best for severe imbalance) |
| `precision_recall_curve` | `precision_recall_curve(y_true, y_score)` | Returns `(precisions, recalls, thresholds)` |
| `log_loss` | `log_loss(y_true, y_prob)` | **Probabilities** (measures calibration + confidence) |

### `average=` Options for Multiclass Classification

| `average=` | Formula / Meaning | Use When |
| --- | --- | --- |
| `"binary"` | Positive class `pos_label=1` only (default) | Binary classification |
| `"macro"` | Unweighted mean across all classes | Every class matters equally (rare classes count full weight) |
| `"weighted"` | Support-weighted mean across classes | Account for class prevalence in overall score |
| `"micro"` | Global pooled TP / FP / FN counts | Equals accuracy for single-label multiclass; great for multilabel |
| `None` | Returns array of per-class scores | Detailed error analysis |

### Regression Metrics

| Function | Exact Signature | Formula / Note |
| --- | --- | --- |
| `mean_absolute_error` | `mean_absolute_error(y_true, y_pred)` | `MAE = mean(\|y - ŷ\|)` (same units; outlier-robust) |
| `mean_squared_error` | `mean_squared_error(y_true, y_pred)` | `MSE = mean((y - ŷ)²)` (heavily penalizes large errors) |
| **`root_mean_squared_error`** | `root_mean_squared_error(y_true, y_pred)` | **`RMSE = √MSE`** (sklearn 1.4+; replaces removed `squared=False`) |
| `r2_score` | `r2_score(y_true, y_pred)` | `1 - SS_res / SS_tot` (can be negative!) |
| `mean_absolute_percentage_error` | `mean_absolute_percentage_error(y_true, y_pred)` | Relative error; **explodes when `y_true ≈ 0`** |
| `root_mean_squared_log_error` | `root_mean_squared_log_error(y_true, y_pred)` | Penalizes under-prediction ratio (`y >= 0`) |

---

## 2. Commonly Used Methods & Functions

| Symbol | Purpose | Key Gotcha |
| --- | --- | --- |
| `zero_division=0` | Avoid `UndefinedMetricWarning` when a class gets 0 predicted positives | Always set explicitly in CV loops on imbalanced data |
| `multi_class="ovr"` / `"ovo"` | Required for multiclass `roc_auc_score` | Pass full `(n, K)` `predict_proba` matrix, NOT `[:, 1]` |
| `ConfusionMatrixDisplay.from_estimator(...)` | Plots confusion matrix directly from fitted Pipeline | Pass `normalize="true"` to visualize recall per row |
| `RocCurveDisplay.from_predictions(...)` | Quick ROC curve plot | Use `PrecisionRecallDisplay` for imbalanced problems |
| `brier_score_loss(y_true, y_prob)` | Calibration + sharpness metric (lower is better) | Binary targets only |
| `TunedThresholdClassifierCV` | Automated CV-based threshold tuning *(added in sklearn 1.5!)* | Optimizes any hard-label metric (e.g., `f1`) without leaking test! |

---

## 3. Syntax Examples with Expected Outputs

### 3.1 Binary Classification Metrics & `confusion_matrix`

```python
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
y_pred = np.array([0, 0, 0, 1, 0, 1, 1, 1])

# Confusion matrix layout: [[TN, FP], [FN, TP]]
cm = confusion_matrix(y_true, y_pred)
print("Confusion Matrix:\n", cm)
print(f"Accuracy : {accuracy_score(y_true, y_pred):.3f}")
print(f"Precision: {precision_score(y_true, y_pred):.3f}")
print(f"Recall   : {recall_score(y_true, y_pred):.3f}")
print(f"F1       : {f1_score(y_true, y_pred):.3f}")
print("\nReport:\n", classification_report(y_true, y_pred, target_names=["legit", "fraud"], digits=2))
```

**Expected Output:**
```text
Confusion Matrix:
 [[3 1]
 [1 3]]
Accuracy : 0.750
Precision: 0.750
Recall   : 0.750
F1       : 0.750

Report:
               precision    recall  f1-score   support

       legit       0.75      0.75      0.75         4
       fraud       0.75      0.75      0.75         4

    accuracy                           0.75         8
   macro avg       0.75      0.75      0.75         8
weighted avg       0.75      0.75      0.75         8
```

*(Exact verification: `TN=3, FP=1, FN=1, TP=3` → all four metrics = `3/4 = 0.750`.)*

### 3.2 Multiclass `average=` Comparison (`macro` vs `weighted` vs `micro`)

```python
import numpy as np
from sklearn.metrics import f1_score

# Imbalanced 3-class: class 0 has 6 samples, class 1 has 2, class 2 has 2
y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2])
y_pred = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0])  # misses all of class 2!

print("per-class:", f1_score(y_true, y_pred, average=None).round(3).tolist())
print("macro    :", round(f1_score(y_true, y_pred, average="macro", zero_division=0), 3))
print("weighted :", round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 3))
print("micro    :", round(f1_score(y_true, y_pred, average="micro"), 3))
```

**Expected Output:**
```text
per-class: [0.8, 0.667, 0.0]
macro    : 0.489
weighted : 0.613
micro    : 0.7
```

*(Exact math check: class 0: `TP=6, FP=3, FN=0` → `F1 = 12/15 = 0.800`; class 1: `TP=1, FP=0, FN=1` → `F1 = 2/3 = 0.667`; class 2: `TP=0` → `0.000`. `macro = (0.8 + 0.6667 + 0)/3 = 0.489`; `weighted = (6*0.8 + 2*0.6667 + 2*0)/10 = 0.613`; `micro = accuracy = 7/10 = 0.7`!)*

### 3.3 Ranking Metrics (`roc_auc_score` & `average_precision_score`)

```python
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

y_true = np.array([0, 0, 0, 1, 1])
y_prob = np.array([0.1, 0.3, 0.7, 0.6, 0.9])

print(f"ROC-AUC: {roc_auc_score(y_true, y_prob):.4f}")
print(f"PR-AUC (AP): {average_precision_score(y_true, y_prob):.4f}")
```

**Expected Output:**
```text
ROC-AUC: 0.8333
PR-AUC (AP): 0.8333
```

*(Exact math check: 6 `(pos, neg)` pairs → 5 correctly ranked, 1 inverted (`0.6 < 0.7`) → `ROC-AUC = 5/6 = 0.8333`. Sorted descending by score: `(0.9,1), (0.7,0), (0.6,1), (0.3,0), (0.1,0)` → precisions at positives are `1/1` and `2/3` → `AP = (1.0 + 0.6667)/2 = 0.8333`!)*

### 3.4 Regression Metrics (sklearn 1.6+ `root_mean_squared_error`)

```python
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)

y_true = np.array([100.0, 200.0, 300.0, 400.0])
y_pred = np.array([110.0, 190.0, 280.0, 420.0])

print(f"MAE : {mean_absolute_error(y_true, y_pred):.2f}")
print(f"MSE : {mean_squared_error(y_true, y_pred):.2f}")
print(f"RMSE: {root_mean_squared_error(y_true, y_pred):.2f}")  # sklearn 1.4+ standard!
print(f"R²  : {r2_score(y_true, y_pred):.4f}")
print(f"MAPE: {mean_absolute_percentage_error(y_true, y_pred) * 100:.2f}%")
```

**Expected Output:**
```text
MAE : 15.00
MSE : 250.00
RMSE: 15.81
R²  : 0.9800
MAPE: 6.67%
```

*(Exact check: errors `[10, -10, -20, 20]` → `MAE = 60/4 = 15.00`, `MSE = 1000/4 = 250.00`, `RMSE = √250 = 15.8114`, `R² = 1 - 1000/50000 = 0.9800`, `MAPE = (0.10 + 0.05 + 0.0667 + 0.05)/4 = 6.67%`.)*

---

## 4. Practical Real-World Examples

### 4.1 Threshold Tuning on Validation Set for Fraud / Churn Recall Target

Default threshold `0.5` is arbitrary when false negatives cost 20× more than false positives. Tune the threshold on **validation predictions** (or use `TunedThresholdClassifierCV` inside CV), then freeze it for `X_test`.

```python
import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve

y_val = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
val_probs = np.array([0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.48, 0.30, 0.42, 0.85])

prec, rec, thresholds = precision_recall_curve(y_val, val_probs)
# Note: len(thresholds) == len(prec) - 1
f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
best_idx = int(np.argmax(f1s))
best_thr = thresholds[best_idx]

print(f"Default 0.50 -> F1: {f1_score(y_val, (val_probs >= 0.50).astype(int)):.3f}")
print(f"Best thr {best_thr:.2f} -> F1: {f1s[best_idx]:.3f} (P={prec[best_idx]:.3f}, R={rec[best_idx]:.3f})")
```

**Expected Output:**
```text
Default 0.50 -> F1: 0.500
Best thr 0.30 -> F1: 0.750 (P=0.600, R=1.000)
```

*(Exact verification: at `thr=0.50`, only `0.85` is predicted positive → `TP=1, FP=0, FN=2` → `F1 = 2/4 = 0.500`. At `thr=0.30`, predicted positives are `{0.30, 0.35, 0.42, 0.48, 0.85}` → `TP=3, FP=2, FN=0` → `P=3/5=0.600, R=3/3=1.000, F1 = 6/8 = 0.750`!)*

### 4.2 Plotting Confusion Matrix & Automated CV Threshold Tuning (`sklearn 1.5+`)

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import TunedThresholdClassifierCV, train_test_split

X, y = make_classification(
    n_samples=500, n_features=6, weights=[0.9, 0.1], random_state=42
)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# TunedThresholdClassifierCV finds optimal threshold via internal CV on X_tr!
clf = TunedThresholdClassifierCV(LogisticRegression(), scoring="f1", cv=5, random_state=42)
clf.fit(X_tr, y_tr)
print(f"CV-tuned threshold: {clf.best_threshold_:.3f}")

disp = ConfusionMatrixDisplay.from_estimator(
    clf, X_te, y_te, display_labels=["No Churn", "Churn"], normalize="true", cmap="Blues"
)
plt.title("Normalized Confusion Matrix (Test)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
```

**Expected Output:**
```text
CV-tuned threshold: 0.241
```

*(Saves `confusion_matrix.png` with row-normalized recall percentages. Exact threshold depends on CV split.)*

---

## 5. Common Mistakes & Solutions

| ❌ Mistake | ✅ Solution |
| --- | --- |
| Calling `mean_squared_error(y_true, y_pred, squared=False)`. | Use **`root_mean_squared_error(y_true, y_pred)`** (`squared=False` was removed in sklearn 1.6). |
| Passing hard labels `y_pred` into `roc_auc_score` or `average_precision_score`. | Pass continuous **scores/probabilities** (`predict_proba[:, 1]` or `decision_function`). |
| Reporting `accuracy_score` on a 1%–5% imbalanced dataset. | Use `average_precision_score` (PR-AUC), `f1_score`, `recall@precision`, or `roc_auc_score`. |
| Tuning the decision threshold on `X_test`. | **Threshold leakage!** Tune on `X_val` or use `TunedThresholdClassifierCV` on `X_train`. |
| Using `MAPE` when `y_true` contains `0` or near-zero values. | Use `MAE`, `RMSE`, or `WAPE` (`sum(|y - ŷ|) / sum(|y|)`). |
| Assuming `R²` is bounded in `[0, 1]`. | On held-out test data, a poor model yields **negative `R²`** (worse than predicting the constant mean). |

---

## 6. Metric Selection Decision Table

| Problem Type | Best Primary Metric | Secondary / Diagnostic |
| --- | --- | --- |
| Balanced binary classification | `f1_score` or `accuracy_score` | `roc_auc_score`, `confusion_matrix` |
| Rare-event binary (fraud, defect, rare disease) | `average_precision_score` (PR-AUC) | `recall_score` at fixed false-positive budget |
| Ranking / probability ordering (ads, credit risk) | `roc_auc_score` | `log_loss` / `brier_score_loss` (calibration) |
| Cost-sensitive spam / blocking (avoid false positives) | `precision_score` | `fbeta_score(beta=0.5)` |
| Safety / cancer screening (avoid false negatives) | `recall_score` | `fbeta_score(beta=2.0)` |
| Multiclass with rare important classes | `f1_score(..., average="macro")` | `classification_report` |
| Regression with large errors unacceptable (pricing) | `root_mean_squared_error` | `r2_score`, residual plot |
| Regression with outliers (delivery ETA, rent) | `mean_absolute_error` | median absolute error (`median_absolute_error`) |
| Multiplicative / count regression (`y >= 0`) | `root_mean_squared_log_error` | `mean_poisson_deviance` |

---

## 7. Practice Exercises

1. **(Easy)** Compute `root_mean_squared_error`, `mean_absolute_error`, and `r2_score` on `y_true = [3, 5, 7, 9]` and `y_pred = [2.5, 5.5, 6.0, 10.0]`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

   y_true = np.array([3.0, 5.0, 7.0, 9.0])
   y_pred = np.array([2.5, 5.5, 6.0, 10.0])
   print("MAE :", mean_absolute_error(y_true, y_pred))           # 0.75
   print("RMSE:", round(root_mean_squared_error(y_true, y_pred), 4))  # 0.7906
   print("R2  :", round(r2_score(y_true, y_pred), 4))            # 0.875
   ```
   </details>

2. **(Easy)** Given `y_true = [0, 0, 1, 1]` and `y_prob = [0.2, 0.4, 0.35, 0.8]`, compute `roc_auc_score` and `average_precision_score` correctly (using probabilities, not thresholded labels).
   <details><summary>Solution</summary>

   ```python
   from sklearn.metrics import average_precision_score, roc_auc_score

   y_true = [0, 0, 1, 1]
   y_prob = [0.2, 0.4, 0.35, 0.8]
   print("ROC-AUC:", roc_auc_score(y_true, y_prob))              # 0.75
   print("PR-AUC :", round(average_precision_score(y_true, y_prob), 4))  # 0.8333
   ```
   </details>

3. **(Medium)** Write a function that finds the highest threshold achieving **at least 90% recall** on a validation set, and prints its corresponding precision and F1.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.metrics import precision_recall_curve

   def threshold_for_min_recall(y_true, y_prob, min_recall: float = 0.90):
       prec, rec, thr = precision_recall_curve(y_true, y_prob)
       valid = np.where(rec[:-1] >= min_recall)[0]
       idx = valid[-1]  # highest threshold meeting recall target
       f1 = 2 * prec[idx] * rec[idx] / (prec[idx] + rec[idx] + 1e-12)
       return float(thr[idx]), float(prec[idx]), float(rec[idx]), float(f1)
   ```
   </details>

4. **(Medium)** Print a multiclass `roc_auc_score(..., multi_class="ovr", average="macro")` using a fitted `LogisticRegression` on the Iris dataset.
   <details><summary>Solution</summary>

   ```python
   from sklearn.datasets import load_iris
   from sklearn.linear_model import LogisticRegression
   from sklearn.metrics import roc_auc_score
   from sklearn.model_selection import train_test_split

   X, y = load_iris(return_X_y=True)
   X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
   clf = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
   auc = roc_auc_score(y_te, clf.predict_proba(X_te), multi_class="ovr", average="macro")
   print(f"Multiclass OvR ROC-AUC: {auc:.4f}")
   ```
   </details>

5. **(Advanced)** Why does `average_precision_score` often look much harsher than `roc_auc_score` when positive prevalence is 1%? Illustrate with a small concrete array.
   <details><summary>Solution</summary>

   `ROC-AUC` normalizes false positives by the huge number of true negatives (`FPR = FP / N_neg`), so 50 false alarms out of 1,000 negatives looks tiny (`FPR = 0.05`). `PR-AUC` compares `FP` directly against `TP` (`Precision = TP / (TP + FP)`), so 50 false alarms alongside 10 true positives drops precision to `10/60 = 0.167`!
   </details>

6. **(Advanced)** Compute custom **WAPE** (Weighted Absolute Percentage Error = `sum(|y - ŷ|) / sum(|y|)`) and compare it against `mean_absolute_percentage_error` when one sample has `y_true = 0.001`.
   <details><summary>Solution</summary>

   ```python
   import numpy as np
   from sklearn.metrics import mean_absolute_percentage_error

   y_true = np.array([100.0, 200.0, 0.001])
   y_pred = np.array([105.0, 195.0, 1.0])
   wape = np.abs(y_true - y_pred).sum() / np.abs(y_true).sum()
   mape = mean_absolute_percentage_error(y_true, y_pred)
   print(f"WAPE: {wape*100:.2f}% | MAPE: {mape*100:.2f}%")
   ```
   </details>

---

## 8. Quick Revision Summary

- Use **`root_mean_squared_error(y_true, y_pred)`** — `mean_squared_error(..., squared=False)` was removed in sklearn 1.6.
- Pass **probabilities/scores** (not class predictions) to `roc_auc_score`, `average_precision_score`, and `log_loss`.
- For imbalanced classification, prefer `average_precision_score` (PR-AUC) + threshold tuning on validation (or `TunedThresholdClassifierCV`).
- Multiclass `average="macro"` treats rare classes equally; `"weighted"` reflects support; `"micro"` pools globally.
- Never tune decision thresholds on `X_test`.
- Avoid `MAPE` when targets can be near zero; use `MAE`, `RMSE`, or `WAPE`.

## Related Notes

- [Train / Test Split & Cross-Validation](./train_test_split.md)
- [Model Training & Hyperparameter Tuning](./model_training.md)
- [Scikit-Learn Pipelines](./scikit_learn_pipeline.md)
- [ML Implementation Exercises](../09_Practice/ml_implementation_exercises.md)
