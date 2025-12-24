import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    precision_score, recall_score, f1_score,
    balanced_accuracy_score, accuracy_score,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve


# ----------------------------
# CONFIG
# ----------------------------
OUT_DIR = "outputs"
RESULTS_PKL = os.path.join(OUT_DIR, "results_best_df.pkl")
ARTIFACTS_PKL = os.path.join(OUT_DIR, "artifacts_df.pkl")  # used for feature importance (optional)

# Criterion to choose the "best" (model, split) based on TEST performance
BEST_BY = "roc_auc"   # or "f1" / "balanced_accuracy"

# Threshold sweep grid
THRESH_GRID = np.linspace(0.01, 0.99, 99)

# Feature names (update to your full list)
FEATURE_COLS = ["avg_diag_line_len","shannon_entropy","sample_entropy","katz_fd","epsilon","RR","DET","L_rqa","ENT_rqa","lyapunov","hurst","dfa","higuchi","perm_entropy","lzc","apen","tsallis_ent"]

# ----------------------------
# Load saved results
# ----------------------------
with open(RESULTS_PKL, "rb") as f:
    results_best_df = pickle.load(f)

# Pick the best (model, split) according to BEST_BY and tie-breakers
sort_cols = [BEST_BY, "f1", "balanced_accuracy", "accuracy"]
best_row = results_best_df.sort_values(sort_cols, ascending=False).iloc[0]

model_name = best_row["model"]
split_id = int(best_row["split_id"])
thr = float(best_row["threshold"])

y_true = np.asarray(best_row["y_test"]).astype(int)
y_score = np.asarray(best_row["y_score_test"]).astype(float)

y_pred = (y_score >= thr).astype(int)

print(f"Selected model: {model_name} | split={split_id} | threshold={thr:.2f}")
print(f"Test set size: N={len(y_true)}, positive rate={y_true.mean():.3f}")


# ----------------------------
# Helper: ROC point at the chosen threshold
# ----------------------------
def roc_point_at_threshold(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return fpr, tpr, cm


# ============================================================
# 0) Scalar metrics at the chosen threshold
# ============================================================
auc = roc_auc_score(y_true, y_score)
fpr_thr, tpr_thr, cm = roc_point_at_threshold(y_true, y_pred)

prec_thr = precision_score(y_true, y_pred, zero_division=0)
rec_thr = recall_score(y_true, y_pred, zero_division=0)
f1_thr = f1_score(y_true, y_pred, zero_division=0)
bacc_thr = balanced_accuracy_score(y_true, y_pred)
acc_thr = accuracy_score(y_true, y_pred)
brier = brier_score_loss(y_true, y_score)

print("\n=== Test metrics at chosen threshold ===")
print(f"ROC-AUC        : {auc:.3f}")
print(f"Brier score    : {brier:.3f} (lower is better)")
print(f"Accuracy       : {acc_thr:.3f}")
print(f"Balanced Acc   : {bacc_thr:.3f}")
print(f"Precision      : {prec_thr:.3f}")
print(f"Recall (Sens.) : {rec_thr:.3f}")
print(f"F1-score       : {f1_thr:.3f}")
print(f"TPR @thr       : {tpr_thr:.3f}")
print(f"FPR @thr       : {fpr_thr:.3f}")


# ============================================================
# 1) Confusion matrix at tuned threshold
# ============================================================
fig, ax = plt.subplots(figsize=(5, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Class 0", "Class 1"])
disp.plot(ax=ax, values_format="d", cmap="Blues", colorbar=False)
ax.set_title(
    f"Confusion Matrix | {model_name} | split={split_id}\n"
    f"thr={thr:.2f} | AUC={auc:.3f}"
)
ax.grid(False)
plt.tight_layout()
plt.show()


# ============================================================
# 2) ROC curve + threshold marker
# ============================================================
fpr, tpr, _ = roc_curve(y_true, y_score)

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(fpr, tpr, label=f"ROC (AUC={auc:.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", label="Random chance")
ax.scatter([fpr_thr], [tpr_thr], s=80,
           label=f"thr={thr:.2f} (TPR={tpr_thr:.2f}, FPR={fpr_thr:.2f})")

ax.set_xlabel("False Positive Rate (FPR)")
ax.set_ylabel("True Positive Rate (TPR)")
ax.set_title(f"ROC Curve | {model_name} | split={split_id}")
ax.legend(loc="lower right")
ax.grid(True)
plt.tight_layout()
plt.show()


# ============================================================
# 3) Precision–Recall (PR) curve + threshold marker
# ============================================================
prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_score)
ap = average_precision_score(y_true, y_score)

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(rec_curve, prec_curve, label=f"PR curve (AP={ap:.3f})")
ax.scatter([rec_thr], [prec_thr], s=80,
           label=f"thr={thr:.2f} (Prec={prec_thr:.2f}, Rec={rec_thr:.2f})")

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title(f"Precision–Recall Curve | {model_name} | split={split_id}")
ax.legend(loc="lower left")
ax.grid(True)
plt.tight_layout()
plt.show()


# ============================================================
# 4) Metrics vs threshold (threshold sweep)
# ============================================================
f1s, baccs, precs, recs, accs = [], [], [], [], []

for t in THRESH_GRID:
    yp = (y_score >= t).astype(int)
    f1s.append(f1_score(y_true, yp, zero_division=0))
    baccs.append(balanced_accuracy_score(y_true, yp))
    precs.append(precision_score(y_true, yp, zero_division=0))
    recs.append(recall_score(y_true, yp, zero_division=0))
    accs.append(accuracy_score(y_true, yp))

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(THRESH_GRID, f1s, label="F1")
ax.plot(THRESH_GRID, baccs, label="Balanced Accuracy")
ax.plot(THRESH_GRID, precs, label="Precision")
ax.plot(THRESH_GRID, recs, label="Recall")
ax.plot(THRESH_GRID, accs, label="Accuracy")

ax.axvline(thr, linestyle="--", label=f"Chosen threshold={thr:.2f}")
ax.set_xlabel("Threshold")
ax.set_ylabel("Metric value")
ax.set_title(f"Metrics as a function of threshold | {model_name} | split={split_id}")
ax.legend(loc="best")
ax.grid(True)
plt.tight_layout()
plt.show()


# ============================================================
# 5) Score distribution per true class
# ============================================================
scores_neg = y_score[y_true == 0]
scores_pos = y_score[y_true == 1]

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(scores_neg, bins=30, alpha=0.6, label=f"Class 0 (n={len(scores_neg)})")
ax.hist(scores_pos, bins=30, alpha=0.6, label=f"Class 1 (n={len(scores_pos)})")
ax.axvline(thr, linestyle="--", label=f"Threshold={thr:.2f}")

ax.set_xlabel("Model score / probability")
ax.set_ylabel("Count")
ax.set_title(f"Score distribution by true class | {model_name} | split={split_id}")
ax.legend(loc="best")
ax.grid(True)
plt.tight_layout()
plt.show()


# ============================================================
# 6) Calibration curve (reliability diagram)
# ============================================================
prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=10, strategy="quantile")

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(prob_pred, prob_true, marker="o", label="Model")
ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

ax.set_xlabel("Predicted probability")
ax.set_ylabel("Observed frequency")
ax.set_title(f"Calibration curve | {model_name} | split={split_id}\nBrier={brier:.3f}")
ax.legend(loc="best")
ax.grid(True)
plt.tight_layout()
plt.show()


# ============================================================
# 7) Feature importance (if available)
#    - Works with:
#        * tree models via feature_importances_
#        * linear models via coef_
#    - Handles calibrated models wrapping a Pipeline.
# ============================================================
def extract_base_estimator(estimator):
    """
    If estimator is a CalibratedClassifierCV, return the underlying estimator
    (typically a Pipeline with 'scaler' and 'clf'). Otherwise return as is.
    """
    if hasattr(estimator, "calibrated_classifiers_"):
        # Take the first calibrated classifier
        cal_clf = estimator.calibrated_classifiers_[0]
        if hasattr(cal_clf, "estimator"):
            return cal_clf.estimator
    return estimator


def extract_feature_importances(estimator, feature_names):
    """
    Try to extract feature importances from a (possibly wrapped) estimator.
    Returns (names, importances) or (None, None) if not available.
    """
    base_est = extract_base_estimator(estimator)

    # If it's a Pipeline, grab the final classifier ("clf")
    if hasattr(base_est, "named_steps"):
        clf = base_est.named_steps.get("clf", base_est)
    else:
        clf = base_est

    importances = None

    # Tree-based models
    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_, dtype=float)

    # Linear models (LogisticRegression, linear SVM, etc.)
    elif hasattr(clf, "coef_"):
        coef = np.asarray(clf.coef_, dtype=float)
        if coef.ndim == 1:
            importances = np.abs(coef)
        else:
            # Multi-class: average absolute coefficients across classes
            importances = np.mean(np.abs(coef), axis=0)

    if importances is None:
        return None, None

    if len(importances) != len(feature_names):
        print(
            f"[Info] Mismatch: model has {len(importances)} features but "
            f"FEATURE_COLS has {len(feature_names)}. Skipping importance plot."
        )
        return None, None

    return np.array(feature_names), importances


try:
    with open(ARTIFACTS_PKL, "rb") as f:
        artifacts_df = pickle.load(f)

    row_art = artifacts_df.query("model == @model_name and split_id == @split_id").iloc[0]
    est = row_art["estimator"]

    feat_names, importances = extract_feature_importances(est, FEATURE_COLS)

    if feat_names is not None:
        order = np.argsort(importances)[::-1]

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(feat_names[order], importances[order])
        ax.set_ylabel("Importance")
        ax.set_title(f"Feature importance | {model_name} | split={split_id}")
        ax.grid(True, axis="y")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()
    else:
        print("\n[Info] This model does not expose usable feature importances. Skipping plot.")

except FileNotFoundError:
    print(f"\n[Info] File not found: {ARTIFACTS_PKL}. Skipping feature importance.")
except Exception as e:
    print(f"\n[Info] Could not generate feature importance plot: {e}")

print("\nDone.")
