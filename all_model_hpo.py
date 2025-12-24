# ============================================================
# Group-aware classification + model ranking by VAL AUC
# then threshold tuning ONLY for top K models
#
# Tweaks requested:
# 1) Instead of averaging "best models", pick the SINGLE (model, split)
#    that performed best on the TEST set after threshold tuning.
# 2) For HPO: pick top 2 UNIQUE models based on SINGLE-SPLIT TEST performance
#    (not mean across splits).
# ============================================================

import os
import warnings
import pickle
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
import json


from sklearn.metrics import (
    roc_auc_score, f1_score, balanced_accuracy_score,
    precision_score, recall_score, accuracy_score
)

from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold, RandomizedSearchCV  # GroupKFold already imported, but fine
from sklearn.model_selection import StratifiedKFold


warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------
# USER SETTINGS
# ----------------------------
SEED = 0

# Data location (change this)
DATA_PATH = "mer_features_all.csv"  # can be .csv or .parquet

# Columns
GROUP_COL = "patient_folder"

# If your dataset already has "target", we use it.
# Otherwise we'll try to create it from this label column:
LABEL_COL_FALLBACK = "is_stn"

# Features (as in your snippet)
FEATURE_COLS = ["avg_diag_line_len","shannon_entropy","sample_entropy","katz_fd","epsilon","RR","DET","L_rqa","ENT_rqa","lyapunov","hurst","dfa","higuchi","perm_entropy","lzc","apen","tsallis_ent"]

# Hyperparameter optimization
HPO_N_ITER = 20       # number of random search iterations per model
HPO_N_FOLDS = 3       # group-aware CV folds for HPO


# Outer / inner splits (group-aware)
N_SPLITS = 5
TEST_GROUP_FRACTION = 0.2
VAL_GROUP_FRACTION = 0.2

# Rank all models by VALIDATION AUC, then threshold-tune only top K
TOP_K = 15

# Verbosity
VERBOSE = 1  # 0 = silent, 1 = progress prints, 2 = more threshold detail

# Output
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# Helper functions
# ============================================================
def get_scores(pipe, X):
    """Return a [0,1]-like score for thresholding."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    if hasattr(pipe, "decision_function"):
        s = pipe.decision_function(X)
        s = (s - s.min()) / (s.max() - s.min() + 1e-12)  # simple scaling
        return s
    return pipe.predict(X).astype(float)


def metrics_at_threshold(y_true, y_score, thr):
    y_pred = (y_score >= thr).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, y_score),   # independent of thr
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def pick_threshold(
    y_true, y_score, grid=None,
    use_metrics=("f1", "balanced_accuracy", "precision", "recall", "accuracy"),
    agg="geomean",
    verbose=False,
    label=""
):
    if grid is None:
        grid = np.linspace(0.01, 0.99, 99)

    rows = []
    for j, t in enumerate(grid, start=1):
        m = metrics_at_threshold(y_true, y_score, t)
        m["threshold"] = float(t)
        rows.append(m)

        if verbose and (j % 20 == 0 or j == len(grid)):
            print(f"    [{label}] threshold grid progress: {j}/{len(grid)}")

    thr_df = pd.DataFrame(rows)

    # aggregate multiple metrics into a single “best threshold” score
    M = thr_df[list(use_metrics)].clip(1e-12)
    if agg == "mean":
        thr_df["score"] = M.mean(axis=1)
    elif agg == "rank_mean":
        thr_df["score"] = -M.rank(ascending=False).mean(axis=1)
    else:  # "geomean"
        thr_df["score"] = np.exp(np.log(M).mean(axis=1))

    best = thr_df.loc[thr_df["score"].idxmax()].copy()
    best_thr = float(best["threshold"])

    if verbose:
        print(
            f"    [{label}] best_thr={best_thr:.2f} | "
            f"F1={best['f1']:.3f} BalAcc={best['balanced_accuracy']:.3f} "
            f"Prec={best['precision']:.3f} Rec={best['recall']:.3f} Acc={best['accuracy']:.3f}"
        )
        if VERBOSE >= 2:
            print("    Top 5 thresholds by aggregate score:")
            print(
                thr_df.sort_values("score", ascending=False)[
                    ["threshold", "score", "f1", "balanced_accuracy", "precision", "recall", "accuracy"]
                ].head(5).to_string(index=False)
            )

    return best_thr, thr_df


# ============================================================
# Load dataset
# ============================================================
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"DATA_PATH not found: {DATA_PATH}")

if DATA_PATH.lower().endswith(".csv"):
    df = pd.read_csv(DATA_PATH)
elif DATA_PATH.lower().endswith(".parquet"):
    df = pd.read_parquet(DATA_PATH)
else:
    raise ValueError("DATA_PATH must be a .csv or .parquet")

# Basic checks
missing = [c for c in [GROUP_COL] + FEATURE_COLS if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# ----------------------------
# Define / coerce the target column
# ----------------------------
if "target" not in df.columns:
    if LABEL_COL_FALLBACK not in df.columns:
        raise ValueError(
            "No 'target' column found and LABEL_COL_FALLBACK not present. "
            f"Add 'target' or provide a label column like '{LABEL_COL_FALLBACK}'."
        )

    y_raw = df[LABEL_COL_FALLBACK]
    if y_raw.dropna().nunique() != 2:
        raise ValueError(f"Label column '{LABEL_COL_FALLBACK}' must be binary (2 unique values).")

    if pd.api.types.is_numeric_dtype(y_raw):
        df["target"] = (y_raw.astype(float) > 0).astype(int)
    else:
        classes = sorted([x for x in y_raw.dropna().unique()])
        mapping = {classes[0]: 0, classes[1]: 1}
        df["target"] = y_raw.map(mapping).astype(int)

df["target"] = df["target"].astype(int)
if df["target"].nunique() != 2:
    raise ValueError("target must be binary with exactly 2 classes after processing.")

df = df.dropna(subset=FEATURE_COLS + ["target", GROUP_COL]).reset_index(drop=True)

if VERBOSE:
    print(f"Loaded df: {df.shape} | pos_rate={df['target'].mean():.3f} | groups={df[GROUP_COL].nunique()}")


# ============================================================
# Define models
# ============================================================
models = {}

# xgboost is optional; include if installed
try:
    from xgboost import XGBClassifier
    has_xgb = True
except Exception:
    has_xgb = False
    if VERBOSE:
        print("XGBoost not available (xgboost not installed). Skipping XGBoost.")

models.update({
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=SEED,
        class_weight="balanced",
    ),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=SEED,
        class_weight="balanced",
    ),
    # "k-NN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(
        random_state=SEED,
        class_weight="balanced",
    ),
    "AdaBoost": AdaBoostClassifier(
        n_estimators=50,
        random_state=SEED,
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        random_state=SEED,
        class_weight="balanced",
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        random_state=SEED,
    ),
    "MLP": MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=1e-3,
        max_iter=2000,
        early_stopping=True,
        random_state=SEED,
    ),
    "Gaussian NB": GaussianNB(),
})

if has_xgb:
    models["XGBoost"] = XGBClassifier(
        eval_metric="logloss",
        random_state=SEED,
    )

# Hyperparameter search spaces (A)
PARAM_DISTS = {
    "Random Forest": {
        "clf__n_estimators": [100, 200, 400],
        "clf__max_depth": [None, 5, 10, 20],
        "clf__max_features": ["sqrt", "log2", 0.5, 0.8],
    },
    "Extra Trees": {
        "clf__n_estimators": [100, 200, 400],
        "clf__max_depth": [None, 5, 10, 20],
        "clf__max_features": ["sqrt", "log2", 0.5, 0.8],
    },
    "Gradient Boosting": {
        "clf__n_estimators": [100, 200, 400],
        "clf__learning_rate": [0.01, 0.05, 0.1],
        "clf__max_depth": [1, 2, 3],
    },
    "Logistic Regression": {
        "clf__C": np.logspace(-3, 2, 6),
        "clf__solver": ["lbfgs", "liblinear"],
    },
    "Decision Tree": {
        "clf__max_depth": [None, 3, 5, 10, 20],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
    },
    "MLP": {
        "clf__hidden_layer_sizes": [
            (64,), (128,), (64, 32), (128, 64)
        ],
        "clf__alpha": [1e-4, 1e-3, 1e-2],
        "clf__learning_rate_init": [1e-3, 5e-4],
    },
    "AdaBoost" : {
    "clf__n_estimators": [50, 100, 200],
    "clf__learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
    },
    "Gaussian NB" : {
    "clf__var_smoothing": np.logspace(-12, -6, 7),
}

}

if has_xgb:
    PARAM_DISTS["XGBoost"] = {
        "clf__n_estimators": [100, 200, 400],
        "clf__max_depth": [2, 3, 4],
        "clf__learning_rate": [0.01, 0.05, 0.1],
        "clf__subsample": [0.7, 0.9, 1.0],
        "clf__colsample_bytree": [0.7, 0.9, 1.0],
    }



# ============================================================
# Outer CV (group-wise) + inner validation for ranking & threshold tuning
# ============================================================
outer = GroupShuffleSplit(
    n_splits=N_SPLITS,
    test_size=TEST_GROUP_FRACTION,
    random_state=SEED
)

results = []
artifacts = []

for split_id, (train_idx, test_idx) in enumerate(
    outer.split(df[FEATURE_COLS], df["target"], groups=df[GROUP_COL])
):
    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    if train_df["target"].nunique() < 2 or test_df["target"].nunique() < 2:
        if VERBOSE:
            print(f"[Split {split_id}] skipped (single-class in train or test)")
        continue

    # Inner validation split (group-wise) within the outer train
    inner = GroupShuffleSplit(
        n_splits=1,
        test_size=VAL_GROUP_FRACTION,
        random_state=SEED + 1000 + split_id
    )
    inner_train_idx, val_idx = next(
        inner.split(train_df[FEATURE_COLS], train_df["target"], groups=train_df[GROUP_COL])
    )

    tr_df = train_df.iloc[inner_train_idx]
    val_df = train_df.iloc[val_idx]

    X_tr, y_tr = tr_df[FEATURE_COLS], tr_df["target"].to_numpy()
    X_val, y_val = val_df[FEATURE_COLS], val_df["target"].to_numpy()

    X_train_full, y_train_full = train_df[FEATURE_COLS], train_df["target"].to_numpy()
    X_test, y_test = test_df[FEATURE_COLS], test_df["target"].to_numpy()

    if VERBOSE:
        print(
            f"\n[Split {split_id}] "
            f"train={len(train_df)} val={len(val_df)} test={len(test_df)} | "
            f"pos(train)={y_train_full.mean():.3f} pos(val)={y_val.mean():.3f} pos(test)={y_test.mean():.3f}"
        )

    # --------------------------------------------------------
    # 1) Fit ALL models (on inner-train) and rank by VAL AUC
    # --------------------------------------------------------
        # --------------------------------------------------------
    # 1) Fit ALL models (with HPO) on inner-train and rank by VAL AUC
    # --------------------------------------------------------
    val_rank_rows = []
    val_score_cache = {}   # model_name -> val scores on inner-val
    tuned_pipes = {}       # model_name -> best estimator (Pipeline)

    for model_name, model in models.items():
        if VERBOSE:
            print(f"  -> HPO + fitting for ranking: {model_name} ...", end="")

        base_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", clone(model))
        ])

        best_params = {}
        val_auc_cv = None

        # Hyperparameter search if config exists
        if model_name in PARAM_DISTS and HPO_N_ITER > 0:
            cv_inner = GroupKFold(n_splits=HPO_N_FOLDS)

            search = RandomizedSearchCV(
                estimator=base_pipe,
                param_distributions=PARAM_DISTS[model_name],
                n_iter=HPO_N_ITER,
                scoring="roc_auc",
                cv=cv_inner,
                n_jobs=-1,
                random_state=SEED,
            )
            search.fit(X_tr, y_tr, groups=tr_df[GROUP_COL])

            pipe_rank = search.best_estimator_
            best_params = search.best_params_
            val_auc_cv = search.best_score_
        else:
            # No HPO for this model
            pipe_rank = base_pipe
            pipe_rank.fit(X_tr, y_tr)

        # Evaluate on held-out inner-val
        val_score = get_scores(pipe_rank, X_val)
        val_auc = roc_auc_score(y_val, val_score)

        val_score_cache[model_name] = val_score
        tuned_pipes[model_name] = pipe_rank

        row = {
            "model": model_name,
            "val_auc": float(val_auc),
        }
        if val_auc_cv is not None:
            row["val_auc_cv"] = float(val_auc_cv)
        if best_params:
            row["best_params"] = json.dumps(best_params, default=str)

        val_rank_rows.append(row)

        if VERBOSE:
            extra = f", cv_auc={val_auc_cv:.4f}" if val_auc_cv is not None else ""
            print(f" done | val_auc={val_auc:.4f}{extra}")

    val_rank_df = pd.DataFrame(val_rank_rows).sort_values("val_auc", ascending=False)
    top_models = val_rank_df.head(min(TOP_K, len(val_rank_df)))["model"].tolist()

    if VERBOSE:
        print("\n  Top models by VAL AUC:")
        print(val_rank_df.head(min(TOP_K, len(val_rank_df))).to_string(index=False))

    # --------------------------------------------------------
    # 2) Threshold search ONLY for top K models, using VAL scores
    #    Then refit (with tuned hyperparams) on full outer-train,
    #    calibrate probabilities, and evaluate on outer-test
    # --------------------------------------------------------
    for model_name in top_models:
        val_score = val_score_cache[model_name]
        pipe_base = tuned_pipes[model_name]  # best estimator from HPO

        if VERBOSE:
            print(f"\n  => threshold tuning: {model_name}")

        best_thr, _ = pick_threshold(
            y_val, val_score,
            agg="geomean",
            verbose=bool(VERBOSE),
            label=f"split={split_id} model={model_name}"
        )

        if VERBOSE:
            print(f"  -> refit + calibrate on full outer-train: {model_name} ...", end="")

        # Probability calibration (not group-aware here, but still CV-based)
        cv_cal = StratifiedKFold(
            n_splits=HPO_N_FOLDS,
            shuffle=True,
            random_state=SEED + split_id,
        )

        calibrated = CalibratedClassifierCV(
            estimator=clone(pipe_base),
            method="isotonic",   # or "sigmoid" if data is small / noisy
            cv=cv_cal,
        )

        # IMPORTANT: no 'groups=' here
        calibrated.fit(
            X_train_full,
            y_train_full,
        )

        pipe_final = calibrated



        if VERBOSE:
            print(" done. evaluating on outer-test...", end="")

        test_score = get_scores(pipe_final, X_test)
        met = metrics_at_threshold(y_test, test_score, best_thr)

        if VERBOSE:
            print(
                f" done | thr={best_thr:.2f} | "
                f"F1={met['f1']:.3f} BalAcc={met['balanced_accuracy']:.3f} "
                f"Prec={met['precision']:.3f} Rec={met['recall']:.3f} "
                f"AUC={met['roc_auc']:.3f}"
            )

        results.append({
            "model": model_name,
            "split_id": split_id,
            "val_auc": float(val_rank_df.loc[val_rank_df["model"] == model_name, "val_auc"].iloc[0]),
            "threshold": float(best_thr),
            **met,
            "n_samples_test": int(len(y_test)),
            "pos_ratio_test": float(y_test.mean()),
            "pos_ratio_train": float(y_train_full.mean()),
            "calibrated": True,
            # store for later analysis/retuning without refitting
            "y_test": y_test,
            "y_score_test": test_score,
        })

        artifacts.append({
            "model": model_name,
            "split_id": split_id,
            "estimator": pipe_final,
        })

# ============================================================
# Build outputs + save
# ============================================================
results_best_df = pd.DataFrame(results)
artifacts_df = pd.DataFrame(artifacts)

if VERBOSE:
    print("\nDone.")
    print("results_best_df shape:", results_best_df.shape)
    print("artifacts_df shape:", artifacts_df.shape)

# Save a light CSV (without the numpy arrays)
light_cols = [c for c in results_best_df.columns if c not in ["y_test", "y_score_test"]]
results_best_df[light_cols].to_csv(os.path.join(OUT_DIR, "results_best_df.csv"), index=False)

# Save full objects (includes arrays + fitted estimators)
with open(os.path.join(OUT_DIR, "results_best_df.pkl"), "wb") as f:
    pickle.dump(results_best_df, f)

with open(os.path.join(OUT_DIR, "artifacts_df.pkl"), "wb") as f:
    pickle.dump(artifacts_df, f)

print(f"Saved:\n- {OUT_DIR}/results_best_df.csv\n- {OUT_DIR}/results_best_df.pkl\n- {OUT_DIR}/artifacts_df.pkl")

# ============================================================
# Per-model summary across outer splits (D)
# ============================================================
metrics_list = ["roc_auc", "f1", "balanced_accuracy", "precision", "recall", "accuracy"]
summary_rows = []

for model_name, grp in results_best_df.groupby("model"):
    n = len(grp)
    row = {"model": model_name, "n_splits": n}
    for m in metrics_list:
        mean = grp[m].mean()
        std = grp[m].std()
        row[f"{m}_mean"] = float(mean)
        row[f"{m}_std"] = float(std)

        if n > 1:
            se = std / np.sqrt(n)
            ci_low = mean - 1.96 * se
            ci_high = mean + 1.96 * se
        else:
            ci_low = np.nan
            ci_high = np.nan

        row[f"{m}_ci_low"] = float(ci_low) if not np.isnan(ci_low) else np.nan
        row[f"{m}_ci_high"] = float(ci_high) if not np.isnan(ci_high) else np.nan

    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
summary_path = os.path.join(OUT_DIR, "model_summary_by_outer_split.csv")
summary_df.to_csv(summary_path, index=False)

if VERBOSE:
    print("\nPer-model summary across outer splits (mean ± std):")
    print(
        summary_df[
            ["model", "n_splits",
             "roc_auc_mean", "roc_auc_std",
             "balanced_accuracy_mean", "balanced_accuracy_std"]
        ].to_string(index=False)
    )
    print(f"\nSaved per-model summary to {summary_path}")

# ============================================================
# Rank models by TEST performance (after tuning) + save top-10
# ============================================================
BEST_BY = "roc_auc"  # or "f1" / "balanced_accuracy"

sort_cols = [BEST_BY, "f1", "balanced_accuracy", "accuracy"]
results_best_df_sorted = results_best_df.sort_values(sort_cols, ascending=False).reset_index(drop=True)

# --- Print & save TOP-10 (model, split) combos ---
TOP_N_SAVE = 10
top_n = min(TOP_N_SAVE, len(results_best_df_sorted))
top10_df = results_best_df_sorted.head(top_n)

print(f"\n=== TOP {top_n} (model, split) on TEST after threshold tuning ===")
print(
    top10_df[
        ["model", "split_id", "threshold", "roc_auc", "f1",
         "balanced_accuracy", "precision", "recall", "accuracy"]
    ].to_string(index=False)
)

# Save each of the top-10 models as a separate .pkl (+ small JSON meta)
top_models_paths = []

for rank, row in enumerate(top10_df.itertuples(index=False), start=1):
    model_name = row.model
    split_id = int(row.split_id)
    thr = float(row.threshold)
    auc = float(row.roc_auc)

    # Retrieve fitted pipeline
    match = artifacts_df.query("model == @model_name and split_id == @split_id")
    if match.empty:
        print(f"[WARN] Could not find estimator for model={model_name}, split={split_id}")
        continue

    pipe = match.iloc[0]["estimator"]

    # Build filenames
    safe_model = str(model_name).replace(" ", "_")
    pkl_name = f"top{rank:02d}_{safe_model}_split{split_id}_auc{auc:.3f}_thr{thr:.2f}.pkl"
    json_name = f"top{rank:02d}_{safe_model}_split{split_id}_meta.json"

    pkl_path = os.path.join(OUT_DIR, pkl_name)
    json_path = os.path.join(OUT_DIR, json_name)

    # Save model
    with open(pkl_path, "wb") as f:
        pickle.dump(pipe, f)

    # Save metadata (row without big arrays)
    meta_dict = (
        pd.Series(row._asdict())
        .drop(labels=["y_test", "y_score_test"], errors="ignore")
        .to_dict()
    )
    with open(json_path, "w") as f:
        json.dump(meta_dict, f, indent=2)

    top_models_paths.append(pkl_path)

print(f"\nSaved top-{top_n} models to:")
for p in top_models_paths:
    print(" -", p)

# ============================================================
# Single BEST (model, split) on TEST after threshold tuning
#   (also save it explicitly)
# ============================================================
best_row = results_best_df_sorted.iloc[0]
BEST_MODEL = best_row["model"]
BEST_SPLIT = int(best_row["split_id"])
BEST_THR = float(best_row["threshold"])

print("\n=== BEST (model, split) on TEST after threshold tuning ===")
print(best_row[["model", "split_id", "threshold", "roc_auc", "f1",
                "balanced_accuracy", "precision", "recall", "accuracy"]])

# Retrieve the fitted pipeline for that exact split/model
best_match = artifacts_df.query("model == @BEST_MODEL and split_id == @BEST_SPLIT")
best_pipe = best_match.iloc[0]["estimator"]

print("\nRetrieved best_pipe:", BEST_MODEL, "split", BEST_SPLIT, "thr", BEST_THR)

# Save best model separately for convenience
safe_best_model = str(BEST_MODEL).replace(" ", "_")
best_model_path = os.path.join(OUT_DIR, f"best_{safe_best_model}_split{BEST_SPLIT}_auc{best_row['roc_auc']:.3f}_thr{BEST_THR:.2f}.pkl")
best_meta_path = os.path.join(OUT_DIR, f"best_{safe_best_model}_split{BEST_SPLIT}_meta.json")

with open(best_model_path, "wb") as f:
    pickle.dump(best_pipe, f)

best_meta = best_row.drop(labels=["y_test", "y_score_test"], errors="ignore").to_dict()
with open(best_meta_path, "w") as f:
    json.dump(best_meta, f, indent=2)

print(f"\nSaved best model to:\n- {best_model_path}\n- {best_meta_path}")
