# ============================================================
# Group-aware classification + model ranking by VAL AUC
# then threshold tuning ONLY for top K models
#
# Memory-friendly version:
# - Nested, group-aware HPO (RandomizedSearchCV)
# - Calibration (CalibratedClassifierCV)
# - Per-feature-group saving
# - At any time, only a *few* models are in memory:
#     * during HPO ranking: 1 model at a time
#     * during threshold+calibration: 1 candidate + 1 best-so-far per group
# ============================================================

import os
import warnings
import pickle
import json
import gc

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    accuracy_score,
)
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------
# USER SETTINGS
# ----------------------------
SEED = 0

# Data location (change this)
DATA_PATH = "mer_features_all_46.csv"  # can be .csv or .parquet

# Columns
GROUP_COL = "patient_folder"

# If your dataset already has "target", we use it.
# Otherwise we'll try to create it from this label column:
LABEL_COL_FALLBACK = "is_stn"

# ============================
# FEATURE GROUP DEFINITIONS
# ============================

ENTROPY_FEATURES = [
    "shannon_entropy",
    "sample_entropy",
    "perm_entropy",
    "tsallis_ent",
    "apen",
]

DYNAMICAL_FEATURES = [
    "lyapunov",
    "hurst",
    "dfa",
    "higuchi",
    "katz_fd",
]

RQA_FEATURES = [
    "avg_diag_line_len",
    "epsilon",
    "RR",
    "DET",
    "L_rqa",
    "ENT_rqa",
]

# Combined groups
FEATURE_GROUPS = {
    "Entropy": ENTROPY_FEATURES,
    "Dynamical": DYNAMICAL_FEATURES,
    "RQA": RQA_FEATURES,
    "Entropy+RQA": sorted(set(ENTROPY_FEATURES + RQA_FEATURES)),
    "Dynamical+RQA": sorted(set(DYNAMICAL_FEATURES + RQA_FEATURES)),
    "Entropy+Dynamical": sorted(set(ENTROPY_FEATURES + DYNAMICAL_FEATURES)),
    "Entropy+Dynamical+RQA": sorted(
        set(ENTROPY_FEATURES + DYNAMICAL_FEATURES + RQA_FEATURES)
    ),
}

# All features used anywhere (union of all groups)
FEATURE_COLS = sorted(
    set(ENTROPY_FEATURES)
    | set(DYNAMICAL_FEATURES)
    | set(RQA_FEATURES)
)

# Hyperparameter optimization
HPO_N_ITER = 25       # number of random search iterations per model
HPO_N_FOLDS = 5       # folds for HPO CV and calibration CV

# Outer / inner splits (group-aware)
N_SPLITS = 10
TEST_GROUP_FRACTION = 0.2
VAL_GROUP_FRACTION = 0.2

# Rank all models by VALIDATION AUC, then threshold-tune only top K
TOP_K = 15

# Verbosity
VERBOSE = 1  # 0 = silent, 1 = progress prints, 2 = more threshold detail

# Output
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Global CSV with ALL trained models (across feature groups, splits, models)
GLOBAL_RESULTS_CSV = os.path.join(OUT_DIR, "all_results_all_groups.csv")
# Remove if exists to start fresh
if os.path.exists(GLOBAL_RESULTS_CSV):
    os.remove(GLOBAL_RESULTS_CSV)
global_header_written = False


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
    y_true,
    y_score,
    grid=None,
    use_metrics=("f1", "balanced_accuracy", "precision", "recall", "accuracy"),
    agg="geomean",
    verbose=False,
    label="",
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
                    [
                        "threshold",
                        "score",
                        "f1",
                        "balanced_accuracy",
                        "precision",
                        "recall",
                        "accuracy",
                    ]
                ]
                .head(5)
                .to_string(index=False)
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
        raise ValueError(
            f"Label column '{LABEL_COL_FALLBACK}' must be binary (2 unique values)."
        )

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
    print(
        f"Loaded df: {df.shape} | pos_rate={df['target'].mean():.3f} | "
        f"groups={df[GROUP_COL].nunique()}"
    )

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

models.update(
    {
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
    }
)

if has_xgb:
    models["XGBoost"] = XGBClassifier(
        eval_metric="logloss",
        random_state=SEED,
    )

# Hyperparameter search spaces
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
            (64,),
            (128,),
            (64, 32),
            (128, 64),
        ],
        "clf__alpha": [1e-4, 1e-3, 1e-2],
        "clf__learning_rate_init": [1e-3, 5e-4],
    },
    "AdaBoost": {
        "clf__n_estimators": [50, 100, 200],
        "clf__learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
    },
    "Gaussian NB": {
        "clf__var_smoothing": np.logspace(-12, -6, 7),
    },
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
# Outer CV (group-wise) + inner validation for ranking & tuning
# ============================================================
outer = GroupShuffleSplit(
    n_splits=N_SPLITS,
    test_size=TEST_GROUP_FRACTION,
    random_state=SEED,
)

# Precompute outer splits so they are shared across feature groups
outer_splits = list(
    outer.split(df[FEATURE_COLS], df["target"], groups=df[GROUP_COL])
)

# ============================================================
# Main loop over feature groups
# ============================================================
for group_name, group_cols in FEATURE_GROUPS.items():
    if VERBOSE:
        print("\n" + "#" * 80)
        print(f"=== FEATURE GROUP: {group_name} (n_features={len(group_cols)}) ===")
        print("#" * 80)

    # sanity check: all group_cols in df
    missing_grp = [c for c in group_cols if c not in df.columns]
    if missing_grp:
        print(f"[WARN] Skipping feature group {group_name}: missing cols {missing_grp}")
        continue

    # Local containers for this feature group only
    group_results = []

    # Track the single BEST model (across all splits/models) for this group
    best_score_tuple = None    # (roc_auc, f1, balanced_acc, accuracy)
    best_pipe_for_group = None
    best_meta_for_group = None

    for split_id, (train_idx, test_idx) in enumerate(outer_splits):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        if train_df["target"].nunique() < 2 or test_df["target"].nunique() < 2:
            if VERBOSE:
                print(
                    f"[{group_name} | Split {split_id}] skipped "
                    "(single-class in train or test)"
                )
            del train_df, test_df
            gc.collect()
            continue

        # Inner validation split (group-wise) within the outer train
        inner = GroupShuffleSplit(
            n_splits=1,
            test_size=VAL_GROUP_FRACTION,
            random_state=SEED + 1000 + split_id,
        )
        inner_train_idx, val_idx = next(
            inner.split(
                train_df[group_cols],
                train_df["target"],
                groups=train_df[GROUP_COL],
            )
        )

        tr_df = train_df.iloc[inner_train_idx]
        val_df = train_df.iloc[val_idx]

        X_tr, y_tr = tr_df[group_cols], tr_df["target"].to_numpy()
        X_val, y_val = val_df[group_cols], val_df["target"].to_numpy()

        X_train_full, y_train_full = (
            train_df[group_cols],
            train_df["target"].to_numpy(),
        )
        X_test, y_test = test_df[group_cols], test_df["target"].to_numpy()

        if VERBOSE:
            print(
                f"\n[{group_name} | Split {split_id}] "
                f"train={len(train_df)} val={len(val_df)} test={len(test_df)} | "
                f"pos(train)={y_train_full.mean():.3f} "
                f"pos(val)={y_val.mean():.3f} "
                f"pos(test)={y_test.mean():.3f}"
            )

        # --------------------------------------------------------
        # 1) HPO ranking: fit ALL models on inner-train, get best_params & val_auc
        #    IMPORTANT: we DO NOT keep any fitted models from this phase.
        # --------------------------------------------------------
        val_rank_rows = []
        model_best_params = {}  # model_name -> dict of best hyperparams

        for model_name, model in models.items():
            if VERBOSE:
                print(f"  -> HPO + ranking: {model_name} ...", end="")

            base_pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", clone(model)),
                ]
            )

            best_params = {}
            val_auc_cv = None

            if model_name in PARAM_DISTS and HPO_N_ITER > 0:
                cv_inner = GroupKFold(n_splits=HPO_N_FOLDS)

                search = RandomizedSearchCV(
                    estimator=base_pipe,
                    param_distributions=PARAM_DISTS[model_name],
                    n_iter=HPO_N_ITER,
                    scoring="roc_auc",
                    cv=cv_inner,
                    n_jobs=2,
                    random_state=SEED,
                )
                search.fit(X_tr, y_tr, groups=tr_df[GROUP_COL])

                best_params = search.best_params_
                val_auc_cv = search.best_score_

                # Evaluate on inner-val with best estimator
                pipe_rank = search.best_estimator_
                val_score = get_scores(pipe_rank, X_val)
                val_auc = roc_auc_score(y_val, val_score)

                # Drop fitted model + search to free memory
                del pipe_rank, search
            else:
                # No HPO: just fit once
                base_pipe.fit(X_tr, y_tr)
                val_score = get_scores(base_pipe, X_val)
                val_auc = roc_auc_score(y_val, val_score)
                del base_pipe

            model_best_params[model_name] = best_params

            row = {
                "feature_group": group_name,
                "model": model_name,
                "val_auc": float(val_auc),
            }
            if val_auc_cv is not None:
                row["val_auc_cv"] = float(val_auc_cv)
            if best_params:
                row["best_params"] = json.dumps(best_params, default=str)

            val_rank_rows.append(row)

            if VERBOSE:
                extra = (
                    f", cv_auc={val_auc_cv:.4f}"
                    if val_auc_cv is not None
                    else ""
                )
                print(f" done | val_auc={val_auc:.4f}{extra}")

            # Free anything transient
            del val_score
            gc.collect()

        if not val_rank_rows:
            if VERBOSE:
                print(
                    f"[{group_name}] No valid models for split {split_id} "
                    "(likely due to single-class or tiny data)."
                )
            # per-split cleanup
            del (
                train_df,
                test_df,
                tr_df,
                val_df,
                X_tr,
                y_tr,
                X_val,
                y_val,
                X_train_full,
                y_train_full,
                X_test,
                y_test,
                val_rank_rows,
                model_best_params,
            )
            gc.collect()
            continue

        val_rank_df = pd.DataFrame(val_rank_rows).sort_values(
            "val_auc", ascending=False
        )
        top_models = val_rank_df.head(min(TOP_K, len(val_rank_df)))[
            "model"
        ].tolist()

        if VERBOSE:
            print(f"\n  Top models by VAL AUC for group {group_name}:")
            print(
                val_rank_df.head(min(TOP_K, len(val_rank_df))).to_string(
                    index=False
                )
            )

        # --------------------------------------------------------
        # 2) For top-K models:
        #    - rebuild model with best_params
        #    - fit on inner-train to recompute val_score
        #    - threshold tuning
        #    - calibration on full train
        #    - evaluate on test
        #    Each candidate model is freed ASAP; only best for group is kept.
        # --------------------------------------------------------
        for model_name in top_models:
            best_params = model_best_params.get(model_name, {})
            base_model = models[model_name]

            # Rebuild pipeline with tuned hyperparams
            base_pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", clone(base_model)),
                ]
            )
            if best_params:
                base_pipe.set_params(**best_params)

            if VERBOSE:
                print(
                    f"\n  => threshold tuning [{group_name}]: {model_name}"
                )

            # Fit on inner-train & compute val_score for threshold tuning
            base_pipe.fit(X_tr, y_tr)
            val_score = get_scores(base_pipe, X_val)
            best_thr, _ = pick_threshold(
                y_val,
                val_score,
                agg="geomean",
                verbose=bool(VERBOSE),
                label=f"group={group_name} split={split_id} model={model_name}",
            )

            # Calibrate probabilities on full outer-train
            if VERBOSE:
                print(
                    f"  -> refit + calibrate on full outer-train "
                    f"[{group_name}]: {model_name} ...",
                    end="",
                )

            cv_cal = StratifiedKFold(
                n_splits=HPO_N_FOLDS,
                shuffle=True,
                random_state=SEED + split_id,
            )

            calibrated = CalibratedClassifierCV(
                estimator=clone(base_pipe),
                method="isotonic",  # or "sigmoid"
                cv=cv_cal,
            )
            calibrated.fit(X_train_full, y_train_full)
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

            row_res = {
                "feature_group": group_name,
                "model": model_name,
                "split_id": split_id,
                "val_auc": float(
                    val_rank_df.loc[
                        val_rank_df["model"] == model_name, "val_auc"
                    ].iloc[0]
                ),
                "threshold": float(best_thr),
                **met,
                "n_samples_test": int(len(y_test)),
                "pos_ratio_test": float(y_test.mean()),
                "pos_ratio_train": float(y_train_full.mean()),
                "calibrated": True,
            }
            group_results.append(row_res)

            # --- Stream this result to the global CSV (RAM-safe) ---
            row_df = pd.DataFrame([row_res])
            write_header = not global_header_written
            row_df.to_csv(
                GLOBAL_RESULTS_CSV,
                mode="w" if write_header else "a",
                header=write_header,
                index=False,
            )
            if write_header:
                global_header_written = True


            # Check if this is best model so far for this feature group
            score_tuple = (
                met["roc_auc"],
                met["f1"],
                met["balanced_accuracy"],
                met["accuracy"],
            )
            if (best_score_tuple is None) or (score_tuple > best_score_tuple):
                if best_pipe_for_group is not None:
                    del best_pipe_for_group
                    gc.collect()
                best_score_tuple = score_tuple
                best_pipe_for_group = pipe_final
                best_meta_for_group = row_res.copy()
            else:
                # not best → free this candidate model
                del pipe_final
                gc.collect()

            # free per-candidate stuff
            del base_pipe, val_score, test_score
            gc.collect()

        # --------------------------------------------------------
        # Per-split cleanup to limit RAM growth
        # --------------------------------------------------------
        del (
            train_df,
            test_df,
            tr_df,
            val_df,
            X_tr,
            y_tr,
            X_val,
            y_val,
            X_train_full,
            y_train_full,
            X_test,
            y_test,
            val_rank_rows,
            model_best_params,
            val_rank_df,
        )
        gc.collect()

    # --------------------------------------------------------
    # After all splits for this feature group: build outputs & save
    # --------------------------------------------------------
    if not group_results:
        print(
            f"\n[INFO] No results for feature group {group_name} "
            "(all splits likely skipped)."
        )
        if best_pipe_for_group is not None:
            del best_pipe_for_group
            gc.collect()
        continue

    results_best_df = pd.DataFrame(group_results)

    if VERBOSE:
        print("\nDone for feature group:", group_name)
        print("results_best_df shape:", results_best_df.shape)

    safe_group = str(group_name).replace(" ", "_").replace("+", "plus")

    # Save metrics for this feature group
    results_csv_path = os.path.join(OUT_DIR, f"results_{safe_group}.csv")
    results_pkl_path = os.path.join(OUT_DIR, f"results_{safe_group}.pkl")
    results_best_df.to_csv(results_csv_path, index=False)
    with open(results_pkl_path, "wb") as f:
        pickle.dump(results_best_df, f)

    print(
        f"Saved for group {group_name}:\n"
        f"- {results_csv_path}\n- {results_pkl_path}"
    )

    # ============================================================
    # Per-model summary across outer splits (by feature group)
    # ============================================================
    metrics_list = [
        "roc_auc",
        "f1",
        "balanced_accuracy",
        "precision",
        "recall",
        "accuracy",
    ]
    summary_rows = []

    for model_name, grp in results_best_df.groupby("model"):
        n = len(grp)
        row = {
            "feature_group": group_name,
            "model": model_name,
            "n_splits": n,
        }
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

            row[f"{m}_ci_low"] = (
                float(ci_low) if not np.isnan(ci_low) else np.nan
            )
            row[f"{m}_ci_high"] = (
                float(ci_high) if not np.isnan(ci_high) else np.nan
            )

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(OUT_DIR, f"summary_{safe_group}.csv")
    summary_df.to_csv(summary_path, index=False)

    if VERBOSE:
        print(
            f"\nPer-model summary for group {group_name} (mean ± std):"
        )
        print(
            summary_df[
                [
                    "feature_group",
                    "model",
                    "n_splits",
                    "roc_auc_mean",
                    "roc_auc_std",
                    "balanced_accuracy_mean",
                    "balanced_accuracy_std",
                ]
            ].to_string(index=False)
        )
        print(
            f"\nSaved per-model summary for group {group_name} to {summary_path}"
        )

    # ============================================================
    # Save only the SINGLE BEST model for this feature group
    # ============================================================
    if best_pipe_for_group is None or best_meta_for_group is None:
        print(
            f"\n[WARN] No best model recorded for feature group {group_name} "
            "(this should not normally happen)."
        )
    else:
        best_meta_for_group = best_meta_for_group.copy()
        print(
            f"\n>>> BEST for group {group_name} (model, split) on TEST after tuning:"
        )
        print(
            pd.Series(best_meta_for_group)[
                [
                    "model",
                    "split_id",
                    "threshold",
                    "roc_auc",
                    "f1",
                    "balanced_accuracy",
                    "precision",
                    "recall",
                    "accuracy",
                ]
            ]
        )

        safe_model_best = str(best_meta_for_group["model"]).replace(" ", "_")
        BEST_SPLIT = int(best_meta_for_group["split_id"])
        BEST_THR = float(best_meta_for_group["threshold"])

        best_model_path = os.path.join(
            OUT_DIR,
            f"best_{safe_group}_{safe_model_best}_split{BEST_SPLIT}_"
            f"auc{best_meta_for_group['roc_auc']:.3f}_thr{BEST_THR:.2f}.pkl",
        )
        best_meta_path = os.path.join(
            OUT_DIR,
            f"best_{safe_group}_{safe_model_best}_split{BEST_SPLIT}_meta.json",
        )

        with open(best_model_path, "wb") as f:
            pickle.dump(best_pipe_for_group, f)

        best_meta_for_group["feature_group"] = group_name
        with open(best_meta_path, "w") as f:
            json.dump(best_meta_for_group, f, indent=2)

        print(
            f"\nSaved BEST model for group {group_name} to:"
            f"\n- {best_model_path}\n- {best_meta_path}"
        )

    # Explicitly drop big objects for this group to free RAM
    del group_results, results_best_df, summary_df
    if best_pipe_for_group is not None:
        del best_pipe_for_group
    best_score_tuple = None
    best_meta_for_group = None

    gc.collect()
