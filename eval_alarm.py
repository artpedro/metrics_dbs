import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

# ============================================================
# SETTINGS
# ============================================================

OUT_DIR = "outputs"
RESULTS_CSV = os.path.join(OUT_DIR, "results_best_df.csv")

# Metrics we will use in Wilcoxon tests
METRIC_F1 = "f1"
METRIC_AUC = "roc_auc"

# Metrics to plot: {label: column_name_in_results}
METRIC_MAP = {
    "ROC AUC": "roc_auc",
    "Recall": "recall",
    "F1": "f1",
    "BalAcc": "balanced_accuracy",
}

# Models to show in plots (will be filtered to those actually present)
SELECTED_MODELS = [
    "Random Forest",
    "XGBoost",
    "Logistic Regression",
    "Decision Tree",
    "AdaBoost",
    "Extra Trees",
    "Gradient Boosting",
]

# Sequences of feature groups to visualize (optional, for plots)
FEATURE_SEQUENCES = [
    ["RQA", "Entropy+RQA", "Entropy+Dynamical"],
    ["RQA", "Dynamical+RQA", "Entropy+Dynamical"],
    ["Dynamical", "Entropy+Dynamical", "Entropy+RQA"],
    ["Dynamical", "Dynamical+RQA", "Entropy+Dynamical"],
    ["Entropy", "Entropy+RQA", "Entropy+Dynamical"],
    ["Entropy", "Entropy+Dynamical", "Dynamical+RQA"],
]


# ============================================================
# BASIC I/O
# ============================================================

if not os.path.exists(RESULTS_CSV):
    raise FileNotFoundError(f"results_best_df.csv not found at {RESULTS_CSV}")

results_df = pd.read_csv(RESULTS_CSV)

required_cols = {"feature_group", "model", "split_id", METRIC_F1, METRIC_AUC}
missing = required_cols - set(results_df.columns)
if missing:
    raise ValueError(f"results_best_df.csv is missing required columns: {missing}")

print("Loaded results_best_df.csv:", results_df.shape)
print("Feature groups:", sorted(results_df["feature_group"].unique()))
print("Models:", sorted(results_df["model"].unique()))
print("Splits:", sorted(results_df["split_id"].unique()))


# ============================================================
# HOLM–BONFERRONI CORRECTION
# ============================================================

def holm_bonferroni(p_values):
    """
    Holm–Bonferroni step-down correction for multiple comparisons.

    Parameters
    ----------
    p_values : array-like
        Raw p-values.

    Returns
    -------
    adj_p : np.ndarray
        Adjusted p-values, same order as input.
    """
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    if m == 0:
        return p_values

    order = np.argsort(p_values)  # ascending
    p_sorted = p_values[order]

    # raw_adj[i] = (m - i) * p_sorted[i]
    raw_adj = (m - np.arange(m)) * p_sorted
    # enforce monotonicity
    adj_sorted = np.minimum.accumulate(raw_adj[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)

    adj_p = np.empty_like(adj_sorted)
    adj_p[order] = adj_sorted
    return adj_p


# ============================================================
# STAGE (A): FEATURE-GROUP COMPARISON ACROSS CLASSIFIERS
# ============================================================

def stage_a_feature_group_comparison(df):
    """
    Stage (a) per your description:

    1) Aggregate all models’ per-fold F1 and ROC-AUC values by feature-group.
       - For each (feature_group, split_id), we compute the MEAN across models.
    2) The feature group with the highest MEAN across these metrics (F1 + AUC)
       is the provisional best representation.
    3) Run paired Wilcoxon tests (fold-wise) comparing this reference group
       against each other group, separately for F1 and ROC-AUC.
    4) Apply Holm–Bonferroni correction for each metric (family-wise per stage).
    """

    # --- 1. Fold-wise mean across models for each feature_group ---
    group_fold = (
        df
        .groupby(["feature_group", "split_id"], as_index=False)
        .agg(
            f1_mean=(METRIC_F1, "mean"),
            auc_mean=(METRIC_AUC, "mean"),
        )
    )

    # --- 2. Compute overall mean (across folds) for each feature_group ---
    group_perf = (
        group_fold
        .groupby("feature_group", as_index=False)
        .agg(
            f1_mean=("f1_mean", "mean"),
            auc_mean=("auc_mean", "mean"),
        )
    )
    # Combined score for ranking feature groups (simple average of F1 & AUC)
    group_perf["combined_score"] = (group_perf["f1_mean"] + group_perf["auc_mean"]) / 2.0
    group_perf = group_perf.sort_values("combined_score", ascending=False).reset_index(drop=True)

    ref_group = group_perf.iloc[0]["feature_group"]

    print("\n=== Stage (a): Feature-group comparison ===")
    print("\nPer-feature-group aggregated performance (mean across folds & models):")
    print(group_perf.to_string(index=False))
    print(f"\nProvisional BEST feature representation (reference group): {ref_group}")

    # --- 3. Paired Wilcoxon tests: reference vs each other group ---
    rows_f1 = []
    rows_auc = []

    for other_group in group_perf["feature_group"]:
        if other_group == ref_group:
            continue

        # FOLD-WISE pairing: intersection of splits where both groups are present
        ref = group_fold[group_fold["feature_group"] == ref_group][["split_id", "f1_mean", "auc_mean"]]
        ref = ref.rename(columns={"f1_mean": "ref_f1", "auc_mean": "ref_auc"})

        cand = group_fold[group_fold["feature_group"] == other_group][["split_id", "f1_mean", "auc_mean"]]
        cand = cand.rename(columns={"f1_mean": "cand_f1", "auc_mean": "cand_auc"})

        merged = ref.merge(cand, on="split_id", how="inner").dropna()

        if len(merged) < 2:
            print(f"[Stage (a)] Skipping {ref_group} vs {other_group} (not enough paired folds).")
            continue

        # F1
        stat_f1, p_f1 = wilcoxon(
            merged["ref_f1"],
            merged["cand_f1"],
            alternative="two-sided",
            zero_method="wilcox",
        )
        diff_f1 = float((merged["ref_f1"] - merged["cand_f1"]).mean())

        rows_f1.append({
            "metric": METRIC_F1,
            "ref_group": ref_group,
            "other_group": other_group,
            "n_pairs": int(len(merged)),
            "W": float(stat_f1),
            "p_raw": float(p_f1),
            "mean_diff_ref_minus_other": diff_f1,
        })

        # AUC
        stat_auc, p_auc = wilcoxon(
            merged["ref_auc"],
            merged["cand_auc"],
            alternative="two-sided",
            zero_method="wilcox",
        )
        diff_auc = float((merged["ref_auc"] - merged["cand_auc"]).mean())

        rows_auc.append({
            "metric": METRIC_AUC,
            "ref_group": ref_group,
            "other_group": other_group,
            "n_pairs": int(len(merged)),
            "W": float(stat_auc),
            "p_raw": float(p_auc),
            "mean_diff_ref_minus_other": diff_auc,
        })

    df_f1 = pd.DataFrame(rows_f1)
    df_auc = pd.DataFrame(rows_auc)

    # --- 4. Holm–Bonferroni correction for each metric ---
    for df_metric in (df_f1, df_auc):
        if df_metric.empty:
            continue
        adj = holm_bonferroni(df_metric["p_raw"].values)
        df_metric["p_corr"] = adj
        df_metric["significant"] = df_metric["p_corr"] < 0.05

    stage_a_df = pd.concat([df_f1, df_auc], ignore_index=True)
    stage_a_path = os.path.join(OUT_DIR, "stage_a_feature_group_wilcoxon.csv")
    stage_a_df.to_csv(stage_a_path, index=False)

    print("\nStage (a) Wilcoxon results (with Holm–Bonferroni correction):")
    if not stage_a_df.empty:
        print(stage_a_df.to_string(index=False))
    else:
        print("No valid paired comparisons (too few folds).")

    print(f"\nSaved Stage (a) results to: {stage_a_path}")

    return ref_group, group_perf, stage_a_df


# ============================================================
# STAGE (B): CLASSIFIER COMPARISON WITHIN BEST FEATURE GROUP
# ============================================================

def stage_b_classifier_comparison(df, best_feature_group):
    """
    Stage (b) per your description:

    1) Fix the selected feature-group representation (best_feature_group).
    2) Extract per-fold F1 and ROC-AUC for each classifier.
    3) Select the classifier with highest average performance (F1 + AUC).
    4) Paired Wilcoxon tests (fold-wise) comparing this reference classifier
       vs each other classifier, with Holm–Bonferroni correction (per metric).
    """

    df_g = df[df["feature_group"] == best_feature_group].copy()

    # Per model & fold, average metrics (if multiple runs per fold exist)
    model_fold = (
        df_g
        .groupby(["model", "split_id"], as_index=False)
        .agg(
            f1=(METRIC_F1, "mean"),
            auc=(METRIC_AUC, "mean"),
        )
    )

    # Overall mean per model
    model_perf = (
        model_fold
        .groupby("model", as_index=False)
        .agg(
            f1_mean=("f1", "mean"),
            auc_mean=("auc", "mean"),
        )
    )
    model_perf["combined_score"] = (model_perf["f1_mean"] + model_perf["auc_mean"]) / 2.0
    model_perf = model_perf.sort_values("combined_score", ascending=False).reset_index(drop=True)

    if model_perf.empty:
        print(f"\n[Stage (b)] No models found for feature group: {best_feature_group}")
        return None, None, None

    ref_model = model_perf.iloc[0]["model"]

    print("\n=== Stage (b): Classifier comparison within best feature group ===")
    print(f"Feature group fixed to: {best_feature_group}\n")
    print("Per-model aggregated performance (mean across folds):")
    print(model_perf.to_string(index=False))
    print(f"\nProvisional BEST classifier (reference model): {ref_model}")

    rows_f1 = []
    rows_auc = []

    for other_model in model_perf["model"]:
        if other_model == ref_model:
            continue

        ref = model_fold[model_fold["model"] == ref_model][["split_id", "f1", "auc"]]
        ref = ref.rename(columns={"f1": "ref_f1", "auc": "ref_auc"})

        cand = model_fold[model_fold["model"] == other_model][["split_id", "f1", "auc"]]
        cand = cand.rename(columns={"f1": "cand_f1", "auc": "cand_auc"})

        merged = ref.merge(cand, on="split_id", how="inner").dropna()

        if len(merged) < 2:
            print(f"[Stage (b)] Skipping {ref_model} vs {other_model} (not enough paired folds).")
            continue

        # F1
        stat_f1, p_f1 = wilcoxon(
            merged["ref_f1"],
            merged["cand_f1"],
            alternative="two-sided",
            zero_method="wilcox",
        )
        diff_f1 = float((merged["ref_f1"] - merged["cand_f1"]).mean())

        rows_f1.append({
            "metric": METRIC_F1,
            "feature_group": best_feature_group,
            "ref_model": ref_model,
            "other_model": other_model,
            "n_pairs": int(len(merged)),
            "W": float(stat_f1),
            "p_raw": float(p_f1),
            "mean_diff_ref_minus_other": diff_f1,
        })

        # AUC
        stat_auc, p_auc = wilcoxon(
            merged["ref_auc"],
            merged["cand_auc"],
            alternative="two-sided",
            zero_method="wilcox",
        )
        diff_auc = float((merged["ref_auc"] - merged["cand_auc"]).mean())

        rows_auc.append({
            "metric": METRIC_AUC,
            "feature_group": best_feature_group,
            "ref_model": ref_model,
            "other_model": other_model,
            "n_pairs": int(len(merged)),
            "W": float(stat_auc),
            "p_raw": float(p_auc),
            "mean_diff_ref_minus_other": diff_auc,
        })

    df_f1 = pd.DataFrame(rows_f1)
    df_auc = pd.DataFrame(rows_auc)

    for df_metric in (df_f1, df_auc):
        if df_metric.empty:
            continue
        adj = holm_bonferroni(df_metric["p_raw"].values)
        df_metric["p_corr"] = adj
        df_metric["significant"] = df_metric["p_corr"] < 0.05

    stage_b_df = pd.concat([df_f1, df_auc], ignore_index=True)

    stage_b_path = os.path.join(OUT_DIR, "stage_b_classifier_wilcoxon.csv")
    stage_b_df.to_csv(stage_b_path, index=False)

    print("\nStage (b) Wilcoxon results (with Holm–Bonferroni correction):")
    if not stage_b_df.empty:
        print(stage_b_df.to_string(index=False))
    else:
        print("No valid paired comparisons (too few folds).")

    print(f"\nSaved Stage (b) results to: {stage_b_path}")

    return ref_model, model_perf, stage_b_df


# ============================================================
# OPTIONAL: PLOTTING (same idea as before, with zoomed x-axis)
# ============================================================

def safe_models_for_group(df_group, selected_models):
    """Return the intersection of selected_models with models actually present."""
    available = df_group["model"].unique()
    return [m for m in selected_models if m in available]


def plot_feature_sequences(df, metric_map, feature_sequences, selected_models, out_dir):
    """
    Create boxplot panels like your example, but:
      - using feature_group instead of 'experiment'
      - metrics from METRIC_MAP

    X-axis is automatically zoomed around the encountered values for each
    (metric, sequence) to improve readability.
    """
    all_groups = set(df["feature_group"].unique())

    for metric_label, metric_col in metric_map.items():
        if metric_col not in df.columns:
            print(f"[PLOT] Skipping metric '{metric_label}' (column '{metric_col}' not found).")
            continue

        for seq in feature_sequences:
            seq_existing = [g for g in seq if g in all_groups]
            if len(seq_existing) < 2:
                print(f"[PLOT] Skipping sequence {seq} for metric {metric_label} (not enough groups present).")
                continue

            # Compute global x-limits for this metric+sequence
            seq_df = df[df["feature_group"].isin(seq_existing)]
            vals = seq_df[metric_col].dropna().values

            if len(vals) > 0:
                vmin, vmax = float(vals.min()), float(vals.max())
                span = vmax - vmin
                if span < 1e-3:
                    span = 1e-3
                margin = 0.1 * span
                left = max(0.0, vmin - margin)
                right = min(1.0, vmax + margin)
                if right <= left:
                    left = max(0.0, vmin - 0.05)
                    right = min(1.0, vmax + 0.05)
            else:
                left, right = 0.0, 1.0

            nrows = len(seq_existing)
            fig, axes = plt.subplots(
                nrows=nrows,
                ncols=1,
                figsize=(7, 2.5 * nrows + 1),
                sharex=True,
            )
            if nrows == 1:
                axes = [axes]

            for ax, group_name in zip(axes, seq_existing):
                grp_df = df[df["feature_group"] == group_name].copy()
                models = safe_models_for_group(grp_df, selected_models)
                if not models:
                    ax.set_title(f"{group_name} (no selected models present)")
                    ax.set_xlim(left, right)
                    continue

                data = [
                    grp_df.loc[grp_df["model"] == m, metric_col].dropna().values
                    for m in models
                ]

                bp = ax.boxplot(
                    data,
                    vert=False,
                    patch_artist=True,
                    labels=models,
                )

                means = np.array(
                    [d.mean() if len(d) else np.nan for d in data]
                )
                best_idx = None if np.all(np.isnan(means)) else int(np.nanargmax(means))

                for i, box in enumerate(bp["boxes"]):
                    if best_idx is not None and i == best_idx:
                        box.set_facecolor("purple")
                        box.set_edgecolor("k")
                        box.set_linewidth(1.5)
                    else:
                        box.set_facecolor("lightgray")
                        box.set_edgecolor("gray")

                ax.set_ylabel(group_name)
                ax.set_yticks(range(1, len(models) + 1))
                ax.set_yticklabels(models)
                ax.set_xlim(left, right)

            axes[-1].set_xlabel(metric_label)
            seq_title = " → ".join(seq_existing)
            fig.suptitle(f"{metric_label} — {seq_title}", y=1.02)
            plt.tight_layout()

            fname = f"{metric_label.lower().replace(' ', '_')}_{'_'.join(g.replace(' ', '_').replace('+', 'plus') for g in seq_existing)}.svg"
            out_path = os.path.join(out_dir, fname)
            plt.savefig(out_path, dpi=300, bbox_inches="tight")
            print(f"[PLOT] Saved: {out_path}")
            plt.close(fig)


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    # Stage (a): feature-group comparison across classifiers
    best_group, group_perf_df, stage_a_df = stage_a_feature_group_comparison(results_df)

    # Stage (b): classifier comparison within best feature group
    best_model, model_perf_df, stage_b_df = stage_b_classifier_comparison(
        results_df, best_group
    )

    print("\n=== SUMMARY ===")
    print(f"Selected BEST feature-group representation: {best_group}")
    if best_model is not None:
        print(f"Selected BEST classifier (within {best_group}): {best_model}")
    else:
        print("No best classifier determined (Stage (b) had insufficient data).")

    # Optional: plots of distributions across sequences / metrics
    plot_feature_sequences(
        df=results_df,
        metric_map=METRIC_MAP,
        feature_sequences=FEATURE_SEQUENCES,
        selected_models=SELECTED_MODELS,
        out_dir=OUT_DIR,
    )

    print("\nAnalysis complete.")
