import os
import pickle
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# CONSTANTS (ADJUST HERE)
# ============================================================

DATA_PATH = "mer_features_all_46.csv"   # input CSV
MODEL_PATH = "./outputs/best_Gradient_Boosting_split4_auc0.899_thr0.43.pkl"

GROUP_COL = "patient_folder"
DEPTH_COL = "depth_um"
HEMI_COL = "hemisphere"
ELECTRODE_COL = "electrode"
FILE_COL = "file_name"

TRUE_REGION_COL = "region_from_fname"  # or None if using TRUE_CLASS_COL
TRUE_CLASS_COL = "class"               # binary 0/1 if used
STN_REGION_NAME = "STN"
STN_CLASS_POS = 1

FEATURE_COLS = [
    "avg_diag_line_len","shannon_entropy","sample_entropy","katz_fd","epsilon",
    "RR","DET","L_rqa","ENT_rqa","lyapunov","hurst","dfa","higuchi",
    "perm_entropy","lzc","apen","tsallis_ent"
]

# If you already stored per-window scores in the CSV, put the column name here:
EXISTING_SCORE_COL = None  # e.g. "mlp_score"

# Alarm system settings
USE_SMOOTHING = False      # start with False; turn on if needed
SMOOTHING_WINDOW = 3       # if you enable smoothing
EXP_ALPHA = 0.4
USE_EXP_SMOOTH = True

THR_STN = 0.5              # probability threshold for inside STN (try ~0.43 to match training)
MIN_LEN_POS = 2            # min length (in samples) to accept a positive segment
MAX_GAP = 1                # fill gaps of <= this many zeros inside a positive region

# Plot options
INVERT_DEPTH_AXIS = True        # depth increases downward
MAX_PLOTS_PER_PATIENT = None    # or an int to limit plotting
OUT_DIR = "stn_timeseries_plots"
os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# MODEL & SCORE HELPERS
# ============================================================

def load_model(path: Optional[str]):
    if path is None:
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def get_scores_for_df(df: pd.DataFrame, model=None) -> np.ndarray:
    """
    Return P(STN) scores for each row.

    If EXISTING_SCORE_COL is set, use that column.
    Otherwise, call the sklearn pipeline on a DataFrame with the
    same feature names it was trained on (avoids feature-name warnings).
    """
    if EXISTING_SCORE_COL is not None and EXISTING_SCORE_COL in df.columns:
        return df[EXISTING_SCORE_COL].to_numpy(dtype=float)

    if model is None:
        raise ValueError(
            "No model loaded and EXISTING_SCORE_COL is None. "
            "Set MODEL_PATH or EXISTING_SCORE_COL."
        )

    # Keep as DataFrame so StandardScaler / pipeline sees feature names
    X = df[FEATURE_COLS].copy()

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        s = model.decision_function(X)
        s = (s - s.min()) / (s.max() - s.min() + 1e-12)
        scores = s
    else:
        scores = model.predict(X).astype(float)

    return np.asarray(scores, dtype=float)


def true_inside_mask(group_df: pd.DataFrame) -> np.ndarray:
    if TRUE_REGION_COL is not None and TRUE_REGION_COL in group_df.columns:
        return (group_df[TRUE_REGION_COL] == STN_REGION_NAME).to_numpy()
    elif TRUE_CLASS_COL is not None and TRUE_CLASS_COL in group_df.columns:
        return (group_df[TRUE_CLASS_COL].astype(int) == STN_CLASS_POS).to_numpy()
    else:
        raise ValueError("No ground-truth STN column found.")


# ============================================================
# SMOOTHING + RUN-LENGTH CLEANUP ALARM
# ============================================================

def smooth_scores(scores: np.ndarray) -> np.ndarray:
    """
    Optional causal smoothing, only if USE_SMOOTHING is True.
    """
    if not USE_SMOOTHING:
        return scores.copy()

    n = len(scores)
    if n == 0:
        return scores

    if USE_EXP_SMOOTH:
        sm = np.zeros_like(scores, dtype=float)
        sm[0] = scores[0]
        for i in range(1, n):
            sm[i] = EXP_ALPHA * scores[i] + (1.0 - EXP_ALPHA) * sm[i - 1]
        return sm

    # Causal moving average
    if SMOOTHING_WINDOW <= 1:
        return scores.copy()

    sm = np.empty_like(scores, dtype=float)
    for i in range(n):
        start = max(0, i - SMOOTHING_WINDOW + 1)
        sm[i] = scores[start : i + 1].mean()
    return sm


def clean_binary_mask(mask: np.ndarray, min_len_pos: int = MIN_LEN_POS, max_gap: int = MAX_GAP) -> np.ndarray:
    """
    Clean a binary mask (1=inside STN, 0=outside) by:
      - removing short positive segments (< min_len_pos)
      - filling small gaps (0s) of length <= max_gap that are surrounded by 1s
    """
    mask = np.asarray(mask, dtype=int).copy()
    n = len(mask)
    if n == 0:
        return mask

    # --- Remove short positive islands ---
    i = 0
    while i < n:
        if mask[i] == 1:
            j = i
            while j < n and mask[j] == 1:
                j += 1
            length = j - i
            if length < min_len_pos:
                mask[i:j] = 0
            i = j
        else:
            i += 1

    # --- Fill small gaps inside positive runs ---
    i = 0
    while i < n:
        if mask[i] == 0:
            j = i
            while j < n and mask[j] == 0:
                j += 1
            length = j - i

            left_is_one = (i - 1 >= 0 and mask[i - 1] == 1)
            right_is_one = (j < n and mask[j] == 1)

            if left_is_one and right_is_one and length <= max_gap:
                mask[i:j] = 1
            i = j
        else:
            i += 1

    return mask


def stn_state_from_probs(scores: np.ndarray, thr: float = THR_STN) -> np.ndarray:
    """
    Convert probabilities into inside/outside STN states without lag,
    using a simple threshold + run-length cleanup.
    """
    if scores.size == 0:
        return np.zeros_like(scores, dtype=int)

    smoothed = smooth_scores(scores)
    initial_mask = (smoothed >= thr).astype(int)
    cleaned_mask = clean_binary_mask(initial_mask, min_len_pos=MIN_LEN_POS, max_gap=MAX_GAP)
    return cleaned_mask  # 0/1


def bool_to_intervals(mask: np.ndarray, depths: np.ndarray):
    intervals = []
    n = len(mask)
    if n == 0:
        return intervals
    in_seg = False
    start_depth = None
    for i in range(n):
        if mask[i] and not in_seg:
            in_seg = True
            start_depth = depths[i]
        elif not mask[i] and in_seg:
            in_seg = False
            intervals.append((start_depth, depths[i]))
    if in_seg:
        intervals.append((start_depth, depths[-1]))
    return intervals


# ============================================================
# PLOTTING
# ============================================================

def plot_trajectory(
    depths_um: np.ndarray,
    scores: np.ndarray,
    smoothed: np.ndarray,
    true_mask: np.ndarray,
    pred_mask: np.ndarray,
    patient: str,
    hemi: str,
    elec: str,
    out_path: str,
):
    # convert to mm for nicer axis
    depths = depths_um / 1000.0

    fig, ax = plt.subplots(figsize=(10, 4))

    # probabilities
    ax.plot(depths, scores, linewidth=1.0, label="P(STN) raw")
    ax.plot(depths, smoothed, linewidth=2.0, linestyle="--", label="P(STN) smoothed")

    # shaded true STN region
    true_ints = bool_to_intervals(true_mask, depths)
    for idx, (s, e) in enumerate(true_ints):
        ax.axvspan(s, e, alpha=0.2, color="green", label="True STN" if idx == 0 else None)

    # shaded predicted STN region
    pred_ints = bool_to_intervals(pred_mask, depths)
    for idx, (s, e) in enumerate(pred_ints):
        ax.axvspan(s, e, alpha=0.2, color="red", label="Pred STN" if idx == 0 else None)

    ax.set_xlabel("Depth (mm)")
    ax.set_ylabel("P(inside STN)")
    ax.set_ylim(-0.05, 1.05)

    if INVERT_DEPTH_AXIS:
        ax.invert_xaxis()

    ax.set_title(f"Patient {patient} | hemi {hemi} | electrode {elec}")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ============================================================
# MAIN DRIVER
# ============================================================

def main():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=[GROUP_COL, DEPTH_COL, HEMI_COL, ELECTRODE_COL]).copy()

    model = load_model(MODEL_PATH)

    group_keys = [GROUP_COL, HEMI_COL, ELECTRODE_COL]
    n_plots_patient = {}

    for (patient, hemi, elec), g in df.groupby(group_keys):
        # optional limit per patient to avoid zillions of PNGs
        if MAX_PLOTS_PER_PATIENT is not None:
            cnt = n_plots_patient.get(patient, 0)
            if cnt >= MAX_PLOTS_PER_PATIENT:
                continue
            n_plots_patient[patient] = cnt + 1

        # sort by depth
        g = g.sort_values(DEPTH_COL, ascending=True).reset_index(drop=True)

        depths_um = g[DEPTH_COL].to_numpy(dtype=float)
        true_mask = true_inside_mask(g)

        scores = get_scores_for_df(g, model)
        states = stn_state_from_probs(scores, thr=THR_STN)  # 0=outside, 1=inside
        pred_inside_mask = (states == 1)
        smoothed = smooth_scores(scores)  # optional, only for plotting

        fname_stub = f"{patient}_hemi-{hemi}_elec-{elec}.png"
        out_path = os.path.join(OUT_DIR, fname_stub)

        plot_trajectory(
            depths_um=depths_um,
            scores=scores,
            smoothed=smoothed,
            true_mask=true_mask,
            pred_mask=pred_inside_mask,
            patient=patient,
            hemi=hemi,
            elec=elec,
            out_path=out_path,
        )

        print(f"Saved plot: {out_path}")


if __name__ == "__main__":
    main()
