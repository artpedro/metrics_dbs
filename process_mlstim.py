"""
Preprocess new DBS dataset (CSV + NPZ) using the SAME pipeline as before:
  1) edge_trim_if_needed
  2) butter_bandpass (300–5000 Hz)
  3) remove_artifacts_envelope (Hilbert envelope)
  4) zscore

Assumptions about the NEW dataset structure:
  dataset_root/
    P01/
      P01_RIGHT.csv
      P01_RIGHT.npz
    P02/
      P02_LEFT.csv
      P02_LEFT.npz
      ...

CSV format (semicolon separated):
  patient;side;electrode;depth;length;class
Where:
  - electrode identifies the recording channel/track (e.g., "Electrode1")
  - length is the number of samples for that depth segment in the NPZ stream
  - rows are concatenated sequentially in the NPZ signal (per electrode)

NPZ format is not strictly specified, so this script tries to load:
  - a key that matches the electrode name (case-insensitive) OR
  - if only one array exists, uses that as the signal.

Outputs:
  out_root/
    Pxx/
      LEFT|RIGHT/
        Electrode1/
          inside/   (class==1)
          outside/  (class==0)
            seg_<idx>_depth_<depth>_processed.npy
            seg_<idx>_raw_vs_processed.png   (for a sampled subset)
            seg_<idx>_psd_raw_vs_processed.png (for a sampled subset)
            seg_<idx>_proc_summary.txt
          segments_summary.csv

You said: "assume the given functions are defined" — so we call them directly here.
"""

from __future__ import annotations
import argparse
import warnings
import re
from pathlib import Path
from typing import Optional, Tuple, Dict
from dataclasses import dataclass


import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch, hilbert
from scipy.interpolate import PchipInterpolator
from collections import defaultdict


# =========================================================
# USER CONFIGURATION (EDIT HERE)
# =========================================================

IN_ROOT = Path(r"C:\Users\artur\lneoc\dbs\14894226\dataset")
OUT_ROOT = Path(r"C:\Users\artur\lneoc\dbs\14894226\processed")

# Patients to include (None = all)
PATIENTS_FILTER = None            # e.g. {"P01", "P02"}

# Sides to include (None = all)
SIDES_FILTER = None               # e.g. {"LEFT", "RIGHT"}

# Sampling frequency (Hz)
FS_DEFAULT = 20000.0

# Random seed (used only for plot subsampling)
RANDOM_SEED = 42

# Max number of segments per class (inside/outside) to plot
MAX_PLOTS_PER_CLASS = 2

# Disable edge trimming?
DISABLE_EDGE_TRIM = False


# ---------------------------------------------------------
# Step 1 – Automatic edge trimming
# ---------------------------------------------------------

def edge_trim_if_needed(y: np.ndarray,
                        fs: float,
                        edge_ms: float = 300.0,
                        center_frac: float = 0.6,
                        k_thr_high: float = 6.0,
                        k_thr_low: float = 2.5,
                        dwell_ms: float = 80.0,
                        min_keep_sec: float = 0.5,
                        flat_win_ms: float = 20.0,
                        k_flat_rel: float = 0.08,
                        abs_flat_eps: float = 1e-6) -> Tuple[np.ndarray, slice]:
    """
    Trims BEGINNING and/or END of the signal when edges are anomalous
    compared to the central portion of the signal.

    Edge anomalies detected:
      • HIGH amplitude: edge envelope >> center envelope (e.g. artifacts)
      • LOW amplitude: edge envelope << center envelope (e.g. silence/padding)
      • PLATEAU: sustained very low derivative / variation
        (e.g. stationary or disconnected electrode)

    Criteria are based on robust statistics computed from the signal center
    and verified using a dwell-time condition (sustained normality).

    If no anomaly is detected or trimming would leave too little data
    (< min_keep_sec), the full signal is preserved.

    Returns:
        trimmed_signal, slice(start, end)
    """
    x = y.astype(float).squeeze()
    n = x.size
    if n == 0:
        return x, slice(0, 0)

    # Envelope (Hilbert) and absolute derivative
    env = np.abs(hilbert(x))
    d = np.abs(np.diff(x, prepend=x[:1]))

    # Edge window and central window
    w_edge = max(1, int(round((edge_ms / 1000.0) * fs)))
    c0 = int((1.0 - center_frac) / 2.0 * n)
    c1 = int((1.0 + center_frac) / 2.0 * n)
    c0 = max(0, min(c0, n))
    c1 = max(0, min(c1, n))

    center_env = env[c0:c1] if c1 > c0 else env
    center_d = d[c0:c1] if c1 > c0 else d

    # Robust statistics from center (envelope)
    med_c = float(np.median(center_env))
    mad_c = float(np.median(np.abs(center_env - med_c))) + 1e-12
    thr_high = med_c + k_thr_high * mad_c
    thr_low = max(0.0, med_c - k_thr_low * mad_c)

    # Robust statistics from center (derivative) for plateau detection
    med_d = float(np.median(center_d))
    mad_d = float(np.median(np.abs(center_d - med_d))) + 1e-12
    thr_flat_rel = max(abs_flat_eps, med_d * k_flat_rel)

    dwell = max(1, int(round((dwell_ms / 1000.0) * fs)))

    # Define "normal" samples
    normal_env = (env >= thr_low) & (env <= thr_high)
    normal_d = (d >= thr_flat_rel)
    normal = normal_env & normal_d

    def find_from_left(arr: np.ndarray) -> Optional[int]:
        for i in range(0, n - dwell):
            if np.all(arr[i:i + dwell]):
                return i
        return None

    def find_from_right(arr: np.ndarray) -> Optional[int]:
        for i in range(n - 1, dwell - 1, -1):
            if np.all(arr[i - dwell + 1:i + 1]):
                return i + 1
        return None

    start = 0
    end = n

    # Beginning edge
    if w_edge < n:
        e0_env_med = float(np.median(env[:w_edge]))
        if (e0_env_med > thr_high) or (e0_env_med < thr_low):
            idx = find_from_left(normal)
            if idx is not None:
                start = idx

    # Ending edge
    if w_edge < n:
        e1_env_med = float(np.median(env[-w_edge:]))
        if (e1_env_med > thr_high) or (e1_env_med < thr_low):
            idx = find_from_right(normal)
            if idx is not None:
                end = idx

    # Final consistency checks
    if end - start <= 0:
        return x, slice(0, n)
    if (start == 0) and (end == n):
        return x, slice(0, n)
    if end - start < int(min_keep_sec * fs):
        return x, slice(0, n)

    return x[start:end].astype(float), slice(start, end)


# ---------------------------------------------------------
# Step 2 – Butterworth bandpass filter (300–5000 Hz)
# ---------------------------------------------------------

def butter_bandpass(y: np.ndarray,
                    fs: float,
                    low: float = 300.0,
                    high: float = 5000.0,
                    order: int = 4) -> np.ndarray:
    """
    Zero-phase Butterworth bandpass filter.
    Frequency bounds are automatically capped to avoid instability.
    """
    nyq = 0.5 * fs
    high_cap = min(high, 0.45 * fs)
    low_cap = max(1.0, min(low, max(high_cap - 100.0, high_cap / 2.0)))

    wl = max(1e-3, low_cap / nyq)
    wh = min(0.999, high_cap / nyq)
    if not (wh > wl):
        raise ValueError(f"Invalid bandpass: wl={wl}, wh={wh}, fs={fs}")

    b, a = butter(order, [wl, wh], btype="band")
    return filtfilt(b, a, y, method="gust")


# ---------------------------------------------------------
# Step 3 – Artifact removal using Hilbert envelope
# ---------------------------------------------------------

try:
    from numpy.polynomial.polyutils import RankWarning as _RankWarning
except Exception:
    try:
        from numpy import RankWarning as _RankWarning
    except Exception:
        _RankWarning = Warning


def remove_artifacts_envelope(signal: np.ndarray,
                              hist_bins: int = 500,
                              fit_range: Tuple[float, float] = (0.5, 1.5),
                              thr_multiplier: float = 8.0,
                              artifact_method: str = "pchip"):
    """
    Removes transient artifacts using a robust envelope-based threshold.

    Procedure:
      1) Compute analytic signal via Hilbert transform
      2) Estimate noise scale from histogram peak fitting
      3) Threshold envelope at thr_multiplier * noise_sigma
      4) Replace artifact samples via interpolation or zeroing

    Returns:
        cleaned_signal,
        noise_sigma,
        artifact_mask,
        percentage_artifact
    """
    analytic = hilbert(signal)
    envelope = np.abs(analytic)

    counts, bins = np.histogram(envelope, bins=hist_bins)
    centers = (bins[:-1] + bins[1:]) / 2.0
    peak_center = centers[np.argmax(counts)]

    lo, hi = fit_range
    mask_fit = (centers >= lo * peak_center) & (centers <= hi * peak_center)
    x_fit, y_fit = centers[mask_fit], counts[mask_fit]

    if len(x_fit) >= 3:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", _RankWarning)
            a0, b0, _ = np.polyfit(x_fit, y_fit, 2)
        noise_sigma = (-b0 / (2 * a0)) if abs(a0) > 1e-8 else np.median(envelope)
    else:
        noise_sigma = np.median(envelope)

    threshold = thr_multiplier * noise_sigma
    artifact_mask = envelope > threshold
    pct_artifact = artifact_mask.mean() * 100.0

    cleaned = signal.copy()
    idx = np.arange(len(signal))

    if artifact_method == "zero":
        cleaned[artifact_mask] = 0.0
    elif artifact_method == "pchip":
        good = ~artifact_mask
        if np.count_nonzero(good) >= 2:
            pchip = PchipInterpolator(idx[good], cleaned[good])
            cleaned = pchip(idx)
        else:
            cleaned[artifact_mask] = 0.0
    else:
        raise ValueError("artifact_method must be 'zero' or 'pchip'")

    return cleaned.astype(float), float(noise_sigma), artifact_mask, float(pct_artifact)


# ---------------------------------------------------------
# Step 4 – Z-score normalization
# ---------------------------------------------------------

def zscore(y: np.ndarray) -> np.ndarray:
    """
    Standard score normalization.
    """
    return (y - np.mean(y)) / (np.std(y) + 1e-12)


# ---------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------

def plot_time_raw_vs_processed(y_raw: np.ndarray,
                               y_proc: np.ndarray,
                               fs: float,
                               title: str,
                               out_png: Path):
    """
    Time-domain comparison: raw (after edge trimming) vs processed signal.
    """
    y_raw = np.nan_to_num(y_raw, nan=0.0, posinf=0.0, neginf=0.0)
    y_proc = np.nan_to_num(y_proc, nan=0.0, posinf=0.0, neginf=0.0)

    t_raw = np.arange(y_raw.size) / fs
    t_prc = np.arange(y_proc.size) / fs

    plt.figure(figsize=(12, 4), dpi=140)
    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(t_raw, y_raw, lw=0.7)
    ax1.set_title("Raw (after edge trimming)")
    ax1.set_ylabel("a.u.")

    ax2 = plt.subplot(2, 1, 2, sharex=ax1)
    ax2.plot(t_prc, y_proc, lw=0.7)
    ax2.set_title("Processed (bandpass + envelope-clean + z-score)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("z-score")

    plt.suptitle(title)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close()


def plot_psd_raw_vs_processed(y_raw: np.ndarray,
                              y_proc: np.ndarray,
                              fs: float,
                              out_png: Path):
    """
    Welch PSD comparison between raw and processed signals.
    """
    y_raw = np.nan_to_num(y_raw, nan=0.0, posinf=0.0, neginf=0.0)
    y_proc = np.nan_to_num(y_proc, nan=0.0, posinf=0.0, neginf=0.0)

    nper_raw = min(len(y_raw), 4096)
    f_raw, P_raw = welch(y_raw, fs=fs, nperseg=nper_raw)

    nper_prc = min(len(y_proc), 4096)
    f_prc, P_prc = welch(y_proc, fs=fs, nperseg=nper_prc)

    plt.figure(figsize=(10, 4), dpi=140)
    plt.semilogy(f_raw, P_raw + 1e-20, label="Raw")
    plt.semilogy(f_prc, P_prc + 1e-20, label="Processed")
    plt.xlim(0, min(6000, 0.49 * fs))
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD (Welch)")
    plt.title("PSD: Raw vs Processed")
    plt.legend()
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close()


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def read_segments_csv(csv_path: Path) -> pd.DataFrame:
    """
    Reads metadata CSV (semicolon-separated) and keeps only class 0/1.
    Expected columns:
      patient;side;electrode;depth;length;class
    """
    df = pd.read_csv(csv_path, sep=";")
    df.columns = [c.strip().lower() for c in df.columns]

    required = {"patient", "side", "electrode", "depth", "length", "class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV {csv_path} missing columns: {sorted(missing)}")

    df["patient"] = df["patient"].astype(str).str.strip()
    df["side"] = df["side"].astype(str).str.strip().str.upper()
    df["electrode"] = df["electrode"].astype(str).str.strip()
    df["depth"] = pd.to_numeric(df["depth"], errors="coerce")
    df["length"] = pd.to_numeric(df["length"], errors="coerce")
    df["class"] = pd.to_numeric(df["class"], errors="coerce")

    df = df.dropna(subset=["depth", "length", "class"]).copy()
    df["length"] = df["length"].astype(int)
    df["class"] = df["class"].astype(int)

    # Only 0/1 classes are considered
    df = df[df["class"].isin([0, 1])].reset_index(drop=True)
    return df


def load_npz_matrix(npz_path: Path) -> np.ndarray:
    """
    Loads the raw MER matrix from NPZ.
    Expected schema:
      - Key 'data'
      - Shape: (n_segments, n_samples_max)
    """
    with np.load(npz_path, allow_pickle=False) as z:
        if "data" not in z.files:
            raise KeyError(f"'data' key not found in {npz_path}. Keys: {z.files}")
        raw = np.asarray(z["data"])
    return raw.astype(float, copy=False)


def extract_segment(raw_data: np.ndarray, i: int, length: int) -> np.ndarray:
    """
    Extract a 1D segment from row i of the padded matrix:
      raw_data[i, :length]
    """
    if i < 0 or i >= raw_data.shape[0]:
        raise IndexError(f"Row index {i} out of bounds for raw_data shape {raw_data.shape}")
    if length <= 0:
        return np.asarray([], dtype=float)

    L = min(int(length), raw_data.shape[1])
    seg = raw_data[i, :L]
    seg = np.asarray(seg, dtype=float).squeeze()
    if seg.ndim != 1:
        seg = seg.reshape(-1)
    return seg


def preprocess_segment(y: np.ndarray) -> Tuple[np.ndarray, slice, float, float]:
    """
    Applies the 4-step pipeline:
      1) edge trimming (optional)
      2) bandpass 300–5000 Hz
      3) envelope-based artifact removal
      4) z-score
    Returns:
      y_proc, trim_slice, pct_artifact, noise_sigma
    """
    y = np.asarray(y, dtype=float).squeeze()
    if y.ndim != 1:
        y = y.reshape(-1)

    if not DISABLE_EDGE_TRIM:
        y_trim, sl = edge_trim_if_needed(y, FS_DEFAULT)
    else:
        y_trim, sl = y, slice(0, len(y))

    try:
        y_bp = butter_bandpass(y_trim, FS_DEFAULT, low=300.0, high=5000.0, order=4)
    except Exception as e:
        warnings.warn(f"[WARN] bandpass failed; using trimmed raw. Reason: {e}")
        y_bp = y_trim

    y_clean, noise_sigma, artifact_mask, pct_art = remove_artifacts_envelope(
        y_bp,
        hist_bins=500,
        fit_range=(0.5, 1.5),
        thr_multiplier=8.0,
        artifact_method="pchip",
    )

    y_proc = zscore(y_clean)
    y_proc = np.nan_to_num(y_proc, nan=0.0, posinf=0.0, neginf=0.0)

    return y_proc.astype(float), sl, float(pct_art), float(noise_sigma)


def main() -> None:
    rng = np.random.RandomState(RANDOM_SEED)
    ensure_dir(OUT_ROOT)

    patient_dirs = sorted([p for p in IN_ROOT.iterdir() if p.is_dir()])
    if not patient_dirs:
        raise RuntimeError(f"No patient directories found in {IN_ROOT}")

    for pdir in patient_dirs:
        patient = pdir.name.strip()
        if PATIENTS_FILTER and patient not in PATIENTS_FILTER:
            continue

        # Expect files like: P05_RIGHT.csv, P05_RIGHT.npz
        csv_files = sorted(pdir.glob(f"{patient}_*.csv"))
        if not csv_files:
            warnings.warn(f"[WARN] No CSV found in {pdir}")
            continue

        for csv_path in csv_files:
            side = csv_path.stem.split("_")[-1].upper()
            if SIDES_FILTER and side not in SIDES_FILTER:
                continue

            npz_path = pdir / f"{patient}_{side}.npz"
            if not npz_path.exists():
                warnings.warn(f"[WARN] Missing NPZ: {npz_path}")
                continue

            meta = read_segments_csv(csv_path)
            if meta.empty:
                warnings.warn(f"[WARN] Empty meta after filtering: {csv_path}")
                continue

            raw_data = load_npz_matrix(npz_path)

            # Ensure row alignment (raw_data rows correspond to meta rows)
            nrows = min(raw_data.shape[0], len(meta))
            if raw_data.shape[0] != len(meta):
                warnings.warn(
                    f"[WARN] Row mismatch for {patient} {side}: "
                    f"raw_data rows={raw_data.shape[0]} vs meta rows={len(meta)}. "
                    f"Processing first {nrows} rows."
                )
            meta = meta.iloc[:nrows].reset_index(drop=True)

            # Process per electrode (even if currently only Electrode1 exists)
            for electrode, dfe in meta.groupby("electrode", sort=False):
                out_base = OUT_ROOT / patient / side / electrode
                inside_dir = out_base / "inside"
                outside_dir = out_base / "outside"
                ensure_dir(inside_dir)
                ensure_dir(outside_dir)

                # Choose plot indices (up to MAX_PLOTS_PER_CLASS per class)
                plot_indices = set()
                for cls in (0, 1):
                    pool = dfe.index[dfe["class"] == cls].to_list()
                    if not pool:
                        continue
                    k = min(len(pool), int(MAX_PLOTS_PER_CLASS))
                    picks = pool if len(pool) <= k else list(rng.choice(pool, size=k, replace=False))
                    plot_indices.update(picks)

                summary_rows: List[dict] = []

                for i in dfe.index:
                    row = dfe.loc[i]
                    seg_raw = extract_segment(raw_data, i=i, length=int(row["length"]))

                    if seg_raw.size == 0:
                        warnings.warn(f"[WARN] Empty segment: {patient} {side} {electrode} row={i}")
                        continue

                    y_proc, sl, pct, noise = preprocess_segment(seg_raw)

                    tag = "inside" if int(row["class"]) == 1 else "outside"
                    dst_dir = inside_dir if int(row["class"]) == 1 else outside_dir

                    name = f"seg_{i:04d}_depth_{int(row['depth']):+d}"
                    out_npy = dst_dir / f"{name}_processed.npy"
                    np.save(out_npy, y_proc)

                    # Plot only for selected segments
                    if i in plot_indices:
                        title = f"{patient} | {side} | {electrode} | {tag} | {name}"
                        plot_time_raw_vs_processed(
                            seg_raw, y_proc, FS_DEFAULT, title,
                            dst_dir / f"{name}_raw_vs_processed.png"
                        )
                        plot_psd_raw_vs_processed(
                            seg_raw, y_proc, FS_DEFAULT,
                            dst_dir / f"{name}_psd_raw_vs_processed.png"
                        )

                    # Per-segment text summary
                    txt_path = dst_dir / f"{name}_proc_summary.txt"
                    with open(txt_path, "w", encoding="utf-8") as ftxt:
                        ftxt.write(f"patient: {patient}\n")
                        ftxt.write(f"side: {side}\n")
                        ftxt.write(f"electrode: {electrode}\n")
                        ftxt.write(f"class: {int(row['class'])} ({tag})\n")
                        ftxt.write(f"fs_hz: {FS_DEFAULT}\n")
                        ftxt.write(f"segment_row: {i}\n")
                        ftxt.write(f"depth: {float(row['depth'])}\n")
                        ftxt.write(f"row_len_used: {int(row['length'])}\n")
                        ftxt.write(f"edge_trim_slice: start={sl.start}, end={sl.stop}\n")
                        ftxt.write(f"artifact_pct: {pct:.3f}%\n")
                        ftxt.write(f"noise_sigma_envelope: {noise:.6g}\n")
                        ftxt.write(f"output_npy: {out_npy}\n")

                    summary_rows.append({
                        "patient": patient,
                        "side": side,
                        "electrode": electrode,
                        "segment_row": int(i),
                        "depth": float(row["depth"]),
                        "length": int(row["length"]),
                        "class": int(row["class"]),
                        "class_tag": tag,
                        "trim_start": int(sl.start),
                        "trim_end": int(sl.stop),
                        "artifact_pct": float(pct),
                        "noise_sigma": float(noise),
                        "output_npy": str(out_npy),
                    })

                if summary_rows:
                    pd.DataFrame(summary_rows).to_csv(out_base / "segments_summary.csv", index=False)

    print(f"[OK] Preprocessing completed -> {OUT_ROOT}")


if __name__ == "__main__":
    main()