#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mer_analysis_pipeline.py  (EXTRA FEATURES UPDATER)

Goal
----
Update an EXISTING CSV (mer_features_basic.csv) by ADDING new feature columns
and filling values for rows that already exist. No new rows are created.

- Input signals: out_patients/<patient_folder>/step_*.npy
- CSV is assumed to already contain the 4 basic metrics columns:
  avg_diag_line_len, shannon_entropy, sample_entropy, katz_fd
  (we DO NOT recompute them here)

Key for matching rows:
  (patient_folder, file_name)

Class handling:
  - Files whose name contains "OUTRO" are ignored (class 2)
  - "FORA" (outside) and "STN" (inside) are processed normally

Incremental saving:
  - After finishing each patient_folder, the CSV is saved back to disk.

Progress prints:
  - Prints which stage is running (per patient, not per signal).
"""

from __future__ import annotations

import math
import time
import threading
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_backend

from numba import njit, prange, types
from numba.typed import List as NumbaList

from sklearn.neighbors import NearestNeighbors, KDTree
from sklearn.metrics import mutual_info_score
from scipy.stats import zscore as scipy_zscore

from nolds import lyap_e, hurst_rs as hurst, dfa, logarithmic_n
from antropy import perm_entropy, lziv_complexity, katz_fd  # katz_fd is NOT recomputed here (kept for parity)
from scipy.signal import hilbert
from scipy.interpolate import PchipInterpolator


# -----------------------------
# CONFIG
# -----------------------------
IN_ROOT = Path("./out_patients")
CSV_PATH = Path("./mer_features_basic.csv")

SKIP_CLASS_2 = True
MAX_SAMPLES_USED = 20000  # same idea as before: limit samples for heavy metrics (set None to disable)

# parallel
N_JOBS = 1
BACKEND = "threading"

# Nonlinear params (same defaults as your original pipeline)
MAX_LAG = 200
BIN_COUNT = 128
MAX_DIM = 15
RTOL = 10.0
ATOL = 2.0
EPS_PERCENTILES = np.linspace(1, 20, 40)
SAMPLE_SIZE = 500
TARGET_RR = 0.02
FNN_EPS = 0.05
FNN_DELTA = 0.005
RANDOM_STATE = 42

GLOBAL_START = None
CSV_LOCK = threading.Lock()

# -----------------------------
# EXTRA METRICS COLS + "already computed" check
# -----------------------------
EXTRA_COLS = [
    "tau", "dim", "epsilon", "RR", "DET", "L_rqa", "ENT_rqa",
    "lyapunov", "hurst", "dfa", "higuchi",
    "perm_entropy", "lzc", "apen", "tsallis_ent",
    "n_samples_used_extra",
]

def row_already_done(row: pd.Series, cols: List[str]) -> bool:
    """
    True if ALL extra-metric columns exist and are non-null for this row.
    If any column is missing or NaN, returns False (needs computation).
    """
    for c in cols:
        if c not in row.index:
            return False
        if pd.isna(row[c]):
            return False
    return True

# -----------------------------
# HELPERS: load/trim
# -----------------------------
def load_signal(path: Path) -> np.ndarray:
    x = np.load(path).astype(np.float64).squeeze()
    if x.ndim != 1:
        x = x.reshape(-1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x


def maybe_trim(x: np.ndarray, max_samples: Optional[int]) -> Tuple[np.ndarray, int]:
    if (max_samples is None) or (max_samples <= 0) or (x.size <= max_samples):
        return x, int(x.size)
    return x[:max_samples], int(max_samples)


def infer_skip_outro(file_name: str) -> bool:
    return "OUTRO" in file_name.upper()


# -----------------------------
# NONLINEAR: tau, FNN, embedding, RQA (from your original code)
# -----------------------------
def estimate_tau(signal, max_lag=200, n_bins=128):
    counts, edges = np.histogram(signal, bins=n_bins)
    xb = np.digitize(signal, edges[:-1])
    ami = np.array([mutual_info_score(xb[:-lag], xb[lag:]) for lag in range(1, max_lag + 1)])
    for i in range(1, len(ami) - 1):
        if ami[i] < ami[i - 1] and ami[i] < ami[i + 1]:
            return i + 1, ami
    return int(np.argmin(ami) + 1), ami


def fnn_spectrum(signal, tau, max_dim=15, Rtol=10.0, Atol=2.0,
                 eps=0.05, delta=0.005, stop_on_stable=True):
    x = np.asarray(signal, dtype=float)
    stdx = x.std()
    dims, fnn = [], []
    for m in range(1, max_dim + 1):
        N1 = len(x) - (m - 1) * tau
        N2 = len(x) - m * tau
        if N2 <= 0:
            break
        E_m  = np.array([x[i:i + m * tau:tau] for i in range(N1)])[:N2]
        E_m1 = np.array([x[i:i + (m + 1) * tau:tau] for i in range(N2)])
        nbr = NearestNeighbors(n_neighbors=2).fit(E_m)
        dist, idxs = nbr.kneighbors(E_m)
        R = np.maximum(dist[:, 1], 1e-12)
        nbr1 = NearestNeighbors(n_neighbors=2).fit(E_m1)
        dist1, _ = nbr1.kneighbors(E_m1)
        R1 = dist1[:, 1]
        added = np.abs(E_m1[:, -1] - E_m1[idxs[:, 1], -1])
        fnn1 = (added / R) > Rtol
        fnn2 = ((np.sqrt(R**2 + added**2) - R1) / stdx) > Atol
        val = np.mean(fnn1 | fnn2)
        dims.append(m)
        fnn.append(val)
        if stop_on_stable and len(fnn) >= 2:
            if fnn[-1] < eps and fnn[-2] < eps and abs(fnn[-1] - fnn[-2]) < delta:
                break
    return np.array(dims), np.array(fnn)


def estimate_m(dims, fnn, eps=0.05, delta=0.005):
    for i in range(len(fnn)):
        if fnn[i] < eps and fnn[i:].max() < eps and abs(np.diff(fnn[i:])).max() < delta:
            return int(dims[i])
    return int(dims[np.nanargmin(fnn)])


def embed_signal(signal, m, tau):
    x = np.asarray(signal, dtype=float)
    N = len(x) - (m - 1) * tau
    emb = np.empty((N, m), dtype=np.float32)
    for i in range(N):
        for k in range(m):
            emb[i, k] = x[i + k * tau]
    return emb


@njit(parallel=True)
def epsilon_sweep_jit(emb, eps_vals, sample_idx, theiler):
    N, m = emb.shape
    M = sample_idx.shape[0]
    rr = np.empty(eps_vals.shape[0], dtype=np.float64)
    for ei in prange(eps_vals.shape[0]):
        eps2 = eps_vals[ei] * eps_vals[ei]
        cnt = 0
        for si in range(M):
            i = sample_idx[si]
            for j in range(N):
                if j == i or abs(j - i) <= theiler:
                    continue
                d2 = 0.0
                for k in range(m):
                    d2 += (emb[i, k] - emb[j, k]) ** 2
                if d2 <= eps2:
                    cnt += 1
        rr[ei] = cnt / (N * (N - 1))
    return rr


@njit
def rqa_jit(emb, eps2, theiler):
    N, m = emb.shape
    nnz = 0
    diag_lines = NumbaList.empty_list(types.int64)
    for d in range(theiler + 1, N):
        run = 0
        for i in range(N - d):
            d2 = 0.0
            for k in range(m):
                d2 += (emb[i, k] - emb[i + d, k]) ** 2
            if d2 <= eps2:
                nnz += 2
                run += 1
            else:
                if run > 1:
                    diag_lines.append(run)
                run = 0
        if run > 1:
            diag_lines.append(run)

    nlines = len(diag_lines)
    lines = np.empty(nlines, dtype=np.int64)
    for idx in range(nlines):
        lines[idx] = diag_lines[idx]

    total_diag = lines.sum() if nlines > 0 else 0
    DET = (total_diag / nnz) if nnz > 0 else 0.0
    L = lines.mean() if nlines > 0 else 0.0
    return nnz, DET, L, lines


def approximate_entropy_kdtree(signal, r=None, leaf_size=40):
    m = 2
    x = np.asarray(signal, dtype=float)
    N = x.size
    if r is None:
        r = 0.2 * x.std()

    def _phi(m_val):
        n = N - m_val + 1
        X = np.stack([x[i:i + m_val] for i in range(n)])
        tree = KDTree(X, leaf_size=leaf_size, metric='chebyshev')
        counts = tree.query_radius(X, r, count_only=True)
        return np.log(counts / n).sum() / n

    return _phi(m) - _phi(m + 1)


def tsallis_fd_bins(signal, q=2.0):
    bins = np.histogram_bin_edges(signal, bins='fd')
    hist, _ = np.histogram(signal, bins=bins)
    s = hist.sum()
    if s <= 0:
        return 0.0
    p = hist / s
    p = p[p > 0]
    if len(p) == 0 or q == 1.0:
        return 0.0
    return float((1 - np.sum(p ** q)) / (q - 1))


def higuchi_fd(signal, kmax=10):
    x = np.asarray(signal, dtype=float)
    N = len(x)
    Ls = []
    for k in range(1, kmax + 1):
        Lk = 0.0
        for m in range(k):
            idxs = np.arange(m, N, k)
            if len(idxs) < 2:
                continue
            diff = np.abs(np.diff(x[idxs]))
            Lm = diff.sum() * (N - 1) / (len(idxs) * k)
            Lk += Lm
        Ls.append(Lk / k if k > 0 else 0.0)
    if len(Ls) < 2 or np.any(np.array(Ls) <= 0):
        return float("nan")
    ln_L = np.log(Ls)
    ln_k = np.log(1.0 / np.arange(1, kmax + 1))
    return float(np.polyfit(ln_k, ln_L, 1)[0])


# -----------------------------
# CSV UPDATE (ONLY CHANGE YOU REQUESTED)
# -----------------------------
def update_existing_rows_only(
    df_csv: pd.DataFrame,
    updates: pd.DataFrame,
    key_cols: Tuple[str, str] = ("patient_folder", "file_name"),
) -> pd.DataFrame:
    """
    - Adds new columns if needed
    - Updates ONLY rows that already exist (no new rows)
    """
    k1, k2 = key_cols
    for k in key_cols:
        if k not in df_csv.columns:
            raise ValueError(f"CSV missing key column '{k}'")

    # add columns dynamically
    for col in updates.columns:
        if col in key_cols:
            continue
        if col not in df_csv.columns:
            df_csv[col] = np.nan

    df_csv_index = pd.MultiIndex.from_frame(df_csv[[k1, k2]])
    pos = {key: i for i, key in enumerate(df_csv_index)}

    missing = 0
    for r in updates.itertuples(index=False):
        key = (getattr(r, k1), getattr(r, k2))
        if key not in pos:
            missing += 1
            continue
        i = pos[key]
        for col in updates.columns:
            if col in key_cols:
                continue
            val = getattr(r, col)
            if val is None:
                continue
            df_csv.at[i, col] = val

    if missing:
        print(f"[WARN] {missing} updates did not match any existing CSV row (no new rows created).")

    return df_csv


# -----------------------------
# Per-signal extra metrics (EXCLUDING the 4 basic ones)
# -----------------------------
def compute_extra_metrics(x: np.ndarray) -> Dict[str, float]:
    """
    Computes all the 'other metrics' from your original code, EXCLUDING:
      - avg_diag_line_len
      - shannon_entropy
      - sample_entropy
      - katz_fd

    Returns a dict of new columns to be added/updated.
    """
    # z-score (same idea; signal is already preprocessed in your dataset, but we keep it stable)
    x = np.asarray(x, dtype=np.float64)
    if x.size < 50:
        return {}

    # 1) tau
    tau, _ = estimate_tau(x, MAX_LAG, BIN_COUNT)

    # 2) FNN -> m
    dims, fnn = fnn_spectrum(x, tau, MAX_DIM, RTOL, ATOL, FNN_EPS, FNN_DELTA, True)
    m_est = estimate_m(dims, fnn, FNN_EPS, FNN_DELTA)

    # 3) embedding
    emb = embed_signal(x, m_est, tau)
    if emb.shape[0] < 10:
        return {
            "tau": float(tau), "dim": float(m_est),
            "epsilon": float("nan"), "RR": float("nan"), "DET": float("nan"),
            "L_rqa": float("nan"), "ENT_rqa": float("nan"),
            "lyapunov": float("nan"), "hurst": float("nan"), "dfa": float("nan"),
            "higuchi": float("nan"),
            "perm_entropy": float("nan"), "lzc": float("nan"),
            "apen": float("nan"), "tsallis_ent": float("nan"),
        }

    theiler = int(m_est * tau)

    # 4) epsilon sweep
    N = emb.shape[0]
    rng = np.random.RandomState(RANDOM_STATE)
    idxs = rng.choice(N, min(SAMPLE_SIZE, N), replace=False)

    dmat = emb[idxs, None, :] - emb[None, :, :]
    eps_vals = np.percentile(np.linalg.norm(dmat, axis=2).ravel(), EPS_PERCENTILES)

    rr = epsilon_sweep_jit(emb, eps_vals.astype(np.float64), idxs.astype(np.int64), theiler)
    idx_eps = int(np.argmin(np.abs(rr - TARGET_RR)))
    eps = float(eps_vals[idx_eps])

    # 5) RQA
    nnz, DET, Lmean, lines = rqa_jit(emb, eps * eps, theiler)
    RR = float(nnz / (N * N))

    ENT = 0.0
    if lines.size > 0:
        lengths, counts = np.unique(lines, return_counts=True)
        p = counts / counts.sum()
        ENT = float(-np.sum(p * np.log2(p)))

    # 6) Nonlinear invariants
    try:
        lyaps = lyap_e(x, m_est, matrix_dim=m_est, min_nb=m_est + 4, tau=tau)
        lyap = float(lyaps[0])
    except Exception:
        lyap = float("nan")

    try:
        nvals = logarithmic_n(4, max(10, len(x)//10), 1.2)
        hur = float(hurst(x, nvals=nvals, fit='poly', corrected=True, unbiased=True))
    except Exception:
        hur = float("nan")

    try:
        nvals = logarithmic_n(4, max(10, len(x)//10), 1.2)
        dfa_exp = float(dfa(x, nvals=nvals, overlap=True, order=1,
                            fit_trend='poly', fit_exp='poly'))
    except Exception:
        dfa_exp = float("nan")

    try:
        hfd = float(higuchi_fd(x))
    except Exception:
        hfd = float("nan")

    # 7) Additional metrics (excluding katz_fd)
    try:
        pen = float(perm_entropy(x, order=3, delay=tau, normalize=True))
    except Exception:
        pen = float("nan")

    try:
        binseq = (x > np.median(x)).astype(int)
        lzc = float(lziv_complexity(binseq, normalize=True))
    except Exception:
        lzc = float("nan")

    # 9) Approximate entropy
    try:
        apen = float(approximate_entropy_kdtree(x, 0.2 * np.std(x)))
    except Exception:
        apen = float("nan")

    # 10) Tsallis entropy
    try:
        tsallis_ent = float(tsallis_fd_bins(x, q=2.0))
    except Exception:
        tsallis_ent = float("nan")

    return {
        "tau": float(tau),
        "dim": float(m_est),
        "epsilon": float(eps),
        "RR": float(RR),
        "DET": float(DET),
        "L_rqa": float(Lmean),
        "ENT_rqa": float(ENT),
        "lyapunov": float(lyap),
        "hurst": float(hur),
        "dfa": float(dfa_exp),
        "higuchi": float(hfd),
        "perm_entropy": float(pen),
        "lzc": float(lzc),
        "apen": float(apen),
        "tsallis_ent": float(tsallis_ent),
    }


# -----------------------------
# MAIN
# -----------------------------
def main():
    global GLOBAL_START
    GLOBAL_START = time.perf_counter()

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found (must already exist): {CSV_PATH}")

    df_csv = pd.read_csv(CSV_PATH)

    # Ensure keys exist
    for k in ("patient_folder", "file_name"):
        if k not in df_csv.columns:
            raise ValueError(f"CSV missing required key column: {k}")

    # Process only rows that exist in CSV
    df_csv["patient_folder"] = df_csv["patient_folder"].astype(str).str.zfill(2)

    # Patient loop (incremental save)
    for patient_folder, df_pat in df_csv.groupby("patient_folder", sort=True):
        pdir = IN_ROOT / patient_folder
        if not pdir.exists():
            print(f"[WARN] Missing folder: {pdir} (skipping patient {patient_folder})")
            continue

        # pick rows for this patient that are not OUTRO (if requested)
        rows = df_pat.copy()
        if SKIP_CLASS_2:
            rows = rows[~rows["file_name"].str.upper().str.contains("OUTRO", na=False)]

        if rows.empty:
            continue

        print(f"\n[INFO] Patient {patient_folder}: starting extra-metrics update for {len(rows)} rows.")
        print(f"[INFO] Patient {patient_folder}: Stage 1/4 load+trim signals")
        print(f"[INFO] Patient {patient_folder}: Stage 2/4 compute tau+FNN+embedding+epsilon")
        print(f"[INFO] Patient {patient_folder}: Stage 3/4 compute RQA + nonlinear invariants")
        print(f"[INFO] Patient {patient_folder}: Stage 4/4 compute perm_entropy/lzc/ApEn/Tsallis and write CSV")

        updates_list: List[Dict] = []

        skipped_done = 0
        computed_now = 0

        for _, r in rows.iterrows():
            fname = str(r["file_name"])

            # Skip if this row already has ALL extra metrics filled
            if row_already_done(r, EXTRA_COLS):
                skipped_done += 1
                continue

            if SKIP_CLASS_2 and infer_skip_outro(fname):
                continue

            fpath = pdir / fname
            if not fpath.exists():
                # do not create new rows; just warn
                print(f"[WARN] Missing signal file: {fpath} (row kept unchanged)")
                continue

            try:
                x = load_signal(fpath)
                x, n_used = maybe_trim(x, MAX_SAMPLES_USED)

                feats = compute_extra_metrics(x)
                if not feats:
                    continue

                feats["n_samples_used_extra"] = int(n_used)  # separate from basic pipeline if you want

                upd = {
                    "patient_folder": patient_folder,
                    "file_name": fname,
                    **feats
                }

                updates_list.append(upd)
                computed_now += 1

            except Exception as e:
                print(f"[WARN] Failed {patient_folder}/{fname}: {e}")
                continue

            print(f"[INFO] Patient {patient_folder}: skipped {skipped_done} rows already done.")
            
        if updates_list:
            updates_df = pd.DataFrame(updates_list)
            df_csv = update_existing_rows_only(df_csv, updates_df, key_cols=("patient_folder", "file_name"))
            df_csv.to_csv(CSV_PATH, index=False)  # incremental save per patient
            print(f"[OK] Patient {patient_folder}: CSV updated and saved.")
        else:
            print(f"[WARN] Patient {patient_folder}: no updates produced (CSV unchanged).")

    print(f"\n[OK] Finished. Updated CSV saved at: {CSV_PATH.resolve()}")


if __name__ == "__main__":
    main()