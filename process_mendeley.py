#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dbs_mendeley_processor_hilbert_v2.py

Processamento automático de MER (Mendeley DB):

  - Lê out_patients/<paciente>/ com arquivos step_*.npy
  - Seleciona aleatoriamente até 2 sinais por classe (0 = outside/FORA, 1 = inside/STN)
  - Classe 2 ("OUTRO") é totalmente ignorada
  - Pipeline por arquivo selecionado:
      1) Corte automático de bordas (apenas se necessário)
      2) Filtro passa-banda Butterworth (300–5000 Hz)
      3) Remoção de artefatos baseada em envelope (Hilbert)
      4) Normalização z-score
      5) Salvamento do processado em .npy, além de:
         - plot do sinal bruto (após corte) vs processado
         - plot da PSD bruto vs processado
         - TXT de resumo por sinal (<base>_proc_summary.txt)

Saída:
  dbs_mendeley/<paciente>/
    ├── inside/
    │   ├── <base>_processed.npy
    │   ├── <base>_raw_vs_processed.png
    │   ├── <base>_psd_raw_vs_processed.png
    │   └── <base>_proc_summary.txt
    ├── outside/
    │   ├── ...
    └── selected_files.csv

Classificação *apenas pelo nome do arquivo*:
    "FORA"  → classe 0 (outside)
    "STN"   → classe 1 (inside)
    "OUTRO" → ignorado (classe 2)
"""

import argparse
import warnings
import re
from pathlib import Path
from typing import Optional, Tuple, Dict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch, hilbert
from scipy.interpolate import PchipInterpolator
from collections import defaultdict


# ---------------------------------------------------------
# Auxiliares de filesystem / nomes
# ---------------------------------------------------------

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def safe_filename(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(s))[:200]

def parse_filename(fname: str) -> Dict[str, str]:
    """
    Extrai depth (em µm, com sinal) e hemisfério do nome do arquivo 'step_±XXXX_hemi_{L|R}_...'
    para logging/checagem.
    """
    base = Path(fname).stem
    info = {"depth": "", "hemi": ""}

    m = re.search(r"step_([+\-]?\d+)", base)
    if m:
        info["depth"] = m.group(1)

    m = re.search(r"hemi_([LRU])", base, flags=re.IGNORECASE)
    if m:
        info["hemi"] = m.group(1).upper()

    return info


# ---------------------------------------------------------
# Classificação APENAS pelo nome do arquivo
# ---------------------------------------------------------

def infer_class_from_filename(fname: str) -> Optional[int]:
    """
    Define classe APENAS pelo nome do arquivo:

        "FORA"  → classe 0 (outside)
        "STN"   → classe 1 (inside)
        "OUTRO" → ignorar completamente (classe 2)

    Retorna:
        0 ou 1  → classe válida
        None    → ignorar arquivo (classe 2 ou irreconhecível)
    """
    name = fname.upper()

    if "OUTRO" in name:
        return None  # classe 2 → ignorar

    if "STN" in name:
        return 1  # inside

    if "FORA" in name:
        return 0  # outside

    # Se não tiver nenhum marcador, assume outside por segurança
    return 0


# ---------------------------------------------------------
# Etapa 1 – Corte automático de bordas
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
    Corta INÍCIO e/ou FIM quando a borda é anômala em relação ao 'centro':

      • ALTA: envelope mediano da borda >> centro (artefatos)
      • BAIXA: envelope mediano da borda << centro (silêncio/padding)
      • PLATÔ: derivada/variação muito baixa sustentada (ex.: eletrodo parado/desligado)

    Critérios usam estatísticas robustas do centro e verificação 'dwell' (tempo sustentado).
    Se nada destoar ou o corte ficar muito curto (< min_keep_sec), preserva o sinal inteiro.
    """
    x = y.astype(float).squeeze()
    n = x.size
    if n == 0:
        return x, slice(0, 0)

    # Envelope e derivada absoluta
    env = np.abs(hilbert(x))
    d = np.abs(np.diff(x, prepend=x[:1]))

    # Janelas de borda e 'centro'
    w_edge = max(1, int(round((edge_ms/1000.0)*fs)))
    c0 = int((1.0 - center_frac) / 2.0 * n)
    c1 = int((1.0 + center_frac) / 2.0 * n)
    c0 = max(0, min(c0, n))
    c1 = max(0, min(c1, n))

    center_env = env[c0:c1] if c1 > c0 else env
    center_d = d[c0:c1] if c1 > c0 else d

    # Estatísticas robustas do centro (envelope)
    med_c = float(np.median(center_env))
    mad_c = float(np.median(np.abs(center_env - med_c))) + 1e-12
    thr_high = med_c + k_thr_high * mad_c
    thr_low = max(0.0, med_c - k_thr_low * mad_c)

    # Estatísticas do centro (derivada) para detectar platô relativo
    med_d = float(np.median(center_d))
    mad_d = float(np.median(np.abs(center_d - med_d))) + 1e-12
    thr_flat_rel = max(abs_flat_eps, med_d * k_flat_rel)

    dwell = max(1, int(round((dwell_ms/1000.0)*fs)))

    normal_env = (env >= thr_low) & (env <= thr_high)
    normal_d = (d >= thr_flat_rel)
    normal = normal_env & normal_d

    def find_from_left(arr: np.ndarray) -> Optional[int]:
        for i in range(0, n - dwell):
            if np.all(arr[i:i+dwell]):
                return i
        return None

    def find_from_right(arr: np.ndarray) -> Optional[int]:
        for i in range(n-1, dwell-1, -1):
            if np.all(arr[i-dwell+1:i+1]):
                return i + 1
        return None

    start = 0
    end = n

    # Início
    if w_edge < n:
        e0_env_med = float(np.median(env[:w_edge]))
        if (e0_env_med > thr_high) or (e0_env_med < thr_low):
            idx = find_from_left(normal)
            if idx is not None:
                start = idx

    # Fim
    if w_edge < n:
        e1_env_med = float(np.median(env[-w_edge:]))
        if (e1_env_med > thr_high) or (e1_env_med < thr_low):
            idx = find_from_right(normal)
            if idx is not None:
                end = idx

    # Checks finais
    if end - start <= 0:
        return x, slice(0, n)
    if (start == 0) and (end == n):
        return x, slice(0, n)
    if end - start < int(min_keep_sec * fs):
        return x, slice(0, n)

    return x[start:end].astype(float), slice(start, end)


# ---------------------------------------------------------
# Etapa 2 – Passa-banda Butterworth 300–5000 Hz
# ---------------------------------------------------------

def butter_bandpass(y: np.ndarray,
                    fs: float,
                    low: float = 300.0,
                    high: float = 5000.0,
                    order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    high_cap = min(high, 0.45 * fs)
    low_cap = max(1.0, min(low, max(high_cap - 100.0, high_cap / 2.0)))

    wl = max(1e-3, low_cap / nyq)
    wh = min(0.999, high_cap / nyq)
    if not (wh > wl):
        raise ValueError(f"Bandpass inválido: wl={wl}, wh={wh}, fs={fs}")

    b, a = butter(order, [wl, wh], btype='band')
    return filtfilt(b, a, y, method="gust")


# ---------------------------------------------------------
# Etapa 3 – Remoção de artefatos via envelope (Hilbert)
# ---------------------------------------------------------

try:
    from numpy.polynomial.polyutils import RankWarning as _RankWarning  # NumPy 2+
except Exception:  # fallback para versões mais antigas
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
    Remove artefatos do sinal usando envelope (Hilbert) e threshold robusto.
    Retorna:
        cleaned, noise_sigma, artifact_mask, pct_artifact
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
        raise ValueError("artifact_method must be 'zero' ou 'pchip'")

    return cleaned.astype(float), float(noise_sigma), artifact_mask, float(pct_artifact)


# ---------------------------------------------------------
# Etapa 4 – Z-score
# ---------------------------------------------------------

def zscore(y: np.ndarray) -> np.ndarray:
    return (y - np.mean(y)) / (np.std(y) + 1e-12)


# ---------------------------------------------------------
# Plots
# ---------------------------------------------------------

def plot_time_raw_vs_processed(y_raw: np.ndarray,
                               y_proc: np.ndarray,
                               fs: float,
                               title: str,
                               out_png: Path):
    y_raw = np.nan_to_num(y_raw, nan=0.0, posinf=0.0, neginf=0.0)
    y_proc = np.nan_to_num(y_proc, nan=0.0, posinf=0.0, neginf=0.0)

    t_raw = np.arange(y_raw.size) / fs
    t_prc = np.arange(y_proc.size) / fs

    plt.figure(figsize=(12, 4), dpi=140)
    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(t_raw, y_raw, lw=0.7)
    ax1.set_title("Raw (após corte de bordas)")
    ax1.set_ylabel("u.a.")
    ax2 = plt.subplot(2, 1, 2, sharex=ax1)
    ax2.plot(t_prc, y_proc, lw=0.7)
    ax2.set_title("Processado (bandpass + envelope-clean + z)")
    ax2.set_xlabel("Tempo (s)")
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
    plt.xlabel("Frequência (Hz)")
    plt.ylabel("PSD (Welch)")
    plt.title("PSD: Raw vs Processed")
    plt.legend()
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close()


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="DBS Mendeley: processamento automático + seleção de sinais por classe (FORA/STN)."
    )
    ap.add_argument("--in-root", required=True, help="Entrada (ex.: ./out_patients)")
    ap.add_argument("--out-root", required=True, help="Saída (ex.: ./dbs_mendeley)")
    ap.add_argument("--patients", type=str, default="", help="Lista (ex.: 01,02,03); vazio=todos.")
    ap.add_argument("--fs-default", type=float, default=24000.0)
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    in_root = Path(args.in_root).resolve()
    out_root = Path(args.out_root).resolve()
    ensure_dir(out_root)

    # Seleção de pacientes
    allow = set()
    if args.patients.strip():
        allow = {p.strip() for p in args.patients.split(",")}

    patient_dirs = sorted([p for p in in_root.iterdir() if p.is_dir()])

    for pdir in patient_dirs:
        if allow and pdir.name not in allow:
            continue

        files = sorted(pdir.glob("step_*.npy"))
        if not files:
            print(f"[WARN] Sem .npy em {pdir}")
            continue

        # Mapeia arquivos por classe (0/1), ignorando OUTRO
        class_to_files = defaultdict(list)
        for f in files:
            cls = infer_class_from_filename(f.name)
            if cls is None:
                continue  # OUTRO → ignorar
            class_to_files[cls].append(f)

        # Amostra até 2 por classe
        chosen = []
        for cls in (0, 1):
            pool = class_to_files.get(cls, [])
            if not pool:
                continue
            if len(pool) <= 2:
                picks = pool
            else:
                idxs = rng.choice(len(pool), size=2, replace=False)
                picks = [pool[i] for i in idxs]
            for f in picks:
                chosen.append((cls, f))

        if not chosen:
            print(f"[WARN] Nenhum arquivo selecionado em {pdir.name}")
            continue

        # Saída por paciente
        out_pat = out_root / pdir.name
        out_inside = out_pat / "inside"
        out_outside = out_pat / "outside"
        ensure_dir(out_pat)
        ensure_dir(out_inside)
        ensure_dir(out_outside)

        summary_rows = []

        for cls, npy_path in chosen:
            y_raw = np.load(npy_path).astype(float).squeeze()
            if y_raw.ndim != 1:
                y_raw = y_raw.reshape(-1)
            fs = float(args.fs_default)

            # 1) corte de borda
            y_trim, sl = edge_trim_if_needed(y_raw, fs)

            # 2) bandpass
            try:
                y_bp = butter_bandpass(y_trim, fs, low=300.0, high=5000.0, order=4)
            except Exception as e:
                print(f"[ERR] bandpass falhou em {npy_path.name}: {e}")
                y_bp = y_trim

            # 3) envelope-clean
            y_clean, noise_sigma, artifact_mask, pct_art = remove_artifacts_envelope(
                y_bp,
                hist_bins=500,
                fit_range=(0.5, 1.5),
                thr_multiplier=8.0,
                artifact_method="pchip",
            )

            # 4) z-score
            y_proc = zscore(y_clean)
            y_proc = np.nan_to_num(y_proc, nan=0.0, posinf=0.0, neginf=0.0)

            # destino inside/outside
            dst_dir = out_inside if cls == 1 else out_outside
            ensure_dir(dst_dir)

            base = Path(npy_path.stem)
            out_npy = dst_dir / f"{base}_processed.npy"
            np.save(out_npy, y_proc)

            # título/plots
            title = f"Paciente {pdir.name} | {'inside' if cls == 1 else 'outside'} | {base.name}"
            plot_time_raw_vs_processed(
                y_trim, y_proc, fs, title,
                dst_dir / f"{base}_raw_vs_processed.png"
            )
            plot_psd_raw_vs_processed(
                y_trim, y_proc, fs,
                dst_dir / f"{base}_psd_raw_vs_processed.png"
            )

            # resumo para CSV
            summary_rows.append({
                "patient": pdir.name,
                "class": int(cls),
                "class_tag": ("inside" if cls == 1 else "outside"),
                "input_file": str(npy_path),
                "output_npy": str(out_npy),
                "trim_start": sl.start,
                "trim_end": sl.stop,
                "artifact_pct": float(pct_art),
                "noise_sigma": float(noise_sigma),
            })

            # resumo TXT por sinal (para conferir depois)
            txt_path = dst_dir / f"{base}_proc_summary.txt"
            with open(txt_path, "w", encoding="utf-8") as ftxt:
                ftxt.write(f"class: {cls} ({'inside' if cls == 1 else 'outside'})\n")
                ftxt.write(f"fs_hz: {fs}\n")
                ftxt.write(f"trim_slice: start={sl.start}, end={sl.stop}\n")
                ftxt.write(f"artifact_pct: {pct_art:.3f}%\n")
                ftxt.write(f"noise_sigma_envelope: {noise_sigma:.6g}\n")

        # CSV de resumo por paciente
        if summary_rows:
            pd.DataFrame(summary_rows).to_csv(out_pat / "selected_files.csv", index=False)

    print(f"[OK] concluído -> {out_root}")


if __name__ == "__main__":
    main()