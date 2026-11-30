#!/usr/bin/env python3
"""Reproduce the three Luque et al. (2025) MIRI/LRS reduction checks.

Reads data/band_parameters.csv (single source of truth) and the three public
CSVs in data/luque_miri/, selects the 24 channels centered in 6-12 um, fits
the same semi-NNLS abiotic model under both white (gamma=0) and AR(1) red
(gamma=0.5) noise, and writes data/luque_reduction_fits.json.

Run from the repository root:
    python3 code/fit_luque_reductions.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LUQUE_DIR = DATA / "luque_miri"
MIRI_FINE = np.linspace(6.0, 12.0, 601)


def load_bands(csv_path=None):
    path = Path(csv_path) if csv_path else (DATA / "band_parameters.csv")
    bands = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bands[r["species"]].append((
                float(r["center_um"]),
                float(r["sigma_um"]),
                float(r["relative_weight"]),
            ))
    return dict(bands)


def eval_species(lam, sp, bands):
    y = np.zeros_like(lam, dtype=float)
    for c, w, amp in bands[sp]:
        y += amp * np.exp(-0.5 * ((lam - c) / w) ** 2)
    ym = np.zeros_like(MIRI_FINE, dtype=float)
    for c, w, amp in bands[sp]:
        ym += amp * np.exp(-0.5 * ((MIRI_FINE - c) / w) ** 2)
    return y / np.max(ym)


def build_ar1_whitening(sig, gamma):
    M = len(sig)
    W = np.zeros((M, M), dtype=float)
    W[0, 0] = 1.0 / sig[0]
    if M > 1:
        denom = np.sqrt(1.0 - gamma ** 2)
        for j in range(1, M):
            W[j, j] = 1.0 / (sig[j] * denom)
            W[j, j - 1] = -gamma / (sig[j - 1] * denom)
    return W


class SemiNNLS:
    def __init__(self, W, T, free_cols, pos_cols):
        self.Xf = np.column_stack([W @ T[c] for c in free_cols])
        self.Q, _ = np.linalg.qr(self.Xf, mode="reduced")
        self.p = len(pos_cols)
        Xp = np.column_stack([W @ T[c] for c in pos_cols])
        self.Xp = Xp - self.Q @ (self.Q.T @ Xp)
        self.G = self.Xp.T @ self.Xp
        self.subsets = []
        for mask in range(1, 1 << self.p):
            idx = [j for j in range(self.p) if (mask >> j) & 1]
            try:
                self.subsets.append((idx, np.linalg.inv(self.G[np.ix_(idx, idx)])))
            except np.linalg.LinAlgError:
                pass

    def rss(self, y):
        yp = y - self.Q @ (self.Q.T @ y)
        if self.p == 0:
            return float(yp @ yp)
        B = self.Xp.T @ yp
        best = 0.0
        for idx, Ginv in self.subsets:
            Bs = B[idx]
            a = Ginv @ Bs
            if np.all(a >= -1e-12):
                best = max(best, float(Bs @ a))
        return max(0.0, float(yp @ yp) - best)


def load_luque_csv(path):
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    lam = np.array([float(r["wavelength"]) for r in rows])
    dep = np.array([float(r["dppm"]) for r in rows])
    if "dppm_err" in rows[0]:
        err = np.array([float(r["dppm_err"]) for r in rows])
    else:
        err = 0.5 * (np.array([float(r["dppm_err_neg"]) for r in rows])
                     + np.array([float(r["dppm_err_pos"]) for r in rows]))
    m = (lam >= 6.0) & (lam <= 12.0)
    return lam[m], dep[m], err[m]


def fit_reduction(path, bands, gamma=0.0):
    lam, dep, err = load_luque_csv(path)
    T = {sp: eval_species(lam, sp, bands) for sp in ["CH4", "C2H4", "C2H6", "DMS", "DMDS"]}
    T["const"] = np.ones_like(lam)
    T["haze"] = -(np.log(lam / 8.0)) / np.std(np.log(lam / 8.0))
    W = build_ar1_whitening(err, gamma)
    y = W @ dep
    m0 = SemiNNLS(W, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    md = SemiNNLS(W, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    mm = SemiNNLS(W, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMDS"])
    r0 = m0.rss(y)

    def clean(x):
        x = max(0.0, x)
        return 0.0 if x < 1e-9 else float(x)

    return {
        "n_bins": int(len(lam)),
        "T_abio_to_DMS": clean(r0 - md.rss(y)),
        "T_abio_to_DMDS": clean(r0 - mm.rss(y)),
        "chi2_abio": float(r0),
    }


def run_all(bands=None):
    bands = bands or load_bands()
    out = {
        "method": "24 MIRI channels centered in 6-12 um; const + log-wavelength slope free; "
                  "CH4/C2H4/C2H6 nonnegative; bands loaded from data/band_parameters.csv",
        "reductions": {},
        "reductions_g05": {},
    }
    for name in ["Eureka", "exoTEDRF", "SPARTA"]:
        path = LUQUE_DIR / f"{name}_K2-18b_MIRI_LRS_R70.csv"
        out["reductions"][name] = fit_reduction(path, bands, gamma=0.0)
        out["reductions_g05"][name] = fit_reduction(path, bands, gamma=0.5)
    dest = DATA / "luque_reduction_fits.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    out = run_all()
    for name in ["Eureka", "exoTEDRF", "SPARTA"]:
        print(name, "g=0:", out["reductions"][name], "g=0.5:", out["reductions_g05"][name])
    print("wrote", DATA / "luque_reduction_fits.json")


if __name__ == "__main__":
    main()
