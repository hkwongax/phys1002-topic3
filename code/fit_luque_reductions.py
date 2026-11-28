#!/usr/bin/env python3
"""Reproduce the three Luque et al. (2025) MIRI/LRS reduction checks.

Reads the three public CSVs in data/luque_miri/, selects the 24 channels
centered in 6-12 um, fits the same white-likelihood semi-NNLS abiotic model
used in the paper, and reports T_abio->DMS and T_abio->DMDS.

Requires only numpy. Run from the repository root:

    python code/fit_luque_reductions.py
"""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "luque_miri"

BANDS = {
    "CH4":  [(1.15, 0.06, 0.35), (1.40, 0.08, 0.50), (1.68, 0.09, 0.65),
             (2.30, 0.12, 0.85), (3.32, 0.16, 1.00), (7.66, 0.38, 0.80)],
    "C2H4": [(3.22, 0.12, 0.45), (6.92, 0.26, 0.65), (10.53, 0.42, 1.00)],
    "C2H6": [(3.35, 0.13, 0.70), (6.82, 0.25, 0.85), (12.17, 0.48, 1.00)],
    "DMS":  [(3.42, 0.15, 0.75), (6.99, 0.26, 1.00), (7.58, 0.24, 0.55),
             (10000.0 / 1024.0, 0.28, 0.82), (10000.0 / 970.0, 0.30, 0.78)],
    "DMDS": [(3.44, 0.15, 0.70), (7.01, 0.26, 1.00), (7.68, 0.24, 0.50),
             (10000.0 / 955.0, 0.34, 0.85)],
}
MIRI_FINE = np.linspace(6.0, 12.0, 601)


def eval_species(lam, sp):
    y = np.zeros_like(lam, dtype=float)
    for c, w, amp in BANDS[sp]:
        y += amp * np.exp(-0.5 * ((lam - c) / w) ** 2)
    ym = np.zeros_like(MIRI_FINE, dtype=float)
    for c, w, amp in BANDS[sp]:
        ym += amp * np.exp(-0.5 * ((MIRI_FINE - c) / w) ** 2)
    return y / np.max(ym)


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


def load(path):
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


def fit(path):
    lam, dep, err = load(path)
    T = {sp: eval_species(lam, sp) for sp in ["CH4", "C2H4", "C2H6", "DMS", "DMDS"]}
    T["const"] = np.ones_like(lam)
    T["haze"] = -(np.log(lam / 8.0)) / np.std(np.log(lam / 8.0))
    W = np.diag(1.0 / err)
    y = W @ dep
    m0 = SemiNNLS(W, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    md = SemiNNLS(W, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    mm = SemiNNLS(W, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMDS"])
    r0 = m0.rss(y)
    def clean(x):
        x = max(0.0, x)
        return 0.0 if x < 1e-9 else x
    return {
        "n_bins": int(len(lam)),
        "T_abio_to_DMS": clean(r0 - md.rss(y)),
        "T_abio_to_DMDS": clean(r0 - mm.rss(y)),
        "chi2_abio": r0,
    }


def main():
    out = {"method": "24 MIRI channels centered in 6-12 um; white likelihood; "
                     "const + log-wavelength slope free; CH4/C2H4/C2H6 nonnegative",
           "reductions": {}}
    for name in ["Eureka", "exoTEDRF", "SPARTA"]:
        path = DATA / f"{name}_K2-18b_MIRI_LRS_R70.csv"
        out["reductions"][name] = fit(path)
        print(name, out["reductions"][name])
    dest = ROOT / "data" / "luque_reduction_fits.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main()
