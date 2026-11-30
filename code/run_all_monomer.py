#!/usr/bin/env python3
"""
Revision 10 — Portable, single-source-of-truth simulation, sensitivity, stress-test,
and empirical five-reduction pipeline for PHYS1002 Topic 3.

Run from the repository root:
    python3 code/run_all_monomer.py

Reads:
    data/band_parameters.csv   (single source of truth for all molecular bands)
    data/go2722_extracted.json (29-bin GO 2722 JExoRES & JexoPipe spectra)
    data/luque_miri/*.csv      (24-bin Eureka!, exoTEDRF, SPARTA spectra)

Writes:
    data/monomer_results.json
    data/bin_integration_check.json
    data/per_cell_calibration.csv
    data/luque_reduction_fits.json
    data/five_reduction_check.csv
"""

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import linalg, optimize, stats

import fit_luque_reductions as luque_mod

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

MIRI_FINE = np.linspace(6.0, 12.0, 601)
FULL_FINE = np.linspace(0.8, 12.0, 1121)
GL_NODES, GL_WEIGHTS = np.polynomial.legendre.leggauss(16)


def load_bands_csv(path=None):
    p = Path(path) if path else (DATA_DIR / "band_parameters.csv")
    bands = defaultdict(list)
    with p.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bands[r["species"]].append((
                float(r["center_um"]),
                float(r["sigma_um"]),
                float(r["relative_weight"]),
            ))
    return dict(bands)


def eval_species(lam, sp, bands, half_widths=None):
    """Evaluate normalized Gaussian template at bin centers (half_widths=None)
    or averaged over [lam - hw, lam + hw] via 16-point Gauss-Legendre quadrature."""
    def raw_eval(x):
        y = np.zeros_like(x, dtype=float)
        for c, w, amp in bands[sp]:
            y += amp * np.exp(-0.5 * ((x - c) / w) ** 2)
        return y

    ym = raw_eval(MIRI_FINE)
    scale = float(np.max(ym)) if np.max(ym) > 0.05 else float(np.max(raw_eval(FULL_FINE)))

    if half_widths is None:
        return raw_eval(lam) / scale

    hw = np.broadcast_to(np.asarray(half_widths, dtype=float), lam.shape)
    # Map Gauss-Legendre nodes on [-1, 1] to [lam - hw, lam + hw]
    lam_q = lam[:, None] + hw[:, None] * GL_NODES[None, :]
    y_q = raw_eval(lam_q)
    y_avg = 0.5 * (y_q @ GL_WEIGHTS)
    return y_avg / scale


def build_grid(coverage, dlam_miri=0.20, phase=0.0, n_tr=1.0, floor_ppm=0.0):
    lam_miri = np.arange(6.0 + (0.5 + phase) * dlam_miri, 12.0, dlam_miri)
    lam_miri = lam_miri[(lam_miri >= 6.0) & (lam_miri <= 12.0)]
    x_m = (lam_miri - 6.0) / 6.0
    sig_m1 = 75.0 * np.exp(1.35 * (x_m ** 1.35)) * np.sqrt(0.20 / dlam_miri)
    sig_m = np.sqrt((sig_m1 ** 2) / n_tr + floor_ppm ** 2)
    if coverage == "MIRI":
        return lam_miri, sig_m, [len(lam_miri)]
    lam_nir = np.arange(0.85, 5.151, 0.10)  # 44 bins
    sig_nir = 26.0 + 18.0 * (((lam_nir - 2.6) / 2.6) ** 2)
    lam = np.concatenate([lam_nir, lam_miri])
    sig = np.concatenate([sig_nir, sig_m])
    return lam, sig, [len(lam_nir), len(lam_miri)]


def build_whitening(sig, block_sizes, gamma):
    N = len(sig)
    W = np.zeros((N, N), dtype=float)
    L_cov = np.zeros((N, N), dtype=float)
    idx = 0
    for M in block_sizes:
        s = sig[idx:idx + M]
        ii, jj = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
        R = (gamma ** np.abs(ii - jj)) if gamma > 0 else np.eye(M)
        Sig = np.outer(s, s) * R
        L_cov[idx:idx + M, idx:idx + M] = linalg.cholesky(Sig, lower=True)
        W_blk = np.zeros((M, M), dtype=float)
        W_blk[0, 0] = 1.0 / s[0]
        if M > 1:
            denom = np.sqrt(1.0 - gamma ** 2)
            for j in range(1, M):
                W_blk[j, j] = 1.0 / (s[j] * denom)
                W_blk[j, j - 1] = -gamma / (s[j - 1] * denom)
        W[idx:idx + M, idx:idx + M] = W_blk
        idx += M
    return W, L_cov


def build_templates(lam, block_sizes, coverage, bands, half_widths=None):
    T = {sp: eval_species(lam, sp, bands, half_widths=half_widths) for sp in bands}
    T["const"] = np.ones_like(lam)
    lnl = np.log(lam / 8.0)
    T["haze"] = -lnl / np.std(lnl)
    if coverage == "JOINT":
        off = np.zeros_like(lam)
        off[:block_sizes[0]] = 1.0
        T["offset"] = off
    return T


class SemiNNLSModel:
    """Exact vectorized subset-enumeration semi-NNLS solver (global convex optimum)."""

    def __init__(self, W, T, free_cols, pos_cols):
        self.X_free = (np.column_stack([W @ T[c] for c in free_cols])
                       if free_cols else np.zeros((W.shape[0], 0)))
        self.Q, _ = linalg.qr(self.X_free, mode="economic")
        self.p = len(pos_cols)
        if self.p > 0:
            Xp = np.column_stack([W @ T[c] for c in pos_cols])
            self.Xp_perp = Xp - self.Q @ (self.Q.T @ Xp)
            self.G = self.Xp_perp.T @ self.Xp_perp
            self.subsets = []
            for mask in range(1, 1 << self.p):
                idx = [j for j in range(self.p) if (mask >> j) & 1]
                Gs = self.G[np.ix_(idx, idx)]
                try:
                    Gs_inv = linalg.inv(Gs)
                    self.subsets.append((idx, Gs_inv))
                except linalg.LinAlgError:
                    pass
        else:
            self.Xp_perp = np.zeros((W.shape[0], 0))
            self.subsets = []

    def rss_batch(self, Y):
        Y_perp = Y - self.Q @ (self.Q.T @ Y)
        y_norm2 = np.sum(Y_perp ** 2, axis=0)
        if self.p == 0:
            return y_norm2
        B = self.Xp_perp.T @ Y_perp
        best_red = np.zeros(Y.shape[1], dtype=float)
        for idx, Gs_inv in self.subsets:
            Bs = B[idx, :]
            As = Gs_inv @ Bs
            feas = np.all(As >= -1e-12, axis=0)
            if np.any(feas):
                red = np.sum(Bs * As, axis=0)
                best_red = np.where(feas & (red > best_red), red, best_red)
        return np.maximum(0.0, y_norm2 - best_red)

    def solve_single(self, y):
        y_perp = y - self.Q @ (self.Q.T @ y)
        if self.p == 0:
            return np.array([]), float(np.sum(y_perp ** 2))
        a, rnorm = optimize.nnls(self.Xp_perp, y_perp)
        return a, float(rnorm ** 2)


def binom_ci_pct(hits, n):
    ci = stats.binomtest(int(hits), int(n)).proportion_ci(confidence_level=0.95)
    return float(100.0 * hits / n), float(100.0 * ci.low), float(100.0 * ci.high)


def compute_fisher_block(bands, half_widths_miri=None):
    fisher_table = {}
    collinearity = {}
    extra = {}
    for cov in ["MIRI", "JOINT"]:
        lam, sig, blks = build_grid(cov, n_tr=1.0)
        hw = None
        if half_widths_miri is not None:
            if cov == "MIRI":
                hw = np.full_like(lam, half_widths_miri)
            else:
                hw = np.concatenate([np.full(blks[0], 0.05), np.full(blks[1], half_widths_miri)])
        T = build_templates(lam, blks, cov, bands, half_widths=hw)
        free_flat = ["const", "offset"] if cov == "JOINT" else ["const"]
        abio_cols = (["const", "haze", "offset", "CH4", "CO2", "C2H4", "C2H6"] if cov == "JOINT"
                     else ["const", "haze", "CH4", "C2H4", "C2H6"])
        for gam in [0.0, 0.5]:
            W, _ = build_whitening(sig, blks, gam)

            def proj(v, cols):
                M = np.column_stack([W @ T[k] for k in cols])
                Q, _ = linalg.qr(M, mode="economic")
                return v - Q @ (Q.T @ v)

            g_dms = W @ T["DMS"]
            g_flat = proj(g_dms, free_flat)
            g_abio = proj(g_dms, abio_cols)
            g_dmds = proj(g_dms, abio_cols + ["DMDS"])
            v_dms = proj(W @ T["DMS"], free_flat)
            v_c2h4 = proj(W @ T["C2H4"], free_flat)
            v_dmds = proj(W @ T["DMDS"], free_flat)
            cos_c2h4 = float(np.dot(v_dms, v_c2h4) / (linalg.norm(v_dms) * linalg.norm(v_c2h4)))
            cos_dmds = float(np.dot(v_dms, v_dmds) / (linalg.norm(v_dms) * linalg.norm(v_dmds)))
            fisher_table[f"{cov}_g{gam}"] = {
                "cos_C2H4": cos_c2h4,
                "cos_DMDS": cos_dmds,
                "f_abio": float(np.sum(g_abio ** 2) / np.sum(g_flat ** 2)),
                "f_vs_DMDS": float(np.sum(g_dmds ** 2) / np.sum(g_flat ** 2)),
                "sigma_flat": float(1.0 / linalg.norm(g_flat)),
                "sigma_abio": float(1.0 / linalg.norm(g_abio)),
                "sigma_vs_DMDS": float(1.0 / linalg.norm(g_dmds)),
            }
            if gam == 0.0:
                cols_all = abio_cols + ["DMS"]
                M = np.column_stack([W @ T[k] for k in cols_all])
                Mn = M / np.linalg.norm(M, axis=0, keepdims=True)
                collinearity[cov] = {
                    "cond": float(np.linalg.cond(Mn)),
                    "vif_dms": float(linalg.inv(Mn.T @ Mn)[-1, -1]),
                }
                g_c3h4 = proj(g_dms, abio_cols + ["C3H4"])
                g_ch3sh = proj(g_dms, abio_cols + ["CH3SH"])
                g_both = proj(g_dms, abio_cols + ["C3H4", "CH3SH"])
                extra[cov] = {
                    "sigmas": [float(1.0 / linalg.norm(g_abio)),
                               float(1.0 / linalg.norm(g_c3h4)),
                               float(1.0 / linalg.norm(g_ch3sh)),
                               float(1.0 / linalg.norm(g_both))],
                    "bias_ch3sh": float(100.0 * np.dot(g_abio, W @ T["CH3SH"]) / np.dot(g_abio, g_abio)),
                }
                if cov == "MIRI":
                    g_ch4 = proj(g_dms, ["const", "CH4"])
                    extra["bias_c2h4_analytic"] = float(100.0 * np.dot(g_ch4, W @ T["C2H4"]) / np.dot(g_ch4, g_ch4))
                    m_ch4_dms = SemiNNLSModel(W, T, ["const"], ["CH4", "DMS"])
                    d_test = 2843.0 * T["const"] + 120.0 * T["CH4"] + 100.0 * T["C2H4"]
                    a_t, _ = m_ch4_dms.solve_single(W @ d_test)
                    extra["bias_c2h4_nnls"] = float(a_t[1])

                    mask_win = (lam >= 9.35) & (lam <= 10.65)
                    extra["share_abio_win"] = float(100.0 * np.sum(g_abio[mask_win] ** 2) / np.sum(g_abio ** 2))
                    extra["share_dmds_win"] = float(100.0 * np.sum(g_dmds[mask_win] ** 2) / np.sum(g_dmds ** 2))

                    # Leave-window-out refit Fisher loss (referee Part B check)
                    keep = ~mask_win
                    W_out = W[np.ix_(keep, keep)]
                    M_out = np.column_stack([W_out @ T[k][keep] for k in abio_cols + ["DMDS"]])
                    Q_out, _ = linalg.qr(M_out, mode="economic")
                    gd_out = W_out @ T["DMS"][keep]
                    gp_out = gd_out - Q_out @ (Q_out.T @ gd_out)
                    extra["leave_window_out_dmds_loss_pct"] = float(
                        100.0 * (1.0 - np.sum(gp_out ** 2) / np.sum(g_dmds ** 2))
                    )
    return fisher_table, collinearity, extra


def main():
    t0 = time.time()
    BANDS = load_bands_csv()
    Q_NOM = float(stats.chi2.ppf(0.90, df=1))  # 2.705543454
    Q_3SIG = 9.0
    N_CAL = 3000
    N_NULL = 3000
    N_POW = 2000
    K_WILKS = int(1 + stats.binom.ppf(1.0 - 0.05 / 48.0, N_CAL, 0.95))  # 2886
    A_GRID = [20, 40, 60, 80, 100, 125, 150, 200, 250, 300, 400, 500]

    # 1. Internal checks
    lam_m, sig_m1, blk_m = build_grid("MIRI", n_tr=1.0)
    W_m05, L_m05 = build_whitening(sig_m1, blk_m, 0.5)
    whitening_err = float(np.max(np.abs(W_m05 @ (L_m05 @ L_m05.T) @ W_m05.T - np.eye(len(lam_m)))))
    W_m0, _ = build_whitening(sig_m1, blk_m, 0.0)
    T_m = build_templates(lam_m, blk_m, "MIRI", BANDS)
    m_full = SemiNNLSModel(W_m0, T_m, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    true_d = (2843.0 * T_m["const"] + 25.0 * T_m["haze"] + 120.0 * T_m["CH4"]
              + 60.0 * T_m["C2H4"] + 42.0 * T_m["C2H6"] + 120.0 * T_m["DMS"])
    a_rec, rss_rec = m_full.solve_single(W_m0 @ true_d)
    rec_err = float(np.max(np.abs(a_rec - np.array([120.0, 60.0, 42.0, 120.0]))))
    rng_chk = np.random.default_rng(12345)
    Y_chk = rng_chk.standard_normal((len(lam_m), 200))
    vec_err = float(np.max(np.abs(m_full.rss_batch(Y_chk) - np.array([m_full.solve_single(Y_chk[:, i])[1] for i in range(200)]))))
    assert vec_err < 1e-11
    print(f"[Checks] whitening={whitening_err:.2e}, rec={rec_err:.2e}, vec_nnls={vec_err:.2e}")

    # 2. Analytic Fisher diagnostics (Table 2)
    fisher_table, collinearity, extra = compute_fisher_block(BANDS)
    print(f"[Fisher MIRI g=0] cos_C2H4={fisher_table['MIRI_g0.0']['cos_C2H4']:.4f}, "
          f"cos_DMDS={fisher_table['MIRI_g0.0']['cos_DMDS']:.4f}, "
          f"sigma_abio={fisher_table['MIRI_g0.0']['sigma_abio']:.2f}, "
          f"sigma_vs_DMDS={fisher_table['MIRI_g0.0']['sigma_vs_DMDS']:.2f}")
    print(f"[Fisher win] abio={extra['share_abio_win']:.2f}%, dmds={extra['share_dmds_win']:.2f}%, "
          f"leave-out-loss={extra['leave_window_out_dmds_loss_pct']:.2f}%, "
          f"C2H4_bias={extra['bias_c2h4_analytic']:.2f} ppm")

    # 3. 48-cell parameter bank (SeedSequence 2026112201)
    ss = np.random.SeedSequence(2026112201)
    rng_cal, rng_null, rng_pow, rng_dmds, rng_fcst = [np.random.default_rng(s) for s in ss.spawn(5)]
    Z_cal = {"MIRI": rng_cal.standard_normal((30, N_CAL)), "JOINT": rng_cal.standard_normal((74, N_CAL))}
    Z_null = {"MIRI": rng_null.standard_normal((30, N_NULL)), "JOINT": rng_null.standard_normal((74, N_NULL))}
    Z_pow = {"MIRI": rng_pow.standard_normal((30, N_POW)), "JOINT": rng_pow.standard_normal((74, N_POW))}

    cells = {}
    per_cell_rows = []
    for cov in ["MIRI", "JOINT"]:
        free_flat = ["const", "offset"] if cov == "JOINT" else ["const"]
        free_abio = ["const", "haze", "offset"] if cov == "JOINT" else ["const", "haze"]
        ch4_pos = ["CH4", "CO2"] if cov == "JOINT" else ["CH4"]
        abio_pos = ["CH4", "CO2", "C2H4", "C2H6"] if cov == "JOINT" else ["CH4", "C2H4", "C2H6"]
        for gam in [0.0, 0.5]:
            for n_tr in [1, 3, 6, 12]:
                lam, sig, blks = build_grid(cov, n_tr=n_tr)
                T = build_templates(lam, blks, cov, BANDS)
                W_true, L_true = build_whitening(sig, blks, gam)
                W_white, _ = build_whitening(sig, blks, 0.0)

                m_w_flat0 = SemiNNLSModel(W_white, T, free_flat, [])
                m_w_flat1 = SemiNNLSModel(W_white, T, free_flat, ["DMS"])
                m_w_ch4_0 = SemiNNLSModel(W_white, T, free_flat, ch4_pos)
                m_w_ch4_1 = SemiNNLSModel(W_white, T, free_flat, ch4_pos + ["DMS"])
                m_w_abio0 = SemiNNLSModel(W_white, T, free_abio, abio_pos)
                m_w_abio1 = SemiNNLSModel(W_white, T, free_abio, abio_pos + ["DMS"])
                m_t_abio0 = SemiNNLSModel(W_true, T, free_abio, abio_pos)
                m_t_abio1 = SemiNNLSModel(W_true, T, free_abio, abio_pos + ["DMS"])

                WE_cal_t = W_true @ (L_true @ Z_cal[cov])
                E_null = L_true @ Z_null[cov]
                WE_null_t = W_true @ E_null
                WE_null_w = W_white @ E_null
                WE_pow_t = W_true @ (L_true @ Z_pow[cov])

                for a_abio in [0, 60, 120]:
                    mu_abio = (2843.0 * T["const"] + 25.0 * T["haze"]
                               + 120.0 * T["CH4"] + 90.0 * T["CO2"]
                               + a_abio * T["C2H4"] + 0.7 * a_abio * T["C2H6"])
                    wmu_t = (W_true @ mu_abio)[:, None]
                    wmu_w = (W_white @ mu_abio)[:, None]

                    T_cal = np.maximum(0.0, m_t_abio0.rss_batch(wmu_t + WE_cal_t) - m_t_abio1.rss_batch(wmu_t + WE_cal_t))
                    q_wilks = float(np.sort(T_cal)[K_WILKS - 1])
                    q_eff = max(q_wilks, Q_NOM)

                    Y_nw = wmu_w + WE_null_w
                    Y_nt = wmu_t + WE_null_t
                    T_flat = np.maximum(0.0, m_w_flat0.rss_batch(Y_nw) - m_w_flat1.rss_batch(Y_nw))
                    T_ch4 = np.maximum(0.0, m_w_ch4_0.rss_batch(Y_nw) - m_w_ch4_1.rss_batch(Y_nw))
                    T_uncal = np.maximum(0.0, m_w_abio0.rss_batch(Y_nw) - m_w_abio1.rss_batch(Y_nw))
                    T_cal_eval = np.maximum(0.0, m_t_abio0.rss_batch(Y_nt) - m_t_abio1.rss_batch(Y_nt))

                    hits_cal = int(np.sum(T_cal_eval > q_eff))
                    wdms_t = (W_true @ T["DMS"])[:, None]
                    a90 = 500
                    for a_dms in A_GRID:
                        Y_p = wmu_t + a_dms * wdms_t + WE_pow_t
                        T_p = np.maximum(0.0, m_t_abio0.rss_batch(Y_p) - m_t_abio1.rss_batch(Y_p))
                        if float(np.mean(T_p > q_eff)) >= 0.90:
                            a90 = a_dms
                            break

                    ckey = f"{cov}_{gam}_{n_tr}_{a_abio}"
                    cells[ckey] = {
                        "q_wilks": q_wilks, "q_eff": q_eff,
                        "hits_cal": hits_cal,
                        "far_flat5": float(100.0 * np.mean(T_flat > Q_NOM)),
                        "far_flat3": float(100.0 * np.mean(T_flat > Q_3SIG)),
                        "far_ch4_5": float(100.0 * np.mean(T_ch4 > Q_NOM)),
                        "far_ch4_3": float(100.0 * np.mean(T_ch4 > Q_3SIG)),
                        "far_uncal": float(100.0 * np.mean(T_uncal > Q_NOM)),
                        "far_cal": float(100.0 * hits_cal / N_NULL),
                        "A90": a90,
                    }
                    per_cell_rows.append({
                        "cell": ckey, "coverage": cov, "gamma": gam, "N_tr": n_tr, "A_abio_ppm": a_abio,
                        "q_cal": f"{q_wilks:.4f}", "q_eff": f"{q_eff:.4f}",
                        "null_rejections": hits_cal, "N_null": N_NULL,
                        "far_cal_pct": f"{100.0 * hits_cal / N_NULL:.2f}",
                        "far_uncal_pct": f"{cells[ckey]['far_uncal']:.2f}",
                        "A90_ppm": a90,
                    })

    # Write per_cell_calibration.csv
    with (DATA_DIR / "per_cell_calibration.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_cell_rows[0].keys()))
        w.writeheader()
        w.writerows(per_cell_rows)

    all_far_cal = [v["far_cal"] for v in cells.values()]
    all_red_uncal = [v["far_uncal"] for k, v in cells.items() if "_0.5_" in k]
    print(f"[48-cell] FAR_cal: {min(all_far_cal):.2f}% - {max(all_far_cal):.2f}%; "
          f"all gamma=0.5 uncal range: {min(all_red_uncal):.2f}% - {max(all_red_uncal):.2f}%")

    # 4. K2-18 b Follow-Up Forecast (N_tr = 1..30, nominal cutoffs Q_NOM=2.7055 & Q_3SIG=9.0)
    N_FCST = 2000
    N_TRS = list(range(1, 31))
    Z_fc = {"MIRI": rng_fcst.standard_normal((30, N_FCST)), "JOINT": rng_fcst.standard_normal((74, N_FCST))}
    Z_dm = {"MIRI": rng_dmds.standard_normal((30, N_FCST)), "JOINT": rng_dmds.standard_normal((74, N_FCST))}
    rng_boot = np.random.default_rng(2026112288)

    forecast = {}
    for cov in ["MIRI", "JOINT"]:
        free_flat = ["const", "offset"] if cov == "JOINT" else ["const"]
        free_abio = ["const", "haze", "offset"] if cov == "JOINT" else ["const", "haze"]
        abio_pos = ["CH4", "CO2", "C2H4", "C2H6"] if cov == "JOINT" else ["CH4", "C2H4", "C2H6"]
        for gam in [0.0, 0.5]:
            res = {"n_tr": N_TRS, "flat_3s": [], "abio_5pct": [], "abio_3s": [], "dmds_5pct": []}
            for n_tr in N_TRS:
                lam, sig, blks = build_grid(cov, n_tr=n_tr)
                T = build_templates(lam, blks, cov, BANDS)
                W_t, L_t = build_whitening(sig, blks, gam)
                W_w, _ = build_whitening(sig, blks, 0.0)
                mu_sig = (2843.0 * T["const"] + 25.0 * T["haze"]
                          + 120.0 * T["CH4"] + 90.0 * T["CO2"]
                          + 60.0 * T["C2H4"] + 42.0 * T["C2H6"] + 120.0 * T["DMS"])
                E = L_t @ Z_fc[cov]
                Yw = (W_w @ mu_sig)[:, None] + W_w @ E
                Yt = (W_t @ mu_sig)[:, None] + W_t @ E
                m_f0 = SemiNNLSModel(W_w, T, free_flat, [])
                m_f1 = SemiNNLSModel(W_w, T, free_flat, ["DMS"])
                m_a0 = SemiNNLSModel(W_t, T, free_abio, abio_pos)
                m_a1 = SemiNNLSModel(W_t, T, free_abio, abio_pos + ["DMS"])
                m_d0 = SemiNNLSModel(W_t, T, free_abio, abio_pos + ["DMDS"])
                m_d1 = SemiNNLSModel(W_t, T, free_abio, abio_pos + ["DMDS", "DMS"])

                Tf = np.maximum(0.0, m_f0.rss_batch(Yw) - m_f1.rss_batch(Yw))
                Ta = np.maximum(0.0, m_a0.rss_batch(Yt) - m_a1.rss_batch(Yt))
                Ydm = (W_t @ mu_sig)[:, None] + W_t @ (L_t @ Z_dm[cov])
                Td = np.maximum(0.0, m_d0.rss_batch(Ydm) - m_d1.rss_batch(Ydm))

                res["flat_3s"].append(float(100.0 * np.mean(Tf > Q_3SIG)))
                res["abio_5pct"].append(float(100.0 * np.mean(Ta > Q_NOM)))
                res["abio_3s"].append(float(100.0 * np.mean(Ta > Q_3SIG)))
                res["dmds_5pct"].append(float(100.0 * np.mean(Td > Q_NOM)))
            forecast[f"{cov}_g{gam}"] = res

    # 15 ppm illustrative floor (MIRI, g=0)
    floor_ntrs = [4, 6, 8, 10, 12, 14, 15, 16, 18, 20]
    floor_res = {"n_tr": floor_ntrs, "abio_3s": [], "ci_lo": [], "ci_hi": []}
    for n_tr in floor_ntrs:
        lam, sig, blks = build_grid("MIRI", n_tr=n_tr, floor_ppm=15.0)
        T = build_templates(lam, blks, "MIRI", BANDS)
        W_t, L_t = build_whitening(sig, blks, 0.0)
        mu_sig = (2843.0 * T["const"] + 25.0 * T["haze"]
                  + 120.0 * T["CH4"] + 60.0 * T["C2H4"] + 42.0 * T["C2H6"] + 120.0 * T["DMS"])
        Yt = (W_t @ mu_sig)[:, None] + W_t @ (L_t @ Z_fc["MIRI"])
        m_a0 = SemiNNLSModel(W_t, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
        m_a1 = SemiNNLSModel(W_t, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
        hits = (np.maximum(0.0, m_a0.rss_batch(Yt) - m_a1.rss_batch(Yt)) > Q_3SIG).astype(float)
        p_hat = float(100.0 * np.mean(hits))
        idx_b = rng_boot.integers(0, N_FCST, size=(1000, N_FCST))
        boots = 100.0 * np.mean(hits[idx_b], axis=1)
        floor_res["abio_3s"].append(p_hat)
        floor_res["ci_lo"].append(float(np.percentile(boots, 2.5)))
        floor_res["ci_hi"].append(float(np.percentile(boots, 97.5)))
    forecast["MIRI_g0.0_floor15"] = floor_res

    # Native GO 2722 published error-curve white-noise forecasts (A5!)
    with (DATA_DIR / "go2722_extracted.json").open(encoding="utf-8") as f:
        GO = json.load(f)

    rng_nat = np.random.default_rng(2026113001)
    Z_nat = rng_nat.standard_normal((29, 4000))
    native_forecasts = {}
    for pipe in ["jexores", "jexopipe"]:
        lam_e = np.array(GO[pipe]["lam"])
        hw_e = np.array(GO[pipe]["half_width_um"])
        err_e1 = np.array(GO[pipe]["err_ppm"])
        pipe_out = {}
        for mode, hw_use in [("point", None), ("integrated", hw_e)]:
            Te = build_templates(lam_e, [len(lam_e)], "MIRI", BANDS, half_widths=hw_use)
            W1, _ = build_whitening(err_e1, [len(lam_e)], 0.0)
            M_ab = np.column_stack([W1 @ Te[k] for k in ["const", "haze", "CH4", "C2H4", "C2H6"]])
            Q_ab, _ = linalg.qr(M_ab, mode="economic")
            gp = W1 @ Te["DMS"] - Q_ab @ (Q_ab.T @ (W1 @ Te["DMS"]))
            sig_abio_nat = float(1.0 / linalg.norm(gp))

            p_list, lo_list, hi_list = [], [], []
            for n_tr in range(1, 27):
                sig_n = err_e1 / np.sqrt(n_tr)
                Wn, Ln = build_whitening(sig_n, [len(lam_e)], 0.0)
                mu_n = (2843.0 * Te["const"] + 25.0 * Te["haze"]
                        + 120.0 * Te["CH4"] + 60.0 * Te["C2H4"] + 42.0 * Te["C2H6"] + 120.0 * Te["DMS"])
                Yn = (Wn @ mu_n)[:, None] + Wn @ (Ln @ Z_nat)
                m0 = SemiNNLSModel(Wn, Te, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
                m1 = SemiNNLSModel(Wn, Te, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
                hits = int(np.sum(np.maximum(0.0, m0.rss_batch(Yn) - m1.rss_batch(Yn)) > Q_3SIG))
                p, lo, hi = binom_ci_pct(hits, 4000)
                p_list.append(p); lo_list.append(lo); hi_list.append(hi)
            crossing = next((i + 1 for i, v in enumerate(p_list) if v >= 90.0), None)
            rec = {
                "sigma_abio_1tr": sig_abio_nat,
                "n_tr": list(range(1, 27)),
                "abio_3s": p_list, "ci_lo": lo_list, "ci_hi": hi_list,
                "crossing_90": crossing,
            }
            if mode == "point":
                pipe_out.update(rec)
            else:
                pipe_out["integrated"] = rec
            print(f"[Native {pipe} ({mode})] sigma_abio_1tr={sig_abio_nat:.2f} ppm, 90% 3s crossing={crossing} "
                  f"(at {crossing-1}: {p_list[crossing-2]:.2f}%, at {crossing}: {p_list[crossing-1]:.2f}%)")
        native_forecasts[pipe] = pipe_out

    # Joint +C3H4 +CH3SH: BOTH Fisher formula AND constrained semi-NNLS MC (Part B!)
    joint_extra_fisher = {}
    joint_extra_mc = {}
    rng_je = np.random.default_rng(2026113002)
    Z_je = rng_je.standard_normal((74, 2000))
    for n_tr in range(1, 21):
        lam, sig, blks = build_grid("JOINT", n_tr=n_tr)
        T = build_templates(lam, blks, "JOINT", BANDS)
        W_t, L_t = build_whitening(sig, blks, 0.0)
        cols = ["const", "haze", "offset", "CH4", "CO2", "C2H4", "C2H6", "C3H4", "CH3SH"]
        M = np.column_stack([W_t @ T[k] for k in cols])
        Q, _ = linalg.qr(M, mode="economic")
        gp = W_t @ T["DMS"] - Q @ (Q.T @ (W_t @ T["DMS"]))
        sig_e = float(1.0 / linalg.norm(gp))
        joint_extra_fisher[str(n_tr)] = {"sigma_dms": sig_e, "power_3s_fisher": float(100.0 * stats.norm.cdf(120.0 / sig_e - 3.0))}
        if n_tr in [8, 9, 10, 11, 12, 13, 14]:
            m0 = SemiNNLSModel(W_t, T, ["const", "haze", "offset"], ["CH4", "CO2", "C2H4", "C2H6", "C3H4", "CH3SH"])
            m1 = SemiNNLSModel(W_t, T, ["const", "haze", "offset"], ["CH4", "CO2", "C2H4", "C2H6", "C3H4", "CH3SH", "DMS"])
            mu_e = (2843.0 * T["const"] + 25.0 * T["haze"] + 120.0 * T["CH4"] + 90.0 * T["CO2"]
                    + 60.0 * T["C2H4"] + 42.0 * T["C2H6"] + 120.0 * T["DMS"])
            Ye = (W_t @ mu_e)[:, None] + W_t @ (L_t @ Z_je)
            hits = int(np.sum(np.maximum(0.0, m0.rss_batch(Ye) - m1.rss_batch(Ye)) > Q_3SIG))
            p, lo, hi = binom_ci_pct(hits, 2000)
            joint_extra_mc[str(n_tr)] = {"power_3s_mc": p, "ci_lo": lo, "ci_hi": hi}

    print("[Joint +C3H4+CH3SH] Fisher:", [(n, round(joint_extra_fisher[str(n)]["power_3s_fisher"], 1)) for n in range(9, 14)])
    print("[Joint +C3H4+CH3SH] Constrained MC:", [(n, round(joint_extra_mc[str(n)]["power_3s_mc"], 1)) for n in range(9, 14)])

    # 5. Organosulfur Mixture Curve (N_tr=6, MIRI, g=0, 120 ppm total)
    f_grid = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    lam, sig, blks = build_grid("MIRI", n_tr=6)
    T = build_templates(lam, blks, "MIRI", BANDS)
    W_t, L_t = build_whitening(sig, blks, 0.0)
    m_a0 = SemiNNLSModel(W_t, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    m_a1_dms = SemiNNLSModel(W_t, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    m_dmds0 = SemiNNLSModel(W_t, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMDS"])
    m_both = SemiNNLSModel(W_t, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMDS", "DMS"])
    mix_res = {"f_dmds": f_grid, "dms_above_abio": [], "dms_with_dmds_allowed": [], "dmds_with_dms_allowed": []}
    E_mix = W_t @ (L_t @ Z_dm["MIRI"])
    for f_dm in f_grid:
        mu = (2843.0 * T["const"] + 25.0 * T["haze"]
              + 120.0 * T["CH4"] + 60.0 * T["C2H4"] + 42.0 * T["C2H6"]
              + 120.0 * (1.0 - f_dm) * T["DMS"] + 120.0 * f_dm * T["DMDS"])
        Y = (W_t @ mu)[:, None] + E_mix
        r_a0, r_dms, r_dmds, r_both = m_a0.rss_batch(Y), m_a1_dms.rss_batch(Y), m_dmds0.rss_batch(Y), m_both.rss_batch(Y)
        mix_res["dms_above_abio"].append(float(100.0 * np.mean(np.maximum(0.0, r_a0 - r_dms) > Q_NOM)))
        mix_res["dms_with_dmds_allowed"].append(float(100.0 * np.mean(np.maximum(0.0, r_dmds - r_both) > Q_NOM)))
        mix_res["dmds_with_dms_allowed"].append(float(100.0 * np.mean(np.maximum(0.0, r_dms - r_both) > Q_NOM)))

    # 6. Referee Diagnostics (SeedSequence 2026112299)
    rng_ref = np.random.default_rng(2026112299)
    lam, sig, blks = build_grid("MIRI", n_tr=1)
    T = build_templates(lam, blks, "MIRI", BANDS)
    W_0, L_0 = build_whitening(sig, blks, 0.0)
    m0 = SemiNNLSModel(W_0, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    m1 = SemiNNLSModel(W_0, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    Z_b = rng_ref.standard_normal((30, 3000))
    mu60 = 2843.0 * T["const"] + 25.0 * T["haze"] + 120.0 * T["CH4"] + 60.0 * T["C2H4"] + 42.0 * T["C2H6"]
    Y60 = (W_0 @ mu60)[:, None] + W_0 @ (L_0 @ rng_ref.standard_normal((30, 3000)))
    T60 = np.maximum(0.0, m0.rss_batch(Y60) - m1.rss_batch(Y60))
    q_emp95 = float(np.percentile(T60, 95.0))
    q_w60 = float(np.sort(T60)[K_WILKS - 1])

    sweep_c2 = [0, 30, 60, 120, 200, 300]
    sweep_res = {"a_c2h4": sweep_c2, "q_emp95": q_emp95, "q_w60": q_w60, "far_emp95": [], "far_w60": [], "far_nom": []}
    E_b = W_0 @ (L_0 @ Z_b)
    for ac2 in sweep_c2:
        mu = 2843.0 * T["const"] + 25.0 * T["haze"] + 120.0 * T["CH4"] + ac2 * T["C2H4"] + 0.7 * ac2 * T["C2H6"]
        Ts = np.maximum(0.0, m0.rss_batch((W_0 @ mu)[:, None] + E_b) - m1.rss_batch((W_0 @ mu)[:, None] + E_b))
        sweep_res["far_emp95"].append(float(100.0 * np.mean(Ts > q_emp95)))
        sweep_res["far_w60"].append(float(100.0 * np.mean(Ts > q_w60)))
        sweep_res["far_nom"].append(float(100.0 * np.mean(Ts > Q_NOM)))

    # Off-grid Joint g=0.5 boundary face (C2H4=0, C2H6=120) + referee's extreme face (CH4=C2H6=300, CO2=C2H4=0)
    lam_j, sig_j, blks_j = build_grid("JOINT", n_tr=1)
    T_j = build_templates(lam_j, blks_j, "JOINT", BANDS)
    W_j05, L_j05 = build_whitening(sig_j, blks_j, 0.5)
    mj0 = SemiNNLSModel(W_j05, T_j, ["const", "haze", "offset"], ["CH4", "CO2", "C2H4", "C2H6"])
    mj1 = SemiNNLSModel(W_j05, T_j, ["const", "haze", "offset"], ["CH4", "CO2", "C2H4", "C2H6", "DMS"])
    mu_offgrid = 2843.0 * T_j["const"] + 25.0 * T_j["haze"] + 120.0 * T_j["CH4"] + 90.0 * T_j["CO2"] + 120.0 * T_j["C2H6"]
    Y_og = (W_j05 @ mu_offgrid)[:, None] + W_j05 @ (L_j05 @ rng_ref.standard_normal((74, 30000)))
    T_og = np.maximum(0.0, mj0.rss_batch(Y_og) - mj1.rss_batch(Y_og))
    og_hits = int(np.sum(T_og > Q_NOM))
    og_far, og_lo, og_hi = binom_ci_pct(og_hits, 30000)
    og_q95 = float(np.percentile(T_og, 95.0))
    og_val = []
    for seed_v in [2026112301, 2026112302]:
        rng_v = np.random.default_rng(seed_v)
        Y_v = (W_j05 @ mu_offgrid)[:, None] + W_j05 @ (L_j05 @ rng_v.standard_normal((74, 30000)))
        T_v = np.maximum(0.0, mj0.rss_batch(Y_v) - mj1.rss_batch(Y_v))
        hv = int(np.sum(T_v > 3.0))
        pv, lv, hv_ci = binom_ci_pct(hv, 30000)
        og_val.append({"seed": seed_v, "hits": hv, "N": 30000, "far_pct": pv, "ci_lo": lv, "ci_hi": hv_ci})

    # Extreme face (CH4=C2H6=300, CO2=C2H4=0, N=30k)
    mu_ext = 2843.0 * T_j["const"] + 25.0 * T_j["haze"] + 300.0 * T_j["CH4"] + 300.0 * T_j["C2H6"]
    Y_ext = (W_j05 @ mu_ext)[:, None] + W_j05 @ (L_j05 @ np.random.default_rng(2026113003).standard_normal((74, 30000)))
    T_ext = np.maximum(0.0, mj0.rss_batch(Y_ext) - mj1.rss_batch(Y_ext))
    ext_q3_p, ext_q3_lo, ext_q3_hi = binom_ci_pct(int(np.sum(T_ext > 3.0)), 30000)
    ext_q9_p, ext_q9_lo, ext_q9_hi = binom_ci_pct(int(np.sum(T_ext > 9.0)), 30000)

    # Either-sulfur combined decision FAR check (Joint moderate background, N=10k)
    either_far = {}
    rng_ei = np.random.default_rng(2026113004)
    for gam, ntr_c in [(0.0, 6), (0.5, 12)]:
        lam_e, sig_e, blks_e = build_grid("JOINT", n_tr=ntr_c)
        Te = build_templates(lam_e, blks_e, "JOINT", BANDS)
        We, Le = build_whitening(sig_e, blks_e, gam)
        me0 = SemiNNLSModel(We, Te, ["const", "haze", "offset"], ["CH4", "CO2", "C2H4", "C2H6"])
        me_dms = SemiNNLSModel(We, Te, ["const", "haze", "offset"], ["CH4", "CO2", "C2H4", "C2H6", "DMS"])
        me_dmds = SemiNNLSModel(We, Te, ["const", "haze", "offset"], ["CH4", "CO2", "C2H4", "C2H6", "DMDS"])
        mu_m = (2843.0 * Te["const"] + 25.0 * Te["haze"] + 120.0 * Te["CH4"] + 90.0 * Te["CO2"]
                + 60.0 * Te["C2H4"] + 42.0 * Te["C2H6"])
        Ye = (We @ mu_m)[:, None] + We @ (Le @ rng_ei.standard_normal((74, 10000)))
        r0 = me0.rss_batch(Ye)
        t_max = np.maximum(np.maximum(0.0, r0 - me_dms.rss_batch(Ye)), np.maximum(0.0, r0 - me_dmds.rss_batch(Ye)))
        p_e, lo_e, hi_e = binom_ci_pct(int(np.sum(t_max > Q_NOM)), 10000)
        either_far[f"JOINT_g{gam}_N{ntr_c}"] = {"far_pct": p_e, "ci_lo": lo_e, "ci_hi": hi_e}
    print(f"[Off-grid] C2H4=0,C2H6=120: q_nom={og_far:.2f}%, q=3.0={[round(v['far_pct'],2) for v in og_val]}")
    print(f"[Extreme face CH4=C2H6=300,CO2=C2H4=0] q=3.0: {ext_q3_p:.2f}%, T>9: {ext_q9_p:.3f}%")
    print(f"[Either-sulfur max(T_DMS,T_DMDS) nominal 5% FAR]: {either_far}")

    # Red-noise misspecification (AR 0.3, 0.5, 0.7, GP-SE; N=1500)
    N_RN = 1500
    W_w, _ = build_whitening(sig, blks, 0.0)
    W_05, _ = build_whitening(sig, blks, 0.5)
    mw0 = SemiNNLSModel(W_w, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    mw1 = SemiNNLSModel(W_w, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    m05_0 = SemiNNLSModel(W_05, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    m05_1 = SemiNNLSModel(W_05, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    mu_rn = 2843.0 * T["const"] + 25.0 * T["haze"] + 120.0 * T["CH4"] + 60.0 * T["C2H4"] + 42.0 * T["C2H6"]
    rn_res = {}
    for label, kind, param in [("AR(0.3)", "ar", 0.3), ("AR(0.5)", "ar", 0.5), ("AR(0.7)", "ar", 0.7), ("GP-SE", "gp", (0.35, 0.6))]:
        if kind == "ar":
            _, L_rn = build_whitening(sig, blks, param)
        else:
            ell, rho = param
            dmat = np.abs(lam[:, None] - lam[None, :])
            R_gp = (1.0 - rho) * np.eye(len(lam)) + rho * np.exp(-0.5 * (dmat / ell) ** 2)
            L_rn = linalg.cholesky(np.outer(sig, sig) * R_gp, lower=True)
        D = mu_rn[:, None] + L_rn @ rng_ref.standard_normal((len(lam), N_RN))
        Yw = W_w @ D
        Y05 = W_05 @ D
        Tw = np.maximum(0.0, mw0.rss_batch(Yw) - mw1.rss_batch(Yw))
        T05 = np.maximum(0.0, m05_0.rss_batch(Y05) - m05_1.rss_batch(Y05))
        ghats, T_est = [], np.zeros(N_RN)
        Xp_i = np.column_stack([W_w @ T[c] for c in ["CH4", "C2H4", "C2H6"]])
        for i in range(N_RN):
            y_i = Yw[:, i]
            a_i, _ = mw0.solve_single(y_i)
            r_i = y_i - Xp_i @ a_i
            r_i = r_i - mw0.Q @ (mw0.Q.T @ r_i)
            g_hat = float(np.clip(np.dot(r_i[:-1], r_i[1:]) / np.dot(r_i, r_i), 0.0, 0.85))
            ghats.append(g_hat)
            W_e, _ = build_whitening(sig, blks, g_hat)
            ye = W_e @ D[:, i]
            me0 = SemiNNLSModel(W_e, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
            me1 = SemiNNLSModel(W_e, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
            T_est[i] = max(0.0, me0.solve_single(ye)[1] - me1.solve_single(ye)[1])
        rn_res[label] = {
            "white": float(100.0 * np.mean(Tw > Q_NOM)),
            "fixed05": float(100.0 * np.mean(T05 > Q_NOM)),
            "est_gls": float(100.0 * np.mean(T_est > Q_NOM)),
            "ghat_mean": float(np.mean(ghats)),
            "ghat_std": float(np.std(ghats)),
        }

    # Bin-width sweep
    bw_sigmas, bw_cos = [], []
    for dl in [0.10, 0.20, 0.30, 0.40]:
        for ph in [0.0, 0.2, 0.4, 0.6, 0.8]:
            lm, sm, bm = build_grid("MIRI", dlam_miri=dl, phase=ph, n_tr=1.0)
            Tm = build_templates(lm, bm, "MIRI", BANDS)
            Wm, _ = build_whitening(sm, bm, 0.0)
            M = np.column_stack([Wm @ Tm[k] for k in ["const", "haze", "CH4", "C2H4", "C2H6"]])
            Q, _ = linalg.qr(M, mode="economic")
            gd = Wm @ Tm["DMS"]
            bw_sigmas.append(float(1.0 / linalg.norm(gd - Q @ (Q.T @ gd))))
            c0 = (Wm @ Tm["const"]) / linalg.norm(Wm @ Tm["const"])
            vd = gd - np.dot(c0, gd) * c0
            vdm = (Wm @ Tm["DMDS"]) - np.dot(c0, Wm @ Tm["DMDS"]) * c0
            bw_cos.append(float(np.dot(vd, vdm) / (linalg.norm(vd) * linalg.norm(vdm))))

    # Nonlinear Beer-Lambert masking (calibrated 120 ppm isolated DMS, N=1500)
    nl_cal = {}
    for cov in ["MIRI", "JOINT"]:
        lam_n, sig_n, blks_n = build_grid(cov, n_tr=3)
        Tn = build_templates(lam_n, blks_n, cov, BANDS)
        Wn, Ln = build_whitening(sig_n, blks_n, 0.0)
        free_a = ["const", "haze", "offset"] if cov == "JOINT" else ["const", "haze"]
        pos_a = ["CH4", "CO2", "C2H4", "C2H6"] if cov == "JOINT" else ["CH4", "C2H4", "C2H6"]
        mn0 = SemiNNLSModel(Wn, Tn, free_a, pos_a)
        mn1 = SemiNNLSModel(Wn, Tn, free_a, pos_a + ["DMS"])
        E_n = Wn @ (Ln @ rng_ref.standard_normal((len(lam_n), 1500)))
        mu_lin = (2843.0 * Tn["const"] + 25.0 * Tn["haze"] + 120.0 * Tn["CH4"] + 90.0 * Tn["CO2"]
                  + 60.0 * Tn["C2H4"] + 42.0 * Tn["C2H6"] + 120.0 * Tn["DMS"])
        T_lin = np.maximum(0.0, mn0.rss_batch((Wn @ mu_lin)[:, None] + E_n) - mn1.rss_batch((Wn @ mu_lin)[:, None] + E_n))
        c_ch4 = 1.5 * (np.exp(120.0 / 25.34) - 1.0)
        c_co2 = 1.5 * (np.exp(90.0 / 25.34) - 1.0)
        c_c2h4 = 1.5 * (np.exp(60.0 / 25.34) - 1.0)
        c_c2h6 = 1.5 * (np.exp(42.0 / 25.34) - 1.0)
        c_dms = 1.5 * (np.exp(120.0 / 25.34) - 1.0)
        tau_abio = 1.5 + c_ch4 * Tn["CH4"] + c_co2 * Tn["CO2"] + c_c2h4 * Tn["C2H4"] + c_c2h6 * Tn["C2H6"]
        mu_nl0 = 2843.0 + 25.0 * Tn["haze"] + 25.34 * np.log(tau_abio / 1.5)
        mu_nl1 = 2843.0 + 25.0 * Tn["haze"] + 25.34 * np.log((tau_abio + c_dms * Tn["DMS"]) / 1.5)
        T_nl0 = np.maximum(0.0, mn0.rss_batch((Wn @ mu_nl0)[:, None] + E_n) - mn1.rss_batch((Wn @ mu_nl0)[:, None] + E_n))
        T_nl1 = np.maximum(0.0, mn0.rss_batch((Wn @ mu_nl1)[:, None] + E_n) - mn1.rss_batch((Wn @ mu_nl1)[:, None] + E_n))
        nl_cal[cov] = {
            "lin_power_3s": float(100.0 * np.mean(T_lin > Q_3SIG)),
            "nl_far_5pct": float(100.0 * np.mean(T_nl0 > Q_NOM)),
            "nl_power_3s": float(100.0 * np.mean(T_nl1 > Q_3SIG)),
        }

    # High-N 3-sigma tail check (N=20,000, N_tr=13, MIRI g=0)
    lam_t, sig_t, blks_t = build_grid("MIRI", n_tr=13)
    T_t = build_templates(lam_t, blks_t, "MIRI", BANDS)
    W_t, L_t = build_whitening(sig_t, blks_t, 0.0)
    mt0 = SemiNNLSModel(W_t, T_t, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    mt1 = SemiNNLSModel(W_t, T_t, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    mu_t = 2843.0 * T_t["const"] + 25.0 * T_t["haze"] + 120.0 * T_t["CH4"] + 60.0 * T_t["C2H4"] + 42.0 * T_t["C2H6"]
    Y_tail = (W_t @ mu_t)[:, None] + W_t @ (L_t @ rng_ref.standard_normal((30, 20000)))
    T_tail = np.maximum(0.0, mt0.rss_batch(Y_tail) - mt1.rss_batch(Y_tail))
    tail_hits = int(np.sum(T_tail > Q_3SIG))
    tail_ci = stats.binomtest(tail_hits, 20000).proportion_ci(confidence_level=0.95)
    tail_q = float(np.quantile(T_tail, 1.0 - 0.00135))

    # 7. Fixed 16-point Gauss-Legendre bin integration check (A2: full_width=0.20 -> half_width=0.10)
    f_int, _, _ = compute_fisher_block(BANDS, half_widths_miri=0.10)
    pwr_int = {}
    for n_chk in [12, 13, 14]:
        lam_c, sig_c, blks_c = build_grid("MIRI", n_tr=n_chk)
        W_c, L_c = build_whitening(sig_c, blks_c, 0.0)
        T_c = build_templates(lam_c, blks_c, "MIRI", BANDS, half_widths=np.full_like(lam_c, 0.10))
        mc0 = SemiNNLSModel(W_c, T_c, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
        mc1 = SemiNNLSModel(W_c, T_c, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
        mu_c = (2843.0 * T_c["const"] + 25.0 * T_c["haze"]
                + 120.0 * T_c["CH4"] + 60.0 * T_c["C2H4"] + 42.0 * T_c["C2H6"] + 120.0 * T_c["DMS"])
        Y_c = (W_c @ mu_c)[:, None] + W_c @ (L_c @ Z_fc["MIRI"])
        pwr_int[n_chk] = float(100.0 * np.mean(np.maximum(0.0, mc0.rss_batch(Y_c) - mc1.rss_batch(Y_c)) > Q_3SIG))

    bin_int_out = {
        "method": "16-point Gauss-Legendre average of each Gaussian template over [lambda - 0.10, lambda + 0.10] um (full width 0.20 um), normalized at continuous MIRI peak",
        "full_width_um": 0.20,
        "half_width_um": 0.10,
        "point_sampled": {
            "sigma_abio_ppm": round(fisher_table["MIRI_g0.0"]["sigma_abio"], 4),
            "sigma_vs_dmds_ppm": round(fisher_table["MIRI_g0.0"]["sigma_vs_DMDS"], 4),
            "cos_dms_c2h4": round(fisher_table["MIRI_g0.0"]["cos_C2H4"], 5),
            "cos_dms_dmds": round(fisher_table["MIRI_g0.0"]["cos_DMDS"], 5),
        },
        "bin_integrated": {
            "sigma_abio_ppm": round(f_int["MIRI_g0.0"]["sigma_abio"], 4),
            "sigma_vs_dmds_ppm": round(f_int["MIRI_g0.0"]["sigma_vs_DMDS"], 4),
            "cos_dms_c2h4": round(f_int["MIRI_g0.0"]["cos_C2H4"], 5),
            "cos_dms_dmds": round(f_int["MIRI_g0.0"]["cos_DMDS"], 5),
        },
        "change": {
            "sigma_abio_pct": round(100.0 * (f_int["MIRI_g0.0"]["sigma_abio"] / fisher_table["MIRI_g0.0"]["sigma_abio"] - 1.0), 3),
            "sigma_vs_dmds_pct": round(100.0 * (f_int["MIRI_g0.0"]["sigma_vs_DMDS"] / fisher_table["MIRI_g0.0"]["sigma_vs_DMDS"] - 1.0), 3),
            "power_12_transit_integrated_pct": round(pwr_int[12], 2),
            "power_13_transit_point_pct": round(forecast["MIRI_g0.0"]["abio_3s"][12], 2),
            "power_13_transit_integrated_pct": round(pwr_int[13], 2),
            "power_14_transit_integrated_pct": round(pwr_int[14], 2),
        },
    }
    (DATA_DIR / "bin_integration_check.json").write_text(json.dumps(bin_int_out, indent=2), encoding="utf-8")
    print("[Bin integration 0.20 um full width]:", bin_int_out["change"])

    # 8. Empirical Validation on GO 2722 (point-sampled AND exact OSF measured half-width bin-integrated) + Luque 3 reductions
    emp_res = {}
    emp_res_int = {}
    for pipe in ["jexores", "jexopipe"]:
        lam_e = np.array(GO[pipe]["lam"])
        dep_e = np.array(GO[pipe]["depth_ppm"])
        err_e = np.array(GO[pipe]["err_ppm"])
        hw_nat = np.array(GO[pipe]["half_width_um"])

        for mode_name, hw_use, dest_dict in [("point", None, emp_res), ("integrated", hw_nat, emp_res_int)]:
            Te = build_templates(lam_e, [len(lam_e)], "MIRI", BANDS, half_widths=hw_use)
            for gam in [0.0, 0.5]:
                We, _ = build_whitening(err_e, [len(lam_e)], gam)
                ye = We @ dep_e
                mf0 = SemiNNLSModel(We, Te, ["const"], [])
                mf_dms = SemiNNLSModel(We, Te, ["const"], ["DMS"])
                mf_dmds = SemiNNLSModel(We, Te, ["const"], ["DMDS"])
                ma0 = SemiNNLSModel(We, Te, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
                ma_dms = SemiNNLSModel(We, Te, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
                ma_dmds = SemiNNLSModel(We, Te, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMDS"])
                ma_both = SemiNNLSModel(We, Te, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMDS", "DMS"])

                _, r_f0 = mf0.solve_single(ye)
                _, r_fdms = mf_dms.solve_single(ye)
                _, r_fdmds = mf_dmds.solve_single(ye)
                a_a0, r_a0 = ma0.solve_single(ye)
                _, r_adms = ma_dms.solve_single(ye)
                _, r_admds = ma_dmds.solve_single(ye)
                _, r_aboth = ma_both.solve_single(ye)

                n_active = int(np.sum(a_a0 > 1e-9))
                dof_eff = len(lam_e) - 2 - n_active
                dest_dict[f"{pipe}_g{gam}"] = {
                    "flat_chi2": r_f0, "flat_chi2_red": r_f0 / (len(lam_e) - 1),
                    "abio_chi2": r_a0, "abio_chi2_red": r_a0 / dof_eff,
                    "abio_chi2_per_N": r_a0 / len(lam_e),
                    "abio_dof_eff": dof_eff, "abio_active_species": n_active,
                    "T_flat_DMS": max(0.0, r_f0 - r_fdms),
                    "T_flat_DMDS": max(0.0, r_f0 - r_fdmds),
                    "T_abio_DMS": max(0.0, r_a0 - r_adms),
                    "T_abio_DMDS": max(0.0, r_a0 - r_admds),
                    "T_DMDS_DMS": max(0.0, r_admds - r_aboth),
                }

    luque_out = luque_mod.run_all(BANDS)

    # Write five_reduction_check.csv directly from computed results (exact consistency!)
    five_rows = [
        {"reduction": "JExoRES", "T_abio_to_DMS_white": f"{emp_res['jexores_g0.0']['T_abio_DMS']:.3f}",
         "T_abio_to_DMDS_white": f"{emp_res['jexores_g0.0']['T_abio_DMDS']:.3f}",
         "T_abio_to_DMS_g05": f"{emp_res['jexores_g0.5']['T_abio_DMS']:.3f}",
         "T_abio_to_DMDS_g05": f"{emp_res['jexores_g0.5']['T_abio_DMDS']:.3f}",
         "source": "Table 6, this work (OSF GO 2722)"},
        {"reduction": "JexoPipe", "T_abio_to_DMS_white": f"{emp_res['jexopipe_g0.0']['T_abio_DMS']:.3f}",
         "T_abio_to_DMDS_white": f"{emp_res['jexopipe_g0.0']['T_abio_DMDS']:.3f}",
         "T_abio_to_DMS_g05": f"{emp_res['jexopipe_g0.5']['T_abio_DMS']:.3f}",
         "T_abio_to_DMDS_g05": f"{emp_res['jexopipe_g0.5']['T_abio_DMDS']:.3f}",
         "source": "Table 6, this work (OSF GO 2722)"},
    ]
    for nm, disp in [("Eureka", "Eureka!"), ("exoTEDRF", "exoTEDRF"), ("SPARTA", "SPARTA")]:
        r0 = luque_out["reductions"][nm]
        r5 = luque_out["reductions_g05"][nm]
        five_rows.append({
            "reduction": disp,
            "T_abio_to_DMS_white": f"{r0['T_abio_to_DMS']:.3f}",
            "T_abio_to_DMDS_white": f"{r0['T_abio_to_DMDS']:.3f}",
            "T_abio_to_DMS_g05": f"{r5['T_abio_to_DMS']:.3f}",
            "T_abio_to_DMDS_g05": f"{r5['T_abio_to_DMDS']:.3f}",
            "source": "code/fit_luque_reductions.py (Zenodo 15685551)",
        })
    with (DATA_DIR / "five_reduction_check.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(five_rows[0].keys()))
        w.writeheader()
        w.writerows(five_rows)

    print("\n[Empirical 5-reduction summary (full S2 monomer basis)]")
    for r in five_rows:
        print(f"  {r['reduction']:10s}: white DMS={r['T_abio_to_DMS_white']} DMDS={r['T_abio_to_DMDS_white']} | "
              f"g=0.5 DMS={r['T_abio_to_DMS_g05']} DMDS={r['T_abio_to_DMDS_g05']}")
    print(f"  [Native bin-integrated GO 2722 g=0] JExoRES DMS={emp_res_int['jexores_g0.0']['T_abio_DMS']:.3f}, "
          f"JexoPipe DMS={emp_res_int['jexopipe_g0.0']['T_abio_DMS']:.3f}")

    # Print forecast crossings cleanly
    print("\n[K2-18 b Forecast — 90% crossings (full S2 monomer basis)]")
    crossings = {}
    for k in ["MIRI_g0.0", "MIRI_g0.5", "JOINT_g0.0", "JOINT_g0.5"]:
        r = forecast[k]
        def c90(arr):
            for idx, v in enumerate(arr):
                if v >= 90.0:
                    return {"n": idx + 1, "p_at_n": round(v, 2), "p_prev": round(arr[idx - 1], 2) if idx > 0 else 0.0}
            return {"n": None}
        crossings[k] = {m: c90(r[m]) for m in ["flat_3s", "abio_5pct", "abio_3s", "dmds_5pct"]}
        print(f"  {k:10s}: flat3s={crossings[k]['flat_3s']['n']} abio5%={crossings[k]['abio_5pct']['n']} "
              f"abio3s={crossings[k]['abio_3s']['n']} ({crossings[k]['abio_3s']['p_prev']}->{crossings[k]['abio_3s']['p_at_n']}%) "
              f"dmds5%={crossings[k]['dmds_5pct']['n']}")

    # Save complete monomer_results.json
    out = {
        "revision": "Revision 10 (full Kuipers et al. 2026 SI Table S2 monomer basis)",
        "checks": {"whitening_err": whitening_err, "rec_err": rec_err, "rss_rec": rss_rec, "vec_err": vec_err},
        "collinearity": collinearity,
        "fisher": fisher_table,
        "bias_c2h4_miri_g0": extra["bias_c2h4_analytic"],
        "bias_c2h4_nnls": extra["bias_c2h4_nnls"],
        "fisher_win_share": {
            "abio": extra["share_abio_win"],
            "dmds": extra["share_dmds_win"],
            "leave_window_out_dmds_loss_pct": extra["leave_window_out_dmds_loss_pct"],
        },
        "extra_confounders": {
            "miri": extra["MIRI"]["sigmas"],
            "joint": extra["JOINT"]["sigmas"],
            "bias_ch3sh_miri": extra["MIRI"]["bias_ch3sh"],
            "bias_ch3sh_joint": extra["JOINT"]["bias_ch3sh"],
            "joint_extra_fisher": joint_extra_fisher,
            "joint_extra_mc": joint_extra_mc,
        },
        "cells": cells,
        "all_far_cal_range": [min(all_far_cal), max(all_far_cal)],
        "all_red_uncal_range": [min(all_red_uncal), max(all_red_uncal)],
        "forecast": forecast,
        "forecast_crossings": crossings,
        "native_error_forecasts": native_forecasts,
        "mixture": mix_res,
        "boundary_sweep": sweep_res,
        "offgrid_boundary": {
            "hits": og_hits, "N": 30000, "far_pct": og_far, "ci_lo": og_lo, "ci_hi": og_hi,
            "q95": og_q95, "validation_q3": og_val,
            "extreme_face_CH4_C2H6_300": {
                "q3_far_pct": ext_q3_p, "q3_ci": [ext_q3_lo, ext_q3_hi],
                "q9_far_pct": ext_q9_p, "q9_ci": [ext_q9_lo, ext_q9_hi],
            },
        },
        "either_sulfur_far": either_far,
        "red_noise": rn_res,
        "bin_width": {"sigma_min": min(bw_sigmas), "sigma_max": max(bw_sigmas),
                      "cos_min": min(bw_cos), "cos_max": max(bw_cos)},
        "bin_integration": bin_int_out,
        "nonlinear": nl_cal,
        "tail_check": {
            "hits": tail_hits, "N": 20000, "n_tr": 13,
            "far": tail_hits / 20000.0, "ci_lo": tail_ci.low, "ci_hi": tail_ci.high, "q99865": tail_q,
        },
        "empirical": emp_res,
        "empirical_integrated": emp_res_int,
        "luque": luque_out,
        "runtime_sec": time.time() - t0,
    }
    (DATA_DIR / "monomer_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {time.time() - t0:.2f}s! Wrote all JSON/CSV outputs to {DATA_DIR}")


if __name__ == "__main__":
    main()
