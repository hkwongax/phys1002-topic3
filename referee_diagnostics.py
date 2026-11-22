#!/usr/bin/env python3
"""
PHYS1002 Referee-Driven Stress Tests & Additional Diagnostics
Directly addresses all 5 Major Comments and 3 Minor Comments from the
independent simulated ApJ Referee Report:

1. Unknown/estimated red-noise gamma_hat (profile-GLS) + GP-kernel misspecification.
2. Bin-width (0.10, 0.20, 0.30, 0.40 um) & sub-bin phase-shift sweep + nonlinear
   Beer-Lambert curve-of-growth / CH4 opacity-masking stress test.
3. Composite-null supremum FAR sweep across A_abio in [0, 300] ppm (boundary vs.
   interior) + Wilks buffer (k=2886) vs. empirical 95% quantile (k=2850).
4. Expanded confounder test (C3H4 propyne & CH3SH methanethiol) + DMS/DMDS
   mixture curve (f_DMDS in [0, 1]) and bidirectional cross-confusion.
5. Systematic noise floor (15 ppm) on K2-18 b transit forecast + 1000-replicate
   paired bootstrap 95% CIs + VIF/condition-number collinearity diagnostics +
   N_cal=20,000 3-sigma tail calibration check.
"""

import json
import os
import time
import numpy as np
from scipy import linalg, optimize, stats

from simulate_biosig import (
    BANDS, DELTA_D_1H_PPM,
    build_design_matrices, build_whitening, get_sigma_vec,
    make_model_matrices, batch_semi_nnls_rss, compute_analytic_diagnostics,
    eval_species,
)

OUT_DIR = "/working_dir/c_dd546e2241708c2f/research/results"
os.makedirs(OUT_DIR, exist_ok=True)

# Additional photochemical confounders from Welbanks et al. (2025/2026) & Hu et al. (2025)
EXTRA_BANDS = {
    "C3H4": [
        (3.01, 0.11, 0.65),   # C-H stretch
        (6.90, 0.28, 0.70),   # CH3 deformation -> overlaps 7 um
        (10.70, 0.40, 1.00),  # C-C / CH bend -> overlaps 10.5 um
    ],
    "CH3SH": [
        (3.40, 0.14, 0.75),   # C-H stretch -> overlaps DMS/DMDS 3.4 um
        (7.50, 0.28, 0.85),   # CH3/CSH bend -> overlaps 7.6 um
        (9.35, 0.32, 1.00),   # CH3 rock -> near DMS 9.66 um!
    ],
}


def eval_extra_species(lam, name):
    y = np.zeros_like(lam, dtype=float)
    for c, w, amp in EXTRA_BANDS[name]:
        y += amp * np.exp(-0.5 * ((lam - c) / w) ** 2)
    miri_grid = np.linspace(6.0, 12.0, 601)
    ym = sum(amp * np.exp(-0.5 * ((miri_grid - c) / w) ** 2) for c, w, amp in EXTRA_BANDS[name])
    return y / np.max(ym)


def gen_ar1_noise(rng, n_trials, sig_vec, is_miri, gamma):
    n = len(sig_vec)
    Z = rng.standard_normal((n, n_trials))
    if gamma == 0.0:
        return sig_vec[:, None] * Z
    E = np.zeros_like(Z)
    for mask in [~is_miri, is_miri]:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        s = np.sqrt(1.0 - gamma ** 2)
        E[idx[0], :] = Z[idx[0], :]
        for pos in range(1, len(idx)):
            E[idx[pos], :] = gamma * E[idx[pos - 1], :] + s * Z[idx[pos], :]
    return sig_vec[:, None] * E


def gen_gp_noise(rng, n_trials, lam, sig_vec, is_miri, ell_um=0.35, rho_gp=0.6):
    """Squared-exponential GP correlated noise within each instrument segment."""
    n = len(lam)
    Cov = np.zeros((n, n))
    for mask in [~is_miri, is_miri]:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        dl = lam[idx][:, None] - lam[idx][None, :]
        K = (1.0 - rho_gp) * np.eye(len(idx)) + rho_gp * np.exp(-0.5 * (dl / ell_um) ** 2)
        Cov[np.ix_(idx, idx)] = np.outer(sig_vec[idx], sig_vec[idx]) * K
    L = linalg.cholesky(Cov + 1e-12 * np.eye(n), lower=True)
    return L @ rng.standard_normal((n, n_trials))


def run_referee_diagnostics():
    t0 = time.time()
    ss = np.random.SeedSequence(2026112299)
    rng1, rng2, rng3, rng4, rng5 = [np.random.default_rng(s) for s in ss.spawn(5)]
    results = {}

    # -----------------------------------------------------------------------
    # R1. Unknown/Estimated gamma_hat (Profile-GLS) & GP-Kernel Misspecification
    # -----------------------------------------------------------------------
    print("[R1] Running unknown-gamma_hat & GP-kernel misspecification test...")
    des_m = build_design_matrices("MIRI")
    T_m = des_m["templates"]
    sig_m = get_sigma_vec(des_m, n_tr_miri=1.0)
    is_m = des_m["is_miri"]
    s_abio_m = 120.0 * T_m["CH4"] + 25.0 * T_m["haze"] + 60.0 * T_m["C2H4"] + 42.0 * T_m["C2H6"]

    N_R1 = 1500
    Q_NOM_05 = float(stats.chi2.isf(0.10, df=1))
    W_0 = build_whitening(sig_m, is_m, gamma=0.0)
    W_05 = build_whitening(sig_m, is_m, gamma=0.5)

    Xf_0, Xp_0 = make_model_matrices(des_m, W_0, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    _, Xp_01 = make_model_matrices(des_m, W_0, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    Xf_05, Xp_05 = make_model_matrices(des_m, W_05, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    _, Xp_051 = make_model_matrices(des_m, W_05, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])

    # Calibrate oracle AR(1) gamma=0.5 cutoff on 2000 draws
    E_cal05 = gen_ar1_noise(rng1, 2000, sig_m, is_m, gamma=0.5)
    Y_cal05 = W_05 @ (s_abio_m[:, None] + E_cal05)
    q_oracle_05 = float(np.quantile(np.maximum(0.0,
        batch_semi_nnls_rss(Xf_05, Xp_05, Y_cal05) -
        batch_semi_nnls_rss(Xf_05, Xp_051, Y_cal05)), 0.95))

    def eval_estimated_gamma_gls(E_mat):
        """Two-stage GLS: fit null with W_0, estimate lag-1 autocorr gamma_hat (clipped [0,0.85]), refit."""
        Y0 = W_0 @ (s_abio_m[:, None] + E_mat)
        # Get residuals from null model (unconstrained projection for fast lag-1 estimate)
        X_all = np.column_stack([Xf_0, Xp_0])
        Q_all, _ = linalg.qr(X_all, mode="economic")
        R0 = Y0 - Q_all @ (Q_all.T @ Y0)
        # Lag-1 autocorrelation per trial
        num = np.sum(R0[:-1, :] * R0[1:, :], axis=0)
        den = np.sum(R0 ** 2, axis=0)
        g_hats = np.clip(num / np.maximum(den, 1e-12), 0.0, 0.85)
        T_vals = np.empty(E_mat.shape[1])
        for i in range(E_mat.shape[1]):
            Wi = build_whitening(sig_m, is_m, gamma=float(g_hats[i]))
            Xfi, Xp0i = make_model_matrices(des_m, Wi, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
            _, Xp1i = make_model_matrices(des_m, Wi, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
            yi = (Wi @ (s_abio_m + E_mat[:, i]))[:, None]
            r0 = batch_semi_nnls_rss(Xfi, Xp0i, yi)[0]
            r1 = batch_semi_nnls_rss(Xfi, Xp1i, yi)[0]
            T_vals[i] = max(0.0, r0 - r1)
        return T_vals, float(np.mean(g_hats)), float(np.std(g_hats))

    r1_table = []
    for label, E_test in [
        ("AR1_g0.3", gen_ar1_noise(rng1, N_R1, sig_m, is_m, 0.3)),
        ("AR1_g0.5", gen_ar1_noise(rng1, N_R1, sig_m, is_m, 0.5)),
        ("AR1_g0.7", gen_ar1_noise(rng1, N_R1, sig_m, is_m, 0.7)),
        ("GP_SE_ell0.35", gen_gp_noise(rng1, N_R1, des_m["lam"], sig_m, is_m, ell_um=0.35, rho_gp=0.6)),
    ]:
        Yw = W_0 @ (s_abio_m[:, None] + E_test)
        Tw = np.maximum(0.0, batch_semi_nnls_rss(Xf_0, Xp_0, Yw) - batch_semi_nnls_rss(Xf_0, Xp_01, Yw))
        Yo = W_05 @ (s_abio_m[:, None] + E_test)
        To = np.maximum(0.0, batch_semi_nnls_rss(Xf_05, Xp_05, Yo) - batch_semi_nnls_rss(Xf_05, Xp_051, Yo))
        T_gls, mean_gh, std_gh = eval_estimated_gamma_gls(E_test)
        r1_table.append({
            "noise_model": label,
            "far_white_nom05": float(np.mean(Tw > Q_NOM_05)),
            "far_fixed_g05_cal": float(np.mean(To > q_oracle_05)),
            "far_est_gls_nom05": float(np.mean(T_gls > Q_NOM_05)),
            "far_est_gls_cal05": float(np.mean(T_gls > q_oracle_05)),
            "mean_gamma_hat": round(mean_gh, 3),
            "std_gamma_hat": round(std_gh, 3),
        })
    results["R1_covariance_misspec"] = r1_table

    # -----------------------------------------------------------------------
    # R2. Bin-Width / Phase Sweep + Nonlinear Curve-of-Growth Stress Test
    # -----------------------------------------------------------------------
    print("[R2] Running bin-width/phase sweep and nonlinear curve-of-growth test...")
    bin_sweep = []
    for dlam in [0.10, 0.20, 0.30, 0.40]:
        cos_c2h4_list, cos_dmds_list, sig_abio_list, sig_dmds_list = [], [], [], []
        for phase in np.linspace(0.0, 0.8 * dlam, 5):
            # Shift MIRI bin centers by phase
            des_b = build_design_matrices("MIRI", dlam_miri=dlam)
            lam_sh = np.arange(6.0 + 0.5 * dlam + phase, 12.0, dlam)
            des_b["lam"] = lam_sh
            des_b["is_miri"] = np.ones_like(lam_sh, dtype=bool)
            x = (lam_sh - 6.0) / 6.0
            sig_sh = 75.0 * np.exp(1.35 * (x ** 1.35)) * np.sqrt(0.20 / dlam)
            des_b["sig_miri_1tr"] = sig_sh
            ln_l = np.log(lam_sh / 8.0)
            des_b["templates"] = {sp: eval_species(lam_sh, sp) for sp in BANDS}
            des_b["templates"]["const"] = np.ones_like(lam_sh)
            des_b["templates"]["haze"] = -ln_l / np.std(ln_l)
            Wb = build_whitening(sig_sh, des_b["is_miri"], gamma=0.0)
            diag_b = compute_analytic_diagnostics(des_b, Wb)
            cos_c2h4_list.append(diag_b["cos_DMS_C2H4"])
            cos_dmds_list.append(diag_b["cos_DMS_DMDS"])
            sig_abio_list.append(diag_b["sigma_A_abio_ppm"])
            sig_dmds_list.append(diag_b["sigma_A_vs_dmds_ppm"])
        bin_sweep.append({
            "dlam_um": dlam,
            "n_bins": int(len(lam_sh)),
            "cos_DMS_C2H4_mean": round(float(np.mean(cos_c2h4_list)), 4),
            "cos_DMS_C2H4_range": [round(float(np.min(cos_c2h4_list)), 4), round(float(np.max(cos_c2h4_list)), 4)],
            "cos_DMS_DMDS_mean": round(float(np.mean(cos_dmds_list)), 4),
            "sig_abio_mean_ppm": round(float(np.mean(sig_abio_list)), 2),
            "sig_abio_range_ppm": [round(float(np.min(sig_abio_list)), 2), round(float(np.max(sig_abio_list)), 2)],
            "sig_dmds_mean_ppm": round(float(np.mean(sig_dmds_list)), 2),
        })

    # Nonlinear Beer-Lambert curve-of-growth + cloud deck proxy test:
    # True spectrum: Delta D(lam) = Delta_D_H * ln(1 + sum_m c_m * template_m(lam))
    # truncated by a gray cloud deck at tau_cloud = 0.4, tested on JOINT vs MIRI
    nl_results = []
    for cov in ["MIRI", "JOINT"]:
        des = build_design_matrices(cov)
        T = des["templates"]
        is_j = (cov == "JOINT")
        sig = get_sigma_vec(des, n_tr_miri=3.0)
        W = build_whitening(sig, des["is_miri"], gamma=0.0)
        free_abio = ["const", "haze"] + (["inst_offset"] if is_j else [])
        pos_abio = ["CH4", "CO2", "C2H4", "C2H6"] if is_j else ["CH4", "C2H4", "C2H6"]
        Xf, Xp0 = make_model_matrices(des, W, free_abio, pos_abio)
        _, Xp1 = make_model_matrices(des, W, free_abio, pos_abio + ["DMS"])

        # Optical depth proxy: strong CH4 (c=80 -> ~111 ppm) + CO2 (c=40) + C2H4 (c=15) + C2H6 (c=10) + cloud
        tau_abio = 0.4 + 80.0 * T["CH4"] + 40.0 * T["CO2"] + 15.0 * T["C2H4"] + 10.0 * T["C2H6"]
        s_nl_null = DELTA_D_1H_PPM * np.log(1.0 + tau_abio)
        # Add DMS with optical depth c_DMS = 25 (in isolation ~82 ppm, but masked by CH4 at 3.4 & 7.6 um!)
        s_nl_dms = DELTA_D_1H_PPM * np.log(1.0 + tau_abio + 25.0 * T["DMS"])
        # Linear equivalent isolated DMS amplitude
        dms_eff_amp = float(np.max(s_nl_dms - s_nl_null))

        E_nl = gen_ar1_noise(rng2, 1500, sig, des["is_miri"], 0.0)
        Y_nl0 = W @ (s_nl_null[:, None] + E_nl)
        Y_nl1 = W @ (s_nl_dms[:, None] + E_nl)
        T_nl0 = np.maximum(0.0, batch_semi_nnls_rss(Xf, Xp0, Y_nl0) - batch_semi_nnls_rss(Xf, Xp1, Y_nl0))
        T_nl1 = np.maximum(0.0, batch_semi_nnls_rss(Xf, Xp0, Y_nl1) - batch_semi_nnls_rss(Xf, Xp1, Y_nl1))
        # Compare against linear additive spectrum with same peak DMS amplitude
        s_lin_dms = s_nl_null + dms_eff_amp * T["DMS"]
        Y_lin1 = W @ (s_lin_dms[:, None] + E_nl)
        T_lin1 = np.maximum(0.0, batch_semi_nnls_rss(Xf, Xp0, Y_lin1) - batch_semi_nnls_rss(Xf, Xp1, Y_lin1))

        nl_results.append({
            "coverage": cov,
            "n_tr": 3,
            "dms_masked_peak_ppm": round(dms_eff_amp, 1),
            "far_nl_null_nom05": float(np.mean(T_nl0 > Q_NOM_05)),
            "pow_nl_masked_nom05": float(np.mean(T_nl1 > Q_NOM_05)),
            "pow_linear_same_peak_nom05": float(np.mean(T_lin1 > Q_NOM_05)),
        })
    results["R2_bin_sweep"] = bin_sweep
    results["R2_nonlinear_masking"] = nl_results

    # -----------------------------------------------------------------------
    # R3. Composite-Null Boundary Supremum FAR Sweep & Wilks Buffer Cost
    # -----------------------------------------------------------------------
    print("[R3] Running composite-null boundary FAR sweep (0 to 300 ppm)...")
    E_r3 = gen_ar1_noise(rng3, 3000, sig_m, is_m, 0.0)
    # Use calibrated Wilks cutoff from A_abio=60 ppm (N_cal=3000, k=2886) vs empirical 95% (k=2850)
    E_r3_cal = gen_ar1_noise(rng3, 3000, sig_m, is_m, 0.0)
    Y_r3c = W_0 @ (s_abio_m[:, None] + E_r3_cal)
    T_r3c = np.sort(np.maximum(0.0, batch_semi_nnls_rss(Xf_0, Xp_0, Y_r3c) - batch_semi_nnls_rss(Xf_0, Xp_01, Y_r3c)))
    q_wilks = float(T_r3c[2886 - 1])
    q_emp95 = float(T_r3c[2850 - 1])

    boundary_sweep = []
    for a_c2h4, a_c2h6, a_ch4 in [
        (0, 0, 0), (0, 0, 120), (30, 20, 120), (60, 42, 120),
        (120, 84, 120), (200, 140, 120), (300, 210, 120)
    ]:
        s_b = a_ch4 * T_m["CH4"] + 25.0 * T_m["haze"] + a_c2h4 * T_m["C2H4"] + a_c2h6 * T_m["C2H6"]
        Yb = W_0 @ (s_b[:, None] + E_r3)
        Tb = np.maximum(0.0, batch_semi_nnls_rss(Xf_0, Xp_0, Yb) - batch_semi_nnls_rss(Xf_0, Xp_01, Yb))
        boundary_sweep.append({
            "a_c2h4": a_c2h4, "a_c2h6": a_c2h6, "a_ch4": a_ch4,
            "far_wilks": float(np.mean(Tb > q_wilks)),
            "far_emp95": float(np.mean(Tb > q_emp95)),
            "far_nom05": float(np.mean(Tb > Q_NOM_05)),
        })
    results["R3_boundary_sweep"] = {
        "q_wilks": round(q_wilks, 4),
        "q_emp95": round(q_emp95, 4),
        "q_nom05": round(Q_NOM_05, 4),
        "sweep": boundary_sweep,
    }

    # -----------------------------------------------------------------------
    # R4. Expanded Confounders (C3H4, CH3SH) & DMS+DMDS Mixture Curve
    # -----------------------------------------------------------------------
    print("[R4] Running C3H4/CH3SH omission test & DMS+DMDS mixture curve...")
    extra_conf = []
    for cov in ["MIRI", "JOINT"]:
        des = build_design_matrices(cov)
        T = des["templates"]
        T["C3H4"] = eval_extra_species(des["lam"], "C3H4")
        T["CH3SH"] = eval_extra_species(des["lam"], "CH3SH")
        is_j = (cov == "JOINT")
        sig = get_sigma_vec(des, n_tr_miri=1.0)
        W = build_whitening(sig, des["is_miri"], gamma=0.0)
        free_abio = ["const", "haze"] + (["inst_offset"] if is_j else [])
        pos_base = ["CH4", "CO2", "C2H4", "C2H6"] if is_j else ["CH4", "C2H4", "C2H6"]

        # Measure 1-sigma DMS uncertainty before vs after adding C3H4 and CH3SH
        def sigma_dms_for(pos_list):
            M = np.column_stack([W @ T[k] for k in free_abio + pos_list])
            Q, _ = linalg.qr(M, mode="economic")
            g = W @ T["DMS"]
            g_perp = g - Q @ (Q.T @ g)
            return float(1.0 / linalg.norm(g_perp)), g_perp

        s_base, g_base = sigma_dms_for(pos_base)
        s_plus_c3h4, _ = sigma_dms_for(pos_base + ["C3H4"])
        s_plus_ch3sh, _ = sigma_dms_for(pos_base + ["CH3SH"])
        s_plus_both, _ = sigma_dms_for(pos_base + ["C3H4", "CH3SH"])

        # Apparent DMS bias from 100 ppm omitted C3H4 or CH3SH under base abiotic null
        bias_c3h4 = 100.0 * float(np.dot(g_base, W @ T["C3H4"])) / float(np.dot(g_base, g_base))
        bias_ch3sh = 100.0 * float(np.dot(g_base, W @ T["CH3SH"])) / float(np.dot(g_base, g_base))

        extra_conf.append({
            "coverage": cov,
            "sig_base_ppm": round(s_base, 2),
            "sig_plus_C3H4_ppm": round(s_plus_c3h4, 2),
            "sig_plus_CH3SH_ppm": round(s_plus_ch3sh, 2),
            "sig_plus_both_ppm": round(s_plus_both, 2),
            "transit_inflation_factor_both": round((s_plus_both / s_base) ** 2, 2),
            "bias_DMS_from_100ppm_C3H4": round(bias_c3h4, 1),
            "bias_DMS_from_100ppm_CH3SH": round(bias_ch3sh, 1),
        })

    # DMS + DMDS mixture curve (f_DMDS in [0, 1], total = 120 ppm, N_tr = 6 MIRI, gamma=0)
    sig_m6 = get_sigma_vec(des_m, n_tr_miri=6.0)
    W_m6 = build_whitening(sig_m6, is_m, gamma=0.0)
    Xf6, Xp6_ab = make_model_matrices(des_m, W_m6, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    _, Xp6_dms = make_model_matrices(des_m, W_m6, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    _, Xp6_dmds = make_model_matrices(des_m, W_m6, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMDS"])
    _, Xp6_both = make_model_matrices(des_m, W_m6, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS", "DMDS"])

    E_mix = gen_ar1_noise(rng4, 2000, sig_m6, is_m, 0.0)
    # Calibrate DMS-over-DMDS and DMDS-over-DMS cutoffs
    Y_c1 = W_m6 @ ((s_abio_m + 120.0 * T_m["DMDS"])[:, None] + E_mix)
    q_dms_over_dmds = float(np.quantile(np.maximum(0.0,
        batch_semi_nnls_rss(Xf6, Xp6_dmds, Y_c1) - batch_semi_nnls_rss(Xf6, Xp6_both, Y_c1)), 0.95))
    Y_c2 = W_m6 @ ((s_abio_m + 120.0 * T_m["DMS"])[:, None] + E_mix)
    q_dmds_over_dms = float(np.quantile(np.maximum(0.0,
        batch_semi_nnls_rss(Xf6, Xp6_dms, Y_c2) - batch_semi_nnls_rss(Xf6, Xp6_both, Y_c2)), 0.95))
    Y_c0 = W_m6 @ (s_abio_m[:, None] + E_mix)
    q_det6 = float(np.quantile(np.maximum(0.0,
        batch_semi_nnls_rss(Xf6, Xp6_ab, Y_c0) - batch_semi_nnls_rss(Xf6, Xp6_dms, Y_c0)), 0.95))

    E_mix_eval = gen_ar1_noise(rng4, 2000, sig_m6, is_m, 0.0)
    mix_curve = []
    for f_dmds in [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]:
        s_mix = s_abio_m + 120.0 * ((1.0 - f_dmds) * T_m["DMS"] + f_dmds * T_m["DMDS"])
        Ym = W_m6 @ (s_mix[:, None] + E_mix_eval)
        r_ab = batch_semi_nnls_rss(Xf6, Xp6_ab, Ym)
        r_dms = batch_semi_nnls_rss(Xf6, Xp6_dms, Ym)
        r_dmds = batch_semi_nnls_rss(Xf6, Xp6_dmds, Ym)
        r_both = batch_semi_nnls_rss(Xf6, Xp6_both, Ym)
        mix_curve.append({
            "f_dmds": f_dmds,
            "pow_dms_above_abio": float(np.mean((r_ab - r_dms) > q_det6)),
            "pow_dms_over_dmds": float(np.mean((r_dmds - r_both) > q_dms_over_dmds)),
            "pow_dmds_over_dms": float(np.mean((r_dms - r_both) > q_dmds_over_dms)),
            "pref_dms_lt_dmds": float(np.mean(r_dms < r_dmds)),
        })
    results["R4_extra_confounders"] = extra_conf
    results["R4_dms_dmds_mixture_Ntr6"] = mix_curve

    # -----------------------------------------------------------------------
    # R5. Noise Floor (15 ppm) + Bootstrap 95% CIs + VIF + High-N 3-sigma Tail
    # -----------------------------------------------------------------------
    print("[R5] Running noise floor, bootstrap CIs, VIF, and N_cal=20,000 3-sigma tail check...")
    # VIF & condition number of whitened design matrix
    vif_report = {}
    for cov in ["MIRI", "JOINT"]:
        des = build_design_matrices(cov)
        T = des["templates"]
        is_j = (cov == "JOINT")
        sig = get_sigma_vec(des, 1.0)
        W = build_whitening(sig, des["is_miri"], 0.0)
        cols = (["const", "haze", "inst_offset", "CH4", "CO2", "C2H4", "C2H6", "DMS"]
                if is_j else ["const", "haze", "CH4", "C2H4", "C2H6", "DMS"])
        X = np.column_stack([W @ T[k] for k in cols])
        # Normalize columns to unit norm for correlation matrix & VIF
        Xn = X / linalg.norm(X, axis=0, keepdims=True)
        C_inv = linalg.inv(Xn.T @ Xn)
        vifs = {k: round(float(C_inv[i, i]), 2) for i, k in enumerate(cols)}
        vif_report[cov] = {
            "cond_number_norm": round(float(np.linalg.cond(Xn)), 2),
            "vifs": vifs,
        }

    # High-N (20,000) exact 3-sigma tail calibration check (MIRI, N_tr=10, gamma=0)
    # One-sided 3-sigma alpha = 0.00135 -> 50/50 mixture chi2_1 quantile = 9.000
    sig_m10 = get_sigma_vec(des_m, 10.0)
    W_m10 = build_whitening(sig_m10, is_m, 0.0)
    Xf10, Xp10_0 = make_model_matrices(des_m, W_m10, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    _, Xp10_1 = make_model_matrices(des_m, W_m10, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    E_20k = gen_ar1_noise(rng5, 20000, sig_m10, is_m, 0.0)
    Y_20k = W_m10 @ (s_abio_m[:, None] + E_20k)
    T_20k = np.maximum(0.0, batch_semi_nnls_rss(Xf10, Xp10_0, Y_20k) - batch_semi_nnls_rss(Xf10, Xp10_1, Y_20k))
    tail_check = {
        "n_cal_tail": 20000,
        "empirical_far_at_T9": float(np.mean(T_20k > 9.0)),
        "exact_onesided_3sig_alpha": 0.00135,
        "empirical_q_99865": round(float(np.quantile(T_20k, 1.0 - 0.00135)), 3),
    }

    # Systematic noise floor (15 ppm) impact on K2-18 b 3-sigma composite-abiotic power (MIRI, gamma=0)
    floor_test = []
    for n_tr in [4, 6, 10, 12, 16, 20]:
        sig_nf = np.sqrt((des_m["sig_miri_1tr"] ** 2) / n_tr + 15.0 ** 2)
        W_nf = build_whitening(sig_nf, is_m, 0.0)
        Xfn, Xp0n = make_model_matrices(des_m, W_nf, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
        _, Xp1n = make_model_matrices(des_m, W_nf, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
        E_nf = gen_ar1_noise(rng5, 2000, sig_nf, is_m, 0.0)
        Y_nf = W_nf @ ((s_abio_m + 120.0 * T_m["DMS"])[:, None] + E_nf)
        T_nf = np.maximum(0.0, batch_semi_nnls_rss(Xfn, Xp0n, Y_nf) - batch_semi_nnls_rss(Xfn, Xp1n, Y_nf))
        # Bootstrap 95% CI on power (1000 replicates)
        ind = (T_nf > 9.0).astype(float)
        boot_p = np.mean(ind[rng5.integers(0, len(ind), size=(1000, len(ind)))], axis=1)
        floor_test.append({
            "n_tr": n_tr,
            "pow_3sig_15ppm_floor": round(float(np.mean(ind)), 4),
            "ci95": [round(float(np.quantile(boot_p, 0.025)), 4), round(float(np.quantile(boot_p, 0.975)), 4)],
        })

    results["R5_vif"] = vif_report
    results["R5_tail_3sig_check"] = tail_check
    results["R5_noise_floor_15ppm"] = floor_test
    results["runtime_sec"] = round(time.time() - t0, 2)

    out_path = os.path.join(OUT_DIR, "referee_diagnostics.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nReferee diagnostics done in {results['runtime_sec']} s -> {out_path}")
    print("\n--- R1: COVARIANCE MISSPECIFICATION & ESTIMATED GAMMA_HAT ---")
    for row in r1_table:
        print(" ", row)
    print("\n--- R2: BIN WIDTH SWEEP ---")
    for row in bin_sweep:
        print(" ", row)
    print("\n--- R2: NONLINEAR CURVE-OF-GROWTH MASKING ---")
    for row in nl_results:
        print(" ", row)
    print("\n--- R3: COMPOSITE-NULL BOUNDARY SWEEP ---")
    print("  cutoffs:", {k: results["R3_boundary_sweep"][k] for k in ["q_wilks", "q_emp95", "q_nom05"]})
    for row in boundary_sweep:
        print(" ", row)
    print("\n--- R4: EXTRA CONFOUNDERS (C3H4, CH3SH) ---")
    for row in extra_conf:
        print(" ", row)
    print("\n--- R4: DMS+DMDS MIXTURE CURVE (N_tr=6) ---")
    for row in mix_curve:
        print(" ", row)
    print("\n--- R5: VIF, 3-SIGMA TAIL & 15-PPM FLOOR ---")
    print("  VIF:", vif_report)
    print("  3sig tail:", tail_check)
    for row in floor_test:
        print(" ", row)


if __name__ == "__main__":
    run_referee_diagnostics()
