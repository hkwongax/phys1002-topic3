#!/usr/bin/env python3
"""
PHYS1002 Research Simulation Pipeline:
Abiotic Confounder Degeneracy, DMS vs. DMDS Discrimination, and Calibrated
Biosignature Detection in JWST Transmission Spectra (with K2-18 b Case Study).

Implements:
1. Physically grounded 0.8-12 um transmission-spectrum basis (CH4, CO2, C2H4,
   C2H6, haze continuum, DMS, DMDS) anchored to FELIX 2026 / HITRAN IR bands
   and K2-18 b JWST MIRI/LRS + NIRISS/NIRSpec noise profiles.
2. Exact analytic Fisher / projected-confounder bias & cosine-similarity
   diagnostics (unconstrained) vs. exact physical non-negative least-squares
   (NNLS) profile-likelihood ratio statistics.
3. Three independent random streams (calibration N=3000, null evaluation N=3000,
   held-out power evaluation N=2000) via NumPy SeedSequence across a 48-cell
   parameter bank (N_tr x A_abio x coverage x noise correlation).
4. DMS vs. DMDS discrimination & cross-confusion matrix, plus wavelength-
   resolved Fisher information density.
5. K2-18 b follow-up transit forecast (1 to 30 MIRI transits, testing the
   published 16-24 hr / 3-4 transit claim).
6. Internal mathematical & numerical validation checks.
"""

import json
import os
import time
import numpy as np
from scipy import linalg, optimize, stats

OUT_DIR = "/working_dir/c_dd546e2241708c2f/research/results"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Physical Parameters (K2-18 b) & Wavelength Grids
# ---------------------------------------------------------------------------
# K2-18 b physical constants (Benneke et al. 2019; Cloutier et al. 2019;
# Madhusudhan et al. 2025)
R_P_EARTH = 2.610       # Earth radii
M_P_EARTH = 8.63        # Earth masses
RP_OVER_RS = 0.05332    # Madhusudhan et al. 2025 JExoRES
T_EQ = 255.0            # K
MU_H2 = 2.3             # amu (H2-dominated)
R_E = 6.371e6           # m
M_E = 5.972e24          # kg
G_CONST = 6.67430e-11   # SI
K_B = 1.380649e-23      # J/K
AMU = 1.660539e-27      # kg

R_P_M = R_P_EARTH * R_E
M_P_KG = M_P_EARTH * M_E
G_SURF = G_CONST * M_P_KG / (R_P_M ** 2)        # ~12.42 m/s^2
H_SCALE = K_B * T_EQ / (MU_H2 * AMU * G_SURF)   # ~74.1 km
R_S_M = R_P_M / RP_OVER_RS
DEPTH_BASE_PPM = (RP_OVER_RS ** 2) * 1e6         # ~2843 ppm
DELTA_D_1H_PPM = (2.0 * R_P_M * H_SCALE / (R_S_M ** 2)) * 1e6  # ~25.4 ppm per scale height


def make_grids(dlam_miri=0.20, dlam_nir=0.10):
    """Return NIR (0.8-5.2 um) and MIRI/LRS (6.0-12.0 um) bin centers."""
    lam_nir = np.arange(0.85, 5.20, dlam_nir)
    lam_miri = np.arange(6.0 + 0.5 * dlam_miri, 12.0, dlam_miri)
    return lam_nir, lam_miri


def miri_sigma_1tr(lam_miri, dlam_miri=0.20):
    """
    Realistic 1-transit JWST MIRI/LRS per-bin transit-depth uncertainty (ppm)
    for K2-18 b (GO 2722, 5.85 hr/transit, nominal 0.20 um bins):
    ~75 ppm at 6 um, ~105 ppm at 8 um, ~165 ppm at 10 um, ~290 ppm at 12 um.
    Scales as sqrt(0.20 / dlam_miri) with bin width.
    """
    x = (lam_miri - 6.0) / 6.0  # 0 at 6 um, 1 at 12 um
    sig_020 = 75.0 * np.exp(1.35 * (x ** 1.35))
    return sig_020 * np.sqrt(0.20 / dlam_miri)


def nir_sigma_baseline(lam_nir, dlam_nir=0.10):
    """
    Realistic combined JWST NIRISS/SOSS + NIRSpec/G395H baseline uncertainty
    for K2-18 b (0.8-5.2 um): ~25 ppm around 1.5-3.5 um, rising slightly at
    band edges (0.8 um and 5.0 um) to ~45 ppm at 0.10 um bins.
    """
    sig = 26.0 + 18.0 * ((lam_nir - 2.6) / 2.6) ** 2
    return sig * np.sqrt(0.10 / dlam_nir)


# ---------------------------------------------------------------------------
# 2. Molecular Absorption Templates (Physically Anchored to IR Bands)
# ---------------------------------------------------------------------------
# Each band is a tuple: (center_um, sigma_um, relative_weight)
# Anchored to FELIX 2026 (Kuipers et al. 2026, J. Phys. Chem. A 130, 5564)
# for DMS & DMDS, and HITRAN / arXiv:2512.16421 for CH4, CO2, C2H4, C2H6.
BANDS = {
    "CH4": [
        (1.15, 0.06, 0.35),
        (1.40, 0.08, 0.50),
        (1.68, 0.09, 0.65),
        (2.30, 0.12, 0.85),
        (3.32, 0.16, 1.00),
        (7.66, 0.38, 0.80),   # nu4 bending (1306 cm^-1)
    ],
    "CO2": [
        (2.00, 0.06, 0.35),
        (2.75, 0.08, 0.60),
        (4.30, 0.14, 1.00),   # strong 4.3 um nu3 band
    ],
    "C2H4": [
        (3.22, 0.12, 0.45),   # C-H stretch
        (6.92, 0.26, 0.65),   # nu12 CH2 scissor (1444 cm^-1) -> overlaps DMS/DMDS 7 um
        (10.53, 0.42, 1.00),  # nu7 CH2 wag (950 cm^-1) -> overlaps DMDS 10.44 & DMS 10.22
    ],
    "C2H6": [
        (3.35, 0.13, 0.70),   # C-H stretch
        (6.82, 0.25, 0.85),   # nu6/nu8 CH3 bend (1468 cm^-1) -> overlaps DMS/DMDS 7 um
        (12.17, 0.48, 1.00),  # nu9 CH3 rock (822 cm^-1) -> red edge of MIRI
    ],
    "DMS": [
        (3.42, 0.15, 0.75),   # C-H stretch (2854-2980 cm^-1)
        (6.99, 0.26, 1.00),   # CH3 bend (1431 cm^-1)
        (7.58, 0.24, 0.55),   # CH3 sym bend (1310-1330 cm^-1)
        (9.66, 0.28, 0.82),   # CH3 rock (1035 cm^-1) -> key DMS discriminant!
        (10.22, 0.30, 0.78),  # CH3 rock (978 cm^-1)
    ],
    "DMDS": [
        (3.44, 0.15, 0.70),   # C-H stretch (2827-2985 cm^-1)
        (7.01, 0.26, 1.00),   # CH3 bend (1418-1433 cm^-1)
        (7.68, 0.24, 0.50),   # CH3 sym bend (1302 cm^-1)
        (10.44, 0.34, 0.85),  # CH3 rock (958 cm^-1) -> shifted redward vs DMS 9.66!
    ],
}


def eval_species(lam, species, normalize_miri=True):
    """Evaluate unit-peak transmission template on wavelength grid lam (um)."""
    y = np.zeros_like(lam, dtype=float)
    for c, w, amp in BANDS[species]:
        y += amp * np.exp(-0.5 * ((lam - c) / w) ** 2)
    if normalize_miri:
        # Normalize so peak value in 6-12 um (or overall for CO2) is 1.0
        miri_grid = np.linspace(6.0, 12.0, 601)
        ym = np.zeros_like(miri_grid)
        for c, w, amp in BANDS[species]:
            ym += amp * np.exp(-0.5 * ((miri_grid - c) / w) ** 2)
        scale = np.max(ym) if np.max(ym) > 0.05 else np.max(
            sum(amp * np.exp(-0.5 * ((np.linspace(0.8, 12.0, 1121) - c) / w) ** 2)
                for c, w, amp in BANDS[species])
        )
        y /= scale
    return y


def build_design_matrices(coverage="MIRI", dlam_miri=0.20, dlam_nir=0.10):
    """
    Build wavelength grid, 1-transit baseline sigma, and species templates.
    Returns dict with lam, sig_base, is_miri, templates.
    """
    lam_nir, lam_miri = make_grids(dlam_miri, dlam_nir)
    if coverage == "MIRI":
        lam = lam_miri
        is_miri = np.ones_like(lam, dtype=bool)
        sig_nir = np.array([])
        sig_miri = miri_sigma_1tr(lam_miri, dlam_miri)
    elif coverage == "JOINT":
        lam = np.concatenate([lam_nir, lam_miri])
        is_miri = np.concatenate([np.zeros_like(lam_nir, dtype=bool),
                                  np.ones_like(lam_miri, dtype=bool)])
        sig_nir = nir_sigma_baseline(lam_nir, dlam_nir)
        sig_miri = miri_sigma_1tr(lam_miri, dlam_miri)
    else:
        raise ValueError(f"Unknown coverage: {coverage}")

    # Continuum / haze basis: constant offset + centered log-wavelength slope
    # plus free NIR-MIRI instrument offset when coverage == "JOINT"
    ln_lam = np.log(lam / 8.0)
    haze_slope = -ln_lam / np.std(ln_lam)  # positive = stronger short-lambda haze slope

    templates = {sp: eval_species(lam, sp) for sp in BANDS}
    templates["const"] = np.ones_like(lam)
    templates["haze"] = haze_slope
    if coverage == "JOINT":
        templates["inst_offset"] = is_miri.astype(float)

    return {
        "lam": lam,
        "is_miri": is_miri,
        "sig_nir": sig_nir,
        "sig_miri_1tr": sig_miri,
        "templates": templates,
    }


def build_whitening(sig_vec, is_miri, gamma=0.0):
    """
    Construct whitening matrix W such that W @ Cov @ W.T = I, where
    Cov = diag(sig) @ R(gamma) @ diag(sig), and R(gamma) is AR(1) with
    correlation gamma applied within each instrument segment (NIR and MIRI
    are independent instruments).
    """
    n = len(sig_vec)
    W = np.zeros((n, n), dtype=float)

    def fill_block(idx):
        m = len(idx)
        if m == 0:
            return
        if gamma == 0.0:
            for k in idx:
                W[k, k] = 1.0 / sig_vec[k]
        else:
            # Exact AR(1) Cholesky whitening on standardized residuals
            inv_s = 1.0 / np.sqrt(1.0 - gamma ** 2)
            W[idx[0], idx[0]] = 1.0 / sig_vec[idx[0]]
            for pos in range(1, m):
                k = idx[pos]
                kp = idx[pos - 1]
                W[k, k] = inv_s / sig_vec[k]
                W[k, kp] = -gamma * inv_s / sig_vec[kp]

    nir_idx = np.where(~is_miri)[0]
    miri_idx = np.where(is_miri)[0]
    fill_block(nir_idx)
    fill_block(miri_idx)
    return W


def get_sigma_vec(design, n_tr_miri, n_tr_nir=1.0):
    """Return per-bin sigma vector for given MIRI transits (NIR fixed at baseline)."""
    if len(design["sig_nir"]) == 0:
        return design["sig_miri_1tr"] / np.sqrt(n_tr_miri)
    return np.concatenate([
        design["sig_nir"] / np.sqrt(n_tr_nir),
        design["sig_miri_1tr"] / np.sqrt(n_tr_miri),
    ])


# ---------------------------------------------------------------------------
# 3. Exact Non-Negative & Unconstrained Profile-Likelihood Solvers
# ---------------------------------------------------------------------------
def fit_semi_nnls(X_free, X_pos, y):
    """
    Minimize ||y - X_free @ beta_free - X_pos @ beta_pos||_2^2 subject to
    beta_pos >= 0 (physical molecular absorption) and beta_free unconstrained
    (baseline transit depth, haze slope, instrument offset).
    Uses exact orthogonal projection of X_free followed by Lawson-Hanson NNLS.
    """
    if X_free.shape[1] > 0:
        Q, _ = linalg.qr(X_free, mode="economic")
        y_perp = y - Q @ (Q.T @ y)
        if X_pos.shape[1] == 0:
            return float(np.dot(y_perp, y_perp)), np.array([])
        Xp_perp = X_pos - Q @ (Q.T @ X_pos)
    else:
        y_perp = y
        if X_pos.shape[1] == 0:
            return float(np.dot(y_perp, y_perp)), np.array([])
        Xp_perp = X_pos

    beta_pos, rnorm = optimize.nnls(Xp_perp, y_perp)
    return float(rnorm ** 2), beta_pos


def batch_semi_nnls_rss(X_free, X_pos, Y):
    """
    Vectorized / fast loop over columns of Y (shape n_bins x n_trials).
    Returns RSS array of length n_trials.
    """
    n_trials = Y.shape[1]
    if X_free.shape[1] > 0:
        Q, _ = linalg.qr(X_free, mode="economic")
        Y_perp = Y - Q @ (Q.T @ Y)
        if X_pos.shape[1] == 0:
            return np.sum(Y_perp ** 2, axis=0)
        Xp_perp = X_pos - Q @ (Q.T @ X_pos)
    else:
        Y_perp = Y
        if X_pos.shape[1] == 0:
            return np.sum(Y_perp ** 2, axis=0)
        Xp_perp = X_pos

    # Fast path for 1 non-negative column (exact closed-form!)
    if Xp_perp.shape[1] == 1:
        v = Xp_perp[:, 0]
        vv = float(np.dot(v, v))
        if vv <= 1e-18:
            return np.sum(Y_perp ** 2, axis=0)
        proj = np.maximum(0.0, (v @ Y_perp) / vv)
        return np.sum(Y_perp ** 2, axis=0) - vv * (proj ** 2)

    rss = np.empty(n_trials, dtype=float)
    for i in range(n_trials):
        _, rnorm = optimize.nnls(Xp_perp, Y_perp[:, i])
        rss[i] = rnorm ** 2
    return rss


def make_model_matrices(design, W, free_names, pos_names):
    """Return whitened (X_free, X_pos) matrices."""
    T = design["templates"]
    n = len(design["lam"])
    X_free = np.column_stack([T[k] for k in free_names]) if free_names else np.zeros((n, 0))
    X_pos = np.column_stack([T[k] for k in pos_names]) if pos_names else np.zeros((n, 0))
    return W @ X_free, W @ X_pos


# ---------------------------------------------------------------------------
# 4. Analytic Fisher / Projected-Bias & Distinguishability Diagnostics
# ---------------------------------------------------------------------------
def compute_analytic_diagnostics(design, W):
    """
    Compute exact unconstrained Fisher diagnostics:
    - Projected effective norm ||g_perp|| of DMS orthogonal to:
        (a) flat-line, (b) CH4+CO2+const, (c) full abiotic subspace
        (CH4+CO2+C2H4+C2H6+const+haze[+inst_offset]), (d) abiotic + DMDS.
    - Cosine similarity cos(theta) between DMS and C2H4, C2H6, DMDS, and
      the full abiotic subspace.
    - Exact projected bias Delta A_DMS induced by 100 ppm of C2H4 or C2H6
      under naive null models.
    - Wavelength-resolved Fisher information density for DMS vs. abiotic
      and DMS vs. DMDS.
    """
    T = design["templates"]
    is_joint = len(design["sig_nir"]) > 0
    free_base = ["const", "haze"] + (["inst_offset"] if is_joint else [])
    abio_species = ["CH4", "CO2", "C2H4", "C2H6"] if is_joint else ["CH4", "C2H4", "C2H6"]

    g_dms = W @ T["DMS"]
    g_dmds = W @ T["DMDS"]
    g_c2h4 = W @ T["C2H4"]
    g_c2h6 = W @ T["C2H6"]

    def project_perp(vec, col_names):
        M = np.column_stack([W @ T[k] for k in col_names])
        Q, _ = linalg.qr(M, mode="economic")
        return vec - Q @ (Q.T @ vec)

    # Subtract constant (and inst_offset if joint) before pairwise cosine
    c_cols = ["const"] + (["inst_offset"] if is_joint else [])
    g_dms_c = project_perp(g_dms, c_cols)
    g_dmds_c = project_perp(g_dmds, c_cols)
    g_c2h4_c = project_perp(g_c2h4, c_cols)
    g_c2h6_c = project_perp(g_c2h6, c_cols)

    def cos_sim(u, v):
        return float(np.dot(u, v) / (linalg.norm(u) * linalg.norm(v)))

    g_dms_perp_flat = project_perp(g_dms, c_cols)
    g_dms_perp_ch4 = project_perp(g_dms, c_cols + (["CH4", "CO2"] if is_joint else ["CH4"]))
    g_dms_perp_abio = project_perp(g_dms, free_base + abio_species)
    g_dms_perp_abio_dmds = project_perp(g_dms, free_base + abio_species + ["DMDS"])
    g_dmds_perp_abio_dms = project_perp(g_dmds, free_base + abio_species + ["DMS"])

    # Fractional Fisher information retained after projecting out confounders
    info_flat = float(np.dot(g_dms_perp_flat, g_dms_perp_flat))
    info_ch4 = float(np.dot(g_dms_perp_ch4, g_dms_perp_ch4))
    info_abio = float(np.dot(g_dms_perp_abio, g_dms_perp_abio))
    info_vs_dmds = float(np.dot(g_dms_perp_abio_dmds, g_dms_perp_abio_dmds))

    # Projected bias (ppm of apparent DMS per 100 ppm of C2H4 or C2H6) under CH4-only null
    bias_c2h4_per100 = 100.0 * float(np.dot(g_dms_perp_ch4, g_c2h4)) / info_ch4
    bias_c2h6_per100 = 100.0 * float(np.dot(g_dms_perp_ch4, g_c2h6)) / info_ch4
    bias_dmds_per100 = 100.0 * float(np.dot(g_dms_perp_abio, g_dmds)) / info_abio

    # Local 1-sigma amplitude uncertainty (ppm)
    sigma_A_flat = 1.0 / np.sqrt(info_flat)
    sigma_A_abio = 1.0 / np.sqrt(info_abio)
    sigma_A_vs_dmds = 1.0 / np.sqrt(info_vs_dmds)

    # Wavelength-resolved Fisher information density (elementwise squared entries)
    fish_density_abio = g_dms_perp_abio ** 2
    fish_density_dmds = g_dms_perp_abio_dmds ** 2

    return {
        "cos_DMS_C2H4": cos_sim(g_dms_c, g_c2h4_c),
        "cos_DMS_C2H6": cos_sim(g_dms_c, g_c2h6_c),
        "cos_DMS_DMDS": cos_sim(g_dms_c, g_dmds_c),
        "cos_DMDS_C2H4": cos_sim(g_dmds_c, g_c2h4_c),
        "info_retained_abio_frac": info_abio / info_flat,
        "info_retained_vs_dmds_frac": info_vs_dmds / info_flat,
        "bias_DMS_from_100ppm_C2H4_under_CH4null": bias_c2h4_per100,
        "bias_DMS_from_100ppm_C2H6_under_CH4null": bias_c2h6_per100,
        "bias_DMS_from_100ppm_DMDS_under_abionull": bias_dmds_per100,
        "sigma_A_flat_ppm": sigma_A_flat,
        "sigma_A_abio_ppm": sigma_A_abio,
        "sigma_A_vs_dmds_ppm": sigma_A_vs_dmds,
        "fish_density_abio": fish_density_abio.tolist(),
        "fish_density_dmds": fish_density_dmds.tolist(),
    }


# ---------------------------------------------------------------------------
# 5. Finite-Sample Order-Statistic Calibration (Wilks Tolerance Bound)
# ---------------------------------------------------------------------------
def wilks_order_rank(N, alpha=0.05, eta=0.05, H=48):
    """
    Order-statistic rank k (1-indexed) such that
    Pr[Bin(N, 1 - alpha) >= k] <= eta / H.
    Ensures >= (1 - eta) simultaneous confidence across H cells that
    each calibrated false-alarm probability <= alpha.
    """
    # Find smallest k such that survival function P(Bin(N, 1-alpha) >= k) <= eta/H
    target = eta / H
    # binom.sf(k - 1, N, 1 - alpha) = P(X >= k)
    k = int(stats.binom.isf(target, N, 1.0 - alpha)) + 1
    while stats.binom.sf(k - 1, N, 1.0 - alpha) > target and k < N:
        k += 1
    return min(k, N)


# ---------------------------------------------------------------------------
# 6. Main Parameter-Bank Simulation (48 Cells, 3 Independent Streams)
# ---------------------------------------------------------------------------
def run_main_experiment():
    t0 = time.time()
    print("Starting PHYS1002 Exoplanet Biosignature Simulation Pipeline...")

    # Independent random streams via SeedSequence
    master_ss = np.random.SeedSequence(2026112201)
    ss_cal, ss_null, ss_pow, ss_dmds, ss_k218 = master_ss.spawn(5)
    rng_cal = np.random.default_rng(ss_cal)
    rng_null = np.random.default_rng(ss_null)
    rng_pow = np.random.default_rng(ss_pow)
    rng_dmds = np.random.default_rng(ss_dmds)
    rng_k218 = np.random.default_rng(ss_k218)

    N_CAL = 3000
    N_NULL = 3000
    N_POW = 2000

    # Parameter bank: 4 x 3 x 2 x 2 = 48 cells
    N_TR_GRID = [1, 3, 6, 12]
    A_ABIO_GRID = [0.0, 60.0, 120.0]   # C2H4 & C2H6 confounder amplitude (ppm)
    COVERAGES = ["MIRI", "JOINT"]
    GAMMAS = [0.0, 0.5]

    # DMS injection amplitude grid (ppm) for power curve & A_90 crossing
    A_DMS_GRID = [20, 40, 60, 80, 100, 125, 150, 200, 250, 300, 400, 500]

    # Base noise draws (standard normal innovations, shared across cells for pairing)
    designs = {cov: build_design_matrices(cov) for cov in COVERAGES}
    max_n = max(len(designs[c]["lam"]) for c in COVERAGES)

    Z_cal_all = rng_cal.standard_normal((max_n, N_CAL))
    Z_null_all = rng_null.standard_normal((max_n, N_NULL))
    Z_pow_all = rng_pow.standard_normal((max_n, N_POW))

    # Wilks tolerance rank over 48 cells (alpha=0.05, eta=0.05)
    k_wilks = wilks_order_rank(N_CAL, alpha=0.05, eta=0.05, H=48)
    print(f"Wilks tolerance rank for N_CAL={N_CAL}, H=48: k={k_wilks} "
          f"(quantile={k_wilks/N_CAL:.4f})")

    # Nominal chi2_1 / half-chi2 cutoffs for 5% one-sided (A_DMS >= 0):
    # Under regular boundary null (50/50 mixture of 0 and chi2_1),
    # P(T > q) = 0.5 * P(chi2_1 > q) = 0.05 => q = chi2.isf(0.10, 1) = 2.7055
    # Standard 3-sigma threshold = 9.0 (two-sided) or 7.74 (one-sided).
    Q_NOM_05 = float(stats.chi2.isf(0.10, df=1))  # 2.70554
    Q_NOM_3SIG = 9.0

    # Fixed abiotic background (K2-18 b-like CH4 + CO2 + modest haze)
    A_CH4_BG = 120.0   # ppm (strong CH4 ~1% in K2-18 b)
    A_CO2_BG = 90.0    # ppm (CO2 ~1% in NIRSpec 4.3 um)
    A_HAZE_BG = 25.0   # ppm haze slope

    def make_noise_from_Z(Z_full, n_bins, is_miri, sig_vec, gamma):
        """Transform iid N(0,1) innovations into correlated noise with Cov."""
        Z = Z_full[:n_bins, :]
        if gamma == 0.0:
            return sig_vec[:, None] * Z
        # Stationary AR(1) independently per instrument segment
        E = np.zeros_like(Z)
        for seg_mask in [~is_miri, is_miri]:
            idx = np.where(seg_mask)[0]
            if len(idx) == 0:
                continue
            s_ar = np.sqrt(1.0 - gamma ** 2)
            E[idx[0], :] = Z[idx[0], :]
            for pos in range(1, len(idx)):
                E[idx[pos], :] = gamma * E[idx[pos - 1], :] + s_ar * Z[idx[pos], :]
        return sig_vec[:, None] * E

    bank_results = []
    analytic_summary = {}

    for cov in COVERAGES:
        des = designs[cov]
        T = des["templates"]
        n_bins = len(des["lam"])
        is_miri = des["is_miri"]
        is_joint = (cov == "JOINT")

        free_flat = ["const"] + (["inst_offset"] if is_joint else [])
        free_abio = ["const", "haze"] + (["inst_offset"] if is_joint else [])
        pos_ch4 = ["CH4", "CO2"] if is_joint else ["CH4"]
        pos_abio = ["CH4", "CO2", "C2H4", "C2H6"] if is_joint else ["CH4", "C2H4", "C2H6"]

        # Analytic diagnostics at N_tr = 1 for both gamma=0 and gamma=0.5
        for gamma in GAMMAS:
            sig1 = get_sigma_vec(des, n_tr_miri=1.0)
            W1 = build_whitening(sig1, is_miri, gamma=gamma)
            analytic_summary[f"{cov}_g{gamma}"] = compute_analytic_diagnostics(des, W1)

        for gamma in GAMMAS:
            for n_tr in N_TR_GRID:
                sig = get_sigma_vec(des, n_tr_miri=float(n_tr))
                W_true = build_whitening(sig, is_miri, gamma=gamma)
                W_white = build_whitening(sig, is_miri, gamma=0.0)

                # Precompute model matrices:
                # M_flat: naive flat-line null vs flat+DMS (white likelihood)
                Xf_fl, Xp_fl0 = make_model_matrices(des, W_white, free_flat, [])
                _, Xp_fl1 = make_model_matrices(des, W_white, free_flat, ["DMS"])

                # M_ch4: naive CH4(+CO2) null vs CH4(+CO2)+DMS (white likelihood)
                Xf_ch, Xp_ch0 = make_model_matrices(des, W_white, free_flat, pos_ch4)
                _, Xp_ch1 = make_model_matrices(des, W_white, free_flat, pos_ch4 + ["DMS"])

                # M_abio_white: composite abiotic null (white likelihood)
                Xf_aw, Xp_aw0 = make_model_matrices(des, W_white, free_abio, pos_abio)
                _, Xp_aw1 = make_model_matrices(des, W_white, free_abio, pos_abio + ["DMS"])

                # M_abio_cal: composite abiotic null with TRUE covariance whitening
                Xf_ac, Xp_ac0 = make_model_matrices(des, W_true, free_abio, pos_abio)
                _, Xp_ac1 = make_model_matrices(des, W_true, free_abio, pos_abio + ["DMS"])

                # Generate correlated noise for the 3 independent streams
                E_cal = make_noise_from_Z(Z_cal_all, n_bins, is_miri, sig, gamma)
                E_null = make_noise_from_Z(Z_null_all, n_bins, is_miri, sig, gamma)
                E_pow = make_noise_from_Z(Z_pow_all, n_bins, is_miri, sig, gamma)

                for a_abio in A_ABIO_GRID:
                    # True abiotic signal (zero DMS):
                    # CH4 + CO2 + haze + C2H4(a_abio) + C2H6(0.7 * a_abio)
                    s_abio = (
                        A_CH4_BG * T["CH4"]
                        + A_CO2_BG * T["CO2"]
                        + A_HAZE_BG * T["haze"]
                        + a_abio * T["C2H4"]
                        + (0.7 * a_abio) * T["C2H6"]
                    )

                    # ---- Stream 1: Calibration of M_abio_cal under composite abiotic null ----
                    Y_cal_true = W_true @ (s_abio[:, None] + E_cal)
                    rss0_cal = batch_semi_nnls_rss(Xf_ac, Xp_ac0, Y_cal_true)
                    rss1_cal = batch_semi_nnls_rss(Xf_ac, Xp_ac1, Y_cal_true)
                    T_cal = np.maximum(0.0, rss0_cal - rss1_cal)
                    q_cal = float(np.sort(T_cal)[k_wilks - 1])

                    # ---- Stream 2: Independent Null Evaluation (false-alarm rates) ----
                    Y_null_w = W_white @ (s_abio[:, None] + E_null)
                    Y_null_t = W_true @ (s_abio[:, None] + E_null)

                    T_null_flat = np.maximum(0.0,
                        batch_semi_nnls_rss(Xf_fl, Xp_fl0, Y_null_w) -
                        batch_semi_nnls_rss(Xf_fl, Xp_fl1, Y_null_w))
                    T_null_ch4 = np.maximum(0.0,
                        batch_semi_nnls_rss(Xf_ch, Xp_ch0, Y_null_w) -
                        batch_semi_nnls_rss(Xf_ch, Xp_ch1, Y_null_w))
                    T_null_aw = np.maximum(0.0,
                        batch_semi_nnls_rss(Xf_aw, Xp_aw0, Y_null_w) -
                        batch_semi_nnls_rss(Xf_aw, Xp_aw1, Y_null_w))
                    T_null_ac = np.maximum(0.0,
                        batch_semi_nnls_rss(Xf_ac, Xp_ac0, Y_null_t) -
                        batch_semi_nnls_rss(Xf_ac, Xp_ac1, Y_null_t))

                    far_flat_05 = float(np.mean(T_null_flat > Q_NOM_05))
                    far_flat_3s = float(np.mean(T_null_flat > Q_NOM_3SIG))
                    far_ch4_05 = float(np.mean(T_null_ch4 > Q_NOM_05))
                    far_ch4_3s = float(np.mean(T_null_ch4 > Q_NOM_3SIG))
                    far_aw_05 = float(np.mean(T_null_aw > Q_NOM_05))
                    far_ac_nom = float(np.mean(T_null_ac > Q_NOM_05))
                    far_ac_cal = float(np.mean(T_null_ac > q_cal))

                    # ---- Stream 3: Held-Out Power Curve & A_90 Threshold ----
                    power_curve_cal = []
                    power_curve_aw = []
                    for a_dms in A_DMS_GRID:
                        s_tot = s_abio + a_dms * T["DMS"]
                        Y_pow_t = W_true @ (s_tot[:, None] + E_pow)
                        T_pow_ac = np.maximum(0.0,
                            batch_semi_nnls_rss(Xf_ac, Xp_ac0, Y_pow_t) -
                            batch_semi_nnls_rss(Xf_ac, Xp_ac1, Y_pow_t))
                        power_curve_cal.append(float(np.mean(T_pow_ac > q_cal)))

                        # Also compute power for white-likelihood abiotic model (only valid at gamma=0)
                        if gamma == 0.0:
                            power_curve_aw.append(float(np.mean(T_pow_ac > Q_NOM_05)))
                        else:
                            Y_pow_w = W_white @ (s_tot[:, None] + E_pow)
                            T_pow_aw = np.maximum(0.0,
                                batch_semi_nnls_rss(Xf_aw, Xp_aw0, Y_pow_w) -
                                batch_semi_nnls_rss(Xf_aw, Xp_aw1, Y_pow_w))
                            power_curve_aw.append(float(np.mean(T_pow_aw > Q_NOM_05)))

                    # First crossing >= 0.90
                    a90_cal = None
                    for a_dms, pw in zip(A_DMS_GRID, power_curve_cal):
                        if pw >= 0.90:
                            a90_cal = a_dms
                            break

                    bank_results.append({
                        "coverage": cov,
                        "gamma": gamma,
                        "n_tr": n_tr,
                        "a_abio": a_abio,
                        "q_cal": q_cal,
                        "far_flat_05": far_flat_05,
                        "far_flat_3s": far_flat_3s,
                        "far_ch4_05": far_ch4_05,
                        "far_ch4_3s": far_ch4_3s,
                        "far_aw_05": far_aw_05,
                        "far_ac_nom": far_ac_nom,
                        "far_ac_cal": far_ac_cal,
                        "a90_cal_ppm": a90_cal,
                        "power_curve_cal": power_curve_cal,
                    })

    # -----------------------------------------------------------------------
    # 7. DMS vs. DMDS Discrimination & Cross-Confusion Experiment
    # -----------------------------------------------------------------------
    print("Running DMS vs. DMDS discrimination & cross-confusion experiment...")
    N_DMDS_TRIALS = 2000
    dmds_results = []
    N_TR_DMDS = [1, 3, 6, 10, 15, 20, 30]
    A_SULFUR_GRID = [80.0, 120.0, 160.0]

    for cov in ["MIRI", "JOINT"]:
        des = designs[cov]
        T = des["templates"]
        n_bins = len(des["lam"])
        is_miri = des["is_miri"]
        is_joint = (cov == "JOINT")
        free_abio = ["const", "haze"] + (["inst_offset"] if is_joint else [])
        pos_abio = ["CH4", "CO2", "C2H4", "C2H6"] if is_joint else ["CH4", "C2H4", "C2H6"]

        Z_d = rng_dmds.standard_normal((n_bins, N_DMDS_TRIALS))
        Z_d_cal = rng_dmds.standard_normal((n_bins, N_CAL))

        # Moderate abiotic background (60 ppm C2H4 + 42 ppm C2H6)
        s_abio_mod = (
            A_CH4_BG * T["CH4"]
            + A_CO2_BG * T["CO2"]
            + A_HAZE_BG * T["haze"]
            + 60.0 * T["C2H4"]
            + 42.0 * T["C2H6"]
        )

        for gamma in [0.0, 0.5]:
            for n_tr in N_TR_DMDS:
                sig = get_sigma_vec(des, n_tr_miri=float(n_tr))
                W = build_whitening(sig, is_miri, gamma=gamma)
                E_d = make_noise_from_Z(Z_d, n_bins, is_miri, sig, gamma)
                E_dc = make_noise_from_Z(Z_d_cal, n_bins, is_miri, sig, gamma)

                Xf, Xp_abio = make_model_matrices(des, W, free_abio, pos_abio)
                _, Xp_dms = make_model_matrices(des, W, free_abio, pos_abio + ["DMS"])
                _, Xp_dmds = make_model_matrices(des, W, free_abio, pos_abio + ["DMDS"])
                _, Xp_both = make_model_matrices(des, W, free_abio, pos_abio + ["DMS", "DMDS"])

                # Calibrate DMS-over-DMDS nested test (H0: abio + DMDS, H1: abio + DMDS + DMS)
                # at representative DMDS amplitude 120 ppm
                Y_dc = W @ ((s_abio_mod + 120.0 * T["DMDS"])[:, None] + E_dc)
                T_dc = np.maximum(0.0,
                    batch_semi_nnls_rss(Xf, Xp_dmds, Y_dc) -
                    batch_semi_nnls_rss(Xf, Xp_both, Y_dc))
                q_disc = float(np.quantile(T_dc, 0.95))

                # Also calibrate DMS detection above abiotic null (without DMDS in H0)
                Y_dc_abio = W @ (s_abio_mod[:, None] + E_dc)
                T_dc_abio = np.maximum(0.0,
                    batch_semi_nnls_rss(Xf, Xp_abio, Y_dc_abio) -
                    batch_semi_nnls_rss(Xf, Xp_dms, Y_dc_abio))
                q_det = float(np.quantile(T_dc_abio, 0.95))

                for a_s in A_SULFUR_GRID:
                    # Case A: True DMS injected
                    Y_true_dms = W @ ((s_abio_mod + a_s * T["DMS"])[:, None] + E_d)
                    rss_abio_A = batch_semi_nnls_rss(Xf, Xp_abio, Y_true_dms)
                    rss_dms_A = batch_semi_nnls_rss(Xf, Xp_dms, Y_true_dms)
                    rss_dmds_A = batch_semi_nnls_rss(Xf, Xp_dmds, Y_true_dms)
                    rss_both_A = batch_semi_nnls_rss(Xf, Xp_both, Y_true_dms)

                    # 1. Power to detect DMS above abiotic null
                    pow_det_dms = float(np.mean((rss_abio_A - rss_dms_A) > q_det))
                    # 2. Power to reject DMDS-only in favor of DMS (calibrated 5% FAR)
                    pow_disc_dms_vs_dmds = float(np.mean((rss_dmds_A - rss_both_A) > q_disc))
                    # 3. Direct model preference: RSS(DMS) < RSS(DMDS)
                    pref_dms_when_dms = float(np.mean(rss_dms_A < rss_dmds_A))

                    # Case B: True DMDS injected (cross-confusion test!)
                    Y_true_dmds = W @ ((s_abio_mod + a_s * T["DMDS"])[:, None] + E_d)
                    rss_abio_B = batch_semi_nnls_rss(Xf, Xp_abio, Y_true_dmds)
                    rss_dms_B = batch_semi_nnls_rss(Xf, Xp_dms, Y_true_dmds)
                    rss_dmds_B = batch_semi_nnls_rss(Xf, Xp_dmds, Y_true_dmds)

                    # Cross-confusion: true DMDS triggers DMS detection when DMDS is omitted!
                    cross_conf_dms_trig = float(np.mean((rss_abio_B - rss_dms_B) > q_det))
                    # Model preference: RSS(DMDS) < RSS(DMS) when DMDS is true
                    pref_dmds_when_dmds = float(np.mean(rss_dmds_B < rss_dms_B))

                    dmds_results.append({
                        "coverage": cov,
                        "gamma": gamma,
                        "n_tr": n_tr,
                        "a_sulfur": a_s,
                        "q_det": q_det,
                        "q_disc": q_disc,
                        "pow_det_dms": pow_det_dms,
                        "pow_disc_dms_vs_dmds": pow_disc_dms_vs_dmds,
                        "pref_dms_when_dms": pref_dms_when_dms,
                        "cross_conf_dmds_as_dms": cross_conf_dms_trig,
                        "pref_dmds_when_dmds": pref_dmds_when_dmds,
                    })

    # -----------------------------------------------------------------------
    # 8. K2-18 b Case Study: Follow-up Transit Forecast (1 to 30 Transits)
    # -----------------------------------------------------------------------
    print("Running K2-18 b follow-up transit forecast (testing 3-4 transit claim)...")
    # K2-18 b DMS/DMDS reported feature amplitude in MIRI/LRS ~ 120 ppm
    # (~4.7 atmospheric scale heights; Madhusudhan et al. 2025 >= 10 ppmv)
    A_K218_DMS = 120.0
    A_K218_ABIO = 60.0  # plausible moderate abiotic hydrocarbon contamination
    TRANSIT_SCAN = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 25, 30]
    k218_forecast = []

    for cov in ["MIRI", "JOINT"]:
        des = designs[cov]
        T = des["templates"]
        n_bins = len(des["lam"])
        is_miri = des["is_miri"]
        is_joint = (cov == "JOINT")
        free_flat = ["const"] + (["inst_offset"] if is_joint else [])
        free_abio = ["const", "haze"] + (["inst_offset"] if is_joint else [])
        pos_abio = ["CH4", "CO2", "C2H4", "C2H6"] if is_joint else ["CH4", "C2H4", "C2H6"]

        s_abio = (
            A_CH4_BG * T["CH4"] + A_CO2_BG * T["CO2"] + A_HAZE_BG * T["haze"]
            + A_K218_ABIO * T["C2H4"] + 0.7 * A_K218_ABIO * T["C2H6"]
        )
        Z_k = rng_k218.standard_normal((n_bins, N_POW))
        Z_kc = rng_k218.standard_normal((n_bins, N_CAL))

        for gamma in [0.0, 0.5]:
            for n_tr in TRANSIT_SCAN:
                sig = get_sigma_vec(des, n_tr_miri=float(n_tr))
                W = build_whitening(sig, is_miri, gamma=gamma)
                E_k = make_noise_from_Z(Z_k, n_bins, is_miri, sig, gamma)
                E_kc = make_noise_from_Z(Z_kc, n_bins, is_miri, sig, gamma)

                # (1) Naive flat-line 3-sigma detection power (only for white gamma=0 reference)
                Xf_fl, Xp_fl0 = make_model_matrices(des, W, free_flat, [])
                _, Xp_fl1 = make_model_matrices(des, W, free_flat, ["DMS"])

                # (2) Calibrated composite-abiotic detection (5% FAR)
                Xf_ac, Xp_ac0 = make_model_matrices(des, W, free_abio, pos_abio)
                _, Xp_ac1 = make_model_matrices(des, W, free_abio, pos_abio + ["DMS"])
                _, Xp_dmds = make_model_matrices(des, W, free_abio, pos_abio + ["DMDS"])
                _, Xp_both = make_model_matrices(des, W, free_abio, pos_abio + ["DMS", "DMDS"])

                Y_kc_abio = W @ (s_abio[:, None] + E_kc)
                q_abio_05 = float(np.quantile(np.maximum(0.0,
                    batch_semi_nnls_rss(Xf_ac, Xp_ac0, Y_kc_abio) -
                    batch_semi_nnls_rss(Xf_ac, Xp_ac1, Y_kc_abio)), 0.95))

                Y_kc_dmds = W @ ((s_abio + A_K218_DMS * T["DMDS"])[:, None] + E_kc)
                q_dmds_05 = float(np.quantile(np.maximum(0.0,
                    batch_semi_nnls_rss(Xf_ac, Xp_dmds, Y_kc_dmds) -
                    batch_semi_nnls_rss(Xf_ac, Xp_both, Y_kc_dmds)), 0.95))

                # Evaluate on true DMS = 120 ppm + abiotic background
                Y_k = W @ ((s_abio + A_K218_DMS * T["DMS"])[:, None] + E_k)
                T_flat = np.maximum(0.0,
                    batch_semi_nnls_rss(Xf_fl, Xp_fl0, Y_k) -
                    batch_semi_nnls_rss(Xf_fl, Xp_fl1, Y_k))
                T_abio = np.maximum(0.0,
                    batch_semi_nnls_rss(Xf_ac, Xp_ac0, Y_k) -
                    batch_semi_nnls_rss(Xf_ac, Xp_ac1, Y_k))
                T_disc = np.maximum(0.0,
                    batch_semi_nnls_rss(Xf_ac, Xp_dmds, Y_k) -
                    batch_semi_nnls_rss(Xf_ac, Xp_both, Y_k))

                k218_forecast.append({
                    "coverage": cov,
                    "gamma": gamma,
                    "n_tr": n_tr,
                    "hours_miri": round(n_tr * 5.85, 2),
                    "pow_flat_3sig": float(np.mean(T_flat > 9.0)),
                    "pow_abio_cal05": float(np.mean(T_abio > q_abio_05)),
                    "pow_abio_3sig": float(np.mean(T_abio > 9.0)),
                    "pow_disc_dmds_05": float(np.mean(T_disc > q_dmds_05)),
                    "median_snr_abio": float(np.sqrt(np.median(T_abio))),
                    "median_snr_disc": float(np.sqrt(np.median(T_disc))),
                })

    # -----------------------------------------------------------------------
    # 9. Internal Validation Checks
    # -----------------------------------------------------------------------
    print("Running internal mathematical & numerical validation checks...")
    des_m = designs["MIRI"]
    sig_m = get_sigma_vec(des_m, 1.0)
    W_m05 = build_whitening(sig_m, des_m["is_miri"], gamma=0.5)
    # Check 1: Whitening exactness W Cov W^T == I
    n_m = len(sig_m)
    idx_m = np.arange(n_m)
    R_ar = 0.5 ** np.abs(idx_m[:, None] - idx_m[None, :])
    Cov_m = np.outer(sig_m, sig_m) * R_ar
    whiten_err = float(np.max(np.abs(W_m05 @ Cov_m @ W_m05.T - np.eye(n_m))))

    # Check 2: Noiseless exact recovery of DMS + abiotic amplitudes
    T_m = des_m["templates"]
    true_vec = 50.0 * T_m["const"] + 25.0 * T_m["haze"] + 120.0 * T_m["CH4"] + 60.0 * T_m["C2H4"] + 42.0 * T_m["C2H6"] + 100.0 * T_m["DMS"]
    Xf_v, Xp_v = make_model_matrices(des_m, W_m05, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    rss_v, beta_v = fit_semi_nnls(Xf_v, Xp_v, W_m05 @ true_vec)
    recov_err = float(np.max(np.abs(beta_v - np.array([120.0, 60.0, 42.0, 100.0]))))

    # Check 3: Analytic bias formula vs noiseless NNLS apparent DMS shift under CH4-only null
    Xf_c, Xp_c = make_model_matrices(des_m, W_m05, ["const"], ["CH4", "DMS"])
    _, beta_c = fit_semi_nnls(Xf_c, Xp_c, W_m05 @ (100.0 * T_m["C2H4"]))
    # Note: analytic unconstrained projection vs NNLS (when CH4 >= 0 is inactive or active)
    validation = {
        "whitening_max_abs_err": whiten_err,
        "noiseless_recovery_rss": rss_v,
        "noiseless_recovery_max_beta_err_ppm": recov_err,
        "nnls_apparent_dms_from_100ppm_c2h4_ppm": float(beta_c[1]),
        "k218_scale_height_km": round(H_SCALE / 1000.0, 2),
        "k218_delta_d_1H_ppm": round(DELTA_D_1H_PPM, 2),
        "k218_depth_base_ppm": round(DEPTH_BASE_PPM, 1),
        "wilks_rank_k": k_wilks,
        "n_cal": N_CAL,
        "n_null": N_NULL,
        "n_pow": N_POW,
        "runtime_sec": round(time.time() - t0, 2),
    }

    output = {
        "validation": validation,
        "analytic": analytic_summary,
        "bank": bank_results,
        "dmds": dmds_results,
        "k218_forecast": k218_forecast,
        "a_dms_grid": A_DMS_GRID,
    }
    out_path = os.path.join(OUT_DIR, "simulation_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Done in {validation['runtime_sec']} s. Saved to {out_path}")
    print("\n--- VALIDATION ---")
    for k, v in validation.items():
        print(f"  {k}: {v}")

    print("\n--- ANALYTIC DIAGNOSTICS (N_tr=1) ---")
    for key, d in analytic_summary.items():
        print(f"  {key}: cos(DMS,C2H4)={d['cos_DMS_C2H4']:.3f}, cos(DMS,DMDS)={d['cos_DMS_DMDS']:.3f}, "
              f"info_abio={d['info_retained_abio_frac']:.3f}, info_vs_DMDS={d['info_retained_vs_dmds_frac']:.3f}, "
              f"sig_flat={d['sigma_A_flat_ppm']:.1f}, sig_abio={d['sigma_A_abio_ppm']:.1f}, sig_dmds={d['sigma_A_vs_dmds_ppm']:.1f} ppm")

    print("\n--- SELECTED BANK SUMMARY (N_tr=1 & N_tr=6, A_abio=60 & 120) ---")
    for r in bank_results:
        if r["n_tr"] in (1, 6) and r["a_abio"] in (60.0, 120.0):
            print(f"  {r['coverage']:5s} g={r['gamma']:.1f} Ntr={r['n_tr']:2d} Abio={r['a_abio']:5.0f} | "
                  f"FAR_flat(5%/3s)={r['far_flat_05']*100:5.1f}%/{r['far_flat_3s']*100:5.1f}% | "
                  f"FAR_ch4(5%/3s)={r['far_ch4_05']*100:5.1f}%/{r['far_ch4_3s']*100:5.1f}% | "
                  f"FAR_aw={r['far_aw_05']*100:4.1f}% FAR_cal={r['far_ac_cal']*100:4.2f}% | "
                  f"A90={r['a90_cal_ppm']}")

    print("\n--- K2-18 b FOLLOW-UP FORECAST (A_DMS=120 ppm, A_abio=60 ppm) ---")
    for r in k218_forecast:
        if r["n_tr"] in (1, 3, 4, 6, 10, 16, 20, 30):
            print(f"  {r['coverage']:5s} g={r['gamma']:.1f} Ntr={r['n_tr']:2d} ({r['hours_miri']:5.1f}h) | "
                  f"P_flat3s={r['pow_flat_3sig']*100:5.1f}% | P_abio05={r['pow_abio_cal05']*100:5.1f}% | "
                  f"P_abio3s={r['pow_abio_3sig']*100:5.1f}% | P_discDMDS={r['pow_disc_dmds_05']*100:5.1f}%")


if __name__ == "__main__":
    run_main_experiment()
