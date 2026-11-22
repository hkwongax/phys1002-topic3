#!/usr/bin/env python3
"""
Empirical validation of the PHYS1002 Topic 3 forward model against the
published JWST GO 2722 K2-18 b MIRI/LRS spectra (Madhusudhan et al. 2025,
OSF release https://osf.io/gmhw3/: JExoRES and JexoPipe pipelines).
"""

import json
from pathlib import Path
import numpy as np
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulate_biosig import eval_species, miri_sigma_1tr, fit_semi_nnls

ROOT = Path("/working_dir/c_dd546e2241708c2f")
DATA_SRC = ROOT / "user_uploaded_files/ttl=63d/user_uploaded"
DATA_DST = ROOT / "research/data"
RES_DIR = ROOT / "research/results"
FIG_DIR = ROOT / "artifacts/file_generation/ttl=63d/intermediate"


def load_miri_spectrum(path: Path):
    arr = np.loadtxt(path, skiprows=1)
    lam = arr[:, 0]
    half_w = arr[:, 1]
    depth_ppm = arr[:, 2] * 1e6
    err_ppm = arr[:, 3] * 1e6
    return lam, half_w, depth_ppm, err_ppm


def fit_models_on_spectrum(lam, depth_ppm, err_ppm, gamma=0.0):
    """Fit nested forward-model hypotheses on the observed 29 native bins."""
    n = len(lam)
    # Build whitening matrix W (diagonal for gamma=0, AR(1) Cholesky for gamma>0)
    if gamma == 0.0:
        W = np.diag(1.0 / err_ppm)
    else:
        idx = np.arange(n)
        corr = gamma ** np.abs(idx[:, None] - idx[None, :])
        cov = np.outer(err_ppm, err_ppm) * corr
        L = np.linalg.cholesky(cov)
        W = np.linalg.inv(L)

    y_w = W @ depth_ppm

    # Basis vectors on the exact observed wavelengths
    ones = np.ones(n)
    slope = (lam - 9.0) / 3.0
    t_ch4 = eval_species(lam, "CH4", normalize_miri=True)
    t_co2 = eval_species(lam, "CO2", normalize_miri=True)
    t_c2h4 = eval_species(lam, "C2H4", normalize_miri=True)
    t_c2h6 = eval_species(lam, "C2H6", normalize_miri=True)
    t_dms = eval_species(lam, "DMS", normalize_miri=True)
    t_dmds = eval_species(lam, "DMDS", normalize_miri=True)

    def run_fit(free_cols, pos_cols, free_names, pos_names):
        Xf = np.column_stack(free_cols) if free_cols else np.empty((n, 0))
        Xp = np.column_stack(pos_cols) if pos_cols else np.empty((n, 0))
        WXf = W @ Xf
        WXp = W @ Xp
        rss, bp = fit_semi_nnls(WXf, WXp, y_w)
        resid_for_free = y_w - (WXp @ bp if WXp.shape[1] else 0.0)
        bf = np.linalg.lstsq(WXf, resid_for_free, rcond=None)[0] if WXf.shape[1] else np.array([])
        model = (Xf @ bf if Xf.shape[1] else 0.0) + (Xp @ bp if Xp.shape[1] else 0.0)
        k_free = len(free_names)
        k_pos_active = int(np.sum(bp > 1e-9)) if len(bp) else 0
        k_total = k_free + len(pos_names)
        dof_nom = n - k_total
        dof_eff = n - (k_free + k_pos_active)
        params = {}
        for nm, val in zip(free_names, bf):
            params[nm] = float(val)
        for nm, val in zip(pos_names, bp):
            params[nm] = float(val)
        return {
            "rss_chi2": float(rss),
            "dof_nom": int(dof_nom),
            "dof_eff": int(dof_eff),
            "chi2_red_nom": float(rss / max(dof_nom, 1)),
            "chi2_red_eff": float(rss / max(dof_eff, 1)),
            "p_val_nom": float(chi2.sf(rss, max(dof_nom, 1))),
            "params": params,
            "model_ppm": model.tolist(),
        }

    fits = {}
    fits["flat"] = run_fit([ones], [], ["c0"], [])
    fits["flat_dms"] = run_fit([ones], [t_dms], ["c0"], ["DMS"])
    fits["flat_dmds"] = run_fit([ones], [t_dmds], ["c0"], ["DMDS"])
    fits["ch4_only"] = run_fit([ones, slope], [t_ch4], ["c0", "slope"], ["CH4"])
    fits["abiotic"] = run_fit(
        [ones, slope],
        [t_ch4, t_c2h4, t_c2h6],
        ["c0", "slope"],
        ["CH4", "C2H4", "C2H6"],
    )
    fits["abiotic_dms"] = run_fit(
        [ones, slope],
        [t_ch4, t_c2h4, t_c2h6, t_dms],
        ["c0", "slope"],
        ["CH4", "C2H4", "C2H6", "DMS"],
    )
    fits["abiotic_dmds"] = run_fit(
        [ones, slope],
        [t_ch4, t_c2h4, t_c2h6, t_dmds],
        ["c0", "slope"],
        ["CH4", "C2H4", "C2H6", "DMDS"],
    )
    fits["abiotic_dms_dmds"] = run_fit(
        [ones, slope],
        [t_ch4, t_c2h4, t_c2h6, t_dms, t_dmds],
        ["c0", "slope"],
        ["CH4", "C2H4", "C2H6", "DMS", "DMDS"],
    )

    # Test statistics (Delta chi^2)
    stats = {
        "T_flat_to_dms": float(max(0.0, fits["flat"]["rss_chi2"] - fits["flat_dms"]["rss_chi2"])),
        "T_flat_to_dmds": float(max(0.0, fits["flat"]["rss_chi2"] - fits["flat_dmds"]["rss_chi2"])),
        "T_abio_to_dms": float(max(0.0, fits["abiotic"]["rss_chi2"] - fits["abiotic_dms"]["rss_chi2"])),
        "T_abio_to_dmds": float(max(0.0, fits["abiotic"]["rss_chi2"] - fits["abiotic_dmds"]["rss_chi2"])),
        "T_abio_to_both": float(max(0.0, fits["abiotic"]["rss_chi2"] - fits["abiotic_dms_dmds"]["rss_chi2"])),
        "T_dmds_to_dms": float(max(0.0, fits["abiotic_dmds"]["rss_chi2"] - fits["abiotic_dms_dmds"]["rss_chi2"])),
        "T_dms_to_dmds": float(max(0.0, fits["abiotic_dms"]["rss_chi2"] - fits["abiotic_dms_dmds"]["rss_chi2"])),
        "T_flat_to_abio": float(max(0.0, fits["flat"]["rss_chi2"] - fits["abiotic"]["rss_chi2"])),
    }
    return fits, stats


def main():
    DATA_DST.mkdir(parents=True, exist_ok=True)
    for fname in ["K2-18b_miri_lrs_jexores.txt", "K2-18b_miri_lrs_jexopipe.txt", "OSF_Readme.txt"]:
        dst = DATA_DST / fname
        dst.write_bytes((DATA_SRC / fname).read_bytes())

    lam_jr, hw_jr, d_jr, e_jr = load_miri_spectrum(DATA_DST / "K2-18b_miri_lrs_jexores.txt")
    lam_jp, hw_jp, d_jp, e_jp = load_miri_spectrum(DATA_DST / "K2-18b_miri_lrs_jexopipe.txt")

    # Compare pipelines
    diff_jp_jr = d_jp - d_jr
    inter_pipe = {
        "n_bins": int(len(lam_jr)),
        "lam_min_um": float(lam_jr.min()),
        "lam_max_um": float(lam_jr.max()),
        "mean_offset_jp_minus_jr_ppm": float(np.mean(diff_jp_jr)),
        "rms_diff_jp_minus_jr_ppm": float(np.sqrt(np.mean(diff_jp_jr ** 2))),
        "median_abs_diff_ppm": float(np.median(np.abs(diff_jp_jr))),
    }

    # Compare Eq. (2) smooth noise envelope vs actual published uncertainties
    # Evaluate Eq. (2) for lambda >= 6.0 (clip at 6.0 for the single 5.78 um bin)
    sig_eq2_jr = miri_sigma_1tr(np.maximum(lam_jr, 6.0), dlam_miri=2.0 * hw_jr)
    sig_eq2_nom = miri_sigma_1tr(np.maximum(lam_jr, 6.0), dlam_miri=0.20)
    mask_6_10 = (lam_jr >= 6.0) & (lam_jr <= 10.0)
    mask_gt_105 = lam_jr > 10.5
    noise_comp = {
        "jr_err_6_03_ppm": float(e_jr[1]),
        "eq2_6_03_ppm": float(sig_eq2_nom[1]),
        "jr_err_8_01_ppm": float(e_jr[10]),
        "eq2_8_01_ppm": float(sig_eq2_nom[10]),
        "jr_err_9_91_ppm": float(e_jr[19]),
        "eq2_9_91_ppm": float(sig_eq2_nom[19]),
        "jr_err_11_79_ppm": float(e_jr[-1]),
        "jp_err_11_79_ppm": float(e_jp[-1]),
        "eq2_11_79_ppm": float(sig_eq2_nom[-1]),
        "median_ratio_jr_over_eq2_6_10": float(np.median(e_jr[mask_6_10] / sig_eq2_nom[mask_6_10])),
        "median_ratio_jr_over_eq2_gt105": float(np.median(e_jr[mask_gt_105] / sig_eq2_nom[mask_gt_105])),
        "median_ratio_jp_over_eq2_6_10": float(np.median(e_jp[mask_6_10] / sig_eq2_nom[mask_6_10])),
        "median_ratio_jp_over_eq2_gt105": float(np.median(e_jp[mask_gt_105] / sig_eq2_nom[mask_gt_105])),
    }

    fits_jr_g0, stats_jr_g0 = fit_models_on_spectrum(lam_jr, d_jr, e_jr, gamma=0.0)
    fits_jr_g05, stats_jr_g05 = fit_models_on_spectrum(lam_jr, d_jr, e_jr, gamma=0.5)
    fits_jp_g0, stats_jp_g0 = fit_models_on_spectrum(lam_jp, d_jp, e_jp, gamma=0.0)
    fits_jp_g05, stats_jp_g05 = fit_models_on_spectrum(lam_jp, d_jp, e_jp, gamma=0.5)

    out_data = {
        "source": "Madhusudhan et al. (2025), ApJL 983, L40; OSF release https://osf.io/gmhw3/",
        "inter_pipeline": inter_pipe,
        "noise_envelope_comparison": noise_comp,
        "jexores_gamma0": {"fits": fits_jr_g0, "stats": stats_jr_g0},
        "jexores_gamma05": {"fits": fits_jr_g05, "stats": stats_jr_g05},
        "jexopipe_gamma0": {"fits": fits_jp_g0, "stats": stats_jp_g0},
        "jexopipe_gamma05": {"fits": fits_jp_g05, "stats": stats_jp_g05},
    }
    (RES_DIR / "empirical_validation.json").write_text(json.dumps(out_data, indent=2), encoding="utf-8")

    # Print crisp summary
    print("=== INTER-PIPELINE ===")
    print(json.dumps(inter_pipe, indent=2))
    print("=== NOISE ENVELOPE COMPARISON ===")
    print(json.dumps(noise_comp, indent=2))
    for label, fdict, sdict in [
        ("JExoRES (gamma=0)", fits_jr_g0, stats_jr_g0),
        ("JExoRES (gamma=0.5)", fits_jr_g05, stats_jr_g05),
        ("JexoPipe (gamma=0)", fits_jp_g0, stats_jp_g0),
        ("JexoPipe (gamma=0.5)", fits_jp_g05, stats_jp_g05),
    ]:
        print(f"\n=== {label} ===")
        for m in ["flat", "abiotic", "abiotic_dms", "abiotic_dmds", "abiotic_dms_dmds"]:
            r = fdict[m]
            print(f"  {m:18s}: chi2={r['rss_chi2']:5.2f}, dof_eff={r['dof_eff']:2d}, chi2_red_eff={r['chi2_red_eff']:.2f}, params={ {k: round(v,1) for k,v in r['params'].items()} }")
        print("  Stats:", {k: round(v, 2) for k, v in sdict.items()})

    # Generate Figure 7: Publication-grade empirical validation figure
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.5,
        "legend.fontsize": 7.4,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.linewidth": 0.8,
    })

    fig = plt.figure(figsize=(7.1, 4.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0], width_ratios=[1.45, 1.0],
                          hspace=0.12, wspace=0.28)
    ax_spec = fig.add_subplot(gs[0, 0])
    ax_res = fig.add_subplot(gs[1, 0], sharex=ax_spec)
    ax_err = fig.add_subplot(gs[:, 1])

    # Panel (a): Observed JExoRES & JexoPipe + Forward Model Fits
    lam_fine = np.linspace(5.65, 11.95, 400)
    # Reconstruct smooth curves from JExoRES gamma=0 fitted params
    def eval_curve(params, lgrid):
        y = np.full_like(lgrid, params["c0"], dtype=float)
        if "slope" in params:
            y += params["slope"] * (lgrid - 9.0) / 3.0
        for sp in ["CH4", "CO2", "C2H4", "C2H6", "DMS", "DMDS"]:
            if sp in params and params[sp] > 0:
                y += params[sp] * eval_species(lgrid, sp, normalize_miri=True)
        return y

    ax_spec.errorbar(
        lam_jr, d_jr, yerr=e_jr, xerr=hw_jr, fmt="o", ms=3.4, lw=0.85, capsize=0,
        color="#1f2937", alpha=0.92, zorder=4, label="GO 2722 JExoRES (29 bins)"
    )
    ax_spec.errorbar(
        lam_jp, d_jp, yerr=e_jp, fmt="s", ms=3.4, mfc="none", mec="#64748b", mew=0.9,
        ecolor="#94a3b8", lw=0.65, capsize=0, alpha=0.75, zorder=2, label="GO 2722 JexoPipe (open squares)"
    )

    y_flat = eval_curve(fits_jr_g0["flat"]["params"], lam_fine)
    y_abio = eval_curve(fits_jr_g0["abiotic"]["params"], lam_fine)
    y_dms = eval_curve(fits_jr_g0["abiotic_dms"]["params"], lam_fine)
    y_dmds = eval_curve(fits_jr_g0["abiotic_dmds"]["params"], lam_fine)

    ax_spec.plot(lam_fine, y_flat, "--", lw=1.1, color="#6b7280", zorder=3,
                 label=f"Flat line ($\\chi^2_\\nu={fits_jr_g0['flat']['chi2_red_eff']:.2f}$)")
    ax_spec.plot(lam_fine, y_abio, "-", lw=1.4, color="#1d4ed8", zorder=5,
                 label=f"Composite abiotic ($\\chi^2={fits_jr_g0['abiotic']['rss_chi2']:.1f}$)")
    ax_spec.plot(lam_fine, y_dms, "-", lw=1.35, color="#dc2626", zorder=6,
                 label=f"Abiotic + DMS ($\\Delta\\chi^2={stats_jr_g0['T_abio_to_dms']:.2f}$)")
    ax_spec.plot(lam_fine, y_dmds, ":", lw=1.45, color="#d97706", zorder=6,
                 label=f"Abiotic + DMDS ($\\Delta\\chi^2={stats_jr_g0['T_abio_to_dmds']:.2f}$)")

    ax_spec.axvspan(9.35, 10.65, color="#fef3c7", alpha=0.45, zorder=0)
    ax_spec.text(10.0, 3425, "DMS/DMDS\nwindow", ha="center", va="top", fontsize=6.8, color="#92400e")
    ax_spec.set_ylabel("Transit Depth (ppm)")
    ax_spec.set_ylim(1980, 3540)
    ax_spec.set_xlim(5.6, 12.0)
    ax_spec.set_title("(a) GO 2722 MIRI/LRS Data vs. Forward Model", fontweight="bold", pad=5)
    ax_spec.legend(loc="lower left", frameon=True, framealpha=0.94, ncol=1, fontsize=6.7, borderpad=0.3, labelspacing=0.22)
    ax_spec.grid(True, ls=":", alpha=0.35)
    plt.setp(ax_spec.get_xticklabels(), visible=False)

    # Panel (b): Standardized residuals for JExoRES
    res_flat = (d_jr - np.array(fits_jr_g0["flat"]["model_ppm"])) / e_jr
    res_abio = (d_jr - np.array(fits_jr_g0["abiotic"]["model_ppm"])) / e_jr
    res_dms = (d_jr - np.array(fits_jr_g0["abiotic_dms"]["model_ppm"])) / e_jr

    ax_res.axhline(0.0, color="#6b7280", ls="--", lw=0.8)
    ax_res.axhspan(-1.0, 1.0, color="#e5e7eb", alpha=0.5, zorder=0)
    ax_res.plot(lam_jr, res_flat, "o", ms=3.0, color="#6b7280", alpha=0.75, label="Flat")
    ax_res.plot(lam_jr, res_abio, "s", ms=3.0, color="#1d4ed8", alpha=0.85, label="Abiotic")
    ax_res.plot(lam_jr, res_dms, "^", ms=3.0, color="#dc2626", alpha=0.85, label="Abiotic+DMS")
    ax_res.set_ylabel("Residual ($\\sigma$)")
    ax_res.set_xlabel("Wavelength ($\\mu$m)")
    ax_res.set_ylim(-2.9, 2.9)
    ax_res.grid(True, ls=":", alpha=0.35)
    ax_res.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.9, fontsize=6.8, handletextpad=0.2, columnspacing=0.7)

    # Panel (c): Published per-bin uncertainties vs Eq. (2) smooth model
    lam_eq2 = np.linspace(6.0, 12.0, 200)
    ax_err.plot(lam_jr, e_jr, "o-", ms=3.3, lw=1.2, color="#1f2937", label="Published JExoRES $1\\sigma$")
    ax_err.plot(lam_jp, e_jp, "s--", ms=2.8, lw=0.95, color="#64748b", alpha=0.85, label="Published JexoPipe $1\\sigma$")
    ax_err.plot(lam_eq2, miri_sigma_1tr(lam_eq2, 0.20), "-", lw=1.8, color="#dc2626", label="Eq. (2) smooth model ($\\Delta\\lambda=0.20\\,\\mu$m)")
    ax_err.axhline(inter_pipe["rms_diff_jp_minus_jr_ppm"], color="#059669", ls=":", lw=1.2,
                   label=f"Pipeline RMS diff. ({inter_pipe['rms_diff_jp_minus_jr_ppm']:.0f} ppm)")
    ax_err.axvspan(10.5, 12.0, color="#fee2e2", alpha=0.38, zorder=0)
    ax_err.text(11.20, 560, "Red end:\nactual $\\sigma$ up to\n$1.7\\times$ Eq. (2)", ha="center", va="top", fontsize=6.8, color="#991b1b")
    ax_err.set_xlabel("Wavelength ($\\mu$m)")
    ax_err.set_ylabel("1-Transit Per-Bin Uncertainty (ppm)")
    ax_err.set_title("(b) Empirical vs. Eq. (2) Noise", fontweight="bold", pad=5)
    ax_err.set_xlim(5.6, 12.0)
    ax_err.set_ylim(40, 790)
    ax_err.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.8, borderpad=0.3, labelspacing=0.25)
    ax_err.grid(True, ls=":", alpha=0.35)

    fig.subplots_adjust(left=0.105, right=0.975, top=0.93, bottom=0.11)
    fig.savefig(FIG_DIR / "fig7_empirical_k218b.pdf")
    plt.close(fig)
    print(f"\nSaved figure: {FIG_DIR / 'fig7_empirical_k218b.pdf'}")


if __name__ == "__main__":
    main()
