#!/usr/bin/env python3
"""
Generate 6 publication-grade ApJ vector PDF figures from the verified
simulation_results.json and referee_diagnostics.json outputs.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from simulate_biosig import (
    build_design_matrices, get_sigma_vec, build_whitening,
    compute_analytic_diagnostics, eval_species,
)

RES_DIR = "/working_dir/c_dd546e2241708c2f/research/results"
FIG_DIR = "/working_dir/c_dd546e2241708c2f/artifacts/file_generation/ttl=63d/intermediate"
os.makedirs(FIG_DIR, exist_ok=True)

with open(os.path.join(RES_DIR, "simulation_results.json")) as f:
    SIM = json.load(f)
with open(os.path.join(RES_DIR, "referee_diagnostics.json")) as f:
    REF = json.load(f)

# ApJ-style typography & colorblind-safe Okabe-Ito palette
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.6,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#222222"


# ---------------------------------------------------------------------------
# Figure 1: Spectral Templates (MIRI 6-12 um) & Fisher Information Density
# ---------------------------------------------------------------------------
def make_fig1():
    des = build_design_matrices("MIRI", dlam_miri=0.20)
    lam_fine = np.linspace(6.0, 12.0, 600)
    lam_bin = des["lam"]
    sig1 = get_sigma_vec(des, 1.0)
    W1 = build_whitening(sig1, des["is_miri"], gamma=0.0)
    diag = compute_analytic_diagnostics(des, W1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 5.2), sharex=True,
                                   gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.08})

    # Panel A: Normalized molecular templates in 6-12 um
    ax1.plot(lam_fine, eval_species(lam_fine, "DMS"), color=C_BLUE, lw=2.0, label="DMS (6.99, 7.58, 9.66, 10.22 $\\mu$m)")
    ax1.plot(lam_fine, eval_species(lam_fine, "DMDS"), color=C_ORANGE, ls="--", lw=1.8, label="DMDS (7.01, 7.68, 10.44 $\\mu$m)")
    ax1.plot(lam_fine, eval_species(lam_fine, "C2H4"), color=C_GREEN, ls="-.", lw=1.6, label=r"C$_2$H$_4$ (6.92, 10.53 $\mu$m)")
    ax1.plot(lam_fine, eval_species(lam_fine, "C2H6"), color=C_PURPLE, ls=":", lw=1.7, label=r"C$_2$H$_6$ (6.82, 12.17 $\mu$m)")
    ax1.plot(lam_fine, eval_species(lam_fine, "CH4"), color="#777777", ls="-", lw=1.1, alpha=0.8, label=r"CH$_4$ (7.66 $\mu$m)")

    # Highlight 9.4-10.7 um diagnostic discriminant band
    ax1.axvspan(9.35, 10.65, color=C_YELLOW, alpha=0.14, zorder=0)
    ax1.text(10.0, 1.06, "Key discriminant\n(9.66 vs 10.44 $\\mu$m)", ha="center", va="bottom",
             fontsize=8, color="#8A5A00", fontweight="bold")

    ax1.set_ylabel("Normalized template")
    ax1.set_ylim(-0.04, 1.28)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # Secondary axis: 1-transit MIRI uncertainty
    ax1r = ax1.twinx()
    ax1r.plot(lam_bin, sig1, color=C_DARK, lw=1.1, ls=(0, (3, 2)), alpha=0.65)
    ax1r.set_ylabel(r"1-transit $\sigma_{\rm MIRI}$ (ppm)", color="#444444")
    ax1r.tick_params(axis="y", colors="#444444")
    ax1r.set_ylim(50, 320)

    # Panel B: Wavelength-resolved Fisher information density (normalized fraction per bin)
    f_abio = np.array(diag["fish_density_abio"])
    f_dmds = np.array(diag["fish_density_dmds"])
    f_abio_pct = 100.0 * f_abio / np.sum(f_abio)
    f_dmds_pct = 100.0 * f_dmds / np.sum(f_dmds)

    w = 0.085
    ax2.bar(lam_bin - w/2, f_abio_pct, width=w, color=C_BLUE, alpha=0.85, label="DMS vs. composite abiotic")
    ax2.bar(lam_bin + w/2, f_dmds_pct, width=w, color=C_ORANGE, alpha=0.85, label="DMS vs. abiotic + DMDS")
    ax2.axvspan(9.35, 10.65, color=C_YELLOW, alpha=0.14, zorder=0)

    # Annotate exact fraction inside 9.35-10.65 um
    mask_win = (lam_bin >= 9.35) & (lam_bin <= 10.65)
    frac_dmds_win = np.sum(f_dmds_pct[mask_win])
    frac_abio_win = np.sum(f_abio_pct[mask_win])
    ax2.text(6.15, max(f_dmds_pct)*0.82,
             f"9.35–10.65 $\\mu$m share:\n  DMS vs. abiotic: {frac_abio_win:.1f}%\n  DMS vs. DMDS: {frac_dmds_win:.1f}%",
             fontsize=8.2, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.95))

    ax2.set_xlabel(r"Wavelength $\lambda$ ($\mu$m)")
    ax2.set_ylabel("Fisher info share (%)")
    ax2.set_xlim(6.0, 12.0)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    fig.savefig(os.path.join(FIG_DIR, "fig1_templates_fisher.pdf"))
    plt.close(fig)
    print(f"Saved fig1_templates_fisher.pdf (9.35-10.65 um info share: abio={frac_abio_win:.1f}%, dmds={frac_dmds_win:.1f}%)")


# ---------------------------------------------------------------------------
# Figure 2: False-Alarm Inflation Paradox vs. Calibrated Composite Null
# ---------------------------------------------------------------------------
def make_fig2():
    bank = SIM["bank"]
    ntrs = [1, 3, 6, 12]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True, gridspec_kw={"wspace": 0.08})
    configs = [
        (0, 60.0, r"Moderate abiotic ($A_{\rm C_2H_4}=60$ ppm)"),
        (1, 120.0, r"Strong abiotic ($A_{\rm C_2H_4}=120$ ppm)"),
    ]

    for idx, a_abio, title in configs:
        ax = axes[idx]
        rows_g0 = [r for r in bank if r["coverage"] == "MIRI" and r["gamma"] == 0.0 and r["a_abio"] == a_abio]
        rows_g5 = [r for r in bank if r["coverage"] == "MIRI" and r["gamma"] == 0.5 and r["a_abio"] == a_abio]
        rows_g0.sort(key=lambda r: r["n_tr"])
        rows_g5.sort(key=lambda r: r["n_tr"])

        ax.plot(ntrs, [r["far_flat_05"]*100 for r in rows_g0], "o-", color=C_ORANGE, label=r"Flat-line null (5%, $\gamma=0$)")
        ax.plot(ntrs, [r["far_ch4_05"]*100 for r in rows_g0], "s--", color=C_YELLOW, label=r"CH$_4$-only null (5%, $\gamma=0$)")
        ax.plot(ntrs, [r["far_ch4_3s"]*100 for r in rows_g0], "^-.", color=C_PURPLE, label=r"CH$_4$-only null ($3\sigma$, $\gamma=0$)")
        ax.plot(ntrs, [r["far_aw_05"]*100 for r in rows_g5], "D:", color=C_SKY, label=r"Abiotic uncal. ($\gamma=0.5$)")
        ax.plot(ntrs, [r["far_ac_cal"]*100 for r in rows_g5], "v-", color=C_BLUE, lw=2.0, label=r"Abiotic Wilks-cal. ($\gamma=0.5$)")

        ax.axhline(5.0, color=C_DARK, ls="--", lw=0.9, alpha=0.7)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel(r"Number of MIRI transits ($N_{\rm tr}$)")
        ax.set_xticks(ntrs)
        ax.set_ylim(-2, 105)
        ax.grid(alpha=0.22, lw=0.6)

    axes[0].set_ylabel("False-alarm rate (%) [zero DMS]")
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.6)
    fig.savefig(os.path.join(FIG_DIR, "fig2_far_inflation.pdf"))
    plt.close(fig)
    print("Saved fig2_far_inflation.pdf")


# ---------------------------------------------------------------------------
# Figure 3: 48-Cell Calibrated Sensitivity Heatmap (A_90 in ppm)
# ---------------------------------------------------------------------------
def make_fig3():
    bank = SIM["bank"]
    ntrs = [1, 3, 6, 12]
    abios = [0.0, 60.0, 120.0]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.1), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.08, "hspace": 0.16})
    panels = [
        (0, 0, "MIRI", 0.0, r"(a) MIRI-only, $\gamma=0$"),
        (0, 1, "JOINT", 0.0, r"(b) Joint NIR+MIR, $\gamma=0$"),
        (1, 0, "MIRI", 0.5, r"(c) MIRI-only, $\gamma=0.5$"),
        (1, 1, "JOINT", 0.5, r"(d) Joint NIR+MIR, $\gamma=0.5$"),
    ]

    cmap = plt.cm.cividis.copy()
    cmap.set_bad(color="#E0E0E0")
    norm = LogNorm(vmin=50, vmax=500)

    im = None
    for r_i, c_i, cov, gam, title in panels:
        ax = axes[r_i, c_i]
        mat = np.full((len(ntrs), len(abios)), np.nan)
        for row in bank:
            if row["coverage"] == cov and row["gamma"] == gam:
                i = ntrs.index(row["n_tr"])
                j = abios.index(row["a_abio"])
                if row["a90_cal_ppm"] is not None:
                    mat[i, j] = row["a90_cal_ppm"]
        im = ax.imshow(mat, origin="lower", cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks(range(len(abios)))
        ax.set_xticklabels([f"{int(a)}" for a in abios])
        ax.set_yticks(range(len(ntrs)))
        ax.set_yticklabels([f"{n}" for n in ntrs])

        for i in range(len(ntrs)):
            for j in range(len(abios)):
                val = mat[i, j]
                if np.isnan(val):
                    txt, col = "NR", "#333333"
                else:
                    txt = f"{int(val)}"
                    col = "white" if val < 170 else "#111111"
                ax.text(j, i, txt, ha="center", va="center", color=col, fontsize=9.2, fontweight="bold")

    axes[1, 0].set_xlabel(r"Abiotic confounder $A_{\rm C_2H_4}$ (ppm)")
    axes[1, 1].set_xlabel(r"Abiotic confounder $A_{\rm C_2H_4}$ (ppm)")
    axes[0, 0].set_ylabel(r"MIRI transits ($N_{\rm tr}$)")
    axes[1, 0].set_ylabel(r"MIRI transits ($N_{\rm tr}$)")

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), pad=0.025, fraction=0.032)
    cbar.set_label(r"Calibrated 90% detection threshold $A_{90}$ (ppm)")
    cbar.set_ticks([60, 100, 150, 250, 400])
    cbar.set_ticklabels(["60", "100", "150", "250", "400"])

    fig.savefig(os.path.join(FIG_DIR, "fig3_sensitivity_heatmap.pdf"))
    plt.close(fig)
    print("Saved fig3_sensitivity_heatmap.pdf")


# ---------------------------------------------------------------------------
# Figure 4: K2-18 b Follow-Up Transit Forecast (Testing 3-4 Transit Claim)
# ---------------------------------------------------------------------------
def make_fig4():
    k218 = SIM["k218_forecast"]
    nf = REF["R5_noise_floor_15ppm"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for idx, (cov, title) in enumerate([("MIRI", "(a) MIRI-only (6–12 $\\mu$m)"),
                                         ("JOINT", "(b) Joint NIR+MIR (0.8–12 $\\mu$m)")]):
        ax = axes[idx]
        g0 = sorted([r for r in k218 if r["coverage"] == cov and r["gamma"] == 0.0], key=lambda x: x["n_tr"])
        g5 = sorted([r for r in k218 if r["coverage"] == cov and r["gamma"] == 0.5], key=lambda x: x["n_tr"])
        nt = [r["n_tr"] for r in g0]

        ax.axvspan(3, 4, color=C_YELLOW, alpha=0.20, zorder=0, label="Madhusudhan+25 est. (16–24 h)")
        ax.plot(nt, [r["pow_flat_3sig"]*100 for r in g0], "o:", color="#777777", lw=1.3, ms=3.5, label=r"Naive flat-line ($3\sigma$, $\gamma=0$)")
        ax.plot(nt, [r["pow_abio_cal05"]*100 for r in g0], "s-", color=C_SKY, ms=3.8, label=r"Abiotic cal. (5% FAR, $\gamma=0$)")
        ax.plot(nt, [r["pow_abio_3sig"]*100 for r in g0], "D-", color=C_BLUE, lw=2.0, ms=4.0, label=r"Abiotic ($3\sigma$, $\gamma=0$)")
        ax.plot(nt, [r["pow_abio_3sig"]*100 for r in g5], "D--", color=C_ORANGE, lw=1.8, ms=4.0, label=r"Abiotic ($3\sigma$, $\gamma=0.5$)")
        ax.plot(nt, [r["pow_disc_dmds_05"]*100 for r in g0], "^-.", color=C_GREEN, ms=4.0, label=r"DMS vs. DMDS (5% FAR, $\gamma=0$)")

        if cov == "MIRI":
            nf_n = [r["n_tr"] for r in nf]
            nf_p = [r["pow_3sig_15ppm_floor"]*100 for r in nf]
            nf_lo = [r["ci95"][0]*100 for r in nf]
            nf_hi = [r["ci95"][1]*100 for r in nf]
            ax.errorbar(nf_n, nf_p, yerr=[np.array(nf_p)-np.array(nf_lo), np.array(nf_hi)-np.array(nf_p)],
                        fmt="x", color=C_DARK, ms=4.8, lw=1.0, capsize=2.5, label=r"Abiotic ($3\sigma$, 15 ppm floor)")

        ax.axhline(90.0, color=C_DARK, ls="--", lw=0.9, alpha=0.7)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel(r"JWST MIRI transits ($N_{\rm tr}$; 5.85 h each)")
        ax.set_xlim(0.5, 22)
        ax.set_ylim(-2, 104)
        ax.grid(alpha=0.22, lw=0.6)

        # Top axis in hours
        ax_top = ax.twiny()
        ax_top.set_xlim(0.5 * 5.85, 22 * 5.85)
        ax_top.set_xlabel("MIRI observing time (hours)", fontsize=8.5)
        ax_top.tick_params(labelsize=8.0)

    axes[0].set_ylabel("Detection / discrimination power (%)")
    axes[0].legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.0)
    fig.savefig(os.path.join(FIG_DIR, "fig4_k218_forecast.pdf"))
    plt.close(fig)
    print("Saved fig4_k218_forecast.pdf")


# ---------------------------------------------------------------------------
# Figure 5: DMS vs. DMDS Discrimination & Mixture Asymmetry
# ---------------------------------------------------------------------------
def make_fig5():
    dmds = SIM["dmds"]
    mix = REF["R4_dms_dmds_mixture_Ntr6"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw={"wspace": 0.24})

    # Left panel: Discrimination power vs N_tr at A_sulfur = 120 ppm
    for cov, gam, col, ls, mk, lab in [
        ("MIRI", 0.0, C_BLUE, "-", "o", r"MIRI-only, $\gamma=0$"),
        ("JOINT", 0.0, C_SKY, "--", "s", r"Joint NIR+MIR, $\gamma=0$"),
        ("MIRI", 0.5, C_ORANGE, "-", "^", r"MIRI-only, $\gamma=0.5$"),
        ("JOINT", 0.5, C_PURPLE, "--", "D", r"Joint NIR+MIR, $\gamma=0.5$"),
    ]:
        rows = sorted([r for r in dmds if r["coverage"] == cov and r["gamma"] == gam and r["a_sulfur"] == 120.0],
                      key=lambda x: x["n_tr"])
        ax1.plot([r["n_tr"] for r in rows], [r["pow_disc_dms_vs_dmds"]*100 for r in rows],
                 ls=ls, marker=mk, color=col, ms=4.2, label=lab)
    ax1.axhline(90.0, color=C_DARK, ls="--", lw=0.9, alpha=0.7)
    ax1.set_title(r"(a) Rejecting DMDS ($A_{\rm DMS}=120$ ppm)", fontsize=9.3)
    ax1.set_xlabel(r"MIRI transits ($N_{\rm tr}$)")
    ax1.set_ylabel("Discrimination power (%)")
    ax1.set_xlim(0.5, 22)
    ax1.set_ylim(-2, 104)
    ax1.grid(alpha=0.22, lw=0.6)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.6)

    # Right panel: DMS + DMDS mixture curve at N_tr = 6 (MIRI, gamma=0)
    f_vals = [r["f_dmds"] for r in mix]
    ax2.plot(f_vals, [r["pow_dms_above_abio"]*100 for r in mix], "o-", color=C_SKY, label="DMS detected above abiotic")
    ax2.plot(f_vals, [r["pow_dms_over_dmds"]*100 for r in mix], "s-", color=C_BLUE, lw=2.0, label="Reject DMDS in favor of DMS")
    ax2.plot(f_vals, [r["pow_dmds_over_dms"]*100 for r in mix], "^--", color=C_ORANGE, lw=2.0, label="Reject DMS in favor of DMDS")
    ax2.axhline(5.0, color=C_DARK, ls=":", lw=0.9, alpha=0.7)
    ax2.set_title(r"(b) Organosulfur mixture ($N_{\rm tr}=6$, 120 ppm)", fontsize=9.3)
    ax2.set_xlabel(r"DMDS fraction $f_{\rm DMDS} = A_{\rm DMDS}/(A_{\rm DMS}+A_{\rm DMDS})$")
    ax2.set_ylabel("Trigger / rejection rate (%)")
    ax2.set_xlim(-0.03, 1.03)
    ax2.set_ylim(-2, 104)
    ax2.grid(alpha=0.22, lw=0.6)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.0)

    fig.savefig(os.path.join(FIG_DIR, "fig5_dmds_mixture.pdf"))
    plt.close(fig)
    print("Saved fig5_dmds_mixture.pdf")


# ---------------------------------------------------------------------------
# Figure 6: Referee Stress-Test Diagnostics (3-Panel)
# ---------------------------------------------------------------------------
def make_fig6():
    r3 = REF["R3_boundary_sweep"]["sweep"]
    r1 = REF["R1_covariance_misspec"]
    r4 = REF["R4_extra_confounders"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.85), gridspec_kw={"wspace": 0.30})

    # Panel (a): Composite-null boundary FAR sweep
    a_c2 = [row["a_c2h4"] for row in r3]
    ax1.plot(a_c2, [row["far_emp95"]*100 for row in r3], "^--", color=C_ORANGE, ms=4, label=r"Emp. 95% ($q=1.93$)")
    ax1.plot(a_c2, [row["far_wilks"]*100 for row in r3], "s-", color=C_SKY, ms=4, label=r"Wilks@60 ($q=2.29$)")
    ax1.plot(a_c2, [row["far_nom05"]*100 for row in r3], "o-", color=C_BLUE, lw=2.0, ms=4, label=r"Interior ($q=2.71$)")
    ax1.axhline(5.0, color=C_DARK, ls="--", lw=0.9)
    ax1.set_title("(a) Null boundary FAR", fontsize=9.0)
    ax1.set_xlabel(r"True $A_{\rm C_2H_4}$ (ppm)")
    ax1.set_ylabel("Held-out FAR (%)")
    ax1.set_ylim(0, 9.8)
    ax1.grid(alpha=0.22, lw=0.6)
    ax1.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.92)

    # Panel (b): Covariance misspecification & estimated gamma_hat
    labels = ["AR(0.3)", "AR(0.5)", "AR(0.7)", "GP-SE"]
    x = np.arange(len(labels))
    w = 0.26
    ax2.bar(x - w, [r["far_white_nom05"]*100 for r in r1], width=w, color=C_ORANGE, label="White fit")
    ax2.bar(x, [r["far_fixed_g05_cal"]*100 for r in r1], width=w, color=C_SKY, label=r"Fixed $\gamma=0.5$")
    ax2.bar(x + w, [r["far_est_gls_nom05"]*100 for r in r1], width=w, color=C_BLUE, label=r"Est. $\hat{\gamma}$ GLS")
    ax2.axhline(5.0, color=C_DARK, ls="--", lw=0.9)
    ax2.set_title("(b) Red-noise misspec.", fontsize=9.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6, rotation=15)
    ax2.set_ylabel("Held-out FAR (%)")
    ax2.set_ylim(0, 9.8)
    ax2.grid(alpha=0.22, lw=0.6, axis="y")
    ax2.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.92)

    # Panel (c): Expanded confounders (C3H4, CH3SH) 1-transit sigma_DMS
    cats = ["Base\nabiotic", "+C$_3$H$_4$", "+CH$_3$SH", "+Both"]
    xc = np.arange(len(cats))
    m_vals = [r4[0]["sig_base_ppm"], r4[0]["sig_plus_C3H4_ppm"], r4[0]["sig_plus_CH3SH_ppm"], r4[0]["sig_plus_both_ppm"]]
    j_vals = [r4[1]["sig_base_ppm"], r4[1]["sig_plus_C3H4_ppm"], r4[1]["sig_plus_CH3SH_ppm"], r4[1]["sig_plus_both_ppm"]]
    w2 = 0.35
    ax3.bar(xc - w2/2, m_vals, width=w2, color=C_BLUE, label="MIRI-only")
    ax3.bar(xc + w2/2, j_vals, width=w2, color=C_GREEN, label="Joint NIR+MIR")
    ax3.set_title(r"(c) Extra confounders", fontsize=9.0)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats, fontsize=7.5)
    ax3.set_ylabel(r"1-transit $\sigma_{\rm DMS}$ (ppm)")
    ax3.set_ylim(0, 190)
    ax3.grid(alpha=0.22, lw=0.6, axis="y")
    ax3.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.92)

    fig.savefig(os.path.join(FIG_DIR, "fig6_referee_diagnostics.pdf"))
    plt.close(fig)
    print("Saved fig6_referee_diagnostics.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("All 6 vector PDF figures generated successfully.")
