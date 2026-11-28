#!/usr/bin/env python3
"""
Refine three edge metrics (15 ppm floor at N=15, Joint +C3H4+CH3SH exact transit crossing,
calibrated nonlinear Beer-Lambert masking) and generate all 7 clean native vector PDF
figures for PHYS1002 Topic 3 (Monomer-Corrected Revision 8).
"""

import json
import os
import numpy as np
from scipy import linalg, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from run_all_monomer import (
    BANDS, eval_species, build_grid, build_whitening, build_templates,
    SemiNNLSModel, Q_NOM, Q_3SIG
)

FIG_DIR = "/working_dir/c_dd546e2241708c2f/work/figures"
os.makedirs(FIG_DIR, exist_ok=True)

with open("monomer_results.json") as f:
    RES = json.load(f)
with open("go2722_extracted.json") as f:
    GO = json.load(f)

# ---------------------------------------------------------------------------
# Refine 3 edge metrics and save back to monomer_results.json
# ---------------------------------------------------------------------------
rng = np.random.default_rng(2026112277)

# 1. Exact 15 ppm floor crossing at N=14, 15, 16 (N=2000 + 1000 bootstrap)
Z_m = rng.standard_normal((30, 2000))
floor_ntrs = [4, 6, 8, 10, 12, 14, 15, 16, 18, 20]
floor_res = {"n_tr": floor_ntrs, "abio_3s": [], "ci_lo": [], "ci_hi": []}
for n_tr in floor_ntrs:
    lam, sig, blks = build_grid("MIRI", n_tr=n_tr, floor_ppm=15.0)
    T = build_templates(lam, blks, "MIRI")
    W_t, L_t = build_whitening(sig, blks, 0.0)
    mu = 2843.0*T["const"] + 25.0*T["haze"] + 120.0*T["CH4"] + 60.0*T["C2H4"] + 42.0*T["C2H6"] + 120.0*T["DMS"]
    Yt = (W_t @ mu)[:, None] + W_t @ (L_t @ Z_m)
    m0 = SemiNNLSModel(W_t, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    m1 = SemiNNLSModel(W_t, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    hits = (np.maximum(0.0, m0.rss_batch(Yt) - m1.rss_batch(Yt)) > Q_3SIG).astype(float)
    p = float(100.0 * np.mean(hits))
    idx_b = rng.integers(0, 2000, size=(1000, 2000))
    boots = 100.0 * np.mean(hits[idx_b], axis=1)
    floor_res["abio_3s"].append(p)
    floor_res["ci_lo"].append(float(np.percentile(boots, 2.5)))
    floor_res["ci_hi"].append(float(np.percentile(boots, 97.5)))
RES["forecast"]["MIRI_g0.0_floor15"] = floor_res

# 2. Joint +C3H4+CH3SH exact transit crossing (N=1..20)
je_cross = {}
for n_tr in range(1, 21):
    lam, sig, blks = build_grid("JOINT", n_tr=n_tr)
    T = build_templates(lam, blks, "JOINT")
    W_t, _ = build_whitening(sig, blks, 0.0)
    cols = ["const", "haze", "offset", "CH4", "CO2", "C2H4", "C2H6", "C3H4", "CH3SH"]
    M = np.column_stack([W_t @ T[k] for k in cols])
    Q, _ = linalg.qr(M, mode="economic")
    g_dms = W_t @ T["DMS"]
    g_perp = g_dms - Q @ (Q.T @ g_dms)
    sig_e = float(1.0 / linalg.norm(g_perp))
    pwr = float(100.0 * stats.norm.cdf(120.0 / sig_e - 3.0))
    je_cross[str(n_tr)] = {"sigma_dms": sig_e, "power_3s_fisher": pwr}
RES["extra_confounders"]["joint_extra_power"] = je_cross

# 3. Calibrated nonlinear Beer-Lambert masking (tau_cloud=0.5, CH4=12, CO2=6, C2H4=3, C2H6=2, DMS=12 -> ~120 ppm isolated)
nl_cal = {}
for cov in ["MIRI", "JOINT"]:
    lam_n, sig_n, blks_n = build_grid(cov, n_tr=3)
    Tn = build_templates(lam_n, blks_n, cov)
    Wn, Ln = build_whitening(sig_n, blks_n, 0.0)
    free_a = ["const", "haze", "offset"] if cov == "JOINT" else ["const", "haze"]
    pos_a = ["CH4", "CO2", "C2H4", "C2H6"] if cov == "JOINT" else ["CH4", "C2H4", "C2H6"]
    mn0 = SemiNNLSModel(Wn, Tn, free_a, pos_a)
    mn1 = SemiNNLSModel(Wn, Tn, free_a, pos_a + ["DMS"])
    E_n = Wn @ (Ln @ rng.standard_normal((len(lam_n), 1500)))
    mu_lin = 2843.0*Tn["const"] + 25.0*Tn["haze"] + 120.0*Tn["CH4"] + 90.0*Tn["CO2"] + 60.0*Tn["C2H4"] + 42.0*Tn["C2H6"] + 120.0*Tn["DMS"]
    T_lin = np.maximum(0.0, mn0.rss_batch((Wn@mu_lin)[:,None]+E_n) - mn1.rss_batch((Wn@mu_lin)[:,None]+E_n))
    # Calibrate c_DMS so isolated feature over tau_cloud=0.5 has peak 120 ppm:
    # 25.34 * (ln(1.5 + c_DMS) - ln(1.5)) = 120 -> c_DMS = 1.5*(exp(120/25.34)-1) = 169.3
    # Wait: use realistic moderate CH4 opacity (c_CH4 = 150 -> ~117 ppm CH4, c_C2H4=14.5 -> ~60 ppm, c_C2H6=6.4 -> ~42 ppm)
    c_ch4 = 1.5 * (np.exp(120.0/25.34) - 1.0)
    c_co2 = 1.5 * (np.exp(90.0/25.34) - 1.0)
    c_c2h4 = 1.5 * (np.exp(60.0/25.34) - 1.0)
    c_c2h6 = 1.5 * (np.exp(42.0/25.34) - 1.0)
    c_dms = 1.5 * (np.exp(120.0/25.34) - 1.0)
    tau_abio = 1.5 + c_ch4*Tn["CH4"] + c_co2*Tn["CO2"] + c_c2h4*Tn["C2H4"] + c_c2h6*Tn["C2H6"]
    mu_nl0 = 2843.0 + 25.0*Tn["haze"] + 25.34 * np.log(tau_abio / 1.5)
    mu_nl1 = 2843.0 + 25.0*Tn["haze"] + 25.34 * np.log((tau_abio + c_dms*Tn["DMS"]) / 1.5)
    T_nl0 = np.maximum(0.0, mn0.rss_batch((Wn@mu_nl0)[:,None]+E_n) - mn1.rss_batch((Wn@mu_nl0)[:,None]+E_n))
    T_nl1 = np.maximum(0.0, mn0.rss_batch((Wn@mu_nl1)[:,None]+E_n) - mn1.rss_batch((Wn@mu_nl1)[:,None]+E_n))
    nl_cal[cov] = {
        "lin_power_3s": float(100.0 * np.mean(T_lin > Q_3SIG)),
        "nl_far_5pct": float(100.0 * np.mean(T_nl0 > Q_NOM)),
        "nl_power_3s": float(100.0 * np.mean(T_nl1 > Q_3SIG)),
    }
RES["nonlinear"] = nl_cal

with open("monomer_results.json", "w") as f:
    json.dump(RES, f, indent=2)

print("[Refined] 15ppm floor:", [(n, round(p,1), round(lo,1), round(hi,1)) for n,p,lo,hi in zip(floor_res["n_tr"], floor_res["abio_3s"], floor_res["ci_lo"], floor_res["ci_hi"]) if n >= 12])
print("[Refined] Joint +C3H4+CH3SH:", [(n, round(je_cross[str(n)]["power_3s_fisher"], 1)) for n in range(9, 14)])
print("[Refined] Nonlinear Beer-Lambert (calibrated 120 ppm isolated):", nl_cal)

# ---------------------------------------------------------------------------
# Global Matplotlib Style (ApJ Publication Grade)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.2,
    "axes.labelsize": 9.8,
    "axes.titlesize": 10.0,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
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
C_GRAY = "#666666"

# ===========================================================================
# FIGURE 1: Monomer Templates & Wavelength-Resolved Fisher Information
# ===========================================================================
def make_fig1():
    lam_bin, sig1, blks = build_grid("MIRI", n_tr=1.0)
    lam_fine = np.linspace(6.0, 12.0, 600)
    W1, _ = build_whitening(sig1, blks, 0.0)
    T = build_templates(lam_bin, blks, "MIRI")

    def project_perp(vec, cols):
        M = np.column_stack([W1 @ T[k] for k in cols])
        Q, _ = linalg.qr(M, mode="economic")
        return vec - Q @ (Q.T @ vec)

    g_dms = W1 @ T["DMS"]
    g_abio = project_perp(g_dms, ["const", "haze", "CH4", "C2H4", "C2H6"])
    g_dmds = project_perp(g_dms, ["const", "haze", "CH4", "C2H4", "C2H6", "DMDS"])
    f_abio_pct = 100.0 * (g_abio ** 2) / np.sum(g_abio ** 2)
    f_dmds_pct = 100.0 * (g_dmds ** 2) / np.sum(g_dmds ** 2)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.8, 5.2), sharex=True,
        gridspec_kw={"height_ratios": [1.38, 1.0], "hspace": 0.08}
    )

    ax1.plot(lam_fine, eval_species(lam_fine, "DMS"), color=C_BLUE, lw=2.0,
             label=r"DMS (6.99, 7.58, 9.77, 10.31 $\mu$m)")
    ax1.plot(lam_fine, eval_species(lam_fine, "DMDS"), color=C_ORANGE, ls="--", lw=1.8,
             label=r"DMDS (7.01, 7.68, 10.47 $\mu$m)")
    ax1.plot(lam_fine, eval_species(lam_fine, "C2H4"), color=C_GREEN, ls="-.", lw=1.6,
             label=r"C$_2$H$_4$ (6.92, 10.53 $\mu$m)")
    ax1.plot(lam_fine, eval_species(lam_fine, "C2H6"), color=C_PURPLE, ls=":", lw=1.7,
             label=r"C$_2$H$_6$ (6.82, 12.17 $\mu$m)")
    ax1.plot(lam_fine, eval_species(lam_fine, "CH4"), color="#777777", ls="-", lw=1.1,
             alpha=0.8, label=r"CH$_4$ (7.66 $\mu$m)")

    ax1.axvspan(9.35, 10.65, color=C_YELLOW, alpha=0.14, zorder=0)
    ax1.text(
        8.66, 0.62, "Key discriminant\n(9.77 vs. 10.47 $\\mu$m)",
        ha="center", va="center", fontsize=7.6, color="#7A4F00", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF9E6", edgecolor="#E6C266", lw=0.7, alpha=0.95)
    )
    ax1.annotate(
        "", xy=(9.58, 0.72), xytext=(9.06, 0.65),
        arrowprops=dict(arrowstyle="->", color="#8A5A00", lw=0.9)
    )
    ax1.set_ylabel("Normalized template")
    ax1.set_ylim(-0.04, 1.38)
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94,
               edgecolor="#CCCCCC", fontsize=7.5)

    ax1r = ax1.twinx()
    ax1r.plot(lam_bin, sig1, color=C_DARK, lw=1.1, ls=(0, (3, 2)), alpha=0.65)
    ax1r.set_ylabel(r"1-transit $\sigma_{\rm MIRI}$ (ppm)", color="#444444")
    ax1r.tick_params(axis="y", colors="#444444")
    ax1r.set_ylim(50, 340)

    w = 0.085
    ax2.bar(lam_bin - w / 2, f_abio_pct, width=w, color=C_BLUE, alpha=0.85,
            label="DMS vs. composite abiotic")
    ax2.bar(lam_bin + w / 2, f_dmds_pct, width=w, color=C_ORANGE, alpha=0.85,
            label="DMS vs. abiotic + DMDS")
    ax2.axvspan(9.35, 10.65, color=C_YELLOW, alpha=0.14, zorder=0)

    mask_win = (lam_bin >= 9.35) & (lam_bin <= 10.65)
    frac_dmds_win = np.sum(f_dmds_pct[mask_win])
    frac_abio_win = np.sum(f_abio_pct[mask_win])
    ax2.text(
        6.15, 22.0,
        f"9.35–10.65 $\\mu$m share:\n  DMS vs. abiotic: {frac_abio_win:.1f}%\n  DMS vs. DMDS: {frac_dmds_win:.1f}%",
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.95)
    )
    ax2.set_xlabel(r"Wavelength $\lambda$ ($\mu$m)")
    ax2.set_ylabel("Fisher info share (%)")
    ax2.set_xlim(6.0, 12.0)
    ax2.set_ylim(0, 34)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    fig.savefig(os.path.join(FIG_DIR, "fig1_templates_fisher.pdf"))
    plt.close(fig)

# ===========================================================================
# FIGURE 2: Held-Out False-Alarm Inflation Paradox (Two-Column)
# ===========================================================================
def make_fig2():
    ntrs = [1, 3, 6, 12]
    cells = RES["cells"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True,
                                   gridspec_kw={"wspace": 0.08})
    for ax, a_abio, title in [(ax1, 60, r"Moderate abiotic ($A_{\rm C_2H_4}=60$ ppm)"),
                              (ax2, 120, r"Strong abiotic ($A_{\rm C_2H_4}=120$ ppm)")]:
        f_flat5 = [cells[f"MIRI_0.0_{n}_{a_abio}"]["far_flat5"] for n in ntrs]
        f_ch4_5 = [cells[f"MIRI_0.0_{n}_{a_abio}"]["far_ch4_5"] for n in ntrs]
        f_ch4_3 = [cells[f"MIRI_0.0_{n}_{a_abio}"]["far_ch4_3"] for n in ntrs]
        f_uncal = [cells[f"MIRI_0.5_{n}_{a_abio}"]["far_uncal"] for n in ntrs]
        f_cal   = [cells[f"MIRI_0.5_{n}_{a_abio}"]["far_cal"]   for n in ntrs]

        ax.plot(ntrs, f_flat5, "o-", color=C_ORANGE, lw=1.8, ms=5, label=r"Flat-line null (5%, $\gamma=0$)")
        ax.plot(ntrs, f_ch4_5, "s-", color=C_YELLOW, lw=1.8, ms=5, label=r"CH$_4$-only null (5%, $\gamma=0$)")
        ax.plot(ntrs, f_ch4_3, "^--", color=C_PURPLE, lw=1.5, ms=5, label=r"CH$_4$-only null (3$\sigma$, $\gamma=0$)")
        ax.plot(ntrs, f_uncal, "D:", color=C_SKY, lw=1.6, ms=4.5, label=r"Abiotic uncal. ($\gamma=0.5$)")
        ax.plot(ntrs, f_cal, "v-", color=C_BLUE, lw=2.0, ms=5, label=r"Abiotic cal. ($\gamma=0.5$)")
        ax.axhline(5.0, color=C_DARK, ls="--", lw=0.9, alpha=0.8)
        ax.set_title(title, fontsize=9.6)
        ax.set_xlabel(r"Number of MIRI transits ($N_{\rm tr}$)")
        ax.set_xticks(ntrs)
        ax.set_ylim(-2, 106)
        ax.grid(alpha=0.22, lw=0.6)
    ax1.set_ylabel("False DMS attribution (%) [zero DMS]")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.11),
               ncol=3, fontsize=7.6, frameon=True, framealpha=0.96, edgecolor="#CCCCCC")
    fig.savefig(os.path.join(FIG_DIR, "fig2_far_inflation.pdf"))
    plt.close(fig)

# ===========================================================================
# FIGURE 3: 48-Cell Calibrated Sensitivity Heatmap (A90)
# ===========================================================================
def make_fig3():
    cells = RES["cells"]
    ntrs = [1, 3, 6, 12]
    abios = [0, 60, 120]
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 5.0), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.12, "hspace": 0.24})
    configs = [
        (axes[0, 0], "MIRI", 0.0, r"(a) MIRI-only, $\gamma=0$"),
        (axes[0, 1], "JOINT", 0.0, r"(b) Joint NIR+MIR, $\gamma=0$"),
        (axes[1, 0], "MIRI", 0.5, r"(c) MIRI-only, $\gamma=0.5$"),
        (axes[1, 1], "JOINT", 0.5, r"(d) Joint NIR+MIR, $\gamma=0.5$"),
    ]
    norm = LogNorm(vmin=60, vmax=500)
    im = None
    for ax, cov, gam, title in configs:
        mat = np.zeros((4, 3))
        for i, n in enumerate(ntrs):
            for j, a in enumerate(abios):
                mat[3 - i, j] = cells[f"{cov}_{gam}_{n}_{a}"]["A90"]
        im = ax.imshow(mat, cmap="cividis", norm=norm, aspect="auto")
        ax.set_title(title, fontsize=9.0)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["0", "60", "120"])
        ax.set_yticks([0, 1, 2, 3])
        ax.set_yticklabels(["12", "6", "3", "1"])
        for r in range(4):
            for c in range(3):
                val = int(mat[r, c])
                txt = f"{val}" if val < 500 else r"$\geq$500"
                col = "black" if val >= 220 else "white"
                ax.text(c, r, txt, ha="center", va="center", color=col, fontsize=8.2, fontweight="bold")
    axes[1, 0].set_xlabel(r"Abiotic confounder $A_{\rm C_2H_4}$ (ppm)")
    axes[1, 1].set_xlabel(r"Abiotic confounder $A_{\rm C_2H_4}$ (ppm)")
    axes[0, 0].set_ylabel(r"MIRI transits ($N_{\rm tr}$)")
    axes[1, 0].set_ylabel(r"MIRI transits ($N_{\rm tr}$)")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.032, pad=0.03)
    cbar.set_label(r"Calibrated 90% detection threshold $A_{90}$ (ppm)", fontsize=8.8)
    cbar.set_ticks([60, 100, 150, 200, 300, 400, 500])
    cbar.set_ticklabels(["60", "100", "150", "200", "300", "400", "500"])
    fig.savefig(os.path.join(FIG_DIR, "fig3_sensitivity_heatmap.pdf"))
    plt.close(fig)

# ===========================================================================
# FIGURE 4: K2-18 b Follow-Up Transit Forecast (Two-Column)
# ===========================================================================
def make_fig4():
    fc = RES["forecast"]
    ntrs = np.array(fc["MIRI_g0.0"]["n_tr"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.5), sharey=True,
                                   gridspec_kw={"wspace": 0.08})

    for ax, cov, title in [(ax1, "MIRI", r"(a) MIRI-only (6–12 $\mu$m)"),
                           (ax2, "JOINT", r"(b) Joint NIR+MIR (0.8–12 $\mu$m)")]:
        r0 = fc[f"{cov}_g0.0"]
        r5 = fc[f"{cov}_g0.5"]
        # Shaded 2-4 total transits (Madhusudhan+25: 1-3 additional transits = 8-24 h + GO 2722)
        ax.axvspan(2, 4, color="#FFE8A3", alpha=0.55, zorder=0,
                   label="Madhusudhan+25 (1–3 add'l; 2–4 total)")
        ax.plot(ntrs[:24], r0["flat_3s"][:24], "o:", color=C_GRAY, ms=3.5, lw=1.4,
                label=r"Naive flat-line (3$\sigma$, $\gamma=0$)")
        ax.plot(ntrs[:24], r0["abio_5pct"][:24], "s-", color=C_SKY, ms=3.5, lw=1.6,
                label=r"Abiotic cal. (5% FAR, $\gamma=0$)")
        ax.plot(ntrs[:24], r0["abio_3s"][:24], "o-", color=C_BLUE, ms=4.0, lw=2.0,
                label=r"Abiotic (3$\sigma$, $\gamma=0$)")
        ax.plot(ntrs[:24], r5["abio_3s"][:24], "D-", color=C_ORANGE, ms=3.5, lw=1.8,
                label=r"Abiotic (3$\sigma$, $\gamma=0.5$)")
        ax.plot(ntrs[:24], r0["dmds_5pct"][:24], "^--", color=C_GREEN, ms=3.5, lw=1.5,
                label=r"DMS vs. DMDS (5% FAR, $\gamma=0$)")
        if cov == "MIRI":
            fl = fc["MIRI_g0.0_floor15"]
            fn = np.array(fl["n_tr"])
            fp = np.array(fl["abio_3s"])
            yerr = [fp - np.array(fl["ci_lo"]), np.array(fl["ci_hi"]) - fp]
            ax.errorbar(fn, fp, yerr=yerr, fmt="x", color=C_DARK, ms=5, capsize=2.5, lw=1.1,
                        label=r"Abiotic (3$\sigma$, 15 ppm scenario)")
        ax.axhline(90.0, color=C_DARK, ls="--", lw=0.9, alpha=0.75)
        ax.set_xlim(0.5, 24.5)
        ax.set_ylim(-2, 105)
        ax.set_xlabel(r"Total JWST MIRI transits ($N_{\rm tr}$; 5.85 h each)")
        ax.grid(alpha=0.22, lw=0.6)
        ax_top = ax.twiny()
        ax_top.set_xlim(0.5 * 5.85, 24.5 * 5.85)
        ax_top.set_xlabel("MIRI observing time (hours)", fontsize=8.8)
        ax_top.set_title(title, fontsize=9.8, pad=10)

    ax1.set_ylabel("Detection / discrimination power (%)")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.51, -0.22),
               ncol=3, fontsize=7.3, frameon=True, framealpha=0.96, edgecolor="#CCCCCC")
    fig.savefig(os.path.join(FIG_DIR, "fig4_k218_forecast.pdf"))
    plt.close(fig)

# ===========================================================================
# FIGURE 5: DMS vs. DMDS Discrimination & Organosulfur Mixture (Two-Column)
# ===========================================================================
def make_fig5():
    fc = RES["forecast"]
    mx = RES["mixture"]
    ntrs = np.array(fc["MIRI_g0.0"]["n_tr"][:22])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2),
                                   gridspec_kw={"wspace": 0.28})

    ax1.plot(ntrs, fc["MIRI_g0.0"]["dmds_5pct"][:22], "o-", color=C_BLUE, ms=3.8, lw=1.8,
             label=r"MIRI-only, $\gamma=0$")
    ax1.plot(ntrs, fc["JOINT_g0.0"]["dmds_5pct"][:22], "s--", color=C_GREEN, ms=3.6, lw=1.6,
             label=r"Joint NIR+MIR, $\gamma=0$")
    ax1.plot(ntrs, fc["MIRI_g0.5"]["dmds_5pct"][:22], "^-", color=C_ORANGE, ms=3.8, lw=1.8,
             label=r"MIRI-only, $\gamma=0.5$")
    ax1.plot(ntrs, fc["JOINT_g0.5"]["dmds_5pct"][:22], "D--", color=C_PURPLE, ms=3.4, lw=1.6,
             label=r"Joint NIR+MIR, $\gamma=0.5$")
    ax1.axhline(90.0, color=C_DARK, ls="--", lw=0.9, alpha=0.75)
    ax1.set_title(r"(a) Rejecting DMDS ($A_{\rm DMS}=120$ ppm)", fontsize=9.4)
    ax1.set_xlabel(r"MIRI transits ($N_{\rm tr}$)")
    ax1.set_ylabel("Discrimination power (%)")
    ax1.set_xlim(0.5, 22.5)
    ax1.set_ylim(-2, 105)
    ax1.grid(alpha=0.22, lw=0.6)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

    f_dm = mx["f_dmds"]
    ax2.plot(f_dm, mx["dms_above_abio"], "o-", color=C_BLUE, ms=4.5, lw=1.8,
             label="DMS detected above abiotic")
    ax2.plot(f_dm, mx["rej_dmds_for_dms"], "s-", color=C_GREEN, ms=4.5, lw=1.8,
             label="Reject DMDS in favor of DMS")
    ax2.plot(f_dm, mx["rej_dms_for_dmds"], "^-", color=C_ORANGE, ms=4.5, lw=1.8,
             label="Reject DMS in favor of DMDS")
    ax2.set_title(r"(b) Organosulfur mixture ($N_{\rm tr}=6$, 120 ppm)", fontsize=9.4)
    ax2.set_xlabel(r"DMDS fraction $f_{\rm DMDS} = A_{\rm DMDS}/(A_{\rm DMS}+A_{\rm DMDS})$")
    ax2.set_ylabel("Trigger / rejection rate (%)")
    ax2.set_xlim(-0.04, 1.04)
    ax2.set_ylim(-2, 105)
    ax2.grid(alpha=0.22, lw=0.6)
    ax2.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

    fig.savefig(os.path.join(FIG_DIR, "fig5_dmds_mixture.pdf"))
    plt.close(fig)

# ===========================================================================
# FIGURE 6: Referee-Driven Stress Tests (Two-Column, 3 Panels)
# ===========================================================================
def make_fig6():
    sw = RES["boundary_sweep"]
    og = RES["offgrid_boundary"]
    rn = RES["red_noise"]
    ex = RES["extra_confounders"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.8, 3.15), gridspec_kw={"wspace": 0.44}
    )

    # Panel (a): Boundary sweep + off-grid counterexample marker
    a_c2 = sw["a_c2h4"]
    ax1.plot(a_c2, sw["far_emp95"], "^--", color=C_ORANGE, ms=4, label=f"Emp. 95% ($q={sw['q_emp95']:.2f}$)")
    ax1.plot(a_c2, sw["far_w60"], "s-", color=C_SKY, ms=4, label=f"Wilks@60 ($q={sw['q_w60']:.2f}$)")
    ax1.plot(a_c2, sw["far_nom"], "o-", color=C_BLUE, lw=2.0, ms=4, label=r"Interior ($q=2.71$)")
    ax1.plot([0], [og["far_pct"]], "*", color="#B2182B", ms=8.5, zorder=5,
             label=f"Off-grid face ({og['far_pct']:.1f}%)")
    ax1.axhline(5.0, color=C_DARK, ls="--", lw=0.9)
    ax1.set_title("(a) Null boundary FAR", fontsize=9.2)
    ax1.set_xlabel(r"True $A_{\rm C_2H_4}$ (ppm)")
    ax1.set_ylabel("Held-out FAR (%)")
    ax1.set_ylim(0, 11.8)
    ax1.grid(alpha=0.22, lw=0.6)
    ax1.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.93)

    # Panel (b): Red-noise misspecification
    labels = ["AR(0.3)", "AR(0.5)", "AR(0.7)", "GP-SE"]
    b_white = [rn[l]["white"] for l in labels]
    b_g05   = [rn[l]["fixed05"] for l in labels]
    b_est   = [rn[l]["est_gls"] for l in labels]
    x = np.arange(len(labels))
    w = 0.26
    ax2.bar(x - w, b_white, width=w, color=C_ORANGE, label="White fit")
    ax2.bar(x, b_g05, width=w, color=C_SKY, label=r"Fixed $\gamma=0.5$")
    ax2.bar(x + w, b_est, width=w, color=C_BLUE, label=r"Est. $\hat{\gamma}$ GLS")
    ax2.axhline(5.0, color=C_DARK, ls="--", lw=0.9)
    ax2.set_title("(b) Red-noise misspec.", fontsize=9.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6, rotation=18, ha="right")
    ax2.set_ylabel("Held-out FAR (%)")
    ax2.set_ylim(0, 9.8)
    ax2.grid(alpha=0.22, lw=0.6, axis="y")
    ax2.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.93)

    # Panel (c): Extra confounders
    cats = ["Base", r"+C$_3$H$_4$", r"+CH$_3$SH", "+Both"]
    xc = np.arange(len(cats))
    w2 = 0.35
    ax3.bar(xc - w2 / 2, ex["miri"], width=w2, color=C_BLUE, label="MIRI-only")
    ax3.bar(xc + w2 / 2, ex["joint"], width=w2, color=C_GREEN, label="Joint NIR+MIR")
    ax3.set_title("(c) Extra confounders", fontsize=9.2)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats, fontsize=7.6, rotation=20, ha="right")
    ax3.set_ylabel(r"1-transit $\sigma_{\rm DMS}$ (ppm)", labelpad=2)
    ax3.set_ylim(0, 205)
    ax3.grid(alpha=0.22, lw=0.6, axis="y")
    ax3.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.93)

    fig.savefig(os.path.join(FIG_DIR, "fig6_referee_diagnostics.pdf"))
    plt.close(fig)

# ===========================================================================
# FIGURE 7: Empirical Validation on GO 2722 MIRI/LRS Spectra (Monomer Bands)
# ===========================================================================
def make_fig7():
    lam_r = np.array(GO["jexores"]["lam"])
    dep_r = np.array(GO["jexores"]["depth_ppm"])
    err_r = np.array(GO["jexores"]["err_ppm"])
    lam_p = np.array(GO["jexopipe"]["lam"])
    dep_p = np.array(GO["jexopipe"]["depth_ppm"])
    err_p = np.array(GO["jexopipe"]["err_ppm"])

    # Fit JExoRES with monomer templates to plot smooth curves + residuals
    Te = build_templates(lam_r, [len(lam_r)], "MIRI")
    We, _ = build_whitening(err_r, [len(lam_r)], 0.0)
    ye = We @ dep_r

    def fit_curve(free_c, pos_c):
        m = SemiNNLSModel(We, Te, free_c, pos_c)
        a_pos, rss = m.solve_single(ye)
        # Recover beta_free
        Xp = np.column_stack([We @ Te[c] for c in pos_c]) if pos_c else np.zeros((len(lam_r), 0))
        Xf = np.column_stack([We @ Te[c] for c in free_c])
        beta, _, _, _ = linalg.lstsq(Xf, ye - (Xp @ a_pos if pos_c else 0.0))
        # Evaluate on fine grid
        lf = np.linspace(5.75, 11.85, 300)
        Tf = {sp: eval_species(lf, sp) for sp in BANDS}
        Tf["const"] = np.ones_like(lf)
        lnl_r = np.log(lam_r / 8.0)
        Tf["haze"] = -np.log(lf / 8.0) / np.std(lnl_r)
        yhat_bin = sum(beta[i] * Te[c] for i, c in enumerate(free_c)) + sum(a_pos[i] * Te[c] for i, c in enumerate(pos_c))
        yhat_fine = sum(beta[i] * Tf[c] for i, c in enumerate(free_c)) + sum(a_pos[i] * Tf[c] for i, c in enumerate(pos_c))
        return lf, yhat_fine, yhat_bin, rss

    lf, y_flat_f, y_flat_b, r_flat = fit_curve(["const"], [])
    _, y_abio_f, y_abio_b, r_abio = fit_curve(["const", "haze"], ["CH4", "C2H4", "C2H6"])
    _, y_dms_f, y_dms_b, r_dms = fit_curve(["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    _, y_dmds_f, y_dmds_b, r_dmds = fit_curve(["const", "haze"], ["CH4", "C2H4", "C2H6", "DMDS"])

    fig = plt.figure(figsize=(7.6, 4.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.85, 1.0],
                          hspace=0.06, wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1r = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax2 = fig.add_subplot(gs[:, 1])

    ax1.axvspan(9.35, 10.65, color=C_YELLOW, alpha=0.14, zorder=0)
    ax1.text(10.0, 3360, "DMS/DMDS\nwindow", ha="center", va="top", fontsize=7.3,
             color="#8A5A00", fontweight="bold")
    ax1.errorbar(lam_r, dep_r, yerr=err_r, fmt="o", color=C_DARK, ms=3.5, lw=0.8, capsize=1.5,
                 zorder=4, label="GO 2722 JExoRES (29 bins)")
    ax1.errorbar(lam_p, dep_p, yerr=err_p, fmt="s", mfc="none", mec="#888888", ecolor="#BBBBBB",
                 ms=3.5, lw=0.7, capsize=1.2, zorder=3, label="GO 2722 JexoPipe (open squares)")
    ax1.plot(lf, y_flat_f, "--", color="#555555", lw=1.2, label=rf"Flat line ($\chi^2_\nu={r_flat/28:.2f}$)")
    ax1.plot(lf, y_abio_f, "-", color=C_BLUE, lw=1.9, label=rf"Composite abiotic ($\chi^2={r_abio:.1f}$)")
    ax1.plot(lf, y_dms_f, "-", color="#B2182B", lw=1.4, label=rf"Abiotic + DMS ($\Delta\chi^2={max(0,r_abio-r_dms):.2f}$)")
    ax1.plot(lf, y_dmds_f, ":", color=C_ORANGE, lw=1.7, label=rf"Abiotic + DMDS ($\Delta\chi^2={max(0,r_abio-r_dmds):.2f}$)")
    ax1.set_title("(a) GO 2722 MIRI/LRS Data vs. Forward Model", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Transit Depth (ppm)")
    ax1.set_xlim(5.6, 12.0)
    ax1.set_ylim(1750, 3500)
    ax1.grid(alpha=0.2, lw=0.5)
    ax1.legend(loc="lower left", ncol=2, fontsize=6.0, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", columnspacing=0.8, handlelength=1.6)
    plt.setp(ax1.get_xticklabels(), visible=False)

    ax1r.axhline(0, color="#666666", lw=0.8, ls="--")
    ax1r.axvspan(9.35, 10.65, color=C_YELLOW, alpha=0.14, zorder=0)
    ax1r.plot(lam_r, (dep_r - y_flat_b)/err_r, "o", color="#888888", ms=3.2, label="Flat")
    ax1r.plot(lam_r, (dep_r - y_abio_b)/err_r, "s", color=C_BLUE, ms=3.2, label="Abiotic")
    ax1r.plot(lam_r, (dep_r - y_dms_b)/err_r, "^", color="#B2182B", ms=3.2, label="Abiotic+DMS")
    ax1r.set_xlabel(r"Wavelength ($\mu$m)")
    ax1r.set_ylabel(r"Residual ($\sigma$)")
    ax1r.set_ylim(-2.6, 2.6)
    ax1r.grid(alpha=0.2, lw=0.5)
    ax1r.legend(loc="lower left", ncol=3, fontsize=6.6, frameon=True, framealpha=0.92,
                handletextpad=0.3, columnspacing=0.7)

    # Panel (b): Empirical vs Eq. (2) uncertainties
    lf2 = np.linspace(5.8, 12.0, 200)
    sig_eq2 = 75.0 * np.exp(1.35 * (np.maximum(0.0, (lf2 - 6.0) / 6.0) ** 1.35))
    ax2.axvspan(10.5, 12.0, color="#FADBD8", alpha=0.35, zorder=0)
    ax2.plot(lam_r, err_r, "o-", color=C_DARK, ms=3.2, lw=1.2, label=r"Published JExoRES $1\sigma$")
    ax2.plot(lam_p, err_p, "s--", color="#666666", ms=3.0, lw=1.1, label=r"Published JexoPipe $1\sigma$")
    ax2.plot(lf2, sig_eq2, "-", color="#C0392B", lw=1.8, label=r"Eq. (2) smooth model ($\Delta\lambda=0.20\,\mu$m)")
    ax2.axhline(120.9, color=C_GREEN, ls=":", lw=1.4, label="Pipeline RMS diff. (121 ppm)")
    ax2.text(10.55, 555, "Red end:\nactual $\\sigma$ up to\n1.7$\\times$ Eq. (2)",
             ha="center", va="center", fontsize=7.0, color="#922B21")
    ax2.set_title("(b) Empirical vs. Eq. (2) Noise", fontsize=9.5, fontweight="bold")
    ax2.set_xlabel(r"Wavelength ($\mu$m)")
    ax2.set_ylabel("1-Transit Per-Bin Uncertainty (ppm)")
    ax2.set_xlim(5.6, 12.0)
    ax2.set_ylim(40, 790)
    ax2.grid(alpha=0.2, lw=0.5)
    ax2.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

    fig.savefig(os.path.join(FIG_DIR, "fig7_empirical_k218b.pdf"))
    plt.close(fig)

make_fig1()
make_fig2()
make_fig3()
make_fig4()
make_fig5()
make_fig6()
make_fig7()
print("Generated all 7 clean native vector PDF figures in", FIG_DIR)
