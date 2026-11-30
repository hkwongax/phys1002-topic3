#!/usr/bin/env python3
"""Build the seven vector figures from the Revision 10 analysis outputs.

Run after code/run_all_monomer.py. This script never simulates or fits data.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from run_all_monomer import remaining_component
from spectral_model import build_grid, build_templates, build_whitening, eval_species, load_bands_csv

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "manuscript" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.5,
    "axes.labelsize": 10.0,
    "axes.titlesize": 10.0,
    "legend.fontsize": 8.6,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.linewidth": 0.9,
    "axes.axisbelow": True,
    "lines.linewidth": 1.6,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.07,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#825798"
C_YELLOW = "#B47A05"
C_SKY = "#4086A7"
C_DARK = "#222222"
C_GRAY = "#666666"
C_WINDOW = "#F6ECD0"
WAVELENGTH_LABEL = r"Wavelength ($\mu$m)"
FISHER_WINDOW = (9.35, 10.65)


def save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)

# ===========================================================================
# FIGURE 1: Monomer Templates & Wavelength-Resolved Fisher Information
# ===========================================================================
def make_fig1(bands):
    lam_bin, errors, blocks = build_grid("MIRI")
    lam_fine = np.linspace(6.0, 12.0, 600)
    whitening, _ = build_whitening(errors, blocks, 0.0)
    templates = build_templates(lam_bin, blocks, "MIRI", bands=bands)
    def fisher_share(columns):
        residual = remaining_component(whitening, templates, columns)
        information = residual ** 2
        return 100 * information / information.sum()

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(4.6, 4.1), sharex=True,
        gridspec_kw={"height_ratios": [1.3, 1.0], "hspace": 0.28},
    )
    fig.subplots_adjust(left=0.16, right=0.85, top=0.88, bottom=0.12)
    for ax in (top, bottom):
        ax.axvspan(*FISHER_WINDOW, color=C_WINDOW, zorder=0)
        ax.set_xlim(6, 12)
    for species, label, color, style in [
        ("DMS", "DMS", C_BLUE, "-"),
        ("DMDS", "DMDS", C_ORANGE, "--"),
        ("C2H4", r"C$_2$H$_4$", C_GREEN, "-."),
        ("C2H6", r"C$_2$H$_6$", C_PURPLE, ":"),
        ("CH4", r"CH$_4$", C_GRAY, (0, (5, 1, 1, 1))),
    ]:
        top.plot(lam_fine, eval_species(lam_fine, species, bands=bands),
                 color=color, ls=style, label=label)
    top.set_ylabel("(a) Normalized template")
    top.set_ylim(0, 1.05)
    top.set_yticks([0, 0.5, 1])
    handles, labels = top.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.99), handletextpad=0.45, columnspacing=0.85)

    right = top.twinx()
    right.plot(lam_bin, errors, color=C_DARK, lw=1.05, ls=(0, (2, 3)))
    right.set_ylabel(r"Eq. (2) $\sigma$ (ppm)")
    right.set_ylim(50, 310)
    right.set_yticks([75, 150, 225, 300])

    columns = ["const", "haze", "CH4", "C2H4", "C2H6"]
    bar_width = 0.086
    bottom.bar(lam_bin - bar_width / 2, fisher_share(columns), width=bar_width,
               color=C_BLUE, label="Composite abiotic")
    bottom.bar(lam_bin + bar_width / 2, fisher_share(columns + ["DMDS"]), width=bar_width,
               color=C_ORANGE, label="DMDS also allowed")
    bottom.set_xlabel(WAVELENGTH_LABEL)
    bottom.set_ylabel("(b) Fisher share (%)")
    bottom.set_ylim(0, 33)
    bottom.set_yticks([0, 10, 20, 30])
    bottom.legend(loc="upper left", frameon=False, title="Nuisance model",
                  title_fontsize=8.7, borderaxespad=0.4)
    save(fig, "fig1_templates_fisher")

# ===========================================================================
# FIGURE 2: Held-Out False-Alarm Inflation Paradox (Two-Column)
# ===========================================================================
def make_fig2(results):
    ntrs = [1, 3, 6, 12]
    cells = results["cells"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.3), sharey=True,
                                   gridspec_kw={"wspace": 0.08})
    for ax, a_abio, title in [(ax1, 60, r"(a) Moderate background (60 ppm C$_2$H$_4$)"),
                              (ax2, 120, r"(b) Strong background (120 ppm C$_2$H$_4$)")]:
        f_flat5 = [cells[f"MIRI_0.0_{n}_{a_abio}"]["far_flat5"] for n in ntrs]
        f_ch4_5 = [cells[f"MIRI_0.0_{n}_{a_abio}"]["far_ch4_5"] for n in ntrs]
        f_ch4_3 = [cells[f"MIRI_0.0_{n}_{a_abio}"]["far_ch4_3"] for n in ntrs]
        f_uncal = [cells[f"MIRI_0.5_{n}_{a_abio}"]["far_uncal"] for n in ntrs]
        f_cal   = [cells[f"MIRI_0.5_{n}_{a_abio}"]["far_cal"]   for n in ntrs]

        ax.plot(ntrs, f_flat5, "o-", color=C_ORANGE, lw=1.8, ms=5, label="Flat line (nominal 5%)")
        ax.plot(ntrs, f_ch4_5, "s-", color=C_YELLOW, lw=1.8, ms=5, label=r"CH$_4$ only (nominal 5%)")
        ax.plot(ntrs, f_ch4_3, "^--", color=C_PURPLE, lw=1.5, ms=5, label=r"CH$_4$ only (nominal $3\sigma$)")
        ax.plot(ntrs, f_uncal, "D:", color=C_SKY, lw=1.6, ms=4.5, label="Composite, white fit (nominal 5%)")
        ax.plot(ntrs, f_cal, "v-", color=C_BLUE, lw=2.0, ms=5, label="Composite, matched fit (calibrated)")
        ax.axhline(5.0, color=C_DARK, ls="--", lw=0.9, alpha=0.8, label="5% reference")
        ax.set_title(title, fontsize=9.6)
        ax.set_xlabel(r"Number of MIRI transits ($N_{\rm tr}$)")
        ax.set_xticks(ntrs)
        ax.set_ylim(-2, 106)
        ax.grid(alpha=0.22, lw=0.6)
    ax1.set_ylabel("False DMS attribution (%)")
    fig.subplots_adjust(bottom=0.27, top=0.91)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.51, -0.005),
               ncol=3, frameon=False, columnspacing=0.9, handletextpad=0.4)
    save(fig, "fig2_far_inflation")

# ===========================================================================
# FIGURE 3: 48-Cell Calibrated Sensitivity Heatmap (A90)
# ===========================================================================
def make_fig3(results):
    cells = results["cells"]
    visits = [1, 3, 6, 12]
    ethylene = [0, 60, 120]
    fig = plt.figure(figsize=(4.6, 4.05), layout="constrained")
    layout = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.08])
    configs = [
        ("MIRI", 0.0, "(a) MIRI only"),
        ("JOINT", 0.0, "(b) Synthetic NIR + MIRI"),
        ("MIRI", 0.5, "(c) MIRI only"),
        ("JOINT", 0.5, "(d) Synthetic NIR + MIRI"),
    ]
    norm = LogNorm(vmin=60, vmax=500)
    for index, (coverage, gamma, title) in enumerate(configs):
        panel_row, panel_col = divmod(index, 2)
        ax = fig.add_subplot(layout[panel_row, panel_col])
        records = [[cells[f"{coverage}_{gamma}_{n}_{a}"] for a in ethylene] for n in visits]
        values = np.array([[record["A90"] if record["A90_reached"] else 500
                            for record in row] for row in records])
        amplitude_edges = np.arange(len(ethylene) + 1) - 0.5
        visit_edges = np.arange(len(visits) + 1) - 0.5
        image = ax.pcolormesh(amplitude_edges, visit_edges, values, cmap="cividis", norm=norm)
        ax.set_title(title, fontsize=9.2)
        ax.set_xticks(range(3), ethylene)
        ax.set_yticks(range(4), visits)
        ax.tick_params(length=0, labelbottom=panel_row == 1, labelleft=panel_col == 0)
        if panel_col == 0:
            ax.set_ylabel(rf"MIRI transits ($\gamma={gamma:g}$)")
        for row, col in np.ndindex(values.shape):
            value = values[row, col]
            rgb = image.cmap(norm(value))[:3]
            light = np.dot(rgb, [0.2126, 0.7152, 0.0722])
            label = f"{value:g}" if records[row][col]["A90_reached"] else r"$>500$"
            ax.text(col, row, label, ha="center", va="center", fontweight="semibold",
                    color=C_DARK if light > 0.54 else "white", fontsize=10.6)
    fig.supxlabel(r"Injected C$_2$H$_4$ amplitude (ppm)", fontsize=10.0)
    cbar = fig.colorbar(image, cax=fig.add_subplot(layout[:, 2]))
    cbar.solids.set_rasterized(False)
    cbar.set_label(r"Calibrated $A_{90}$ (ppm)")
    cbar.set_ticks([60, 100, 150, 250, 500], labels=["60", "100", "150", "250", "500"])
    cbar.minorticks_off()
    save(fig, "fig3_sensitivity_heatmap")


def make_fig4(results):
    forecast = results["forecast"]
    native = results["native_error_forecasts"]
    fig, axes = plt.subplots(2, 2, figsize=(7.45, 5.35), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.98, top=0.94, bottom=0.235,
                        hspace=0.66, wspace=0.16)
    for ax in axes.flat:
        ax.axvspan(2, 4, color=C_WINDOW, zorder=0)
        ax.axhline(90, color=C_GRAY, lw=0.9, ls="--", zorder=1)
        ax.set_ylim(0, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#DEDFE3", lw=0.55)
    fig.supylabel("Power at fixed nominal cutoff (%)", x=0.014, fontsize=10.0)
    fig.supxlabel("Total MIRI transits (5.85 h science exposure per transit)",
                  y=0.135, fontsize=10.0)

    smooth = forecast["MIRI_g0.0"]
    smooth_avg = results["forecast_integrated"]["MIRI_g0.0"]
    smooth_limits = np.array(smooth["ci95_pct"]["abio_3s"])
    measured = [
        (native["jexores"], C_BLUE, "-", "Published JExoRES"),
        (native["jexopipe"], C_ORANGE, "-.", "Published JexoPipe"),
    ]
    for col, ax in enumerate(axes[0]):
        if col == 0:
            eq2 = smooth
            eq2_lo, eq2_hi = smooth_limits.T
            curves = [(record, record["ci_lo"], record["ci_hi"], color, style, label)
                      for record, color, style, label in measured]
        else:
            eq2 = smooth_avg
            eq2_lo, eq2_hi = eq2["ci_lo"], eq2["ci_hi"]
            curves = [(record["integrated"], record["integrated"]["ci_lo"],
                       record["integrated"]["ci_hi"], color, style, label)
                      for record, color, style, label in measured]
        curves.insert(0, (eq2, eq2_lo, eq2_hi, C_DARK, "-", "Smooth Eq. (2)"))
        for record, low, high, color, style, label in curves:
            visits = record["n_tr"]
            power = record["abio_3s"]
            ax.fill_between(visits, low, high, color=color, alpha=0.15, linewidth=0)
            ax.plot(visits, power, color=color, ls=style, lw=1.7, label=label)
            crossing = next((i for i, value in enumerate(power) if value >= 90), None)
            if crossing is not None:
                ax.plot(visits[crossing], power[crossing], marker="o", ms=3.6,
                        markerfacecolor="white", markeredgecolor=color, zorder=4)
        ax.set_xlim(0.7, 30.4)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    axes[0, 0].set_title(r"(a) Abiotic $3\sigma$, center sampled", loc="left")
    axes[0, 1].set_title(r"(b) Abiotic $3\sigma$, bin averaged", loc="left")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.54, 0.595),
               ncol=3, handletextpad=0.5, frameon=False)

    curve_specs = [
        ("flat_3s", 0.0, C_GRAY, ":", r"Flat-line $3\sigma$"),
        ("abio_5pct", 0.0, C_GREEN, "-.", "Abiotic 5%"),
        ("abio_3s", 0.0, C_DARK, "-", r"Abiotic $3\sigma$, $\gamma=0$"),
        ("abio_3s", 0.5, C_PURPLE, "--", r"Abiotic $3\sigma$, $\gamma=0.5$"),
    ]
    for ax, coverage, title in [
        (axes[1, 0], "MIRI", "(c) MIRI only, Eq. (2)"),
        (axes[1, 1], "JOINT", "(d) Synthetic NIR + MIRI, Eq. (2)"),
    ]:
        for key, gamma, color, style, label in curve_specs:
            record = forecast[f"{coverage}_g{gamma}"]
            ax.plot(record["n_tr"], record[key], color=color, ls=style, lw=1.7, label=label)
        ax.set_title(title, loc="left")
        ax.set_xlim(0.7, 30.4)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    floor = forecast["MIRI_g0.0_floor15"]
    power = np.array(floor["abio_3s"])
    yerr = [power - floor["ci_lo"], floor["ci_hi"] - power]
    axes[1, 0].errorbar(floor["n_tr"], power, yerr=yerr, fmt="x", color=C_BLUE,
                        ms=4.0, capsize=1.7, lw=0.8, label=r"Abiotic $3\sigma$, 15 ppm floor")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.54, 0.018),
               ncol=3, frameon=False, columnspacing=1.1, handletextpad=0.5)
    save(fig, "fig4_k218_forecast")

# ===========================================================================
# FIGURE 5: DMS vs. DMDS Discrimination & Organosulfur Mixture (Two-Column)
# ===========================================================================
def make_fig5(results):
    fc = results["forecast"]
    mx = results["mixture"]
    ntrs = np.array(fc["MIRI_g0.0"]["n_tr"][:22])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.55),
                                   gridspec_kw={"wspace": 0.28})

    ax1.plot(ntrs, fc["MIRI_g0.0"]["dmds_5pct"][:22], "o-", color=C_BLUE, ms=3.8, lw=1.8,
             label=r"MIRI-only, $\gamma=0$")
    ax1.plot(ntrs, fc["JOINT_g0.0"]["dmds_5pct"][:22], "s--", color=C_GREEN, ms=3.6, lw=1.6,
             label=r"Joint, $\gamma=0$")
    ax1.plot(ntrs, fc["MIRI_g0.5"]["dmds_5pct"][:22], "^-", color=C_ORANGE, ms=3.8, lw=1.8,
             label=r"MIRI-only, $\gamma=0.5$")
    ax1.plot(ntrs, fc["JOINT_g0.5"]["dmds_5pct"][:22], "D--", color=C_PURPLE, ms=3.4, lw=1.6,
             label=r"Joint, $\gamma=0.5$")
    ax1.axhline(90.0, color=C_DARK, ls="--", lw=0.9, alpha=0.75)
    ax1.set_title("(a) DMS contribution with DMDS allowed", loc="left")
    ax1.set_xlabel(r"MIRI transits ($N_{\rm tr}$)")
    ax1.set_ylabel("Power at nominal 5% cutoff (%)")
    ax1.set_xlim(0.5, 22.5)
    ax1.set_ylim(-2, 105)
    ax1.grid(alpha=0.22, lw=0.6)
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.015, -0.22), ncol=2,
               title="Joint uses synthetic NIR", title_fontsize=8.6,
               frameon=False, columnspacing=0.9, handletextpad=0.5)

    f_dm = mx["f_dmds"]
    ax2.plot(f_dm, mx["dms_above_abio"], "o-", color=C_BLUE, ms=4.5, lw=1.8,
             label="DMS above composite abiotic")
    ax2.plot(f_dm, mx["rej_dmds_for_dms"], "s-", color=C_GREEN, ms=4.5, lw=1.8,
             label="DMS with DMDS allowed")
    ax2.plot(f_dm, mx["rej_dms_for_dmds"], "^-", color=C_ORANGE, ms=4.5, lw=1.8,
             label="DMDS with DMS allowed")
    ax2.set_title("(b) Mixture, six MIRI transits", loc="left")
    ax2.set_xlabel("DMDS fraction of injected sulfur")
    ax2.set_ylabel("Trigger rate (%)")
    ax2.set_xlim(-0.04, 1.04)
    ax2.set_ylim(-2, 105)
    ax2.grid(alpha=0.22, lw=0.6)
    ax2.legend(loc="upper left", bbox_to_anchor=(-0.015, -0.22), frameon=False)

    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.31, top=0.91)
    save(fig, "fig5_dmds_mixture")

# ===========================================================================
# FIGURE 6: Referee-Driven Stress Tests (Two-Column, 3 Panels)
# ===========================================================================
def make_fig6(results):
    sw = results["boundary_sweep"]
    og = results["offgrid_boundary"]
    rn = results["red_noise"]
    ex = results["extra_confounders"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.8, 3.5), gridspec_kw={"wspace": 0.42}
    )
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.36, top=0.91)

    # Panel (a): Boundary sweep + off-grid counterexample marker
    a_c2 = sw["a_c2h4"]
    ax1.plot(a_c2, sw["far_emp95"], "^--", color=C_ORANGE, ms=4,
             label=rf"Empirical 95th percentile ($q={sw['q_emp95']:.2f}$)")
    ax1.plot(a_c2, sw["far_w60"], "s-", color=C_SKY, ms=4,
             label=rf"Tolerance cutoff at 60 ppm ($q={sw['q_w60']:.2f}$)")
    ax1.plot(a_c2, sw["far_nom"], "o-", color=C_BLUE, lw=1.8, ms=4,
             label=r"Nominal cutoff ($q=2.71$)")
    ax1.plot([0], [og["far_pct"]], "*", color="#B2182B", ms=8.5, zorder=5,
             label="Joint, off-grid null")
    ax1.axhline(5.0, color=C_DARK, ls="--", lw=0.9)
    ax1.set_title("(a) Null boundary", loc="left")
    ax1.set_xlabel(r"True $A_{\rm C_2H_4}$ (ppm)")
    ax1.set_ylabel("Held-out FAR (%)")
    ax1.set_ylim(0, 8.8)
    ax1.grid(alpha=0.22, lw=0.6)
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.015, -0.26),
               fontsize=7.9, handletextpad=0.5, frameon=False)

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
    ax2.set_title("(b) Red-noise fits", loc="left")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["0.3", "0.5", "0.7", "SE GP"], fontsize=8.8)
    ax2.set_xlabel(r"True AR(1) $\gamma$ or GP")
    ax2.set_ylabel("Held-out FAR (%)")
    ax2.set_ylim(0, 9.8)
    ax2.grid(alpha=0.22, lw=0.6, axis="y")
    ax2.legend(loc="upper left", bbox_to_anchor=(-0.015, -0.26),
               fontsize=8.2, handletextpad=0.5, frameon=False)

    # Panel (c): Extra confounders
    cats = ["Base", r"C$_3$H$_4$", r"CH$_3$SH", "Both"]
    xc = np.arange(len(cats))
    w2 = 0.35
    ax3.bar(xc - w2 / 2, ex["miri"], width=w2, color=C_BLUE, label="MIRI-only")
    ax3.bar(xc + w2 / 2, ex["joint"], width=w2, color=C_GREEN, label="Joint with synthetic NIR")
    ax3.set_title("(c) Added confounders", loc="left")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats, fontsize=8.3)
    ax3.set_ylabel(r"1-transit $\sigma_{\rm DMS}$ (ppm)", labelpad=2)
    ax3.set_ylim(0, 205)
    ax3.grid(alpha=0.22, lw=0.6, axis="y")
    ax3.legend(loc="upper left", bbox_to_anchor=(-0.015, -0.26),
               fontsize=8.2, handletextpad=0.5, frameon=False)

    save(fig, "fig6_referee_diagnostics")

# ===========================================================================
# FIGURE 7: Empirical Validation on GO 2722 MIRI/LRS Spectra (Monomer Bands)
# ===========================================================================
def make_fig7(results):
    observed = results["empirical_all"]
    fig = plt.figure(figsize=(7.4, 5.6))
    layout = fig.add_gridspec(4, 2, height_ratios=[2.05, 0.95, 0.32, 1.55],
                              hspace=0.26, wspace=0.14)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.095, top=0.94)
    depth_axes = []
    residual_axes = []
    fits = [
        ("flat", "Flat line", C_GRAY, "--", 1.2),
        ("abiotic", "Composite abiotic", C_BLUE, "-", 1.8),
        ("abiotic_dms", "Abiotic + DMS", "#B2182B", "-.", 1.45),
        ("abiotic_dmds", "Abiotic + DMDS", C_ORANGE, ":", 1.55),
    ]
    for col, (key, title) in enumerate([("jexores", "(a) JExoRES"), ("jexopipe", "(b) JexoPipe")]):
        spectrum = observed[key]
        wavelength = spectrum["wavelength_um"]
        depth = np.array(spectrum["depth_ppm"])
        errors = np.array(spectrum["sigma_ppm"])
        fitted = spectrum["integrated"]["g0.0"]["fitted"]

        depth_ax = fig.add_subplot(layout[0, col], sharey=depth_axes[0] if depth_axes else None)
        residual_ax = fig.add_subplot(layout[1, col], sharex=depth_ax,
                                      sharey=residual_axes[0] if residual_axes else None)
        depth_axes.append(depth_ax)
        residual_axes.append(residual_ax)

        for ax in (depth_ax, residual_ax):
            ax.axvspan(*FISHER_WINDOW, color=C_WINDOW, zorder=0)
            ax.set_xlim(5.58, 12.02)
            ax.set_xticks([6, 7, 8, 9, 10, 11, 12])
            ax.tick_params(labelleft=col == 0)
            ax.grid(axis="y", color="#DEDFE3", lw=0.55)
        depth_ax.set_title(title, loc="left")
        depth_ax.set_ylim(1730, 3890)
        depth_ax.set_yticks([2000, 2500, 3000, 3500])
        depth_ax.tick_params(labelbottom=False)
        depth_ax.errorbar(wavelength, depth, xerr=spectrum["half_width_um"], yerr=errors,
                          fmt="o", ms=2.6, color=C_DARK, ecolor="#969696",
                          lw=0.72, capsize=1.25, label=r"Published data ($1\sigma$)", zorder=2)
        residual_ax.axhline(0, color=C_GRAY, lw=0.8, zorder=1)
        residual_ax.set_ylim(-3.0, 3.0)
        residual_ax.set_yticks([-2, 0, 2])
        for model, label, color, style, width in fits:
            # The ordinates are the saved native-bin averages for this reduction.
            # Connecting lines guide the eye between the centers.
            depth_ax.plot(wavelength, fitted[model], color=color, ls=style, lw=width,
                          label=label, zorder=3)
            residual = (depth - fitted[model]) / errors
            residual_ax.plot(wavelength, residual, color=color, ls=style, lw=width * 0.75)

    depth_axes[0].set_ylabel("Transit depth (ppm)")
    residual_axes[0].set_ylabel(r"Residual ($\sigma$)")
    handles, labels = depth_axes[0].get_legend_handles_labels()
    labels = [labels[-1], *labels[:-1]]
    handles = [handles[-1], *handles[:-1]]
    fit_legend = fig.add_subplot(layout[2, :])
    fit_legend.axis("off")
    fit_legend.legend(handles, labels, loc="center", ncol=5,
                      frameon=False, columnspacing=1.15, handletextpad=0.45)

    comparison = fig.add_subplot(layout[3, :], sharex=depth_axes[0])
    comparison.axvspan(10.5, 12.02, color="#F6E5E4", zorder=0)
    for key, name, color, style in [
        ("jexores", "JExoRES", C_BLUE, "o-"),
        ("jexopipe", "JexoPipe", C_ORANGE, "s--"),
    ]:
        spectrum = observed[key]
        comparison.plot(spectrum["wavelength_um"], spectrum["sigma_ppm"], style,
                        color=color, lw=1.25, ms=2.8, label=name)
    grid, model_errors, _ = build_grid("MIRI")
    comparison.plot(grid, model_errors, color=C_DARK, lw=1.45, label="Smooth Eq. (2)")
    rms = results["empirical_diagnostics"]["go_depth_difference_rms_ppm"]
    comparison.axhline(rms, color=C_GREEN, ls=":", lw=1.35,
                       label=f"Depth difference RMS ({rms:.0f} ppm)")
    comparison.set_title("(c) Single-transit uncertainty", loc="left")
    comparison.set_xlabel(WAVELENGTH_LABEL)
    comparison.set_ylabel("Per-bin error (ppm)")
    comparison.set_ylim(0, 790)
    comparison.set_yticks([0, 200, 400, 600])
    comparison.grid(axis="y", color="#DEDFE3", lw=0.55)
    comparison.legend(loc="upper left", ncol=2, frameon=False,
                      handletextpad=0.5, columnspacing=1.35)
    save(fig, "fig7_empirical_k218b")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads((DATA_DIR / "monomer_results.json").read_text(encoding="utf-8"))
    make_fig1(load_bands_csv())
    make_fig2(results)
    make_fig3(results)
    make_fig4(results)
    make_fig5(results)
    make_fig6(results)
    make_fig7(results)
    print(f"Generated seven vector figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
