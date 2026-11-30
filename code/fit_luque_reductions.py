#!/usr/bin/env python3
"""Fit the three Luque et al. reductions with the shared MIRI model."""

import csv
import json

import numpy as np
from scipy import stats

from spectral_model import BANDS, DATA_DIR, SemiNNLSModel, build_templates, build_whitening

LUQUE_NAMES = ("Eureka", "exoTEDRF", "SPARTA")
GO_FILES = {"jexores": "https://osf.io/download/w8qtb/", "jexopipe": "https://osf.io/download/6pev4/"}
BASE = ("CH4", "C2H4", "C2H6")


def read_go():
    """Read the two unmodified OSF tables, retaining the 29 bins in each release."""
    spectra = {}
    for name in GO_FILES:
        centers, half_widths, depth, error = np.loadtxt(DATA_DIR / "go2722" / f"{name}.txt", skiprows=1).T
        spectra[name] = centers, half_widths, depth * 1e6, error * 1e6
    return spectra


def read_luque(name):
    path = DATA_DIR / "luque_miri" / f"{name}_K2-18b_MIRI_LRS_R70.csv"
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    centers = np.array([float(row["wavelength"]) for row in rows])
    # The original bin_width column is 0.125 µm on a grid of contiguous
    # 0.250 µm bins. Check that treating it as a half-width reproduces the edges.
    half_widths = np.array([float(row["bin_width"]) for row in rows])
    if not np.allclose(centers[:-1] + half_widths[:-1], centers[1:] - half_widths[1:]):
        raise ValueError(f"Could not recover contiguous bin edges from {path.name}")
    depth = np.array([float(row["dppm"]) for row in rows])
    if "dppm_err" in rows[0]:
        error = np.array([float(row["dppm_err"]) for row in rows])
    else:
        error = np.array([(float(row["dppm_err_neg"]) + float(row["dppm_err_pos"])) / 2 for row in rows])
    keep = (centers >= 6) & (centers <= 12)
    return centers[keep], half_widths[keep], depth[keep], error[keep]


def observe(spectrum, bands=BANDS, *, source):
    centers, half_widths, depth, error = spectrum
    n_bins = len(centers)
    model_specs = {
        "flat": (("const",), ()),
        "dms": (("const",), ("DMS",)),
        "dmds": (("const",), ("DMDS",)),
        "abiotic": (("const", "haze"), BASE),
        "abiotic_dms": (("const", "haze"), BASE + ("DMS",)),
        "abiotic_dmds": (("const", "haze"), BASE + ("DMDS",)),
        "both": (("const", "haze"), BASE + ("DMDS", "DMS")),
    }
    out = {"source": source, "wavelength_um": centers.tolist(), "half_width_um": half_widths.tolist(),
           "depth_ppm": depth.tolist(), "sigma_ppm": error.tolist()}
    for label, width in (("point", None), ("integrated", half_widths)):
        templates = build_templates(centers, [n_bins], "MIRI", bands, half_widths=width)
        out[label] = {}
        for gamma in (0.0, 0.5):
            whitening, _ = build_whitening(error, [n_bins], gamma)
            y = whitening @ depth
            chi2, fitted, coefficients = {}, {}, {}
            for name, (free, positive) in model_specs.items():
                model = SemiNNLSModel(whitening, templates, free, positive)
                amplitudes, chi2[name] = model.solve_single(y)
                molecular = sum((amplitude * templates[sp] for sp, amplitude in zip(positive, amplitudes)),
                                np.zeros_like(depth))
                continuum, *_ = np.linalg.lstsq(model.X_free, y - whitening @ molecular, rcond=None)
                fitted[name] = (molecular + sum(a * templates[key] for a, key in zip(continuum, free))).tolist()
                coefficients[name] = {key: float(a) for key, a in zip(free + positive, (*continuum, *amplitudes))}
            dof_flat = n_bins - 1
            active = [sp for sp in BASE if coefficients["abiotic"][sp] > 1e-9]
            dof_abiotic = n_bins - 2 - len(active)

            def improvement(null, alternative):
                delta = chi2[null] - chi2[alternative]
                return float(delta) if delta > 1e-9 else 0.0

            out[label][f"g{gamma}"] = {
                "n_bins": n_bins,
                "flat_chi2": chi2["flat"], "flat_chi2_red": chi2["flat"] / dof_flat,
                "flat_p_value_white": float(stats.chi2.sf(chi2["flat"], dof_flat)) if gamma == 0 else None,
                "abio_chi2": chi2["abiotic"], "abio_chi2_red": chi2["abiotic"] / dof_abiotic,
                "abio_chi2_per_N": chi2["abiotic"] / n_bins,
                "abio_dof_eff": dof_abiotic, "abio_active_names": active,
                "abio_active_species": len(active),
                "T_flat_DMS": improvement("flat", "dms"),
                "T_flat_DMDS": improvement("flat", "dmds"),
                "T_abio_DMS": improvement("abiotic", "abiotic_dms"),
                "T_abio_DMDS": improvement("abiotic", "abiotic_dmds"),
                "T_DMDS_DMS": improvement("abiotic_dmds", "both"),
                "fitted": fitted, "coefficients_ppm": coefficients,
            }
    return out


def run_luque():
    source = "https://doi.org/10.5281/zenodo.15685551"
    fits = {name: observe(read_luque(name), source=source) for name in LUQUE_NAMES}
    out = {"source": source, "reductions": fits}
    path = DATA_DIR / "luque_reduction_fits.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return fits


if __name__ == "__main__":
    for name, rec in run_luque().items():
        print(name, [(gam, round(fit["T_abio_DMS"], 3), round(fit["T_abio_DMDS"], 3))
                     for gam, fit in rec["integrated"].items()])
