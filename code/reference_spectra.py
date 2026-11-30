"""Compare the benchmark to two published spectra. Default mode uses bundled inputs.

To rederive the two small CSV inputs from the public archives, use --refresh.
Re-extraction uses pdfplumber for reading the vector plot in the arXiv source.
"""
import argparse
import csv
import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
REF = DATA / "reference_spectra"
SOSS = "spectra/niriss_nameless/K2_18b_NIRISS_SOSS_order1_vis1_R300.spec"
G395 = "spectra/nirspec_exotedrf_by_visit/K2_18_b_NIRSPEC_G395H_{}_0004um_Spectrum_Visit1.spec"
WINDOWS = [(6.8, 7.2), (9.6, 10.0)]


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def get_archive(url, digest):
    with urlopen(url, timeout=120) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Source archive changed: {url}. Inspect the new release before reuse.")
    return io.BytesIO(payload)


def rebin_nir(archive):
    rows = []
    streams = [("SOSS", SOSS), ("NRS1", G395.format("NRS1")), ("NRS2", G395.format("NRS2"))]
    with zipfile.ZipFile(archive) as z:
        for label, name in streams:
            text = z.read(name).decode().splitlines()
            bins = {}
            for r in csv.DictReader(line for line in text if not line.startswith("#")):
                wave = float(r["wave"])
                error = 0.5 * (float(r["yerrLow"]) + float(r["yerrUpp"]))
                if int(r["ignore"]) or not np.isfinite(error) or error <= 0 or not 0.8 <= wave < 5.2:
                    continue
                index = int(np.floor((wave - 0.8) / .1 + 1e-10))
                bins.setdefault(index, []).append((wave, error))
            for index, members in sorted(bins.items()):
                wave, error = np.transpose(members)
                weight = error ** -2
                rows.append((label, f"{.85+.1*index:.2f}", len(wave), float(np.average(wave, weights=weight)),
                             float(weight.sum() ** -.5)))
    write_csv(REF / "hu_visit1_uncertainties.csv",
              ("segment", "bin_center_um", "native_count", "weighted_wavelength_um", "sigma_ppm"), rows)


def felix_windows(archive):
    import pdfplumber

    rows = []
    with tarfile.open(fileobj=archive, mode="r:gz") as source:
        for species in ("DMS", "DMDS"):
            name = f"figs/{species}-felix-pnnl-miri.pdf"
            with pdfplumber.open(io.BytesIO(source.extractfile(name).read())) as pdf:
                page = pdf.pages[0]
                # The source panels use 5..10 um major ticks and log10 sigma = -24..-17.
                xticks = sorted(line["x0"] for line in page.lines
                                if abs(line["height"] - 3.5) < .001 and line["width"] == 0)
                yticks = sorted(line["y0"] for line in page.lines
                                if abs(line["width"] - 3.5) < .001 and line["height"] == 0)
                if len(xticks) != 6 or len(yticks) != 8:
                    raise ValueError("Unexpected axis ticks in " + name)
                curves = [c for c in page.curves if c["stroking_color"] == (1., .4980392157, .0549019608)
                          and len(c["pts"]) > 100]
                if len(curves) != 1:
                    raise ValueError("Cannot identify the orange FELIX line in " + name)
                x, top = np.transpose(curves[0]["pts"])
                wave = 5 + (x - xticks[0]) * 5 / (xticks[-1] - xticks[0])
                logsigma = -24 + (page.height - top - yticks[0]) * 7 / (yticks[-1] - yticks[0])
                order = np.argsort(wave)
                for lo, hi in WINDOWS:
                    grid = np.linspace(lo, hi, 2001)
                    curve = 10. ** np.interp(grid, wave[order], logsigma[order])
                    rows.append((species, lo, hi, float(np.trapezoid(curve, grid) / (hi - lo))))
    write_csv(REF / "tsai_felix_window_means.csv", ("species", "lo_um", "hi_um", "mean_cm2"), rows)


def refresh():
    REF.mkdir(exist_ok=True)
    rebin_nir(get_archive("https://osf.io/download/j6p7r/",
                        "4ee5cb6ad42015bd8fb10f64e54329d250137ab1fa129c89a14830946adc8f18"))
    felix_windows(get_archive("https://arxiv.org/src/2603.19803v1",
                         "559ebfc358e9b7538cb92432f6d9e37cd85bb81b25525ca777dd1ef56b2fbd1f"))


def analyze():
    from spectral_model import build_grid, eval_species

    with (REF / "hu_visit1_uncertainties.csv").open(encoding="utf8") as src:
        rows = list(csv.DictReader(src))
    wave = np.array([float(r["weighted_wavelength_um"]) for r in rows])
    sig = np.array([float(r["sigma_ppm"]) for r in rows])
    segment = np.array([r["segment"] for r in rows])
    mir, mirsig, _ = build_grid("MIRI")
    synthetic_wave, synthetic_sigma, blocks = build_grid("JOINT")

    def conditional_sigma(w, s, labels):
        # Known diagonal covariance, local interior amplitudes, free baseline, slope and segment offsets.
        free = [np.ones_like(w), np.log(w / 8.)]
        for label in sorted(set(labels) - {"MIRI"}):
            free.append((labels == label).astype(float))
        nuisance = free + [eval_species(w, sp) for sp in ("CH4", "CO2", "C2H4", "C2H6")]
        design = np.column_stack(nuisance) / s[:, None]
        target = eval_species(w, "DMS") / s
        def residual_sigma(x):
            fit = np.linalg.lstsq(x, target, rcond=None)[0]
            return float(1 / np.linalg.norm(target - x @ fit))
        return {"sigma_abio_ppm": residual_sigma(design),
                "sigma_with_DMDS_ppm": residual_sigma(np.column_stack((design, eval_species(w,"DMDS")/s)))}

    result = {"nir": {"native_bins": sum(int(r["native_count"]) for r in rows),
                      "segment_bin_counts": {k: int(sum(segment == k)) for k in sorted(set(segment))},
                      "precision_min_median_max_ppm": [float(q) for q in np.percentile(sig, [0,50,100])],
                      "synthetic_single_offset": conditional_sigma(synthetic_wave, synthetic_sigma,
                          np.array(["NIR"] * blocks[0] + ["MIRI"] * blocks[1]))}}
    for name, labels in [("visit1_single_offset", np.full(len(wave), "NIR")),
                         ("visit1_separate_offsets", segment)]:
        result["nir"][name] = conditional_sigma(np.r_[wave, mir], np.r_[sig, mirsig],
                                                 np.r_[labels, ["MIRI"] * len(mir)])
    with (REF / "tsai_felix_window_means.csv").open(encoding="utf8") as src:
        spectra = list(csv.DictReader(src))
    result["window_ratios"] = {}
    for species in ("DMS", "DMDS"):
        means = np.array([float(r["mean_cm2"]) for r in spectra if r["species"] == species])
        model = []
        for lo, hi in WINDOWS:
            grid = np.linspace(lo, hi, 2001)
            model.append(float(np.trapezoid(eval_species(grid, species), grid) / (hi-lo)))
        result["window_ratios"][species] = {"felix_red_to_blue": float(means[1]/means[0]),
                                             "model_red_to_blue": float(model[1]/model[0])}
    (DATA / "reference_spectra_check.json").write_text(json.dumps(result, indent=2)+"\n",encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="re-extract the archived primary-source summaries")
    args = parser.parse_args()
    if args.refresh:
        refresh()
    analyze()
