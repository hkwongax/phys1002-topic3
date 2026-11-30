# PHYS1002 Topic 3 — Revision 11 Reproducibility Archive

**Author:** Wong Hok Kan (Student ID: 21171929)  
**Date:** November 30, 2026  
**Paper:** *Abiotic Confounder Degeneracy, DMS–DMDS Discrimination, and Calibrated Candidate Biosignature Detection in JWST Transmission Spectra: A K2-18 b Case Study*  
**Review response:** see `REVIEW_RESPONSE.md` for the point-by-point checklist addressing both the Round-1 review (19.00/25) and Round-2 final audit (20.50/25).

## Contents

- `manuscript/`
  - `PHYS1002_Topic3_ApJ_Research_Paper.tex` (two-column ApJ-style LaTeX source; 236-token abstract; 37 verified alphabetical references)
  - `PHYS1002_Topic3_Research_Note.tex` (companion PHYS1002 Research Note source with Revision 11 audit trail and verbatim/lightly-edited/summary prompt provenance)
  - `figures/fig1_templates_fisher.pdf` ... `fig7_empirical_k218b.pdf` (native vector PDF figures regenerated from Revision 11 outputs)
  - `PHYS1002_Topic3_ApJ_Research_Paper.pdf` (12 pages, 0 errors, 0 overfull boxes) and `PHYS1002_Topic3_Research_Note.pdf` (8 pages, 0 errors) — compiled cleanly with two-pass `pdflatex`
- `code/` *(100% portable relative paths anchored to repository root; all scripts read `data/band_parameters.csv`)*
  - `run_all_monomer.py` (full Table S2 monomer Fisher analysis, 48-cell Monte Carlo, forecasts including native `JExoRES`/`JexoPipe` error curves, full-width 0.20 µm Gauss–Legendre bin-integration check, off-grid & extreme boundary faces, either-sulfur nominal FAR, constrained Joint `+C3H4+CH3SH` MC, and empirical GO 2722 fits)
  - `generate_all_monomer_figs.py` (renders all 7 native vector PDF figures)
  - `fit_luque_reductions.py` (refits the three Luque MIRI reductions from `data/luque_miri/`; NumPy only)
  - `count_words.py` (reproducible LaTeX abstract/main-text word & token counter)
- `data/`
  - `band_parameters.csv` (single versioned source of truth for all 30 bands; all 9 DMS/DMDS centers anchored to Kuipers et al. 2026 SI Table S2 neutral monomers)
  - `monomer_results.json` (complete Revision 11 numerical outputs)
  - `bin_integration_check.json` (16-point Gauss–Legendre check over full 0.20 µm width, ±0.10 µm half-width)
  - `per_cell_calibration.csv` (48 cells: `q_cal`, `q_eff`, held-out FAR, rejection counts, `A90`)
  - `five_reduction_check.csv` (JExoRES, JexoPipe, Eureka!, exoTEDRF, SPARTA — all 5 reductions of the single GO 2722 transit)
  - `luque_miri/` (the three public 24-channel Luque MIRI/LRS CSVs)
  - `luque_reduction_fits.json` (archived refit of all three Luque reductions)
  - `go2722_extracted.json` (29-bin JExoRES and JexoPipe spectra with exact OSF measured half-widths (0.100–0.135 µm))

## Key Revision 11 Results

- **Selected Table S2 neutral monomer centers (`data/band_parameters.csv`):**
  - DMS: 2935, 1424, 1306, 1024, 970 cm⁻¹ (3.407, 7.022, 7.657, 9.766, 10.309 µm).
  - DMDS: 2920, 1422, 1293, 955 cm⁻¹ (3.425, 7.032, 7.734, 10.471 µm) — replacing the remaining 1302 cm⁻¹ dimer line.
- **Empirical GO 2722 five-reduction check (all five process the same single transit):**
  - Diagonal errors (`γ=0`): `T_abio→DMS = 0.79` (`JExoRES`, `0.724` exact-width integrated), `1.18` (`JexoPipe`, `1.070` integrated), `0.011` (`Eureka!`), `0.000` (`exoTEDRF`), `0.209` (`SPARTA`); `T_abio→DMDS ≤ 0.24`.
  - Correlated noise (`γ=0.5`): `T_abio→DMS ≤ 2.27` (`1.92` integrated), `T_abio→DMDS ≤ 2.18` (`1.80` integrated). All five reductions remain strictly below `2.71`.
- **48-cell calibrated bank (`q_eff = max(q_cal, 2.7055)`):** held-out FAR **1.03%–4.27%** (finite-bank guarantee). Off-grid `C2H6=120` face: 5.37% at `q_nom`, 4.66%/4.64% at `q=3.0`; extreme `CH4=C2H6=300, CO2=C2H4=0` face: 5.18% at `q=3.0` (0.200% at `T>9`). Either-sulfur `max(T_DMS, T_DMDS) > 2.7055`: 6.68%–6.93%.
- **K2-18 b 120 ppm DMS conditional forecasts (fixed nominal cutoffs):**
  - MIRI Eq. (2) white noise: **13** (center-sampled, `91.0%`) / **14** (full 0.20 µm bin-integrated, `89.65%` at 13, `92.15%` at 14); `+15 ppm` floor: **15**; `γ=0.5`: **22**.
  - Native published error curves (`γ=0`, `1/√N`): **`JExoRES` = 16 / 16 transits** (center / exact-width integrated); **`JexoPipe` = 23 / 24 transits** (center / exact-width integrated), showing Eq. (2) is optimistic at the red end.
  - Joint NIR+MIR forecast: **6 transits** (`γ=0`; **12 transits** with `+C3H4+CH3SH`, confirmed at 91.3% by semi-NNLS MC) and **12 transits** (`γ=0.5`).
  - Detecting a 120 ppm DMS contribution with DMDS allowed (90% power, **nominal 5% cutoff**): **8–9 transits** (`γ=0`), **14–15 transits** (`γ=0.5`).
- **Full-width 0.20 µm Gauss–Legendre bin integration (`±0.10 µm` half-width):** `σ_abio` `+1.61%`, `σ_vs_DMDS` `+1.80%`, 13-transit power `91.0% → 89.65%`.

## Quick Reproduction

Run directly from the archive root (no file copying or hardcoded paths needed):

```bash
# 1. Run simulations, generate all CSV/JSON tables, figures, and word counts (Python 3.9+, numpy, scipy, matplotlib)
python3 code/run_all_monomer.py
python3 code/generate_all_monomer_figs.py
python3 code/count_words.py

# 2. Compile both manuscripts (2 passes each in Overleaf or TeX Live)
cd manuscript
pdflatex PHYS1002_Topic3_ApJ_Research_Paper.tex
pdflatex PHYS1002_Topic3_ApJ_Research_Paper.tex
pdflatex PHYS1002_Topic3_Research_Note.tex
pdflatex PHYS1002_Topic3_Research_Note.tex
```

All Revision 11 files are bundled in `PHYS1002_Topic3_Rev11_Archive.zip` and archived at <https://github.com/hkwongax/phys1002-topic3> (release v3.0).

## External Reference Sources (Band Audit & Spectra)

- **Kuipers et al. (2026)**, *J. Phys. Chem. A* 130(28), 5564: https://pubs.acs.org/jpcafh/article/130/28/5564/5200033/The-Infrared-Spectra-of-Neutral-Dimethyl-Sulfide
- **Kuipers et al. (2026) Supporting Information (Table S2, p. 8):** https://ndownloader.figshare.com/files/66325053#page=8
- **JWST GO 2722 MAST Dataset:** https://doi.org/10.17909/rx29-yw62
- **GO 2722 OSF Spectra (Madhusudhan et al. 2025):** https://osf.io/gmhw3/
- **Luque et al. (2025) Zenodo Spectra:** https://doi.org/10.5281/zenodo.15685551
