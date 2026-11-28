# PHYS1002 Topic 3 — Revision 9 Reproducibility Archive

**Author:** Wong Hok Kan (Student ID: 21171929)  
**Date:** November 28, 2026  
**Paper:** *Abiotic Confounder Degeneracy, DMS–DMDS Discrimination, and Calibrated Candidate Biosignature Detection in JWST Transmission Spectra: A K2-18 b Case Study*  
**Review response:** see `REVIEW_RESPONSE.md` for the point-by-point checklist.

## Contents

- `manuscript/`
  - `PHYS1002_Topic3_ApJ_Research_Paper.tex` (two-column ApJ-style LaTeX source; 35-entry bibliography embedded inline)
  - `PHYS1002_Topic3_Research_Note.tex` (companion PHYS1002 Research Note source)
  - `PHYS1002_Topic3_ApJ_Research_Paper.pdf` and `PHYS1002_Topic3_Research_Note.pdf` (compiled PDFs)
  - `figures/fig1_templates_fisher.pdf` ... `fig7_empirical_k218b.pdf` (native vector figures)
- `code/`
  - `run_all_monomer.py` (monomer Fisher analysis, 48-cell Monte Carlo, forecast, stress tests, off-grid boundary validation, and empirical GO 2722 fits)
  - `generate_all_monomer_figs.py` (renders the seven figures)
  - `fit_luque_reductions.py` (refits the three Luque MIRI reductions; NumPy only)
- `data/`
  - `monomer_results.json` (complete numerical outputs)
  - `per_cell_calibration.csv` (48 cells: `q_cal`, `q_eff`, held-out FAR, rejection counts, `A90`)
  - `five_reduction_check.csv` (JExoRES, JexoPipe, Eureka!, exoTEDRF, SPARTA)
  - `bin_integration_check.json` (point-sampled vs bin-integrated template check)
  - `band_parameters.csv` (all 30 adopted bands with center source and effective width/weight note)
  - `luque_miri/` (the three public Luque MIRI/LRS CSVs)
  - `luque_reduction_fits.json` (archived refit of all three Luque reductions)
  - `go2722_extracted.json` (29-bin JExoRES and JexoPipe spectra)

## Key Revision 9 Results

- Monomer DMS bands: 9.766 and 10.309 µm (1024 and 970 cm⁻¹); DMDS: 10.471 µm (955 cm⁻¹).
- White-noise 90% power at 3σ above the composite abiotic null: **13 total MIRI transits** (92.5% at 13; 89.4% at 12).
- 48-cell calibrated FAR: **1.00–4.30%** with `q_eff = max(q_cal, 2.7055)`. This guarantee is finite-bank.
- Worst off-grid Joint γ=0.5 boundary face: **5.50%** at `q_nom = 2.7055`; boundary-safe **q = 3.0** gives **4.83%** and **4.85%** on two fresh 30,000-draw validations (95% CIs include 5%).
- Bin-integrated templates (16-point Gauss–Legendre over each 0.2 µm bin): σ_abio changes by +0.38%, σ_vs DMDS by +0.50%, and 13-transit power from 92.5% to 92.3%.
- Empirical GO 2722: T_abio→DMS = 0.35/0.46; T_abio→DMDS = 0.00/0.02. The three Luque reductions give T_abio→DMS = 0.000/0.000/0.195 and T_abio→DMDS = 0.000 in each. All are <0.5; these three fits are reproduced by `code/fit_luque_reductions.py` from `data/luque_miri/`.

## Quick Reproduction

```bash
# 1. Run simulations and generate figures (Python 3.11+, numpy, scipy, matplotlib)
cp data/go2722_extracted.json code/
cd code
python3 run_all_monomer.py
python3 generate_all_monomer_figs.py

# 2. Compile both manuscripts (2 passes each)
cd ../manuscript
pdflatex PHYS1002_Topic3_ApJ_Research_Paper.tex
pdflatex PHYS1002_Topic3_ApJ_Research_Paper.tex
pdflatex PHYS1002_Topic3_Research_Note.tex
pdflatex PHYS1002_Topic3_Research_Note.tex
```

The archive is citable at <https://github.com/hkwongax/phys1002-topic3> (release **v2.0**).

## Calibration Scope

The 48-cell bank is calibrated at its specified abundances and noise law. Off-grid boundary faces with an active nuisance constraint can exceed 5% at `q_nom`; the paper therefore reports the finite-bank scope explicitly and adopts `q = 3.0` for the worst-case boundary face. This is a conservative, validated choice for that face, not a claim that a single threshold controls every arbitrary mixture.

## External Reference Sources (Band Audit & Spectra)

- **Kuipers et al. (2026)**, *J. Phys. Chem. A* 130(28), 5564: https://pubs.acs.org/jpcafh/article/130/28/5564/5200033/The-Infrared-Spectra-of-Neutral-Dimethyl-Sulfide
- **Kuipers et al. (2026) Supporting Information (Table S2, p. 8):** https://ndownloader.figshare.com/files/66325053#page=8
- **GO 2722 OSF Spectra (Madhusudhan et al. 2025):** https://osf.io/gmhw3/
- **Luque et al. (2025) Zenodo Spectra:** https://zenodo.org/records/15685551
