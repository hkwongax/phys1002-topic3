# PHYS1002 Topic 3 Reproducibility Package

Author: Wong Hok Kan (Student ID: 21171929)
Paper: Abiotic Confounder Degeneracy, DMS-DMDS Discrimination, and Calibrated Biosignature Detection in JWST Transmission Spectra: A K2-18 b Case Study

## Seeds & Internal Validation Checks
- Primary simulation (`simulate_biosig.py`): `SeedSequence(2026112201)` (5 independent streams).
- Referee stress tests (`referee_diagnostics.py`): `SeedSequence(2026112299)`.
- Empirical GO 2722 validation (`empirical_validation.py`): deterministic weighted semi-NNLS fits to the published 29-bin JExoRES and JexoPipe MIRI/LRS spectra (Madhusudhan et al. 2025, OSF https://osf.io/gmhw3/).
- Internal validation checks:
  1. AR(1) Cholesky whitening exactness: max residual error `4.44e-16`.
  2. Noiseless multi-species NNLS recovery: max amplitude error `4.26e-14 ppm` (`RSS = 7.50e-31`).
  3. Design-matrix conditioning: condition number `5.05` (MIRI) / `8.86` (Joint); `VIF_DMS = 4.67` (MIRI) / `5.20` (Joint).
  4. High-draw 3-sigma tail check (`N_cal = 20,000`): empirical FAR `1.15e-3` at `T = 9.0` (99.865th quantile `8.643`).

## Contents & Reproduction
- `simulate_biosig.py` -> `results/simulation_results.json`
- `referee_diagnostics.py` -> `results/referee_diagnostics.json`
- `empirical_validation.py` -> `results/empirical_validation.json`, `figures/fig7_empirical_k218b.pdf`
- `generate_figures.py` -> `figures/fig1_templates_fisher.pdf` ... `figures/fig6_referee_diagnostics.pdf`
- `data/K2-18b_miri_lrs_jexores.txt`, `data/K2-18b_miri_lrs_jexopipe.txt`, `data/OSF_Readme.txt` (from https://osf.io/gmhw3/)

Tested in Python 3.11.2, NumPy 2.1.3, SciPy 1.15.2, Matplotlib 3.10.1:
```bash
python3 simulate_biosig.py && python3 referee_diagnostics.py && python3 generate_figures.py && python3 empirical_validation.py
```
