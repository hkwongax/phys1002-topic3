# Revision 9 — Point-by-Point Response to the Counter-Review

**Manuscript:** *Abiotic Confounder Degeneracy, DMS–DMDS Discrimination, and Calibrated Candidate Biosignature Detection in JWST Transmission Spectra: A K2-18 b Case Study*  
**Date:** November 28, 2026

This file maps every material request in the independent counter-review to the Revision 9 paper, note, code, and data. Page numbers refer to the compiled paper.

| Counter-review request | Revision 9 response | Where |
|---|---|---|
| Replace dimer bands (1035, 978, 958 cm⁻¹) with monomer bands (1024, 970, 955 cm⁻¹) | Table 1 now uses 9.766, 10.309, and 10.471 µm. The text and §6.2 prediction use 9.77, 10.31, and 10.47 µm. | Paper p. 3, Table 1; §2.2; §6.2 |
| Rerun the 90% power threshold after the band correction | White-noise 3σ composite-abiotic threshold is **13 total MIRI transits** (92.5% at 13; 89.4% at 12), matching the reviewer’s 89.32%/92.26% crossing. | Paper p. 5, Table 4; abstract |
| Audit every retained band and document widths/strengths | Table 1 footnote identifies the monomer CH₃-rocking centers, clarifies that 7.68 µm is the 1302 cm⁻¹ monomer band (with the 1293 cm⁻¹ line as a conservative alternative), and states that widths/weights are effective Gaussian parameters, not measured cross sections. | Paper p. 3, Table 1 footnote |
| Integrate templates over instrument bins | A 16-point Gauss–Legendre average over each 0.2 µm bin changes σ_abio by +0.38%, σ_vs DMDS by +0.50%, and 13-transit power from 92.5% to 92.3%. The 13-transit threshold is unchanged. | Paper p. 3 footnote; data/bin_integration_check.json |
| Reconcile Table 3 with the stated threshold rule | The 48-cell bank now uses q_eff = max(q_cal, 2.7055). FAR is 1.00–4.30%; FAR_cal ≤ FAR_uncal holds within the bank. | Paper p. 5, Table 3 and note |
| Control the off-grid boundary face and define where calibration holds | At q_nom, the worst Joint γ=0.5 face is 5.50% [5.25, 5.77]. The paper now states the finite-bank scope explicitly and adopts a conservative q=3.0; two fresh 30,000-draw validations give 4.83% [4.59, 5.08] and 4.85% [4.61, 5.10]. | Paper p. 4, §3.3; p. 6, §5.5 and Table 5; data/monomer_results.json |
| Publish per-cell thresholds, rejection counts, and simulation identifiers | q_cal, q_eff, held-out FAR, rejection counts, and A90 are in data/per_cell_calibration.csv for all 48 cells; seeds are documented in the paper/README. | Archive; paper p. 11, Appendix B |
| Correct the 45.8 ppm ethylene bias and specify its null | The value is now **57.1 ppm**, explicitly for the CH₄-only null; the abstract adds the CH₄-only qualifier. | Paper p. 4, §5.1; abstract |
| Correct the Madhusudhan forecast comparison | The paper uses 1–3 additional transits, 8–24 h, 2–4 total; compares with Luque’s 26 ± 13; describes Table 4 as a conditional forecast. | Paper pp. 1, 5; Fig. 4; Table 4 |
| Replace the variance-ratio penalty with an actual power curve | The Joint + C₃H₄ + CH₃SH requirement is now an actual transit count: 5 → 11 MIRI transits (2.2×). | Paper p. 7, §5.5; Table 5 |
| Keep the observed fit and report all five reductions | Table 6 gives T_abio→DMS = 0.35/0.46 and T_abio→DMDS = 0.00/0.02. The three Luque reductions give 0.017, 0.000, and 0.191; all five are <0.5. | Paper p. 8, Table 6 and §5.6; data/five_reduction_check.csv |
| Label the 15 ppm floor as illustrative | Retained as an illustrative scenario; the single-visit pipeline RMS is explicitly not treated as a multi-visit floor. | Paper p. 6, §5.5; Table 7 |
| Describe Joint results as forecasts, not observations | §2.1 states that all Joint NIR+MIR results are forward-model forecasts; only MIRI/LRS is fit to measured GO 2722 depths. | Paper p. 2, §2.1; p. 8, §5.6 |
| Remove “mandatory,” “lower bounds,” and the overstrong binning diagnosis | “Mandatory” is removed; “lower bounds” is replaced by “conditional forecasts/benchmark estimates”; a >1σ binning flip is now a warning sign requiring repeat-visit/detector tests, not an automatic red-noise diagnosis. | Paper pp. 9–10, §6.2–7; Table 7 |
| Lead with the result that survives independent checks | The abstract now opens with the empirical null; conclusion 1 is the empirical null, followed by calibration, Joint coverage, and transit forecasts. | Paper p. 1; p. 10 |
| Shorten the abstract to ≤250 tokens | 224 whitespace-delimited PDF tokens. | Paper p. 1; note Table 1 |
| Use “candidate biosignature gas” in the title | Title changed to “Calibrated Candidate Biosignature Detection.” | Paper title; note title |
| Supply a working archive link | The paper and note now cite https://github.com/hkwongax/phys1002-topic3 (release v2.0) and the archive contains per-cell tables and the five-reduction table. **The repository must be updated from v1.0 to v2.0 by uploading this package; the v1.0 repo still contains the old dimer code.** | Paper p. 11; note §§C, App. 2; archive README |
| Check the Research Note against the course requirements | The note now includes the prompt log, decision trail, journal survey, proposed/final length counts, Revision 8/9 audit trail, and archive index. | Research Note |

## Remaining scope statement

The 48-cell false-alarm guarantee is finite-bank, not a claim that one threshold controls every arbitrary mixture. Off-grid boundary faces require face-specific calibration; the paper reports the 5.50% q_nom result and validates q=3.0 on fresh draws for the worst-case face. This is stated in the abstract, §3.3, §5.5, and the conclusions.

## One required user action

The GitHub repository at https://github.com/hkwongax/phys1002-topic3 currently contains **v1.0** (old dimer bands, 45.85 ppm, 10-transit results). Upload the contents of this rev9_upload/ package and tag the release **v2.0** so the URL cited in the PDFs resolves to the revised code and data. The PDFs and archive are otherwise final.
