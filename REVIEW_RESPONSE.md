# Response to the independent review of Revision 9

The [independent report](provenance/revision9_review.md) assessed the original archive. This response records what changed when that archive was rebuilt as Revision 10. The paper and note, including their scientific content and numerical values, were regenerated from the project shipped here.

## 1. Laboratory basis and bin widths

Table 1 now distinguishes measured centers from adopted Gaussian widths and weights. The selected DMS lines are 2935, 1424, 1306, 1024 and 970 cm⁻¹. The DMDS lines are 2920, 1422, 1293 and 955 cm⁻¹. Kuipers et al.’s Table S2 lists 1302 cm⁻¹ for the DMDS dimer and 1293 cm⁻¹ for the monomer. A shared band file supplies all numerical and plotting code. The same calculation can substitute the earlier centers or change the strength of the DMS 1024 cm⁻¹ band by ±25%. With DMDS allowed, the one-visit white MIRI local error changes from 119.4 ppm to 144.0 or 117.6 ppm under the respective strength perturbations. [Band file](data/band_parameters.csv) · [Laboratory Table S2, p. S8](https://ndownloader.figshare.com/files/66325053)

The smooth MIRI benchmark uses a full width of 0.20 µm and half-width of 0.10 µm. The code separately recomputes the two widths with the original centers, integrates molecular templates over real bin edges for all five spectra, and records both center and integrated fits. With the revised basis, bin averaging changes the smooth-grid Fisher error above hydrocarbons from 100.07 to 101.68 ppm. The 9.35–10.65 µm share of the full-fit discrimination information and the loss on deleting that window are two different calculations. [Integration results](data/bin_integration_check.json)

As an external check of band strengths, the red-to-blue window ratio for DMS is 0.471 in the published FELIX semi-experimental curve and 1.031 in the Gaussian basis. For DMDS those ratios are 0.00822 and 0.154. This mismatch limits the physical interpretation of the discrimination forecast. [Reference diagnostics](data/reference_spectra_check.json)

## 2. Fits to the observed transit

For the two original reductions a constant fits acceptably under diagonal errors. Each sulfur template on its own improves on this constant. The relevant comparison for molecular attribution starts with the continuum and hydrocarbons already in the model. Table 6 and its underlying CSV give the small incremental improvements for all five reductions. The table below uses molecular templates averaged over the native bins. Each pair lists Δχ² for DMS and DMDS added separately.

| Reduction | Bins | Diagonal | Correlated, γ = 0.5 |
|---|---:|---:|---:|
| JExoRES | 29 | 0.724 / 0.032 | 1.050 / 1.015 |
| JexoPipe | 29 | 1.070 / 0.151 | 1.923 / 1.797 |
| Eureka! | 24 | 0.018 / 0.000 | 0.000 / 0.000 |
| exoTEDRF | 24 | 0.000 / 0.000 | 0.000 / 0.000 |
| SPARTA | 24 | 0.199 / 0.000 | 0.158 / 0.000 |

These spectra share an exposure. Figure 7 gives each GO extraction its own fitted curves, residuals and error comparison. A check using analytic Gaussian bin means and a separate bounded least-squares solver agreed within 1.1 × 10⁻¹² in absolute value across 140 fit statistics. [Full observed-fit comparison](data/five_reduction_check.csv)

## 3. Calibrated decisions, power and observing time

The finite-bank guarantee covers the pre-specified DMS test at 48 simulated design points. Its order-statistic rank is 2886 of 3000. The union-bound failure probability is at most 0.04892. The freshly evaluated held-out false-positive rates span 1.03–4.27%. The paper states how to use a conservative maximum cutoff when the true bank point is unknown. [Cell-level counts and thresholds](data/per_cell_calibration.csv)

The 1–30 visit curves use fixed nominal thresholds and show Monte Carlo intervals. At a specified off-grid Joint point, two fresh validations of threshold 3 give a pooled one-sided 95% upper bound of 4.79%. At the distinct 300 ppm point, the observed rate at threshold 3 is 5.02% (95% CI 4.93–5.12%) and the rate at threshold 9 is 0.180% (0.162–0.200%). Searching for whichever sulfur template fits better requires its own threshold. At two specified Joint examples the individual nominal 5% cutoff gives 7.27% and 7.19% for the either-sulfur decision. The paper reports point-specific calibration and fresh holdouts for that decision. [Full simulations](data/monomer_results.json)

For a 120 ppm DMS injection at the nominal 3σ threshold, the white MIRI 90% crossings for center sampling versus bin averaging are 13 versus 14 total visits on the smooth grid, 16 versus 16 for JExoRES and 23 versus 24 for JexoPipe. Table 4 and Figure 4 specify the model, simulated signal, prior NIR coverage, endpoints and confidence intervals. Near-infrared depth measurements do not enter the empirical fits. A separate diagnostic compares the local error above hydrocarbons using synthetic NIR weights (48.7 ppm), published NIR uncertainties with a single offset (49.7 ppm) and the same uncertainties with segment offsets (51.6 ppm). [NIR inputs and formula](data/reference_spectra/README.md)

## 4. Literature, course record and presentation

The introduction and discussion compare Binet et al.’s Bayesian retrievals on the same five reductions with the present fixed-template test. The paper distinguishes previously proposed additional visit counts from a first-rejection distribution and from power at a fixed count. It identifies the injected signal in units of transit depth, explains the assumed covariance and exposure-time accounting, and treats phase and floor effects as tested scenarios. The literature and data citations include the primary dataset records and the historical software release. [Binet et al.](https://doi.org/10.3847/2041-8213/ae8c2d) · [Luque et al.](https://doi.org/10.1051/0004-6361/202555580) · [Madhusudhan et al.](https://doi.org/10.3847/2041-8213/adc1c8)

The note explains the regular ApJ target and the course length target. Its count table is produced from the compiled paper and accompanying source. The A–D account links student decisions to changes in the analysis. The prompt appendix marks the surviving edited historical wording and preserves the current messages verbatim. The original historical exports and review screenshots are unavailable in the starting archive. The AI disclosure identifies the checks carried out in this rebuild.

## 5. Reproduction and distribution

The [build instructions](README.md) cover simulations, all five observed fits, both external checks, all seven vector figures, text counts and both manuscripts. The project bundles the source tables needed for an offline analysis. Published observational tables, the adopted band catalog and the independently reduced reference inputs have different roles from the generated summaries. The original review and the starting archive can be identified separately from this local Revision 10 distribution.
