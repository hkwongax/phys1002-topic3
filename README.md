# PHYS1002 Topic 3 | Revision 10

**Wong Hok Kan · 21171929 · 30 November 2026**

Start with the [research paper](manuscript/PHYS1002_Topic3_ApJ_Research_Paper.pdf) and [companion research note](manuscript/PHYS1002_Topic3_Research_Note.pdf). The [response to the independent review](REVIEW_RESPONSE.md) connects each correction to the revised analysis. The two PDFs carry the course submission. The remaining files reproduce or document their contents.

## What the analysis measures

The MIRI observations are five reductions of **one** K2-18 b transit. Each comparison fits the published spectrum with a continuum and hydrocarbon templates, then adds DMS or DMDS individually. The largest improvement across the five reductions is Δχ² = 1.070 with native-bin averaging and diagonal errors, and 1.923 with the illustrative correlated errors. Fixed-count forecasts inject a 120 ppm DMS feature. Under the nominal one-sided 3σ decision and the white, independent-visit model, the bin-averaged 90% power crossings are 14 total visits for the smooth MIRI errors, 16 for the published JExoRES errors and 24 for JexoPipe. The two native forecasts use the respective wavelength grids as well as their tabulated errors. Figure 4 shows the sampling uncertainty.

## Rebuild

Use Python 3.12 and Tectonic or pdfLaTeX. From the extracted *revision10* directory, run

~~~text
python -m pip install -r requirements.txt
python rebuild.py
~~~

The build regenerates the simulations, all five observed fits, the external checks, seven vector figures, the paper PDF, its counts and the research note PDF, in that order. All observational and reduced reference inputs for this run are included. Initial installation of Python or TeX packages may require internet access. A complete TeX setup or a populated Tectonic bundle cache can build the PDFs offline. The tested environment used Python 3.12.14, the versions in the requirements file and Tectonic 0.17.0 on Windows. Fixed simulation streams and single-threaded BLAS give a repeatable reference run. Numerical libraries on other systems may produce small floating-point differences.

The build also accepts `--stage analysis`, `--stage figures` and `--stage documents`. The figures stage reads completed results. The documents stage reads the existing figures and recomputes the counts after compiling the paper. Running `python code/count_words.py` prints the count rules' results. For optional reconstruction of the two compact reference inputs from their upstream archives, install pdfplumber 0.11.9 and run `python code/reference_spectra.py --refresh`. That operation requires internet access and checks the source SHA-256 digests before extracting any values.

## Inputs and programs

| Item | Contents or role |
|---|---|
| `data/band_parameters.csv` | Shared wavelength centers, Gaussian widths and relative weights. The selected sulfur bands have a separate measured wavenumber column. An earlier-center column allows a matched comparison with Revision 9. |
| `data/go2722/*.txt` | The two original published tables, each containing 29 bins. The code converts fractional depth and uncertainty to ppm and uses the supplied half-widths. [Madhusudhan et al., data](https://osf.io/gmhw3/) |
| `data/luque_miri/*.csv` | Three published spectra. The program checks contiguous edges, applies the stated wavelength selection, averages the two reported directional errors where needed, and retains 24 bins per reduction. [Luque et al., data](https://doi.org/10.5281/zenodo.15685551) |
| `data/reference_spectra/` | Compact source summaries for a near-infrared uncertainty comparison and a laboratory-spectrum comparison. [Definitions and attribution](data/reference_spectra/README.md) |
| `code/spectral_model.py` | Shared template normalization, finite-bin averaging, instrument grids, whitening and constrained fitting. |
| `code/run_all_monomer.py` | Calibration, power, sensitivity and observed fits. It calls `fit_luque_reductions.py` for the three Luque reductions. |
| `code/reference_spectra.py` | Recalculates the two external checks from the compact inputs, with optional extraction from the original public sources. |
| `code/generate_all_monomer_figs.py` | Renders the seven figures from the completed calculation and shared spectral definitions. |
| `manuscript/*.tex` | Editable paper and companion note. The bibliography is embedded in the paper source. |
| `provenance/` | The independent review and its brief, plus the original Revision 9 appendix recording the earlier prompt history. Note §C and its appendix explain which quotations have original messages available. |

## Generated data

| Output in `data/` | Contents |
|---|---|
| `monomer_results.json` | Complete simulation results, threshold and power-crossing intervals, band perturbations, native-grid forecasts, fit predictions, residuals and diagnostics used by the plots. |
| `per_cell_calibration.csv` | Counts, cutoffs and power summaries for all 48 pre-specified design cells. |
| `five_reduction_check.csv` | Single-template improvements above the hydrocarbon model for both sampling conventions and error models. |
| `bin_integration_check.json` | Correct full-width and half-width convention, quadrature diagnostics, and paired comparison using the previous centers. |
| `go2722_extracted.json` | Both original 29-bin tables converted to ppm with their native wavelengths and half-widths. |
| `luque_reduction_fits.json` | Fits to Eureka!, exoTEDRF and SPARTA. |
| `reference_spectra_check.json` | Fisher uncertainties using alternative NIR error curves and offsets, and sulfur window ratios from the Gaussian and digitized FELIX spectra. |

Other generated files are `manuscript/figures/fig1…fig7*.pdf`, both PDFs in `manuscript/`, and `manuscript/paper_counts.tex`. The scripts resolve paths relative to the project. The figure stage does not modify fitted results.

## Provenance

The starting archive was **PHYS1002_Topic3_Rev9_Archive.zip**, SHA-256 `4e07e8379e8ffe45432472019c8a927d5429b22f9836db2d8e3ddc2364a6900d`. The [public v10.0 release](https://github.com/hkwongax/phys1002-topic3/releases/tag/v10.0) contains this Revision 10 archive; v2.0 identifies the earlier Revision 9 analysis. The software license and third-party attributions appear in [LICENSE](LICENSE).

The forecasts assume the specified signal, wavelength response, noise model and scaling with visit count. Free continuum terms are evaluated at bin centers. The molecular basis is averaged over the bin. Within-spectrum covariance and across-visit noise floors are sensitivity scenarios. The finite-bank guarantee applies to its stated DMS decision and design points. The external NIR comparison uses uncertainties only.
