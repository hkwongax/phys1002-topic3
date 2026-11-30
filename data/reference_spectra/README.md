# Reference spectra used for two checks

## Near-infrared error curve

Hu et al. published K2-18 b NIRISS/SOSS and NIRSpec/G395H spectra and detector products. The error check takes the NAMELESS SOSS order 1 Visit 1 spectrum and the exoTEDRF G395H Visit 1 NRS1 and NRS2 tables. The `ignore` mask, finite positive errors and the 0.8–5.2 µm interval define the input. For each native point, σ is the mean of the lower and upper uncertainty in ppm. Each segment is aggregated independently on 0.10 µm bins. The bin variance is 1/Σ(1/σ²), conditional on independent source channels. The evaluation wavelength is the inverse-variance-weighted mean. Native depths are unused. [Source archive](https://osf.io/download/j6p7r/) · [Hu et al. dataset](https://doi.org/10.17605/OSF.IO/HPU8G)

`hu_visit1_uncertainties.csv` gives segment, nominal bin center in µm, contributing channel count, weighted wavelength in µm and standard error in ppm. Its 45 segment bins summarize 909 channels. Overlapping wavelength regions retain separate instrument entries. The Fisher comparisons in `../reference_spectra_check.json` use the same smooth MIRI benchmark in each case. They change the near-infrared wavelengths, weighting and offset choices. They leave the actual near-infrared depth measurements out of the likelihood.

## Sulfur window contrast

Tsai et al. compare semi-experimental FELIX cross sections and other sulfur opacities. Here the orange 300 K FELIX vector traces are digitized from the DMS and DMDS MIRI comparison PDFs in their arXiv source. Axis ticks map vector positions to wavelength in µm and log₁₀ cross section. Linear interpolation in log cross section and trapezoidal integration in linear cross section yield two top-hat means per molecule. This diagnostic uses the plotted curve at its display resolution. [Tsai et al., article and licensing information](https://arxiv.org/abs/2603.19803) · [Versioned source](https://arxiv.org/src/2603.19803v1)

`tsai_felix_window_means.csv` gives molecule, lower and upper limits in µm, and mean cross section in cm² per molecule. The reported ratio divides the 9.6–10.0 µm mean by the 6.8–7.2 µm mean. The dimensionless Gaussian comparison uses the same two windows. The original figure and laboratory spectra belong to their authors. The four derived means describe the digitization and averaging applied for this paper.

## Re-extraction

From the archive root, run `python code/reference_spectra.py --refresh` with pdfplumber 0.11.9 installed. The source-reader verifies the Hu ZIP digest `4ee5cb6ad42015bd8fb10f64e54329d250137ab1fa129c89a14830946adc8f18` and the Tsai source digest `559ebfc358e9b7538cb92432f6d9e37cd85bb81b25525ca777dd1ef56b2fbd1f`. The default build reads the supplied CSVs directly.
