# Revision 11 — Point-by-Point Response to the Round-2 Final Audit (20.50/25) & Round-1 Review (19.00/25)

**Manuscript:** *Abiotic Confounder Degeneracy, DMS–DMDS Discrimination, and Calibrated Candidate Biosignature Detection in JWST Transmission Spectra: A K2-18 b Case Study*  
**Author:** Wong Hok Kan (Student ID: 21171929)  
**Date:** November 30, 2026

## Round-2 Final Audit Must-Fix Items (`PHYS1002_Rev10_Final_Audit.md`, Codex / GPT-6.2 Sol xhigh)

| # | Final Audit Item | Revision 11 Fix | Where |
|---|---|---|---|
| **1** | Separate two-reduction flat-line headline (`9.71–13.95`, `χ²_ν=1.06–1.16`) from five-reduction abiotic null; give 8–15 visits its own sentence with **90% power at nominal 5%**. | Separated both headlines cleanly in Abstract, §5.6, and §7 (noting `SPARTA` gives `3.30`/`0.10` over flat); gave 8–15 transits its own sentence explicitly specifying 90% power at a nominal 5% cutoff. | Paper Abstract, §5.6, §7 |
| **2** | State sampling convention with each forecast (13/14 smooth, 16/16 JExoRES, 23/24 JexoPipe); import exact OSF half-widths into `go2722_extracted.json`; fix §5.2 `N_tr=1` Joint `A90`. | Imported exact OSF measured half-widths (`0.100–0.135 µm`) into `data/go2722_extracted.json`, ran matched center-sampled & bin-integrated forecasts (`13/14`, `16/16`, `23/24`) and exact-width empirical fits (`0.724/1.070` at `γ=0`; `1.050/1.923` at `γ=0.5`), and corrected §5.2 to `150/150/200` (white) and `200/200/200` (red). | `data/go2722_extracted.json`; `code/run_all_monomer.py`; Paper §5.2, §5.3, §5.6, Tables 1, 4, 6 |
| **3** | Narrow statistical & literature claims (remove impossibility & causal-binning claims; "selected" Table S2 bands; synthetic Joint NIR; Binet conditional `ln B = 2.2–5.6`; `G. Fernández-Rodríguez` NIR scope; Eq. 4 whitening; Luque metric contrast; opacity caveat). | Applied every narrowing edit across §1, §2.1, §2.2, §3.1, §3.3, §5.3, §5.5, §6.1, §6.2, §7, Table 7, and Bibliography (`Fernández-Rodríguez, G.`). | Paper §§1–7, Table 7, Bibliography |
| **4** | Attribute 19/25 and 20.5/25 reviews to **Codex with GPT-6.2 Sol xhigh subagents**; label edited quotes & separate multi-turn follow-ups; replace 404 v3.0 GitHub link with accurate access statement. | Corrected AI disclosure in Paper Acknowledgments and Note §C/§D; split multi-turn prompts (`P12a/b`, `P14a/b`, `P15a/b`, `P16`) and tagged `[Verbatim]` vs. `[Lightly edited]` vs. `[Summary]` in Note App. 1; replaced the unavailable link with an accurate bundle + GitHub v3.0 status statement across Paper, Note, and README. | Paper Ack/App. B; Note §§C–D, App. 1–2; `README.md` |
| **5** | Fix column overflows in Paper Tables 4 & 6 and Note filenames; fix 8 leaked heading words in `count_words.py`; fix Note §B ApJL discretionary targets & ApJ two-column option; note ~13-page compiled length. | Tightened Paper Tables 4 & 6 (split `Abio χ²/N` row); added `xurl` + `\nolinkurl{...}` + `\emergencystretch=2em` in Note; fixed nested-brace heading regex in `code/count_words.py` (236 abstract tokens, 4,797/5,331 main-text words); updated Note §B and Table 1. | `code/count_words.py`; Paper Tables 4 & 6; Note §B, Table 1, App. 1–2 |

## Prior Round-1 Items (A1–A7, Part B, Part C)

All Round-1 items from `PHYS1002_Rev9_Independent_Review.md` (A1–A7, B1–B8) remain closed and verified in Revision 11.
