#!/usr/bin/env python3
"""Run the Revision 10 analysis from versioned inputs, then write JSON/CSV outputs."""

import csv
import json
import time
import numpy as np
from scipy import linalg, stats

from fit_luque_reductions import GO_FILES, observe, read_go, run_luque
from spectral_model import (BANDS, DATA_DIR, FULL_FINE, MIRI_FINE, SMOOTH_MIRI_FULL_WIDTH_UM,
                            SemiNNLSModel, build_grid, build_templates, build_whitening,
                            eval_species, load_bands_csv)

Q_NOM = float(stats.chi2.ppf(0.90, df=1))
Q_3SIG = 9.0
FORECAST_VISITS = list(range(1, 31))
MIRI_NUISANCE = ("CH4", "C2H4", "C2H6")
JOINT_NUISANCE = ("CH4", "CO2", "C2H4", "C2H6")


def probability(hits, trials):
    ci = stats.binomtest(int(hits), trials).proportion_ci(confidence_level=0.95)
    return {"hits": int(hits), "N": trials, "pct": 100.0 * hits / trials,
            "ci_lo": 100.0 * ci.low, "ci_hi": 100.0 * ci.high}


def power_result(visits, counts, trials):
    data = [probability(hits, trials) for hits in counts]
    return {"n_tr": visits, "N": trials, "hits": [row["hits"] for row in data],
            "abio_3s": [row["pct"] for row in data],
            "ci_lo": [row["ci_lo"] for row in data], "ci_hi": [row["ci_hi"] for row in data],
            "crossing_90": next((n for n, row in zip(visits, data) if row["pct"] >= 90.0), None)}


def crossing_summary(visits, powers, intervals):
    hit = next((i for i, p in enumerate(powers) if p >= 90.0), None)
    if hit is None:
        return {"n": None}
    prev = hit - 1
    return {"n": visits[hit], "p_at_n": powers[hit], "ci95_at_n": intervals[hit],
            "n_prev": visits[prev] if hit else None, "p_prev": powers[prev] if hit else None,
            "ci95_prev": intervals[prev] if hit else None}


def moderate_mean(templates, *, dms=0.0, dmds=0.0):
    amplitudes = {"const": 2843, "haze": 25, "CH4": 120, "CO2": 90, "C2H4": 60,
                  "C2H6": 42, "DMS": dms, "DMDS": dmds}
    return sum(amplitude * templates[key] for key, amplitude in amplitudes.items())


def remaining_component(whitening, templates, nuisance, species="DMS"):
    design = np.column_stack([whitening @ templates[key] for key in nuisance])
    q, _ = linalg.qr(design, mode="economic")
    signal = whitening @ templates[species]
    return signal - q @ (q.T @ signal)


def feature_curve(coverage, gamma, visits, innovations, *, bands=BANDS, native=None,
                  half_widths=None, floor_ppm=0.0, extra_ppm=None):
    """Nominal T>9 power from a 120 ppm DMS injection with moderate hydrocarbons."""
    nuisance = JOINT_NUISANCE if coverage == "JOINT" else MIRI_NUISANCE
    free = ("const", "haze", "offset") if coverage == "JOINT" else ("const", "haze")
    counts = []
    if extra_ppm is not None:
        nuisance += ("C3H4", "CH3SH")
    for n_tr in visits:
        if native is None:
            lam, sigma, blocks = build_grid(coverage, n_tr=n_tr, floor_ppm=floor_ppm)
        else:
            lam, single_visit_sigma = native
            sigma, blocks = single_visit_sigma / np.sqrt(n_tr), [len(lam)]
        templates = build_templates(lam, blocks, coverage, bands, half_widths)
        whitening, _ = build_whitening(sigma, blocks, gamma)
        mean = moderate_mean(templates, dms=120)
        if extra_ppm is not None:
            mean += extra_ppm * (templates["C3H4"] + templates["CH3SH"])
        # Innovations are independent in whitened coordinates W L = I.
        samples = (whitening @ mean)[:, None] + innovations
        null = SemiNNLSModel(whitening, templates, free, nuisance)
        alt = SemiNNLSModel(whitening, templates, free, nuisance + ("DMS",))
        counts.append(int(np.count_nonzero(null.rss_batch(samples) - alt.rss_batch(samples) > Q_3SIG)))
    return power_result(visits, counts, innovations.shape[1])


def miri_fisher(bands, *, half_widths=None):
    wavelength, sigma, blocks = build_grid("MIRI")
    w, _ = build_whitening(sigma, blocks, 0.0)
    t = build_templates(wavelength, blocks, "MIRI", bands, half_widths)
    abio = ("const", "haze") + MIRI_NUISANCE
    with_dmds = abio + ("DMDS",)
    residual = remaining_component(w, t, abio)
    discriminant = remaining_component(w, t, with_dmds)
    in_window = (wavelength >= 9.35) & (wavelength <= 10.65)
    keep = ~in_window
    cropped = remaining_component(w[np.ix_(keep, keep)], {key: values[keep] for key, values in t.items()}, with_dmds)
    dms_flat = remaining_component(w, t, ("const",))
    dmds_flat = remaining_component(w, t, ("const",), "DMDS")
    ethylene_flat = remaining_component(w, t, ("const",), "C2H4")

    def cosine(left, right):
        return float(np.dot(left, right) / (linalg.norm(left) * linalg.norm(right)))

    return {"sigma_abio_ppm": float(1 / linalg.norm(residual)),
            "sigma_vs_dmds_ppm": float(1 / linalg.norm(discriminant)),
            "discrimination_window_share_pct": float(100 * np.sum(discriminant[in_window] ** 2) / np.sum(discriminant ** 2)),
            "leave_window_out_dmds_loss_pct": float(100 * (1 - np.sum(cropped ** 2) / np.sum(discriminant ** 2))),
            "cos_dms_c2h4": cosine(dms_flat, ethylene_flat), "cos_dms_dmds": cosine(dms_flat, dmds_flat)}


def write_json(name, data):
    (DATA_DIR / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_csv(name, rows):
    with (DATA_DIR / name).open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def empirical_results(go):
    # Keep the convenient machine-readable extract as a generated derivative of OSF.
    extract = {pipe: {"lam": lam.tolist(), "half_width_um": width.tolist(),
                      "depth_ppm": depth.tolist(), "err_ppm": err.tolist(), "source": GO_FILES[pipe]}
               for pipe, (lam, width, depth, err) in go.items()}
    write_json("go2722_extracted.json", extract)
    observed = {pipe: observe(spectrum, source=GO_FILES[pipe]) for pipe, spectrum in go.items()}
    observed.update(run_luque())
    rows = []
    names = {"jexores": "JExoRES", "jexopipe": "JexoPipe", "Eureka": "Eureka!"}
    for pipe, observation in observed.items():
        row = {"reduction": names.get(pipe, pipe), "n_bins": len(observation["wavelength_um"]),
               "source": observation["source"]}
        for mode in ("integrated", "point"):
            for gamma, noise in (("g0.0", "white"), ("g0.5", "g05")):
                for species in ("DMS", "DMDS"):
                    row[f"T_abio_to_{species}_{noise}_{mode}"] = f"{observation[mode][gamma][f'T_abio_{species}']:.6f}"
        rows.append(row)
    write_csv("five_reduction_check.csv", rows)
    return observed


def forecast_crossing_for_curve(curve):
    intervals = [list(bounds) for bounds in zip(curve["ci_lo"], curve["ci_hi"])]
    return crossing_summary(curve["n_tr"], curve["abio_3s"], intervals)


def native_miri_forecasts(go):
    results = {}
    for name, (lam, half, _, sigma) in go.items():
        innovations = np.random.default_rng(2026113033).standard_normal((len(lam), 100000))
        whiten, _ = build_whitening(sigma, [len(lam)], 0.0)
        fit = {}
        for mode, hw in (("point", None), ("integrated", half)):
            curve = feature_curve("MIRI", 0.0, FORECAST_VISITS, innovations,
                                  native=(lam, sigma), half_widths=hw)
            templates = build_templates(lam, [len(lam)], "MIRI", half_widths=hw)
            g = remaining_component(whiten, templates, ("const", "haze") + MIRI_NUISANCE)
            curve["sigma_abio_1tr"] = float(1 / linalg.norm(g))
            curve["crossing"] = forecast_crossing_for_curve(curve)
            if mode == "point":
                fit.update(curve)
            else:
                fit[mode] = curve
        results[name] = fit
    return results


def sensitivity_to_bands(go, innovations, forecast_crossings):
    out = {"center_basis": {}, "DMS_1024_cm1_weight": {}}
    for basis in ("rev9", "bend_only", "monomer"):
        bands = load_bands_csv(basis=basis)
        record = {"miri_white_fisher": miri_fisher(bands), "smooth_point_crossings": {}, "GO_2722": {}}
        for coverage in ("MIRI", "JOINT"):
            for gamma in (0.0, 0.5):
                key = f"{coverage}_g{gamma}"
                if basis == "monomer":
                    record["smooth_point_crossings"][key] = forecast_crossings[key]["abio_3s"]
                else:
                    curve = feature_curve(coverage, gamma, FORECAST_VISITS, innovations[coverage], bands=bands)
                    record["smooth_point_crossings"][key] = forecast_crossing_for_curve(curve)
        for pipe, spectrum in go.items():
            fit = observe(spectrum, bands, source=GO_FILES[pipe])
            record["GO_2722"][pipe] = {mode: {gamma: {key: row[key] for key in ("T_abio_DMS", "T_abio_DMDS")}
                                               for gamma, row in fit[mode].items()}
                                      for mode in ("point", "integrated")}
        out["center_basis"][basis] = record

    for factor in (0.75, 1.0, 1.25):
        modified = dict(BANDS)
        modified["DMS"] = [(center, width, weight * factor if np.isclose(center, 10000 / 1024) else weight)
                           for center, width, weight in BANDS["DMS"]]
        out["DMS_1024_cm1_weight"][str(factor)] = miri_fisher(modified)
    return out


def stress_test_extreme_joint(templates, whitening, model_null, model_dms):
    truth = {"const": 2843, "haze": 25, "CH4": 300, "CO2": 0, "C2H4": 0, "C2H6": 300}
    whitened_mean = whitening @ sum(a * templates[key] for key, a in truth.items())
    seed, batch_size, trials = 2026113031, 10000, 200000
    rng = np.random.default_rng(seed)
    hits = {3.0: 0, 9.0: 0}
    for _ in range(trials // batch_size):
        y = whitened_mean[:, None] + rng.standard_normal((len(whitened_mean), batch_size))
        t = model_null.rss_batch(y) - model_dms.rss_batch(y)
        for threshold in hits:
            hits[threshold] += int(np.count_nonzero(t > threshold))
    return {"seed": seed, "gamma": 0.5, "N_tr": 1, "amplitudes_ppm": truth,
            "q3": probability(hits[3.0], trials), "q9": probability(hits[9.0], trials)}


def either_sulfur_check(forecast_crossings):
    """Check the maximum component statistic at two specified point nulls."""
    n_cal, n_hold, n_power = 50000, 30000, 20000
    rng = np.random.default_rng(2026113032)
    results = {}
    for gamma in (0.0, 0.5):
        n_tr = forecast_crossings[f"JOINT_g{gamma}"]["abio_3s"]["n"]
        lam, sigma, blocks = build_grid("JOINT", n_tr=n_tr)
        t = build_templates(lam, blocks, "JOINT")
        w, _ = build_whitening(sigma, blocks, gamma)
        free = ("const", "haze", "offset")
        null = SemiNNLSModel(w, t, free, JOINT_NUISANCE)
        add_dms = SemiNNLSModel(w, t, free, JOINT_NUISANCE + ("DMS",))
        add_dmds = SemiNNLSModel(w, t, free, JOINT_NUISANCE + ("DMDS",))

        def simulate(mean, trials):
            sample = (w @ mean)[:, None] + rng.standard_normal((len(lam), trials))
            rss_null = null.rss_batch(sample)
            return np.maximum(rss_null - add_dms.rss_batch(sample), rss_null - add_dmds.rss_batch(sample))

        calibration = np.sort(simulate(moderate_mean(t), n_cal))
        evaluation = simulate(moderate_mean(t), n_hold)
        injected = simulate(moderate_mean(t, dms=120), n_power)
        key = f"JOINT_g{gamma}_N{n_tr}"
        results[key] = {"gamma": gamma, "N_tr": n_tr, "N_cal": n_cal, "cutoffs": {}}
        for label, alpha, nominal in (("5pct", 0.05, Q_NOM), ("3sigma", stats.norm.sf(3), Q_3SIG)):
            rank = int(1 + stats.binom.ppf(0.95, n_cal, 1 - alpha))
            threshold = max(nominal, float(calibration[rank - 1]))
            results[key]["cutoffs"][label] = {
                "target_alpha": float(alpha), "tolerance_rank": rank, "nominal_q": nominal,
                "pointwise_calibrated_q": threshold,
                "nominal_far": probability(np.count_nonzero(evaluation > nominal), n_hold),
                "pointwise_calibrated_far": probability(np.count_nonzero(evaluation > threshold), n_hold),
                "pointwise_calibrated_power_DMS120": probability(np.count_nonzero(injected > threshold), n_power),
            }
        nominal = results[key]["cutoffs"]["5pct"]["nominal_far"]
        results[key].update(far_pct=nominal["pct"], ci_lo=nominal["ci_lo"], ci_hi=nominal["ci_hi"])
    return results


def main():
    t0 = time.time()
    # ---------------------------------------------------------------------------
    # 3. Internal Validation Checks + Analytic Fisher Diagnostics (Table 2)
    # ---------------------------------------------------------------------------
    lam_m, sig_m1, blk_m = build_grid("MIRI", n_tr=1.0)
    W_m05, L_m05 = build_whitening(sig_m1, blk_m, 0.5)
    Sig_m05 = L_m05 @ L_m05.T
    whitening_err = float(np.max(np.abs(W_m05 @ Sig_m05 @ W_m05.T - np.eye(len(lam_m)))))

    # Noiseless recovery check + vectorized NNLS exactness check
    W_m0, _ = build_whitening(sig_m1, blk_m, 0.0)
    T_m = build_templates(lam_m, blk_m, "MIRI")
    m_full = SemiNNLSModel(W_m0, T_m, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    true_d = 2843.0 * T_m["const"] + 25.0 * T_m["haze"] + 120.0 * T_m["CH4"] + 60.0 * T_m["C2H4"] + 42.0 * T_m["C2H6"] + 120.0 * T_m["DMS"]
    a_rec, rss_rec = m_full.solve_single(W_m0 @ true_d)
    rec_err = float(np.max(np.abs(a_rec - np.array([120.0, 60.0, 42.0, 120.0]))))

    # Verify vectorized rss_batch vs scipy.optimize.nnls on 200 random trials
    rng_chk = np.random.default_rng(12345)
    Y_chk = rng_chk.standard_normal((len(lam_m), 200))
    rss_vec = m_full.rss_batch(Y_chk)
    rss_sci = np.array([m_full.solve_single(Y_chk[:, i])[1] for i in range(200)])
    vec_err = float(np.max(np.abs(rss_vec - rss_sci)))
    assert vec_err < 1e-11, f"Vectorized NNLS mismatch: {vec_err}"

    print(f"[Checks] whitening_err={whitening_err:.2e}, rec_err={rec_err:.2e}, rss_rec={rss_rec:.2e}, vec_nnls_err={vec_err:.2e}")

    # Table 2: Analytic Fisher Diagnostics + Collinearity (Condition number, VIF)
    fisher_table = {}
    collinearity = {}
    for cov in ["MIRI", "JOINT"]:
        lam, sig, blks = build_grid(cov, n_tr=1.0)
        T = build_templates(lam, blks, cov)
        free_flat = ["const", "offset"] if cov == "JOINT" else ["const"]
        abio_cols = (["const", "haze", "offset", "CH4", "CO2", "C2H4", "C2H6"] if cov == "JOINT"
                     else ["const", "haze", "CH4", "C2H4", "C2H6"])
        for gam in [0.0, 0.5]:
            W, _ = build_whitening(sig, blks, gam)
            def proj(v, cols):
                M = np.column_stack([W @ T[k] for k in cols])
                Q, _ = linalg.qr(M, mode="economic")
                return v - Q @ (Q.T @ v)
            g_dms = W @ T["DMS"]
            g_flat = proj(g_dms, free_flat)
            g_abio = proj(g_dms, abio_cols)
            g_dmds = proj(g_dms, abio_cols + ["DMDS"])
            # Cosines orthogonal to free_flat (const [+ offset])
            v_dms = proj(W @ T["DMS"], free_flat)
            v_c2h4 = proj(W @ T["C2H4"], free_flat)
            v_dmds = proj(W @ T["DMDS"], free_flat)
            cos_c2h4 = float(np.dot(v_dms, v_c2h4) / (linalg.norm(v_dms) * linalg.norm(v_c2h4)))
            cos_dmds = float(np.dot(v_dms, v_dmds) / (linalg.norm(v_dms) * linalg.norm(v_dmds)))
            sig_flat = float(1.0 / linalg.norm(g_flat))
            sig_abio = float(1.0 / linalg.norm(g_abio))
            sig_vs_dmds = float(1.0 / linalg.norm(g_dmds))
            f_abio = float(np.sum(g_abio ** 2) / np.sum(g_flat ** 2))
            f_vs_dmds = float(np.sum(g_dmds ** 2) / np.sum(g_flat ** 2))
            key = f"{cov}_g{gam}"
            fisher_table[key] = {
                "cos_C2H4": cos_c2h4, "cos_DMDS": cos_dmds, "f_abio": f_abio,
                "f_vs_DMDS": f_vs_dmds, "sigma_flat": sig_flat, "sigma_abio": sig_abio,
                "sigma_vs_DMDS": sig_vs_dmds
            }
            if gam == 0.0:
                # Condition number and VIF of normalized whitened design matrix
                cols_all = abio_cols + ["DMS"]
                M = np.column_stack([W @ T[k] for k in cols_all])
                Mn = M / np.linalg.norm(M, axis=0, keepdims=True)
                cond = float(np.linalg.cond(Mn))
                vif_dms = float(linalg.inv(Mn.T @ Mn)[-1, -1])
                collinearity[cov] = {"cond": cond, "vif_dms": vif_dms}
                if cov == "MIRI":
                    # Exact Eq. (7) bias for 100 ppm C2H4 under const + CH4 (gamma=0)
                    g_ch4 = proj(g_dms, ["const", "CH4"])
                    bias_c2h4_analytic = float(100.0 * np.dot(g_ch4, W @ T["C2H4"]) / np.dot(g_ch4, g_ch4))
                    # Verify via noiseless NNLS with CH4=120, C2H4=100
                    m_ch4_dms = SemiNNLSModel(W, T, ["const"], ["CH4", "DMS"])
                    d_test = 2843.0 * T["const"] + 120.0 * T["CH4"] + 100.0 * T["C2H4"]
                    a_t, _ = m_ch4_dms.solve_single(W @ d_test)
                    bias_c2h4_nnls = float(a_t[1])
                    # 9.35-10.65 um Fisher shares
                    mask_win = (lam >= 9.35) & (lam <= 10.65)
                    share_abio_win = float(100.0 * np.sum(g_abio[mask_win]**2) / np.sum(g_abio**2))
                    share_dmds_win = float(100.0 * np.sum(g_dmds[mask_win]**2) / np.sum(g_dmds**2))
                    # Also check extra confounders C3H4, CH3SH
                    g_c3h4 = proj(g_dms, abio_cols + ["C3H4"])
                    g_ch3sh = proj(g_dms, abio_cols + ["CH3SH"])
                    g_both = proj(g_dms, abio_cols + ["C3H4", "CH3SH"])
                    bias_ch3sh_miri = float(100.0 * np.dot(g_abio, W @ T["CH3SH"]) / np.dot(g_abio, g_abio))
                    extra_miri = [sig_abio, float(1/linalg.norm(g_c3h4)), float(1/linalg.norm(g_ch3sh)), float(1/linalg.norm(g_both))]
                else:
                    g_c3h4 = proj(g_dms, abio_cols + ["C3H4"])
                    g_ch3sh = proj(g_dms, abio_cols + ["CH3SH"])
                    g_both = proj(g_dms, abio_cols + ["C3H4", "CH3SH"])
                    bias_ch3sh_joint = float(100.0 * np.dot(g_abio, W @ T["CH3SH"]) / np.dot(g_abio, g_abio))
                    extra_joint = [sig_abio, float(1/linalg.norm(g_c3h4)), float(1/linalg.norm(g_ch3sh)), float(1/linalg.norm(g_both))]

    print("Table 2 Fisher:", json.dumps(fisher_table, indent=2))
    print(f"Collinearity: {collinearity}")
    print(f"Bias(100 ppm C2H4 | const+CH4, MIRI g=0): analytic={bias_c2h4_analytic:.2f}, NNLS={bias_c2h4_nnls:.2f}")
    print(f"9.35-10.65 um Fisher share: abio={share_abio_win:.2f}%, dmds={share_dmds_win:.2f}%")
    print(f"Extra confounders MIRI: {[round(x,2) for x in extra_miri]}, Joint: {[round(x,2) for x in extra_joint]}")
    print(f"Bias(100 ppm CH3SH): MIRI={bias_ch3sh_miri:.2f}, Joint={bias_ch3sh_joint:.2f}")

    # ---------------------------------------------------------------------------
    # 4. Five Independent Random Streams (SeedSequence 2026112201)
    #    48-cell parameter bank with CONSISTENT calibration rule max(q_cal, q_nom)
    # ---------------------------------------------------------------------------
    ss = np.random.SeedSequence(2026112201)
    rng_cal, rng_null, rng_pow, rng_dmds, rng_fcst = [np.random.default_rng(s) for s in ss.spawn(5)]

    N_CAL = 3000
    N_NULL = 3000
    N_POW = 2000
    # Wilks rank k for H=48, alpha=0.05, eta=0.05, N_cal=3000
    K_WILKS = int(1 + stats.binom.ppf(1.0 - 0.05 / 48.0, N_CAL, 0.95))  # 2886
    print(f"K_WILKS={K_WILKS} (percentile {100*K_WILKS/N_CAL:.2f}%), Q_NOM={Q_NOM:.4f}")

    A_GRID = [20, 40, 60, 80, 100, 125, 150, 200, 250, 300, 400, 500]
    cells = {}

    # Pre-draw standard normal innovations for MIRI (30) and JOINT (74)
    Z_cal = {"MIRI": rng_cal.standard_normal((30, N_CAL)), "JOINT": rng_cal.standard_normal((74, N_CAL))}
    Z_null = {"MIRI": rng_null.standard_normal((30, N_NULL)), "JOINT": rng_null.standard_normal((74, N_NULL))}
    Z_pow = {"MIRI": rng_pow.standard_normal((30, N_POW)), "JOINT": rng_pow.standard_normal((74, N_POW))}

    for cov in ["MIRI", "JOINT"]:
        free_flat = ["const", "offset"] if cov == "JOINT" else ["const"]
        free_abio = ["const", "haze", "offset"] if cov == "JOINT" else ["const", "haze"]
        ch4_pos = ["CH4", "CO2"] if cov == "JOINT" else ["CH4"]
        abio_pos = ["CH4", "CO2", "C2H4", "C2H6"] if cov == "JOINT" else ["CH4", "C2H4", "C2H6"]

        for gam in [0.0, 0.5]:
            for n_tr in [1, 3, 6, 12]:
                lam, sig, blks = build_grid(cov, n_tr=n_tr)
                T = build_templates(lam, blks, cov)
                W_true, L_true = build_whitening(sig, blks, gam)
                W_white, _ = build_whitening(sig, blks, 0.0)

                # Models under WHITE likelihood (naive flat, naive CH4, uncal abiotic)
                m_w_flat0 = SemiNNLSModel(W_white, T, free_flat, [])
                m_w_flat1 = SemiNNLSModel(W_white, T, free_flat, ["DMS"])
                m_w_ch4_0 = SemiNNLSModel(W_white, T, free_flat, ch4_pos)
                m_w_ch4_1 = SemiNNLSModel(W_white, T, free_flat, ch4_pos + ["DMS"])
                m_w_abio0 = SemiNNLSModel(W_white, T, free_abio, abio_pos)
                m_w_abio1 = SemiNNLSModel(W_white, T, free_abio, abio_pos + ["DMS"])

                # Models under TRUE whitened likelihood (calibrated composite abiotic)
                m_t_abio0 = SemiNNLSModel(W_true, T, free_abio, abio_pos)
                m_t_abio1 = SemiNNLSModel(W_true, T, free_abio, abio_pos + ["DMS"])

                # Precompute noise matrices
                E_cal = L_true @ Z_cal[cov]
                E_null = L_true @ Z_null[cov]
                E_pow = L_true @ Z_pow[cov]

                WE_cal_t = W_true @ E_cal
                WE_null_t = W_true @ E_null
                WE_null_w = W_white @ E_null
                WE_pow_t = W_true @ E_pow

                for a_abio in [0, 60, 120]:
                    # True abiotic background
                    mu_abio = (2843.0 * T["const"] + 25.0 * T["haze"]
                               + 120.0 * T["CH4"] + 90.0 * T["CO2"]
                               + a_abio * T["C2H4"] + 0.7 * a_abio * T["C2H6"])
                    wmu_t = (W_true @ mu_abio)[:, None]
                    wmu_w = (W_white @ mu_abio)[:, None]

                    # 1. Calibration stream -> Wilks q_cal and consistent q_eff = max(q_cal, Q_NOM)
                    Y_c = wmu_t + WE_cal_t
                    T_cal = np.maximum(0.0, m_t_abio0.rss_batch(Y_c) - m_t_abio1.rss_batch(Y_c))
                    q_wilks = float(np.sort(T_cal)[K_WILKS - 1])
                    q_eff = max(q_wilks, Q_NOM)

                    # 2. Held-out null evaluation stream
                    Y_nw = wmu_w + WE_null_w
                    Y_nt = wmu_t + WE_null_t

                    T_flat = np.maximum(0.0, m_w_flat0.rss_batch(Y_nw) - m_w_flat1.rss_batch(Y_nw))
                    T_ch4  = np.maximum(0.0, m_w_ch4_0.rss_batch(Y_nw) - m_w_ch4_1.rss_batch(Y_nw))
                    T_uncal = np.maximum(0.0, m_w_abio0.rss_batch(Y_nw) - m_w_abio1.rss_batch(Y_nw))
                    T_cal_eval = np.maximum(0.0, m_t_abio0.rss_batch(Y_nt) - m_t_abio1.rss_batch(Y_nt))

                    far_flat5 = float(100.0 * np.mean(T_flat > Q_NOM))
                    far_flat3 = float(100.0 * np.mean(T_flat > Q_3SIG))
                    far_ch4_5 = float(100.0 * np.mean(T_ch4 > Q_NOM))
                    far_ch4_3 = float(100.0 * np.mean(T_ch4 > Q_3SIG))
                    far_uncal = float(100.0 * np.mean(T_uncal > Q_NOM))
                    far_cal_eff = float(100.0 * np.mean(T_cal_eval > q_eff))
                    far_cal_wilks_only = float(100.0 * np.mean(T_cal_eval > q_wilks))

                    # 3. Power evaluation across A_GRID using consistent q_eff
                    wdms_t = (W_true @ T["DMS"])[:, None]
                    a90 = None
                    for a_dms in A_GRID:
                        Y_p = wmu_t + a_dms * wdms_t + WE_pow_t
                        T_p = np.maximum(0.0, m_t_abio0.rss_batch(Y_p) - m_t_abio1.rss_batch(Y_p))
                        pwr = float(np.mean(T_p > q_eff))
                        if pwr >= 0.90:
                            a90 = a_dms
                            break
                    ckey = f"{cov}_{gam}_{n_tr}_{a_abio}"
                    cells[ckey] = {
                        "q_wilks": q_wilks, "q_eff": q_eff,
                        "far_flat5": far_flat5, "far_flat3": far_flat3,
                        "far_ch4_5": far_ch4_5, "far_ch4_3": far_ch4_3,
                        "far_uncal": far_uncal, "far_cal": far_cal_eff,
                        "far_cal_wilks_only": far_cal_wilks_only,
                        "A90": a90, "A90_reached": a90 is not None,
                        "null_rejections": int(np.count_nonzero(T_cal_eval > q_eff)),
                    }

    all_far_cal = [v["far_cal"] for v in cells.values()]
    all_red_uncal = [v["far_uncal"] for k, v in cells.items() if k.split("_")[1] == "0.5"]
    cell_rows = []
    for key, result in cells.items():
        coverage, gamma, visits, abiotic = key.split("_")
        cell_rows.append({"cell": key, "coverage": coverage, "gamma": gamma,
                          "N_tr": visits, "A_abio_ppm": abiotic, "N_null": N_NULL, **result})
    write_csv("per_cell_calibration.csv", cell_rows)
    print(f"[48-cell bank] Completed in {time.time()-t0:.1f}s. FAR_cal range: {min(all_far_cal):.2f}% - {max(all_far_cal):.2f}%")
    for ck in ["MIRI_0.0_1_60", "MIRI_0.0_1_120", "MIRI_0.0_6_60", "MIRI_0.0_6_120",
               "MIRI_0.5_1_120", "MIRI_0.5_6_120", "JOINT_0.0_1_120", "JOINT_0.0_6_120", "JOINT_0.5_6_120"]:
        v = cells[ck]
        print(f"  {ck:16s}: Flat5={v['far_flat5']:5.1f} CH4_5={v['far_ch4_5']:5.1f} CH4_3={v['far_ch4_3']:5.1f} Uncal={v['far_uncal']:4.1f} Cal={v['far_cal']:4.2f} A90={v['A90']}")

    # ---------------------------------------------------------------------------
    # 5. K2-18 b Follow-Up Forecast (N_tr = 1..30, A_DMS=120, A_C2H4=60, A_C2H6=42)
    # Nominal cutoffs, with exact binomial intervals for simulated power.
    # ---------------------------------------------------------------------------
    N_FCST = 2000
    N_TRS = FORECAST_VISITS
    Z_fc = {"MIRI": rng_fcst.standard_normal((30, N_FCST)), "JOINT": rng_fcst.standard_normal((74, N_FCST))}
    Z_dm = {"MIRI": rng_dmds.standard_normal((30, N_FCST)), "JOINT": rng_dmds.standard_normal((74, N_FCST))}

    forecast = {}
    for cov in ["MIRI", "JOINT"]:
        free_flat = ["const", "offset"] if cov == "JOINT" else ["const"]
        free_abio = ["const", "haze", "offset"] if cov == "JOINT" else ["const", "haze"]
        abio_pos = ["CH4", "CO2", "C2H4", "C2H6"] if cov == "JOINT" else ["CH4", "C2H4", "C2H6"]
        for gam in [0.0, 0.5]:
            counts = {name: [] for name in ("flat_3s", "abio_5pct", "abio_3s", "dmds_5pct")}
            for n_tr in N_TRS:
                lam, sig, blks = build_grid(cov, n_tr=n_tr)
                T = build_templates(lam, blks, cov)
                W_t, L_t = build_whitening(sig, blks, gam)
                W_w, _ = build_whitening(sig, blks, 0.0)
                mu_sig = (2843.0 * T["const"] + 25.0 * T["haze"]
                          + 120.0 * T["CH4"] + 90.0 * T["CO2"]
                          + 60.0 * T["C2H4"] + 42.0 * T["C2H6"] + 120.0 * T["DMS"])
                E = L_t @ Z_fc[cov]
                Yw = (W_w @ mu_sig)[:, None] + W_w @ E
                Yt = (W_t @ mu_sig)[:, None] + W_t @ E

                m_f0 = SemiNNLSModel(W_w, T, free_flat, [])
                m_f1 = SemiNNLSModel(W_w, T, free_flat, ["DMS"])
                m_a0 = SemiNNLSModel(W_t, T, free_abio, abio_pos)
                m_a1 = SemiNNLSModel(W_t, T, free_abio, abio_pos + ["DMS"])
                # Nested DMS vs DMDS test: M0 = abio + DMDS vs M1 = abio + DMDS + DMS
                m_d0 = SemiNNLSModel(W_t, T, free_abio, abio_pos + ["DMDS"])
                m_d1 = SemiNNLSModel(W_t, T, free_abio, abio_pos + ["DMDS", "DMS"])

                Tf = np.maximum(0.0, m_f0.rss_batch(Yw) - m_f1.rss_batch(Yw))
                Ta = np.maximum(0.0, m_a0.rss_batch(Yt) - m_a1.rss_batch(Yt))
                E_dm = L_t @ Z_dm[cov]
                Ydm = (W_t @ mu_sig)[:, None] + W_t @ E_dm
                Td = np.maximum(0.0, m_d0.rss_batch(Ydm) - m_d1.rss_batch(Ydm))

                counts["flat_3s"].append(int(np.count_nonzero(Tf > Q_3SIG)))
                counts["abio_5pct"].append(int(np.count_nonzero(Ta > Q_NOM)))
                counts["abio_3s"].append(int(np.count_nonzero(Ta > Q_3SIG)))
                counts["dmds_5pct"].append(int(np.count_nonzero(Td > Q_NOM)))
            res = {"n_tr": N_TRS, "N": N_FCST, "hits": counts, "ci95_pct": {}}
            for name, hits in counts.items():
                answers = [probability(h, N_FCST) for h in hits]
                res[name] = [answer["pct"] for answer in answers]
                res["ci95_pct"][name] = [[answer["ci_lo"], answer["ci_hi"]] for answer in answers]
            forecast[f"{cov}_g{gam}"] = res

    forecast_crossings = {
        key: {name: crossing_summary(row["n_tr"], row[name], ci)
              for name, ci in row["ci95_pct"].items()}
        for key, row in forecast.items()
    }
    floor_res = feature_curve("MIRI", 0.0, N_TRS, Z_fc["MIRI"], floor_ppm=15.0)
    forecast["MIRI_g0.0_floor15"] = floor_res
    half_width = SMOOTH_MIRI_FULL_WIDTH_UM / 2
    integrated = {f"MIRI_g{gamma}": feature_curve("MIRI", gamma, N_TRS, Z_fc["MIRI"], half_widths=half_width)
                  for gamma in (0.0, 0.5)}
    for curve in integrated.values():
        curve["crossing"] = forecast_crossing_for_curve(curve)

    # For extrapolating to visits, keep the interior Fisher approximation
    # and the constrained Monte Carlo results distinguishable in the output.
    joint_extra_power = {}
    for n_tr in N_TRS:
        lam, sig, blocks = build_grid("JOINT", n_tr=n_tr)
        templates = build_templates(lam, blocks, "JOINT")
        w, _ = build_whitening(sig, blocks, 0.0)
        cols = ("const", "haze", "offset") + JOINT_NUISANCE + ("C3H4", "CH3SH")
        sigma_dms = float(1 / linalg.norm(remaining_component(w, templates, cols)))
        joint_extra_power[n_tr] = {"sigma_dms": sigma_dms,
                                   "power_3s_fisher": float(100 * stats.norm.cdf(120 / sigma_dms - 3))}
    extra_z = np.random.default_rng(2026113034).standard_normal((74, 4000))
    extra_monte_carlo = {str(ppm): feature_curve("JOINT", 0.0, N_TRS, extra_z, extra_ppm=ppm)
                         for ppm in (0, 60)}
    for curve in extra_monte_carlo.values():
        curve["crossing"] = forecast_crossing_for_curve(curve)

    print("\n[K2-18 b Forecast — 90% crossings]")
    for k in ["MIRI_g0.0", "MIRI_g0.5", "JOINT_g0.0", "JOINT_g0.5"]:
        r = forecast[k]
        def first90(arr):
            for n, v in zip(r["n_tr"], arr):
                if v >= 90.0:
                    return f"{n} ({v:.1f}%)"
            return ">30"
        print(f"  {k:12s}: flat3s={first90(r['flat_3s']):12s} abio5%={first90(r['abio_5pct']):12s} abio3s={first90(r['abio_3s']):12s} dmds5%={first90(r['dmds_5pct'])}")
        if k == "MIRI_g0.0":
            print(f"    MIRI g=0 at N=3,4: flat3s={r['flat_3s'][2]:.1f}%, {r['flat_3s'][3]:.1f}% | abio3s={r['abio_3s'][2]:.1f}%, {r['abio_3s'][3]:.1f}%")
            print(f"    MIRI g=0 abio3s at N=10,12,13,14: {[round(r['abio_3s'][i-1],2) for i in [10,12,13,14]]}")
        if k == "MIRI_g0.5":
            print(f"    MIRI g=0.5 at N=3,4: abio3s={r['abio_3s'][2]:.1f}%, {r['abio_3s'][3]:.1f}%")
    print("  MIRI g=0 +15ppm floor:", [(n, round(p,1), round(lo,1), round(hi,1)) for n,p,lo,hi in zip(floor_res["n_tr"], floor_res["abio_3s"], floor_res["ci_lo"], floor_res["ci_hi"])])
    print("  Joint +C3H4+CH3SH Fisher 3s power:", [(n, round(v['sigma_dms'],1), round(v['power_3s_fisher'],1)) for n,v in joint_extra_power.items() if n in [6,10,14,16,18,20,22,24,26]])

    # ---------------------------------------------------------------------------
    # 6. Organosulfur Mixture Curve (N_tr=6, MIRI, gamma=0, 120 ppm total)
    # ---------------------------------------------------------------------------
    f_grid = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    lam, sig, blks = build_grid("MIRI", n_tr=6)
    T = build_templates(lam, blks, "MIRI")
    W_t, L_t = build_whitening(sig, blks, 0.0)
    m_a0 = SemiNNLSModel(W_t, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    m_a1_dms = SemiNNLSModel(W_t, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    m_dmds0 = SemiNNLSModel(W_t, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMDS"])
    m_both = SemiNNLSModel(W_t, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMDS", "DMS"])

    mix_res = {"f_dmds": f_grid, "dms_above_abio": [], "rej_dmds_for_dms": [], "rej_dms_for_dmds": []}
    E_mix = W_t @ (L_t @ Z_dm["MIRI"])
    for f_dm in f_grid:
        mu = (2843.0 * T["const"] + 25.0 * T["haze"]
              + 120.0 * T["CH4"] + 60.0 * T["C2H4"] + 42.0 * T["C2H6"]
              + 120.0 * (1.0 - f_dm) * T["DMS"] + 120.0 * f_dm * T["DMDS"])
        Y = (W_t @ mu)[:, None] + E_mix
        r_a0 = m_a0.rss_batch(Y)
        r_dms = m_a1_dms.rss_batch(Y)
        r_dmds = m_dmds0.rss_batch(Y)
        r_both = m_both.rss_batch(Y)
        mix_res["dms_above_abio"].append(float(100.0 * np.mean(np.maximum(0.0, r_a0 - r_dms) > Q_NOM)))
        mix_res["rej_dmds_for_dms"].append(float(100.0 * np.mean(np.maximum(0.0, r_dmds - r_both) > Q_NOM)))
        mix_res["rej_dms_for_dmds"].append(float(100.0 * np.mean(np.maximum(0.0, r_dms - r_both) > Q_NOM)))
    print("\n[Mixture curve N=6, MIRI g=0]")
    for i, f_dm in enumerate(f_grid):
        print(f"  f_DMDS={f_dm:.1f}: DMS>abio={mix_res['dms_above_abio'][i]:.1f}%, rej_DMDS={mix_res['rej_dmds_for_dms'][i]:.1f}%, rej_DMS={mix_res['rej_dms_for_dmds'][i]:.1f}%")

    # ---------------------------------------------------------------------------
    # 7. Referee Diagnostics (SeedSequence 2026112299)
    #    (a) Boundary sweep A_C2H4 in [0, 300] + Off-grid boundary counterexample
    #    (b) Red-noise misspecification (AR 0.3/0.5/0.7 + GP-SE)
    #    (c) Bin-width sweep & Nonlinear Beer-Lambert CH4 masking
    #    (d) High-N (20,000) 3-sigma tail check with exact 95% Clopper-Pearson CI
    # ---------------------------------------------------------------------------
    rng_ref = np.random.default_rng(2026112299)

    # (a1) Boundary sweep A_C2H4 in [0, 300] (N=3000, MIRI g=0, Ntr=1)
    lam, sig, blks = build_grid("MIRI", n_tr=1)
    T = build_templates(lam, blks, "MIRI")
    W_0, L_0 = build_whitening(sig, blks, 0.0)
    m0 = SemiNNLSModel(W_0, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    m1 = SemiNNLSModel(W_0, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    Z_b = rng_ref.standard_normal((30, 3000))
    # Calibrate Wilks@60 and Emp95@60
    mu60 = 2843.0*T["const"] + 25.0*T["haze"] + 120.0*T["CH4"] + 60.0*T["C2H4"] + 42.0*T["C2H6"]
    Y60 = (W_0 @ mu60)[:, None] + W_0 @ (L_0 @ rng_ref.standard_normal((30, 3000)))
    T60 = np.maximum(0.0, m0.rss_batch(Y60) - m1.rss_batch(Y60))
    q_emp95 = float(np.percentile(T60, 95.0))
    q_w60 = float(np.sort(T60)[K_WILKS - 1])

    sweep_c2 = [0, 30, 60, 120, 200, 300]
    sweep_res = {"a_c2h4": sweep_c2, "q_emp95": q_emp95, "q_w60": q_w60, "far_emp95": [], "far_w60": [], "far_nom": []}
    E_b = W_0 @ (L_0 @ Z_b)
    for ac2 in sweep_c2:
        mu = 2843.0*T["const"] + 25.0*T["haze"] + 120.0*T["CH4"] + ac2*T["C2H4"] + 0.7*ac2*T["C2H6"]
        Y = (W_0 @ mu)[:, None] + E_b
        Ts = np.maximum(0.0, m0.rss_batch(Y) - m1.rss_batch(Y))
        sweep_res["far_emp95"].append(float(100.0 * np.mean(Ts > q_emp95)))
        sweep_res["far_w60"].append(float(100.0 * np.mean(Ts > q_w60)))
        sweep_res["far_nom"].append(float(100.0 * np.mean(Ts > Q_NOM)))

    # (a2) Off-grid boundary-face counterexample: Joint, g=0.5, Ntr=1, C2H4=0, C2H6=120 (N=30,000)
    lam_j, sig_j, blks_j = build_grid("JOINT", n_tr=1)
    T_j = build_templates(lam_j, blks_j, "JOINT")
    W_j05, L_j05 = build_whitening(sig_j, blks_j, 0.5)
    mj0 = SemiNNLSModel(W_j05, T_j, ["const", "haze", "offset"], ["CH4", "CO2", "C2H4", "C2H6"])
    mj1 = SemiNNLSModel(W_j05, T_j, ["const", "haze", "offset"], ["CH4", "CO2", "C2H4", "C2H6", "DMS"])
    mu_offgrid = 2843.0*T_j["const"] + 25.0*T_j["haze"] + 120.0*T_j["CH4"] + 90.0*T_j["CO2"] + 120.0*T_j["C2H6"]
    Z_og = rng_ref.standard_normal((74, 30000))
    Y_og = (W_j05 @ mu_offgrid)[:, None] + W_j05 @ (L_j05 @ Z_og)
    T_og = np.maximum(0.0, mj0.rss_batch(Y_og) - mj1.rss_batch(Y_og))
    og_hits = int(np.sum(T_og > Q_NOM))
    og_far = float(100.0 * og_hits / 30000)
    og_ci = stats.binomtest(og_hits, 30000).proportion_ci(confidence_level=0.95)
    og_q95 = float(np.percentile(T_og, 95.0))
    print(f"\n[Boundary sweep] q_emp95={q_emp95:.3f}, q_w60={q_w60:.3f}")
    print(f"  FAR(w60): {[round(x,2) for x in sweep_res['far_w60']]}")
    print(f"  FAR(nom): {[round(x,2) for x in sweep_res['far_nom']]}")
    print(f"[Off-grid Joint g=0.5 N=1 C2H4=0 C2H6=120 (N=30k)]: FAR(2.7055)={og_far:.2f}% [{100*og_ci.low:.2f}%, {100*og_ci.high:.2f}%], q95={og_q95:.3f}")

    # (a3) Fresh-draw check of q=3.0 at this specific nuisance point
    og_val = []
    for seed_v in [2026112301, 2026112302]:
        rng_v = np.random.default_rng(seed_v)
        Z_v = rng_v.standard_normal((74, 30000))
        Y_v = (W_j05 @ mu_offgrid)[:, None] + W_j05 @ (L_j05 @ Z_v)
        T_v = np.maximum(0.0, mj0.rss_batch(Y_v) - mj1.rss_batch(Y_v))
        hits_v = int(np.sum(T_v > 3.0))
        ci_v = stats.binomtest(hits_v, 30000).proportion_ci(confidence_level=0.95)
        og_val.append({"seed": seed_v, "hits": hits_v, "N": 30000,
                       "far_pct": 100.0 * hits_v / 30000,
                       "ci_lo": 100.0 * ci_v.low, "ci_hi": 100.0 * ci_v.high})
        print(f"  [q=3.0 validation seed {seed_v}] FAR={100.0*hits_v/30000:.2f}% "
              f"[{100*ci_v.low:.2f}%, {100*ci_v.high:.2f}%]")

    offgrid_hits = sum(item["hits"] for item in og_val)
    offgrid_N = sum(item["N"] for item in og_val)
    offgrid_pooled = probability(offgrid_hits, offgrid_N)
    offgrid_pooled["one_sided_upper95_pct"] = float(100 * stats.beta.ppf(0.95, offgrid_hits + 1, offgrid_N - offgrid_hits))
    offgrid_extreme = stress_test_extreme_joint(T_j, W_j05, mj0, mj1)
    either_sulfur = either_sulfur_check(forecast_crossings)

    # (b) Red-noise misspecification (AR 0.3, 0.5, 0.7 and GP-SE ell=0.35, rho=0.6; N=1500, MIRI Ntr=1)
    N_RN = 1500
    lam, sig, blks = build_grid("MIRI", n_tr=1)
    T = build_templates(lam, blks, "MIRI")
    W_w, _ = build_whitening(sig, blks, 0.0)
    W_05, _ = build_whitening(sig, blks, 0.5)
    mw0 = SemiNNLSModel(W_w, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    mw1 = SemiNNLSModel(W_w, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    m05_0 = SemiNNLSModel(W_05, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    m05_1 = SemiNNLSModel(W_05, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    mu_rn = 2843.0*T["const"] + 25.0*T["haze"] + 120.0*T["CH4"] + 60.0*T["C2H4"] + 42.0*T["C2H6"]

    rn_res = {}
    for label, kind, param in [("AR(0.3)", "ar", 0.3), ("AR(0.5)", "ar", 0.5), ("AR(0.7)", "ar", 0.7), ("GP-SE", "gp", (0.35, 0.6))]:
        if kind == "ar":
            _, L_rn = build_whitening(sig, blks, param)
        else:
            ell, rho = param
            dmat = np.abs(lam[:, None] - lam[None, :])
            R_gp = (1.0 - rho) * np.eye(len(lam)) + rho * np.exp(-0.5 * (dmat / ell) ** 2)
            L_rn = linalg.cholesky(np.outer(sig, sig) * R_gp, lower=True)
        D = mu_rn[:, None] + L_rn @ rng_ref.standard_normal((len(lam), N_RN))
        Yw = W_w @ D
        Y05 = W_05 @ D
        Tw = np.maximum(0.0, mw0.rss_batch(Yw) - mw1.rss_batch(Yw))
        T05 = np.maximum(0.0, m05_0.rss_batch(Y05) - m05_1.rss_batch(Y05))
        # Two-stage estimated gamma-hat GLS
        ghats = []
        T_est = np.zeros(N_RN)
        for i in range(N_RN):
            # Stage 1: white-noise fit residuals under abiotic null
            y_i = Yw[:, i]
            a_i, _ = mw0.solve_single(y_i)
            # Reconstruct residuals r_i = (I - Q Q^T)(y_i - Xp a_i)
            Xp_i = np.column_stack([W_w @ T[c] for c in ["CH4", "C2H4", "C2H6"]])
            r_i = y_i - Xp_i @ a_i
            r_i = r_i - mw0.Q @ (mw0.Q.T @ r_i)
            g_hat = float(np.clip(np.dot(r_i[:-1], r_i[1:]) / np.dot(r_i, r_i), 0.0, 0.85))
            ghats.append(g_hat)
            W_e, _ = build_whitening(sig, blks, g_hat)
            ye = W_e @ D[:, i]
            me0 = SemiNNLSModel(W_e, T, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
            me1 = SemiNNLSModel(W_e, T, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
            _, r0 = me0.solve_single(ye)
            _, r1 = me1.solve_single(ye)
            T_est[i] = max(0.0, r0 - r1)
        rn_res[label] = {
            "white": float(100.0 * np.mean(Tw > Q_NOM)),
            "fixed05": float(100.0 * np.mean(T05 > Q_NOM)),
            "est_gls": float(100.0 * np.mean(T_est > Q_NOM)),
            "ghat_mean": float(np.mean(ghats)),
            "ghat_std": float(np.std(ghats)),
        }
    print("\n[Red-noise misspec]:", json.dumps(rn_res, indent=2))

    # (c) Bin-width sweep & Nonlinear Beer-Lambert masking
    bw_sigmas = []
    bw_cos = []
    for dl in [0.10, 0.20, 0.30, 0.40]:
        for ph in [0.0, 0.2, 0.4, 0.6, 0.8]:
            lm, sm, bm = build_grid("MIRI", dlam_miri=dl, phase=ph, n_tr=1.0)
            Tm = build_templates(lm, bm, "MIRI")
            Wm, _ = build_whitening(sm, bm, 0.0)
            M = np.column_stack([Wm @ Tm[k] for k in ["const", "haze", "CH4", "C2H4", "C2H6"]])
            Q, _ = linalg.qr(M, mode="economic")
            gd = Wm @ Tm["DMS"]
            gp = gd - Q @ (Q.T @ gd)
            bw_sigmas.append(float(1.0 / linalg.norm(gp)))
            c0 = (Wm @ Tm["const"]) / linalg.norm(Wm @ Tm["const"])
            vd = gd - np.dot(c0, gd) * c0
            vdm = (Wm @ Tm["DMDS"]) - np.dot(c0, Wm @ Tm["DMDS"]) * c0
            bw_cos.append(float(np.dot(vd, vdm) / (linalg.norm(vd) * linalg.norm(vdm))))
    print(f"\n[Bin-width sweep] sigma_abio: {min(bw_sigmas):.2f} - {max(bw_sigmas):.2f}, cos_DMDS: {min(bw_cos):.3f} - {max(bw_cos):.3f}")

    # Nonlinear Beer-Lambert proxy at N_tr=3 (MIRI and JOINT, gamma=0, N=1500)
    # A log-optical-depth illustration. Each isolated template reaches the
    # linear model's peak height; overlapping opacities need not add in depth.
    nl_res = {}
    for cov in ["MIRI", "JOINT"]:
        lam_n, sig_n, blks_n = build_grid(cov, n_tr=3)
        Tn = build_templates(lam_n, blks_n, cov)
        Wn, Ln = build_whitening(sig_n, blks_n, 0.0)
        free_a = ["const", "haze", "offset"] if cov == "JOINT" else ["const", "haze"]
        pos_a = ["CH4", "CO2", "C2H4", "C2H6"] if cov == "JOINT" else ["CH4", "C2H4", "C2H6"]
        mn0 = SemiNNLSModel(Wn, Tn, free_a, pos_a)
        mn1 = SemiNNLSModel(Wn, Tn, free_a, pos_a + ["DMS"])
        E_n = Wn @ (Ln @ rng_ref.standard_normal((len(lam_n), 1500)))
        # Linear 3-transit power for comparison (A_DMS=120, A_C2H4=60)
        mu_lin = 2843.0*Tn["const"] + 25.0*Tn["haze"] + 120.0*Tn["CH4"] + 90.0*Tn["CO2"] + 60.0*Tn["C2H4"] + 42.0*Tn["C2H6"] + 120.0*Tn["DMS"]
        T_lin = np.maximum(0.0, mn0.rss_batch((Wn@mu_lin)[:,None]+E_n) - mn1.rss_batch((Wn@mu_lin)[:,None]+E_n))
        ppm_per_scale_height = 25.34
        def isolated_opacity(peak_ppm):
            return np.expm1(peak_ppm / ppm_per_scale_height)
        abio_ppm = {"CH4": 120, "CO2": 90, "C2H4": 60, "C2H6": 42}
        tau = 1.0 + sum(isolated_opacity(peak) * Tn[species] for species, peak in abio_ppm.items())
        continuum = 2843.0 + 25.0 * Tn["haze"]
        mu_nl0 = continuum + ppm_per_scale_height * np.log(tau)
        mu_nl1 = continuum + ppm_per_scale_height * np.log(tau + isolated_opacity(120) * Tn["DMS"])
        T_nl0 = np.maximum(0.0, mn0.rss_batch((Wn@mu_nl0)[:,None]+E_n) - mn1.rss_batch((Wn@mu_nl0)[:,None]+E_n))
        T_nl1 = np.maximum(0.0, mn0.rss_batch((Wn@mu_nl1)[:,None]+E_n) - mn1.rss_batch((Wn@mu_nl1)[:,None]+E_n))
        nl_res[cov] = {
            "lin_power_3s": float(100.0 * np.mean(T_lin > Q_3SIG)),
            "nl_far_5pct": float(100.0 * np.mean(T_nl0 > Q_NOM)),
            "nl_power_3s": float(100.0 * np.mean(T_nl1 > Q_3SIG)),
        }
    print("[Nonlinear masking N=3]:", json.dumps(nl_res, indent=2))

    # (d) High-N 3-sigma tail check (N_cal = 20,000 at N_tr = 13, MIRI g=0)
    lam_t, sig_t, blks_t = build_grid("MIRI", n_tr=13)
    T_t = build_templates(lam_t, blks_t, "MIRI")
    W_t, L_t = build_whitening(sig_t, blks_t, 0.0)
    mt0 = SemiNNLSModel(W_t, T_t, ["const", "haze"], ["CH4", "C2H4", "C2H6"])
    mt1 = SemiNNLSModel(W_t, T_t, ["const", "haze"], ["CH4", "C2H4", "C2H6", "DMS"])
    mu_t = 2843.0*T_t["const"] + 25.0*T_t["haze"] + 120.0*T_t["CH4"] + 60.0*T_t["C2H4"] + 42.0*T_t["C2H6"]
    Y_tail = (W_t @ mu_t)[:, None] + W_t @ (L_t @ rng_ref.standard_normal((30, 20000)))
    T_tail = np.maximum(0.0, mt0.rss_batch(Y_tail) - mt1.rss_batch(Y_tail))
    tail_hits = int(np.sum(T_tail > Q_3SIG))
    tail_far = float(tail_hits / 20000.0)
    tail_ci = stats.binomtest(tail_hits, 20000).proportion_ci(confidence_level=0.95)
    tail_q = float(np.quantile(T_tail, 1.0 - 0.00135))
    print(f"[High-N 3s tail N=20k, Ntr=13]: hits={tail_hits}, FAR={tail_far:.2e} (95% CI [{tail_ci.low:.2e}, {tail_ci.high:.2e}]), q99.865={tail_q:.3f}")

    go = read_go()
    observed = empirical_results(go)
    comparison = sensitivity_to_bands(go, Z_fc, forecast_crossings)
    native = native_miri_forecasts(go)
    point_fisher = miri_fisher(BANDS)
    integrated_fisher = miri_fisher(BANDS, half_widths=half_width)
    previous_bands = load_bands_csv(basis="rev9")
    old_width = feature_curve("MIRI", 0.0, [12, 13, 14], Z_fc["MIRI"], bands=previous_bands,
                              half_widths=half_width / 2)
    correct_width = feature_curve("MIRI", 0.0, [12, 13, 14], Z_fc["MIRI"], bands=previous_bands,
                                  half_widths=half_width)
    bin_integration = {
        "method": "Average molecular Gaussian templates by 16-point Gauss-Legendre quadrature "
                  "between bin edges. The log-continuum is evaluated at centers.",
        "full_width_um": SMOOTH_MIRI_FULL_WIDTH_UM, "half_width_um": half_width,
        "point_sampled": point_fisher, "bin_integrated": integrated_fisher,
        "change_pct": {key: 100 * (integrated_fisher[key] / point_fisher[key] - 1)
                       for key in ("sigma_abio_ppm", "sigma_vs_dmds_ppm")},
        "power_point_g0": forecast_crossings["MIRI_g0.0"]["abio_3s"],
        "power_integrated_g0": integrated["MIRI_g0.0"]["crossing"],
        "rev9_basis_width_check": {"0.10_um_full": old_width, "0.20_um_full": correct_width},
    }
    write_json("bin_integration_check.json", bin_integration)
    def red_median_ratio(spectrum):
        lam, _, _, errors = spectrum
        red = lam > 10.5
        envelope = 75.0 * np.exp(1.35 * ((lam[red] - 6.0) / 6.0) ** 1.35)
        return float(np.median(errors[red] / envelope))
    diagnostic = {"go_depth_difference_rms_ppm": float(np.sqrt(np.mean((go["jexores"][2] - go["jexopipe"][2]) ** 2))),
                  "red_error_ratio_median_gt_10p5_um": {name: red_median_ratio(sp) for name, sp in go.items()}}

    # Save all results
    out = {
        "checks": {"whitening_err": whitening_err, "rec_err": rec_err, "rss_rec": rss_rec, "vec_err": vec_err},
        "collinearity": collinearity,
        "fisher": fisher_table,
        "bias_c2h4_miri_g0": bias_c2h4_analytic,
        "bias_c2h4_nnls": bias_c2h4_nnls,
        "fisher_win_share": {"abio": share_abio_win, "dmds": share_dmds_win,
                             "leave_window_out_dmds_loss_pct": point_fisher["leave_window_out_dmds_loss_pct"]},
        "extra_confounders": {"miri": extra_miri, "joint": extra_joint, "bias_ch3sh_miri": bias_ch3sh_miri, "bias_ch3sh_joint": bias_ch3sh_joint, "joint_extra_power": joint_extra_power, "joint_extra_fisher": joint_extra_power,
                              "joint_extra_mc": extra_monte_carlo},
        "cells": cells,
        "all_far_cal_range": [min(all_far_cal), max(all_far_cal)],
        "all_red_uncal_range": [min(all_red_uncal), max(all_red_uncal)],
        "calibration_bank": {"cells": len(cells), "N_cal": N_CAL, "N_null": N_NULL, "N_power": N_POW,
                             "amplitude_grid_ppm": A_GRID, "threshold_order_rank": K_WILKS,
                             "per_cell_tolerance_failure_bound": float(stats.binom.sf(K_WILKS - 1, N_CAL, 0.95)),
                             "simultaneous_failure_bound": float(len(cells) * stats.binom.sf(K_WILKS - 1, N_CAL, 0.95))},
        "forecast": forecast,
        "forecast_crossings": forecast_crossings,
        "forecast_integrated": integrated,
        "native_error_forecasts": native,
        "nominal_cutoffs": {"5pct": Q_NOM, "3sigma": Q_3SIG},
        "bin_integration": bin_integration,
        "band_sensitivity": comparison,
        "mixture": mix_res,
        "boundary_sweep": sweep_res,
        "offgrid_boundary": {"hits": og_hits, "N": 30000, "far_pct": og_far, "ci_lo": 100*og_ci.low, "ci_hi": 100*og_ci.high, "q95": og_q95, "validation_q3": og_val,
                             "validation_q3_pooled": offgrid_pooled,
                             "extreme_face_CH4_C2H6_300": offgrid_extreme},
        "either_sulfur_far": either_sulfur,
        "red_noise": rn_res,
        "bin_width": {"sigma_min": min(bw_sigmas), "sigma_max": max(bw_sigmas), "cos_min": min(bw_cos), "cos_max": max(bw_cos)},
        "nonlinear": nl_res,
        "tail_check": {"hits": tail_hits, "N": 20000, "n_tr": 13, "far": tail_far, "ci_lo": tail_ci.low, "ci_hi": tail_ci.high, "q99865": tail_q},
        "empirical": {f"{name}_{gamma}": row for name in go for gamma, row in observed[name]["point"].items()},
        "empirical_integrated": {f"{name}_{gamma}": row for name in go for gamma, row in observed[name]["integrated"].items()},
        "empirical_all": observed,
        "empirical_diagnostics": diagnostic,
    }
    write_json("monomer_results.json", out)
    print(f"Completed in {time.time() - t0:.1f} s. Outputs in {DATA_DIR}")


if __name__ == "__main__":
    main()
