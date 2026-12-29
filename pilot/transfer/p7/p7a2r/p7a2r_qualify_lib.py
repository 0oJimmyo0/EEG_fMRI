#!/usr/bin/env python3
"""Shared evaluation logic for P7-A2-R development and fresh held-out qualification."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import math
import numpy as np
from p7a2r_preprocessing import (
    gradient_aas_crop, cropped_episode_residual_metrics, evaluate_neural_transfer,
    expected_first_last_valid, make_raw_uv, detect_qrs_refractory, apply_ssp_bcg, bcg_metrics,
    waveform_metrics,
)
from p7a2r_fixtures import BANDS

BANDS_ALL = dict(BANDS)
BANDS_ALL["total"] = (1.0, 45.0)


def _add(gates, name, passed, value, threshold):
    gates[name] = {"passed": bool(passed), "value": value, "threshold": threshold}


def _gt(v, lo, hi):
    return v is not None and np.isfinite(v) and (lo <= float(v) <= hi)


def evaluate_gradient_neural_fixture(fx, window, cfg, check_linearity=False):
    fs = fx["fs_hz"]; trig = fx["triggers"]
    before, after = int(window[0]), int(window[1])
    tr_tol = int(cfg["preprocessing"]["gradient"]["tr_tol"])
    crop_a, meta_a = gradient_aas_crop(fx["gradient"], fs, trig, fx["tr_s"], window, tr_tol)
    crop_n, meta_n = gradient_aas_crop(fx["neural"], fs, trig, fx["tr_s"], window, tr_tol)
    if (meta_a["crop_start_sample"] != meta_n["crop_start_sample"]
            or meta_a["crop_end_sample_exclusive"] != meta_n["crop_end_sample_exclusive"]):
        raise RuntimeError("mismatched crop between artifact and neural conditions")
    st = meta_a["crop_start_sample"]; en = meta_a["crop_end_sample_exclusive"]
    raw_art_crop = fx["gradient"][:, st:en]
    truth_crop = fx["neural"][:, st:en]
    resid = cropped_episode_residual_metrics(raw_art_crop, crop_a, meta_a["spacing_samples"])
    transfer = evaluate_neural_transfer(
        crop_n, truth_crop, fs, float(fx["spec"]["alpha_f_hz"]),
        fx["source_maps"], BANDS_ALL
    )
    lin_max = None
    if check_linearity:
        crop_mix, _ = gradient_aas_crop(fx["gradient"] + fx["neural"], fs, trig, fx["tr_s"], window, tr_tol)
        lin_max = float(np.max(np.abs((crop_mix - crop_a) - crop_n)))
    sup = expected_first_last_valid(
        int(cfg["contract"]["expected_saved_volumes"]), cfg["contract"]["tr_s"],
        cfg["contract"]["target_fs_hz"], before, after
    )
    res = {
        "fixture_id": fx["spec"]["id"], "gate_mode": fx["spec"].get("gate_mode", "standard"),
        "window": [before, after], "fs_hz": fs, "tr_s": fx["tr_s"],
        "n_volumes": fx["n_volumes"], "n_interior_trs": meta_a["n_corrected_interior_trs"],
        "crop_start_sample": st, "crop_end_sample_exclusive": en,
        "gradient": {
            "template_residual_ratio": resid["template_residual_ratio"],
            "temporal_residual_rms_ratio": resid["temporal_residual_rms_ratio"],
            "n_epochs_evaluated": resid["n_epochs"],
            "mapping_residual_ms_max": meta_a["mapping_residual_ms_max"],
            "meta_dynamic_window": meta_a["window"],
            "interior_trs": meta_a["n_corrected_interior_trs"],
        },
        "neural_transfer": transfer,
        "linearity_check_max_abs_diff": lin_max,
        "finite": bool(np.isfinite(crop_a).all() and np.isfinite(crop_n).all()
                       and np.isfinite(truth_crop).all()),
        "support_at_expected_charite": sup,
        "alpha_f_hz": float(fx["spec"]["alpha_f_hz"]),
        "stress_note": fx["spec"].get("stress_note"),
    }
    res["gates"] = evaluate_gates(res, fx["spec"].get("gate_mode", "standard"), cfg)
    res["pass"] = bool(all(v["passed"] for v in res["gates"].values())) if res["gates"] else None
    return res


def evaluate_gates(res, gate_mode, cfg):
    qc = cfg["qualification_criteria"]
    gates = {}
    if gate_mode == "report_only":
        return gates
    g = res["gradient"]
    nt = res["neural_transfer"]
    src = nt["source_metrics"]
    _add(gates, "finite", res["finite"], res["finite"], True)
    _add(gates, "mapping_residual_ms_max", g["mapping_residual_ms_max"] <= qc["mapping_residual_ms_max"],
         g["mapping_residual_ms_max"], qc["mapping_residual_ms_max"])
    _add(gates, "gradient_template_residual_ratio",
         g["template_residual_ratio"] is not None and g["template_residual_ratio"] <= qc["gradient_template_residual_max"],
         g["template_residual_ratio"], qc["gradient_template_residual_max"])
    _add(gates, "gradient_temporal_residual_rms_ratio",
         g["temporal_residual_rms_ratio"] is not None and g["temporal_residual_rms_ratio"] <= qc["gradient_temporal_residual_max"],
         g["temporal_residual_rms_ratio"], qc["gradient_temporal_residual_max"])
    _add(gates, "support_at_expected_charite_ge_S501",
         res["support_at_expected_charite"]["max_possible_count"] >= int(cfg["contract"]["p6_support_frames"]),
         res["support_at_expected_charite"]["max_possible_count"], int(cfg["contract"]["p6_support_frames"]))
    whole = nt["whole"]
    _add(gates, "whole_retention_slope",
         _gt(whole["retention_slope"], qc["aggregate_slope_min"], qc["aggregate_slope_max"]),
         whole["retention_slope"], [qc["aggregate_slope_min"], qc["aggregate_slope_max"]])
    _add(gates, "whole_waveform_correlation",
         whole["correlation"] >= qc["waveform_correlation_min"],
         whole["correlation"], qc["waveform_correlation_min"])
    cov = nt["spatial_covariance"]
    _add(gates, "spatial_covariance_relative_frobenius_error",
         cov["covariance_relative_frobenius_error"] <= qc["spatial_covariance_error_max"],
         cov["covariance_relative_frobenius_error"], qc["spatial_covariance_error_max"])
    if "alpha" in src:
        a = src["alpha"]
        if gate_mode != "native":
            _add(gates, "alpha_narrowband_power_ratio",
                 _gt(a.get("narrowband_power_ratio"), qc["power_ratio_min"], qc["power_ratio_max"]),
                 a.get("narrowband_power_ratio"), [qc["power_ratio_min"], qc["power_ratio_max"]])
            _add(gates, "alpha_band_power_ratio_8_12",
                 _gt(a.get("alpha_band_power_ratio_8_12"), qc["power_ratio_min"], qc["power_ratio_max"]),
                 a.get("alpha_band_power_ratio_8_12"), [qc["power_ratio_min"], qc["power_ratio_max"]])
        _add(gates, "alpha_source_retention_slope",
             _gt(a.get("retention_slope"), qc["aggregate_slope_min"], qc["aggregate_slope_max"]),
             a.get("retention_slope"), [qc["aggregate_slope_min"], qc["aggregate_slope_max"]])
        _add(gates, "alpha_temporal_autocovariance_error",
             a.get("temporal_autocovariance_error") is not None and a["temporal_autocovariance_error"] <= qc["temporal_autocovariance_error_max"],
             a.get("temporal_autocovariance_error"), qc["temporal_autocovariance_error_max"])
    if "broadband" in src and gate_mode != "native":
        b = src["broadband"]
        for band, val in b.get("band_power_ratios", {}).items():
            _add(gates, f"broadband_{band}_power_ratio",
                 _gt(val, qc["power_ratio_min"], qc["power_ratio_max"]),
                 val, [qc["power_ratio_min"], qc["power_ratio_max"]])
        if "total" not in b.get("band_power_ratios", {}):
            _add(gates, "broadband_total_power_ratio_present", False, None, "required")
    if "transient" in src and gate_mode != "native":
        t = src["transient"]
        _add(gates, "transient_retention_slope",
             _gt(t.get("retention_slope"), qc["transient_slope_min"], qc["transient_slope_max"]),
             t.get("retention_slope"), [qc["transient_slope_min"], qc["transient_slope_max"]])
        _add(gates, "transient_correlation",
             t.get("correlation") is not None and t["correlation"] >= qc["transient_correlation_min"],
             t.get("correlation"), qc["transient_correlation_min"])
    return gates


def _qrs_accuracy(qrs, true_peaks, crop_start_s, duration_s, fs, cfg):
    qp = cfg["preprocessing"]["ecg_qrs"]
    det_times = qrs["retained_samples"] / float(fs) if qrs["retained_events"] else np.array([])
    tp = np.asarray(true_peaks, dtype=float) - float(crop_start_s)
    tp = tp[(tp >= 0.0) & (tp <= float(duration_s))]
    matched = 0; errs = []
    for p in tp:
        if len(det_times):
            d = float(np.min(np.abs(det_times - p)))
            if d <= 0.050:
                matched += 1; errs.append(d)
    sens = matched / max(1, len(tp))
    prec = matched / max(1, len(det_times)) if len(det_times) else 0.0
    med_err_ms = float(np.median(errs) * 1000.0) if errs else None
    if len(qrs["retained_samples"]) > 1:
        rr = np.diff(qrs["retained_samples"]) / float(fs)
        hr_hz = 1.0 / float(np.median(rr))
        no_short = bool(np.min(rr) >= qp["refractory_dedup_s"] - 1e-9)
    else:
        hr_hz = None; no_short = False
    ok = bool(
        qrs["ok"] and sens >= qp["qrs_sensitivity_min"] and prec >= qp["qrs_precision_min"]
        and med_err_ms is not None and med_err_ms <= qp["qrs_median_abs_time_error_ms_max"]
        and no_short
    )
    return {
        "n_true_peaks_in_crop": int(len(tp)), "n_retained": int(qrs["retained_events"]),
        "n_detected": int(qrs["detected_events"]), "n_dropped_refractory": int(qrs["dropped_refractory_events"]),
        "sensitivity": float(sens), "precision": float(prec),
        "median_abs_time_error_ms": med_err_ms, "no_retained_rr_below_refractory": no_short,
        "retained_pulse_bpm": float(qrs["retained_pulse_bpm"]),
        "hr_hz_used": hr_hz, "qrs_pass": ok, "qrs_errors": qrs["errors"],
    }


def _run_combined_condition(fx, eeg_full, window, cfg):
    fs = fx["fs_hz"]; trig = fx["triggers"]
    data_full = np.vstack([np.asarray(eeg_full, dtype=float),
                           np.asarray(fx["ecg"], dtype=float)[None, :],
                           np.asarray(fx["eog"], dtype=float)[None, :]])
    crop, meta = gradient_aas_crop(data_full, fs, trig, fx["tr_s"], window,
                                   int(cfg["preprocessing"]["gradient"]["tr_tol"]))
    names = list(fx["eeg_names"])
    raw = make_raw_uv(crop[:len(names)], fs, names, ecg_uv=crop[len(names)], eog_uv=crop[len(names) + 1])
    qrs = detect_qrs_refractory(raw, cfg)
    raw_clean, minfo = apply_ssp_bcg(raw, "ECG", int(cfg["preprocessing"]["bcg"]["n_eeg"]), cfg)
    post_eeg = raw_clean.get_data(picks=names) * 1e6
    return {
        "pre_bcg_eeg": crop[:len(names)], "post_bcg_eeg": post_eeg,
        "crop": crop, "meta": meta, "qrs": qrs, "minfo": minfo,
    }


def evaluate_combined_fixture(fx, window, cfg):
    fs = fx["fs_hz"]; before, after = int(window[0]), int(window[1])
    art = _run_combined_condition(fx, fx["eeg_artifact"], window, cfg)
    mix = _run_combined_condition(fx, fx["eeg_mixture"], window, cfg)
    if (art["meta"]["crop_start_sample"] != mix["meta"]["crop_start_sample"]
            or art["meta"]["crop_end_sample_exclusive"] != mix["meta"]["crop_end_sample_exclusive"]):
        raise RuntimeError("mismatched combined crop")
    st = art["meta"]["crop_start_sample"]; en = art["meta"]["crop_end_sample_exclusive"]
    spacing = art["meta"]["spacing_samples"]
    # Gradient suppression is measured on the isolated gradient-only condition;
    # cardiac/noise energy must not be misclassified as gradient residual.
    grad_only_crop, grad_meta = gradient_aas_crop(
        fx["gradient"], fs, fx["triggers"], fx["tr_s"], window,
        int(cfg["preprocessing"]["gradient"]["tr_tol"])
    )
    raw_grad_crop = fx["gradient"][:, grad_meta["crop_start_sample"]:grad_meta["crop_end_sample_exclusive"]]
    grad_resid = cropped_episode_residual_metrics(raw_grad_crop, grad_only_crop, spacing)
    duration_s = (en - st) / float(fs)
    qrs_info = _qrs_accuracy(art["qrs"], fx["ecg_true_peaks"], st / float(fs), duration_s, fs, cfg)
    hr_hz = qrs_info["hr_hz_used"] if qrs_info["hr_hz_used"] else float(fx["spec"].get("hr_bpm", 72.0)) / 60.0
    qrs_times = art["qrs"]["retained_samples"] / float(fs)
    bcg = bcg_metrics(art["pre_bcg_eeg"], art["post_bcg_eeg"], qrs_times, fs, hr_hz)
    paired = mix["post_bcg_eeg"] - art["post_bcg_eeg"]
    truth = fx["neural"][:, st:en]
    nt = evaluate_neural_transfer(paired, truth, fs, float(fx["spec"]["alpha_f_hz"]),
                                  fx["source_maps"], BANDS_ALL)
    sup = expected_first_last_valid(
        int(cfg["contract"]["expected_saved_volumes"]), cfg["contract"]["tr_s"],
        cfg["contract"]["target_fs_hz"], before, after
    )
    res = {
        "fixture_id": fx["spec"]["id"], "gate_mode": fx["spec"].get("gate_mode", "combined"),
        "window": [before, after], "fs_hz": fs, "tr_s": fx["tr_s"],
        "n_volumes": fx["n_volumes"], "alpha_overlap_rho": fx["alpha_overlap_rho"],
        "overlap_type": fx["overlap_type"],
        "gradient": {
            "template_residual_ratio": grad_resid["template_residual_ratio"],
            "temporal_residual_rms_ratio": grad_resid["temporal_residual_rms_ratio"],
            "mapping_residual_ms_max": grad_meta["mapping_residual_ms_max"],
            "meta_dynamic_window": grad_meta["window"],
        },
        "qrs": qrs_info,
        "bcg_artifact_metrics": bcg,
        "neural_transfer_through_full_pipeline": nt,
        "finite": bool(np.isfinite(art["post_bcg_eeg"]).all() and np.isfinite(mix["post_bcg_eeg"]).all()),
        "support_at_expected_charite": sup,
        "stress_note": fx["spec"].get("stress_note"),
    }
    res["gates"] = evaluate_combined_gates(res, fx["spec"].get("gate_mode", "combined"), cfg)
    res["pass"] = bool(all(v["passed"] for v in res["gates"].values()))
    # overlap adverse flag using P7-A2-P convention (<0.75 alpha slope/power)
    if fx["overlap_type"] == "alpha_overlap":
        a = nt["source_metrics"].get("alpha", {})
        ret = a.get("narrowband_power_ratio")
        res["overlap_adverse_flag"] = bool(ret is not None and ret < cfg["qualification_criteria"]["overlap_adverse_alpha_power_ratio_below"])
    else:
        res["overlap_adverse_flag"] = False
    return res


def evaluate_combined_gates(res, gate_mode, cfg):
    qc = cfg["qualification_criteria"]
    gates = {}
    if gate_mode == "report_only":
        return gates
    _add(gates, "finite", res["finite"], res["finite"], True)
    g = res["gradient"]; bm = res["bcg_artifact_metrics"]; q = res["qrs"]
    _add(gates, "gradient_template_residual_ratio",
         g["template_residual_ratio"] is not None and g["template_residual_ratio"] <= qc["gradient_template_residual_max"],
         g["template_residual_ratio"], qc["gradient_template_residual_max"])
    _add(gates, "gradient_temporal_residual_rms_ratio",
         g["temporal_residual_rms_ratio"] is not None and g["temporal_residual_rms_ratio"] <= qc["gradient_temporal_residual_max"],
         g["temporal_residual_rms_ratio"], qc["gradient_temporal_residual_max"])
    _add(gates, "mapping_residual_ms_max",
         g["mapping_residual_ms_max"] <= qc["mapping_residual_ms_max"],
         g["mapping_residual_ms_max"], qc["mapping_residual_ms_max"])
    _add(gates, "qrs_pass", q["qrs_pass"], q["qrs_pass"], True)
    bm_thr = cfg["preprocessing"]["bcg_metrics"]
    _add(gates, "bcg_matched_domain_template_residual_ratio",
         bm["matched_domain_template_residual_ratio"] is not None
         and bm["matched_domain_template_residual_ratio"] <= bm_thr["matched_domain_template_residual_max"],
         bm["matched_domain_template_residual_ratio"], bm_thr["matched_domain_template_residual_max"])
    _add(gates, "bcg_inps_harmonic_power_ratio",
         bm["inps_harmonic_power_ratio"] is not None
         and bm["inps_harmonic_power_ratio"] >= bm_thr["inps_harmonic_power_ratio_min"],
         bm["inps_harmonic_power_ratio"], bm_thr["inps_harmonic_power_ratio_min"])
    _add(gates, "support_at_expected_charite_ge_S501",
         res["support_at_expected_charite"]["max_possible_count"] >= int(cfg["contract"]["p6_support_frames"]),
         res["support_at_expected_charite"]["max_possible_count"], int(cfg["contract"]["p6_support_frames"]))
    if gate_mode == "combined" and res["overlap_type"] != "alpha_overlap":
        cq = qc["combined_nonoverlap"]
        nt = res["neural_transfer_through_full_pipeline"]
        whole = nt["whole"]; a = nt["source_metrics"].get("alpha", {})
        _add(gates, "combined_nonoverlap_whole_retention_slope",
             _gt(whole["retention_slope"], cq["aggregate_slope_min"], cq["aggregate_slope_max"]),
             whole["retention_slope"], [cq["aggregate_slope_min"], cq["aggregate_slope_max"]])
        _add(gates, "combined_nonoverlap_alpha_narrowband_power_ratio",
             _gt(a.get("narrowband_power_ratio"), cq["alpha_power_ratio_min"], cq["alpha_power_ratio_max"]),
             a.get("narrowband_power_ratio"), [cq["alpha_power_ratio_min"], cq["alpha_power_ratio_max"]])
    return gates
