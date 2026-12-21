#!/usr/bin/env python3
"""P7-A2-P synthetic qualification runner (synthetic data only; no real payload).

Runs:
1) five-dummy trigger alignment hypotheses + synchronization error cases
2) sampling-rate conversion 5000->200 Hz passband/alias/determinism
3) gradient AAS at 200 Hz and native 5000 Hz fixtures + neural retention
4) EOG SSP blink reduction/neural retention
5) channel QC (flatline/missing/nonfinite/outlier)
6) ECG/QRS variable RR + error/jitter + refractory dedup
7) TR 1.94 s contamination propagation and contiguous support arithmetic
8) development vs held-out BCG method comparison (SSP ranks 1-3, OBS ranks 1/2/4,
   ICA-ECG top1/top2, no-correction baseline) with independent artifact and
   neural-preservation metrics.

Writes P7A2P_SYNTHETIC_QUALIFICATION_RESULTS.json. No thresholds are tuned on
held-out fixtures; held-out qualification is evaluated once with frozen config.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json, math, time, warnings
from pathlib import Path
import numpy as np
import scipy.signal as sps
import mne
mne.set_log_level("ERROR")
from p7a2p_preprocessing import (
    load_config, make_raw_uv, resample_raw_to_target, gradient_aas_crop, gradient_template_metric,
    apply_eog_ssp, detect_qrs_refractory, apply_bcg_method, bcg_metrics, neural_retention_slope,
    channel_qc_uv, bad_interval_and_support, resolve_dummy_alignment,
    expected_first_last_valid, max_possible_support_frames, minimum_volumes_for_support,
)
from p7a2p_synthetic_fixtures import (
    generate_bcg_fixture, generate_gradient_fixture, make_eog_fixture,
    make_alignment_cases, make_channel_qc_cases,
)

HERE = Path(__file__).resolve().parent
CFG = load_config()


def _summary_from_retention(corr_uv, truth, names):
    out = {}
    for k in ("narrowband", "broadband", "transient"):
        T = truth[k]
        if np.max(np.abs(T)) < 1e-12:
            out[k] = None
        else:
            out[k] = neural_retention_slope(corr_uv, T)
    return out


def run_alignment():
    fs = 5000.0
    tr = CFG["contract"]["tr_s"]
    cases = make_alignment_cases(CFG)
    res = {}
    for name, c in cases.items():
        r = resolve_dummy_alignment(c["triggers"], fs, tr, c["n_bold"], CFG, evidence=c["evidence"])
        entry = {"expected": c["expected"], "ok": r["ok"], "status": r["status"],
                 "compatible": r.get("compatible"), "validation": r.get("validation")}
        if r.get("ok"):
            m = r["mapping"]
            entry["hypothesis"] = r["hypothesis"]
            entry["effective_saved_volumes"] = m["effective_saved_volumes"]
            entry["mapping_residual_ms_max"] = m["mapping_residual_ms_max"]
            entry["support_max_possible"] = max_possible_support_frames(m["effective_saved_volumes"], tr)
            entry["expected_hypothesis"] = c.get("expected_hypothesis")
            passed = (c["expected"] == "PASS" and r["ok"] and r.get("hypothesis") == c.get("expected_hypothesis"))
        else:
            passed = (c["expected"] == "FAIL" and not r["ok"])
        entry["test_passed"] = bool(passed)
        res[name] = entry
    return res


def run_resampling():
    rng = np.random.RandomState(4101)
    fs_raw = 5000.0
    dur = 20.0
    n = int(fs_raw * dur)
    t = np.arange(n) / fs_raw
    names = list(CFG["contract"]["required19"])
    # 10 Hz passband + 150 Hz aliased component (150 Hz -> 50 Hz at 200 Hz)
    x10 = 10.0 * np.sin(2 * math.pi * 10.0 * t + 0.2)
    x150 = 10.0 * np.sin(2 * math.pi * 150.0 * t + 0.5)
    raw = make_raw_uv(np.vstack([x10 + x150] * len(names)), fs_raw, names)
    fs_target = CFG["contract"]["target_fs_hz"]
    out1, a1 = resample_raw_to_target(raw, fs_target)
    out2, _ = resample_raw_to_target(raw, fs_target)
    y = out1.get_data(picks=[names[0]])[0] * 1e6
    t200 = np.arange(len(y)) / fs_target
    # amplitude estimates over central 80% to avoid edge transients
    i0, i1 = int(0.1 * len(y)), int(0.9 * len(y))
    X = np.column_stack([np.sin(2 * math.pi * 10.0 * t200[i0:i1]), np.cos(2 * math.pi * 10.0 * t200[i0:i1]),
                         np.sin(2 * math.pi * 50.0 * t200[i0:i1]), np.cos(2 * math.pi * 50.0 * t200[i0:i1]),
                         np.ones(i1 - i0)])
    coef, *_ = np.linalg.lstsq(X, y[i0:i1], rcond=None)
    amp10 = math.hypot(coef[0], coef[1]); amp50 = math.hypot(coef[2], coef[3])
    passband_err = abs(amp10 - 10.0) / 10.0
    alias_ratio = amp50 / 10.0
    det = bool(np.array_equal(out1.get_data(), out2.get_data()))
    # trigger mapping residual across 661 TRs at 5000 Hz
    trig = 50000 + np.arange(661, dtype=np.int64) * int(round(CFG["contract"]["tr_s"] * fs_raw))
    t_rel = trig / fs_raw
    idx = np.rint(t_rel * fs_target).astype(np.int64)
    residual_ms = float(np.max(np.abs(idx / fs_target - t_rel)) * 1000.0)
    rp = CFG["preprocessing"]["resampling"]
    res = {
        "passband_amplitude_error": float(passband_err),
        "alias_50hz_ratio": float(alias_ratio),
        "bitwise_deterministic": det,
        "trigger_time_mapping_residual_ms_max": residual_ms,
        "n_samples_in_out": [a1["n_in"], a1["n_out"]],
        "pass": bool(passband_err <= rp["synthetic_passband_error_max"] and
                     alias_ratio < rp["synthetic_alias_ratio_max"] and det and
                     residual_ms <= CFG["alignment"]["max_mapping_residual_ms"])
    }
    return res


def run_gradient_fixtures():
    out = {}
    for spec in CFG["synthetic_qualification"]["gradient_fixtures"]:
        fx = generate_gradient_fixture(spec, CFG)
        fs = fx["fs"]; names = fx["eeg_names"]; tr = fx["tr_s"]
        raw = make_raw_uv(fx["eeg_uv"], fs, names)
        raw_corr, meta = gradient_aas_crop(raw, fx["trigger_samples"], tr, CFG, picks=names)
        post_uv = raw_corr.get_data() * 1e6
        start = meta["crop_start_sample_native"]; end = meta["crop_end_sample_native_exclusive"]
        pre_crop = fx["eeg_uv"][:, start:end]
        # trigger indices relative to cropped record, in native samples
        trig_rel_native = np.rint(meta["trigger_times_rel_s"] * fs).astype(np.int64)
        grad_ratio, n_int = gradient_template_metric(pre_crop, post_uv, trig_rel_native, tr, fs, eeg_n=len(names))
        neural_crop = fx["truth"]["neural"][:, start:end]
        neural_ret = neural_retention_slope(post_uv, neural_crop)
        gp = CFG["preprocessing"]["gradient"]
        passed = bool(grad_ratio is not None and grad_ratio <= gp["gradient_template_residual_matched_max"]
                      and neural_ret is not None and neural_ret >= gp["gradient_neural_retention_min"]
                      and neural_ret <= gp["gradient_neural_retention_max"]
                      and meta["mapping_residual_ms_max"] <= CFG["alignment"]["max_mapping_residual_ms"])
        out[spec["id"]] = {
            "split": spec["split"], "fs_hz": fs, "n_vol": fx["n_vol"],
            "gradient_template_residual_ratio": grad_ratio, "interior_trs_checked": n_int,
            "neural_retention_slope": neural_ret,
            "crop_duration_s": (end - start) / fs,
            "max_possible_support_frames": meta["max_possible_support_after_history"],
            "mapping_residual_ms_max": meta["mapping_residual_ms_max"],
            "pass": passed
        }
        del raw, raw_corr, post_uv, pre_crop
    return out


def run_eog():
    fx = make_eog_fixture(3101, CFG)
    raw = make_raw_uv(fx["eeg_uv"], fx["fs"], fx["eeg_names"], eog_uv=fx["eog_uv"])
    raw_eye, info = apply_eog_ssp(raw, fx["eeg_names"], "EOG", CFG)
    pre = fx["eeg_uv"]; post = raw_eye.get_data(picks=fx["eeg_names"]) * 1e6
    p = CFG["preprocessing"]["eog"]
    blink_before = neural_retention_slope(pre, fx["truth"]["blink_eeg"])
    blink_after = neural_retention_slope(post, fx["truth"]["blink_eeg"])
    neural_after = neural_retention_slope(post, fx["truth"]["neural"])
    blink_reduction = 1.0 - max(0.0, blink_after) / blink_before if blink_before else None
    passed = bool(blink_reduction is not None and blink_reduction >= p["synthetic_blink_reduction_min"]
                  and neural_after is not None and neural_after >= p["synthetic_neural_retention_min"])
    return {"projectors_estimated": info["projectors_estimated"],
            "blink_slope_before": blink_before, "blink_slope_after": blink_after,
            "blink_reduction": blink_reduction, "neural_retention_slope": neural_after,
            "pass": passed}


def run_channel_qc():
    cases = make_channel_qc_cases(CFG)
    res = {}
    expected = {
        "good_19": True, "flatline_required_channel": False,
        "nonfinite_required_channel": False, "outlier_rms_channel": False,
        "missing_required_name": False,
    }
    for name, (arr, names) in cases.items():
        qc = channel_qc_uv(arr, names, CFG["contract"]["required19"], CFG)
        qc["expected_required19_all_good"] = expected[name]
        qc["pass"] = bool(qc["required19_all_good"] == expected[name])
        res[name] = qc
    return res


def run_qrs_and_bcg():
    bcg_methods = ["no_correction", "ssp_rank1", "ssp_rank2", "ssp_rank3",
                   "obs_rank1", "obs_rank2", "obs_rank4", "ica_ecg_top1", "ica_ecg_top2"]
    qp = CFG["preprocessing"]["ecg_qrs"]
    bp = CFG["preprocessing"]["bcg_metrics"]
    fixtures = []
    for split, key in [("development", "development_fixtures"), ("heldout", "heldout_fixtures")]:
        for spec in CFG["synthetic_qualification"][key]:
            fixtures.append((split, spec))
    all_fx = {}
    held_summary = {m: {"fixtures": {}, "n_fixtures": 0, "n_pass": 0,
                        "failures": [], "overlap_adverse": [], "worst_matched_ratio": None,
                        "worst_inps": None, "min_neural_narrowband": None,
                        "min_neural_broadband": None, "min_neural_transient": None}
                    for m in bcg_methods}
    dev_summary = {m: {"fixtures": {}, "n_fixtures": 0, "n_pass": 0} for m in bcg_methods}
    for split, spec in fixtures:
        fx = generate_bcg_fixture(spec, CFG)
        fs = fx["fs"]; names = fx["eeg_names"]
        raw = make_raw_uv(fx["eeg_uv"], fs, names, ecg_uv=fx["ecg_uv"], eog_uv=fx["eog_uv"])
        qrs = detect_qrs_refractory(raw, CFG)
        # QRS detection accuracy vs true ECG R peaks (within 50 ms)
        true_peaks = fx["ecg_true_peaks"]
        det_times = qrs["retained_samples"] / fs if qrs["retained_events"] else np.array([])
        matched = 0; errs = []
        for tp in true_peaks:
            if len(det_times):
                d = np.min(np.abs(det_times - tp))
                if d <= 0.050:
                    matched += 1; errs.append(d)
        sens = matched / max(1, len(true_peaks))
        prec = matched / max(1, len(det_times)) if len(det_times) else 0.0
        med_err_ms = float(np.median(errs) * 1000.0) if errs else None
        qrs_pass = bool(sens >= qp["qrs_sensitivity_min"] and prec >= qp["qrs_precision_min"] and
                        med_err_ms is not None and med_err_ms <= qp["qrs_median_abs_time_error_ms_max"] and qrs["ok"])
        if len(qrs["retained_samples"]) > 1:
            rr = np.diff(qrs["retained_samples"]) / fs
            hr_hz_det = 1.0 / float(np.median(rr))
            no_short = bool(np.min(rr) >= qp["refractory_dedup_s"] - 1e-9)
        else:
            hr_hz_det = float(spec["hr_bpm"]) / 60.0; no_short = False
        fx_entry = {
            "split": split, "seed": spec["seed"], "duration_s": fx["duration_s"],
            "n_beats_true": len(true_peaks), "overlap_type": fx["overlap_type"],
            "qrs": {"detected_events": qrs["detected_events"], "retained_events": qrs["retained_events"],
                    "dropped_refractory_events": qrs["dropped_refractory_events"],
                    "retained_pulse_bpm": qrs["retained_pulse_bpm"],
                    "sensitivity": sens, "precision": prec,
                    "median_abs_time_error_ms": med_err_ms,
                    "no_retained_rr_below_refractory": no_short,
                    "qrs_pass": qrs_pass},
            "methods": {}
        }
        qrs_times_det = qrs["retained_samples"] / fs
        for method in bcg_methods:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                raw_clean, minfo = apply_bcg_method(method, raw, names, "ECG", qrs, fs, CFG)
            post_uv = raw_clean.get_data(picks=names) * 1e6
            finite = bool(np.isfinite(post_uv).all())
            metrics = bcg_metrics(fx["eeg_uv"], post_uv, qrs_times_det, fs, hr_hz_det)
            ret = _summary_from_retention(post_uv, fx["truth"], names)
            artifact_ok = bool(metrics["matched_domain_template_residual_ratio"] is not None and
                               metrics["matched_domain_template_residual_ratio"] <= bp["primary_artifact"]["threshold_max"] and
                               metrics["inps_harmonic_power_ratio"] is not None and
                               metrics["inps_harmonic_power_ratio"] >= bp["secondary_artifact"]["threshold_min"])
            nt = bp["neural_preservation"]["thresholds"]
            is_overlap = bool(fx["overlap_type"] == "alpha_overlap")
            max_ret = nt["neural_retention_max"]
            neural_checks = {
                "narrowband": bool(ret["narrowband"] is not None and nt["narrowband_alpha_min"] <= ret["narrowband"] <= max_ret),
                "broadband": bool(ret["broadband"] is not None and nt["broadband_min"] <= ret["broadband"] <= max_ret),
                "transient": bool(ret["transient"] is None or nt["transient_erp_min"] <= ret["transient"] <= max_ret),
                "narrowband_overlap_report_only": is_overlap,
            }
            neural_ok = bool(neural_checks["broadband"] and neural_checks["transient"] and
                             (is_overlap or neural_checks["narrowband"]))
            overlap_adverse = bool(fx["overlap_type"] == "alpha_overlap" and ret["narrowband"] is not None and
                                   ret["narrowband"] < bp["neural_preservation"]["overlap_subspace_reporting"]["adverse_flag_retention_below"])
            method_pass = bool(finite and artifact_ok and neural_ok)
            m_entry = {
                "finite": finite, "artifact_metrics": metrics, "neural_retention": ret,
                "neural_checks": neural_checks, "artifact_ok": artifact_ok,
                "neural_ok": neural_ok, "overlap_adverse_flag": overlap_adverse,
                "method_info": minfo, "heldout_pass": method_pass if split == "heldout" else None,
                "development_pass": method_pass if split == "development" else None,
            }
            fx_entry["methods"][method] = m_entry
            target_summary = held_summary[method] if split == "heldout" else dev_summary[method]
            target_summary["n_fixtures"] += 1
            if split == "heldout":
                if method_pass: held_summary[method]["n_pass"] += 1
                else: held_summary[method]["failures"].append(spec["id"])
                if overlap_adverse: held_summary[method]["overlap_adverse"].append(spec["id"])
                mr = metrics["matched_domain_template_residual_ratio"]
                if mr is not None:
                    w = held_summary[method]["worst_matched_ratio"]
                    held_summary[method]["worst_matched_ratio"] = mr if w is None else max(w, mr)
                ip = metrics["inps_harmonic_power_ratio"]
                if ip is not None:
                    w = held_summary[method]["worst_inps"]
                    held_summary[method]["worst_inps"] = ip if w is None else min(w, ip)
                for key, kk in [("narrowband", "min_neural_narrowband"), ("broadband", "min_neural_broadband"), ("transient", "min_neural_transient")]:
                    val = ret[key]
                    if val is not None:
                        w = held_summary[method][kk]
                        held_summary[method][kk] = val if w is None else min(w, val)
            else:
                if method_pass: dev_summary[method]["n_pass"] += 1
            target_summary["fixtures"][spec["id"]] = {
                "split": split,
                "qrs_pass": qrs_pass,
                "matched_domain_template_residual_ratio": metrics["matched_domain_template_residual_ratio"],
                "full_window_template_residual_ratio": metrics["full_window_template_residual_ratio"],
                "inps_harmonic_power_ratio": metrics["inps_harmonic_power_ratio"],
                "neural_retention": ret,
                "artifact_ok": artifact_ok, "neural_ok": neural_ok,
                "overlap_adverse_flag": overlap_adverse,
                "method_pass": method_pass,
                "explained_var": minfo.get("explained_var"),
                "ica_abs_corr_with_ecg": minfo.get("abs_corr_with_ecg"),
            }
        qrs_summary_for_fixture = fx_entry["qrs"]
        fx_entry["qrs_pass"] = qrs_pass
        all_fx[spec["id"]] = fx_entry
        del fx, raw
    # add heldout method pass summary
    for m in bcg_methods:
        held_summary[m]["passes_all_heldout"] = bool(held_summary[m]["n_fixtures"] > 0 and held_summary[m]["n_pass"] == held_summary[m]["n_fixtures"])
    return {"fixtures": all_fx, "development_method_summary": dev_summary, "heldout_method_summary": held_summary}


def run_support_and_refractory():
    tr = CFG["contract"]["tr_s"]; fs = CFG["contract"]["target_fs_hz"]
    V = 661
    frame = int(round(tr * fs))
    spacing = int(round(tr * 5000.0))
    # aligned saved volumes 0..660; AAS crop starts at original trigger 4, ends at trigger 657
    n_crop_tr = (V - 4) - 4
    n_samples = n_crop_tr * frame
    rel_frame = np.arange(V) - 4
    trig_idx = (rel_frame * frame).astype(np.int64)
    rng = np.random.RandomState(7101)
    names = list(CFG["contract"]["required19"])
    t = np.arange(n_samples) / fs
    # background 5 uV 10 Hz + noise across 19 channels
    base = np.outer(np.ones(len(names)), np.sin(2 * math.pi * 10.0 * t)) * 3.0 + rng.randn(len(names), n_samples) * 0.8
    clean = bad_interval_and_support(base, fs, trig_idx, V, CFG, ch_qc_good=True)
    # inject one contaminated frame interval at frame 300
    contam_frame = 300
    st = int(trig_idx[contam_frame]); en = st + frame
    polluted = base.copy()
    burst = 400.0 * np.sin(2 * math.pi * 8.0 * t[st:en]) * np.exp(-0.5 * ((np.arange(en - st) - frame / 2) / (frame / 6)) ** 2)
    polluted[:, st:en] += burst[None, :]
    contam = bad_interval_and_support(polluted, fs, trig_idx, V, CFG, ch_qc_good=True)
    qcfail = bad_interval_and_support(base, fs, trig_idx, V, CFG, ch_qc_good=False)
    # boundary straddling ECG refractory test
    rng2 = np.random.RandomState(7102)
    nq = int(60 * fs)
    sig = np.zeros(nq)
    for k in range(1, 40):
        c = k * 100
        sig[c - 1] = 5.0; sig[c] = 5.0
    # build minimal raw with ECG channel; use at 200 Hz
    info = mne.create_info(["ECG"], fs, ch_types="ecg", verbose="error")
    rawq = mne.io.RawArray((sig * 1e-3)[None, :], info, verbose="error")
    qraw = detect_qrs_refractory(rawq, CFG)
    rr_saved = np.diff(qraw["retained_samples"]) / fs if len(qraw["retained_samples"]) > 1 else np.array([])
    # direct unit test of predeclared refractory cluster rule (no tuning)
    from p7a2p_preprocessing import dedup_refractory_events
    fake_ecg = np.zeros(2000); fake_ecg[100] = 0.5; fake_ecg[101] = 2.0; fake_ecg[102] = 0.7
    kept_d, dropped_d = dedup_refractory_events(np.array([100, 101, 102]), fake_ecg, fs, CFG["preprocessing"]["ecg_qrs"]["refractory_dedup_s"])
    dedup_rule_ok = bool(list(kept_d) == [101] and sorted(dropped_d) == [100, 102])
    support = {
        "tr_s": tr, "frame_samples_200": frame, "expected_max_possible": expected_first_last_valid(V, tr),
        "formula_max": max_possible_support_frames(V, tr),
        "min_volumes_for_501": minimum_volumes_for_support(501, tr),
        "clean": {k: clean[k] for k in ("valid_frames_total", "longest_contiguous_valid_frames", "longest_span_inclusive", "n_defined_frames")},
        "contaminated": {k: contam[k] for k in ("valid_frames_total", "longest_contiguous_valid_frames", "longest_span_inclusive", "direct_outlier_frames", "hrf_convolved_positive_frames", "contaminated_frames")},
        "channel_qc_fail": {k: qcfail[k] for k in ("valid_frames_total", "longest_contiguous_valid_frames")},
        "refractory_boundary_test": {"detected": qraw["detected_events"], "retained": qraw["retained_events"],
                                     "dropped": qraw["dropped_refractory_events"],
                                     "min_retained_rr_s": float(rr_saved.min()) if len(rr_saved) else None,
                                     "no_retained_rr_below_refractory": bool(len(rr_saved) == 0 or rr_saved.min() >= CFG["preprocessing"]["ecg_qrs"]["refractory_dedup_s"] - 1e-9)},
        "dedup_cluster_rule_test": {"kept": [int(x) for x in kept_d], "dropped": [int(x) for x in dropped_d], "pass": dedup_rule_ok},
    }
    support["clean_pass"] = bool(clean["longest_contiguous_valid_frames"] == 644 and clean["valid_frames_total"] == 644)
    support["contamination_reduces_support"] = bool(contam["longest_contiguous_valid_frames"] < 644 and len(contam["direct_outlier_frames"]) >= 1)
    support["channel_qc_zero_support"] = bool(qcfail["valid_frames_total"] == 0)
    support["pass"] = bool(support["clean_pass"] and support["contamination_reduces_support"] and support["channel_qc_zero_support"] and support["refractory_boundary_test"]["no_retained_rr_below_refractory"] and dedup_rule_ok)
    return support


def main():
    t0 = time.time()
    results = {"schema": "p7a2p-synthetic-qualification-results-v1", "stage": "P7-A2-P",
               "synthetic_only_no_participant_data": True,
               "config_sha256_note": "config bound in verification receipt/source manifest"}
    results["alignment"] = run_alignment()
    results["resampling"] = run_resampling()
    results["gradient"] = run_gradient_fixtures()
    results["eog"] = run_eog()
    results["channel_qc"] = run_channel_qc()
    results["support_and_refractory"] = run_support_and_refractory()
    bcg = run_qrs_and_bcg()
    results["bcg"] = bcg
    # overall synthetic qualification readiness flags (held-out only for gates)
    held_pass_methods = [m for m, v in bcg["heldout_method_summary"].items() if v["passes_all_heldout"]]
    results["summary"] = {
        "alignment_all_tests_pass": all(v["test_passed"] for v in results["alignment"].values()),
        "resampling_pass": results["resampling"]["pass"],
        "gradient_all_fixtures_pass": all(v["pass"] for v in results["gradient"].values()),
        "eog_pass": results["eog"]["pass"],
        "channel_qc_all_cases_pass": all(v["pass"] for v in results["channel_qc"].values()),
        "support_and_refractory_pass": results["support_and_refractory"]["pass"],
        "heldout_methods_passing_all_hard_gates": held_pass_methods,
        "heldout_qrs_all_fixtures_pass": all(v["qrs_pass"] for k, v in bcg["fixtures"].items() if v["split"] == "heldout"),
        "heldout_fixture_ids": [k for k, v in bcg["fixtures"].items() if v["split"] == "heldout"],
        "development_fixture_ids": [k for k, v in bcg["fixtures"].items() if v["split"] == "development"],
        "wall_seconds": None,
    }
    results["summary"]["wall_seconds"] = float(time.time() - t0)
    out = HERE / "P7A2P_SYNTHETIC_QUALIFICATION_RESULTS.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"summary": results["summary"], "out": str(out.name)}, indent=2))


if __name__ == "__main__":
    main()
