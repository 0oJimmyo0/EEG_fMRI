#!/usr/bin/env python3
"""ICME-R9 Task 4: fresh synthetic verification of the prospective fixed-projector
BCG paired-counterfactual estimator (seeds 9101-9104, frozen before execution).

No real participant/pilot data are read. Existing P7-A2-R 1.13.2 modules are
imported read-only. Synthetic projector vectors are stored so P_A/P_M are
explicitly fixed and applied identically to both counterfactual conditions.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import copy, hashlib, json, math, pathlib, sys, time
import numpy as np
import mne
from mne.preprocessing import compute_proj_ecg

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = WT.parent / "runs/icme-r9-internal"
P7R = HERE.parent / "p7/p7a2r"
sys.path.insert(0, str(P7R))

from p7a2r_fixtures import generate_combined_bcg_fixture  # noqa: E402
from p7a2r_preprocessing import (  # noqa: E402
    gradient_aas_crop, make_raw_uv, detect_qrs_refractory, bcg_metrics,
    evaluate_neural_transfer, cropped_episode_residual_metrics,
    expected_first_last_valid,
)
from p7a2r_qualify_lib import (  # noqa: E402
    BANDS_ALL, _qrs_accuracy, evaluate_combined_fixture, evaluate_combined_gates,
)

mne.set_log_level("ERROR")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha_bytes(pathlib.Path(p).read_bytes())


def verify_freeze():
    man = json.loads((HERE / "R9_FIXED_PROJECTOR_FREEZE_MANIFEST.json").read_text())
    bad = []
    for f, expected in man["frozen_files_sha256"].items():
        p = HERE / f
        actual = sha_file(p) if p.exists() else None
        if actual != expected:
            bad.append({"file": f, "expected": expected, "actual": actual})
    if bad:
        raise RuntimeError(f"frozen file hash mismatch: {bad}")
    return man


def fit_projector(raw21, cfg):
    p = cfg["preprocessing"]["bcg"]["ssp_params"]
    out = compute_proj_ecg(
        raw21.copy(), ch_name="ECG", n_eeg=int(cfg["preprocessing"]["bcg"]["n_eeg"]),
        avg_ref=p.get("avg_ref", False), no_proj=p.get("no_proj", True),
        l_freq=p["l_freq"], h_freq=p["h_freq"], ecg_l_freq=p["ecg_l_freq"],
        ecg_h_freq=p["ecg_h_freq"], average=p["average"], filter_length=p["filter_length"],
        reject=p["reject"], n_jobs=p["n_jobs"], copy=True, verbose="error",
    )
    projs = list(out[0]) if isinstance(out, tuple) else list(out)
    vecs = np.vstack([np.asarray(pr["data"]["data"], dtype=np.float64) for pr in projs])
    cols = [list(pr["data"]["col_names"]) for pr in projs]
    if any(c != cols[0] for c in cols):
        raise RuntimeError("projector channel-name mismatch across components")
    if not np.isfinite(vecs).all() or vecs.shape != (int(cfg["preprocessing"]["bcg"]["n_eeg"]), 19):
        raise RuntimeError(f"unexpected projector shape/value: {vecs.shape}")
    return projs, vecs, cols[0]


def apply_fixed_proj(eeg_uv, projs, names, fs):
    """Apply stored projector vectors to EEG-only data via official MNE path."""
    raw = make_raw_uv(np.asarray(eeg_uv, dtype=float), fs, names)
    raw.add_proj(copy.deepcopy(projs))
    raw.apply_proj()
    return raw.get_data(picks=names) * 1e6


def apply_proj_on_raw(raw21, projs, names):
    r = raw21.copy()
    r.add_proj(copy.deepcopy(projs))
    r.apply_proj()
    return r.get_data(picks=names) * 1e6


def projector_meta(projs, vecs, names):
    basis_q, _ = np.linalg.qr(vecs.T)
    return {
        "shape": list(vecs.shape),
        "col_names": names,
        "matrix": vecs.tolist(),
        "matrix_sha256": sha_bytes(np.ascontiguousarray(vecs, dtype="<f8").tobytes()),
        "canonical_json_sha256": sha_bytes(json.dumps({"names": names, "matrix": vecs.tolist()}, sort_keys=True).encode()),
        "finite": bool(np.isfinite(vecs).all()),
        "row_norms": [float(np.linalg.norm(v)) for v in vecs],
        "orthonormal_basis_sha256": sha_bytes(np.ascontiguousarray(basis_q, dtype="<f8").tobytes()),
        "descriptions": [pr["desc"] for pr in projs],
    }


def flatten_numbers(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten_numbers(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(d, (list, tuple)):
        for i, v in enumerate(d):
            out.update(flatten_numbers(v, f"{prefix}[{i}]"))
    elif isinstance(d, (int, float, np.integer, np.floating)) and not isinstance(d, bool):
        if np.isfinite(float(d)):
            out[prefix] = float(d)
    return out


def max_dict_diff(a, b):
    fa, fb = flatten_numbers(a), flatten_numbers(b)
    keys = sorted(set(fa) & set(fb))
    if not keys:
        return {"max_abs_diff": None, "n_compared": 0}
    diffs = [abs(fa[k] - fb[k]) for k in keys]
    worst = max(range(len(diffs)), key=lambda i: diffs[i])
    return {"max_abs_diff": float(diffs[worst]), "worst_key": keys[worst], "n_compared": len(keys)}


def compact_nt(nt):
    out = {"whole": nt["whole"], "spatial_covariance": nt["spatial_covariance"],
           "source_metrics": {}}
    for src, vals in nt.get("source_metrics", {}).items():
        if isinstance(vals, dict):
            keep = {k: v for k, v in vals.items() if not isinstance(v, (list, tuple)) or len(v) <= 12}
            out["source_metrics"][src] = keep
    return out


def main():
    t0 = time.time()
    freeze = verify_freeze()
    cfg = json.loads((HERE / "R9_FIXED_PROJECTOR_FROZEN_CONFIG.json").read_text())
    ref_cfg = json.loads((P7R / "P7A2R_FROZEN_CONFIG_V2.json").read_text())
    fresh = [int(x) for x in cfg["fresh_seeds"]]
    hist = set()
    for v in cfg["historical_seed_sets"].values():
        hist |= {int(x) for x in v}
    for k in ("dev_seeds", "heldout_seeds", "p7a2p_gradient_seeds"):
        hist |= {int(x) for x in ref_cfg["independence"][k]}
    fixture_seeds = [int(f["seed"]) for f in cfg["fixtures"]]
    seed_checks = {
        "fresh_seeds": fresh,
        "fixture_seeds": fixture_seeds,
        "historical_seed_count": len(hist),
        "fresh_vs_historical_overlap": sorted(set(fresh) & hist),
        "fixture_seed_mismatch": bool(sorted(fixture_seeds) != sorted(fresh)),
        "fresh_unique": len(set(fresh)) == len(fresh),
        "disjoint": not (set(fresh) & hist) and sorted(fixture_seeds) == sorted(fresh) and len(set(fresh)) == len(fresh),
    }
    if not seed_checks["disjoint"]:
        raise RuntimeError(f"fresh seed check failed: {seed_checks}")
    cfg_mod = ref_cfg  # frozen P7-A2-R thresholds/settings used descriptively
    required19 = cfg_mod["contract"]["required19"]
    windows = {k: tuple(int(x) for x in v) for k, v in cfg["windows"].items()}
    tr_tol = int(cfg_mod["preprocessing"]["gradient"]["tr_tol"])
    overlap_thr = float(cfg_mod["qualification_criteria"]["overlap_adverse_alpha_power_ratio_below"])

    results = {
        "schema": "icme-r9-fixed-projector-synthetic-results-v1",
        "stage": "ICME-R9",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "Fresh synthetic verification only (seeds 9101-9104); no real-pilot data; frozen P7A2R thresholds descriptive.",
        "mne_version": mne.__version__,
        "freeze_manifest_sha256": sha_file(HERE / "R9_FIXED_PROJECTOR_FREEZE_MANIFEST.json"),
        "frozen_config_sha256": sha_file(HERE / "R9_FIXED_PROJECTOR_FROZEN_CONFIG.json"),
        "seed_checks": seed_checks,
        "windows": {k: list(v) for k, v in windows.items()},
        "fixtures": {},
        "verification": {},
        "runtime_wall_seconds": None,
    }
    checks_all = []

    for spec in cfg["fixtures"]:
        fid = spec["id"]
        fx = generate_combined_bcg_fixture(spec, required19)
        fs = float(fx["fs_hz"]); names = list(fx["eeg_names"]); trig = fx["triggers"]
        fixture_out = {"spec": spec, "overlap_type": fx["overlap_type"], "alpha_overlap_rho": fx["alpha_overlap_rho"],
                       "windows": {}}
        for wname, window in windows.items():
            before, after = window
            t_fx = time.time()
            def crop_condition(eeg_full):
                full = np.vstack([np.asarray(eeg_full, dtype=float),
                                  np.asarray(fx["ecg"], dtype=float)[None, :],
                                  np.asarray(fx["eog"], dtype=float)[None, :]])
                crop, meta = gradient_aas_crop(full, fs, trig, fx["tr_s"], window, tr_tol)
                raw21 = make_raw_uv(crop[:len(names)], fs, names, ecg_uv=crop[len(names)], eog_uv=crop[len(names) + 1])
                return crop, meta, raw21

            crop_a, meta_a, raw_a = crop_condition(fx["eeg_artifact"])
            crop_m, meta_m, raw_m = crop_condition(fx["eeg_mixture"])
            crops_identical = (meta_a["crop_start_sample"] == meta_m["crop_start_sample"]
                               and meta_a["crop_end_sample_exclusive"] == meta_m["crop_end_sample_exclusive"])
            if not crops_identical:
                raise RuntimeError("mismatched fixed-projector crop")
            st = int(meta_a["crop_start_sample"]); en = int(meta_a["crop_end_sample_exclusive"])
            dur_s = (en - st) / fs
            eeg_a = crop_a[:len(names)]; eeg_m = crop_m[:len(names)]

            # Fit and store both projectors once.
            projs_M, vecs_M, cols_M = fit_projector(raw_m, cfg_mod)
            projs_A, vecs_A, cols_A = fit_projector(raw_a, cfg_mod)
            if cols_M != names or cols_A != names:
                raise RuntimeError("projector channel names do not match fixture names")
            pm = projector_meta(projs_M, vecs_M, names)
            pa = projector_meta(projs_A, vecs_A, names)
            # Subspace difference summary.
            Qm, _ = np.linalg.qr(vecs_M.T); Qa, _ = np.linalg.qr(vecs_A.T)
            sv = np.linalg.svd(Qm.T @ Qa, compute_uv=False)
            sv = np.clip(sv, -1.0, 1.0)
            proj_diff = {
                "frobenius_matrix_diff": float(np.linalg.norm(vecs_M - vecs_A)),
                "principal_angles_deg_min_max": [float(np.degrees(np.arccos(sv.max()))),
                                                 float(np.degrees(np.arccos(sv.min())))],
                "max_abs_matrix_diff": float(np.max(np.abs(vecs_M - vecs_A))),
                "projectors_identical_within_1e-12": bool(np.max(np.abs(vecs_M - vecs_A)) <= 1e-12),
            }

            # Apply fixed projectors identically to both conditions (EEG channels).
            post_M_m = apply_fixed_proj(eeg_m, projs_M, names, fs)
            post_M_a = apply_fixed_proj(eeg_a, projs_M, names, fs)
            post_A_m = apply_fixed_proj(eeg_m, projs_A, names, fs)
            post_A_a = apply_fixed_proj(eeg_a, projs_A, names, fs)
            # Verify helper path equals direct raw21 MNE application.
            raw_path_diff = {
                "P_M_artifact": float(np.max(np.abs(post_M_a - apply_proj_on_raw(raw_a, projs_M, names)))),
                "P_M_mixture": float(np.max(np.abs(post_M_m - apply_proj_on_raw(raw_m, projs_M, names)))),
                "P_A_artifact": float(np.max(np.abs(post_A_a - apply_proj_on_raw(raw_a, projs_A, names)))),
                "P_A_mixture": float(np.max(np.abs(post_A_m - apply_proj_on_raw(raw_m, projs_A, names)))),
            }
            paired_M = post_M_m - post_M_a
            paired_A = post_A_m - post_A_a
            paired_old = post_M_m - post_A_a  # mixture fitted P_M minus artifact fitted P_A
            neural_crop = eeg_m - eeg_a
            fixed_M_neural = apply_fixed_proj(neural_crop, projs_M, names, fs)
            fixed_A_neural = apply_fixed_proj(neural_crop, projs_A, names, fs)
            eq_M = {"max_abs_diff_uV": float(np.max(np.abs(paired_M - fixed_M_neural))),
                    "rms_diff_uV": float(np.sqrt(np.mean((paired_M - fixed_M_neural) ** 2)))}
            eq_A = {"max_abs_diff_uV": float(np.max(np.abs(paired_A - fixed_A_neural))),
                    "rms_diff_uV": float(np.sqrt(np.mean((paired_A - fixed_A_neural) ** 2)))}
            adaptation = post_M_a - post_A_a
            old_decomp = paired_M + adaptation
            old_decomp_resid = paired_old - old_decomp
            neural_rms = float(np.sqrt(np.mean(fixed_M_neural ** 2)))
            adaptation_rms = float(np.sqrt(np.mean(adaptation ** 2)))
            adapt_summary = {
                "adaptation_rms_uV": adaptation_rms,
                "fixed_M_neural_rms_uV": neural_rms,
                "adaptation_to_neural_rms_ratio": adaptation_rms / max(1e-12, neural_rms),
                "adaptation_max_abs_uV": float(np.max(np.abs(adaptation))),
                "old_minus_fixed_M_rms_uV": float(np.sqrt(np.mean((paired_old - paired_M) ** 2))),
                "old_minus_fixed_M_max_abs_uV": float(np.max(np.abs(paired_old - paired_M))),
                "old_decomposition_max_abs_resid_uV": float(np.max(np.abs(old_decomp_resid))),
            }

            # Ground truth isolated neural evaluation.
            truth = fx["neural"][:, st:en]
            alpha_f = float(fx["spec"]["alpha_f_hz"])
            nt_M = evaluate_neural_transfer(paired_M, truth, fs, alpha_f, fx["source_maps"], BANDS_ALL)
            nt_A = evaluate_neural_transfer(paired_A, truth, fs, alpha_f, fx["source_maps"], BANDS_ALL)
            nt_old_direct = evaluate_neural_transfer(paired_old, truth, fs, alpha_f, fx["source_maps"], BANDS_ALL)
            # isolated fixed neural transfer evaluated directly on projected neural-only data
            nt_M_neural = evaluate_neural_transfer(fixed_M_neural, truth, fs, alpha_f, fx["source_maps"], BANDS_ALL)
            nt_A_neural = evaluate_neural_transfer(fixed_A_neural, truth, fs, alpha_f, fx["source_maps"], BANDS_ALL)
            fixed_neural_metric_diff_M = max_dict_diff(nt_M, nt_M_neural)
            fixed_neural_metric_diff_A = max_dict_diff(nt_A, nt_A_neural)

            # Official old P7-A2-R evaluator path (recomputed freshly for reference).
            old_eval = evaluate_combined_fixture(fx, window, cfg_mod)
            old_nt = old_eval["neural_transfer_through_full_pipeline"]
            old_path_diff = max_dict_diff(old_nt, nt_old_direct)

            # Gradient / support / QRS metrics (identical machinery to P7-A2-R).
            grad_crop, grad_meta = gradient_aas_crop(fx["gradient"], fs, trig, fx["tr_s"], window, tr_tol)
            raw_grad_crop = fx["gradient"][:, grad_meta["crop_start_sample"]:grad_meta["crop_end_sample_exclusive"]]
            grad_resid = cropped_episode_residual_metrics(raw_grad_crop, grad_crop, meta_a["spacing_samples"])
            qrs = detect_qrs_refractory(raw_a, cfg_mod)
            qrs_info = _qrs_accuracy(qrs, fx["ecg_true_peaks"], st / fs, dur_s, fs, cfg_mod)
            hr_hz = qrs_info["hr_hz_used"] if qrs_info["hr_hz_used"] else float(fx["spec"].get("hr_bpm", 72.0)) / 60.0
            qrs_times = qrs["retained_samples"] / fs
            support = expected_first_last_valid(
                int(cfg_mod["contract"]["expected_saved_volumes"]), cfg_mod["contract"]["tr_s"],
                cfg_mod["contract"]["target_fs_hz"], before, after,
            )
            bcg_M_on_art = bcg_metrics(eeg_a, post_M_a, qrs_times, fs, hr_hz)
            bcg_A_on_art = bcg_metrics(eeg_a, post_A_a, qrs_times, fs, hr_hz)
            bcg_M_on_mix = bcg_metrics(eeg_m, post_M_m, qrs_times, fs, hr_hz)

            gradient_block = {
                "template_residual_ratio": grad_resid["template_residual_ratio"],
                "temporal_residual_rms_ratio": grad_resid["temporal_residual_rms_ratio"],
                "mapping_residual_ms_max": grad_meta["mapping_residual_ms_max"],
                "meta_dynamic_window": grad_meta["window"],
            }

            def build_fixed_result(source, bcg_used, nt):
                res = {
                    "fixture_id": fid, "gate_mode": spec.get("gate_mode", "combined"),
                    "window": list(window), "fs_hz": fs, "tr_s": fx["tr_s"],
                    "n_volumes": fx["n_volumes"], "alpha_overlap_rho": fx["alpha_overlap_rho"],
                    "overlap_type": fx["overlap_type"], "projector_source": source,
                    "gradient": gradient_block, "qrs": qrs_info,
                    "bcg_artifact_metrics": bcg_used,
                    "neural_transfer_through_full_pipeline": nt,
                    "finite": bool(np.isfinite(post_M_m).all() and np.isfinite(post_M_a).all()
                                   and np.isfinite(post_A_m).all() and np.isfinite(post_A_a).all()),
                    "support_at_expected_charite": support,
                }
                res["gates"] = evaluate_combined_gates(res, spec.get("gate_mode", "combined"), cfg_mod)
                res["failed_gates"] = [k for k, v in res["gates"].items() if not v["passed"]]
                res["pass"] = bool(all(v["passed"] for v in res["gates"].values())) if res["gates"] else None
                if fx["overlap_type"] == "alpha_overlap":
                    a = nt["source_metrics"].get("alpha", {})
                    ret = a.get("narrowband_power_ratio")
                    res["overlap_adverse_flag"] = bool(ret is not None and ret < overlap_thr)
                else:
                    res["overlap_adverse_flag"] = False
                return res

            fixed_M_res = build_fixed_result("mixture", bcg_M_on_art, nt_M)
            fixed_A_res = build_fixed_result("artifact_only", bcg_A_on_art, nt_A)
            # Compact old result (gates/thresholds descriptive) + official path comparison.
            old_compact = {
                "gate_mode": spec.get("gate_mode"),
                "gates": old_eval.get("gates", {}),
                "failed_gates": [k for k, v in old_eval.get("gates", {}).items() if not v["passed"]],
                "pass": old_eval.get("pass"),
                "overlap_adverse_flag": old_eval.get("overlap_adverse_flag"),
                "bcg_artifact_metrics": old_eval.get("bcg_artifact_metrics"),
                "neural_transfer": compact_nt(old_nt),
            }
            fixed_M_compact = {"gates": fixed_M_res["gates"], "failed_gates": fixed_M_res["failed_gates"],
                               "pass": fixed_M_res["pass"], "overlap_adverse_flag": fixed_M_res["overlap_adverse_flag"],
                               "bcg_artifact_metrics": bcg_M_on_art, "neural_transfer": compact_nt(nt_M)}
            fixed_A_compact = {"gates": fixed_A_res["gates"], "failed_gates": fixed_A_res["failed_gates"],
                               "pass": fixed_A_res["pass"], "overlap_adverse_flag": fixed_A_res["overlap_adverse_flag"],
                               "bcg_artifact_metrics": bcg_A_on_art, "neural_transfer": compact_nt(nt_A)}
            # Deltas old vs corrected-M (key metrics).
            def key_metrics(nt):
                a = nt["source_metrics"].get("alpha", {})
                return {
                    "whole_retention_slope": nt["whole"].get("retention_slope"),
                    "whole_correlation": nt["whole"].get("correlation"),
                    "alpha_narrowband_power_ratio": a.get("narrowband_power_ratio"),
                    "alpha_retention_slope": a.get("retention_slope"),
                    "spatial_cov_rel_fro_err": nt.get("spatial_covariance", {}).get("covariance_relative_frobenius_error"),
                }
            km_old = key_metrics(old_nt); km_M = key_metrics(nt_M); km_A = key_metrics(nt_A)
            delta_old_vs_fixedM = {k: (None if (km_old[k] is None or km_M[k] is None) else float(km_old[k] - km_M[k])) for k in km_old}
            delta_old_vs_fixedA = {k: (None if (km_old[k] is None or km_A[k] is None) else float(km_old[k] - km_A[k])) for k in km_old}

            win_checks = {
                "crops_identical": bool(crops_identical),
                "projectors_finite_and_shaped": bool(pm["finite"] and pa["finite"]
                                                     and pm["shape"] == [2, 19] and pa["shape"] == [2, 19]),
                "fixed_M_paired_equals_isolated_neural": bool(eq_M["max_abs_diff_uV"] <= 1e-6),
                "fixed_A_paired_equals_isolated_neural": bool(eq_A["max_abs_diff_uV"] <= 1e-6),
                "old_decomposition_identity": bool(adapt_summary["old_decomposition_max_abs_resid_uV"] <= 1e-6),
                "raw21_vs_eeg19_application_path": bool(max(raw_path_diff.values()) <= 1e-6),
                "fixed_metric_equals_isolated_neural_M": bool(fixed_neural_metric_diff_M["max_abs_diff"] is not None
                                                               and fixed_neural_metric_diff_M["max_abs_diff"] <= 1e-6),
                "fixed_metric_equals_isolated_neural_A": bool(fixed_neural_metric_diff_A["max_abs_diff"] is not None
                                                               and fixed_neural_metric_diff_A["max_abs_diff"] <= 1e-6),
                "old_direct_path_matches_official_evaluator": bool(old_path_diff["max_abs_diff"] is not None
                                                                    and old_path_diff["max_abs_diff"] <= 1e-6),
                "all_finite": bool(fixed_M_res["finite"] and fixed_A_res["finite"]),
            }
            win_all = all(win_checks.values())
            checks_all.append(win_all)
            fixture_out["windows"][wname] = {
                "window": list(window), "crop_start_sample": st, "crop_end_sample_exclusive": en,
                "crop_duration_s": dur_s, "checks": win_checks, "all_checks_pass": bool(win_all),
                "projectors": {"P_M_mixture_fitted": pm, "P_A_artifact_fitted": pa,
                               "projector_difference": proj_diff},
                "equivalence": {
                    "fixed_M_paired_vs_isolated_neural": eq_M,
                    "fixed_A_paired_vs_isolated_neural": eq_A,
                    "fixed_M_neural_transfer_metric_diff_vs_isolated": fixed_neural_metric_diff_M,
                    "fixed_A_neural_transfer_metric_diff_vs_isolated": fixed_neural_metric_diff_A,
                    "raw21_vs_eeg19_application_path_max_abs_diff_uV": raw_path_diff,
                    "old_direct_path_vs_official_evaluator_diff": old_path_diff,
                },
                "old_pipeline_adaptation": adapt_summary,
                "old_pipeline_reference": old_compact,
                "fixed_projector_mixture_fitted": fixed_M_res,
                "fixed_projector_artifact_fitted": fixed_A_res,
                "fixed_projector_mixture_fitted_compact": fixed_M_compact,
                "fixed_projector_artifact_fitted_compact": fixed_A_compact,
                "bcg_metrics_descriptive": {
                    "P_M_applied_to_artifact_only": bcg_M_on_art,
                    "P_A_applied_to_artifact_only": bcg_A_on_art,
                    "P_M_applied_to_mixture": bcg_M_on_mix,
                },
                "key_neural_metrics": {"old": km_old, "fixed_P_M": km_M, "fixed_P_A": km_A,
                                       "delta_old_minus_fixed_P_M": delta_old_vs_fixedM,
                                       "delta_old_minus_fixed_P_A": delta_old_vs_fixedA},
                "descriptive_old_vs_fixed_gate_differences": {
                    "old_failed_gates": old_compact["failed_gates"],
                    "fixed_P_M_failed_gates": fixed_M_res["failed_gates"],
                    "fixed_P_A_failed_gates": fixed_A_res["failed_gates"],
                },
                "wall_seconds": time.time() - t_fx,
            }
            print("WINDOW_DONE", fid, wname, "checks_pass", win_all,
                  "eqM", f"{eq_M['max_abs_diff_uV']:.2e}", "eqA", f"{eq_A['max_abs_diff_uV']:.2e}",
                  "adapt_ratio", round(adapt_summary["adaptation_to_neural_rms_ratio"], 4), flush=True)
        results["fixtures"][fid] = fixture_out

    eq_M_vals = [results["fixtures"][f["id"]]["windows"][w]["equivalence"]["fixed_M_paired_vs_isolated_neural"]["max_abs_diff_uV"]
                 for f in cfg["fixtures"] for w in windows]
    eq_A_vals = [results["fixtures"][f["id"]]["windows"][w]["equivalence"]["fixed_A_paired_vs_isolated_neural"]["max_abs_diff_uV"]
                 for f in cfg["fixtures"] for w in windows]
    adapt_ratios = [results["fixtures"][f["id"]]["windows"][w]["old_pipeline_adaptation"]["adaptation_to_neural_rms_ratio"]
                    for f in cfg["fixtures"] for w in windows]
    results["verification"] = {
        "n_fixture_windows": len(checks_all),
        "all_structural_identity_checks_pass": bool(all(checks_all)),
        "seed_disjoint": bool(seed_checks["disjoint"]),
        "max_equivalence_residual_fixed_P_M_uV": float(max(eq_M_vals)),
        "max_equivalence_residual_fixed_P_A_uV": float(max(eq_A_vals)),
        "min_adaptation_to_neural_rms_ratio_observed": float(min(adapt_ratios)),
        "max_adaptation_to_neural_rms_ratio_observed": float(max(adapt_ratios)),
        "gates_are_descriptive_only": True,
        "real_pilot_application_performed": False,
    }
    results["runtime_wall_seconds"] = time.time() - t0
    # Public-safe copy in repo and private receipt copy.
    (HERE / "R9_FIXED_PROJECTOR_RESULTS.json").write_text(json.dumps(results, indent=1, sort_keys=False) + "\n")
    rec = PRIV / "receipts/R9_FIXED_PROJECTOR_RESULTS.json"
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps(results, indent=1, sort_keys=False) + "\n")
    print(json.dumps({"overall_checks_pass": results["verification"]["all_structural_identity_checks_pass"],
                      "n_fixture_windows": len(checks_all),
                      "max_eq_M_uV": results["verification"]["max_equivalence_residual_fixed_P_M_uV"],
                      "max_eq_A_uV": results["verification"]["max_equivalence_residual_fixed_P_A_uV"],
                      "adaptation_ratio_range": [min(adapt_ratios), max(adapt_ratios)],
                      "wall_seconds": results["runtime_wall_seconds"]}, indent=1))
    if not results["verification"]["all_structural_identity_checks_pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
