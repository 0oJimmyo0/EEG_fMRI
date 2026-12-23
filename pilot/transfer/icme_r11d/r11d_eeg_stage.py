#!/usr/bin/env python3
"""ICME-R11D EEG stage for one frozen alias: author derivative verification +
independent raw MNE verification rail + support/contamination. No fitting."""
from __future__ import annotations
import argparse, gzip, io, json, os, pathlib, struct, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import numpy as np
from r11d_common import HERE, PRIV, STD19, STD_IDX, check_freeze, sha256_file, utc
from r11d_eeg_lib import (parse_vhdr, parse_vmrk, load_derivative_dat, derivative_marker_mapping,
                          derivative_block_schedule, select_near, author_pulse_marker_stats,
                          author_derivative_gradient_ratio, lowpass_power_ratio,
                          support_qc_from_eeg15, raw_verification_rail, cross_bcg_metrics)


def nifti_shape(path):
    with gzip.open(path, "rb") as f:
        hdr = f.read(352)
    dim = struct.unpack("<8h", hdr[40:56])
    return [int(x) for x in dim[1:1 + dim[0]]]


def find_one(pdir, pattern):
    hits = sorted(pdir.rglob(pattern))
    if len(hits) != 1:
        raise RuntimeError(f"expected one {pattern} under {pdir}, got {len(hits)}: {[str(x) for x in hits[:5]]}")
    return hits[0]


def parse_root_events(p):
    rows = []
    for r in pathlib.Path(p).read_text().splitlines()[1:]:
        if not r.strip():
            continue
        parts = r.split("\t")
        rows.append({"onset": float(parts[0]), "duration": float(parts[1]), "trial_type": parts[2]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True)
    args = ap.parse_args(); alias = args.alias; t0 = time.time()
    cfg, man = check_freeze()
    order = json.loads((PRIV / "outputs/r11d_order_private.json").read_text())
    if alias not in order["participant_by_alias"]:
        raise SystemExit("unknown alias")
    sub = order["participant_by_alias"][alias]
    scope = "pilot" if alias in order["pilot_aliases"] else "eval"
    pdir = PRIV / "payload" / scope / alias
    if not pdir.exists():
        raise RuntimeError(f"payload dir missing for alias {alias}")
    raw_v = find_one(pdir, "*_task-MIpre_eeg.vhdr")
    raw_m = find_one(pdir, "*_task-MIpre_eeg.vmrk")
    raw_e = find_one(pdir, "*_task-MIpre_eeg.eeg")
    der_v = find_one(pdir, "*_task-MIpre_eeg_pp.vhdr")
    der_m = find_one(pdir, "*_task-MIpre_eeg_pp.vmrk")
    der_d = find_one(pdir, "*_task-MIpre_eeg_pp.dat")
    bold_j = find_one(pdir, "*_task-MIpre_bold.json")
    bold_n = find_one(pdir, "*_task-MIpre_bold.nii.gz")
    t1_j = find_one(pdir, "*_T1w.json")
    t1_n = find_one(pdir, "*_T1w.nii.gz")
    root = PRIV / "payload/root"
    evp = next(root.glob("task-MIpre_events.tsv"))
    events = parse_root_events(evp)
    bj = json.loads(bold_j.read_text())
    hv = parse_vhdr(raw_v); hd = parse_vhdr(der_v)
    rm = parse_vmrk(raw_m); dm = parse_vmrk(der_m)
    npts = int(hd["npoints"] or 0)
    # ---- header/source checks ----
    header_checks = {
        "raw_64ch": bool(hv["nch"] == 64 and hv["labels"] and len(hv["labels"]) == 64),
        "raw_5000hz": bool(hv["sampint_us"] and abs(1e6 / hv["sampint_us"] - 5000.0) < 1e-9),
        "raw_INT16": bool(hv["binaryformat"] == "INT_16"),
        "raw_labels_match_expected_order": bool(hv["labels"] == hd["labels"]),
        "raw_std19_indices_exact": bool(all(x in hv["labels"] for x in STD19) and [hv["labels"].index(x) for x in STD19] == STD_IDX),
        "raw_ecg_index_31": bool("ECG" in hv["labels"] and hv["labels"].index("ECG") == 31),
        "raw_file_size_matches_samples": bool(raw_e.stat().st_size % (64 * 2) == 0),
        "deriv_64ch": bool(hd["nch"] == 64),
        "deriv_200hz": bool(hd["sampint_us"] and abs(1e6 / hd["sampint_us"] - 200.0) < 1e-9),
        "deriv_float32_multiplexed": bool(hd["binaryformat"] == "IEEE_FLOAT_32" and hd["orientation"] == "MULTIPLEXED"),
        "deriv_64000_samples_320s": bool(npts == 64000),
        "deriv_std19_indices_exact": bool(all(x in hd["labels"] for x in STD19) and [hd["labels"].index(x) for x in STD19] == STD_IDX),
        "deriv_ecg_index_31": bool("ECG" in hd["labels"] and hd["labels"].index("ECG") == 31),
        "deriv_float32_file_size": bool(der_d.stat().st_size == npts * 64 * 4),
        "README_official_preprocessing_history": bool(any("MR Correction/BCG Correction/Cut start end" in h for h in hd.get("history", []))),
    }
    # ---- timing / markers / BOLD mapping ----
    m = derivative_marker_mapping(rm, dm, npts)
    rS99 = [p for t, d, p in rm if d == "S 99"]
    rS2 = [p for t, d, p in rm if d == "S  2"]
    raw_block_schedule = {"ok": False}
    if rS2:
        proto0 = rS2[0] - 100000
        raw_block_schedule = {
            "ok": bool(all(len(select_near(rS99, proto0 + b * 200000, 250)) == 1 for b in range(8)) and
                       all(len(select_near(rS2, proto0 + (20 + 40 * b) * 5000, 250)) == 1 for b in range(8))),
            "protocol_start_est_sample": proto0,
            "n_raw_S99": len(rS99), "n_raw_S2": len(rS2),
            "n_spurious_S99": len([p for p in rS99 if not any(abs(p - (proto0 + b * 200000)) <= 250 for b in range(8))]),
        }
    dblock = derivative_block_schedule(dm)
    dR = [p for t, d, p in dm if d == "R128"]
    rR = [p for t, d, p in rm if d == "R128"]
    r128_checks = {
        "deriv_n_R128_320": bool(len(dR) == 320),
        "deriv_R128_spacing_200": bool(len(dR) > 1 and set(b - a for a, b in zip(dR, dR[1:])) == {200}),
        "deriv_R128_inside_crop": bool(len(dR) and 1 <= dR[0] <= npts and 1 <= dR[-1] <= npts),
        "raw_R128_spacing_5000": bool(len(rR) > 1 and set(b - a for a, b in zip(rR, rR[1:])) == {5000}),
        "derivative_marker_mapping_exact": bool(m.get("ok")),
    }
    expected_events = []
    for b in range(8):
        expected_events.append((2.0 + 40.0 * b, 20.0, "Rest"))
        expected_events.append((22.0 + 40.0 * b, 20.0, "Task-MI"))
    events_ok = [(round(e["onset"], 3), round(e["duration"], 3), e["trial_type"]) for e in events] == expected_events
    bold_shape = nifti_shape(bold_n)
    BOLD = cfg["bold_spatial_pipeline"]["input_and_trim"]
    n_analyzed = int(cfg["contamination_and_support"]["n_frames"] if "n_frames" in cfg["contamination_and_support"] else 320)
    bold_checks = {
        "bold_TR_1s": bool(abs(float(bj.get("RepetitionTime", -1)) - 1.0) < 1e-9),
        "bold_shape_106_106_16_332": bool(bold_shape == [106, 106, 16, 332]),
        "bold_slice_timing_len16": bool(len(bj.get("SliceTiming", [])) == 16),
        "bold_events_exact_16_20s": bool(events_ok),
        "analyzed_volumes_320": bool(320 == n_analyzed),
        "derivative_duration_equals_analyzed_bold_duration": bool(abs(npts / 200.0 - n_analyzed * 1.0) < 1e-9),
    }
    timing_checks = dict(raw_block_schedule=raw_block_schedule, derivative_block_schedule=dblock,
                         r128=r128_checks, bold=bold_checks)
    timing_gate = bool(raw_block_schedule.get("ok") and dblock.get("ok") and all(r128_checks.values()) and all(bold_checks.values()))
    # ---- load derivative and derivative-side gates ----
    data64 = load_derivative_dat(der_d, hd)
    finite_ok = bool(np.isfinite(data64).all())
    author19 = data64[STD_IDX, :].astype(np.float64)
    lowpass = lowpass_power_ratio(author19)
    pulse = author_pulse_marker_stats(dm)
    grad = author_derivative_gradient_ratio(author19, dm, cfg)
    grad_metric = {k: v for k, v in grad["r128_aligned"].items()}
    grad_grid = {k: v for k, v in grad["protocol_grid_descriptive"].items()}
    eeg15_author = grad.pop("eeg15_uv")
    support, sup_detail = support_qc_from_eeg15(eeg15_author, cfg, n_frames=320)
    # ---- raw verification rail ----
    raw_rail = raw_verification_rail(raw_e, hv, rm, cfg)
    if "pre_bcg_std19_uv" in raw_rail:
        # map raw rail QRS times to author derivative time base
        shift_s = (float(raw_rail["raw_crop_start_sample"]) - float(m["raw_crop_origin_sample0_mid"])) / 5000.0
        raw_q = np.asarray(raw_rail["qrs_times_s_raw_rail"], dtype=np.float64)
        der_q = raw_q + shift_s
        good = ((raw_q - 0.2 >= 0.0) & (raw_q + 0.4 <= raw_rail["pre_bcg_std19_uv"].shape[1] / 200.0) &
                (der_q - 0.2 >= 0.0) & (der_q + 0.4 <= author19.shape[1] / 200.0))
        raw_q_g = raw_q[good]; der_q_g = der_q[good]
        cross = cross_bcg_metrics(raw_rail["pre_bcg_std19_uv"], author19, raw_q_g, der_q_g, cfg)
        cross["n_paired_qrs_epochs"] = int(good.sum())
        cross["raw_rail_to_author_time_shift_s"] = float(shift_s)
        cross["crop_origin_uncertainty_ms"] = float(m.get("origin_time_uncertainty_ms", 5.0))
        raw_rail.pop("pre_bcg_std19_uv", None)
        raw_rail.pop("clean_std19_uv", None)
        raw_rail.pop("qrs_times_s_raw_rail", None)
    else:
        cross = {"matched_domain_pass": False, "inps_pass": False, "matched_domain_template_residual_ratio": None,
                 "inps_harmonic_power_ratio": None, "error": "raw rail failed before BCG metrics"}
    gates = {
        "source_header_format": bool(all(header_checks.values())),
        "timing_markers_bold_mapping": bool(timing_gate),
        "derivative_finite": bool(finite_ok),
        "lowpass_50hz": bool(lowpass["gate_pass"]),
        "author_pulse_markers": bool(pulse["gate_pass"]),
        "derivative_gradient_residual": bool(grad_metric["gate_pass"]),
        "bcg_cross_suppression": bool(cross.get("matched_domain_pass") and cross.get("inps_pass")),
        "channel_neural_qc_author": bool(sup_detail is not None and "channel_qc_author" in locals()) if False else False,
    }
    # channel/neural QC author computed separately to keep details
    from r11d_eeg_lib import channel_qc
    qc_author = channel_qc(author19, 200.0, cfg)
    qc_author.pop("eeg15_uv", None)
    gates["channel_neural_qc_author"] = bool(qc_author["required19_good"] and qc_author["neural_gate_pass"])
    gates["support_B360_N3"] = bool(support["B360"]["N3_120"])
    gates["raw_rail_all"] = bool(raw_rail.get("ok"))
    eeg_all = bool(all(gates.values()))
    status = "PASS_EEG_STAGE" if eeg_all else "FAIL_EEG_GATES"
    # private metrics/cache
    outdir = PRIV / "outputs/eeg" / alias
    outdir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "schema": "icme-r11d-eeg-stage-private-v1", "alias": alias, "created_utc": utc(),
        "header_checks": header_checks, "timing_checks": timing_checks,
        "lowpass": lowpass, "author_pulse_markers": pulse,
        "derivative_gradient": {"r128_aligned": grad_metric, "protocol_grid_descriptive": grad_grid},
        "cross_bcg": cross, "channel_qc_author": qc_author,
        "support": support, "support_detail": {k: v for k, v in sup_detail.items() if not k.endswith("_mask") and k != "frame_amp"},
        "raw_rail": raw_rail, "gates": gates, "all_gates_pass": eeg_all,
        "wall_seconds": time.time() - t0,
    }
    (outdir / "eeg_stage_metrics_private.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    np.savez_compressed(str(outdir / "eeg_processed_private.npz"),
                        author_eeg200_19ch_uv=author19.astype(np.float32),
                        author_eeg15_19ch_uv=eeg15_author.astype(np.float32),
                        triggers_protocol_samples=np.arange(0, 64000, 200, dtype=np.int64),
                        valid=sup_detail["valid_mask"], direct=sup_detail["direct_mask"],
                        contaminated=sup_detail["contaminated_mask"], frame_amp=sup_detail["frame_amp"].astype(np.float32))
    # public alias result
    pubdir = HERE / "results"; pubdir.mkdir(exist_ok=True)
    pub = {
        "alias": alias, "scope": scope, "dataset": "OpenNeuro ds002338 XP2 MIpre",
        "status": status, "all_gates_pass": eeg_all,
        "n_derivative_samples": int(npts), "duration_s": float(npts / 200.0),
        "header_checks": header_checks, "timing_gate": timing_gate,
        "r128_count": int(len(dR)), "r128_spacing_200": bool(r128_checks["deriv_R128_spacing_200"]),
        "lowpass": {k: lowpass[k] for k in ["stop_over_signal_ratio", "gate_pass"]},
        "author_pulse_markers": {k: pulse[k] for k in ["n_pulse_markers", "median_hr_bpm", "min_rr_s", "gate_pass"]},
        "derivative_gradient": {"r128_aligned_ratio": grad_metric.get("ratio"), "gate_pass": grad_metric.get("gate_pass"),
                                "n_epochs": grad_metric.get("n_epochs")},
        "bcg_cross": {k: cross.get(k) for k in ["matched_domain_template_residual_ratio", "inps_harmonic_power_ratio",
                                                 "matched_domain_pass", "inps_pass", "overlap_alpha_adverse_report_only",
                                                 "n_paired_qrs_epochs"]},
        "channel_qc_author": {k: qc_author[k] for k in ["required19_good", "n_bad_channels", "median_unfiltered_std_uv", "neural_gate_pass"]},
        "support": {k: support[k] for k in ["n_frames_total", "valid_frames_total", "longest_contiguous_valid_frames",
                                            "longest_contiguous_valid_seconds", "B360", "B720", "B1440",
                                            "primary_B360_N3_gate_pass", "duration_matched_to_R11B_B360_N3_240_frames_240s",
                                            "duration_matched_to_R11B_B360_720_frames_720s", "invalid_frames_by_reason"]},
        "support_detail": {k: sup_detail[k] for k in ["frame_rms_threshold_uv", "frame_rms_min_median_max_uv",
                                                      "direct_outlier_frames_count", "contaminated_frames_count"]},
        "raw_rail": {
            "status": raw_rail.get("status"), "ok": bool(raw_rail.get("ok")),
            "aas_trigger_mapping_ok": raw_rail.get("aas", {}).get("trigger_mapping_ok"),
            "gradient_ratio": raw_rail.get("gradient", {}).get("ratio"),
            "qrs_retained": raw_rail.get("qrs", {}).get("n_retained"),
            "qrs_gate_pass": raw_rail.get("qrs", {}).get("qrs_gate_pass"),
            "raw_bcg_ratio": raw_rail.get("bcg_raw_own", {}).get("matched_domain_template_residual_ratio"),
            "raw_inps": raw_rail.get("bcg_raw_own", {}).get("inps_harmonic_power_ratio"),
            "channel_qc_pass": raw_rail.get("channel_qc", {}).get("required19_good") if raw_rail.get("channel_qc") else None,
            "gates": raw_rail.get("gates"),
        },
        "gates": gates, "wall_seconds": round(time.time() - t0, 2),
    }
    (pubdir / f"EEG_STAGE_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"alias": alias, "status": status, "gates": gates, "wall_seconds": round(time.time() - t0, 1)}, indent=2))
    if not eeg_all:
        sys.exit(2)


if __name__ == "__main__":
    main()
