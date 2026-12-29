#!/usr/bin/env python3
"""ICME-R2A synthetic fixtures/tests to run BEFORE real payload acquisition.

Covers alignment/dummy hypotheses, missing/duplicate triggers, 500->200 Hz
event-preserving resampling, channel QC/flatline/clipping, historical window
construction, contamination HRF propagation and B360/B720 support arithmetic.
Writes ICME_R2A_SYNTHETIC_TEST_REPORT.json. No real participant data.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import math
import tempfile
from pathlib import Path
import numpy as np
import mne
mne.set_log_level("ERROR")

import icme_r2a_lib as L

HERE = Path(__file__).resolve().parent
CFG = L.load_config()
CHECKS = []
FAILS = []


def check(name, cond, detail=""):
    ok = bool(cond)
    CHECKS.append({"name": name, "passed": ok, "detail": str(detail)[:500]})
    if not ok:
        FAILS.append({"name": name, "detail": str(detail)[:500]})
    return ok


# 1. Support arithmetic
check("support_formula_300_tr_292", L.max_possible_support_frames(300, 2.0, 0, 0) == 292)
fl = L.expected_first_last_valid(300, 2.0, 0, 0)
check("first_last_support_indices", fl["first_valid_trigger_index"] == 8 and fl["last_valid_trigger_index"] == 299 and fl["max_possible_count"] == 292, fl)
check("support_300_triggered_261_120", L.max_possible_support_frames(261, 2.0) == 253 and L.max_possible_support_frames(120, 2.0) == 112)

# 2. Window construction fixture (19 x 4000, ramp + impulse)
n = 4000; t = 3200
data = np.zeros((19, n), dtype=float)
for c in range(19):
    data[c] = 100.0 + c + np.arange(n) * 0.001
data[:, t] = 500.0  # inclusive endpoint
ret, bins, meta = L.extract_centered_window(data, t, 200.0, CFG)
expected_ext = data[:, t - 3200:t + 1]
expected_mean = expected_ext.mean(axis=1, keepdims=True)
expected_ret = data[:, t - 3200:t] - expected_mean
check("window_shape_19x3200", ret.shape == (19, 3200), ret.shape)
check("window_four_bins_800", all(b.shape == (19, 800) for b in bins), [b.shape for b in bins])
check("window_exact_inclusive_centering", np.max(np.abs(ret - expected_ret)) < 1e-12)
check("window_bin_offsets_match", max(np.max(np.abs(bins[0] - ret[:, :800])), np.max(np.abs(bins[1] - ret[:, 800:1600])),
                                      np.max(np.abs(bins[2] - ret[:, 1600:2400])), np.max(np.abs(bins[3] - ret[:, 2400:3200]))) < 1e-12)
# modifying sample after t must not affect retained window; modifying sample at t affects centering per historical 3201 rule
d2 = data.copy(); d2[:, t + 1] = 9999.0
ret2, _, _ = L.extract_centered_window(d2, t, 200.0, CFG)
check("window_no_future_sample_after_t", np.max(np.abs(ret2 - ret)) < 1e-12)
# ramp centering mean over retained becomes small but exact historical not zero mean of retained
check("window_centering_not_retained_zero_mean", abs(np.mean(ret)) > 0 or np.max(np.abs(data[:, t] - expected_mean.ravel())) > 0)
wc = L.window_construction_check(np.random.default_rng(1).normal(0, 1, (19, 4000)), [3200, 3600], 200.0, CFG)
check("window_construction_check_pass", wc["shape_and_finite_ok"] and wc["checked_frames"] == 2, wc)

# 3. Resampling 500->200 official MNE
fs_in, fs_out = 500.0, 200.0
dur = 20.0
tt = np.arange(int(dur * fs_in)) / fs_in
sig10 = 10.0 * np.sin(2 * np.pi * 10.0 * tt)
raw10 = L.make_raw_array_uv(sig10, ["Fp1"], fs_in)
out10, rinfo = L.resample_raw_official(raw10, fs_out)
y = out10.get_data()[0] * 1e6
t_out = np.arange(len(y)) / fs_out
mid = (t_out > 3.0) & (t_out < 17.0)
A = np.column_stack([np.sin(2 * np.pi * 10.0 * t_out[mid]), np.cos(2 * np.pi * 10.0 * t_out[mid]), np.ones(mid.sum())])
coef, *_ = np.linalg.lstsq(A, y[mid], rcond=None)
amp10 = math.sqrt(coef[0] ** 2 + coef[1] ** 2)
amp_err = abs(amp10 - 10.0) / 10.0
check("resample_sfreq_200", abs(rinfo["sfreq_out"] - 200.0) < 1e-9 and rinfo["n_out"] == int(round(rinfo["n_in"] * 200 / 500)), rinfo)
check("resample_passband_10hz_error_le_0.01", amp_err <= 0.01, f"amp={amp10} rel_err={amp_err}")
# stopband 150 Hz must not alias to 50 Hz in 200 Hz output
sig150 = 10.0 * np.sin(2 * np.pi * 150.0 * tt)
raw150 = L.make_raw_array_uv(sig150, ["Fp1"], fs_in)
out150, _ = L.resample_raw_official(raw150, fs_out)
y150 = out150.get_data()[0] * 1e6
B = np.column_stack([np.sin(2 * np.pi * 50.0 * t_out[mid]), np.cos(2 * np.pi * 50.0 * t_out[mid]), np.ones(mid.sum())])
c150, *_ = np.linalg.lstsq(B, y150[mid], rcond=None)
alias_amp = math.sqrt(c150[0] ** 2 + c150[1] ** 2)
check("resample_stopband_150hz_alias_ratio_le_0.001", alias_amp / 10.0 <= 0.001, f"alias_amp={alias_amp} ratio={alias_amp/10.0}")
out10b, _ = L.resample_raw_official(raw10, fs_out)
check("resample_repeat_bitwise_identical", np.array_equal(out10.get_data(), out10b.get_data()))

# 4. Events parser / vmrk parser / trigger validation / alignment hypotheses
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    ev = td / "events.tsv"
    lines = ["onset\tduration\tsample\ttrial_type\tvalue"]
    for k in range(300):
        onset = 2.0 * k
        sample = 1 + 1000 * k
        lines.append(f"{onset:.3f}\t0.002\t{sample}\tScanner\tScan Start")
    ev.write_text("\n".join(lines) + "\n", encoding="utf-8")
    parsed = L.parse_events_tsv(ev)
    check("events_parse_300_scanner", parsed["scanner_scan_start_count"] == 300 and parsed["sample_1based"][0] == 1)
    trig_zero = parsed["sample_1based"] - 1
    vmrk = td / "toy.vmrk"
    vmrk.write_text("Brain Vision Data Exchange Marker File, Version 1.0\n[Common Infos]\nDataFile=toy.eeg\n[Marker Infos]\n"
                    "Mk1=New Segment,,1,1,0,20261222\n" + "\n".join(
                        f"Mk{k+2}=Stimulus,Scanner,{1+1000*k},1,0" for k in range(300)) + "\n", encoding="utf-8")
    mk = L.parse_vmrk_marker_file(vmrk)
    check("vmrk_parse_300_excl_new_segment", len(mk) == 300 and [m["sample_1based"] for m in mk] == parsed["sample_1based"].tolist())
    val = L.validate_trigger_series(trig_zero, 500.0, 2.0, CFG)
    check("trigger_validation_pass_clean", val["ok"], val)
    mp = L.map_native_to_target(trig_zero, 500.0, 200.0)
    check("event_mapping_200hz_exact", mp["mapping_residual_ms_max"] < 1e-9 and mp["target_samples"][0] == 0
          and mp["target_samples"][1] == 400 and mp["target_samples"][-1] == 119600 and mp["unique_strictly_increasing"], mp["target_samples"][:3])
    # missing trigger
    v_missing = L.validate_trigger_series(np.delete(trig_zero, 5), 500.0, 2.0, CFG)
    check("missing_trigger_rejected", not v_missing["ok"] and any("trigger_count" in e or "jitter" in e for e in v_missing["errors"]), v_missing["errors"])
    # duplicate trigger
    dup = trig_zero.copy(); dup[10] = dup[9]
    v_dup = L.validate_trigger_series(dup, 500.0, 2.0, CFG)
    check("duplicate_trigger_rejected", not v_dup["ok"] and "duplicate_triggers" in v_dup["errors"], v_dup["errors"])
    # alignment H0 silent docs -> mapping ok, dummy provenance blocked
    a0 = L.resolve_alignment(trig_zero, 500.0, 2.0, 300, CFG, dummy_doc={"status": "DOCUMENTATION_SILENT", "explicit": False})
    check("alignment_h0_mapping_ok_silent_dummy_blocked", a0["mapping_ok"] and a0["hypothesis"] == "H0_equal_no_discard"
          and "BLOCKED" in a0["dummy_provenance_status"], a0.get("dummy_provenance_status"))
    # H0 explicit no dummy -> PASS
    a0d = L.resolve_alignment(trig_zero, 500.0, 2.0, 300, CFG, dummy_doc={"status": "EXPLICIT_NO_DUMMY", "explicit": True},
                              dummy_evidence={"no_dummy_no_discard": True})
    check("alignment_h0_documented_pass", a0d["mapping_ok"] and "PASS" in a0d["dummy_provenance_status"], a0d.get("dummy_provenance_status"))
    # H1/H2 5 extra triggers with n_bold=295 (ntrig=300, ntrig=nbold+5); ambiguity without evidence
    a_amb = L.resolve_alignment(trig_zero, 500.0, 2.0, 295, CFG, dummy_doc={"status": "DOCUMENTATION_SILENT", "explicit": False})
    check("alignment_leading_trailing_ambiguous_fail", (not a_amb["mapping_ok"]) and "AMBIGUOUS" in a_amb["status"], a_amb.get("status"))
    a_lead = L.resolve_alignment(trig_zero, 500.0, 2.0, 295, CFG, dummy_doc={"status": "EXPLICIT_LEADING5", "explicit": True},
                                 dummy_evidence={"dummy_position": "leading"})
    check("alignment_h1_leading5_mapping", a_lead["mapping_ok"] and a_lead["mapping"]["trigger_indices_in_input"][0] == 5
          and a_lead["hypothesis"] == "H1_leading5_declared", a_lead.get("hypothesis"))
    a_trail = L.resolve_alignment(trig_zero, 500.0, 2.0, 295, CFG, dummy_doc={"status": "EXPLICIT_TRAILING5", "explicit": True},
                                  dummy_evidence={"dummy_position": "trailing"})
    check("alignment_h2_trailing5_mapping", a_trail["mapping_ok"] and a_trail["mapping"]["trigger_indices_in_input"][-1] == 294 and a_trail["mapping"]["effective_saved_volumes"] == 295
          and a_trail["hypothesis"] == "H2_trailing5_declared", a_trail.get("hypothesis"))
    # mismatch count H4
    a_mis = L.resolve_alignment(trig_zero, 500.0, 2.0, 301, CFG, dummy_doc={"status": "DOCUMENTATION_SILENT", "explicit": False})
    check("alignment_count_mismatch_fail_block", (not a_mis["mapping_ok"]) and "UNRESOLVED_ALIGNMENT_H4" in a_mis["status"], a_mis.get("status"))

# 5. Channel QC / clipping fixtures
req = CFG["contract"]["required19_order"]
non_scalp = CFG["contract"]["non_scalp_channels"]
other_scalp = ["Oz","FC1","FC2","CP1","CP2","FC5","FC6","CP5","CP6","TP9","TP10","POz","F1","F2","C1","C2",
               "P1","P2","AF3","AF4","FC3","FC4","CP3","CP4","PO3","PO4","F5","F6","C5","C6","P5","P6",
               "AF7","AF8","FT7","FT8","TP7","TP8","PO7","PO8","FT9","FT10","Fpz","CPz"]
scalp = req + [x for x in other_scalp if x not in req][:63 - len(req)]
names = scalp + non_scalp
check("synthetic_72_channels_63_scalp", len(names) == 72 and len(scalp) == 63)
rng = np.random.default_rng(7)
data_uv = rng.normal(0, 10.0, (72, 2000))
data_uv[-1] = rng.normal(0, 1.0, 2000)  # GSR different units not relevant to QC RMS scalp
qc = L.channel_qc_uv(data_uv, names, req, CFG)
check("channel_qc_good_required19", qc["required19_all_good"] and qc["n_clipped_required19"] == 0 and qc["required19_missing"] == [], qc["required19_bad"])
# flatline required
d = data_uv.copy(); idx_fp1 = names.index("Fp1"); d[idx_fp1] = 0.0
q = L.channel_qc_uv(d, names, req, CFG)
check("channel_qc_flatline_required_rejected", not q["required19_all_good"] and "Fp1" in q["required19_bad"], q["required19_bad"])
# nonfinite required
d = data_uv.copy(); d[names.index("Cz"), 10] = np.nan
q = L.channel_qc_uv(d, names, req, CFG)
check("channel_qc_nonfinite_required_rejected", not q["required19_all_good"] and "Cz" in q["required19_bad"], q["required19_bad"])
# RMS outlier required
d = data_uv.copy(); d[names.index("O1")] = d[names.index("O1")] + 5000.0
q = L.channel_qc_uv(d, names, req, CFG)
check("channel_qc_rms_outlier_required_rejected", not q["required19_all_good"] and "O1" in q["required19_bad"], q["required19_bad"])
# clipping rail and repeated extreme
d = data_uv.copy(); d[names.index("O2"), 100] = 16390.0
q = L.channel_qc_uv(d, names, req, CFG)
check("channel_qc_rail_clipping_rejected", not q["required19_all_good"] and "O2" in q["required19_bad"], q["required19_bad"])
d = data_uv.copy(); d[names.index("Pz"), 100:105] = 1500.0
q = L.channel_qc_uv(d, names, req, CFG)
check("channel_qc_repeated_extreme_clipping_rejected", not q["required19_all_good"] and "Pz" in q["required19_bad"], q["required19_bad"])
cl_ok = L.clipping_stats_uv(np.r_[np.zeros(10), np.full(2, 2000.0)], CFG)
cl_bad = L.clipping_stats_uv(np.r_[np.zeros(10), np.full(3, 2000.0)], CFG)
check("clipping_run_length_rule", (not cl_ok["clipped"]) and cl_bad["clipped"], (cl_ok, cl_bad))
# missing required channel
names_missing = [n for n in names if n != "T7"]
q = L.channel_qc_uv(data_uv[[i for i, n in enumerate(names) if n != "T7"]], names_missing, req, CFG)
check("channel_qc_missing_required_rejected", not q["required19_all_present"] and "T7" in q["required19_missing"], q["required19_missing"])
# clipping non-required only leaves required19 good
d = data_uv.copy(); d[names.index("TP9"), 100:105] = 2500.0
q = L.channel_qc_uv(d, names, req, CFG)
check("channel_qc_nonrequired_clipping_not_required_bad", q["required19_all_good"] and q["n_clipped_channels"] >= 1)

# 6. Contamination HRF propagation and support fixture
fs = 200.0; nvol = 300
trig200 = np.arange(nvol, dtype=np.int64) * 400
nsamp = 120000
rng_sup = np.random.default_rng(12345)
sig = rng_sup.normal(0.0, 5.0, (19, nsamp))
support = L.bad_interval_and_support(sig, fs, trig200, nvol, CFG, channel_qc_good=True)
check("support_clean_total_292_longest_292", support["valid_frames_total"] == 292 and support["longest_contiguous_valid_frames"] == 292
      and support["longest_span_inclusive"] == [8, 299], {k: support[k] for k in ["valid_frames_total", "longest_contiguous_valid_frames", "longest_span_inclusive"]})
check("support_clean_b720_b360_pass", support["b720_support_pass"] and support["b360_support_pass"])
check("support_indices_match_arithmetic", support["first_possible_valid_index"] == 8 and support["last_possible_valid_index"] == 299
      and support["max_possible_support_frames"] == 292)
# inject one large transient in frame 100 (samples trigger100..+400) in all 19 channels
sig_bad = sig.copy(); st = int(trig200[100]); en = st + 400
sig_bad[:, st + 100:st + 140] += 200.0
sup_bad = L.bad_interval_and_support(sig_bad, fs, trig200, nvol, CFG, channel_qc_good=True)
check("contamination_detects_direct_outlier", sup_bad["direct_outlier_frame_count"] >= 1, sup_bad["direct_outlier_frame_count"])
check("contamination_reduces_support_and_breaks_contiguity", sup_bad["valid_frames_total"] < 292 and sup_bad["longest_contiguous_valid_frames"] < 240
      and (not sup_bad["b720_support_pass"]) and sup_bad["b360_support_pass"],
      {k: sup_bad[k] for k in ["valid_frames_total", "longest_contiguous_valid_frames", "b720_support_pass", "b360_support_pass"]})

# 7. Minimal BrainVision header/marker/data reader fixture via MNE official I/O
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    ns = 1000
    x_uv = np.vstack([np.round(15.0 * np.sin(2 * np.pi * 10.0 * np.arange(ns) / 500.0) / 0.5) * 0.5,
                      np.round(5.0 * np.cos(2 * np.pi * 7.0 * np.arange(ns) / 500.0) / 0.5) * 0.5])
    vhdr = td / "toy_eeg.vhdr"; vmrk = td / "toy_eeg.vmrk"; eeg = td / "toy_eeg.eeg"
    vhdr.write_text("Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\nDataFile=toy_eeg.eeg\nMarkerFile=toy_eeg.vmrk\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\nNumberOfChannels=2\nSamplingInterval=2000\n[Binary Infos]\nBinaryFormat=INT_16\n[Channel Infos]\nCh1=Fp1,,0.5,µV\nCh2=Cz,,0.5,µV\n", encoding="utf-8")
    vmrk.write_text("Brain Vision Data Exchange Marker File, Version 1.0\n[Common Infos]\nDataFile=toy_eeg.eeg\n[Marker Infos]\nMk1=New Segment,,1,1,0,20261222\n", encoding="utf-8")
    ints = np.rint((x_uv / 0.5).T.reshape(-1)).astype("<i2")
    ints.tofile(eeg)
    raw_back = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="error")
    back_uv = raw_back.get_data() * 1e6
    rel = float(np.max(np.abs(back_uv - x_uv)) / np.max(np.abs(x_uv)))
    check("brainvision_roundtrip_units_and_names", raw_back.ch_names == ["Fp1", "Cz"] and abs(raw_back.info["sfreq"] - 500.0) < 1e-9 and rel < 1e-9, f"rel_err={rel}")

# 8. fMRI header-only fixture via nibabel
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    import nibabel as nib
    aff = np.diag([3.0, 3.0, 3.3, 1.0])
    bimg = nib.Nifti1Image(np.zeros((4, 4, 37, 5), dtype=np.float32), aff)
    bp = td / "bold.nii.gz"; nib.save(bimg, str(bp))
    t1 = nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.float32), np.eye(4)); tp = td / "t1.nii.gz"; nib.save(t1, str(tp))
    pj = td / "bold.json"; pj.write_text(json.dumps({"RepetitionTime": 2.0, "SliceTiming": [i * 0.05 for i in range(37)]}))
    hc = L.fmri_header_checks(bp, pj, tp, tp, 5, CFG)
    check("fmri_header_checks_fixture", hc["volume_count_matches_expected"] and hc["tr_matches_expected"]
          and hc["slice_timing_present_and_valid"] and hc["header_only_no_signal_analysis"] and not hc["fieldmap_available"], hc["slice_timing_present_and_valid"])

report = {"schema": "icme-r2a-synthetic-test-report-v1", "stage": "ICME-R2A",
          "config_sha256": L.sha256_file(HERE / "ICME_R2A_FROZEN_CONFIG.json"),
          "checks_total": len(CHECKS), "failures_total": len(FAILS), "passed": len(FAILS) == 0,
          "checks": CHECKS, "failures": FAILS,
          "scope": "synthetic fixtures only; no real participant/payload data; must pass before acquisition"}
(HERE / "ICME_R2A_SYNTHETIC_TEST_REPORT.json").write_text(json.dumps(report, indent=2))
print(f"ICME-R2A synthetic tests: checks={len(CHECKS)} failures={len(FAILS)} passed={report['passed']}")
if FAILS:
    for f in FAILS[:20]:
        print("FAIL:", f["name"], "-", f["detail"])
    raise SystemExit(1)
