#!/usr/bin/env python3
"""ICME-R11G ds002725 EEG screening wrapper (calls R11B primitives verbatim).

Preserves every R11B/R11C preprocessing step, Amendment V2 alignment,
BCG ratio <= 0.30, INPS >= 4.0, channel/neural QC, and HRF contamination
propagation unchanged. Additionally emits budget-specific support flags
for B180 (N3>=60), B270 (N3>=90), and B360 (N3>=120), separating
signal-integrity failures from support-only failures.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import io
import json
import os
import pathlib
import struct
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import mne  # noqa: E402
import numpy as np  # noqa: E402
from nilearn.glm.first_level import spm_hrf  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "icme_r11b"))

from r11b_common import STD19, STD_IDX, check_freeze as check_r11b_freeze  # noqa: E402
from r11b_eeg_lib import (  # noqa: E402
    aas_crop_resample,
    bcg_metrics,
    channel_qc,
    edge_dummy_alignment_v2,
    frac_template_ratio,
    parse_events_ttl,
    qrs_detect_bcg_correct,
)
from r11g_common import PRIV, PRIV_R11B, check_freeze, longest_true_span, support_budget_flags, utc  # noqa: E402

mne.set_log_level("ERROR")


def parse_edf_dims(p: pathlib.Path) -> list[str]:
    h = open(p, "rb").read(12288)
    nsig = int(h[252:256].decode().strip())
    off = 256 + 16 * nsig + 80 * nsig
    return [h[off + 8 * i: off + 8 * (i + 1)].decode("ascii", "ignore").strip() for i in range(nsig)]


def bold_dims_from_paths(pdir: pathlib.Path) -> list[int]:
    full = next(pdir.rglob("*_task-classicalMusic_bold.nii.gz"), None)
    head = next(pdir.rglob("*_task-classicalMusic_bold.nii.gz.head*"), None)
    if full is not None:
        with gzip.open(full, "rb") as f:
            hdr = f.read(352)
    elif head is not None:
        hdr = gzip.GzipFile(fileobj=io.BytesIO(head.read_bytes())).read(352)
    else:
        raise RuntimeError("no BOLD header or full BOLD for nvol")
    dim = struct.unpack("<8h", hdr[40:56])
    return [int(x) for x in dim[1:1 + dim[0]]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True)
    ap.add_argument("--pilot-a-wrapper-check", action="store_true")
    args = ap.parse_args()
    alias = args.alias
    t0 = time.time()
    r11b_cfg, _ = check_r11b_freeze()
    r11g_cfg, _ = check_freeze()
    order = json.loads((PRIV_R11B / "outputs/r11c_order_private.json").read_text())

    if args.pilot_a_wrapper_check:
        sub = order["pilot_A_retained_training_only"]
        pdir = PRIV_R11B / "payload/pilots/ds002725_pilot_A" / sub
        outdir = PRIV / "outputs/eeg/pilotA_wrapper_check"
    else:
        if alias not in r11g_cfg["datasets"]["ds002725"]["unattempted_aliases"]:
            raise SystemExit(f"alias {alias} not permitted for R11G screening")
        sub = order["participant_by_public_alias"][alias]
        pdir = PRIV / "payload/ds002725" / alias / sub
        outdir = PRIV / "outputs/eeg" / alias
    if not pdir.exists():
        raise RuntimeError(f"payload dir missing for {alias}")
    outdir.mkdir(parents=True, exist_ok=True)
    pubdir = HERE / "results/ds002725"
    pubdir.mkdir(parents=True, exist_ok=True)

    edfp = next(pdir.rglob("*_task-classicalMusic_eeg.edf"))
    evp = next(pdir.rglob("*_task-classicalMusic_events.tsv"))
    chp = next(pdir.rglob("*_task-classicalMusic_channels.tsv"))
    raw = mne.io.read_raw_edf(str(edfp), preload=True, verbose="ERROR")
    edf_dims = parse_edf_dims(edfp)
    ch_rows = list(csv.DictReader(chp.open(encoding="utf-8-sig"), delimiter="\t"))
    tsv_names = [r["name"] for r in ch_rows]
    expected_eeg31 = [
        "Fp1","Fp2","F3","F4","C3","C4","P3","P4","O1","O2","F7","F8","T7","T8","P7","P8",
        "Fz","Cz","Pz","Oz","FC1","FC2","CP1","CP2","FC5","FC6","CP5","CP6","TP9","TP10","POz",
    ]
    dims4 = bold_dims_from_paths(pdir)
    bold_nvol = int(dims4[3])
    checks = {
        "edf_47_channels": bool(len(raw.ch_names) == 47),
        "sfreq_1000": bool(abs(float(raw.info["sfreq"]) - 1000.0) < 1e-9),
        "edf_first31_labels_match": bool(raw.ch_names[:31] == expected_eeg31),
        "edf_ecg_at_31": bool(raw.ch_names[31] == "ECG"),
        "edf_status_last": bool(raw.ch_names[-1] == "Status"),
        "physical_units_all_uV": bool(len(edf_dims) == 47 and all(d == "uV" for d in edf_dims)),
        "channels_tsv_46": bool(len(tsv_names) == 46),
        "standard19_indices_exact": bool([raw.ch_names.index(x) for x in STD19] == STD_IDX),
        "bold_header_shape_64_64_37": bool(dims4[:3] == [64, 64, 37]),
        "n_times_consistent": bool(raw.n_times == int(round(float(open(edfp, "rb").read(12288)[236:244].decode().strip()) * 1000.0))),
    }
    data_uv = raw.get_data() * 1e6
    if not np.isfinite(data_uv).all():
        raise RuntimeError("nonfinite EDF data")
    ttl = parse_events_ttl(evp, raw.n_times / float(raw.info["sfreq"]), r11b_cfg)
    raw_std19 = data_uv[STD_IDX, :]
    align = edge_dummy_alignment_v2(raw_std19, float(raw.info["sfreq"]), ttl["trigger_samples"], bold_nvol, r11b_cfg)

    if not (all(checks.values()) and ttl["ok"] and align.get("ok")):
        met = {
            "schema": "icme-r11g-ds002725-eeg-private-v1", "alias": alias, "created_utc": utc(),
            "bold_nvol": bold_nvol, "edf_checks": checks,
            "ttl": {k: v for k, v in ttl.items() if k != "trigger_samples"},
            "alignment": align, "failure_stage": "source_or_alignment",
            "signal_integrity_pass": False, "all_pass": False,
            "gates": {"source": bool(all(checks.values())), "sync": False, "eeg_all_pass": False},
            "support": {"longest_contiguous_valid_frames": 0, **support_budget_flags(0)},
            "wall_seconds": round(time.time() - t0, 2),
        }
        (outdir / "eeg_stage_metrics_private.json").write_text(json.dumps(met, indent=2, default=str) + "\n")
        pub = {k: met[k] for k in ["schema","alias","created_utc","bold_nvol","edf_checks","ttl","failure_stage","signal_integrity_pass","gates","support","wall_seconds"]}
        pub["alignment"] = {k: align.get(k) for k in ["ok","status","d","n_ttl","bold_nvol","m_leading","d_trailing"]}
        if not args.pilot_a_wrapper_check:
            (pubdir / f"EEG_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
        print(json.dumps(pub, indent=2, default=str))
        return

    m = int(align["m_leading"])
    n10 = int(align["n_ttl"])
    out46, trig200, trig_rel_s, aas_meta = aas_crop_resample(
        data_uv[:46, :], 1000.0, ttl["trigger_samples"], r11b_cfg,
        ch_names=list(raw.ch_names[:46]), ch_types=["eeg"] * 31 + ["ecg"] + ["misc"] * 14,
    )
    bcg_out, qrs_meta = qrs_detect_bcg_correct(
        out46[:32], 200.0, r11b_cfg,
        ch_names=list(raw.ch_names[:32]), ch_types=["eeg"] * 31 + ["ecg"], ecg_name="ECG",
    )
    if bcg_out is None:
        met = {
            "schema": "icme-r11g-ds002725-eeg-private-v1", "alias": alias, "created_utc": utc(),
            "bold_nvol": bold_nvol, "edf_checks": checks, "failure_stage": "qrs_bcg_runtime",
            "qrs_error": qrs_meta.get("error"), "signal_integrity_pass": False, "all_pass": False,
            "gates": {"source": True, "sync": True, "qrs": False, "bcg": False, "eeg_all_pass": False},
            "support": {"longest_contiguous_valid_frames": 0, **support_budget_flags(0)},
            "wall_seconds": round(time.time() - t0, 2),
        }
        (outdir / "eeg_stage_metrics_private.json").write_text(json.dumps(met, indent=2, default=str) + "\n")
        if not args.pilot_a_wrapper_check:
            (pubdir / f"EEG_{alias}.json").write_text(json.dumps(met, indent=2, sort_keys=True) + "\n")
        print(json.dumps(met, indent=2, default=str))
        return

    corrected_eeg31 = bcg_out["corrected_eeg_uv"]
    clean200 = corrected_eeg31[STD_IDX, :].astype(np.float64)
    raw_bcg_std19 = bcg_out["raw_eeg_uv"][STD_IDX, :].astype(np.float64)
    behavior200 = out46[32:46, :].astype(np.float64)
    qc = channel_qc(clean200, 200.0, r11b_cfg)
    eeg15 = qc.pop("eeg15_uv")
    grad_res = frac_template_ratio(eeg15, trig200 / 200.0, 0.0, 2.0, 200.0)
    bmet = bcg_metrics(raw_bcg_std19, clean200, bcg_out["qrs_times"], 200.0, r11b_cfg)

    gradient_gate = bool(grad_res["ratio"] is not None and grad_res["ratio"] <= r11b_cfg["gradient_aas"]["gate_gradient_template_residual_ratio_max"])
    qrs_gate = bool(qrs_meta.get("qrs_gate_pass"))
    bcg_gate = bool(bmet["matched_domain_pass"] and bmet["inps_pass"])
    channel_gate = bool(qc["required19_good"] and qc["neural_gate_pass"])
    sync_gate = bool(ttl["ok"] and aas_meta["trigger_mapping_ok"] and align.get("ok"))
    eeg_all = bool(sync_gate and gradient_gate and qrs_gate and bcg_gate and channel_gate)

    # Contamination & contiguous support (identical to R11B/R11C)
    nf = int(trig200.shape[0])
    sample_rms = np.sqrt(np.mean(eeg15 ** 2, axis=0))
    frame_amp = np.full(nf, np.nan)
    defined = np.zeros(nf, dtype=bool)
    for k in range(nf):
        st = int(trig200[k]); en = st + 400
        if st >= 0 and en <= sample_rms.shape[0]:
            frame_amp[k] = float(np.mean(sample_rms[st:en]))
            defined[k] = True
    vals = frame_amp[defined]
    thr = float(np.median(vals) + 6.0 * (np.percentile(vals, 75) - np.percentile(vals, 25))) if len(vals) else None
    direct = np.zeros(nf, dtype=bool)
    if thr is not None:
        direct[defined] = vals > thr
    hrf = np.asarray(spm_hrf(t_r=2.0, oversampling=50, time_length=32.0, onset=0.0), dtype=float)
    nb = len(hrf) // 50
    hrf_tr = hrf[:nb * 50].reshape(nb, 50).sum(axis=1)
    hrf_tr = hrf_tr / hrf_tr.sum()
    conv = np.convolve(direct.astype(float), hrf_tr)[:nf]
    contaminated = direct | (conv > 0)
    contam_intervals = []
    for j in np.where(contaminated)[0]:
        st = int(trig200[j]); en = st + 400
        if st >= 0 and en <= eeg15.shape[1]:
            contam_intervals.append((st, en))
    reasons = [collections.Counter() for _ in range(nf)]
    valid = np.zeros(nf, dtype=bool)
    n_samples = eeg15.shape[1]
    for k in range(nf):
        idx_k = int(trig200[k]); start = idx_k - 3200; ok = True
        if not sync_gate: ok = False; reasons[k]["sync_gate_fail"] += 1
        if start < 0 or idx_k < 0 or idx_k + 400 > n_samples: ok = False; reasons[k]["outside_run_or_insufficient_16s_history"] += 1
        if contam_intervals:
            if any(not (idx_k <= a or start >= b) for a, b in contam_intervals): ok = False; reasons[k]["contaminated_history_overlap"] += 1
            if any(not (idx_k + 400 <= a or idx_k >= b) for a, b in contam_intervals): ok = False; reasons[k]["contaminated_target_overlap"] += 1
        if bool(contaminated[k]): ok = False; reasons[k]["target_frame_contaminated"] += 1
        if not channel_gate: ok = False; reasons[k]["channel_qc_fail"] += 1
        valid[k] = bool(ok)
    longest, span, valid_total = longest_true_span(valid)
    bflags = support_budget_flags(longest)
    support = {
        "n_frames_total": int(len(valid)),
        "valid_frames_total": int(valid_total),
        "longest_contiguous_valid_frames": int(longest),
        "longest_contiguous_valid_span_inclusive": span,
        "direct_outlier_frames_count": int(direct.sum()),
        "contaminated_frames_count": int(contaminated.sum()),
        "frame_rms_threshold_uv": thr,
        "invalid_frames_by_reason": {k: int(sum(c[k] for c in reasons)) for k in sorted({kk for c in reasons for kk in c})},
        **bflags,
    }
    failures_sig = [k for k, v in [("sync", sync_gate), ("gradient", gradient_gate), ("qrs", qrs_gate), ("bcg", bcg_gate), ("channel_neural", channel_gate)] if not v]
    if not eeg_all:
        failure_class = "SIGNAL_INTEGRITY_FAILURE"
    elif not bflags["B180"]["N3_60"]:
        failure_class = "SUPPORT_ONLY_BELOW_B180"
    elif not bflags["B270"]["N3_90"]:
        failure_class = "PASS_B180_ONLY"
    elif not bflags["B360"]["N3_120"]:
        failure_class = "PASS_B180_B270_ONLY"
    else:
        failure_class = "PASS_B180_B270_B360"

    met = {
        "schema": "icme-r11g-ds002725-eeg-private-v1", "alias": alias, "created_utc": utc(),
        "bold_nvol": bold_nvol, "edf_checks": checks,
        "ttl": {k: v for k, v in ttl.items() if k != "trigger_samples"},
        "alignment": align, "aas": aas_meta,
        "qrs": {k: v for k, v in qrs_meta.items() if k != "qrs_times_s"},
        "gradient": {"cleaned_1_15_template": grad_res, "gate_pass": gradient_gate},
        "bcg": bmet, "channel_qc": qc, "support": support,
        "gates": {"source": True, "sync": sync_gate, "gradient": gradient_gate, "qrs": qrs_gate,
                  "bcg": bcg_gate, "channel_neural": channel_gate, "eeg_all_pass": eeg_all},
        "signal_integrity_pass": eeg_all, "signal_integrity_failures": failures_sig,
        "failure_class": failure_class, "wall_seconds": round(time.time() - t0, 2),
    }
    (outdir / "eeg_stage_metrics_private.json").write_text(json.dumps(met, indent=2, default=str) + "\n")
    # Save NPZ for spatial stage if eligible for >=B180 (saves disk for failed screens)
    if (eeg_all and bflags["B180"]["N3_60"]) or args.pilot_a_wrapper_check:
        np.savez_compressed(
            str(outdir / "eeg_processed_private.npz"),
            eeg200_uv=clean200.astype(np.float32),
            eeg15_uv=eeg15.astype(np.float32),
            behavior200_uv=behavior200.astype(np.float32),
            behavior_names=np.array(list(raw.ch_names[32:46])),
            triggers200=trig200.astype(np.int64),
            trigger_rel_s=trig_rel_s.astype(np.float64),
            n_ttl=np.array([n10]),
            analyzed_bold_start=np.array([m]),
            bold_nvol=np.array([bold_nvol]),
            qrs_times=np.asarray(bcg_out["qrs_times"], dtype=np.float64),
        )
    pub = {
        "schema": "icme-r11g-ds002725-eeg-public-v1", "alias": alias, "created_utc": met["created_utc"],
        "bold_nvol": bold_nvol, "failure_class": failure_class,
        "signal_integrity_pass": eeg_all, "signal_integrity_failures": failures_sig,
        "alignment": {k: align.get(k) for k in ["ok","status","m_leading","d_trailing","d","n_ttl","bold_nvol"]},
        "gradient_ratio": grad_res["ratio"],
        "qrs": {k: met["qrs"].get(k) for k in ["qrs_gate_pass","n_detected","n_retained","average_pulse_bpm","min_rr_s"]},
        "bcg": {k: bmet.get(k) for k in ["matched_domain_template_residual_ratio","inps_harmonic_power_ratio","matched_domain_pass","inps_pass","alpha_power_ratio_post_over_pre_report_only","overlap_alpha_adverse_report_only"]},
        "channel_qc": {k: qc.get(k) for k in ["required19_good","neural_gate_pass","bad_channels","median_std_uv"]},
        "gates": met["gates"], "support": support, "wall_seconds": met["wall_seconds"],
    }
    if args.pilot_a_wrapper_check:
        ref = json.loads((PRIV_R11B / "outputs/spatial/ds002725_pilot_A/spatial_metrics_private.json").read_text())
        ref_eeg = json.loads((PRIV_R11B / "outputs/eeg/ds002725_pilot_A/eeg_stage_metrics_private.json").read_text())
        eq = {
            "gradient_ratio_diff": abs(grad_res["ratio"] - ref_eeg["gradient"]["cleaned_1_15_template"]["ratio"]),
            "bcg_ratio_diff": abs(bmet["matched_domain_template_residual_ratio"] - ref_eeg["bcg"]["matched_domain_template_residual_ratio"]),
            "inps_diff": abs(bmet["inps_harmonic_power_ratio"] - ref_eeg["bcg"]["inps_harmonic_power_ratio"]),
            "qrs_retained_eq": qrs_meta["n_retained"] == ref_eeg["qrs"]["n_retained"],
            "longest_valid_eq": longest == ref["support_qc"]["primary"]["longest_contiguous_valid_frames"],
            "valid_total_eq": valid_total == ref["support_qc"]["primary"]["valid_frames_total"],
            "contaminated_eq": int(contaminated.sum()) == ref["support_qc"]["contaminated_frames_count"],
            "direct_outliers_eq": int(direct.sum()) == ref["support_qc"]["direct_outlier_frames_count"],
        }
        eq["all_pass"] = (
            eq["gradient_ratio_diff"] <= 1e-12 and eq["bcg_ratio_diff"] <= 1e-12 and eq["inps_diff"] <= 1e-12
            and eq["qrs_retained_eq"] and eq["longest_valid_eq"] and eq["valid_total_eq"]
            and eq["contaminated_eq"] and eq["direct_outliers_eq"]
        )
        receipt = {"schema": "icme-r11g-ds002725-wrapper-equiv-v1", "created_utc": utc(), "equivalence": eq}
        (HERE / "R11G_DS002725_WRAPPER_EQUIV_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2))
        if not eq["all_pass"]:
            raise SystemExit(1)
        return
    (pubdir / f"EEG_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"alias": alias, "failure_class": failure_class, "sig_pass": eeg_all,
                      "bcg_r": round(bmet["matched_domain_template_residual_ratio"] or -1, 4),
                      "inps": round(bmet["inps_harmonic_power_ratio"] or -1, 3),
                      "longest": longest, "wall_s": met["wall_seconds"]}))


if __name__ == "__main__":
    main()
