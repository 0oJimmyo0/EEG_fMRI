#!/usr/bin/env python3
"""ICME-R11B Stage A: ds002725 classicalMusic EEG alignment/AAS/BCG/support preparation.
Reads only selected private pilot/cohort payload; writes private arrays + alias-level public summary.
"""
from __future__ import annotations
import argparse, collections, csv, gzip, json, os, pathlib, struct, time
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1"); os.environ.setdefault("NUMEXPR_NUM_THREADS","1")
import numpy as np, mne
from scipy import signal
from r11b_common import HERE, PRIV, STD19, STD_IDX, check_freeze, utc
from r11b_eeg_lib import (parse_events_ttl, gradient_envelope_alignment, edge_dummy_alignment_v2, aas_crop_resample,
                          qrs_detect_bcg_correct, frac_template_ratio, bcg_metrics, channel_qc)
mne.set_log_level("ERROR")

def nifti_dim4(p):
    with gzip.open(p, "rb") as f:
        hdr = f.read(352)
    dim = struct.unpack("<8h", hdr[40:56])
    return [int(x) for x in dim[1:1+dim[0]]]

def parse_edf_dims(p):
    h = open(p, "rb").read(12288)
    nsig = int(h[252:256].decode().strip()); off = 256
    off += 16*nsig; off += 80*nsig
    dims = [h[off+8*i:off+8*(i+1)].decode("ascii","ignore").strip() for i in range(nsig)]
    return dims

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True); ap.add_argument("--scope", default="pilots")
    args = ap.parse_args(); alias = args.alias; t0 = time.time()
    cfg, man = check_freeze()
    pdir = PRIV / "payload" / args.scope / alias
    if not pdir.exists():
        # cohort payloads are stored under participant dirs; alias map private
        amap = json.loads((PRIV / "outputs/cohort_role_assignment_private.json").read_text())
        sub = amap["alias_to_participant"][alias]
        pdir = PRIV / "payload" / args.scope / alias / sub
    edfp = next(pdir.rglob("*_task-classicalMusic_eeg.edf"))
    evp = next(pdir.rglob("*_task-classicalMusic_events.tsv"))
    evjp = next(pdir.rglob("*_task-classicalMusic_events.json"))
    ejp = next(pdir.rglob("*_task-classicalMusic_eeg.json"))
    chp = next(pdir.rglob("*_task-classicalMusic_channels.tsv"))
    boldp = next(pdir.rglob("*_task-classicalMusic_bold.nii.gz"))
    boldjp = next(pdir.rglob("*_task-classicalMusic_bold.json"))
    t1p = next(pdir.rglob("*_T1w.nii.gz"))
    # EDF/MNE load and checks
    raw = mne.io.read_raw_edf(str(edfp), preload=True, verbose="ERROR")
    edf_dims = parse_edf_dims(edfp)
    ch_rows = list(csv.DictReader(chp.open(encoding="utf-8-sig"), delimiter="\t"))
    tsv_names = [r["name"] for r in ch_rows]
    expected_eeg31 = ["Fp1","Fp2","F3","F4","C3","C4","P3","P4","O1","O2","F7","F8","T7","T8","P7","P8","Fz","Cz","Pz","Oz","FC1","FC2","CP1","CP2","FC5","FC6","CP5","CP6","TP9","TP10","POz"]
    checks = {
        "edf_47_channels": bool(len(raw.ch_names) == 47 and raw.n_times == 1898000 or len(raw.ch_names) == 47),
        "sfreq_1000": bool(abs(float(raw.info["sfreq"]) - 1000.0) < 1e-9),
        "edf_first31_labels_match": bool(raw.ch_names[:31] == expected_eeg31),
        "edf_ecg_at_31": bool(raw.ch_names[31] == "ECG"),
        "edf_status_last": bool(raw.ch_names[-1] == "Status"),
        "physical_units_all_uV": bool(len(edf_dims) == 47 and all(d == "uV" for d in edf_dims)),
        "channels_tsv_46": bool(len(tsv_names) == 46),
        "standard19_indices_exact": bool([raw.ch_names.index(x) for x in STD19] == STD_IDX),
        "n_times_consistent": bool(raw.n_times == int(round(float(open(edfp,'rb').read(12288)[236:244].decode().strip()) * 1000.0))),
    }
    dims4 = nifti_dim4(boldp); bold_nvol = int(dims4[3])
    boldj = json.loads(boldjp.read_text()); ej = json.loads(ejp.read_text())
    evdefs = json.loads(evjp.read_text())
    data_uv = raw.get_data() * 1e6
    if not np.isfinite(data_uv).all():
        raise RuntimeError("nonfinite EDF data")
    # synchronization / TTL validation
    ttl = parse_events_ttl(evp, raw.n_times / float(raw.info["sfreq"]), cfg)
    # alignment/dummy envelope
    raw_std19 = data_uv[STD_IDX, :]
    align_v1 = gradient_envelope_alignment(raw_std19, float(raw.info["sfreq"]), ttl["trigger_samples"], bold_nvol, cfg)
    align = edge_dummy_alignment_v2(raw_std19, float(raw.info["sfreq"]), ttl["trigger_samples"], bold_nvol, cfg)
    outdir = PRIV / "outputs/eeg" / alias; outdir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "schema": "r11b-eeg-stage-private-v1", "alias": alias, "created_utc": utc(), "wall_seconds_start": t0,
        "dataset": "ds002725 v1.0.0 classicalMusic", "bold_nvol": bold_nvol, "tr_s": float(boldj["RepetitionRate"] if "RepetitionRate" in boldj else boldj.get("RepetitionTime", 2.0)),
        "edf": {"path_name": edfp.name, "n_channels": len(raw.ch_names), "n_times": int(raw.n_times),
                "sfreq_hz": float(raw.info["sfreq"]), "ch_names": list(raw.ch_names), "checks": checks},
        "eeg_json": ej, "events_json_defined_codes": {k: v.get("LongName") for k, v in evdefs.items()},
        "ttl": {k: v for k, v in ttl.items() if k != "trigger_samples"},
        "alignment_v1_failed_diagnostic": {k: align_v1.get(k) for k in ["ok","status","observed_scan_onset_s","observed_scan_end_s","observed_duration_s","d","n_ttl","bold_nvol"]},
        "alignment": align,
    }
    if not (all(checks.values()) and ttl["ok"] and align.get("ok")):
        metrics["all_gates_pass"] = False; metrics["failure_stage"] = "metadata_alignment"
        metrics["wall_seconds"] = time.time() - t0
        (outdir / "eeg_stage_metrics_private.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
        pub = {"alias": alias, "status": "FAIL_METADATA_OR_ALIGNMENT", "checks": checks, "ttl": metrics["ttl"],
               "alignment": {k: align.get(k) for k in ["ok","status","d","n_ttl","bold_nvol","m_leading","d_trailing","observed_scan_onset_s","observed_scan_end_s","observed_duration_s","passing_hypotheses"]}}
        pubdir = HERE / "pilot_results"; pubdir.mkdir(exist_ok=True)
        (pubdir / f"EEG_STAGE_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
        print(json.dumps(pub, indent=1)); return
    # AAS on all 46 non-Status channels at native 1000 Hz, crop interior, resample to 200 Hz
    m = int(align["m_leading"]); n10 = int(align["n_ttl"])
    data46 = data_uv[:46, :]; names46 = list(raw.ch_names[:46])
    types46 = ["eeg"]*31 + ["ecg"] + ["misc"]*14
    out46, trig200, trig_rel_s, aas_meta = aas_crop_resample(data46, 1000.0, ttl["trigger_samples"], cfg,
                                                            ch_names=names46, ch_types=types46)
    # QRS + BCG on 31 EEG + ECG subset
    names32 = names46[:32]; types32 = ["eeg"]*31 + ["ecg"]
    bcg_out, qrs_meta = qrs_detect_bcg_correct(out46[:32], 200.0, cfg, ch_names=names32, ch_types=types32, ecg_name="ECG")
    if bcg_out is None:
        metrics["all_gates_pass"] = False; metrics["failure_stage"] = "qrs_bcg_runtime"; metrics["qrs_bcg_error"] = qrs_meta.get("error")
        (outdir / "eeg_stage_metrics_private.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
        pub = {"alias": alias, "status": "FAIL_QRS_BCG_RUNTIME", "error": qrs_meta.get("error")}
        pubdir = HERE / "pilot_results"; pubdir.mkdir(exist_ok=True)
        (pubdir / f"EEG_STAGE_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
        print(json.dumps(pub, indent=1)); return
    corrected_eeg31 = bcg_out["corrected_eeg_uv"]
    clean200 = corrected_eeg31[STD_IDX, :].astype(np.float64)
    raw_bcg_in_std19 = bcg_out["raw_eeg_uv"][STD_IDX, :].astype(np.float64)
    behavior200 = out46[32:46, :].astype(np.float64)
    # metrics
    qc = channel_qc(clean200, 200.0, cfg)
    eeg15 = qc.pop("eeg15_uv")
    grad_res_clean = frac_template_ratio(eeg15, trig200 / 200.0, 0.0, 2.0, 200.0)
    grad_res_raw_1000 = frac_template_ratio(raw_std19, (ttl["trigger_samples"] - ttl["trigger_samples"][0]) / 1000.0, 0.0, 2.0, 1000.0)
    bmet = bcg_metrics(raw_bcg_in_std19, clean200, bcg_out["qrs_times"], 200.0, cfg)
    # gates
    g = cfg
    gradient_gate = bool(grad_res_clean["ratio"] is not None and grad_res_clean["ratio"] <= g["gradient_aas"]["gate_gradient_template_residual_ratio_max"])
    qrs_gate = bool(qrs_meta.get("qrs_gate_pass"))
    bcg_gate = bool(bmet["matched_domain_pass"] and bmet["inps_pass"])
    channel_gate = bool(qc["required19_good"] and qc["neural_gate_pass"])
    sync_gate = bool(ttl["ok"] and aas_meta["trigger_mapping_ok"] and align.get("ok"))
    eeg_all = bool(sync_gate and gradient_gate and qrs_gate and bcg_gate and channel_gate)
    metrics.update({
        "aas": aas_meta, "qrs": {k: v for k, v in qrs_meta.items() if k != "qrs_times_s"},
        "behavior_channels": names46[32:46],
        "gradient": {"cleaned_1_15_template": grad_res_clean, "raw_native_1000hz_template": grad_res_raw_1000,
                     "gradient_gate_pass": gradient_gate},
        "bcg": bmet, "channel_qc": qc,
        "gates": {"sync": sync_gate, "gradient": gradient_gate, "qrs": qrs_gate, "bcg": bcg_gate,
                  "channel_neural": channel_gate, "eeg_all_pass": eeg_all},
        "all_gates_pass": eeg_all, "wall_seconds": time.time() - t0,
    })
    (outdir / "eeg_stage_metrics_private.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    np.savez_compressed(str(outdir / "eeg_processed_private.npz"),
                        eeg200_uv=clean200.astype(np.float32), eeg15_uv=eeg15.astype(np.float32),
                        behavior200_uv=behavior200.astype(np.float32), behavior_names=np.array(names46[32:46]),
                        triggers200=trig200.astype(np.int64), trigger_rel_s=trig_rel_s.astype(np.float64),
                        n_ttl=np.array([n10]), analyzed_bold_start=np.array([m]), bold_nvol=np.array([bold_nvol]),
                        qrs_times=np.asarray(bcg_out["qrs_times"], dtype=np.float64))
    pub = {"alias": alias, "status": "PASS_EEG_STAGE" if eeg_all else "FAIL_EEG_GATES",
           "dataset": "ds002725 v1.0.0 classicalMusic", "bold_nvol": bold_nvol, "n_ttl": n10,
           "analyzed_bold_volume_range": [m, m + n10 - 1], "extra_bold_volumes_excluded": int(align["d"]),
           "alignment": {k: align.get(k) for k in ["status","m_leading","d_trailing","observed_scan_onset_s","observed_scan_end_s","d","n_ttl","bold_nvol"]},
           "ttl": {k: metrics["ttl"][k] for k in ["ok","n_ttl","spacing_max_jitter_samples","first_ttl_s","last_ttl_s"]},
           "aas": aas_meta, "gradient": {"cleaned_1_15_template_ratio": grad_res_clean["ratio"], "raw_1000hz_template_ratio": grad_res_raw_1000["ratio"], "gate_pass": gradient_gate},
           "qrs": {k: metrics["qrs"][k] for k in ["qrs_gate_pass","n_detected","n_retained","n_dropped_refractory","average_pulse_bpm","min_rr_s","projector_count"]},
           "bcg": {k: bmet[k] for k in ["matched_domain_template_residual_ratio","inps_harmonic_power_ratio","alpha_power_ratio_post_over_pre_report_only","matched_domain_pass","inps_pass","overlap_alpha_adverse_report_only"]},
           "channel_qc": qc, "gates": metrics["gates"], "wall_seconds": metrics["wall_seconds"]}
    pubdir = HERE / "pilot_results"; pubdir.mkdir(exist_ok=True)
    (pubdir / f"EEG_STAGE_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    print(json.dumps(pub, indent=2, default=str))
    if not eeg_all:
        raise SystemExit(2)
if __name__ == "__main__":
    main()
