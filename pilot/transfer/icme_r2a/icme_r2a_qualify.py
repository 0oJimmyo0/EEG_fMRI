#!/usr/bin/env python3
"""ICME-R2A MULTI-CLARID three-participant technical qualification.

Reads ONLY the frozen private allowlist paths under --private-root (outside Git)
for pilot_A/B/C. Produces public-safe anonymized outputs under this directory:
- ICME_R2A_QUALIFICATION_RESULTS.json
- ICME_R2A_TECHNICAL_QC_TABLE.csv
- ICME_R2A_SUPPORT_ELIGIBILITY.csv
and private detailed results under <private_root>/receipts/ (outside Git).

No BOLD signal analysis, ROI extraction, EEG-BOLD association, model features,
model fitting/scoring, raw AAS/BCG reprocessing, GPU, container or outcome access.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse
import csv
import datetime
import json
import math
import resource
import time
from collections import Counter
from pathlib import Path
import numpy as np
import mne
mne.set_log_level("ERROR")

import icme_r2a_lib_v3 as L  # v3 implementation repair: Unicode micro units + headerless BIDS physio TSV + structured fail-closed physio structural diagnostics; no threshold/methodology change

HERE = Path(__file__).resolve().parent
CFG = L.load_config()
REQ19 = CFG["contract"]["required19_order"]


def gate(status, detail="", hard=False, blocked=False):
    return {"status": status, "detail": str(detail)[:1200], "hard_fail": bool(hard), "blocked": bool(blocked)}


def parse_vhdr_channels(path):
    """Parse BrainVision vhdr channel info lines (official header text; no signal)."""
    out = {}
    txt = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("Ch") and "=" in s:
            k, v = s.split("=", 1)
            parts = v.split(",")
            if len(parts) >= 4:
                out[parts[0].strip()] = {"reference_field": parts[1].strip(),
                                         "resolution": parts[2].strip(), "unit": parts[3].strip()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-root", required=True)
    args = ap.parse_args()
    priv = Path(args.private_root).resolve()
    raw_root = priv / "raw"
    t0 = time.time(); cpu0 = time.process_time(); rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    allow = json.loads((priv / "receipts" / "private_allowlist.json").read_text())
    by_pilot = {}
    for f in allow["files"]:
        by_pilot.setdefault(f["pilot"], []).append(f)
    root_meta = {f["path"]: raw_root / f["path"] for f in allow["files"] if f["pilot"] == "root_metadata"}
    root_texts = []
    for p in [root_meta.get("README"), root_meta.get("CHANGES"), root_meta.get("task-rest_bold.json"), root_meta.get("task-rest_events.json")]:
        if p and p.exists():
            root_texts.append(p.read_text(encoding="utf-8", errors="replace"))
    dummy_doc = L.documented_dummy_policy(root_texts)
    public_pilots = {}
    public_results = {
        "schema": "icme-r2a-qualification-results-v1", "stage": "ICME-R2A",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_config_sha256": L.sha256_file(HERE / "ICME_R2A_FROZEN_CONFIG.json"),
        "preaccess_receipt_sha256": L.sha256_file(HERE / "ICME_R2A_PREACCESS_RECEIPT.json"),
        "acquisition_receipt_sha256": L.sha256_file(HERE / "ICME_R2A_ACQUISITION_RECEIPT.json"),
        "contract_scope": "distributed author-preprocessed BrainVision only; no raw AAS/BCG reprocessing; exact historical P6 19ch order; 500->200 Hz event-preserving; 16-s pre-trigger 3200 samples/4 ordered bins; no BOLD signal analysis; header-only fMRI",
        "dummy_documentation_search": dummy_doc,
        "pilots": {},
    }
    private_detailed = {"schema": "icme-r2a-qualification-private-detailed-v1", "stage": "ICME-R2A",
                        "pilot_map_private": allow["pilot_map_private"], "pilots": {}}

    for label in ["pilot_A", "pilot_B", "pilot_C"]:
        sub = allow["pilot_map_private"][label]
        pf = {f["path"]: f for f in by_pilot[label]}
        def pfile(rel):
            return raw_root / rel
        wall_p = time.time(); cpu_p = time.process_time()
        gates = {}
        # ------------------------- acquisition integrity -------------------------
        integ_ok = True; integ_issues = []
        for rel, f in pf.items():
            p = raw_root / rel
            if not p.exists():
                integ_ok = False; integ_issues.append((f["category"], "missing")); continue
            if p.stat().st_size != int(f["size"]):
                integ_ok = False; integ_issues.append((f["category"], "size"))
            if L.sha256_file(p) != f["sha256"]:
                integ_ok = False; integ_issues.append((f["category"], "sha256"))
        acq_receipt = json.loads((HERE / "ICME_R2A_ACQUISITION_RECEIPT.json").read_text())
        gates["acquisition_integrity"] = gate("PASS" if (integ_ok and acq_receipt.get("verification_passed")) else "FAIL",
                                              f"local_files={len(pf)} issues={integ_issues[:5]} receipt={acq_receipt.get('status')}",
                                              hard=not integ_ok)
        # ------------------------- metadata / channels -------------------------
        channels_tsv = pf[f"{sub}/eeg/{sub}_task-rest_channels.tsv"]["path"]
        ch_meta = L.read_channels_tsv(pfile(channels_tsv), CFG)
        eeg_json = json.loads(pfile(pf[f"{sub}/eeg/{sub}_task-rest_eeg.json"]["path"]).read_text(encoding="utf-8"))
        vhdr_path = pfile(pf[f"{sub}/eeg/{sub}_task-rest_eeg.vhdr"]["path"])
        vmrk_path = pfile(pf[f"{sub}/eeg/{sub}_task-rest_eeg.vmrk"]["path"])
        eeg_path = pfile(pf[f"{sub}/eeg/{sub}_task-rest_eeg.eeg"]["path"])
        vhdr_ch = parse_vhdr_channels(vhdr_path)
        # read raw (official MNE BrainVision reader; preload in-memory)
        raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose="error")
        nchan = len(raw.ch_names); ntimes = int(raw.n_times); fs_native = float(raw.info["sfreq"])
        data_uv = raw.get_data() * 1e6
        # vhdr channel names in file order (only [Channel Infos] four-field lines; skip [Coordinates] 3-field lines)
        vhdr_order = []
        for line in vhdr_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("Ch") and "=" in s:
                parts = s.split("=", 1)[1].split(",")
                if len(parts) >= 4:
                    vhdr_order.append(parts[0].strip())
        vhdr_units_ok = all((vhdr_ch[n]["unit"] in ("µV", "uV")) if n != "GSR_MR_100" else (vhdr_ch[n]["unit"] in ("µS", "uS")) for n in vhdr_order)
        vhdr_res_ok = all(float(vhdr_ch[n]["resolution"]) > 0 and math.isfinite(float(vhdr_ch[n]["resolution"])) for n in vhdr_order)
        eeg_file_size_ok = int(eeg_path.stat().st_size) == nchan * ntimes * 2
        ch_identity_ok = (nchan == 72 == len(vhdr_order) == ch_meta["n_rows"] and vhdr_order == ch_meta["names"] == raw.ch_names
                          and ch_meta["unique_names"] and ch_meta["required19_present_exact"] and ch_meta["units_ok"]
                          and vhdr_units_ok and vhdr_res_ok and abs(fs_native - 500.0) < 1e-9
                          and abs(float(eeg_json.get("SamplingFrequency", -1)) - 500.0) < 1e-9)
        gates["channels_units_identity"] = gate("PASS" if ch_identity_ok else "FAIL",
            f"nchan={nchan} ntimes={ntimes} sfreq={fs_native} required19_present={ch_meta['required19_present_exact']} units_ok={ch_meta['units_ok']} vhdr_units_ok={vhdr_units_ok} vhdr_res_ok={vhdr_res_ok} eeg_size_ok={eeg_file_size_ok}",
            hard=not ch_identity_ok)
        # channel QC native full record in uV
        qc = L.channel_qc_uv(data_uv, raw.ch_names, REQ19, CFG)
        qc_pass = bool(qc["required19_all_good"] and qc["required19_all_present"] and qc["n_clipped_required19"] == 0
                       and qc["n_nonfinite_channels"] == 0)
        gates["channel_qc"] = gate("PASS" if qc_pass else "FAIL",
            f"required19_all_good={qc['required19_all_good']} missing={qc['required19_missing']} bad={qc['required19_bad']} nonfinite={qc['n_nonfinite_channels']} flatline={qc['n_flatline_channels']} clipped_required19={qc['n_clipped_required19']} clipped_total={qc['n_clipped_channels']}",
            hard=not qc_pass)
        # reference provenance
        ref_val = eeg_json.get("EEGReference", None)
        vhdr_ref_fields_all_empty = all(vhdr_ch[n]["reference_field"] == "" for n in vhdr_order)
        ref_resolved = bool(ref_val and str(ref_val).strip().lower() not in ("unknown", "n/a", "") )
        # also require no unresolved Unknown if explicit header reference field nonempty
        if not ref_resolved and any(vhdr_ch[n]["reference_field"] != "" for n in vhdr_order):
            ref_resolved = True
        if ref_resolved:
            gates["eeg_reference_provenance"] = gate("PASS", f"reference={ref_val}")
        else:
            gates["eeg_reference_provenance"] = gate("BLOCKED_UNRESOLVED_REFERENCE",
                f"eeg.json EEGReference={ref_val!r}; BrainVision channel reference_fields_all_empty={vhdr_ref_fields_all_empty}; no authoritative payload reference resolution -> BLOCKED, never automatic PASS",
                blocked=True)
        gates["preprocessing_parameters_provenance"] = gate(
            "BLOCKED_PARTIAL_DOCUMENTED_AUTHOR_PREPROCESSED_TRACK_EXACT_PARAMETERS_UNDOCUMENTED",
            "README documents BrainVision Analyzer 2.3 MR-artifact correction, 0.3-125 Hz bandpass, downsample to 500 Hz, subsequent CWL correction; exact correction algorithm parameters/rank/order not documented; raw request-only not acquired; distributed author-preprocessed track accepted as declared but exact raw reproduction provenance remains unresolved/BLOCKED",
            blocked=True)
        # ------------------------- events/triggers/vmrk/alignment -------------------------
        ev_path = pfile(pf[f"{sub}/eeg/{sub}_task-rest_events.tsv"]["path"])
        ev = L.parse_events_tsv(ev_path)
        ev_cons = L.validate_event_table_consistency(ev, fs_native, CFG)
        vmrk_markers = L.parse_vmrk_marker_file(vmrk_path)
        vmrk_positions = [m["sample_1based"] for m in vmrk_markers]
        vmrk_match = (len(vmrk_markers) == len(ev["sample_1based"]) and vmrk_positions == ev["sample_1based"].tolist())
        # MNE annotations cross-check (description Scanner/Scan Start)
        ann_pos = np.rint(np.asarray(raw.annotations.onset) * fs_native).astype(int)
        ann_match = (len(raw.annotations) == len(ev["sample_1based"]) and ann_pos.tolist() == (ev["sample_1based"] - 1).tolist())
        trig_native = ev["sample_1based"].astype(np.int64) - 1
        trig_val = L.validate_trigger_series(trig_native, fs_native, 2.0, CFG)
        trig_ok = bool(trig_val["ok"] and ev_cons["ok"] and vmrk_match and ann_match)
        gates["trigger_series"] = gate("PASS" if trig_val["ok"] and ev_cons["ok"] else "FAIL",
            f"events={trig_val.get('n_triggers')} errors={trig_val.get('errors')} table_errors={ev_cons.get('errors')} jitter_raw={trig_val.get('jitter_max_raw_samples')} drift_ppm={trig_val.get('clock_drift_ppm')} cumulative_ms={trig_val.get('cumulative_clock_drift_ms')} nonlinear_ms={trig_val.get('nonlinear_timing_residual_max_ms')}",
            hard=not (trig_val["ok"] and ev_cons["ok"]))
        gates["trigger_vmrk_consistency"] = gate("PASS" if vmrk_match and ann_match else "FAIL",
            f"events={len(ev['sample_1based'])} vmrk_nonsegment={len(vmrk_markers)} vmrk_exact_positions_match={vmrk_match} mne_annotations_match={ann_match}",
            hard=not (vmrk_match and ann_match))
        # BOLD header first for volume count (header only)
        bold_path = pfile(pf[f"{sub}/func/{sub}_task-rest_bold.nii.gz"]["path"])
        bold_json_path = pfile(pf[f"{sub}/func/{sub}_task-rest_bold.json"]["path"])
        t1w_path = pfile(pf[f"{sub}/anat/{sub}_T1w.nii.gz"]["path"])
        pdw_path = pfile(pf[f"{sub}/anat/{sub}_PDw.nii.gz"]["path"])
        bh0 = L.header_only_nifti(bold_path)
        n_bold = int(bh0["shape"][-1]) if len(bh0["shape"]) >= 4 else None
        dummy_doc_p = L.documented_dummy_policy(root_texts + [
            bold_json_path.read_text(encoding="utf-8", errors="replace"),
            pfile(pf[f"{sub}/eeg/{sub}_task-rest_eeg.json"]["path"]).read_text(encoding="utf-8", errors="replace")])
        align = L.resolve_alignment(trig_native, fs_native, 2.0, n_bold, CFG, dummy_doc=dummy_doc_p, dummy_evidence=None)
        gates["alignment_mapping"] = gate("PASS" if align["mapping_ok"] else "FAIL",
            f"n_triggers={len(trig_native)} n_bold={n_bold} hypothesis={align.get('hypothesis')} status={align.get('status')} residual_ms={align.get('mapping',{}).get('mapping_residual_ms_max') if align.get('mapping') else None}",
            hard=not align["mapping_ok"])
        if align["mapping_ok"]:
            dps = align["dummy_provenance_status"]
            if dps.startswith("PASS"):
                gates["dummy_volume_provenance"] = gate("PASS", dps)
            else:
                gates["dummy_volume_provenance"] = gate(dps,
                    f"counts triggers={len(trig_native)} bold={n_bold}; documentation={dummy_doc_p.get('status')}; count-consistent H0 mapping used for diagnostics but dummy-volume provenance unresolved -> BLOCKED, never automatic PASS",
                    blocked=True)
        else:
            gates["dummy_volume_provenance"] = gate("BLOCKED_ALIGNMENT_UNRESOLVED", align.get("status"), blocked=True)
        # ------------------------- resampling / mapping -------------------------
        sub_names = REQ19 + ["CWL1", "CWL2", "CWL3", "CWL4", "ECG"]
        raw_sub = raw.copy().pick(sub_names)
        raw200, rinfo = L.resample_raw_official(raw_sub, 200.0)
        data200_all = raw200.get_data() * 1e6
        data200_19 = data200_all[:19]
        cwl200 = data200_all[19:23]
        ecg200 = data200_all[23]
        resample_ok = bool(abs(rinfo["sfreq_out"] - 200.0) < 1e-9 and rinfo["n_out"] == int(round(ntimes * 200 / fs_native))
                           and np.isfinite(data200_all).all() and len(sub_names) == 24)
        map_ok = False; mapping_info = {}
        if align["mapping_ok"]:
            m = align["mapping"]
            tgt = np.asarray(m["target_samples"], dtype=np.int64)
            mapping_info = {
                "mapping_residual_ms_max": m["mapping_residual_ms_max"],
                "target_spacing_median_samples": m["target_spacing_median_samples"],
                "target_spacing_jitter_max_samples": m["target_spacing_jitter_max_samples"],
                "n_target_frames": int(len(tgt)),
                "target_last_lt_n_times": bool(len(tgt) > 0 and int(tgt[-1]) < rinfo["n_out"]),
            }
            map_ok = bool(resample_ok and m["mapping_residual_ms_max"] <= CFG["contract"]["resampling"]["max_mapping_residual_ms"]
                          and m["target_spacing_jitter_max_samples"] <= CFG["contract"]["resampling"]["max_spacing_jitter_target_samples"]
                          and m["target_spacing_median_samples"] == 400 and len(tgt) == m["effective_saved_volumes"]
                          and len(np.unique(tgt)) == len(tgt) and np.all(np.diff(tgt) > 0)
                          and (tgt[-1] + 400) <= rinfo["n_out"])
        gates["resampling_event_mapping"] = gate("PASS" if map_ok else "FAIL",
            f"resample={rinfo} finite={bool(np.isfinite(data200_all).all())} mapping={mapping_info}",
            hard=not map_ok)
        # ------------------------- window construction -------------------------
        if align["mapping_ok"]:
            tgt = np.asarray(align["mapping"]["target_samples"], dtype=np.int64)
            wcheck = L.window_construction_check(data200_19, tgt, 200.0, CFG)
            # verify target windows after 16-s history = frames from index 8 onward; expected 292
            expected_window_frames = sum(1 for t in tgt if int(t) - 3200 >= 0 and int(t) < data200_19.shape[1])
            window_ok = bool(wcheck["shape_and_finite_ok"] and wcheck["checked_frames"] == expected_window_frames
                             and expected_window_frames == 292)
        else:
            wcheck = {"checked_frames": 0, "shape_and_finite_ok": False}
            expected_window_frames = 0; window_ok = False
        gates["window_construction"] = gate("PASS" if window_ok else "FAIL",
            f"checked_frames={wcheck['checked_frames']} expected={expected_window_frames} shape_and_finite_ok={wcheck['shape_and_finite_ok']} retained=[target-3200,target), inclusive centering 3201 samples, 4 ordered 800-sample bins",
            hard=not window_ok)
        # ------------------------- contamination/support -------------------------
        if align["mapping_ok"]:
            tgt = np.asarray(align["mapping"]["target_samples"], dtype=np.int64)
            n_vol_eff = int(align["mapping"]["effective_saved_volumes"])
            support = L.bad_interval_and_support(data200_19, 200.0, tgt, n_vol_eff, CFG, channel_qc_good=qc_pass)
        else:
            support = {"n_frames": int(n_bold or 0), "defined_frames": 0, "valid_frames_total": 0,
                       "longest_contiguous_valid_frames": 0, "longest_span_inclusive": None,
                       "direct_outlier_frame_count": 0, "hrf_convolved_positive_frame_count": 0,
                       "contaminated_frame_count": 0, "b720_support_pass": False, "b360_support_pass": False,
                       "frame_rms_threshold_uv": None, "frame_rms_median_uv": None, "frame_rms_iqr_uv": None,
                       "n_defined_frames": 0, "max_possible_support_frames": int(L.max_possible_support_frames(n_bold or 0, 2.0)),
                       "first_possible_valid_index": 8, "last_possible_valid_index": (n_bold or 0) - 1}
        support_public = {k: v for k, v in support.items() if k not in ("valid_mask_private", "contaminated_mask_private")}
        gates["support_B720"] = gate("PASS" if support["b720_support_pass"] else "FAIL",
            f"requirement=240 contiguous and total; total_valid={support['valid_frames_total']} longest_contiguous={support['longest_contiguous_valid_frames']} span={support['longest_span_inclusive']} max_possible={support['max_possible_support_frames']} direct_outliers={support['direct_outlier_frame_count']} contaminated={support['contaminated_frame_count']}",
            hard=not support["b720_support_pass"])
        gates["support_B360"] = gate("PASS" if support["b360_support_pass"] else "FAIL",
            f"requirement=120 contiguous and total; total_valid={support['valid_frames_total']} longest_contiguous={support['longest_contiguous_valid_frames']} span={support['longest_span_inclusive']}",
            hard=not support["b360_support_pass"])
        # ------------------------- artifact diagnostics (descriptive) -------------------------
        qrs = L.qrs_diagnostics(raw, CFG)
        qrs_samples_native = np.asarray(qrs.get("retained_samples", []), dtype=np.int64)
        if len(qrs_samples_native) > 0:
            cardiac = L.cardiac_diagnostics(data200_19, cwl200, ecg200, qrs_samples_native, fs_native, 200.0, CFG)
        else:
            cardiac = {"epochs_used": 0, "eeg19_cardiac_template_rms_uv": None,
                       "eeg19_cardiac_template_ratio_to_record_rms": None, "cwl": {}, "cwl_to_ecg_abs_corr_median": None}
        grad = L.gradient_harmonic_diagnostic(data200_19, cwl200, 200.0, CFG)
        physio = L.parse_physio(pfile(pf[f"{sub}/func/{sub}_task-rest_physio.tsv.gz"]["path"]), root_meta["physio.json"], CFG)
        gates["artifact_diagnostics"] = gate("DESCRIPTIVE_ONLY",
            "residual gradient/cardiac diagnostics using ECG/CWL/physiological channels; author preprocessed; no raw/pre-correction reference or neural truth; cannot verify neural preservation or isolate gradient/cardiac from neural signal; not used for pass/fail or timing offset")
        # ------------------------- fMRI/anatomical headers -------------------------
        expected_n_vol = int(align["mapping"]["effective_saved_volumes"]) if align["mapping_ok"] else int(n_bold or 0)
        bh = L.fmri_header_checks(bold_path, bold_json_path, t1w_path, pdw_path, expected_n_vol, CFG)
        fmri_header_ok = bool(len(bh["bold_shape"]) == 4 and bh["tr_matches_expected"]
                              and bh["volume_count_matches_expected"] and bh["slice_timing_present_and_valid"]
                              and bh["phase_encoding_direction"] is not None and bh["effective_echo_spacing_s"] is not None)
        gates["fmri_header_geometry"] = gate("PASS" if fmri_header_ok else "FAIL",
            f"shape={bh['bold_shape']} zooms={bh['bold_zooms']} orientation={bh['bold_orientation_axcodes']} TR={bh['tr_sidecar_s']} volumes={bh['volume_count_header']} expected={expected_n_vol} slices={bh['slice_count']} slice_timing_count={bh['slice_timing_count']} valid_st={bh['slice_timing_present_and_valid']} fieldmap_available={bh['fieldmap_available']}",
            hard=not fmri_header_ok)
        anat_ok = bool(bh["anatomical_headers_ok"] and bh["t1w_present"] and bh["pdw_present"])
        gates["anatomical_headers"] = gate("PASS" if anat_ok else "FAIL",
            f"T1w={bh['t1w_header']['shape'] if bh['t1w_header'] else None} PDw={bh['pdw_header']['shape'] if bh['pdw_header'] else None}",
            hard=not anat_ok)
        gates["fmri_preprocessing_prerequisites"] = gate(
            "BLOCKED_NOT_EXECUTED_NO_FMRIPREP_CONTAINER_LICENSE_OR_FIELDMAP",
            "no fieldmaps in snapshot (0/670 objects); no fMRIPrep/FSL/ANTs/FreeSurfer container/binaries and FreeSurfer license absent; no fMRIPrep execution authorized in ICME-R2A; BOLD signal analysis/ROI extraction not performed; full fMRI preprocessing prerequisites BLOCKED/not executed",
            blocked=False)
        # ------------------------- overall status -------------------------
        hard_fail = [g for g, v in gates.items() if v["hard_fail"]]
        provenance_blocked = [g for g, v in gates.items() if v["blocked"]]
        if hard_fail:
            status = "TECHNICAL_NO_GO"
        elif provenance_blocked:
            status = "TECHNICAL_BLOCKED"
        elif gates["fmri_preprocessing_prerequisites"]["status"].startswith("BLOCKED"):
            status = "PARTIAL_TECHNICAL_QUALIFICATION"
        else:
            status = "PILOT_TECHNICALLY_QUALIFIED_FOR_COHORT_GATE"
        # public-safe pilot record
        pub = {
            "pilot": label,
            "technical_status": status,
            "hard_fail_gates": hard_fail,
            "provenance_blocked_gates": provenance_blocked,
            "gates": gates,
            "eeg": {
                "native_sfreq_hz": fs_native, "n_times": ntimes, "duration_s": ntimes / fs_native,
                "n_channels_header": nchan, "n_channels_tsv": ch_meta["n_rows"],
                "n_scalp_channels": qc["n_scalp_channels"],
                "required19_present_count": qc["required19_present_count"],
                "required19_all_present": qc["required19_all_present"],
                "required19_all_good": qc["required19_all_good"],
                "required19_missing": qc["required19_missing"],
                "required19_bad": qc["required19_bad"],
                "n_nonfinite_channels": qc["n_nonfinite_channels"],
                "n_flatline_channels": qc["n_flatline_channels"],
                "n_clipped_channels": qc["n_clipped_channels"],
                "n_clipped_required19": qc["n_clipped_required19"],
                "scalp_rms_median_uv": qc["scalp_rms_median_uv"],
                "scalp_rms_iqr_uv": qc["scalp_rms_iqr_uv"],
                "scalp_rms_threshold_uv": qc["scalp_rms_threshold_uv"],
                "required19_rms_min_max_uv": qc["required19_rms_min_max_uv"],
                "required19_std_min_uv": qc["required19_std_min_uv"],
                "eeg_json_reference": ref_val,
                "vhdr_channel_reference_fields_all_empty": vhdr_ref_fields_all_empty,
                "units_tsv_ok": ch_meta["units_ok"], "units_vhdr_ok": vhdr_units_ok,
                "eeg_file_size_consistent": eeg_file_size_ok,
                "channel_names_exact_order_header_eq_tsv_eq_mne": bool(vhdr_order == ch_meta["names"] == raw.ch_names),
                "clipping_rule": "rail |x|>=16380 uV or >=3 consecutive identical extreme samples >=1000 uV",
            },
            "synchronization": {
                "events_tsv_scanner_count": int(ev["scanner_scan_start_count"]),
                "events_tsv_total_rows": int(ev["rows_total"]),
                "vmrk_nonsegment_count": len(vmrk_markers),
                "vmrk_positions_exact_match": vmrk_match,
                "mne_annotations_count": len(raw.annotations),
                "mne_annotations_match": ann_match,
                "trigger_validation": trig_val,
                "event_table_consistency": ev_cons,
                "alignment": {k: v for k, v in align.items() if k != "mapping"},
                "alignment_mapping": ({k: v for k, v in align["mapping"].items() if k not in ("saved_volume_indices", "trigger_indices_in_input", "trigger_samples_native_used", "trigger_times_s_used", "target_samples")} if align["mapping_ok"] else {}),
                "dummy_documentation": dummy_doc_p,
                "resampling": rinfo,
                "resampling_mapping": mapping_info,
                "window_construction": wcheck,
                "window_expected_frames": expected_window_frames,
                "resampled_required19_shape": list(data200_19.shape),
                "support": support_public,
            },
            "artifact_diagnostics": {
                "qrs": {k: v for k, v in qrs.items() if k != "retained_samples"},
                "cardiac": cardiac,
                "gradient_harmonic": grad,
                "physio": physio,
                "limits": "descriptive only; no raw/pre-correction reference or neural truth; cannot verify neural preservation; not used for pass/fail or timing offset",
            },
            "fmri_headers": bh,
            "fmri_preprocessing_prerequisites_status": gates["fmri_preprocessing_prerequisites"]["status"],
            "per_pilot_resources": {"wall_seconds": time.time() - wall_p, "cpu_seconds": time.process_time() - cpu_p,
                                    "process_max_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        }
        public_pilots[label] = pub
        public_results["pilots"][label] = pub
        private_detailed["pilots"][label] = {"participant_id_private": sub, "gates": gates, "support_private": support,
                                             "channels_private": {"raw_ch_names": raw.ch_names, "vhdr_order": vhdr_order,
                                                                  "vc": vhdr_ch, "qc": qc},
                                             "triggers_private": {"trigger_samples_native": trig_native.tolist(),
                                                                  "trigger_samples_target": (np.asarray(align["mapping"]["target_samples"]).tolist() if align["mapping_ok"] else [])},
                                             "public_record": pub}
        # cleanup memory
        del raw, raw_sub, raw200, data_uv, data200_all, data200_19, cwl200, ecg200
        print(f"qualified {label}: status={status} hard_fail={hard_fail} provenance_blocked={provenance_blocked} support valid={support['valid_frames_total']} longest={support['longest_contiguous_valid_frames']} B720={support['b720_support_pass']} B360={support['b360_support_pass']}")

    # write private detailed results
    priv_results_path = priv / "receipts" / "qualification_private_results.json"
    priv_results_path.write_text(json.dumps(private_detailed, indent=1))
    os.chmod(priv_results_path, 0o600)
    # public results JSON (strip per-pilot resource? keep)
    public_results["resource_summary"] = {
        "total_wall_seconds": time.time() - t0, "total_cpu_seconds": time.process_time() - cpu0,
        "max_rss_kb": max(rss0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    (HERE / "ICME_R2A_QUALIFICATION_RESULTS.json").write_text(json.dumps(public_results, indent=2, ensure_ascii=False))
    # public QC table
    qc_cols = ["pilot", "technical_status", "native_sfreq_hz", "duration_s", "n_channels_header", "n_channels_tsv",
               "required19_present_count", "required19_all_good", "required19_missing_count", "required19_bad_count",
               "n_nonfinite_channels", "n_flatline_channels", "n_clipped_required19", "scalp_rms_median_uv",
               "scalp_rms_iqr_uv", "scalp_rms_threshold_uv", "required19_rms_min_uv", "required19_rms_max_uv",
               "required19_std_min_uv", "eeg_reference_value", "eeg_reference_gate", "units_tsv_ok", "units_vhdr_ok",
               "events_scanner_count", "events_total_rows", "vmrk_nonsegment_count", "vmrk_positions_exact_match",
               "mne_annotations_match", "trigger_validation_ok", "trigger_jitter_raw_samples", "clock_drift_ppm",
               "cumulative_drift_ms", "nonlinear_timing_residual_ms", "bold_volume_count", "alignment_hypothesis",
               "alignment_mapping_gate", "mapping_residual_max_ms", "dummy_provenance_gate", "resampling_mapping_gate",
               "target_spacing_median_samples", "target_spacing_jitter_max_samples", "window_checked_frames",
               "window_shape_and_finite_ok", "direct_outlier_frames_count", "hrf_convolved_positive_frames_count",
               "contaminated_frames_count", "total_valid_frames", "longest_contiguous_valid_frames",
               "longest_span_start", "longest_span_end", "support_B720_gate", "support_B360_gate",
               "bold_shape", "bold_zooms", "bold_orientation_axcodes", "bold_tr_s", "slice_timing_count",
               "slice_timing_valid", "fieldmap_available", "t1w_present", "pdw_present", "fmri_header_gate",
               "anatomical_header_gate", "fmri_preprocessing_prerequisites_status",
               "qrs_status", "qrs_retained_events", "qrs_retained_bpm", "cardiac_template_rms_uv",
               "cardiac_template_ratio_to_record_rms", "gradient_harmonic_ratio_median", "cwl_to_ecg_abs_corr_median",
               "physio_present", "physio_parse_ok", "physio_duration_s",
               "hard_fail_gates", "provenance_blocked_gates"]
    with open(HERE / "ICME_R2A_TECHNICAL_QC_TABLE.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=qc_cols)
        w.writeheader()
        for label in ["pilot_A", "pilot_B", "pilot_C"]:
            p = public_pilots[label]; e = p["eeg"]; s = p["synchronization"]; h = p["fmri_headers"]; a = p["artifact_diagnostics"]
            sup = s["support"]
            row = {
                "pilot": label, "technical_status": p["technical_status"],
                "native_sfreq_hz": e["native_sfreq_hz"], "duration_s": e["duration_s"],
                "n_channels_header": e["n_channels_header"], "n_channels_tsv": e["n_channels_tsv"],
                "required19_present_count": e["required19_present_count"], "required19_all_good": e["required19_all_good"],
                "required19_missing_count": len(e["required19_missing"]), "required19_bad_count": len(e["required19_bad"]),
                "n_nonfinite_channels": e["n_nonfinite_channels"], "n_flatline_channels": e["n_flatline_channels"],
                "n_clipped_required19": e["n_clipped_required19"], "scalp_rms_median_uv": e["scalp_rms_median_uv"],
                "scalp_rms_iqr_uv": e["scalp_rms_iqr_uv"], "scalp_rms_threshold_uv": e["scalp_rms_threshold_uv"],
                "required19_rms_min_uv": e["required19_rms_min_max_uv"][0], "required19_rms_max_uv": e["required19_rms_min_max_uv"][1],
                "required19_std_min_uv": e["required19_std_min_uv"], "eeg_reference_value": e["eeg_json_reference"],
                "eeg_reference_gate": p["gates"]["eeg_reference_provenance"]["status"],
                "units_tsv_ok": e["units_tsv_ok"], "units_vhdr_ok": e["units_vhdr_ok"],
                "events_scanner_count": s["events_tsv_scanner_count"], "events_total_rows": s["events_tsv_total_rows"],
                "vmrk_nonsegment_count": s["vmrk_nonsegment_count"], "vmrk_positions_exact_match": s["vmrk_positions_exact_match"],
                "mne_annotations_match": s["mne_annotations_match"], "trigger_validation_ok": s["trigger_validation"]["ok"],
                "trigger_jitter_raw_samples": s["trigger_validation"]["jitter_max_raw_samples"],
                "clock_drift_ppm": s["trigger_validation"]["clock_drift_ppm"],
                "cumulative_drift_ms": s["trigger_validation"]["cumulative_clock_drift_ms"],
                "nonlinear_timing_residual_ms": s["trigger_validation"]["nonlinear_timing_residual_max_ms"],
                "bold_volume_count": h["volume_count_header"], "alignment_hypothesis": s["alignment"].get("hypothesis"),
                "alignment_mapping_gate": p["gates"]["alignment_mapping"]["status"],
                "mapping_residual_max_ms": s["alignment_mapping"].get("mapping_residual_ms_max"),
                "dummy_provenance_gate": p["gates"]["dummy_volume_provenance"]["status"],
                "resampling_mapping_gate": p["gates"]["resampling_event_mapping"]["status"],
                "target_spacing_median_samples": s["resampling_mapping"].get("target_spacing_median_samples"),
                "target_spacing_jitter_max_samples": s["resampling_mapping"].get("target_spacing_jitter_max_samples"),
                "window_checked_frames": s["window_construction"]["checked_frames"],
                "window_shape_and_finite_ok": s["window_construction"]["shape_and_finite_ok"],
                "direct_outlier_frames_count": sup["direct_outlier_frame_count"],
                "hrf_convolved_positive_frames_count": sup["hrf_convolved_positive_frame_count"],
                "contaminated_frames_count": sup["contaminated_frame_count"],
                "total_valid_frames": sup["valid_frames_total"],
                "longest_contiguous_valid_frames": sup["longest_contiguous_valid_frames"],
                "longest_span_start": (sup["longest_span_inclusive"][0] if sup.get("longest_span_inclusive") else None),
                "longest_span_end": (sup["longest_span_inclusive"][1] if sup.get("longest_span_inclusive") else None),
                "support_B720_gate": p["gates"]["support_B720"]["status"],
                "support_B360_gate": p["gates"]["support_B360"]["status"],
                "bold_shape": "x".join(str(x) for x in h["bold_shape"]), "bold_zooms": "x".join(str(x) for x in h["bold_zooms"]),
                "bold_orientation_axcodes": "".join(h["bold_orientation_axcodes"]), "bold_tr_s": h["tr_sidecar_s"],
                "slice_timing_count": h["slice_timing_count"], "slice_timing_valid": h["slice_timing_present_and_valid"],
                "fieldmap_available": h["fieldmap_available"], "t1w_present": h["t1w_present"], "pdw_present": h["pdw_present"],
                "fmri_header_gate": p["gates"]["fmri_header_geometry"]["status"],
                "anatomical_header_gate": p["gates"]["anatomical_headers"]["status"],
                "fmri_preprocessing_prerequisites_status": p["fmri_preprocessing_prerequisites_status"],
                "qrs_status": a["qrs"].get("status"), "qrs_retained_events": a["qrs"].get("retained_events"),
                "qrs_retained_bpm": a["qrs"].get("retained_pulse_bpm"),
                "cardiac_template_rms_uv": a["cardiac"].get("eeg19_cardiac_template_rms_uv"),
                "cardiac_template_ratio_to_record_rms": a["cardiac"].get("eeg19_cardiac_template_ratio_to_record_rms"),
                "gradient_harmonic_ratio_median": a["gradient_harmonic"].get("eeg19_median_harmonic_to_background_ratio"),
                "cwl_to_ecg_abs_corr_median": a["cardiac"].get("cwl_to_ecg_abs_corr_median"),
                "physio_present": a["physio"].get("present"), "physio_parse_ok": a["physio"].get("parse_ok"),
                "physio_duration_s": a["physio"].get("duration_s"),
                "hard_fail_gates": ";".join(p["hard_fail_gates"]),
                "provenance_blocked_gates": ";".join(p["provenance_blocked_gates"]),
            }
            w.writerow(row)
    # support/eligibility table B720/B360
    sup_cols = ["pilot", "budget", "support_requirement_frames", "N3_frames", "N6_frames", "N9_frames",
                "total_valid_frames", "longest_contiguous_valid_frames", "longest_span_start", "longest_span_end",
                "eligible_budget_contiguous_and_total", "eligible_N3", "eligible_N6", "eligible_N9",
                "first_possible_valid_index", "last_possible_valid_index", "max_possible_support_frames",
                "direct_outlier_frames_count", "contaminated_frames_count", "support_gate_status"]
    with open(HERE / "ICME_R2A_SUPPORT_ELIGIBILITY.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sup_cols)
        w.writeheader()
        for label in ["pilot_A", "pilot_B", "pilot_C"]:
            p = public_pilots[label]; s = p["synchronization"]["support"]
            for budget, thr_key, gate_name in [("B720", "support_requirement_frames", "support_B720"), ("B360", "support_requirement_frames", "support_B360")]:
                arms = CFG["contract"]["support"][budget]
                thr = arms["support_requirement_contiguous_frames"]
                ell = s["longest_contiguous_valid_frames"]; tot = s["valid_frames_total"]
                elig_budget = bool(ell >= thr and tot >= thr)
                row = {
                    "pilot": label, "budget": budget, "support_requirement_frames": thr,
                    "N3_frames": arms["N3_frames"], "N6_frames": arms["N6_frames"], "N9_frames": arms["N9_frames"],
                    "total_valid_frames": tot, "longest_contiguous_valid_frames": ell,
                    "longest_span_start": (s["longest_span_inclusive"][0] if s.get("longest_span_inclusive") else None),
                    "longest_span_end": (s["longest_span_inclusive"][1] if s.get("longest_span_inclusive") else None),
                    "eligible_budget_contiguous_and_total": elig_budget,
                    "eligible_N3": bool(ell >= arms["N3_frames"] and tot >= arms["N3_frames"]),
                    "eligible_N6": bool(ell >= arms["N6_frames"] and tot >= arms["N6_frames"]),
                    "eligible_N9": bool(ell >= arms["N9_frames"] and tot >= arms["N9_frames"]),
                    "first_possible_valid_index": s.get("first_possible_valid_index"),
                    "last_possible_valid_index": s.get("last_possible_valid_index"),
                    "max_possible_support_frames": s.get("max_possible_support_frames"),
                    "direct_outlier_frames_count": s.get("direct_outlier_frame_count"),
                    "contaminated_frames_count": s.get("contaminated_frame_count"),
                    "support_gate_status": p["gates"][gate_name]["status"],
                }
                w.writerow(row)
    # brief private resource log append
    with open(priv / "logs" / "qualification_resources.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"stage": "qualification", "wall_seconds": time.time() - t0,
                            "cpu_seconds": time.process_time() - cpu0,
                            "max_rss_kb": max(rss0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}) + "\n")
        os.chmod(priv / "logs" / "qualification_resources.jsonl", 0o600)
    print(json.dumps({"status": {k: public_pilots[k]["technical_status"] for k in public_pilots},
                      "wall_seconds": round(time.time() - t0, 3), "cpu_seconds": round(time.process_time() - cpu0, 3)}, indent=1))


if __name__ == "__main__":
    main()
