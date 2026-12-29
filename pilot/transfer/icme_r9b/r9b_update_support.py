#!/usr/bin/env python3
"""ICME-R9B versioned implementation repair: recompute support QC masks from
Stage A outputs after direct raw->200Hz trigger mapping fix, updating private
spatial metrics/caches and public pilot summaries without rerunning frozen
motion/registration/ROI transforms (which do not depend on trigger grid).
"""
from __future__ import annotations
import collections, json, os, pathlib, time
import numpy as np
from nilearn.glm.first_level import spm_hrf

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", WT.parent / "runs/icme-r9b-internal"))


def longest_true(mask):
    mask = np.asarray(mask, bool); best = 0; cur = 0; span = None; st = None
    for k, v in enumerate(mask):
        if v:
            if cur == 0: st = k
            cur += 1
            if cur > best: best = cur; span = (st, k)
        else:
            cur = 0
    return int(best), (list(span) if span else None), int(mask.sum())


def support_record(valid):
    longest, span, total = longest_true(valid)
    return {"n_frames_total": int(len(valid)), "valid_frames_total": total,
            "longest_contiguous_valid_frames": int(longest),
            "longest_contiguous_valid_span_inclusive": span,
            "valid_frame_indices": [int(i) for i in np.where(valid)[0]],
            "B360": {"N3_120": bool(longest >= 120), "N6_60": bool(longest >= 60), "N9_40": bool(longest >= 40)},
            "B720": {"N3_240": bool(longest >= 240), "N6_120": bool(longest >= 120), "N9_80": bool(longest >= 80)}}


def compute_support(alias):
    eeg_dir = PRIV / "outputs/eeg" / alias
    eeg_npz = np.load(str(eeg_dir / "eeg_processed_private.npz"))
    eeg_metrics = json.loads((eeg_dir / "eeg_stage_metrics_private.json").read_text())
    eeg15 = eeg_npz["eeg15_uv"].astype(np.float64)
    triggers = eeg_npz["triggers200"].astype(np.int64)
    nvol = len(triggers)
    sample_rms = np.sqrt(np.mean(eeg15 ** 2, axis=0))
    frame_amp = np.full(nvol, np.nan); defined = np.zeros(nvol, bool)
    for k in range(nvol):
        st = int(triggers[k]); en = st + 400
        if st >= 0 and en <= sample_rms.shape[0]:
            frame_amp[k] = float(np.mean(sample_rms[st:en])); defined[k] = True
    vals = frame_amp[defined]
    thr = float(np.median(vals) + 6.0 * (np.percentile(vals, 75) - np.percentile(vals, 25))) if len(vals) else None
    direct = np.zeros(nvol, bool)
    if thr is not None:
        direct[defined] = vals > thr
    h = np.asarray(spm_hrf(t_r=2.0, oversampling=50, time_length=32.0, onset=0.0), float)
    nb = len(h) // 50; htr = h[:nb * 50].reshape(nb, 50).sum(axis=1); htr = htr / htr.sum()
    conv = np.convolve(direct.astype(float), htr)[:nvol]
    contaminated = direct | (conv > 0)
    contam_intervals = []
    for j in np.where(contaminated)[0]:
        st = int(triggers[j]); en = st + 400
        if st >= 0 and en <= eeg15.shape[1]:
            contam_intervals.append((st, en))
    reasons = [collections.Counter() for _ in range(nvol)]
    valid = np.zeros(nvol, bool)
    sync_ok = bool(eeg_metrics["sync"]["sync_gate_pass"])
    ch_good = bool(eeg_metrics["channel_qc"]["required19_good"])
    task_ok = bool(eeg_metrics["task_timing"]["pass"])
    n_samples = eeg15.shape[1]
    for k in range(nvol):
        idx_k = int(triggers[k]); start = idx_k - 3200; ok = True
        if not sync_ok or not task_ok:
            ok = False; reasons[k]["sync_or_task_timing_fail"] += 1
        if start < 0 or idx_k < 0 or idx_k + 400 > n_samples:
            ok = False; reasons[k]["outside_run_or_insufficient_16s_history"] += 1
        if contam_intervals:
            if any(not (idx_k <= a or start >= b) for a, b in contam_intervals):
                ok = False; reasons[k]["contaminated_history_overlap"] += 1
            if any(not (idx_k + 400 <= a or idx_k >= b) for a, b in contam_intervals):
                ok = False; reasons[k]["contaminated_target_overlap"] += 1
        if bool(contaminated[k]):
            ok = False; reasons[k]["target_frame_contaminated"] += 1
        if not ch_good:
            ok = False; reasons[k]["channel_qc_fail"] += 1
        valid[k] = bool(ok)
    frame_fix = eeg_npz["frame_fixation_only"].astype(bool)
    hist_fix = eeg_npz["hist_fixation_only"].astype(bool)
    s1_valid = valid & frame_fix & hist_fix
    sp_primary = support_record(valid); sp_s1 = support_record(s1_valid)
    sp_primary["invalid_frames_by_reason"] = {kk: int(sum(c[kk] for c in reasons)) for kk in sorted({kk for c in reasons for kk in c})}
    support_qc = {"schema": "r9b-support-qc-v1", "frame_rms_threshold_uv": thr, "n_defined_frames": int(defined.sum()),
                  "frame_rms_min_median_max_uv": [float(np.min(vals)), float(np.median(vals)), float(np.max(vals))] if len(vals) else None,
                  "direct_outlier_frames_count": int(direct.sum()), "direct_outlier_frame_indices": [int(i) for i in np.where(direct)[0]],
                  "hrf_positive_frames_count": int((conv > 0).sum()), "contaminated_frames_count": int(contaminated.sum()),
                  "contaminated_frame_indices": [int(i) for i in np.where(contaminated)[0]],
                  "hrf_tr_len": int(len(htr)), "primary": sp_primary, "s1_fixation_only": sp_s1}
    return support_qc, valid, s1_valid, contaminated, direct, frame_amp, triggers, eeg_npz, eeg_metrics


def main():
    sel = json.loads((PRIV / "selected_manifest_private.json").read_text())
    cmap_p = PRIV / "cohort_alias_map_private.json"
    aliases = list(sel["pilot_public_to_actual_private"].keys())
    if cmap_p.exists():
        cm = json.loads(cmap_p.read_text())
        aliases += sorted(cm.get("remaining_private", {}).keys())
    fb_p = PRIV / "fallback_manifest_private.json"
    if fb_p.exists():
        aliases += sorted(json.loads(fb_p.read_text()).get("fallback_runs", {}).keys())
    changed = 0
    for alias in aliases:
        sp_p = PRIV / "outputs/spatial" / alias / "spatial_metrics_private.json"
        if not sp_p.exists():
            print("SKIP_MISSING", alias); continue
        sup, valid, s1_valid, contaminated, direct, frame_amp, triggers, eeg_npz, eeg_metrics = compute_support(alias)
        sp = json.loads(sp_p.read_text())
        sp["support_qc"] = sup
        neurl_m = eeg_metrics["neural_integrity"]
        grad_m = eeg_metrics["raw_vs_derivative_descriptive"]["gradient_template_ratio_derivative_1_15"]["ratio"]
        qrs_m = eeg_metrics["cardiac_residual"]["derivative_over_raw_template_ratio"]
        eeg_all = bool(eeg_metrics["sync"]["sync_gate_pass"] and eeg_metrics["marker_all_ok"]
                       and eeg_metrics["channel_qc"]["required19_good"] and eeg_metrics["task_timing"]["pass"]
                       and 1.0 <= neurl_m["derivative_unfiltered_std_uv_median"] <= 500.0 and neurl_m["all_bands_positive_finite"]
                       and 0.0 < neurl_m["alpha_fraction_unfiltered"] < 1.0 and grad_m <= 0.10
                       and qrs_m is not None and qrs_m <= 0.30)
        all_pass = bool(sp["motion_qc"]["all_pass"] and sp["registration_qc"]["all_pass"]
                        and sp["roi_metrics"] is not None and sp["independent_ls_recompute"] is not None
                        and sp["independent_ls_recompute"]["status"] == "verified"
                        and sup["primary"]["B360"]["N3_120"] and eeg_all)
        sp["all_pass"] = all_pass
        sp["support_repair_note"] = "direct raw-vmrk->200Hz trigger mapping repair; motion/registration/ROI unchanged"
        sp_p.write_text(json.dumps(sp, indent=1, sort_keys=True) + "\n")
        cache = PRIV / "analysis_ready" / alias
        np.savez_compressed(str(cache / "support_masks_private.npz"), valid=valid, s1_valid=s1_valid,
                            contaminated=contaminated, direct=direct, frame_amp=frame_amp,
                            triggers200=triggers, frame_probe=eeg_npz["frame_probe"], frame_response=eeg_npz["frame_response"],
                            frame_transition=eeg_npz["frame_transition"], frame_fixation_only=eeg_npz["frame_fixation_only"],
                            hist_fixation_only=eeg_npz["hist_fixation_only"])
        if alias.startswith("ds007216_pilot_"):
            pub_p = HERE / "pilot_results" / f"SPATIAL_STAGE_{alias}.json"
            pub = json.loads(pub_p.read_text())
            pub["support_primary"] = {k: sup["primary"][k] for k in ["valid_frames_total", "longest_contiguous_valid_frames", "longest_contiguous_valid_span_inclusive", "B360", "B720", "invalid_frames_by_reason"]}
            pub["support_s1_fixation_only"] = {k: sup["s1_fixation_only"][k] for k in ["valid_frames_total", "longest_contiguous_valid_frames", "longest_contiguous_valid_span_inclusive", "B360", "B720"]}
            pub["direct_outlier_frames"] = sup["direct_outlier_frames_count"]
            pub["contaminated_frames"] = sup["contaminated_frames_count"]
            pub["all_pass"] = all_pass
            pub_p.write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
        changed += 1
        print("SUPPORT_UPDATED", alias, "sync", eeg_metrics["sync"]["sync_gate_pass"], "pass", all_pass,
              "longest", sup["primary"]["longest_contiguous_valid_frames"], "s1", sup["s1_fixation_only"]["longest_contiguous_valid_frames"], flush=True)
    print(json.dumps({"updated": changed, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))


if __name__ == "__main__":
    main()
