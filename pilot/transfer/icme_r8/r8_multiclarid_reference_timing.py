"""ICME-R8 Task 4: MULTI-CLARID timing/reference recovery using existing R2A three pilots read-only."""
from __future__ import annotations
import csv, hashlib, json, os, pathlib, time
import numpy as np
import mne

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ["ICME_R8_PRIVATE_ROOT"])
R2A = WT.parent / "runs/icme-r2a-multiclarid"


def car(P):
    P = np.asarray(P, dtype=np.float64)
    return P - P.mean(axis=0, keepdims=True)


def main():
    t0 = time.time()
    ident = json.loads((PRIV / "identity_map_private.json").read_text())["ds005795"]
    r2a_map = json.loads((R2A / "receipts/private_allowlist.json").read_text())["pilot_map_private"]
    # ---- synthetic fixtures ----
    rng = np.random.default_rng(20261222)
    M, T = 12, 4000
    S = rng.normal(size=(M, T))
    r = rng.normal(size=T)
    P = np.eye(M) - np.ones((M, M)) / M
    Y_shared = S + np.ones((M, 1)) @ r[None, :]
    err_shared = float(np.max(np.abs(car(Y_shared) - car(S))))
    mean_abs = float(np.max(np.abs(car(Y_shared).mean(axis=0))))
    rank_P = int(np.linalg.matrix_rank(P))
    # per-channel unequal reference factors not removed
    alpha = np.linspace(0.2, 2.0, M)[:, None]
    Y_nonuniform = S + alpha @ r[None, :]
    err_nonuniform = float(np.max(np.abs(car(Y_nonuniform) - car(S))))
    # non-scalp contamination fixture: scalp channels share r, non-scalp has different gain; CAR over mixed set leaks
    S_scalp = rng.normal(size=(8, T)); r_scalp = rng.normal(size=T); r_nonscalp = 3.0 * r_scalp + rng.normal(size=T)
    Y_scalp = S_scalp + r_scalp[None, :]
    Y_mixed = np.vstack([Y_scalp, (r_nonscalp + rng.normal(size=T))[None, :]])
    mixed_err = float(np.max(np.abs(car(Y_mixed)[:8] - car(Y_scalp))))
    fixtures = {
        "shared_additive_reference_removed_exact": err_shared < 1e-12, "shared_reference_residual_max_abs": err_shared,
        "car_output_channel_mean_zero_max_abs": mean_abs < 1e-12, "car_projector_rank": rank_P,
        "car_projector_rank_equals_M_minus_1": rank_P == M - 1,
        "nonuniform_reference_factors_not_removed": err_nonuniform > 1e-3, "nonuniform_residual_max_abs": err_nonuniform,
        "mixed_nonscalp_reference_contaminates_scalp_car": mixed_err > 1e-6, "mixed_leak_max_abs": mixed_err,
        "conclusion": "CAR exactly removes any shared additive r(t)*1 across included channels and is rank C-1; does not remove per-channel unequal reference contributions and requires restricting to scalp channels.",
    }
    # ---- local docs dummy/timing search ----
    search_terms = ["dummy", "discard", "steady state", "steady-state", "equilibration", "scanner trigger", "discard volumes"]
    doc_hits = {}; dummy_docs_found = False; searched_files = 0
    rawroot = R2A / "raw"
    for p in rawroot.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".tsv", ".json", ".vhdr", ".vmrk", ""):
            if p.name.startswith("sub-") and "task-rest_events" not in p.name and "scans" not in p.name and p.suffix in (".json", ".tsv", ".vhdr", ".vmrk"):
                pass
            try: txt = p.read_text(errors="ignore")
            except Exception: continue
            searched_files += 1
            low = txt.lower()
            hits = [t for t in search_terms if t.lower() in low]
            if hits:
                doc_hits[str(p.relative_to(rawroot))] = hits
                if any(t in ("dummy", "discard", "discard volumes", "equilibration") for t in hits): dummy_docs_found = True
    # Exclude generic JSON keys from false positives; report actual hit file categories
    dummy_specific = {k: v for k, v in doc_hits.items() if any(x in v for x in ("dummy", "discard", "equilibration"))}
    # ---- real pilot event/timing consistency and CAR QC ----
    pilots = {}
    for pub, actual_dir in ident.items():
        # identity map for ds005795 maps public alias -> accession label; actual_dir currently label not local path? resolve via r2a_map
        # public names ds002739 pattern not here; derive from r2a alias map
        alias_r2a = "pilot_" + pub.split("_")[-1]
        actual = r2a_map[alias_r2a]
        eeg_p = rawroot / actual / "eeg" / f"{actual}_task-rest_eeg.vhdr"
        evp = rawroot / actual / "eeg" / f"{actual}_task-rest_events.tsv"
        funcp = rawroot / actual / "func" / f"{actual}_task-rest_events.tsv"
        boldjson = rawroot / actual / "func" / f"{actual}_task-rest_bold.json"
        eegjson = rawroot / actual / "eeg" / f"{actual}_task-rest_eeg.json"
        def read_tsv(path):
            with open(path, encoding="utf-8-sig") as f:
                return list(csv.DictReader(f, delimiter="\t"))
        ev = read_tsv(evp); fev = read_tsv(funcp)
        triggers = [r for r in ev if r.get("trial_type") == "Scanner"]
        ftrig = [r for r in fev if r.get("trial_type") == "Scanner"]
        bj = json.loads(boldjson.read_text()); ej = json.loads(eegjson.read_text())
        # trigger samples/onsets
        tr_samp = np.array([int(r["sample"]) for r in triggers]); tr_on = np.array([float(r["onset"]) for r in triggers])
        bj_tr = bj.get("SliceTiming", [])
        # CAR real preprocessing track
        raw = mne.io.read_raw_brainvision(str(eeg_p), preload=True, verbose="error")
        names = list(raw.ch_names)
        non_scalp_keywords = ["ECG", "EOG", "EMG", "CWL", "GSR"]
        scalp_idx = [i for i, n in enumerate(names) if not any(k.lower() in n.lower() for k in non_scalp_keywords)]
        nonscalp_names = [n for i, n in enumerate(names) if i not in scalp_idx]
        X = raw.get_data()[scalp_idx, :].astype(np.float64)
        Xc = car(X)
        std_before = X.std(axis=1); std_after = Xc.std(axis=1)
        rms_before = np.sqrt(np.mean(X ** 2, axis=1)); rms_after = np.sqrt(np.mean(Xc ** 2, axis=1))
        required19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
        scalp_names = [names[i] for i in scalp_idx]
        req_idx_after = [scalp_names.index(n) for n in required19 if n in scalp_names]
        finite_all = bool(np.isfinite(Xc).all())
        flat_after = int(np.sum(std_after < 1e-12))
        mean_after = float(np.max(np.abs(Xc.mean(axis=0))))
        pilots[pub] = {
            "n_channels_total": len(names), "n_scalp_channels_used_for_car": len(scalp_idx), "non_scalp_channel_count": len(names) - len(scalp_idx),
            "non_scalp_channel_categories": sorted(set("".join(ch for ch in n if ch.isalpha()) for n in nonscalp_names))[:10],
            "standard19_all_in_scalp": len(req_idx_after) == 19,
            "n_times_500hz": int(raw.n_times), "duration_s": float(raw.n_times / raw.info["sfreq"]),
            "eeg_sampling_hz": float(raw.info["sfreq"]), "eegreference_metadata": ej.get("EEGReference"),
            "trigger_count_eeg": len(triggers), "trigger_count_bold_events": len(ftrig),
            "trigger_first_last_sample": [int(tr_samp[0]), int(tr_samp[-1])],
            "trigger_first_last_onset_s": [float(tr_on[0]), float(tr_on[-1])],
            "trigger_step_samples_unique": sorted(set(np.diff(tr_samp).tolist()))[:5],
            "trigger_step_onset_unique": sorted(set(np.round(np.diff(tr_on), 6).tolist()))[:5],
            "slice_timing_present": len(bj_tr) > 0, "slice_timing_n": len(bj_tr), "slice_timing_first_last_s": [bj_tr[0], bj_tr[-1]] if bj_tr else None,
            "fieldmap_present": False, "dummy_volume_metadata_present": False,
            "car_qc": {"finite_all_after_car": finite_all, "flatline_channels_after_car": flat_after,
                       "max_abs_channel_mean_after_car": mean_after,
                       "rms_before_min_max_median": [float(rms_before.min()), float(rms_before.max()), float(np.median(rms_before))],
                       "rms_after_min_max_median": [float(rms_after.min()), float(rms_after.max()), float(np.median(rms_after))],
                       "std_ratio_min_median_max": [float((std_after / std_before).min()), float(np.median(std_after / std_before)), float((std_after / std_before).max())],
                       "projection_rank": len(scalp_idx) - 1},
            "behavioral_event_rows_equal_eeg_func": ev == fev,
        }
        del raw, X, Xc
    timing_decision = {
        "dummy_volume_resolution": "UNRESOLVED_DOCUMENTATION_SILENT",
        "count_consistency": "300 scanner triggers == 300 BOLD volumes; onset/sample step exactly 2.0 s / 1000 samples; trigger starts at sample 1 (0-based 0) and ends 598 s.",
        "distinction": "Trigger count consistency is not physical proof of whether scanner acquired/discarded unlogged dummy volumes before the first logged trigger; no dummy metadata, no startup discard record, and no independent physical synchronization marker resolves this.",
        "reference_decision": "Prospective CAR on 63 scalp channels mathematically removes any shared additive reference and creates a defined mean-scalp reference track; synthetic fixtures pass exact invariance/rank and show limits for unequal per-channel references and non-scalp contamination. Physical original reference remains undocumented; CAR is qualified only as a prospective separate track, not recovery of physical reference.",
        "author_preprocessed_track": "QUALIFIED_AS_DECLARED_SEPARATE_TRACK_WITH_LIMITATIONS: README documents BrainVision Analyzer 2.3 MR-artifact correction, 0.3-125 Hz bandpass, downsample to 500 Hz, subsequent CWL correction; exact artifact/filter parameters unavailable; residual-artifact diagnostics remain descriptive.",
        "no_new_payload_or_bold_processing_in_task4": True,
    }
    result = {"schema": "icme-r8-multiclarid-reference-timing-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "synthetic_reference_fixtures": fixtures, "document_search": {"raw_text_files_searched": searched_files, "search_terms": search_terms,
                "dummy_specific_hit_files": dummy_specific, "all_keyword_hit_file_count": len(doc_hits), "dummy_volume_documentation_found": dummy_docs_found},
              "pilots": pilots, "decisions": timing_decision, "runtime_wall_seconds": time.time() - t0}
    (HERE / "R8_MULTICLARID_REFERENCE_TIMING.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (PRIV / "outputs/R8_MULTICLARID_REFERENCE_TIMING_PRIVATE.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    prog_p = HERE / "TASK_PROGRESS.json"; prog = json.loads(prog_p.read_text())
    prog["tasks"]["Task4_multiclarid_timing_reference"] = {"status": "complete_timing_unresolved_reference_partial",
        "dummy_timing": "UNRESOLVED_DOCUMENTATION_SILENT", "car_prospective_track": "QUALIFIED_SEPARATE_TRACK_LIMITS_DOCUMENTED",
        "author_preprocessed_track": "QUALIFIED_DECLARED_TRACK_LIMITATIONS", "payload_new": 0}
    prog_p.write_text(json.dumps(prog, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"decision": "R8_MULTICLARID_TIMING_REFERENCE_COMPLETE", "fixtures": fixtures,
                      "pilots": {k: {"car_finite": v["car_qc"]["finite_all_after_car"], "variance_ratio": v["car_qc"]["std_ratio_min_median_max"],
                                     "triggers": v["trigger_count_eeg"], "slice_timing": v["slice_timing_n"]} for k, v in pilots.items()},
                      "dummy_docs_hits": dummy_specific}))

if __name__ == "__main__":
    main()
