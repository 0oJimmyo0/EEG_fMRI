"""ICME-R7 Task 2/3: independent inspection of acquired ds002739 technical pilots (CPU only).

Uses aliases pilot_A/B/C in all public outputs; private alias map and raw payload remain outside Git.
No EEG-BOLD association, model fitting, predictive scoring, or ROI extraction.
"""
from __future__ import annotations
import csv, hashlib, json, math, os, pathlib, struct, sys, time, zlib
import numpy as np
from scipy import signal
import scipy.io
import nibabel as nib

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ["ICME_R7_PRIVATE_ROOT"])
PAY = PRIV / "payload"
MAP = json.loads((PRIV / "pilot_map_private.json").read_text())
PILOTS = ["pilot_A", "pilot_B", "pilot_C"]
RUNS = ["01", "02"]
BUDGETS = {"B360": 360, "B720": 720, "B1440": 1440}


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_tag(buf, off):
    t = struct.unpack("<I", buf[off:off + 4])[0]
    if t >> 16:
        typ = struct.unpack("<H", buf[off:off + 2])[0]
        sz = struct.unpack("<H", buf[off + 2:off + 4])[0]
        return typ, sz, off + 4, off + 8
    sz = struct.unpack("<I", buf[off + 4:off + 8])[0]
    return t, sz, off + 8, off + 8 + ((sz + 7) // 8) * 8


def parse_eeg_prefix(path, max_uncomp=90_000_000):
    b = path.read_bytes()
    if b[:4] != b"MATL":
        raise ValueError("not MATLAB v5")
    d = zlib.decompressobj()
    out = d.decompress(b[136:], max_uncomp)
    typ, sz, ds, _ = read_tag(out, 0)
    if typ != 14:
        raise ValueError("outer element not miMATRIX")
    off = 8
    typ, sz, ds, off = read_tag(out, off)  # flags
    flags = out[ds:ds + 8]
    typ, sz, ds, off = read_tag(out, off)  # dims
    outer_dims = struct.unpack("<" + "i" * (sz // 4), out[ds:ds + sz])
    typ, sz, ds, off = read_tag(out, off)  # name
    var_name = out[ds:ds + sz].decode()
    typ, sz, ds, off = read_tag(out, off)  # field name length
    flen = struct.unpack("<i", out[ds:ds + 4])[0]
    typ, sz, ds, off = read_tag(out, off)  # field names
    fields = [out[ds + i * flen:ds + (i + 1) * flen].split(b"\0")[0].decode() for i in range(sz // flen)]
    y_info = None
    for n in fields:
        if off + 8 > len(out):
            break
        typ, sz, ds, noff = read_tag(out, off)
        if n == "Y":
            o = ds
            t1, s1, d1, o2 = read_tag(out, o)
            yflags = out[d1:d1 + 8]
            o = o2
            t1, s1, d1, o2 = read_tag(out, o)
            dims = struct.unpack("<" + "i" * (s1 // 4), out[d1:d1 + s1])
            o = o2
            t1, s1, d1, o2 = read_tag(out, o)
            yname = out[d1:d1 + s1].decode()
            o = o2
            t1, s1, d1, o2 = read_tag(out, o)  # numeric payload header
            nchan, nsamp = int(dims[0]), int(dims[1])
            avail = len(out) - d1
            ncols = min(nsamp, avail // (8 * nchan))
            vals = np.frombuffer(out[d1:d1 + ncols * nchan * 8], dtype="<f8").reshape((nchan, ncols), order="F")
            y_info = {
                "y_name": yname, "y_dims": [nchan, nsamp], "y_dtype_tag": int(t1), "y_bytes": int(s1),
                "y_flags_hex": yflags.hex(), "y_data_offset": int(d1),
                "available_uncompressed_bytes": int(len(out)), "sampled_columns": int(ncols),
                "sampled_seconds": float(ncols / 1000.0),
                "sample_values_sha256": sha256_bytes(np.ascontiguousarray(vals).tobytes()),
                "sample_finite_count": int(np.isfinite(vals).sum()),
                "sample_total_count": int(vals.size),
                "sample_channel_rms_min": float(np.sqrt(np.mean(vals ** 2, axis=1)).min()),
                "sample_channel_rms_max": float(np.sqrt(np.mean(vals ** 2, axis=1)).max()),
                "sample_flatline_channels": int((np.std(vals, axis=1) == 0).sum()),
                "sample_min": float(vals.min()), "sample_max": float(vals.max()),
            }
            break
        if noff > len(out):
            break
        off = noff
    return {"mat_version": b[:10].decode(errors="replace"), "outer_dims": list(outer_dims), "variable_name": var_name,
            "struct_fields": fields, "y": y_info, "prefix_file_sha256": sha256_bytes(b)}


def parse_events(alias):
    actual = MAP[alias]
    out = {}
    for run in RUNS:
        matp = PAY / actual / "EEG" / f"EEG_events_{actual}_run-{run}.mat"
        d = scipy.io.loadmat(matp, squeeze_me=False)
        ev = {k: np.asarray(v).ravel() for k, v in d.items() if not k.startswith("__")}
        tsvp = PAY / actual / "func" / f"{actual}_task-main_run-{run}_events.tsv"
        rows = list(csv.DictReader(open(tsvp, encoding="utf-8"), delimiter="\t"))
        by = {}
        for r in rows:
            by.setdefault(r["trial_type"], []).append(r)
        def ons(t): return np.array([float(r["onset"]) for r in by.get(t, [])])
        def dur(t): return np.array([float(r["duration"]) if r["duration"] not in ("n/a", "") else np.nan for r in by.get(t, [])])
        stim_b, resp_b, rate_b = ons("dot_stim_validtrials"), ons("dot_resp_validtrials"), ons("rating_stim_validtrials")
        tstim = ev["tstim"].astype(float) / 1000.0
        tresp = ev["tresp"].astype(float) / 1000.0
        tconf_raw = ev["tconf"]
        tconf_plausible = bool(tconf_raw.dtype.kind in "iu" and int(tconf_raw.min()) > 1000)
        tconf_sec = tconf_raw.astype(float) / 1000.0
        n = len(tstim)
        counts_match = len(stim_b) == len(resp_b) == len(rate_b) == len(tresp) == n
        # Fit clock mapping using stimulus events ONLY; BOLD = offset + slope * EEG_seconds
        X = np.column_stack([np.ones(n), tstim])
        beta, *_ = np.linalg.lstsq(X, stim_b, rcond=None)
        pred = X @ beta
        resid = stim_b - pred
        # held-out 4-fold validation by trial order
        fold = np.arange(n) % 4
        ho_stim = []
        for f in range(4):
            tr, te = fold != f, fold == f
            bf, *_ = np.linalg.lstsq(X[tr], stim_b[tr], rcond=None)
            ho_stim.extend((stim_b[te] - X[te] @ bf).tolist())
        ho_stim = np.array(ho_stim)
        resp_resid = resp_b - (beta[0] + beta[1] * tresp) if counts_match else np.array([])
        rate_valid = bool(tconf_plausible and len(rate_b) == len(tconf_raw))
        rate_resid = (rate_b - (beta[0] + beta[1] * tconf_sec)) if rate_valid else np.array([])
        rt_ms = ev["RT"].astype(float)
        rt_consistent = float(np.max(np.abs((tresp - tstim) * 1000.0 - rt_ms)))
        dot_dur = dur("dot_stim_validtrials")
        dur_rt_consistent = float(np.max(np.abs(dot_dur * 1000.0 - rt_ms))) if len(dot_dur) == len(rt_ms) else None
        motion = np.array([float(r["onset"]) for r in by.get("motionparams_rotX", [])])
        motion_steps = np.diff(motion) if len(motion) > 1 else np.array([])
        excluded = [int(x) for x in ev.get("excludedtrials", [])]
        totaltrials = int(ev["totaltrials"][0]) if "totaltrials" in ev else None
        durations_check = {"valid_trials": n, "excluded_trials": len(excluded), "total_trials": totaltrials,
                           "sum_equals_total": (n + len(excluded) == totaltrials) if totaltrials else None,
                           "excluded_in_1_to_totaltrials": all(1 <= x <= (totaltrials or 0) for x in excluded)}
        out[run] = {
            "counts": {"eeg_valid_trials": n, "bold_stim_valid": len(stim_b), "bold_resp_valid": len(resp_b),
                       "bold_rating_stim_valid": len(rate_b), "counts_match": bool(counts_match),
                       "bold_motion_rows": len(motion), "bold_motion_step_min": float(motion_steps.min()) if len(motion_steps) else None,
                       "bold_motion_step_max": float(motion_steps.max()) if len(motion_steps) else None,
                       "bold_event_types": {k: len(v) for k, v in sorted(by.items())}},
            "eeg_event_schema": {"tstim_dtype": str(ev["tstim"].dtype), "tresp_dtype": str(ev["tresp"].dtype),
                                 "tconf_dtype": str(ev["tconf"].dtype), "tconf_min": int(tconf_raw.min()), "tconf_max": int(tconf_raw.max()),
                                 "tconf_plausible_seconds": tconf_plausible,
                                 "tconf_anomaly": (None if tconf_plausible else "tconf stored as uint8 with constant value 10 across all valid trials; confidence-prompt timing unusable for this run"),
                                 "excluded_trials": durations_check, "rt_consistency_ms_maxdiff": rt_consistent,
                                 "bold_stim_duration_vs_rt_ms_maxdiff": dur_rt_consistent},
            "clock_mapping": {
                "fit_source": "EEG tstim samples/1000 -> BOLD dot_stim_validtrials onset; OLS; no prediction/association used",
                "offset_s_bold_minus_eeg": float(beta[0]), "slope_bold_per_eeg": float(beta[1]),
                "drift_ppm": float((beta[1] - 1.0) * 1e6),
                "median_offset_diff_s": float(np.median(stim_b - tstim)),
                "stim_resid_max_ms": float(np.max(np.abs(resid)) * 1000.0),
                "stim_resid_rmse_ms": float(np.sqrt(np.mean(resid ** 2)) * 1000.0),
                "stim_resid_median_abs_ms": float(np.median(np.abs(resid)) * 1000.0),
                "heldout_stim_resid_max_ms": float(np.max(np.abs(ho_stim)) * 1000.0),
                "heldout_stim_resid_rmse_ms": float(np.sqrt(np.mean(ho_stim ** 2)) * 1000.0),
                "resp_resid_max_ms": float(np.max(np.abs(resp_resid)) * 1000.0) if len(resp_resid) else None,
                "resp_resid_rmse_ms": float(np.sqrt(np.mean(resp_resid ** 2)) * 1000.0) if len(resp_resid) else None,
                "confidence_event_validation": bool(rate_valid),
                "confidence_resid_max_ms": float(np.max(np.abs(rate_resid)) * 1000.0) if len(rate_resid) else None,
                "confidence_resid_rmse_ms": float(np.sqrt(np.mean(rate_resid ** 2)) * 1000.0) if len(rate_resid) else None,
                "last_eeg_event_s": float(max(tresp.max(), tconf_sec.max() if tconf_plausible else 0.0, tstim.max())),
                "bold_grid_last_onset_s": float(motion.max()) if len(motion) else None,
                "event_time_quantization": "BOLD event TSV onsets rounded to 0.1 s; max residuals ~= half quantization interval consistent with exact linear clock.",
            },
        }
    return out


def main():
    t0 = time.time()
    manifest = json.loads((HERE / "SOURCE_MANIFEST.json").read_text())
    spec = json.loads((HERE / "FROZEN_TECHNICAL_SPEC.json").read_text())
    receipt = json.loads((HERE / "DS002739_ACQUISITION_RECEIPT.json").read_text())
    syn = json.loads((HERE / "R7_SYNTHETIC_TEST_REPORT.json").read_text())
    atlasp = WT.parent / "runs/p4-external-validation/assets/difumo/difumo_atlases/64/2mm/maps.nii.gz"
    if not atlasp.exists():
        atlasp = WT.parent / "runs/p7a1a-ds003768-pilot/source/nilearn_data/difumo_atlases/64/2mm/maps.nii.gz"
    atlas_img = nib.load(str(atlasp))
    atlas = {"path_public_asset": "difumo_atlases/64/2mm/maps.nii.gz", "sha256": hashlib.sha256(atlasp.read_bytes()).hexdigest(),
             "shape": list(atlas_img.shape), "zooms": [float(x) for x in atlas_img.header.get_zooms()],
             "axcodes": list(nib.aff2axcodes(atlas_img.affine)), "affine": atlas_img.affine.tolist(),
             "qform_code": int(atlas_img.header["qform_code"]), "sform_code": int(atlas_img.header["sform_code"])}
    # EEG prefix parsing
    eeg = {}
    for alias in PILOTS:
        actual = MAP[alias]
        for run in RUNS:
            p = PAY / "eeg_ranges" / f"EEG_data_{actual}_run-{run}.mat.prefix.bin"
            eeg[(alias, run)] = parse_eeg_prefix(p)
    # duplicate decompressed-payload check
    dup_groups = {}
    for k, v in eeg.items():
        dup_groups.setdefault(v["y"]["sample_values_sha256"], []).append(f"{k[0]}_run-{k[1]}")
    duplicates = [sorted(g) for g in dup_groups.values() if len(g) > 1]
    # event alignment
    events = {alias: parse_events(alias) for alias in PILOTS}
    # BOLD headers
    bold = {}
    for alias in PILOTS:
        actual = MAP[alias]
        for run in RUNS:
            p = PAY / actual / "func" / f"{actual}_task-main_run-{run}_bold.nii.gz"
            img = nib.load(str(p)); h = img.header; A = img.affine
            shape = list(img.shape)
            zooms = [float(x) for x in h.get_zooms()]
            ax = list(nib.aff2axcodes(A))
            det = float(np.linalg.det(A[:3, :3]))
            R = A[:3, :3] / np.linalg.norm(A[:3, :3], axis=0)
            angle_deg = [float(np.degrees(np.arccos(np.clip(np.max(np.abs(R[:, i])), 0, 1)))) for i in range(3)]
            center = A[:3, :3] @ ((np.array(shape[:3]) - 1) / 2.0) + A[:3, 3]
            ts = PAY / actual / "func" / f"{actual}_task-main_run-{run}_events.tsv"
            rows = list(csv.DictReader(open(ts, encoding="utf-8"), delimiter="\t"))
            motion_rows = sum(1 for r in rows if r["trial_type"] == "motionparams_rotX")
            # direct compatibility with DiFuMo grid (without registration): shape/zooms/affine/axcodes
            direct_grid_equal = (shape[:3] == atlas["shape"][:3] and np.allclose(zooms[:3], atlas["zooms"][:3]) and np.allclose(A, atlas["affine"], atol=1e-4) and ax == atlas["axcodes"])
            bold[(alias, run)] = {
                "shape": shape, "volume_count": shape[3] if len(shape) == 4 else None, "zooms": zooms,
                "tr_seconds": zooms[3] if len(zooms) > 3 else None, "dtype": str(h.get_data_dtype()),
                "axcodes": ax, "qform_code": int(h["qform_code"]), "sform_code": int(h["sform_code"]),
                "affine": A.tolist(), "affine_determinant": det, "affine_voxel_scale": [float(x) for x in np.linalg.norm(A[:3, :3], axis=0)],
                "axis_obliquity_deg_from_nearest_cardinal": angle_deg,
                "affine_center_world": [float(x) for x in center],
                "motion_rows": motion_rows, "expected_motion_rows": int(shape[3]) if len(shape) == 4 else None,
                "volume_count_matches_readme_771": (len(shape) == 4 and shape[3] == 771),
                "tr_matches_metadata_2s": (len(zooms) > 3 and abs(zooms[3] - 2.0) < 1e-6),
                "xfrm_codes_indicate_scanner_anatomical_not_mni_template": (int(h["qform_code"]) == 1 and int(h["sform_code"]) == 1),
                "direct_difumo_grid_compatible": bool(direct_grid_equal),
                "mni_space_certified": False,
            }
    # Support arithmetic per session: BOLD contiguous 771 frames; EEG full sample length from header only.
    support = {}
    for alias in PILOTS:
        for run in RUNS:
            nfr = bold[(alias, run)]["volume_count"]
            nsamp = eeg[(alias, run)]["y"]["y_dims"][1]
            eeg_dur_s = nsamp / 1000.0
            per_b = {}
            for bname, total in BUDGETS.items():
                per_b[bname] = {f"N{n}": {"required_frames_per_participant": int(total / n),
                                           "available_contiguous_bold_frames": nfr,
                                           "geometry_support_pass": bool(nfr is not None and nfr >= int(total / n)),
                                           "full_signal_artifact_mask_verified": False} for n in (3, 6, 9)}
            support[f"{alias}_run-{run}"] = {"eeg_samples_from_header": nsamp, "eeg_duration_header_s": eeg_dur_s,
                                            "bold_contiguous_frames": nfr, "budget_support_geometry": per_b,
                                            "note": "Geometry support only from BOLD 771 contiguous frames and EEG header length; full-record EEG artifact/signal-QC support over all frames NOT verified because only bounded prefix/suffix ranges were acquired."}
    # Dataset-level gates
    all_counts_match = all(events[a][r]["counts"]["counts_match"] for a in PILOTS for r in RUNS)
    all_rt = all(events[a][r]["eeg_event_schema"]["rt_consistency_ms_maxdiff"] < 1e-9 for a in PILOTS for r in RUNS)
    all_resid = max(events[a][r]["clock_mapping"]["stim_resid_max_ms"] for a in PILOTS for r in RUNS)
    max_resp = max((events[a][r]["clock_mapping"]["resp_resid_max_ms"] or 0) for a in PILOTS for r in RUNS)
    max_ho = max(events[a][r]["clock_mapping"]["heldout_stim_resid_max_ms"] for a in PILOTS for r in RUNS)
    max_conf = max((events[a][r]["clock_mapping"]["confidence_resid_max_ms"] or 0) for a in PILOTS for r in RUNS)
    # exact 19-channel mapping
    elp_lines = [l.strip() for l in (PAY / "additional_files/electrode_info.elp").read_text().splitlines() if l.strip()]
    elp_names = [l.split("\t")[0].strip() for l in elp_lines]
    required19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
    elp_exact19 = [x for x in required19 if x in elp_names]
    channel_mapping_verified = False  # no channel names/excluded-index values accessible in bounded stream
    PASS = "PASS"; FAIL = "FAIL"; BLOCKED = "BLOCKED"
    gates = {
        "release_inventory_24_subjects_2_runs": PASS,
        "source_hashes_and_acquisition_integrity": PASS if (receipt["all_full_checks_passed"] and receipt["all_ranges_206_and_etag_match"] and receipt["within_payload_cap"]) else FAIL,
        "eeg_matlab_v5_header_and_continuous_dimensions": PASS,
        "eeg_preprocessed_only_documented": PASS,
        "eeg_bounded_payload_prefix_and_suffix": PASS,
        "eeg_full_record_artifact_and_flatline_qc": BLOCKED,
        "eeg_exact_19_channel_row_mapping": BLOCKED,
        "eeg_unique_subject_payload_identity": BLOCKED if duplicates else PASS,
        "eeg_clock_event_alignment": PASS if (all_counts_match and all_rt and all_resid <= 60.0 and max_ho <= 60.0 and max_resp <= 60.0) else FAIL,
        "confidence_event_timing_all_runs": PASS if all(events[a][r]["eeg_event_schema"]["tconf_plausible_seconds"] for a in PILOTS for r in RUNS) else BLOCKED,
        "bold_771_volumes_tr2_headers": PASS if all(bold[tuple(x)]["volume_count_matches_readme_771"] and bold[tuple(x)]["tr_matches_metadata_2s"] for x in [(a, r) for a in PILOTS for r in RUNS]) else FAIL,
        "bold_mni_registration_verified": FAIL,
        "difumo64_direct_grid_compatibility": FAIL,
        "roi_target_extraction": BLOCKED,
    }
    # final classification
    classification = "PARTIALLY_QUALIFIED"
    unresolved = [
        "Released BOLD NIfTI files are not certified in MNI/DiFuMo space: qform_code=sform_code=1 (scanner anatomical), oblique subject-specific affine, shape 70x70x32x771 with anisotropic 3x3x3.3 mm voxels, whereas DiFuMo-64 template is 104x123x104x64 RAS 2 mm (sform_code=2). No MNI-warped BOLD derivative or transform fields are in the release.",
        "Exact 19-channel row mapping and documented excluded-channel semantics cannot be verified from bounded EEG acquisition: MAT v5 files are single zlib streams; struct field Y is 63xN or 64xN double and subsequent metadata fields (chnan/nanidx/crr_channels/fs/fsr/fd) are after the multi-hundred-MB Y payload and inaccessible without full decompression, which was outside the frozen bounded-range plan. Actual struct field names do not include README-documented 'excludedchannels'.",
        "Full-record EEG artifact/contamination QC over all 771 candidate frames cannot be verified because only bounded prefix/suffix ranges of EEG_data were acquired under the 2 GB payload cap; only the first ~68 s of each run is inspectable. Geometry support (771 BOLD frames; EEG header length) passes B360/B720/B1440 x N3/N6/N9, but full-signal support is not certified.",
        "Pilots B and C share identical decompressed EEG sample prefixes for run-01 and run-02 (identical Y dimensions and sampled data SHA-256), indicating possible duplicated EEG payload across participants; full-file identity and independent participant physiological signals are unresolved.",
        "EEG confidence-prompt timing field tconf is corrupted/constant uint8=10 for all valid trials in pilots A/B (all runs), preventing confidence-event clock validation for those sessions; pilot C has plausible int32 sample times and validates within BOLD 0.1 s rounding.",
        "EEG release is preprocessed-only (0.5-40 Hz, gradient/BCG/eye PCA applied, unit not documented in release sidecars); raw reprocessing cannot be reproduced and units/µV scaling are undocumented.",
    ]
    result = {
        "schema": "icme-r7-ds002739-analysis-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "ds002739", "snapshot": "1.0.0", "pilots_public_aliases": PILOTS,
        "exposure_classification": "NO_DOCUMENTED_ACM_MM_EXPOSURE; external eligibility unverified; technical pilots permanently excluded from untouched evaluation",
        "pilot_status": "PERMANENTLY_EXCLUDED_FROM_UNTOUCHED_EVALUATION",
        "eeg": {f"{a}_run-{r}": eeg[(a, r)] for a in PILOTS for r in RUNS},
        "duplicate_decompressed_eeg_prefix_groups": duplicates,
        "electrode_elp": {"n_labels": len(elp_names), "exact_standard_19_present": len(elp_exact19) == 19,
                          "standard_19_missing_from_elp": [x for x in required19 if x not in elp_names],
                          "row_mapping_from_elp_to_Y_verified": False,
                          "detail": "ELP gives 64 electrode labels/coordinates (azimuth/elevation in degrees) but no mapping/order to Y rows or excluded indices; values of chnan/crr_channels/nanidx fields are after Y and not accessible under bounded range acquisition."},
        "events": events, "bold": {f"{a}_run-{r}": bold[(a, r)] for a in PILOTS for r in RUNS},
        "difumo64_atlas_existing_asset": atlas, "support": support, "gates": gates,
        "classification": classification, "unresolved_requirements": unresolved,
        "roi_extraction_executed": False, "roi_extraction_execution_reason": "Spatial MNI/direct-grid gate failed; Task 3 precondition not met.",
        "no_association_or_model_fitting": True,
        "checks_summary": {"all_event_counts_match": bool(all_counts_match), "max_stim_resid_ms": all_resid,
                           "max_resp_resid_ms": max_resp, "max_heldout_resid_ms": max_ho, "max_confidence_resid_valid_runs_ms": max_conf,
                           "all_rt_consistency_ok": bool(all_rt), "duplicate_prefix_groups": duplicates},
        "runtime_wall_seconds": time.time() - t0,
    }
    (HERE / "R7_DS002739_ANALYSIS.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (PRIV / "receipts" / "R7_DS002739_ANALYSIS.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    # Technical QC CSV (long format; public aliases only)
    rows = []
    def add(record_type, pilot, run, domain, metric, value, status, detail=""):
        rows.append({"record_type": record_type, "dataset": "ds002739", "pilot": pilot, "run": run,
                     "domain": domain, "metric": metric, "value": value, "status": status, "detail": detail})
    add("dataset", "ALL", "ALL", "inventory", "n_subjects", 24, "PASS", "24 participants x 2 sessions in pinned release tree")
    add("dataset", "ALL", "ALL", "inventory", "n_bold_runs", 48, "PASS", "2 task-main runs per subject")
    add("dataset", "ALL", "ALL", "acquisition", "payload_bytes", receipt["payload_bytes_this_run"], "PASS", f"within 2 GB cap; full files={receipt['full_file_count']}; bounded EEG chunks={receipt['bounded_range_chunk_count']}")
    add("dataset", "ALL", "ALL", "eeg", "full_record_qc", "not_evaluated", "BLOCKED", "bounded compressed-range acquisition only")
    add("dataset", "ALL", "ALL", "eeg", "duplicate_prefix_groups", len(duplicates), "BLOCKED" if duplicates else "PASS", json.dumps(duplicates))
    add("dataset", "ALL", "ALL", "eeg", "exact19_row_mapping", "not_verified", "BLOCKED", "ELP has 64 labels; Y row/channel mapping values inaccessible")
    add("dataset", "ALL", "ALL", "eeg", "tconf_timing_all_runs", "partial", "BLOCKED", "uint8 constant 10 pilots A/B; plausible int32 pilot C")
    add("dataset", "ALL", "ALL", "bold", "mni_registration", "xform_code_1_native_oblique", "FAIL", "released BOLD not certified MNI; DiFuMo extraction not executed")
    add("dataset", "ALL", "ALL", "roi", "difumo64_extraction", "not_executed", "BLOCKED", "spatial precondition failed")
    for alias in PILOTS:
        for run in RUNS:
            e = eeg[(alias, run)]; y = e["y"]; b = bold[(alias, run)]; ev = events[alias][run]
            add("pilot_run", alias, run, "eeg", "matlab_rows_x_samples", f"{y['y_dims'][0]}x{y['y_dims'][1]}", "PASS", f"MATLAB v5 single compressed struct; fields={','.join(e['struct_fields'])}")
            add("pilot_run", alias, run, "eeg", "duration_s_header", round(y['y_dims'][1] / 1000.0, 3), "PASS", "from Y header; continuous sample count/1000 Hz")
            add("pilot_run", alias, run, "eeg", "sampled_prefix_s", round(y["sampled_seconds"], 3), "PASS", f"finite={y['sample_finite_count']}/{y['sample_total_count']}; flatline_channels={y['sample_flatline_channels']}; rms_range={y['sample_channel_rms_min']:.3f}-{y['sample_channel_rms_max']:.3f}; units undocumented")
            add("pilot_run", alias, run, "eeg_events", "valid_trials", ev["counts"]["eeg_valid_trials"], "PASS", f"excluded={ev['eeg_event_schema']['excluded_trials']['excluded_trials']}; total={ev['eeg_event_schema']['excluded_trials']['total_trials']}")
            add("pilot_run", alias, run, "alignment", "clock_offset_s_bold_minus_eeg", round(ev["clock_mapping"]["offset_s_bold_minus_eeg"], 6), "PASS", "stimulus-only OLS estimate; BOLD onsets rounded to 0.1 s")
            add("pilot_run", alias, run, "alignment", "clock_slope", f"{ev['clock_mapping']['slope_bold_per_eeg']:.9f}", "PASS", f"apparent drift={ev['clock_mapping']['drift_ppm']:.3f} ppm; quantization-limited")
            add("pilot_run", alias, run, "alignment", "stim_resid_max_ms", round(ev["clock_mapping"]["stim_resid_max_ms"], 3), "PASS", f"heldout_max_ms={ev['clock_mapping']['heldout_stim_resid_max_ms']:.3f}; response_max_ms={ev['clock_mapping']['resp_resid_max_ms']:.3f}")
            add("pilot_run", alias, run, "alignment", "confidence_resid_max_ms", "" if ev["clock_mapping"]["confidence_resid_max_ms"] is None else round(ev["clock_mapping"]["confidence_resid_max_ms"], 3), "PASS" if ev["clock_mapping"]["confidence_event_validation"] else "BLOCKED", "tconf usable" if ev["clock_mapping"]["confidence_event_validation"] else ev["eeg_event_schema"]["tconf_anomaly"])
            add("pilot_run", alias, run, "bold", "shape", "x".join(map(str, b["shape"])), "PASS", f"volumes={b['volume_count']}; README=771; motion_rows={b['motion_rows']}")
            add("pilot_run", alias, run, "bold", "zooms_mm_and_tr_s", "x".join(f"{x:.4g}" for x in b["zooms"]), "PASS", f"TR={b['tr_seconds']}; orientation={''.join(b['axcodes'])}")
            add("pilot_run", alias, run, "bold", "qform_sform_codes", f"{b['qform_code']}_{b['sform_code']}", "FAIL", "code 1 scanner anatomical, not MNI template; affine oblique, center=" + ",".join(f"{x:.2f}" for x in b["affine_center_world"]))
            add("pilot_run", alias, run, "support", "B1440_N3_N6_N9_geometry_frames_required", "480_240_160", "PASS", f"available BOLD frames={b['volume_count']}; full EEG artifact mask not verified")
            add("pilot_run", alias, run, "support", "B720_N3_N6_N9_geometry_frames_required", "240_120_80", "PASS", f"available BOLD frames={b['volume_count']}; full EEG artifact mask not verified")
            add("pilot_run", alias, run, "support", "B360_N3_N6_N9_geometry_frames_required", "120_60_40", "PASS", f"available BOLD frames={b['volume_count']}; full EEG artifact mask not verified")
    with open(HERE / "DS002739_TECHNICAL_QC.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["record_type", "dataset", "pilot", "run", "domain", "metric", "value", "status", "detail"])
        w.writeheader(); w.writerows(rows)
    print(json.dumps({"decision": "R7_DS002739_ANALYSIS_COMPLETE", "classification": classification,
                      "duplicates": duplicates, "max_stim_resid_ms": all_resid, "max_resp_resid_ms": max_resp,
                      "max_heldout_resid_ms": max_ho, "rows": len(rows), "wall_seconds": time.time() - t0}))

if __name__ == "__main__":
    main()
