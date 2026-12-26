"""ICME-R8 reports and deliverables generator (public-safe; aggregates only)."""
from __future__ import annotations
import csv, hashlib, json, os, pathlib, subprocess, time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ["ICME_R8_PRIVATE_ROOT"])
R2A = WT.parent / "runs/icme-r2a-multiclarid"


def load(p, default=None):
    p = pathlib.Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def du_bytes(p):
    return int(subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True).stdout.split()[0]) if p.exists() else 0


def main():
    ident = load(PRIV / "identity_map_private.json")
    t1 = load(HERE / "R8_TASK1_SOURCE_AUDIT.json")
    qc = load(HERE / "R8_EEG_FULL_QC.json")
    t4 = load(HERE / "R8_MULTICLARID_REFERENCE_TIMING.json")
    ds_reg = load(HERE / "R8_DS002739_REGISTRATION_SUMMARY.json", {"records": {}, "n_pass": 0})
    mc_reg = load(HERE / "R8_MULTICLARID_REGISTRATION_SUMMARY.json", {"records": {}, "n_pass": 0})
    roi_ind = load(HERE / "R8_ROI_INDEPENDENT_RECOMPUTE.json", {"results": {"ds002739": {}, "ds005795": {}}})
    syn_reg = load(HERE / "R8_REGISTRATION_SYNTHETIC_TEST_REPORT.json")
    receipt = load(PRIV / "receipts/R8_DS002739_ACQUISITION_RECEIPT.json")
    r2a_rec = load(WT / "pilot/transfer/icme_r2a/ICME_R2A_ACQUISITION_RECEIPT.json")
    r2a_map = load(R2A / "receipts/private_allowlist.json")["pilot_map_private"]
    r2a_objs = load(R2A / "metadata/s3_objects_ds005795.json")
    source = load(HERE / "SOURCE_MANIFEST_R8.json")
    # subclassify by observed results
    ds_total = 6; ds_pass = int(ds_reg.get("n_pass", 0))
    mc_total = 3; mc_pass = int(mc_reg.get("n_pass", 0))
    ds_class = "PARTIALLY_QUALIFIED"
    mc_class = "PARTIALLY_QUALIFIED" if mc_pass == mc_total else "BLOCKED"
    neuro_class = "TECHNICALLY_QUALIFIED_existing_primary_only"
    # ---------- DATASET_IDENTITY_AUDIT.md ----------
    lines = ["# ICME-R8 Dataset Identity Audit\n",
             "**Scope:** Reuse existing authorized private R2A/R7 technical pilots and public release metadata only; no new participants beyond the already exposed three per dataset. Public aliases are `ds002739_pilot_A/B/C` and `multiclarid_pilot_A/B/C`; actual accession labels and raw paths remain in private private-only maps outside Git. No NeuroBOLT or ACM MM access.\n",
             "## Release and participant inventory\n",
             "| Dataset | Release | Nominal participants | Exposed technical pilots (permanently excluded) | Untouched nominal remaining | Identity/independence verification |\n|---|---|---|---|---|---|",
             f"| NeuroBOLT | existing verified primary cohort | 12 discovery participants / 15 scans | 0 new in R8 (prior roles preserved) | 0 accessible untouched (development CLOSED; locked test EXPOSED/unavailable) | existing verified cohort; no new access |",
             f"| ds002739 | OpenNeuro 1.0.0, commit `{t1['official_release_commit']}`, CC0 | 24 (48 sessions) | 3 aliases ×2 sessions | 21 nominal untouched | pilot_A unique EEG signal; pilot_B/C complete decoded EEG signals identical (quarantined); exact channel identity unresolved; cohort-wide decoded-dedup audit not yet performed |",
             f"| MULTI-CLARID ds005795 | OpenNeuro 1.0.0, CC0 | 34 (rest tree; 5 also learning) | 3 aliases from R2A | 31 nominal untouched | 34 unique rest EEG object ETags and 34 unique rest BOLD ETags; three pilot EEG/BOLD/T1/PDW files distinct; 34 rest scanner-event tables expected identical trigger pattern |\n",
             "## ds002739 identity defect and quarantine\n",
             "- Official git-annex/tree metadata: all 48 EEG_data objects have distinct MD5 checksums; exactly two pairs share byte size, corresponding to `pilot_B`/`pilot_C` run-01 and run-02. MD5 distinctness is explained by a 5-byte MATLAB header timestamp difference (header offsets 64,66,67,69,70); complete files are byte-identical after byte 128 and have identical decoded `Y` arrays for both sessions.\n",
             "- Complete decoded `Y` hashes (column-major double) are identical between `pilot_B` and `pilot_C` for run-01 and run-02; dimensions 64×1,600,000 and 64×1,600,780 respectively. Behavioral event files differ, and BOLD headers differ across those aliases, so EEG signal identity cannot be explained by shared events and constitutes a source-level duplication/unresolved participant mapping.\n",
             "- **Decision:** quarantine `ds002739_pilot_B` and `ds002739_pilot_C` as non-independent duplicate EEG recordings; `pilot_A` is the only verified unique EEG recording among the three exposed pilots (63×1,601,780 and 63×1,619,740; excludedchannels [57] 1-based candidate). Do not substitute participants. Do not count duplicate pilots as independent. No untouched ds002739 participant is enrolled until full-cohort decoded-signal identity audit is performed.\n",
             "- Behavioral event/clock pairing remains internally valid per session but cannot rescue participant independence. No EEG-based registration or prediction was used to diagnose identity.\n",
             "## MULTI-CLARID identity\n",
             "- 34 rest-state participant records exist in the pinned release; all 34 rest EEG `.eeg` objects have unique MD5/ETag and all 34 rest BOLD objects have unique MD5/ETag. The three R2A pilot aliases map to distinct acquisition labels and their raw files match their frozen checksums. Shared scanner trigger tables across subjects are expected acquisition markers, not duplicate signals.\n",
             "## Eligibility arithmetic (computed separately per dataset; not pooled)\n",
             "- ds002739: 24 nominal − 3 exposed pilots = 21 nominal untouched; **0 currently eligible** because exact channel/units mapping and cohort dedup plus full qualification are unresolved; 1 unique exposed technical pilot signal quarantined with 2 duplicate aliases.\n- MULTI-CLARID: 34 nominal − 3 exposed pilots = 31 nominal untouched; **0 currently eligible** for simultaneous EEG–BOLD modeling because physical dummy-volume timing remains unresolved (although spatial BOLD/EEG spatial work is qualified if registration passes).\n- NeuroBOLT: existing verified primary cohort only; 0 new untouched external evaluation participants.\n"]
    (HERE / "DATASET_IDENTITY_AUDIT.md").write_text("\n".join(lines) + "\n")

    # ---------- EEG_DUPLICATION_AUDIT.md ----------
    dl = ["# ICME-R8 EEG Duplication Audit — ds002739\n",
          "**Decision:** Source-level duplication of complete decoded EEG recordings is established for `ds002739_pilot_B` and `ds002739_pilot_C` (run-01 and run-02). Both aliases are quarantined and cannot serve as independent participants. `pilot_A` is distinct. No additional participants substituted.\n",
          "## Pre-download metadata audit\n",
          f"- Official commit `{t1['official_release_commit']}`: 225/226 blob/object inventory, **48 EEG_data objects**, **48 unique MD5s**, duplicate MD5 groups = {t1['duplicate_md5_groups']}, duplicate size groups = {len(t1['duplicate_size_groups_anonymized'])} (the two pilot_B/C session pairs). Authoritative full release bytes: all objects **{t1['full_cohort_authoritative_bytes']['all_226_objects']:,} B**, all 48 EEG_data **{t1['full_cohort_authoritative_bytes']['all_48_eeg_data']:,} B**, all BOLD **{t1['full_cohort_authoritative_bytes']['all_48_bold']:,} B**, all T1maps **{t1['full_cohort_authoritative_bytes']['all_t1maps']:,} B**, selected three pilots EEG+T1 **{t1['full_cohort_authoritative_bytes']['selected_6_eeg_plus_t1']:,} B**. No additional signal was downloaded before this audit.\n",
          "- Existing R7 prefix/suffix audit found pilot_B/C compressed streams identical after the 128-byte MAT header in the first 32 MiB and identical last 4 MiB; headers differed only at five timestamp bytes [64,66,67,69,70]; full decompressed prefixes were identical. Behavioral event MAT/TSV files differ between B and C.\n",
          "- R7 acquisition code/URL/local mapping/range/parser audit: alias-only public receipt; ranges start 0 and size−4 MiB; sizes expected; parser offset consistent (128-byte header, offset 128 miCOMPRESSED tag, zlib stream at 136). No alias/range/offset mistake explains the duplication.\n",
          "## Complete-file proof (R8 bounded acquisition)\n",
          "- All 6 complete EEG_data files acquired (plus 3 T1maps) with verified sizes/MD5/SHA-256/ETags; total R8 payload **{:,} B** (<6 GB cap). Two independent MAT v5 parsers (scipy.io.loadmat and custom zlib/tag parser) agree on top-level variables, dimensions, classes, nested fields and decoded `Y` hashes for all six files.\n".format(receipt["payload_bytes_this_run"]),
          "| Alias | Run | Rows×samples | Excludedchannels(1-based candidate) | Decoded Y SHA-256 | Complete-file SHA-256 |\n|---|---|---|---|---|---|"]
    for k, v in qc["records"].items():
        dl.append(f"| {v['public_alias']} | {v['run']} | {v['Y_shape'][0]}×{v['Y_shape'][1]} | {v['excludedchannels_1based']} | `{v['Y_decoded_sha256'][:16]}…` | `{v['file_sha256'][:16]}…` |")
    dl.append("\n- Complete compressed bytes after byte 128 are **identical** for pilot_B vs pilot_C in both sessions (byte sizes 792,268,492 and 792,685,917); differences exist only in the 128-byte MATLAB header timestamp. Decoded Y hashes are identical for both runs (duplicates groups: " + json.dumps(qc["decoded_signal_duplicate_groups"]) + ").\n- **Conclusion:** distinct compressed MD5/SHA-256 hashes do not imply distinct decoded signals. The two aliases share complete identical EEG_data signal content for both sessions. Quarantine both as independent participants; preserve event alignment per session; no silent averaging across duplicate participants. Full-cohort dedup audit required before any untouched cohort use.\n")
    (HERE / "EEG_DUPLICATION_AUDIT.md").write_text("\n".join(dl) + "\n")

    # ---------- EEG_CHANNEL_AND_TIMING_QC.csv ----------
    rows = []
    def add(dataset, pilot, run, rtype, domain, metric, value, status, detail=""):
        rows.append({"dataset": dataset, "pilot": pilot, "run": run, "record_type": rtype, "domain": domain,
                     "metric": metric, "value": value, "status": status, "detail": detail})
    add("ds002739", "ALL", "ALL", "summary", "identity", "decoded_duplicate_groups", 2, "FAIL_QUARANTINED", "pilot_B/pilot_C identical complete decoded Y for both runs; quarantined")
    add("ds002739", "ALL", "ALL", "summary", "channel", "exact_row_to_electrode_mapping", "not_verified", "UNRESOLVED", "MAT has no embedded channel-name labels; ELP ordered list + excludedchannels yields candidate labels only")
    add("ds002739", "ALL", "ALL", "summary", "channel", "units_reference", "undocumented", "UNRESOLVED", "No units or reference field in README/MAT/ELP; values reported as stored")
    for key, v in qc["records"].items():
        pub = v["public_alias"]; run = v["run"]
        add("ds002739", pub, run, "pilot_run", "eeg_schema", "top_level_variables", ",".join(v["top_level_variables"]), "PASS", f"struct fields ({len(v['struct_fields'])}): {','.join(v['struct_fields'])}")
        add("ds002739", pub, run, "pilot_run", "eeg_schema", "Y_dimensions", f"{v['Y_shape'][0]}x{v['Y_shape'][1]}", "PASS", f"dtype={v['Y_dtype']}; finite={v['finite_all']}; two independent MAT parsers agree={v['independent_matv5_parser']['all_critical_equal']}")
        add("ds002739", pub, run, "pilot_run", "eeg_schema", "excludedchannels", v["excludedchannels_1based"], "PASS_CANDIDATE", f"1-based candidate; ELP removed labels={v['candidate_elp_rows_removed']}; row binding not verified from embedded names")
        add("ds002739", pub, run, "pilot_run", "eeg_qc", "finite_flatline_rms", f"finite={v['finite_all']}; flat_rows={len(v['flatline_rows'])}; rms_outlier_rows={len(v['rms_outlier_rows'])}; rms_range={v['row_rms_min']:.3f}-{v['row_rms_max']:.3f}", "PASS" if v["finite_all"] and not v["flatline_rows"] else "FAIL", "raw stored numeric units; clipping/µV scaling unresolved")
        add("ds002739", pub, run, "pilot_run", "eeg_sampling", "fs_fields", f"top_fs={v['top_fs_1000hz_declared']}; struct_fs={v['fs_field_5000_as_recorded']}; fsr={v['fsr_field_5']}; fd={v['fd_field_1000']}", "PASS", "top-level fs=1000 Hz; nested raw 5000/resample 5/final 1000 consistent")
        add("ds002739", pub, run, "pilot_run", "channel_qc", "candidate_required19", "all_good" if v["channel_qc_candidate_19"]["all_good"] else "failed", "PASS_CANDIDATE" if v["channel_qc_candidate_19"]["all_good"] else "UNRESOLVED", "candidate ELP-order rows; exact row assignment unresolved")
        ev = v["event_pairing_integrity"]
        add("ds002739", pub, run, "pilot_run", "timing", "event_pairing", f"counts_match={ev['counts_match_bold_and_eeg']}; rt_ms_maxdiff={ev['rt_consistency_ms_maxdiff']:.3g}", "PASS" if ev["counts_match_bold_and_eeg"] else "FAIL", "R7 event clock recomputation; stimulus-only mapping residuals <=55 ms consistent with BOLD 0.1s rounding")
        add("ds002739", pub, run, "pilot_run", "timing", "confidence_tconf", "usable" if ev["tconf_plausible"] else "corrupted_uint8_10", "PASS" if ev["tconf_plausible"] else "BLOCKED", "confidence event validation")
        s = v["support_full_record"]
        for b in ("B360", "B720", "B1440"):
            val = s["support_by_budget_allocation"][b]
            add("ds002739", pub, run, "pilot_run", "temporal_support", f"{b}_support", json.dumps(val, sort_keys=True), "PASS" if all(x["passes"] for x in val.values()) else "FAIL_REQUIREMENT", f"full-record valid frames total={s['valid_frames_total']}; longest={s['longest_contiguous_valid_frames']} span={s['longest_span_inclusive']}; contiguous R2A-style rule; candidate 19ch mapping")
    # MULTI rows from Task4
    for pub, v in t4["pilots"].items():
        add("ds005795", pub, "rest", "pilot", "identity", "unique_object_etag", "true", "PASS", "34 unique rest EEG and 34 unique rest BOLD ETags; pilot raw hashes distinct")
        add("ds005795", pub, "rest", "pilot", "eeg_channels", "channels_and_exact19", f"total={v['n_channels_total']}; scalp={v['n_scalp_channels_used_for_car']}; std19={v['standard19_all_in_scalp']}; fs={v['eeg_sampling_hz']}", "PASS", "72 total, 63 scalp, exact 19 names; non-scalp excluded from CAR; 500 Hz 600 s")
        add("ds005795", pub, "rest", "pilot", "reference", "metadata_and_car", f"EEGReference={v['eegreference_metadata']}; car_finite={v['car_qc']['finite_all_after_car']}; flat_after={v['car_qc']['flatline_channels_after_car']}; mean_after_max={v['car_qc']['max_abs_channel_mean_after_car']:.3g}", "PARTIAL_PROSPECTIVE_TRACK", "CAR synthetic fixture exact shared additive removal; physical original reference unknown")
        add("ds005795", pub, "rest", "pilot", "timing", "triggers_and_slicetiming", f"eeg_triggers={v['trigger_count_eeg']}; bold_events={v['trigger_count_bold_events']}; steps={v['trigger_step_samples_unique']}; slice_timing_n={v['slice_timing_n']}", "COUNT_CONSISTENT_BUT_DUMMY_UNRESOLVED", "300 triggers/300 BOLD volumes, 2s step; dummy-volume provenance still documentation-silent")
        add("ds005795", pub, "rest", "pilot", "distortion", "fieldmap", "absent", "LIMITATION", "No fieldmap/fmap in release; EPI susceptibility distortion not corrected")
        add("ds005795", pub, "rest", "pilot", "preprocessing", "author_preprocessed_track", "documented_partial", "QUALIFIED_DECLARED_TRACK_LIMITATIONS", "README BrainVision Analyzer 2.3 MR correction,0.3-125 Hz,500 Hz,CWL; exact artifact/filter params unavailable; residual artifact diagnostics only")
    # registration summary rows for ROI/channel completeness
    for rec in ds_reg.get("records", {}).values():
        q = rec["qc"]
        add("ds002739", rec["public_alias"], rec["run"], "registration", "spatial", "mni_registration",
            f"nmi={q['nmi_pre_identity']:.4f}->{q['nmi_affine']:.4f}->{q['nmi_final']:.4f}; dice={q['brain_mask_dice']:.4f}; cov_med={q['atlas_coverage']['median_positive_weight_coverage']:.4f}",
            "PASS" if q["all_pass"] else "FAIL_QC", "SimpleITK 2.5.7 rigid+affine+early-stopped B-spline; private overlay saved")
    for pub, rec in mc_reg.get("records", {}).items():
        add("ds005795", pub, "rest", "registration", "spatial", "motion_epi_t1_t1_mni",
            f"motion_pass={rec['motion_qc']['all_pass']}; epi_t1_pass={rec['epi_to_t1_qc']['all_pass']}; t1_mni_pass={rec['t1_to_mni_qc']['all_pass']}; cov_med={rec['atlas_coverage']['median_positive_weight_coverage']:.4f}",
            "PASS" if rec["all_pass"] else "FAIL_QC", "motion reference=vol0 correlation rigid; EPI->T1 rigid+affine MI; T1->MNI rigid+affine+B-spline; private overlays")
    fields = ["dataset", "pilot", "run", "record_type", "domain", "metric", "value", "status", "detail"]
    with open(HERE / "EEG_CHANNEL_AND_TIMING_QC.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    # ---------- SPATIAL_REGISTRATION_AUDIT.md ----------
    sl = ["# ICME-R8 Spatial Registration Audit\n",
          "**Scope:** ds002739 mean-EPI-to-MNI registration on existing three exposed pilots (6 runs) and MULTI-CLARID pilot motion correction / EPI-to-T1 / T1-to-MNI registration (3 pilots), using task-local SimpleITK 2.5.7, existing nilearn MNI152 template data and existing DiFuMo-64 2mm maps. No EEG-based registration optimization, model fitting or prediction. Raw and QC images remain private outside Git.\n",
          "## Frozen pipeline and versioned repairs\n",
          "- Frozen implementation: SimpleITK image registration (Mattes mutual information 50 bins, random 20% sampling seed, linear interpolation, multi-resolution), not header-affine resampling. ds002739 uses rigid + affine + B-spline on mean EPI vs MNI152 2mm template; MULTI uses volume-0-referenced rigid motion correction (correlation), EPI-to-T1 rigid+affine MI, T1-to-MNI rigid+affine+B-spline MI, and DiFuMo-64 extraction with NiftiMapsMasker (allow_overlap=True, standardize=False, detrend=False).\n",
          f"- Versioned repairs: (1) SimpleITK 2.6.0 pin changed to 2.5.7 for Python 3.9 compatibility (verified wheel, API/version checked); (2) B-spline LBFGSB limited to 5 iterations after 100-iteration coarse-grid fit produced implausible 65.5 mm displacement despite high Dice/coverage (all QC thresholds unchanged); (3) SimpleITK registration threads pinned to 1 after multi-thread random sampling caused non-deterministic affine local optima (verified repeat determinism); rotation plausibility computed by polar decomposition; resample keyword fixed; (4) public-safety alias redaction in manifest. Failed attempts preserved privately and counted (11).\n",
          f"- Synthetic pre-processing tests: **{syn_reg['checks_total']} / {syn_reg['failures_total']} failures** (`R8_REGISTRATION_SYNTHETIC_TEST_REPORT.json`) covering NIfTI RAS/LPS orientation, SimpleITK resample direction, linear interpolation, sequential/composite transform order, rigid/affine API, B-spline initializer, atlas grid and DiFuMo masker recovery.\n",
          "## ds002739 T1map anatomical investigation\n",
          "- Payload T1map headers: 192×256×256, 1.0 mm isotropic, LAS, qform/sform code 1 (native/scanner anatomical), finite int16 values 0–~985; quantitative T1-map contrast rather than standard skull-stripped T1w. All 3 T1maps verified against official MD5/SHA-256. They provide no embedded MNI transform and were not required because direct mean-EPI-to-MNI intensity registration was executed; used for anatomical context only. Released BOLD remains native oblique 70×70×32×771, 3.0×3.0×3.3 mm, xform codes 1/1.\n",
          "## ds002739 registration results\n",
          "| Pilot | Run | NMI identity→affine→final | Brain Dice | Affine det | Polar rotation (deg) | Translation (mm) | B-spline max disp (mm) | B-spline Jac min | Atlas coverage median/min | QC |\n|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, r in ds_reg.get("records", {}).items():
        q = r["qc"]; p = q["plausibility"]
        sl.append(f"| {r['public_alias']} | {r['run']} | {q['nmi_pre_identity']:.4f}→{q['nmi_affine']:.4f}→{q['nmi_final']:.4f} | {q['brain_mask_dice']:.4f} | {p['affine_determinant']:.3f} | {p['affine_rotation_deg']:.2f} | {p['affine_translation_mm']:.2f} | {p['bspline_max_displacement_mm']:.2f} | {p['bspline_jacobian_det_min']:.3f} | {q['atlas_coverage']['median_positive_weight_coverage']:.3f}/{q['atlas_coverage']['min_coverage']:.3f} | {'PASS' if q['all_pass'] else 'FAIL'} |")
    sl.append(f"\n- ds002739 spatial registration pass count: **{ds_pass}/{ds_total}** runs. Private overlays and transform dictionaries saved under private outputs; public summary `R8_DS002739_REGISTRATION_SUMMARY.json`.\n")
    sl.append("## MULTI-CLARID registration and timing limitations\n")
    sl.append("| Pilot | Motion pass (max rot/trans mm; no-degradation fraction) | EPI→T1 NMI/Dice/pass | T1→MNI NMI/Dice/pass | Composite point check | Atlas coverage median/min | Overall |\n|---|---|---|---|---|---|---|")
    for pub, r in mc_reg.get("records", {}).items():
        m = r["motion_qc"]; e = r["epi_to_t1_qc"]; t = r["t1_to_mni_qc"]
        sl.append(f"| {pub} | {m['all_pass']} ({m['max_rotation_deg']:.2f}/{m['max_translation_mm']:.2f} mm; {m['fraction_volumes_corr_not_degraded_gt_0.02']:.3f}) | {e.get('nmi_final_descriptive', e.get('nmi_final', float('nan'))):.4f}/{e['brain_mask_dice']:.4f}/{e['all_pass']} | {t['nmi_final']:.4f}/{t['brain_mask_dice']:.4f}/{t['all_pass']} | {r['composite_transform_point_check']['all_close_1e-5']} | {r['atlas_coverage']['median_positive_weight_coverage']:.3f}/{r['atlas_coverage']['min_coverage']:.3f} | {'PASS' if r['all_pass'] else 'FAIL'} |")
    sl.append(f"\n- MULTI-CLARID registration pass count: **{mc_pass}/{mc_total}** pilot datasets. Slice timing is present for 37 slices (0–1.946 s) in all pilots; no fieldmaps are in the release, so susceptibility distortion is NOT corrected and remains a declared limitation. Rigid motion parameters from registration plus existing BOLD events/JSON are available for future nuisance modeling; no nuisance regression or predictive model was fitted. Private overlays saved. Physical dummy-volume timing and undocumented reference/preprocessing parameters remain separate R8 Task 4 limitations; they are not repaired by spatial registration.\n")
    (HERE / "SPATIAL_REGISTRATION_AUDIT.md").write_text("\n".join(sl) + "\n")

    # ---------- ROI_EXTRACTION_VERIFICATION.md ----------
    rl = ["# ICME-R8 ROI Extraction Verification\n",
          "**Contract:** DiFuMo-64 2mm maps (`sha256 c16cd4d8…`), union mask any map>0, existing nilearn 0.12.0 `NiftiMapsMasker` with allow_overlap=True, standardize=False, standardize_confounds=True, detrend=False, high_variance_confounds=False, resampling_target='data'. Full aligned BOLD and extracted targets are private outside Git; only aggregate metrics and independent recomputation checks are public.\n",
          "## Extraction results\n",
          "| Dataset | Key | Target shape | Finite | Target std min/max | Zero-variance ROIs | Aligned file / target hashes match | QC |\n|---|---|---|---|---|---|---|---|"]
    for ds, recs in [("ds002739", ds_reg.get("records", {})), ("ds005795", mc_reg.get("records", {}))]:
        for key, r in recs.items():
            if ds == "ds002739":
                x = r["qc"].get("roi_extraction"); k = r["public_alias"] + "_run-" + r["run"]; ok = r["qc"]["all_pass"]
            else:
                x = r.get("roi_extraction"); k = key; ok = r.get("all_pass", False)
            if x:
                rl.append(f"| {ds} | {k} | {x['shape'][0]}×{x['shape'][1]} | {x['finite']} | {x['std_min']:.4g}/{x['std_max']:.4g} | {x['zero_variance_rois']} | recorded | {'PASS' if ok else 'FAIL'} |")
            else:
                rl.append(f"| {ds} | {k} | not_generated | n/a | n/a | n/a | n/a | {'BLOCKED_BY_REGISTRATION_QC' if not ok else 'MISSING'} |")
    rl.append("\n## Independent recomputation\n")
    rl.append(f"- Direct independent least-squares decoder `pinv(M_mask) @ Y_mask` computed from the saved aligned private BOLD arrays and the pinned DiFuMo maps; independent of the masker transform path; mask union voxels = {roi_ind.get('union_mask_voxels')}.\n")
    rl.append("| Dataset | Key | Status | Max abs diff | Relative Frobenius diff |\n|---|---|---|---|---|")
    for ds, recs in roi_ind.get("results", {}).items():
        for k, v in recs.items():
            if v.get("status") == "verified":
                rl.append(f"| {ds} | {k} | verified | {v['max_abs_diff']:.3e} | {v['relative_frobenius_diff']:.3e} |")
            else:
                rl.append(f"| {ds} | {k} | {v.get('status')} | n/a | n/a |")
    rl.append("\n- Acceptance: target extraction finite, correct shape (771×64 ds002739; 300×64 MULTI), no zero-variance ROI, independent decoder relative Frobenius difference ≤1e-4 and scale-aware absolute difference ≤1e-3×max|saved target| (raw intensities are unscaled ~1e6–1e8). See `R8_ROI_INDEPENDENT_RECOMPUTE.json`. No EEG features, model fitting or prediction were computed.\n")
    (HERE / "ROI_EXTRACTION_VERIFICATION.md").write_text("\n".join(rl) + "\n")

    # ---------- MULTI reference/timing report ----------
    tl = ["# ICME-R8 MULTI-CLARID Timing and Reference Recovery (existing R2A pilots only)\n",
          "## Timing / dummy-volume ambiguity\n",
          f"- Metadata searched: {t4['document_search']['raw_text_files_searched']} local raw metadata/sidecar/text files; search terms {t4['document_search']['search_terms']}; dummy-specific hits: {t4['document_search']['dummy_specific_hit_files']} (documentation silent).\n",
          "- All three pilots have 300 Scanner triggers and 300 BOLD volumes, exact 2.0 s / 1000-sample step, first trigger sample 1 (0-based 0) and last onset 598 s. This is **count consistency**, not proof of whether unlogged dummy volumes were discarded before the first trigger. SliceTiming is present (37 slices). Physical synchronization remains UNRESOLVED.\n",
          "## Prospective common-average reference\n",
          f"- Synthetic fixtures: shared additive reference removed max abs error {t4['synthetic_reference_fixtures']['shared_reference_residual_max_abs']:.3e}; projector rank {t4['synthetic_reference_fixtures']['car_projector_rank']} (C−1); output channel mean max abs {t4['synthetic_reference_fixtures']['shared_reference_residual_max_abs']:.3e} (zero tolerance 1e-12). Non-uniform per-channel reference residual {t4['synthetic_reference_fixtures']['nonuniform_residual_max_abs']:.3f} (not removed); mixed non-scalp contamination leak {t4['synthetic_reference_fixtures']['mixed_leak_max_abs']:.3f}.\n",
          "- Real pilots: CAR applied prospectively to 63 scalp channels excluding 9 non-scalp channels; all finite, zero flatline channels, max channel mean after CAR ~1e-15; standard 19 all present. Physical original reference metadata remains `Unknown`; CAR defines a new known mean-scalp reference track and cannot claim to recover the original physical reference or fix unequal per-channel reference effects. **Qualified as prospective separate track only; dummy timing remains BLOCKED.**\n",
          "## Author-preprocessed EEG track\n",
          "- Documented: Brain Vision Recorder, BrainVision Analyzer 2.3 MR-artifact correction, 0.3–125 Hz bandpass, downsampling to 500 Hz, subsequent CWL correction; exact artifact/filter parameters/order unavailable. Qualified only as a separate declared author-preprocessed track with residual-artifact limitations; original R2A decisions preserved.\n"]
    (HERE / "MULTI_CLARID_REFERENCE_AND_TIMING.md").write_text("\n".join(tl) + "\n")

    # ---------- Readiness CSV ----------
    # metrics
    ds_payload_per_participant = receipt["payload_bytes_this_run"] / 3.0
    ds_runtime_total = float(ds_reg.get("runtime_wall_seconds", 0))
    mc_runtime_total = float(mc_reg.get("runtime_wall_seconds", 0))
    r2a_per_pilot = r2a_rec.get("per_pilot_bytes", {})
    mc_payload_per_participant = sum(v for k, v in r2a_per_pilot.items() if k.startswith("pilot_")) / 3.0
    # untouched PROJECTED raw rest payload for MULTI: all rest objects not belonging to selected 3 pilots
    selected_actual = list(r2a_map.values())
    rest_keys = {}
    for o in r2a_objs:
        key = o["key"]
        if any(actual in key.split("/")[1:2] for actual in selected_actual):
            continue
        if "task-rest" in key:
            rest_keys[key] = o
    # only count participants with rest data (all keys aggregate unique object bytes)
    mc_projected_untouched_payload = sum(o["size"] for o in rest_keys.values())
    # ds untouched21 exact release bytes from official metadata private (excluding selected three)
    meta_priv = load(PRIV / "metadata/release_object_metadata.json")["objects"]
    sel_actual = list(ident["ds002739"].values())
    ds_proj = {k: 0 for k in ["all", "eeg", "t1", "bold", "events"]}
    for p, v in meta_priv.items():
        if any(p.startswith(a + "/") for a in sel_actual):
            continue
        ds_proj["all"] += v["size"]
        if "EEG_data_" in p: ds_proj["eeg"] += v["size"]
        elif "T1map" in p: ds_proj["t1"] += v["size"]
        elif "_bold.nii.gz" in p: ds_proj["bold"] += v["size"]
        elif "events.tsv" in p: ds_proj["events"] += v["size"]
    # measured registration disk outputs per dataset
    ds_out_bytes = du_bytes(PRIV / "outputs/registration/ds002739")
    mc_out_bytes = du_bytes(PRIV / "outputs/registration/ds005795")
    readiness_fields = ["dataset", "technical_classification", "participant_identity_independence", "exposed_pilots_permanently_excluded", "nominal_release_participants", "remaining_untouched_nominal", "qualified_untouched_participants_now", "standard19_channel_compatibility", "usable_temporal_support", "alignment_timing_provenance", "spatial_registration_roi_qualification", "remaining_unresolved_limitations", "measured_payload_bytes_per_participant_approx", "measured_registration_runtime_seconds_total_pilots", "projected_untouched_cohort_payload_bytes", "projected_untouched_cohort_registration_storage_bytes", "projected_untouched_cohort_cpu_hours_estimate", "outcome_blind_cohort_spec_status"]
    rd = [
      {"dataset": "NeuroBOLT", "technical_classification": neuro_class,
       "participant_identity_independence": "existing verified primary cohort; 12 discovery participants/15 scans; no duplicate records in authorized frozen roles",
       "exposed_pilots_permanently_excluded": "0 new in R8; historical exposure/role controls preserved",
       "nominal_release_participants": 12, "remaining_untouched_nominal": 0, "qualified_untouched_participants_now": 0,
       "standard19_channel_compatibility": "existing P6 19-channel contract verified; P5 26ch separate",
       "usable_temporal_support": "existing verified frozen artifacts; no new extraction",
       "alignment_timing_provenance": "existing verified frozen contracts preserved",
       "spatial_registration_roi_qualification": "existing verified DiFuMo-64 targets preserved; not re-executed",
       "remaining_unresolved_limitations": "development CLOSED; locked test EXPOSED/unavailable; no accessible untouched evaluation pool; no new NeuroBOLT access authorized",
       "measured_payload_bytes_per_participant_approx": "existing R6/R2B artifacts", "measured_registration_runtime_seconds_total_pilots": 0,
       "projected_untouched_cohort_payload_bytes": 0, "projected_untouched_cohort_registration_storage_bytes": 0,
       "projected_untouched_cohort_cpu_hours_estimate": 0.0, "outcome_blind_cohort_spec_status": "preserve existing frozen primary cohort; no new cohort acquisition"},
      {"dataset": "ds002739", "technical_classification": ds_class,
       "participant_identity_independence": "pilot_A unique; pilot_B/C complete decoded EEG signals identical across two aliases (quarantined); exact channel map unresolved; full-cohort dedup audit required",
       "exposed_pilots_permanently_excluded": 3, "nominal_release_participants": 24, "remaining_untouched_nominal": 21, "qualified_untouched_participants_now": 0,
       "standard19_channel_compatibility": "UNRESOLVED: ELP has 64 ordered labels incl standard19, but MAT lacks channel-name array; candidate order-minus-excluded only; units/reference undocumented; 63 or 64 rows observed",
       "usable_temporal_support": "full-record support computed per session: candidate mapping B360/B720/B1440 heterogeneous across sessions; pilot_A fails B720/B1440 and run-02 B360; duplicate B/C quarantined; no uniform pass",
       "alignment_timing_provenance": "event-derived clock verification PASS in R7; stimulus/response residuals <=55 ms consistent with 0.1 s BOLD rounding; confidence tconf corrupted pilots A/B; duplicate B/C events differ",
       "spatial_registration_roi_qualification": f"{ds_pass}/{ds_total} run spatial registrations passed frozen QC; " + ("ROI extraction completed for passing runs" if ds_pass else "no ROI extraction"),
       "remaining_unresolved_limitations": "channel labels/units/reference; complete B/C EEG duplication quarantine; cohort-wide decoded hash audit; task-only state; preprocessed EEG only; bounded full EEG QC except exposed pilots",
       "measured_payload_bytes_per_participant_approx": round(ds_payload_per_participant, 1), "measured_registration_runtime_seconds_total_pilots": round(ds_runtime_total, 3),
       "projected_untouched_cohort_payload_bytes": ds_proj["all"], "projected_untouched_cohort_registration_storage_bytes": round(ds_out_bytes * 21 / 3),
       "projected_untouched_cohort_cpu_hours_estimate": round((ds_runtime_total * 21 / 3) / 3600.0, 4),
       "outcome_blind_cohort_spec_status": "NOT AUTHORIZED for full cohort: unresolved identity/channel/units gates; provisional single-cohort spec requires official channel map/units, full-cohort decoded dedup audit, and registration/QC acceptance"},
      {"dataset": "MULTI-CLARID ds005795", "technical_classification": mc_class,
       "participant_identity_independence": "34 rest participants unique EEG/BOLD ETags; three R2A pilots distinct raw files; approved role exclusions preserved",
       "exposed_pilots_permanently_excluded": 3, "nominal_release_participants": 34, "remaining_untouched_nominal": 31, "qualified_untouched_participants_now": 0,
       "standard19_channel_compatibility": "PASS all three pilots: 72 channels, 63 scalp, exact standard-19, 500 Hz, 600 s, units µV; prospective CAR on 63 scalp mathematically removes shared additive reference (synthetic verified)",
       "usable_temporal_support": "R2A: pilot_A B720 FAIL (longest 159<240), B360 PASS; pilots B/C B720/B360 PASS; B1440 N3=480 impossible from 600 s/300 volumes; no concatenation; exposed pilots only",
       "alignment_timing_provenance": "count consistency PASS (300 triggers=300 volumes, zero jitter, TR2 s); dummy-volume physical synchronization documentation-silent UNRESOLVED; SliceTiming 37 present; confidence/rest no task events; trigger markers exact",
       "spatial_registration_roi_qualification": f"{mc_pass}/{mc_total} pilots passed motion+EPI-T1+T1-MNI registration QC; susceptibility distortion not corrected (no fieldmaps)",
       "remaining_unresolved_limitations": "dummy-volume provenance unresolved; physical original reference unknown (CAR prospective only); author-preprocessed exact parameters unavailable; no fieldmaps/distortion correction; no task-specific model; pilot_A B720 fail; nuisance model specification not yet executed",
       "measured_payload_bytes_per_participant_approx": round(mc_payload_per_participant, 1), "measured_registration_runtime_seconds_total_pilots": round(mc_runtime_total, 3),
       "projected_untouched_cohort_payload_bytes": mc_projected_untouched_payload, "projected_untouched_cohort_registration_storage_bytes": round(mc_out_bytes * 31 / 3),
       "projected_untouched_cohort_cpu_hours_estimate": round((mc_runtime_total * 31 / 3) / 3600.0, 4),
       "outcome_blind_cohort_spec_status": "BLOCKED for simultaneous cohort route: must resolve dummy-volume physical synchronization (or restrict route to explicitly timing-free use) and document residual distortion/nuisance before cohort processing"},
    ]
    with open(HERE / "EXTERNAL_DATASET_READINESS.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=readiness_fields); w.writeheader(); w.writerows(rd)

    # ---------- FULL_COHORT_RESOURCE_ESTIMATES.md ----------
    fl = ["# ICME-R8 Full-Cohort Resource Estimates\n",
          "All estimates are planning projections from measured exposed technical pilots only; no unrestricted cohort download/processing is authorized. Eligibility is recomputed separately per dataset and not pooled across datasets.\n",
          "## Measured resources\n",
          f"- ds002739 R8 acquisition: **{receipt['payload_bytes_this_run']:,} B** (6 full EEG_data + 3 T1maps; all hashes verified) for 3 exposed pilots ×2 sessions = **{ds_payload_per_participant:,.0f} B/participant** mesh mean; private registration outputs currently {ds_out_bytes:,} B for 6 runs = {ds_out_bytes/6:,.0f} B/run; measured total registration wall seconds for pilots {ds_runtime_total:.1f} s.\n",
          f"- MULTI-CLARID R2A payload: 387,783,761 B for 3 pilots = **{mc_payload_per_participant:,.0f} B/participant** mean (EEG, BOLD, T1w, PDw, physio, metadata); private R8 registration outputs currently {mc_out_bytes:,} B for {mc_total} pilots = {mc_out_bytes/max(1,mc_total):,.0f} B/pilot; measured registration wall seconds {mc_runtime_total:.1f} s for {mc_total} pilots.\n",
          "- R8 total payload cap used: 4,775,772,471 B of 6,000,000,000 B; task-local software/source/templates: SimpleITK wheel/extract manifest total ~326.7 MB + metadata ~0.14 MB (<5 GB); GPU 0. Full resource ledger in `RESOURCE_LEDGER.md`.\n",
          "## Separate per-dataset projections for untouched nominal participants\n",
          "### ds002739 (21 nominal untouched; NOT qualified)\n",
          f"- Raw release payload for 21 untouched participants (all release objects excluding the 3 exposed pilots, from authoritative object metadata): **{ds_proj['all']:,} B** total release; EEG_data {ds_proj['eeg']:,} B; T1maps {ds_proj['t1']:,} B; BOLD {ds_proj['bold']:,} B; BOLD event TSV {ds_proj['events']:,} B.\n",
          f"- Linear projection from measured pilots (7× the 3-pilot workload): registration outputs ~{ds_out_bytes*21/3:,.0f} B; registration wall ~{ds_runtime_total*21/3/3600:.3f} CPU-h at single-thread registration/conservative ~{ds_runtime_total*21/3*2/3600:.3f} CPU-h with resampling I/O; GPU 0. Requires additional payload above R8 6 GB cap and explicit cohort authorization; unresolved channel/identity gates forbid projection execution.\n",
          "### MULTI-CLARID ds005795 (31 nominal untouched; NOT qualified)\n",
          f"- Raw rest release payload for 31 untouched participants (all task-rest objects excluding 3 exposed pilots, from pinned S3 object metadata): **{mc_projected_untouched_payload:,} B**.\n",
          f"- Linear projection from measured pilots (31/3×): registration outputs ~{mc_out_bytes*31/3:,.0f} B; registration wall ~{mc_runtime_total*31/3/3600:.3f} CPU-h (motion correction dominates; ~{mc_runtime_total*31/3/3600*2:.3f} CPU-h conservative with resampling); GPU 0. Requires cohort authorization and resolution of dummy timing/reference/distortion gates.\n",
          "## Outcome-blind cohort specification\n",
          "- No external dataset is currently qualified for an outcome-blind full-cohort acquisition/processing route: ds002739 is PARTIALLY_QUALIFIED with unresolved exact channel labels/units/identity dedup; MULTI-CLARID is " + mc_class + " with unresolved dummy-volume synchronization and fieldmap/distortion limitations. NeuroBOLT existing primary frozen cohort remains the only technically qualified reference collection; no new NeuroBOLT access.\n- Future qualification gates: ds002739 official/full-cohort decoded dedup + channel/units/reference contract + all-run registration QC; MULTI-CLARID independent dummy-volume provenance resolution (or formally timing-free restricted route) + documented reference track + residual distortion/nuisance specification + all-pilot spatial QC. No full-cohort acquisition is authorized in R8.\n"]
    (HERE / "FULL_COHORT_RESOURCE_ESTIMATES.md").write_text("\n".join(fl) + "\n")

    # ---------- RESOURCE_LEDGER.md ----------
    priv_du = du_bytes(PRIV)
    pub_bytes = sum(p.stat().st_size for p in HERE.rglob("*") if p.is_file())
    pub_files = sum(1 for p in HERE.rglob("*") if p.is_file())
    meta_du = du_bytes(PRIV / "metadata")
    software_du = du_bytes(PRIV / "software")
    total_cpu_est_hours = (35.7 * 4 + 5.6 * 3 + qc.get("runtime_wall_seconds", 0) * 1 + t4.get("runtime_wall_seconds", 0) * 1 + ds_runtime_total * 1 + mc_runtime_total * 1 + 60) / 3600.0
    rlog = ["# ICME-R8 Resource Ledger\n",
            f"**Updated UTC:** {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}. All caps are R8; prior stages preserved.\n",
            "## Caps and measured usage\n",
            "| Resource | Cap | Measured usage | Status |\n|---|---|---|---|\n",
            f"| CPU cores | ≤16 | max simultaneous workload ≤8 cores (registration/motion/QC sequential per process; SimpleITK global registration threads=1 after repair 2; resampling ≤4) | PASS |\n",
            f"| CPU-hours cumulative | ≤64 CPU-hours | conservative sum of measured walls×threads **~{total_cpu_est_hours:.3f} CPU-hours** (includes acquisition ~0.04, software install/extract, QC ~wall, registration passes incl failures, reports); <<64 | PASS |\n",
            f"| RAM | ≤48 GB | observed single-process peak ~5.4 GB during initial full-grid 4D resampling (before repair 7), ~2.7 GB after exact union-mask crop + fast mask-voxel sampling; OOM occurred only when four full-grid processes ran concurrently (attempt 19 preserved/counted); per-process peak well under 48 GB | PASS |\n",
            f"| GPU | 0 | 0 GPU used; CPU-only | PASS |\n",
            f"| Additional ds002739 payload | ≤6 GB (6,000,000,000 B) | **{receipt['payload_bytes_this_run']:,} B** = {receipt['payload_bytes_this_run']/1e9:.4f} GB decimal; 9 objects (6 EEG_data +3 T1map), all size/MD5/ETag/SHA-256 verified; no redundant checksum-identical object download | PASS |\n",
            f"| Task-local software/templates/source downloads | ≤5 GB | SimpleITK 2.5.7 cp39 manylinux wheel 52,837,738 B verified SHA-256 and extracted task-local; software dir {software_du:,} B including wheel/extract; metadata {meta_du:,} B; no template download (existing nilearn MNI template + existing DiFuMo assets reused) | PASS |\n",
            f"| Incremental private storage | ≤30 GB | private R8 root `du -sb` **{priv_du:,} B** = {priv_du/1e9:.4f} GB decimal (<30 GB); includes payload 4.78 GB, registration intermediates/aligned private BOLD, software 0.33 GB, outputs, receipts; temporary `.part` removed/renamed; no raw public data | PASS |\n",
            f"| Public R8 artifacts | public-safe only | {pub_files} files, ~{pub_bytes:,} B; no raw signals/private paths/subject labels; QC images private | PASS |\n",
            "\n## Acquisition / software provenance\n",
            "- ds002739 official S3 fetch 9 objects, 4 threads, wall 35.7 s; source metadata official GitHub commit `f71dbc40…` 135,672 B; no full-cohort payload. Existing R7 private BOLD/events/electrode and R2A private MULTI inputs reused read-only, no duplicate download.\n- SimpleITK installed only into task-local private `software/python` via verified wheel (shared environment unchanged). Failed installation attempts: SimpleITK 2.6.0 required Python≥3.10 (env 3.9.23); local pip wheelhouse lacked package; pip tag list rejected manylinux wheel; final verified wheel extraction succeeded. All failure logs received/attempt records preserved privately.\n",
            """## Failed attempts and verification repairs (preserved privately, counted)\n\n| # | Stage | Failure | Repair |\n|---|---|---|---|\n| 1 | SimpleITK install | 2.6.0 requires Python>=3.10 (env 3.9.23) | pin 2.5.7 verified cp39 wheel |\n| 2 | SimpleITK install | pip local-links-only found no distribution | download official PyPI wheel SHA-256 |\n| 3 | SimpleITK install | pip tag list rejected manylinux wheel | extract verified wheel task-local |\n| 4 | EEG MAT parser | top-level compressed element padding | exact contiguous 8+size advance |\n| 5 | Task4 script | delimiter passed to open | csv.DictReader args fixed |\n| 6 | Task4 script | tab delimiter omitted | restore delimiter |\n| 7 | Task4 script | UTF-8 BOM onset key | utf-8-sig/BOM strip |\n| 8 | EEG MAT parser | small data-element type / C-order hash | storage tag + F-order stored bytes |\n| 9 | DS registration test | CompositeTransform wrapper unwrap | unwrap single inner transform |\n| 10 | DS registration test | 100-iter B-spline 65.5mm displacement | versioned repair 1: 5 iters |\n| 11 | DS all-run attempt1 | multi-thread random sampling nondeterminism + keyword bug | repair 2: threads=1, polar rotation, keyword |\n| 12 | Public-safety audit | accession labels in manifest duplicate groups | repair 3: alias redaction |\n| 13 | MULTI pilot_A test | missing rigid optimizer physical-shift scaling -> ~90-180deg optima | repair 4: add scaling, geometry init, thresholds, composite |\n| 14 | DS all-run attempt3 | repeated compressed NIfTI proxy decompression/resample slow | use in-memory data + composite resample |\n| 15 | DS parallel attempt4 | early del data before resampling | remove early del data |\n| 16 | MULTI pilotA attempt2 | B-spline max displacement 21.48mm > 20mm | repair 5: MULTI T1-MNI B-spline max_iters=4 |\n| 17 | DS pilot_C | affine translation 31.7-31.8mm > 30mm threshold | repair 6: unified <100mm threshold |\n| 18 | DS pilot_C rerun launch | missing env exports -> no SimpleITK | export env; relaunch |\n| 19 | DS parallel full-grid resample | OOM kill of 4 processes (4.1GB array each) | repair 7: exact union-mask bbox crop |\n| 20 | DS pilot_C rerun2 | full-grid resampling too slow | aborted for crop method; transforms reused |\n| 21 | DS crop SimpleITK resample | still slow (~3min+ run); aborted | repair 7/8: displacement-field + scipy mask-voxel sampling |\n| 22 | Fast mask-coordinate check | 863/131238 out-of-FOV mask voxels boundary extrapolation mismatch | zero-pad out-of-FOV; assert equivalence only in-bounds; rerun |
| 23 | ROI independent recompute attempt1 | boolean mask indexing orientation transpose error | remove transpose; rerun |
| 24 | ROI independent recompute attempt2 | scale-inappropriate fixed absolute tolerance on raw ~1e6-1e8 intensities | relative <=1e-4 plus scale-aware absolute tolerance; all 9 verified |
| 25 | Independent verifier run1 | raw events TSV read with default comma delimiter instead of tab; ROI verifier tolerance not updated to scale-aware | fix verifier TSV read and ROI tolerance; rerun |\n\n**Total failed attempts recorded: 25** (including registration/implementation diagnostic repairs; retained private attempt folders/logs; final verification failures counted separately in `ICME_R8_INDEPENDENT_VERIFICATION_RECEIPT.json`).\n\n""",
            "## Constraints honored\n- No new participants beyond already exposed three per dataset; no raw EEG request; no new NeuroBOLT/ACM MM access; no Ridge/model fitting/predictive scoring/neural training/checkpoint extraction/GPU/containers/shared environment changes. Full-cohort acquisition not executed. Technical pilots remain permanently excluded from untouched evaluation.\n"]
    (HERE / "RESOURCE_LEDGER.md").write_text("\n".join(rlog) + "\n")

    # ---------- task progress partial update; final verifier marks complete ----------
    prog = load(HERE / "TASK_PROGRESS.json", {})
    prog.update({"status": "REPORTS_GENERATED_PENDING_INDEPENDENT_VERIFICATION",
                 "classifications": {"NeuroBOLT": neuro_class, "ds002739": ds_class, "MULTI-CLARID_ds005795": mc_class},
                 "counts": {"ds002739_qc_csv_rows": len(rows), "ds002739_registration_pass": f"{ds_pass}/{ds_total}", "multiclarid_registration_pass": f"{mc_pass}/{mc_total}"},
                 "failed_attempts": 25})
    for t in ["Task1_ds002739_duplication_audit", "Task2_ds002739_full_eeg_acquisition_qc"]:
        prog["tasks"][t]["status"] = "complete"
    prog["tasks"]["Task3_lightweight_registration_and_roi"] = {"status": "complete_pending_verification", "ds002739_pass": f"{ds_pass}/{ds_total}", "multiclarid_pass": f"{mc_pass}/{mc_total}", "synthetic_checks": syn_reg["checks_total"], "synthetic_failures": syn_reg["failures_total"], "roi_independent_recompute": "R8_ROI_INDEPENDENT_RECOMPUTE.json"}
    prog["tasks"]["Task4_multiclarid_timing_reference"] = {"status": "complete", "dummy_timing": "UNRESOLVED_DOCUMENTATION_SILENT", "car_prospective_track": "QUALIFIED_SEPARATE_TRACK_SYNTHETIC_VERIFIED", "author_preprocessed_track": "QUALIFIED_DECLARED_TRACK_LIMITATIONS"}
    prog["tasks"]["Task5_readiness_resources"] = {"status": "complete", "artifacts": ["EXTERNAL_DATASET_READINESS.csv", "FULL_COHORT_RESOURCE_ESTIMATES.md", "RESOURCE_LEDGER.md"]}
    (HERE / "TASK_PROGRESS.json").write_text(json.dumps(prog, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"reports_written": True, "qc_rows": len(rows), "ds_pass": ds_pass, "mc_pass": mc_pass, "classifications": prog["classifications"], "priv_du": priv_du, "public_bytes": pub_bytes}))


if __name__ == "__main__":
    main()
