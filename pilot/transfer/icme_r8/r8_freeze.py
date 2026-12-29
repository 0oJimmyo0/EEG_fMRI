"""ICME-R8 Task 0/1 freeze: contracts, acquisition allowlist, software/template plan, resources before execution."""
from __future__ import annotations
import hashlib, json, os, pathlib, subprocess, time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ["ICME_R8_PRIVATE_ROOT"])
R7 = WT.parent / "runs/icme-r7-internal"
R2A = WT.parent / "runs/icme-r2a-multiclarid"
META = PRIV / "metadata"

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def main():
    # Private identity map derived from existing read-only R7 and R2A private alias maps.
    r7map = json.loads((R7 / "pilot_map_private.json").read_text())
    r2amap = json.loads((R2A / "receipts/private_allowlist.json").read_text())["pilot_map_private"]
    identity = {
        "ds002739": {f"ds002739_pilot_{k.split('_')[1]}": v for k, v in r7map.items() if k.startswith("pilot_")},
        "ds005795": {f"multiclarid_pilot_{k.split('_')[1]}": v for k, v in r2amap.items() if k.startswith("pilot_")},
        "note": "Private alias-to-accession map; never committed. Reused existing R7/R2A technical pilot bindings.",
    }
    (PRIV / "identity_map_private.json").write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
    meta = json.loads((META / "release_object_metadata.json").read_text())
    objs = meta["objects"]
    eeg_entries = []
    t1_entries = []
    for ds_alias, actual in identity["ds002739"].items():
        for run in ("01", "02"):
            p = f"{actual}/EEG/EEG_data_{actual}_run-{run}.mat"
            v = objs[p]
            eeg_entries.append({"dataset": "ds002739", "public_alias": ds_alias, "path_public": f"{ds_alias}/EEG/EEG_data_{ds_alias}_run-{run}.mat",
                                "private_path": p, "size_bytes": v["size"], "md5": v["md5"], "checksum_kind": "official_git_annex_md5",
                                "s3_key": f"ds002739/{p}", "acquisition_mode": "full_complete_file"})
        # anatomical T1map path: normal or run-specific; discover from object list for this subject
        t1paths = sorted(p for p in objs if p.startswith(actual + "/anat/") and "T1map" in p)
        assert len(t1paths) >= 1, (actual, t1paths)
        # acquire all T1map variants for selected subject (one subject has two run-specific maps if selected; here 3 pilots have one each)
        for tp in t1paths:
            v = objs[tp]
            t1_entries.append({"dataset": "ds002739", "public_alias": ds_alias, "path_public": f"{ds_alias}/anat/{os.path.basename(tp).replace(actual, ds_alias)}",
                               "private_path": tp, "size_bytes": v["size"], "md5": v["md5"], "checksum_kind": "official_git_annex_md5",
                               "s3_key": f"ds002739/{tp}", "acquisition_mode": "full_complete_file_anatomical_qc"})
    allow = eeg_entries + t1_entries
    total_allow = sum(e["size_bytes"] for e in allow)
    assert total_allow <= 6_000_000_000, total_allow
    (PRIV / "acquisition_allowlist_private.json").write_text(json.dumps({"allowlist": allow, "total_bytes": total_allow}, indent=2, sort_keys=True) + "\n")
    # Full cohort size authoritative from object metadata
    all_bytes = sum(v["size"] for v in objs.values())
    eeg_all_bytes = sum(v["size"] for p, v in objs.items() if "EEG_data_" in p)
    bold_all_bytes = sum(v["size"] for p, v in objs.items() if "_bold.nii.gz" in p)
    t1_all_bytes = sum(v["size"] for p, v in objs.items() if "T1map.nii.gz" in p)
    eegall = {p: v for p, v in objs.items() if "EEG_data_" in p}
    from collections import defaultdict
    md5g = defaultdict(list); sizeg = defaultdict(list)
    for p, v in sorted(eegall.items()):
        md5g[v["md5"]].append(p); sizeg[v["size"]].append(p)
    dup_md5 = [g for g in md5g.values() if len(g) > 1]
    dup_size = [sorted(g) for s, g in sizeg.items() if len(g) > 1]
    meta_hashes = {f: {"sha256": sha_file(META / f), "size_bytes": (META / f).stat().st_size}
                   for f in sorted(os.listdir(META)) if (META / f).is_file()}
    # public allowlist redacted
    allow_public = [{"dataset": e["dataset"], "public_alias": e["public_alias"], "path_public": e["path_public"],
                     "size_bytes": e["size_bytes"], "md5": e["md5"], "checksum_kind": e["checksum_kind"],
                     "acquisition_mode": e["acquisition_mode"]} for e in allow]
    src_manifest = {
        "schema": "icme-r8-source-manifest-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ds002739": {"openneuro_version": "1.0.0", "doi": "10.18112/openneuro.ds002739.v1.0.0", "license": "CC0",
                     "github_commit": meta["commit"], "tree_entries": meta["n_blobs"] + meta["n_dirs"], "n_blobs": meta["n_blobs"],
                     "metadata_sha256": meta_hashes,
                     "release_bytes": {"all_objects": all_bytes, "all_48_eeg_data": eeg_all_bytes, "all_bold": bold_all_bytes, "all_t1maps": t1_all_bytes},
                     "all_48_eeg_data_metadata": {"n_objects": len(eegall), "n_unique_md5": len(md5g), "duplicate_md5_groups": dup_md5,
                                                   "size_groups_with_multiplicity": dup_size},
                     "selected_allowlist_public": allow_public, "selected_allowlist_bytes": total_allow,
                     "reused_readonly_from_r7_private": ["6 BOLD NIfTI", "6 BOLD event TSVs", "6 EEG event MAT", "electrode_info.elp"]},
        "ds005795": {"openneuro_version": "1.0.0", "doi": "10.18112/openneuro.ds005795.v1.0.0", "license": "CC0",
                     "note": "Existing R2A private pilots reused read-only; no new payload/download/participants."},
        "software_and_templates": {
            "python_env": "existing conda environment with nibabel 5.3.2, nilearn 0.12.0, numpy 1.24.3, scipy 1.13.1 (read-only use)",
            "registration_library": {"name": "SimpleITK", "pin": "2.5.7", "install": "SHA-256 verified cp39 manylinux2014 wheel extracted into task-local private software/python; no shared-environment change",
                                     "official_docs": ["https://simpleitk.readthedocs.io/en/master/Documentation/docs/source/registrationOverview.html",
                                                       "https://simpleitk.readthedocs.io/en/master/RegistrationOverview.html",
                                                       "https://simpleitk.readthedocs.io/en/master/Documentation/docs/source/registrationOverview.html"],
                                     "size_cap_bytes": 150000000},
            "templates_reused_existing": {"MNI152_T1_2009c_sym_1mm": {"source": "existing nilearn package data mni_icbm152_t1_tal_nlin_sym_09a_converted.nii.gz",
                                                                           "fixed_registration_grid": "resampled to DiFuMo-64 2mm grid 104x123x104 using existing nilearn.image.resample_img",
                                                                           "no_download": True},
                                          "DiFuMo64_2mm_maps": {"sha256": "c16cd4d84d648be1d6c09719def825fc0028d852b4302e2e4784739f3ee0f0f5",
                                                                  "shape": [104, 123, 104, 64], "zooms": [2, 2, 2, 1], "sform_code": 2}},
        },
        "resources": {"cpu_cores": 16, "ram_gb": 48, "cpu_hours_cumulative": 64, "gpu": 0,
                      "additional_ds002739_payload_bytes": 6000000000, "task_local_software_templates_source_bytes": 5000000000,
                      "incremental_private_storage_bytes": 30000000000},
    }
    (HERE / "SOURCE_MANIFEST_R8.json").write_text(json.dumps(src_manifest, indent=2, sort_keys=True) + "\n")
    src_sha = sha_file(HERE / "SOURCE_MANIFEST_R8.json")
    spec = {
        "schema": "icme-r8-frozen-technical-spec-v1", "stage": "ICME-R8", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "starting_head": "ad272d56bdac3f2cf32b4e9fc33ffc8bb5edc9de", "source_manifest_sha256": src_sha,
        "scope": "Technical recovery and qualification only; no model fitting, EEG-BOLD association, predictive scoring, neural training, checkpoint extraction, new participants, unrestricted cohort download, or raw EEG requests.",
        "preserved": ["NeuroBOLT frozen existing cohort; no new NeuroBOLT/ACM MM access", "All R1-R7 public artifacts and blockers; R2A/R7 private roots read-only"],
        "public_aliases": {"ds002739": list(identity["ds002739"].keys()), "ds005795": list(identity["ds005795"].keys()),
                           "policy": "Actual accession labels and raw paths stay only in private identity map outside Git."},
        "ds002739": {
            "role": "task-based transportability candidate", "three_exposed_pilots_permanently_excluded": True,
            "acquisition": {"additional_cap_bytes": 6000000000, "selected_allowlist_bytes": total_allow,
                            "files": "6 complete EEG_data MAT (both sessions x 3 pilots) + 3 anatomical T1map files for anatomical suitability; no new BOLD/events because R7 copies reused read-only",
                            "checksum": "verify byte size, MD5 (annex/S3 ETag), SHA-256; skip only checksum-identical objects; all selected objects have unique MD5, so all are acquired",
                            "source_url_base": "https://s3.amazonaws.com/openneuro.org/"},
            "identity_audit": {
                "all_48_eeg_objects_inventory": "official tree/annex metadata inspected before additional signal download",
                "pilot_BC_prior_evidence": "R7 prefixes from two pilot recordings had identical decompressed Y sample hashes; compressed bytes after 136-byte MATLAB header and 4 MiB suffix matched in R7",
                "full_checks": ["compare complete compressed-file SHA-256/MD5/size", "compare complete MATLAB header bytes", "compare decompressed complete Y matrix hashes/dimensions/values via two independent parsers", "compare nested MAT fields chnan/crr_channels/fd/fs/fsr/nanidx", "compare EEG events/behavioral values and BOLD header geometry across aliases"],
                "quarantine_rule": "If decoded complete EEG signals are identical across distinct participant aliases, quarantine those aliases as duplicate/unresolved identity; do not substitute pilots or count them as independent.",
            },
            "eeg_qc": {
                "matlab_parsers": ["scipy.io.loadmat", "independent custom MAT v5 zlib/tag parser"],
                "report_fields": ["dimensions/classes/nested fields", "exact row-to-electrode labels (not inferred from nominal row order)", "excluded/NaN channel indices and indexing semantics", "sampling frequency/units/reference/duration", "full-record finite/flatline/clipping/contamination statistics", "complete-signal duplicate equality across pilots", "event/behavioral pairing integrity"],
                "support_rule": {"matlab_indexing": "convert 1-based event sample indices explicitly to 0-based samples", "resampling": "deterministic anti-aliased 1000->200 Hz FIR decimation (5:1) preserving event times", "window": "16-s (3200 samples at 200 Hz), four ordered bins, inclusive 3201 centering rule where applicable; event-centered/target-frame support documented",
                                 "contamination": "same declared rule as R2A: required-19 band-limited signal, 16-s/2-s frame RMS threshold median+6*IQR, SPM-HRF propagation; contiguous valid frames require full support and non-overlap",
                                 "requirements_frames": {"B360": {"N3": 120, "N6": 60, "N9": 40}, "B720": {"N3": 240, "N6": 120, "N9": 80}, "B1440": {"N3": 480, "N6": 240, "N9": 160}},
                                 "full_record_required": True},
            },
            "registration": {
                "precondition": "full BOLD/events/electrode R7 files + R8 T1map headers; determine actual EPI coordinates independently of grid equality",
                "standard_template": "existing nilearn MNI152 T1 2009c symmetric 1mm file resampled with nilearn.image.resample_img to DiFuMo-64 2mm grid (104x123x104, affine from maps.nii.gz); fixed registration image saved private",
                "pipeline": [
                    "construct mean EPI per run across all 771 volumes (float64 mean preserving affine) in native EPI space",
                    "SimpleITK registration fixed=MNI template 2mm, moving=mean EPI: rigid Euler3D (CenteredTransformInitializer MOMENTS; Mattes MI 50 bins; random sampling 20% seed 20261221; linear interpolation; shrink [4,2,1], smoothing [2,1,0] mm; RegularStepGradientDescent lr=2.0 minStep=1e-4 iterations=200 relaxation=0.5)",
                    "affine stage initialized from rigid: AffineTransform(3), same MI metric/sampling/interpolation, RegularStepGradientDescent lr=1.0 minStep=1e-4 iterations=200 relaxation=0.5",
                    "apply affine transform to moving mean EPI on fixed grid; coarse B-spline stage between fixed MNI template and affine-aligned EPI: BSplineTransform grid spacing [60,60,60] mm order 3; Mattes MI 50 bins; random sampling 20%; LBFGSB gradient tolerance 1e-5, max 100 iterations, max 5 corrections, max 1000 function evaluations, cost convergence 1e7",
                    "compose physical transform fixed->moving explicitly and verify direction with synthetic control point fixture before real use; never equate header-affine resampling with registration",
                    "resample mean EPI and full 4D BOLD runs to DiFuMo-64 2mm grid using the verified composed transform (linear interpolation; no B-spline multi-modal cost beyond frozen stage; no EEG-based optimization)",
                ],
                "acceptance": ["all transforms finite; affine linear-part determinant in [0.25,4.0]; rigid rotation <45 deg; translation <30 mm",
                               "normalized mutual information (64 bins) final > initial and final >= affine - 1e-4; brain-mask Dice (template T1 brain mask vs resampled EPI Otsu mask) >=0.35",
                               "B-spline displacement magnitude <=20 mm and finite-difference Jacobian determinant >0.1 on subsampled fixed grid",
                               "atlas coverage: every DiFuMo-64 map has >=1 in-FOV nonzero EPI voxel after resampling; median map positive-weight coverage >=0.50; no all-zero target timeseries",
                               "private anatomical overlay montage/QC images saved for researcher inspection (not committed)"],
                "failure_rule": "Failed acceptance band -> preserve attempt, do not claim spatial qualification; any alternative anatomical path requires versioned additive spec/repair and same QC.",
            },
            "roi_extraction": {"tool": "existing nilearn 0.12.0 NiftiMapsMasker", "maps": "DiFuMo64 2mm maps", "mask": "any maps>0", "parameters": "allow_overlap=True, standardize=False, standardize_confounds=True, detrend=False, high_variance_confounds=False, resampling_target='data'", "output_shape_per_run": [771, 64], "private_outputs_only": True},
        },
        "ds005795": {
            "role": "resting-state reduced-budget replication candidate", "use_existing_r2a_three_pilots_only": True,
            "no_new_payload": True,
            "motion_and_registration": {
                "motion_correction": "SimpleITK rigid Euler3D per BOLD volume registered to volume-0 reference using correlation metric, linear interpolation, geometry centered initializer, multires [2,1]/[1,0], RegularStepGradientDescent lr=1.0 minStep=1e-4 iterations=100 relaxation=0.5; resample each volume onto reference; save parameters and QC",
                "EPI_to_T1": "SimpleITK mean motion-corrected EPI (moving) registered to skull-containing T1w (fixed) via rigid+affine image registration with Mattes MI 50 bins, random 20% seed 20261222, multires [4,2,1]/[2,1,0]; save transform and overlay QC",
                "T1_to_MNI": "SimpleITK T1w (moving) to existing MNI152 2mm template (fixed) via rigid+affine+coarse B-spline [60,60,60] mm exactly as ds002739 stages; save transform",
                "transform_direction": "SimpleITK convention fixed->moving verified with synthetic landmarks; resample EPI to MNI grid using composed fixed-to-moving transform T_MNI_to_T1 followed by T_T1_to_EPI; no affine-header substitution",
                "acceptance": ["900 volume rigid fits finite; max rotation <10 deg, max translation <10 mm; >=95% volumes final correlation >= initial-0.02",
                               "EPI-T1/T1-MNI finite transforms, det in [0.25,4.0], rigid rotation <45 deg, translation <30 mm; MI final > initial; T1 brain mask Dice >=0.35",
                               "B-spline displacement <=20 mm and Jacobian det >0.1; DiFuMo-64 coverage median >=0.50, every map >=1 valid voxel; private overlays saved"],
                "distortion_limitations": {"fieldmaps_present": False, "slice_timing_source": "task-rest_bold.json SliceTiming if present; assess, do not silently omit", "distortion_correction": "not performed because no fieldmap; report residual susceptibility distortion limitation"},
                "nuisance_regression": "Inspect existing BOLD events/JSON for motion parameters; if absent derive rigid motion parameters from motion correction; define candidate nuisance matrix (6 motion+derivatives? only report requirement, no model fitting); no nuisance regression to be hidden inside target extraction (DiFuMo raw target series)",
            },
            "roi_extraction": {"tool": "nilearn NiftiMapsMasker same frozen parameters as ds002739", "output_shape_per_run": [300, 64], "private_outputs_only": True},
            "timing_reference_recovery": {
                "timing": "recheck official README/CHANGES/sidecars/BrainVision markers; distinguish trigger count consistency from physical dummy-volume synchronization; unresolved stays unresolved; no EEG-BOLD prediction-based offset selection",
                "common_average_reference": "prospective CAR on the 63 scalp channels excluding non-scalp ECG/EOG/EMG/CWL/GSR channels; mathematical projection P=I-11^T/C removes any shared additive reference r(t)*1 exactly; synthetic fixtures test exact invariance, rank C-1, and failure under non-shared per-channel reference; real pilot CAR outputs QC (finite/flatline/RMS) without claiming recovery of undocumented physical reference",
                "author_preprocessed_track": "qualify as separate declared processing track with unavailable exact BrainVision Analyzer parameters and residual artifact limitations; preserve original R2A decisions",
            },
        },
        "independent_verification": {"must_recompute": ["file hashes/caps", "full MAT structure/duplicate equality", "channel mapping/event timing/support", "registration transforms/QC metrics/ROI extraction identities", "synthetic reference invariance", "readiness arithmetic per dataset", "public safety/no private paths or identifiers"],
                                     "receipt": "ICME_R8_INDEPENDENT_VERIFICATION_RECEIPT.json"},
        "resources": {"cpu_cores_max": 16, "ram_gb_max": 48, "cpu_hours_cumulative_max": 64, "gpu": 0,
                      "additional_ds002739_payload_bytes_max": 6000000000, "task_local_software_templates_source_bytes_max": 5000000000,
                      "incremental_private_storage_bytes_max": 30000000000,
                      "quota_check_before_acquisition": True, "count_failed_attempts_verification_temp_storage": True},
        "deliverables_required": ["FROZEN_R8_SPEC.json", "DATASET_IDENTITY_AUDIT.md", "EEG_DUPLICATION_AUDIT.md", "EEG_CHANNEL_AND_TIMING_QC.csv",
                                  "SPATIAL_REGISTRATION_AUDIT.md", "ROI_EXTRACTION_VERIFICATION.md", "EXTERNAL_DATASET_READINESS.csv",
                                  "FULL_COHORT_RESOURCE_ESTIMATES.md", "TASK_PROGRESS.json", "RESOURCE_LEDGER.md",
                                  "independent verification scripts and receipts"],
    }
    (HERE / "FROZEN_R8_SPEC.json").write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    spec_sha = sha_file(HERE / "FROZEN_R8_SPEC.json")
    prog = {"schema": "icme-r8-task-progress-v1", "stage": "ICME-R8", "status": "FROZEN",
            "starting_head": "ad272d56bdac3f2cf32b4e9fc33ffc8bb5edc9de", "spec_sha256": spec_sha,
            "tasks": {
                "Task0_freeze": {"status": "complete", "spec_sha256": spec_sha, "source_manifest_sha256": src_sha},
                "Task1_ds002739_duplication_audit": {"status": "pending"},
                "Task2_ds002739_full_eeg_acquisition_qc": {"status": "pending"},
                "Task3_lightweight_registration_and_roi": {"status": "pending"},
                "Task4_multiclarid_timing_reference": {"status": "pending"},
                "Task5_readiness_resources": {"status": "pending"},
                "Task6_independent_verification": {"status": "pending"}},
            "failed_attempts": 0}
    (HERE / "TASK_PROGRESS.json").write_text(json.dumps(prog, indent=2, sort_keys=True) + "\n")
    quota = subprocess.run(["quota", "-s"], capture_output=True, text=True).stdout
    (PRIV / "logs" / "quota_before_r8.txt").write_text(quota)
    print(json.dumps({"decision": "R8_FREEZE_COMPLETE", "allow_bytes": total_allow, "allow_files": len(allow), "man_sha": src_sha, "spec_sha": spec_sha}))

if __name__ == "__main__":
    main()
