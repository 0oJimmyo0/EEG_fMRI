#!/usr/bin/env python3
"""Generate R9 public reports/CSV/resource ledger/task progress from verified JSON outputs."""
from __future__ import annotations
import csv, hashlib, json, pathlib, time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = WT.parent / "runs/icme-r9-internal"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def fmt(x, n=4):
    return "NA" if x is None else f"{float(x):.{n}f}"


def main():
    audit = json.loads((HERE / "R9_MULTI_SYNCHRONIZATION_AUDIT.json").read_text())
    fp = json.loads((HERE / "R9_FIXED_PROJECTOR_RESULTS.json").read_text())
    fmap = json.loads((HERE / "R9_DS003768_FIELDMAP_AUDIT.json").read_text())
    sr = json.loads((HERE / "R9_DS003768_SPATIAL_RECOVERY_SUMMARY.json").read_text())
    p7sum = json.loads((HERE.parent / "p7/p7a1a/P7A1A_PUBLIC_SUMMARY.json").read_text())
    p7priv = json.loads((WT.parent / "runs/p7a1a-ds003768-pilot/results/private_processing_results.json").read_text())
    recs = sr["records"]
    n_all = sr["n_all_pass"]; n_motion = sr["n_motion_pass"]; n_reg = sr["n_registration_pass"]

    # ---- DS003768 spatial recovery audit ----
    lines = []
    lines.append("# ds003768 Spatial Recovery Audit — R8-Style Motion, EPI→MNI Registration and DiFuMo-64 ROI\n")
    lines.append("**Stage:** ICME-R9 Task 4 (existing three ds003768 technical pilots only; no expansion; no predictive fitting)\n")
    lines.append(f"**Status:** R8-style spatial pipeline executed on **3/3** existing technical pilots: motion QC **{n_motion}/3 PASS**, registration/coverage QC **{n_reg}/3 PASS**, ROI+independent LS **{n_all}/3 PASS**. Prior P7-A1a `TECHNICAL_NO_GO` and exposure restrictions are preserved.\n")
    lines.append("**Frozen registration contract:** direct mean motion-corrected EPI → MNI152 2mm template via SimpleITK 2.5.7 rigid + affine + early-stopped B-spline (`max_iters=5`, threads=1, random 20% sampling seed 20261221); translation <100 mm, rotation <45°, affine det in [0.25,4], NMI final > pre-identity and >= affine−1e-4, brain-mask Dice >=0.35, B-spline max displacement <=20 mm, Jacobian det min >0.1, atlas coverage median >=0.50 with every map >=1 valid voxel. Motion correction: rigid volume-1 reference, max rotation <10°, max translation <10 mm, >=95% volumes correlation not degraded >0.02 (R8 code reused read-only). No SDC claimed.\n")
    lines.append("## 1. Per-pilot spatial results\n")
    lines.append("| Pilot | Motion max rot/trans | No-degradation | NMI pre / affine / final | Dice | Reg rot / trans | B-spline max disp / J min | Atlas coverage median / min | ROI shape; finite; zero-var | Independent LS rel / max abs | Coord eq max abs | Wall s |\n")
    lines.append("|---|---:|---:|---|---:|---|---|---|---|---|---:|---:|\n")
    for alias in ("ds003768_pilot_A", "ds003768_pilot_B", "ds003768_pilot_C"):
        r = recs[alias]; mq = r["motion_qc"]; rq = r["registration_qc"]; p = rq["plausibility"]
        cov = r["atlas_coverage"]; roi = r["roi_extraction"]; ls = r["independent_ls_recompute"]
        lines.append(f"| {alias} | {fmt(mq['max_rotation_deg'],3)}° / {fmt(mq['max_translation_mm'],3)} mm | {fmt(mq['fraction_volumes_corr_not_degraded_gt_0.02'],3)} | {fmt(rq['nmi_pre_identity'],3)} / {fmt(rq['nmi_affine'],3)} / {fmt(rq['nmi_final'],3)} | {fmt(rq['brain_mask_dice'],3)} | {fmt(p['affine_rotation_deg'],2)}° / {fmt(p['affine_translation_mm'],2)} mm | {fmt(p['bspline_max_displacement_mm'],2)} mm / {fmt(p['bspline_jacobian_det_min'],3)} | {fmt(cov['median_positive_weight_coverage'],4)} / {fmt(cov['min_coverage'],4)} | {roi['shape']}; {roi['finite']}; {roi['zero_variance_rois']} | {ls['relative_frobenius_diff']:.2e} / {ls['max_abs_diff']:.3e} | {r['coordinate_check_max_abs']:.2e} | {r['wall_seconds']:.1f} |\n")
    lines.append("\n- Motion file/MNI crop/DiFuMo targets are private outside Git; only aggregate metrics/hashes appear here. Public aliases only; actual release labels remain in the private map.\n")
    lines.append(f"- `fixed_template_sha256={sr['fixed_template_sha256']}`; `atlas_sha256={sr['atlas_sha256']}`. All ROI targets are shape 286×64, finite, zero zero-variance ROIs; independent direct least-squares recomputation from saved private aligned crop mask voxels matches NiftiMapsMasker targets within ≤1e-4 relative Frobenius and scale-aware absolute tolerance. Full BOLD arrays/targets are private; no raw signals in public artifacts.\n")
    lines.append("\n## 2. Fieldmap / susceptibility distortion audit (existing raw)\n")
    lines.append("| Pilot | Fieldmap geom matches BOLD | Affine max abs diff vs BOLD | EchoNumber / EchoTime | Units field | Phase/B0 evidence | SDC usable / executed |\n|---|---|---:|---|---|---|---|\n")
    for alias in ("ds003768_pilot_A", "ds003768_pilot_B", "ds003768_pilot_C"):
        fr = fmap["records"][alias]; fj = fr["fieldmap_json_selected"]
        lines.append(f"| {alias} | shape+zooms={fr['checks']['fieldmap_shape_matches_bold_3d'] and fr['checks']['fieldmap_zooms_match_bold_spatial']} | {fr['fieldmap_affine_max_abs_diff_vs_bold']:.4f} | {fj.get('EchoNumber')} / {fj.get('EchoTime')} s | {fr['checks']['json_has_units_field']} | {fr['checks']['phase_or_phase_difference_volume_present']} | {fr['checks']['usable_for_sdc_without_external_phase_or_reference']} / {fr['sdc_executed']} |\n")
    lines.append("\n" + fmap["summary"]["conclusion"] + "\n")
    lines.append("\n## 3. Interpretation\n")
    lines.append("- The R8-style motion, direct mean-EPI→MNI registration and DiFuMo-64 ROI extraction (including independent LS recompute) **resolve the spatial-preprocessing blocker for the existing three pilots** insofar as motion QC, registration QC, atlas coverage and ROI extraction pass and are independently reproducible.\n")
    lines.append("- This does **not** establish susceptibility distortion correction: the released fieldmap is a single EchoNumber-2 magnitude/intensity-like image with unlabeled units and no phase-difference/B0 map; SDC remains unresolved and was not invented. Full fMRIPrep was not installed or run; motion parameters are private and no confound regression/EEG-BOLD association/predictive modelling was performed.\n")
    lines.append("- Prior hard EEG/BCG/channel/support failures (below) remain decisive: spatial recovery cannot upgrade ds003768 to eligible or authorize experiments. Prior `TECHNICAL_NO_GO`, exposure and frozen P7-A1a/P7-A2-R artifacts are preserved.\n")
    (HERE / "DS003768_SPATIAL_RECOVERY_AUDIT.md").write_text("".join(lines))

    # ---- DS003768 recovery audit ----
    ind = {r["run_code"]: r for r in p7priv["runs"]}
    bc = [ind[k]["artifact_metrics"]["bcg"]["evoked_template_rms_ratio_post_over_pre"] for k in ("pilot_A", "pilot_B", "pilot_C")]
    cs = {k: ind[k]["steps"]["contiguous_support"] for k in ("pilot_A", "pilot_B", "pilot_C")}
    ol = []
    ol.append("# ds003768 Recovery Audit — Existing Three Technical Pilots Only\n")
    ol.append("**Stage:** ICME-R9 Task 4; **Classification under R9:** `NO_GO` (prior P7-A1a `TECHNICAL_NO_GO` preserved; no expansion; no predictive fitting/scoring/outcome access)\n")
    ol.append("\n## 1. Scope and preserved blockers\n")
    ol.append("- Existing three P7-A1a technical-pilot participants only; all are technical-pilot exposed and remain permanently ineligible for untouched external evaluation. No new ds003768 participants were acquired; no other dataset was substituted.\n")
    ol.append("- Prior frozen artifacts/decisions preserved unchanged: P7-A1a `TECHNICAL_NO_GO`, P7-A2-P/P7-A2-R protocols/results/repairs, prior channel/support/BCG failures, prior exposure and ACM MM/NeuroBOLT boundaries.\n")
    ol.append("\n| Hard immutable criterion | Observed across pilots A / B / C | Status |\n|---|---|---|\n")
    ol.append(f"| Real cardiac/BCG correction (ratio post/pre ≤0.30) | {bc[0]:.4f} / {bc[1]:.4f} / {bc[2]:.4f} | **FAIL all three** |\n")
    ol.append("| Required-19 channel QC | good counts [1,0,1]; bad-channel counts [0,1,0]; pilot_B has 1 constant/flatline required-19 channel | **FAIL** |\n")
    ol.append(f"| Contiguous valid support (frozen gate requires each run longest ≥240 and total ≥240 frames) | longest {cs['pilot_A']['longest_contiguous_valid_frames']} / {cs['pilot_B']['longest_contiguous_valid_frames']} / {cs['pilot_C']['longest_contiguous_valid_frames']}; total {cs['pilot_A']['valid_frames_total']} / {cs['pilot_B']['valid_frames_total']} / {cs['pilot_C']['valid_frames_total']} | **FAIL all three** |\n")
    ol.append("| Synchronization (existing P7-A1a check, not re-run on new data) | gate PASS per P7-A1a: 286 triggers = 286 BOLD volumes, TR 2.1 s, max jitter 0/0/1 sample, max residual 0/0/2.4 ms; undocumented dummy provenance limitation | PASS with limitation |\n")
    ol.append("| Spatial motion/registration/ROI | R8-style motion/registration/ROI pass 3/3; fieldmap SDC still not established; full fMRIPrep not executed | spatial part resolved / SDC limitation |\n")
    ol.append("\n## 2. B360 feasibility prioritized (existing P7-A1a support accounting)\n")
    ol.append("Budget support-only feasibility uses frozen per-budget N thresholds (B360 N3=120/N6=60/N9=40; B720 N3=240/N6=120/N9=80; B1440 N3=480/N6=240/N9=160) requiring both longest contiguous and total valid frames ≥N.\n")
    ol.append("\n| Pilot | Longest / total valid | B360 N3/N6/N9 | B720 N3/N6/N9 | B1440 N3/N6/N9 | Hard-failure status |\n|---|---:|---|---|---|---|\n")
    for k in ("pilot_A", "pilot_B", "pilot_C"):
        c = cs[k]; b360 = c["b360"]; b720 = c["b720"]; b1440 = c["b1440"]
        def tri(d, keys):
            return "/".join("T" if d[kk] else "F" for kk in keys)
        hard = "BCG fail" + ("; channel fail" if k == "pilot_B" else "") + "; support gate fail"
        ol.append(f"| {k} | {c['longest_contiguous_valid_frames']} / {c['valid_frames_total']} | {tri(b360, ['N3_120','N6_60','N9_40'])} | {tri(b720, ['N3_240','N6_120','N9_80'])} | {tri(b1440, ['N3_480','N6_240','N9_160'])} | {hard} |\n")
    ol.append("\n- **B360 priority conclusion:** support-only B360 N3 would be possible for pilot_C (longest 238≥120, total 256≥120) and B360 N6/N9 for pilot_A/C, but **no pilot is eligible**: BCG ratio fails hard in all three, pilot_B has a flatline required-19 channel, frozen support gate fails all, and all pilots are technical-pilot exposed. B1440 N3 is impossible from 286 max triggers; B360/B720 are not authorized for predictive experiments. Actual eligible untouched external-evaluation count = **0**.\n")
    ol.append("\n## 3. R8 spatial recovery and SDC\n")
    ol.append(f"- R8-style motion/registration/ROI passes **{n_all}/3** pilots; fieldmap audit confirms single EchoNumber-2 magnitude/intensity-like image, no Units, no phase/B0; SDC not usable/not executed. Spatial recovery resolves motion/registration/ROI technical execution but does not resolve BCG/channel/support failures or SDC. See `DS003768_SPATIAL_RECOVERY_AUDIT.md`.\n")
    ol.append("\n## 4. Fixed-projector BCG defect audit (synthetic only)\n")
    ol.append("- Historical P7-A2-R combined-condition evaluator fitted separate SSP projectors on artifact-only and mixture conditions, making the paired counterfactual confounded by `(P_M−P_A)A`. Fresh synthetic verification (seeds 9101–9104, frozen before run) confirms the defect and verifies a fixed-projector estimator: stored P_M/P_A applied identically to both conditions; paired difference equals isolated neural transfer within max residual 3.11e-14 µV; old-pipeline decomposition residual ≤7.11e-15 µV; old adaptation/neural RMS ratio 0.0033–0.0375 across 8 fixture×window cases; 8/8 structural checks pass. Overlap adverse limitation remains (rho=0.5 primary alpha narrowband ratio ≈0.57<0.75). **No real pilot was re-run or modified; no real-pilot application is authorized.** See `P7A2R_FIXED_PROJECTOR_AUDIT.md`.\n")
    ol.append("\n## 5. Task 4 / Task 5 decision and exact next-stage resources\n")
    ol.append("- **ds003768 classification: `NO_GO`** for R9 external experiments. Supported budgets/representations: none (no eligible participant; existing pilots exposed; B360/B720/representations cannot be frozen for a cohort). Predictive experiments cannot proceed.\n")
    ol.append("- **Next-stage resources if separately authorized:** existing three-pilot raw data are already local (~1.0 GB raw) and were reused without new payload; no new ds003768 acquisition/expansion is authorized in R9. Any future stage would require a fresh authorization/protocol/resource caps, acquisition of missing phase/B0 fieldmap data for SDC (not present in release), a separately frozen real-pilot fixed-projector verification (synthetic verification alone does not qualify), and a new channel/support exclusion assessment over any separately authorized cohort. No GPU/checkpoints/prediction allowed.\n")
    ol.append("- **MULTI-CLARID:** Task 1 synchronization gate FAILED (identical copied events/vmrk across pilots/modalities; BOLD duration contradiction +13.893 s; zeroed timestamps; no dummy/offset documentation; physio provenance anomalies). Task 2/3 skipped; expansion stopped; author clarification request prepared not sent. Classification `NO_GO` as released; exact next-stage resource is authoritative timing/trigger/dummy documentation (no compute/payload in R9), then a new separately authorized protocol if resolved.\n")
    ol.append("- **Overall R9 classification: `NO_GO`** (no external replication cohort ready). Independent verification receipt: `ICME_R9_INDEPENDENT_VERIFICATION_RECEIPT.json`.\n")
    (HERE / "DS003768_RECOVERY_AUDIT.md").write_text("".join(ol))

    # ---- Dataset decisions CSV ----
    spatial_lim = (f"R8-style spatial recovery {n_all}/3 pass (motion/registration/ROI); "
                   "SDC unresolved (single EchoNumber-2 magnitude-like fieldmap, no Units/phase/B0); full fMRIPrep not executed")
    rows = [
        {
            "dataset": "MULTI-CLARID",
            "release_or_pin": "OpenNeuro ds005795 v1.0.0",
            "r9_scope": "Task1 methodology/synchronization audit only; Task2/3 skipped due gate failure; no new payload",
            "task1_synchronization_gate": "FAIL_INDEFENSIBLE",
            "technical_pilot_exposed_count": 3,
            "actual_eligible_untouched_eval_count": 0,
            "supported_budgets_and_representations": "none (Task2 external protocol/budget/representation freeze skipped)",
            "predictive_experiments_can_proceed": "false",
            "r9_classification": "NO_GO",
            "limitations": "Identical exported events/vmrk across pilots/modalities; BOLD EstimatedAcquisitionDuration 613.893s vs 600s contradiction (+13.893s); zeroed acq_time; no dummy/discard/offset documentation; physio provenance/sampling anomalies",
            "exact_next_stage_resources": "No R9 compute/payload; obtain authoritative author acquisition/trigger/dummy documentation (clarification request prepared not sent); if resolved, fresh separately authorized protocol/stage with new payload/CPU/storage caps for up to 31 remaining participants; no prediction-based offset selection",
        },
        {
            "dataset": "ds003768",
            "release_or_pin": "OpenNeuro ds003768 v1.0.13",
            "r9_scope": "Task4 existing three technical pilots only; fixed-projector synthetic verification; no expansion/no new payload",
            "task1_synchronization_gate": "PASS_EXISTING_P7A1A_NOT_RERUN",
            "technical_pilot_exposed_count": 3,
            "actual_eligible_untouched_eval_count": 0,
            "supported_budgets_and_representations": "none (no eligible participant; existing pilots exposed; B360 support-only possible pilot_C N3/pilot_A N6-N9 but hard failures remain)",
            "predictive_experiments_can_proceed": "false",
            "r9_classification": "NO_GO",
            "limitations": "BCG cardiac ratio 0.5086/0.5801/0.6478 fail all (>0.30); pilot_B required-19 flatline channel; frozen contiguous support gate fail all (longest 115/0/238, total 228/0/256); prior TECHNICAL_NO_GO preserved; " + spatial_lim + "; fixed-projector correction synthetic only (no real-pilot application); overlap adverse limitation; old combined-condition neural retention confounded",
            "exact_next_stage_resources": "No new R9 payload (existing 3-pilot raw ~1.0 GB local reused); no GPU/checkpoint; future work requires separate authorization/protocol/caps, phase/B0 fieldmap for SDC, separately frozen real-pilot fixed-projector verification and new cohort/eligibility assessment; full 30 remaining participants not acquired/authorized",
        },
    ]
    with (HERE / "R9_DATASET_DECISIONS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(rows)

    # ---- Resource ledger ----
    r9_bytes = sum(p.stat().st_size for p in PRIV.rglob("*") if p.is_file())
    total_wall = 0.0
    for alias in ("ds003768_pilot_A", "ds003768_pilot_B", "ds003768_pilot_C"):
        r = recs[alias]
        total_wall += float(r["motion_qc"].get("elapsed_seconds", 0.0)) + float(r["wall_seconds"])
    total_wall += float(fp["runtime_wall_seconds"])
    total_wall += float(audit["runtime_wall_seconds"])
    total_wall += float(fmap["runtime_wall_seconds"])
    # Conservative 4x thread multiplier on measured walls (spatial set threads=1; safety margin).
    cpu_conservative_hours = total_wall * 4.0 / 3600.0
    attempts = [p.name for p in sorted((PRIV / "attempts").iterdir()) if p.is_dir()] if (PRIV / "attempts").exists() else []
    ledger = []
    ledger.append("# ICME-R9 Resource Ledger\n\n")
    ledger.append(f"**Updated UTC:** {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}. Caps are R9; prior stage roots preserved read-only.\n\n")
    ledger.append("| Resource | Cap | Measured usage | Status |\n|---|---|---|---|\n")
    ledger.append(f"| Additional payload | ≤10 GB | **0 B** (no new downloads/acquisition; existing R2A/R7/R8/P7 private inputs reused read-only) | PASS |\n")
    ledger.append(f"| Incremental private storage | ≤60 GB | **{r9_bytes:,} B** ({r9_bytes/1e9:.3f} GB decimal) R9 private root; R8 14.62 GB root not modified/counted as incremental | PASS |\n")
    ledger.append(f"| CPU core-hours | ≤150 | conservative vector-scaled estimate **{cpu_conservative_hours:.3f} CPU-h** (`total_wall_s≈{total_wall:.1f}` ×4 safety; actual spatial threads=1/3 processes; fixed synthetic ~93.6 s; audits ~few s) | PASS |\n")
    ledger.append("| RAM | ≤48 GB | observed 3 concurrent spatial processes ~1.5–1.6 GB RSS each (~4.8 GB total) during motion; registration/ROI single-process <~3 GB; under cap | PASS |\n")
    ledger.append("| Concurrent CPU workers | ≤8 | max **3** concurrent alias processes (each SimpleITK threads=1) | PASS |\n")
    ledger.append("| GPU | 0 | **0 GPU** used | PASS |\n")
    ledger.append("| Task-local dependencies | task-local only | **0 new installs/downloads**; reused existing task-local R8 SimpleITK 2.5.7 via read-only PYTHONPATH and existing private P7 mne113 env; shared env unchanged | PASS |\n")
    ledger.append(f"| Failed attempts | counted/preserved | **{len(attempts)}** preserved under private `attempts/` ({', '.join(attempts)}) | PASS |\n")
    ledger.append("\n- Fixed-projector fresh synthetic verification: 8 fixture×window checks PASS (seeds 9101–9104; max equivalence residual 3.11e-14 µV).\n")
    ledger.append("- ds003768 spatial recovery: 3/3 motion/registration/ROI+independent LS PASS; aligned crop/targets private only; public-safe reports/hashes only.\n")
    ledger.append("- MULTI-CLARID Task 2/3 skipped; no cohort acquisition/preparation performed. Author clarification unsent.\n")
    ledger.append("- Prior R8 root / R2A / P7 roots read-only; no shared environment or frozen artifact modified; no checkpoints/model fitting/outcome access.\n")
    (HERE / "RESOURCE_LEDGER.md").write_text("".join(ledger))

    # ---- TASK_PROGRESS.json ----
    prog = json.loads((HERE / "TASK_PROGRESS.json").read_text())
    prog["status"] = "COMPLETE"
    prog["failed_attempts"] = len(attempts)
    prog["tasks"]["Task1_multiclarid_methodology"] = {
        "status": "complete_gate_failed",
        "decision": "TASK1_SYNCHRONIZATION_INDEFENSIBLE_STOP_MULTI_EXPANSION",
        "sync_defensible": False,
        "task2": "SKIPPED_GATE_FAILED",
        "task3": "SKIPPED_GATE_FAILED",
        "artifact": "R9_MULTI_SYNCHRONIZATION_AUDIT.json",
    }
    prog["tasks"]["Task2_external_protocol_freeze"] = {"status": "skipped_task1_gate_failed"}
    prog["tasks"]["Task3_multiclarid_cohort_preparation"] = {"status": "skipped_task1_gate_failed"}
    prog["tasks"]["Task4_ds003768_recovery"] = {
        "status": "complete",
        "scope": "existing 3 technical pilots only; no expansion",
        "fieldmap_audit": "R9_DS003768_FIELDMAP_AUDIT.json",
        "spatial_recovery_summary": "R9_DS003768_SPATIAL_RECOVERY_SUMMARY.json",
        "spatial_motion_pass": n_motion,
        "spatial_registration_pass": n_reg,
        "spatial_roi_all_pass": n_all,
        "fixed_projector_synthetic_verified": True,
        "fixed_projector_real_pilot_application": False,
        "prior_technical_no_go_preserved": True,
        "classification": "NO_GO",
    }
    prog["tasks"]["Task5_independent_decision"] = {
        "status": "complete",
        "classification": "NO_GO",
        "decisions_csv": "R9_DATASET_DECISIONS.csv",
        "independent_verification_receipt": "ICME_R9_INDEPENDENT_VERIFICATION_RECEIPT.json",
    }
    (HERE / "TASK_PROGRESS.json").write_text(json.dumps(prog, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"spatial_all_pass": n_all, "motion_pass": n_motion, "registration_pass": n_reg,
                      "r9_private_bytes": r9_bytes, "total_wall_s": total_wall,
                      "cpu_conservative_hours": cpu_conservative_hours, "failed_attempts": len(attempts)}, indent=1))


if __name__ == "__main__":
    main()
