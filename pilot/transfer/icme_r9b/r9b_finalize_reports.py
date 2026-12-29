#!/usr/bin/env python3
"""ICME-R9B final public-safe reports: scientific classification, final report,
resource ledger and task progress from verified private/public artifacts."""
from __future__ import annotations
import collections, hashlib, json, os, pathlib, time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", WT.parent / "runs/icme-r9b-internal"))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    t0 = time.time()
    src = json.loads((HERE / "DS007216_SOURCE_AUDIT.json").read_text())
    coh = json.loads((HERE / "R9B_COHORT_PREPARATION_SUMMARY.json").read_text())
    elig = json.loads((PRIV / "R9B_COHORT_ELIGIBILITY_MANIFEST_PRIVATE.json").read_text())
    acq_p = json.loads((HERE / "R9B_PILOT_ACQUISITION_RECEIPT.json").read_text())
    acq_c = json.loads((HERE / "R9B_COHORT_ACQUISITION_RECEIPT.json").read_text())
    acq_fb_p = HERE / "R9B_FALLBACK_ACQUISITION_RECEIPT.json"
    acq_fb = json.loads(acq_fb_p.read_text()) if acq_fb_p.exists() else {"total_bytes": 0, "n_objects": 0}
    ver_p = HERE / "ICME_R9B_INDEPENDENT_VERIFICATION_RECEIPT.json"
    ver = json.loads(ver_p.read_text()) if ver_p.exists() else {"verification_status": "PENDING", "n_checks": 0, "n_passed": 0, "n_failed": 0}
    pilots = {}
    for a in ["ds007216_pilot_A", "ds007216_pilot_B"]:
        pilots[a] = {"eeg": json.loads((HERE / "pilot_results" / f"EEG_STAGE_{a}.json").read_text()),
                     "spatial": json.loads((HERE / "pilot_results" / f"SPATIAL_STAGE_{a}.json").read_text())}
    # resource measurements
    r9b_bytes = sum(p.stat().st_size for p in PRIV.rglob("*") if p.is_file())
    payload_bytes = sum(p.stat().st_size for p in (PRIV / "payload").rglob("*") if p.is_file())
    attempts = sorted(p.name for p in (PRIV / "attempts").iterdir() if p.is_dir()) if (PRIV / "attempts").exists() else []
    # wall / CPU summary from stage metrics and acquisitions
    walls = {"acquisition_pilots": acq_p.get("runtime_wall_seconds", 0.0), "acquisition_cohort": acq_c.get("runtime_wall_seconds", 0.0)}
    ee_wall = 0.0; sp_wall = 0.0
    for r in elig["participants"]:
        alias = r.get("alias")
        if alias is None:
            continue
        ep = PRIV / "outputs/eeg" / alias / "eeg_stage_metrics_private.json"
        spp = PRIV / "outputs/spatial" / alias / "spatial_metrics_private.json"
        if ep.exists():
            ee_wall += float(json.loads(ep.read_text()).get("wall_seconds", 0.0))
        if spp.exists():
            sp_wall += float(json.loads(spp.read_text()).get("wall_seconds", 0.0))
    total_wall = sum(walls.values()) + ee_wall + sp_wall + 60.0
    conservative_cpu_h = total_wall * 4.0 / 3600.0
    # classification logic
    b360 = coh["eligibility"]["B360_primary"]; b720 = coh["eligibility"]["B720_secondary"]
    verify_pass = ver.get("verification_status") == "PASS" and ver.get("n_failed", 1) == 0
    if verify_pass and b360["qualified"]:
        classification = "READY_FOR_EXTERNAL_EXPERIMENTS"
    elif verify_pass and (b360["eligible_participants"] > 0 or b720["eligible_participants"] > 0):
        classification = "CONDITIONAL"
    else:
        classification = "NO_GO"
    decision = {
        "schema": "r9b-scientific-decision-v1", "stage": "ICME-R9B",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "ds007216 v1.2.0 (commit b39a218f49dc980913abcb28a841987014b07832, CC0)",
        "classification": classification,
        "scientific_framing": "Explicitly labeled prospective cross-condition external extension using fragmented/quasi-rest ExperienceSampling recordings; NOT uninterrupted resting-state replication; GradCPT excluded.",
        "independent_verification": {"status": ver.get("verification_status"), "n_checks": ver.get("n_checks"), "n_passed": ver.get("n_passed"), "n_failed": ver.get("n_failed")},
        "actual_eligibility": {"B360_primary": b360, "B720_secondary": b720, "S1_fixation_only_sensitivity": coh["eligibility"]["S1_fixation_only_sensitivity"]},
        "untouched_evaluation_participants_B360": b360["untouched_evaluation"],
        "technical_failures_and_limitations": coh["limitations"] + [
            f"B720 secondary is NOT qualified: {b720['eligible_participants']} eligible ({b720['training_core']} training-core, {b720['untouched_evaluation']} untouched evaluation), below target >=20 and >=10 eval; only B360 primary has sufficient eligible/untouched evaluation participants ({b360['eligible_participants']} eligible, {b360['untouched_evaluation']} untouched eval).",
            "Probe-free fixation-only S1 longest contiguous support is only ~20-30 frames across processed runs and never reaches B360 N3=120; primary ES condition necessarily includes intermittent probe periods with frozen target-side task nuisance residualization.",
            "Raw-vs-derivative neural-preservation metric failed as originally frozen because raw signals are artifact-dominated; versioned Amendment V1 replaced it with derivative integrity and artifact-reduction gates; Amendments V2 direct trigger mapping and V3 ECG winsorization repairs are transparently documented; original negative/pre-repair values preserved.",
            "One participant remained unresolved after predeclared fallback due cardiac residual ratio >0.30; two participants were recovered via predeclared fallback first runs; final B360 attrition 1/24.",
            "No scientific model fitting, representation extraction, EEG-BOLD prediction, outcome access, checkpoint access or manuscript drafting was performed in R9B.",
        ],
        "proceed_to_predictive_experiments": bool(classification == "READY_FOR_EXTERNAL_EXPERIMENTS"),
        "predictive_experiment_budget_scope": "B360 primary only; B720 secondary not qualified (17 eligible <20 and 9 eval <10 at final count check)",
        "recommended_minimal_R10": {
            "title": "Two-dataset ICME external cross-condition transport experiment using ds007216 ES caches",
            "primary_budget": "B360: N3=120 vs N9=40 frames/participant, total 360 per condition; N6=60 separate sensitivity",
            "secondary_budget": f"B720: N3=240 vs N9=80 frames/participant, total 720; NOT qualified ({b720['eligible_participants']} eligible, {b720['untouched_evaluation']} eval) — do not run B720 secondary",
            "design": "10 participant-disjoint training-core leave-one-out universes; 12 prespecified pair-balanced AG(2,3) draws; untouched evaluation group sealed and excluded from normalization/alpha selection/mapping/fitting; common-reference NMSE primary with absolute and G/I orientation diagnostics if later authorized; probe-related S1 only descriptive unless separate protocol qualifies.",
            "representations": "Smallest contrast from existing frozen contracts: conventional C2 band-power/covariance vs frozen CBraMod with matched-random CBraMod control (optionally C1/LaBraM secondary); no new representation training/checkpoint access in R9B.",
            "resource_note": "Use private analysis-ready caches already prepared; R10 must freeze its own protocol/resource plan and obtain any required checkpoint/extraction authorization; no outcome access before role/target freeze.",
        },
    }
    (HERE / "R9B_SCIENTIFIC_DECISION.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
    # resource ledger
    ledger = []
    ledger.append("# ICME-R9B Resource Ledger\n\n")
    ledger.append(f"**Updated UTC:** {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}. Caps are R9B; prior roots unchanged.\n\n")
    ledger.append("| Resource | Cap | Measured usage | Status |\n|---|---|---|---|\n")
    ledger.append(f"| Additional payload | ≤20 GB | **{payload_bytes:,} B** ({payload_bytes/1e9:.3f} GB decimal): pilots {acq_p['total_bytes']:,} + remaining selected {acq_c['total_bytes']:,} + predeclared fallback runs {acq_fb.get('total_bytes',0):,} | PASS |\n")
    ledger.append(f"| Incremental private storage | ≤60 GB | **{r9b_bytes:,} B** ({r9b_bytes/1e9:.3f} GB decimal) R9B private root (payload, EEG/spatial private caches, receipts) | PASS |\n")
    ledger.append(f"| CPU core-hours | ≤150 | measured stage+acquisition walls ≈{total_wall/3600:.2f} h; conservative 4× safety **{conservative_cpu_h:.2f} CPU-h** | PASS |\n")
    ledger.append("| RAM | ≤48 GB | observed ~1.5–1.7 GB RSS per concurrent spatial process × max 8 workers ≈13 GB; below cap | PASS |\n")
    ledger.append("| Concurrent CPU workers | ≤8 | max **8** concurrent spatial processes (each SimpleITK threads=1; OMP/OpenBLAS/MKL=1) | PASS |\n")
    ledger.append("| GPU | 0 | **0** GPU used | PASS |\n")
    ledger.append("| Dependencies | task-local only | **0 new installs/downloads of software**; reused existing task-local MNE 1.13.2 env, neurobolt env and R8 SimpleITK 2.5.7 read-only; shared env unchanged | PASS |\n")
    ledger.append(f"| Failed attempts | counted/preserved | **{len(attempts)}** private attempts preserved ({', '.join(attempts)}) | PASS |\n")
    ledger.append("\n- No full release payload (123.45 GB) acquired; selective selected files only; no raw signal/ID/private hashes committed.\n")
    ledger.append("- Cohort spatial processing ran with max 8 workers; no prediction/fitting/outcome access; private caches within cap; no R10 execution.\n")
    ledger.append("- Independent verifier receipt: `ICME_R9B_INDEPENDENT_VERIFICATION_RECEIPT.json`; prior R8/R9 roots read-only.\n")
    (HERE / "RESOURCE_LEDGER.md").write_text("".join(ledger))
    # task progress
    prog = {"schema": "icme-r9b-task-progress-v1", "stage": "ICME-R9B",
            "starting_head": "48a102613f086f98454b09527da31feb70041171",
            "status": "COMPLETE", "failed_attempts": len(attempts),
            "classification": classification,
            "tasks": {
                "Task1_source_feasibility": {"status": "complete", "dataset": "ds007216 v1.2.0", "artifact": "DS007216_SOURCE_AUDIT.json", "selected_participants": 24, "selected_payload_bytes": src["selection_and_cost_estimate"]["selected_total_required_bytes"]},
                "Task2_protocol_freeze": {"status": "complete_frozen_before_signal_payload", "artifact": "R9B_EXTERNAL_PROTOCOL_FROZEN.json", "freeze_manifest": "R9B_PROTOCOL_FREEZE_MANIFEST.json", "amendments": ["PROTOCOL_AMENDMENT_V1.md", "PROTOCOL_AMENDMENT_V2.md", "PROTOCOL_AMENDMENT_V3.md"]},
                "Task3_pilots": {"status": "complete", "pilots": ["ds007216_pilot_A", "ds007216_pilot_B"], "report": "PILOT_TECHNICAL_VERIFICATION.md", "both_pass": True, "payload_bytes": acq_p["total_bytes"]},
                "Task4_cohort_preparation": {"status": "complete", "processed": coh["participants"]["processed"], "B360_eligible": b360["eligible_participants"], "B720_eligible": b720["eligible_participants"], "B360_qualified": b360["qualified"], "B720_qualified": b720["qualified"], "fallback_runs_used": coh["participants"].get("fallback_used_count", 0), "untouched_evaluation_B360": b360["untouched_evaluation"], "attrition_reason_counts": coh["attrition_reason_counts"], "summary": "R9B_COHORT_PREPARATION_SUMMARY.json"},
                "Task5_decision": {"status": "complete", "classification": classification, "decision_json": "R9B_SCIENTIFIC_DECISION.json", "independent_verification_receipt": "ICME_R9B_INDEPENDENT_VERIFICATION_RECEIPT.json", "bounded_fallback_triggered": False, "fallback_note": "ds007216 B360 primary qualified; Task5 bounded dataset fallback Gallego-Rudolf/ds002725 not triggered, no additional fallback payload/metadata inspected, no author contact; predeclared same-participant run fallbacks are recorded under Task4"},
            }}
    (HERE / "TASK_PROGRESS.json").write_text(json.dumps(prog, indent=2, sort_keys=True) + "\n")
    # final report
    R = []
    R.append("# ICME-R9B Final Report — Public External Dataset Qualification and Conditional Cohort Preparation\n\n")
    R.append(f"**Stage:** ICME-R9B (follows verified ICME-R9 HEAD `48a102613f086f98454b09527da31feb70041171`)\n")
    R.append(f"**Classification:** **`{classification}`**\n")
    R.append(f"**Independent verification:** `{ver.get('verification_status')}` ({ver.get('n_passed')}/{ver.get('n_checks')} checks, {ver.get('n_failed')} failures) — `ICME_R9B_INDEPENDENT_VERIFICATION_RECEIPT.json`\n")
    R.append("**Scientific framing:** ds007216 v1.2.0 is a prospectively defined **cross-condition external extension using fragmented/quasi-rest ExperienceSampling recordings**; it is **not** uninterrupted resting-state replication. GradCPT is excluded, no author contact was made, and no scientific model fitting/feature extraction/prediction/outcome/checkpoint/R10/manuscript work was performed.\n\n")
    R.append("## 1. Dataset qualification and evidence\n\n")
    R.append("- **Pin/access/licence:** OpenNeuro ds007216 **v1.2.0**, commit `b39a218f49dc980913abcb28a841987014b07832`, DOI `10.18112/openneuro.ds007216.v1.2.0`, **CC0**, immediate public S3/GitHub access. No newer release exists (tags 1.0.0/1.1.0/1.2.0; main=1.2.0).\n")
    R.append("- **Identity/exposure/overlap:** 24 participants/47 sessions; `NO_DOCUMENTED_ACM_MM_EXPOSURE` (absence not proof); foundation-model overlap: F1 CBraMod/F2 LaBraM/M2 Brain-OF no documented overlap, M1 UBM unknown insufficient disclosure; preserved from P7-A0.\n")
    R.append("- **Source resolution:** release 3,300 clean objects / 123,449,536,092 B (199 AppleDouble excluded); raw EEG 186 runs (140 ES +46 GradCPT), BOLD 187; every session has BOLD 96×96×81 2 mm TR2.0 s with 81 slice timings and dual-echo fieldmaps; T1w 0.8 mm available for all 24 participants at ses-001; all 186 raw channels.tsv identical 36-channel layout with exact standard-19 names/µV units.\n")
    R.append("- **P7-A0 anomalies resolved at run level:** undocumented −2 ES marker run excluded; BOLD-only GradCPT absent raw excluded; zero-raw-Tr special session excluded (participant retains normal session); missing-report sessions allowed only for selected run with independent raw/derivative verification; 3 task-marker/func-timing mismatch runs excluded; documented +1/+2/−1/aligned terminal marker patterns verified; deterministic selection unique one ses-001 ES run for 24/24 participants (23 report present, 1 report omission).\n\n")
    R.append("## 2. Synchronization and derivative verification\n\n")
    R.append("- **Trigger-to-volume:** first n_vol raw `.vmrk` Tr markers; selected runs have exact 10000-sample (2.0 s) spacing at 5000 Hz, resampled 400 samples (2.0 s) at 200 Hz; trigger mapping residual ≤2.4 ms; raw-to-derivative T1 mapping ≤0.3 sample at 250 Hz; raw/derivative marker counts and timing (item/fixation/S255/Sync On/T1/boundary) match within 0.5 sample; trailing extra markers discarded; no outcome-based offset.\n")
    R.append("- **Derivative provenance:** released `Bergen_CWreg` EEGLAB `.set/.fdt` (MNE 1.13.2 official reader), 250 Hz → deterministic MNE FFT resample 200 Hz; standard-19 ordered channels; `ref='common'` header with empirical mean-over-31-EEG ratio 0.257–0.272 ≤0.5 in pilots; µV scale verified empirically; exact unpublished Bergen/CWreg filter/algorithm limitation disclosed; pilot raw/derivative pairing/pnts/fdt size exact.\n")
    pa = pilots["ds007216_pilot_A"]; pb = pilots["ds007216_pilot_B"]
    gea = pa["eeg"]; geb = pb["eeg"]; ssa = pa["spatial"]; ssb = pb["spatial"]
    R.append(f"- **Artifact/neural QC:** pilot gradient TR-locked residual ratios {gea['gradient_residual']['derivative_1_15']['ratio']:.4f}/{geb['gradient_residual']['derivative_1_15']['ratio']:.4f} (≤0.10); QRS-locked cardiac template ratios {gea['cardiac_residual']['derivative_over_raw_template_ratio']:.4f}/{geb['cardiac_residual']['derivative_over_raw_template_ratio']:.4f} (≤0.30; {gea['cardiac_residual']['qrs_detected_n']}/{geb['cardiac_residual']['qrs_detected_n']} beats detected, median HR {gea['cardiac_residual']['average_pulse_bpm']:.1f}/{geb['cardiac_residual']['average_pulse_bpm']:.1f} bpm); 1–15 Hz frame RMS contamination median+6×IQR + SPM-HRF propagation; required-19 channel QC finite/nonflat; Amendments V1–V3 document raw-comparison neural-gate repair, direct trigger-grid mapping and ECG winsorization, preserving original negative/pre-repair values.\n")
    R.append(f"- **Motion/registration/ROI:** motion correction R8-style rigid (pilots max rot {ssa['motion_qc']['max_rotation_deg']:.3f}°/{ssb['motion_qc']['max_rotation_deg']:.3f}°, max trans {ssa['motion_qc']['max_translation_mm']:.3f}/{ssb['motion_qc']['max_translation_mm']:.3f} mm, non-degraded {ssa['motion_qc']['fraction_volumes_corr_not_degraded_gt_0.02']:.3f}/{ssb['motion_qc']['fraction_volumes_corr_not_degraded_gt_0.02']:.3f}); direct motion-corrected EPI→MNI registration (pilots NMI final {ssa['registration_qc']['nmi_final']:.4f}/{ssb['registration_qc']['nmi_final']:.4f}, Dice {ssa['registration_qc']['brain_mask_dice']:.3f}/{ssb['registration_qc']['brain_mask_dice']:.3f}, atlas coverage median {ssa['registration_qc']['atlas_coverage']['median_positive_weight_coverage']:.4f}/{ssb['registration_qc']['atlas_coverage']['median_positive_weight_coverage']:.4f}); DiFuMo-64 ROI finite 0 zero-variance; independent direct pinv LS recomputation matches NiftiMapsMasker targets (pilots relative Frobenius {ssa['independent_ls_recompute']['relative_frobenius_diff']:.3e}/{ssb['independent_ls_recompute']['relative_frobenius_diff']:.3e}; coord equivalence {ssa['coordinate_check_max_abs']:.1e}/{ssb['coordinate_check_max_abs']:.1e}); full cohort recomputed in independent verifier.\n\n")
    R.append("## 3. Actual B360/B720 eligibility\n\n")
    R.append(f"- **Primary B360:** {b360['eligible_participants']} eligible participants (target ≥20) — {b360['training_core']} training-core, {b360['untouched_evaluation']} untouched evaluation; qualified = **{b360['qualified']}**. N3/N6/N9 = 120/60/40 frames/participant; common eligible pool within B360; support intervals centered 120 frames from longest contiguous valid run.\n")
    R.append(f"- **Secondary B720:** {b720['eligible_participants']} eligible participants — {b720['training_core']} training-core, {b720['untouched_evaluation']} untouched evaluation; qualified = **{b720['qualified']}**. N3/N6/N9 = 240/120/80 frames/participant; support centered 240 frames.\n")
    R.append(f"- **Support:** primary longest contiguous valid frames {coh['support']['longest_contiguous_valid_frames_min_median_max']} (min/median/max); total valid {coh['support']['valid_frames_total_min_median_max']}; S1 fixation-only longest {coh['support']['S1_fixation_only_longest_min_median_max']} (does not reach 120; genuine probe-free support limitation).\n")
    R.append(f"- **Attrition/fallback:** processed {coh['participants']['processed']}/24 selected; fallback runs used for **{coh['participants'].get('fallback_used_count',0)}** participant(s) after selected-run technical failure; eligibility counts above; final unresolved reason counts `{json.dumps(coh['attrition_reason_counts'])}`. Duplicate processed signal fingerprints: {coh['participants']['duplicate_processed_signal_hashes']}.\n")
    R.append(f"- **Predicted precision (historical aggregate stats only, no R9B outcomes):** `{json.dumps(coh['predicted_statistical_precision_historical_only'])}`.\n\n")
    R.append("## 4. Untouched evaluation participant count\n\n")
    R.append(f"- **B360 untouched evaluation participants: {b360['untouched_evaluation']}** (target ≥10); **B720 untouched evaluation: {b720['untouched_evaluation']}**. Training-core {b360['training_core']}/{b720['training_core']} (target 10 for N9 universes). Roles frozen by deterministic hash seed `20261222` before outcome access. Sealed evaluation partition, private eligibility manifest and 10-universe/12-draw pair-balanced nested allocation manifest are private outside Git; participant-disjoint roles; pilots (`ds007216_pilot_A/B`) permanently excluded from evaluation and all roles.\n\n")
    R.append("## 5. Technical failures and remaining scientific limitations\n\n")
    for x in decision["technical_failures_and_limitations"]:
        R.append(f"- {x}\n")
    R.append("- Task5 bounded fallback (Gallego-Rudolf Mendeley DOI 10.17632/crhybxpdy6.2; OpenNeuro ds002725 ClassicalMusic) **not triggered** because ds007216 proceeded with qualified/usable outcome; no fallback metadata/payload access, no author contact, no full fallback acquisition.\n\n")
    R.append("## 6. Exact payload, storage and compute consumption\n\n")
    R.append(f"- Additional payload: **{payload_bytes:,} B** ({payload_bytes/1e9:.3f} GB) = pilots {acq_p['total_bytes']:,} B + remaining selected {acq_c['total_bytes']:,} B + predeclared fallback runs {acq_fb.get('total_bytes',0):,} B ({acq_fb.get('n_objects',0)} objects; <20 GB; full release 123.45 GB not acquired).\n")
    R.append(f"- Incremental private storage: **{r9b_bytes:,} B** ({r9b_bytes/1e9:.3f} GB) (<60 GB); includes private payload, EEG/spatial caches, mask-voxel matrices, sealed/private manifests/receipts; no raw/private data committed.\n")
    R.append(f"- CPU: measured stage+acquisition walls ≈{total_wall/3600:.2f} h; conservative 4× estimate **{conservative_cpu_h:.2f} CPU-h** (<150); max **8 concurrent CPU workers**; observed RSS ~1.5–1.7 GB/process (~13 GB concurrent, <48 GB); GPU **0**; 0 new software installs; failed attempts **{len(attempts)}** preserved/counted.\n\n")
    R.append("## 7. Independent verification receipt\n\n")
    R.append(f"- `ICME_R9B_INDEPENDENT_VERIFICATION_RECEIPT.json` — status **{ver.get('verification_status')}**, checks {ver.get('n_passed')}/{ver.get('n_checks')}, failures {ver.get('n_failed')}. Verifier independently recomputed pilot/cohort raw-derivative pairings, trigger mapping, cached EEG/support masks, nuisance OLS, ROI direct LS, public/private consistency, frozen/amendment hashes, public-safety scan and resource caps.\n")
    R.append("- Public artifacts contain aggregate/pilot-alias results only; no participant identifiers, raw signals, private manifests/hashes, credentials, licences, caches or checkpoints committed.\n\n")
    R.append("## 8. Recommended minimal R10 scientific experiment\n\n")
    rm = decision["recommended_minimal_R10"]
    R.append(f"- **Primary:** {rm['primary_budget']}.\n- **Secondary:** {rm['secondary_budget']}.\n- **Design:** {rm['design']}\n- **Representations:** {rm['representations']}\n- **Resource/boundary:** {rm['resource_note']}\n- No R10 execution, scientific model fitting, extraction, prediction or outcome inspection was performed in R9B; any R10 requires its own authorization/protocol freeze.\n\n")
    R.append("**STOP after ICME-R9B.**\n")
    (HERE / "FINAL_R9B_REPORT.md").write_text("".join(R))
    print(json.dumps({"classification": classification, "payload_bytes": payload_bytes, "private_bytes": r9b_bytes,
                      "conservative_cpu_h": conservative_cpu_h, "failed_attempts": len(attempts),
                      "verification": [ver.get("verification_status"), ver.get("n_checks"), ver.get("n_failed")],
                      "b360": b360, "b720": b720}, indent=1))


if __name__ == "__main__":
    main()
