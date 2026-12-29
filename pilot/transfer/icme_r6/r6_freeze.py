"""ICME-R6 Task 0 freeze: complete spec, R6.6 extension manifest/config, progress.

Run before any R6 analysis or fitting. Public-safe outputs under
pilot/transfer/icme_r6/; private input manifest under ICME_R6_PRIVATE_ROOT.
"""
from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
OLD = WT / "pilot/transfer/icme_internal"
R5 = WT / "pilot/transfer/icme_r5"
sys.path.insert(0, str(HERE))
import r6_e4_random_common as C


def sha(p):
    return C.e4.sha256_file(p)


def main():
    manifest_existing = None
    if (HERE / "R6_E4_RANDOM_MANIFEST.json").exists():
        manifest_existing = C.load_json(HERE / "R6_E4_RANDOM_MANIFEST.json")
    priv = C.r6_private_root(create=True)
    for sub in ("e4_random/records", "e4_random/attempts", "e4_random/logs", "receipts"):
        (priv / sub).mkdir(parents=True, exist_ok=True, mode=0o700)
    e4man = C.load_e4_public_manifest()
    entries = e4man["allocations"]
    states = []
    for enc in C.ENCODER_IDS:
        arch, seed = enc.split("_")[0], int(enc.split("seed")[1])
        for ent in entries:
            states.append({
                "state_id": f"{enc}|{ent['allocation_id']}",
                "encoder_id": enc, "architecture": arch, "seed": seed,
                "condition": ent["condition"], "allocation_id": ent["allocation_id"],
                "universe": int(ent["universe"]), "draw": int(ent["draw"]),
                "budget": 720, "n_participants": int(ent["n_participants"]),
                "total_frames": int(ent["total_frames"]),
                "inner_partition_key": ent["inner_partition_key"],
            })
    manifest = {
        "schema": "icme-r6-e4-random-extension-manifest-v1",
        "stage": "ICME-R6", "task": "R6.6",
        "frozen_date_utc": "2026-12-21", "public_safe": True,
        "e4_frozen_public_manifest_sha256": C.E4_PUBLIC_MANIFEST_SHA256,
        "e4_frozen_design_reused_exactly": True,
        "encoders": [{"encoder_id": e, "architecture": e.split("_")[0], "seed": int(e.split("seed")[1]),
                      "feature_dimension": 800, "feature_contract": "existing P6-C ordered19ch 800d random cache"}
                     for e in C.ENCODER_IDS],
        "expected_counts": {"encoders": 10, "seeds_per_architecture": 5, "e4_entries_per_encoder": 144,
                            "fit_states": 1440, "arm_configurations": 2880},
        "states": states,
    }
    man_path = HERE / "R6_E4_RANDOM_MANIFEST.json"
    if manifest_existing is not None and manifest_existing != manifest:
        raise SystemExit("existing frozen R6 manifest differs; preserve and version repair")
    if manifest_existing is None:
        C.e4.write_json(man_path, manifest)
    impl_files = ["r6_e4_random_common.py", "r6_e4_random_run.py", "r6_e4_random_synthetic_tests.py",
                  "r6_e4_random_qualification.py", "r6_e4_random_replay.py", "r6_freeze.py"]
    impl_hashes = {f: sha(HERE / f) for f in impl_files}
    config = {
        "schema": "icme-r6-e4-random-frozen-config-v1",
        "stage": "ICME-R6", "task": "R6.6",
        "title": "E4 matched-temporal-block matched-random extension on existing P6-C random CBraMod/LaBraM caches",
        "status": "FROZEN_BEFORE_QUALIFICATION_AND_PRODUCTION_FITTING",
        "frozen_date_utc": "2026-12-21",
        "starting_head": "e1f991258b8abcd5335c81493b05450167948ef6",
        "authorization": {
            "scope": "New CPU Ridge fitting only on existing verified P6-C random CBraMod/LaBraM feature caches; exact frozen E4 B720 allocations, conditions A/B/C, 4 outer folds, 12 draws, Arms A/C, scaling, inner validation, 19ch contracts and common-reference denominators; no new random initialization/feature extraction.",
            "caps": {"cpu_cores_max": 16, "ram_gb_max": 32, "cpu_hours_max": 32,
                     "incremental_private_storage_bytes_max": 5_000_000_000,
                     "gpu_hours": 0, "downloads": 0, "neural_training": 0,
                     "new_feature_extraction": 0, "containers": 0},
            "preserved": ["development CLOSED", "former locked test EXPOSED/unavailable; P5 public aggregates only",
                          "existing discovery training-role data only; no external datasets/restricted outcomes",
                          "frozen icme_internal and icme_r5 artifacts preserved"],
        },
        "bindings": {
            "e4_public_manifest_path": "pilot/transfer/icme_internal/ICME_R2B_R4_E4_ALLOCATIONS.json",
            "e4_public_manifest_sha256": C.E4_PUBLIC_MANIFEST_SHA256,
            "e4_temporal_block_sha256": C.E4_TEMPORAL_BLOCK_SHA256,
            "p6b1_fitting_sha256": C.e4.P6B1_FITTING_SHA256,
            "p6b1_common_sha256": C.e4.P6B1_COMMON_SHA256,
            "p6b1_targets_sha256": C.e4.P6B1_TARGETS_SHA256,
            "r6_manifest_path": "pilot/transfer/icme_r6/R6_E4_RANDOM_MANIFEST.json",
            "r6_manifest_sha256": sha(man_path),
            "implementation_sha256": impl_hashes,
            "private_input_manifest_not_public": True,
        },
        "design": {
            "encoders": list(C.ENCODER_IDS), "architectures": list(C.ARCHS), "seeds": list(C.SEEDS),
            "feature_cache_contract": "existing P6-C p6c-random-feature-cache-v1, 501x800 float32, support frames 33..533, target-free metadata, 15 training-role scan aliases",
            "reuse_e4_manifest_exact": True,
            "conditions": {"A": "3 participants x1 contiguous 240-frame block", "B": "3 participants x3 separated early/middle/late 80-frame blocks", "C": "9 participants x1 80-frame block balanced rotation"},
            "arms": {"A": "E4 nested-alpha extended 13-grid", "C": "E4 fixed effective-df rho=0.01 target 7.2"},
            "scaling_validation_scoring": "exact frozen E4 / P6-B1 train-only scaling, participant-grouped 3-fold inner validation, common-reference evaluator-only Var_{fold,r} ddof=0, participant-macro ROI-macro NMSE",
            "bootstrap": {"seed": 20261223, "resamples": 10000, "unit": "participant cluster descriptive; sorted participant values as E4"},
            "primary_G_for_E4": "matched-block B-C gain G_r = NMSE_B - NMSE_C (positive means C lower NMSE)",
            "J_definition": "J = G_pretrained - mean_seed(G_random), seeds averaged within participant first; B-C primary, A-B/A-C J supplementary",
            "random_vs_reference_interactions": "I_random,ref = G_B-C_random - G_B-C_ref for ref in {C1,C2}",
        },
        "numerical_tolerances": {
            "historical_P6C_prediction_abs": 1e-5, "historical_P6C_prediction_rel": 1e-5,
            "sklearn_prediction_abs": 1e-5, "sklearn_prediction_rel": 1e-5,
            "selected_alpha_A": "exact equality", "arm_C_alpha_normalized_rel": 1e-7,
            "inner_curve_abs": 1e-6, "achieved_df_abs": 1e-8, "arm_C_target_df_abs": 1e-8,
            "arm_C_target_rel": 1e-6, "metric_abs": 1e-8, "public_summary_abs": 1e-8,
            "allocation_exact": "720 frames/condition; exact frozen E4 slots/blocks",
        },
        "gates": {
            "synthetic_report": "R6_E4_RANDOM_SYNTHETIC_TEST_REPORT.json",
            "qualification_receipt": "R6_E4_RANDOM_QUALIFICATION_RECEIPT.json",
            "required_qualification_decision": "R6_E4_RANDOM_QUALIFICATION_PASS",
            "production_must_refuse_without_gate": True,
            "independent_replay_required_before_final_claims": True,
        },
        "resource_plan": {
            "workers_max": 8, "cores_max_session": 16, "estimated_production_cpu_core_hours": "0.3-0.7",
            "estimated_replay_cpu_core_hours": "0.3-0.7", "estimated_analysis_cpu_core_hours": "<0.2",
            "estimated_incremental_private_storage_bytes": "1.4e9-2.5e9",
            "estimated_public_artifacts_bytes": "<50e6", "count_failed_attempts_and_verification": True,
        },
        "public_private_boundary": {
            "public": "aggregate/summaries, manifests with encoder IDs/seeds and E4 allocation IDs (no participant/scan IDs), code, receipts without private paths/hashes",
            "private_only": "feature/target/prediction caches, private binding, per-record meta/predictions, private paths/hashes",
        },
    }
    cfg_path = HERE / "R6_E4_RANDOM_FROZEN_CONFIG.json"
    C.e4.write_json(cfg_path, config)
    # Private input manifest (never commit)
    C.e4.write_json(priv / "r6_input_manifest_private.json", {
        "schema": "icme-r6-private-input-manifest-v1",
        "p6c_private_root_label": "P6C_PRIVATE_ROOT",
        "p6c_feature_pattern": "features/{scan_alias}/{encoder_id}.npz",
        "p6b1_private_root_label": "P6B1_PRIVATE_ROOT",
        "e4_private_binding_root_label": "ICME_INTERNAL_PRIVATE_ROOT",
        "neurobolt_data_label": "NEUROBOLT_DATA",
        "encoders": list(C.ENCODER_IDS),
        "target_scan_count": 15,
        "cache_files_expected": 300,
    }, mode=0o600)
    # Master frozen R6 spec
    public_inputs = [
        "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json",
        "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json",
        "pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json",
        "pilot/transfer/p6/p6d/P6DA_GEOMETRY_RESULTS.json",
        "pilot/transfer/p6/p6d/P6DA_INTERVENTION_RESULTS.json",
        "pilot/transfer/p6/p6b1/P6B1_IMPLEMENTATION_VERIFICATION_RECEIPT.json",
        "pilot/transfer/p6/p6b1/P6B1_INDEPENDENT_REPLAY_RECEIPT.json",
        "pilot/transfer/p6/p6c/P6C_INDEPENDENT_REPLAY_RECEIPT.json",
        "pilot/transfer/icme_internal/MASTER_FROZEN_SPEC.json",
        "pilot/transfer/icme_internal/ICME_R2B_R4_E4_FROZEN_CONFIG.json",
        "pilot/transfer/icme_internal/ICME_R2B_R4_E4_ALLOCATIONS.json",
        "pilot/transfer/icme_internal/ICME_R2B_R4_E4_RESULTS.json",
        "pilot/transfer/icme_internal/ERROR_DECOMPOSITION.csv",
        "pilot/transfer/icme_internal/READOUT_ROBUSTNESS.csv",
        "pilot/transfer/icme_internal/PARTICIPANT_ROBUSTNESS.csv",
        "pilot/transfer/icme_r5/ICME_R5_INDEPENDENT_VERIFICATION_RECEIPT.json",
        "pilot/transfer/icme_r5/METRIC_AGREEMENT_CORRECTED.csv",
        "pilot/transfer/icme_r5/FINAL_VERIFIED_RESULTS.csv",
    ]
    pub_hash = {rel: {"sha256": sha(WT / rel), "bytes": (WT / rel).stat().st_size} for rel in public_inputs}
    spec = {
        "schema": "icme-r6-frozen-spec-v1", "stage": "ICME-R6",
        "title": "Reference Sensitivity and Representation Attribution",
        "target_venue": "IEEE ICME 2027",
        "starting_head": "e1f991258b8abcd5335c81493b05450167948ef6",
        "authorization": "All R6 tasks R6.1-R6.7 authorized as one sequential assignment; existing NeuroBOLT discovery training-role caches/predictions/targets (12 participants/15 scans) and committed public artifacts only; development CLOSED; former locked test EXPOSED/unavailable; P5 public aggregates only; all R6 analyses exploratory; preserve original C1 primary contrasts/historical conclusions.",
        "resource_caps": config["authorization"]["caps"],
        "public_input_manifest": pub_hash,
        "r6_1_alternative_reference": {
            "definitions": "G_r(b,a)=NMSE_r(B,N3,a)-NMSE_r(B,N9,a); I_{r,s}=G_r-G_s; E4 uses matched-block B-C gain G_r^BC=NMSE_B_r-NMSE_C_r; participant-level reconstruction aligned from existing P6-B1/P6-C scoring arrays and E4 private condition arrays; bootstrap P6-B1 seed 20261222/E4 seed 20261223, 10000 resamples, sorted participant values descriptive.",
            "P6B1_scope": "six primary ordered 19ch families C1,C2,F1,F2,M1,M2; Arms A/H/C; budgets B360/B720/B1440; references C1 and C2",
            "E4_scope": "four primary ordered families C1,C2,F1,F2; Arms A/C; B720 matched-block B-C gain; references C1 and C2",
            "explicit_contrasts": ["CBraMod (F1) vs C2", "LaBraM (F2) vs C2", "UBM (M1) vs C2", "Brain-OF (M2) vs C2", "C2 vs C1"],
            "audit_expected_tuned_Ridge_E4_BminusC_ArmA": {"F1_minus_C2_approx": -0.00035, "F2_minus_C2_approx": -0.00548, "note": "cross-check only; values computed from data never injected"},
            "reported": ["paired participant-level means", "SDs", "descriptive 95% bootstrap intervals", "negative/positive/zero counts", "leave-one-participant-out mean/range/reversal", "signed effects"],
        },
        "r6_2_pairwise_matrix": {
            "P6B1": "all 15 unique unordered pairs among six primary families per arm A/H/C and budget B360/B720/B1440 (135 context-pairs); orientation i<j lexicographic; signed I_{i,j}=G_i-G_j reported for NMSE, Pearson r and R2 benefit orientations separately (r/R2 benefit=N9-N3; NMSE benefit=N3-N9); raw_mse NMSE-like lower-better supplementary.",
            "E4": "all 6 unique pairs among C1,C2,F1,F2 per Arm A/C for matched-block B-C gain (12 context-pairs)",
            "identities_required": ["I_{i,j}=-I_{j,i} (antisymmetry)", "I_{i,i}=0", "I_{i,j}=I_{i,C1}-I_{j,C1}", "agreement with original C1-reference public results"],
            "independent_unit": "participants; complementary pairs not counted twice; representations are fixed families not independent participants",
        },
        "r6_3_heterogeneity": {
            "scopes": "P6B1 primary ordered arms A/H/C x budgets B360/B720/B1440 (9 readouts) + E4 matched-block B-C Arms A/C (2 readouts)",
            "metrics": ["representation-specific G with participant-level CI", "across-representation gain range and sample SD", "mean absolute deviation optional", "leave-one-representation-out range/SD and delta for every representation removed symmetrically", "results full six, without C1, restricted to C2/F1/F2, E4 full four", "participant-level paired contrasts with CI"],
            "rule": "Do not classify C1 as outlier solely because it differs from others; symmetric removal reported for all representations.",
        },
        "r6_4_headroom": {
            "scope": "P6B1 primary ordered 9 readouts x six families (54 condition-readout rows); descriptors from original condition means, participant-level G, E2 decomposition (prediction variance, target variance, shrinkage slope), P6D fit geometry effective rank/entropy and alpha/df diagnostics",
            "diagnostics": ["baseline NMSE at N3/N9 and mean(N3,N9)", "prediction variance N3/N9/mean/ratio", "effective rank participation ratio/entropy", "achieved df/alpha boundary", "shrinkage slope", "descriptive Pearson/Spearman associations overall, Arm A only, and within arm x budget context centered"],
            "rules": "Explicit mathematical coupling G=NMSE_N3-NMSE_N9 (N3 and N9 enter G with opposite signs); mean-versus-difference diagnostics; no causal claims, no post-hoc explanatory models, no significance claims treating repeated conditions independent; descriptive only.",
        },
        "r6_5_cross_contract": {
            "contracts": ["primary ordered 19ch (six families)", "historical 26ch bridge (C1,C2,F1,F2)", "19ch global pooling (C1,C2,F1,F2,M1)", "PCA64/PCA128 controls (six primary ordered families, Arm A)", "Arms A/H/C tuned/historical/fixed-df regularization", "existing P6-C architecture-matched random controls F1/F2 five seeds"],
            "preserve": "missing/incompatible cells explicit; unfavorable findings retained; no pooling across contracts",
        },
        "r6_6_e4_random_extension": {
            "config": "pilot/transfer/icme_r6/R6_E4_RANDOM_FROZEN_CONFIG.json",
            "manifest": "pilot/transfer/icme_r6/R6_E4_RANDOM_MANIFEST.json",
            "states": 1440, "arm_configurations": 2880, "encoders": list(C.ENCODER_IDS),
            "gates": ["frozen manifest/config/code before fitting", "cache identity/compatibility verification", "synthetic tests", "representative real-cache P6-C condition-A parity + independent sklearn/inner-selection qualification", "production complete matrix", "independent complete replay", "every seed retained; seeds averaged within participant first for mean-seed/J; report initialization variability; no equivalence inference from small point estimates"],
        },
        "r6_7_deliverables": ["FROZEN_R6_SPEC.json", "ALTERNATIVE_REFERENCE_RESULTS.csv", "PAIRWISE_INTERACTION_MATRIX.csv", "REFERENCE_INDEPENDENT_HETEROGENEITY.csv", "HEADROOM_DIAGNOSTICS.csv", "CROSS_CONTRACT_ROBUSTNESS.csv", "E4_RANDOM_CONTROL_RESULTS.csv", "CLAIM_BOUNDARIES.md", "TASK_PROGRESS.json", "RESOURCE_LEDGER.md", "heatmap/vector figures", "independent verification scripts and receipt"],
        "numerical_tolerances": {
            "metric_abs": 1e-8, "aggregation_abs": 1e-10, "antisymmetry_abs": 1e-12, "contrast_identity_abs": 1e-10,
            "public_value_reproduction_abs": 1e-8, "bootstrap_ci_reproduction_abs": 1e-8,
            "E4_parity_predictions": config["numerical_tolerances"],
        },
        "r6_6_frozen_config_sha256": sha(cfg_path),
        "public_safety": "no participant identifiers, raw signals, individual predictions, targets, private paths/hashes or credentials in public artifacts; sorted anonymized participant values only where needed; no checkpoints",
        "stop_rule": "STOP after R6.7 complete and independently verified, or document genuine blocker and continue independent tasks; never bypass failed gates.",
    }
    spec_path = HERE / "FROZEN_R6_SPEC.json"
    C.e4.write_json(spec_path, spec)
    progress = {
        "schema": "icme-r6-task-progress-v1", "stage": "ICME-R6",
        "starting_head": "e1f991258b8abcd5335c81493b05450167948ef6",
        "last_updated_utc": "2026-12-21",
        "tasks": {
            "Task0_freeze": {"status": "complete", "verified": True, "spec_sha256": sha(spec_path), "r6_config_sha256": sha(cfg_path), "r6_manifest_sha256": sha(man_path)},
            "R6.1": {"status": "pending", "verified": False},
            "R6.2": {"status": "pending", "verified": False},
            "R6.3": {"status": "pending", "verified": False},
            "R6.4": {"status": "pending", "verified": False},
            "R6.5": {"status": "pending", "verified": False},
            "R6.6": {"status": "frozen_qualification_pending", "verified": False, "steps": {"manifest_code_frozen": True, "cache_compatibility_verified": False, "synthetic_tests_passed": False, "real_cache_qualification_passed": False, "production_executed": False, "independent_replay_passed": False}},
            "R6.7": {"status": "pending", "verified": False},
        },
        "resources": {"gpu_hours": 0, "downloads": 0, "new_feature_extraction": 0, "failed_attempts": 0, "note": "ledger updated after each milestone"},
    }
    C.e4.write_json(HERE / "TASK_PROGRESS.json", progress)
    C.e4.write_json(HERE / "R6_FREEZE_RECEIPT.json", {
        "schema": "icme-r6-freeze-receipt-v1", "decision": "R6_TASK0_FREEZE_COMPLETE",
        "frozen_spec_sha256": sha(spec_path), "r6_e4_random_config_sha256": sha(cfg_path),
        "r6_e4_random_manifest_sha256": sha(man_path), "implementation_sha256": impl_hashes,
        "expected_counts": manifest["expected_counts"], "public_safe": True,
    })
    print(json.dumps({"decision": "R6_TASK0_FREEZE_COMPLETE", "manifest_sha256": sha(man_path),
                      "config_sha256": sha(cfg_path), "spec_sha256": sha(spec_path),
                      "states": len(states)}))


if __name__ == "__main__":
    raise SystemExit(main())
