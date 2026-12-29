#!/usr/bin/env python3
"""ICME-R10 pre-outcome protocol/config freeze generator and verifier.

Writes R10_FROZEN_CONFIG.json, PREOUTCOME_VERIFICATION_RECEIPT.json, public
R10_PROTOCOL_FREEZE_MANIFEST.json (hashes of public protocol/config/scripts/
dependencies) and a private pre-access receipt including private R9B manifest
hashes. Must be run before any sealed evaluation signal/feature/target access.
"""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import r10_common as c

HERE = c.HERE
PRIV = c.PRIV


def _pre_verification_receipt() -> dict[str, Any]:
    cpu = c.load_json(PRIV / "receipts/prefreeze_cpu_private.json")["results"]["cpu"]
    gpu = c.load_json(PRIV / "receipts/prefreeze_gpu_private.json")["results"]["gpu"]
    smoke = {}
    for job in ("conventional", "f1f2", "r1", "r2"):
        d = c.load_json(PRIV / "smoke_v2/receipts" / f"extraction_{job}_training_core_smoke_private.json")
        smoke[job] = {
            "status": d["status"], "features_written": d["features_written"],
            "n_participants": int(d.get("n_participants", 10)),
            "wall_seconds": d["wall_seconds"],
            "gpu_seconds": d.get("gpu_seconds", 0.0),
            "gpu_name": d.get("gpu_name"),
            "repeat_checks_all_passed": d.get("repeat_checks_all_passed"),
            "repeat_max_abs_diff_across_scope": d.get("repeat_max_abs_diff_across_scope"),
        }
    return {
        "schema": "r10-preoutcome-verification-receipt-v1",
        "stage": "ICME-R10", "created_utc": c.now_utc(),
        "dataset": c.DATASET_PIN,
        "train_core_technical_smokes": smoke,
        "synthetic_tests": {
            "cpu": {"n_checks": cpu["n_checks"], "n_passed": cpu["n_passed"], "all_passed": cpu["all_passed"]},
            "gpu": {"n_checks": gpu["n_checks"], "n_passed": gpu["n_passed"], "all_passed": gpu["all_passed"]},
        },
        "task1_manifest_audit_public": c.load_json(HERE / "R9B_MANIFEST_AUDIT.json"),
        "sealed_eval_accessed": False,
        "all_preoutcome_checks_pass": bool(
            cpu["all_passed"] and gpu["all_passed"]
            and all(v["status"] == "PASS" and v["repeat_checks_all_passed"] in (True, None) for v in smoke.values())
            and c.load_json(HERE / "R9B_MANIFEST_AUDIT.json")["manifest_and_protocol_audit_pass"]
        ),
    }


def main() -> int:
    # Build machine-readable frozen configuration.
    cfg = {
        "schema": "r10-frozen-config-v1",
        "stage": c.R10_STAGE,
        "version": "1.0",
        "title": "ICME-R10 Prospective External Scientific Replication on ds007216 ExperienceSampling",
        "created_utc": c.now_utc(),
        "starting_commit": c.R10_STARTING_HEAD,
        "authorization": {
            "scope": "R10 prospective external replication on ds007216 only; B360 primary only; N3/N6/N9; C1/C2/F1/F2/R1(five seeds)/R2(five seeds); Arms A/H/C primary+alternative readouts; mandatory controls; independent verification; STOP after R10.",
            "prohibited": ["B720", "S1-only experiment", "additional datasets", "model fine-tuning", "new architectures", "checkpoint downloads", "R11", "manuscript drafting", "post-outcome methodology changes"],
            "no_new_participant_payload": True,
            "sealed_eval_access_requires_freeze_commit": True,
        },
        "dataset": c.DATASET_PIN,
        "r9b_reference": {
            "protocol": "EXTERNAL_EXPERIMENT_PROTOCOL_V1.md",
            "amendments": ["PROTOCOL_AMENDMENT_V1.md", "PROTOCOL_AMENDMENT_V2.md", "PROTOCOL_AMENDMENT_V3.md"],
            "B360_eligible": 23, "training_core": 10, "untouched_evaluation": 13,
            "pilot_aliases_in_training_core": 2, "pilot_aliases_in_untouched_eval": 0,
            "documentation_discrepancy": "FINAL_R9B_REPORT.md 'evaluation and all roles' pilot phrase overstates actual protocol/manifests; pilots are training-core, outside evaluation; preserved without rewriting R9B.",
            "support_frames": 120,
            "universes": 10, "draws_per_universe": 12,
            "N3_N6_N9_participants": [3, 6, 9],
            "N3_N6_N9_frames_per_participant": [120, 60, 40],
            "identical_allocation_manifest_across_representations": True,
            "common_evaluation_support_across_conditions": True,
        },
        "input_contract": {
            "channels_19_order": list(c.CHANNELS_19),
            "channels_19_order_sha256": c.CHANNEL_ORDER_SHA256,
            "sampling_hz": 200.0,
            "history_samples": 3200,
            "history_semantics": "16-s [t-3200,t) at 200 Hz; P6-A1 inclusive 3201-sample mean centering retaining 3200 samples, sample t enters centering mean only",
            "highpass": "P6-A1 Track-A full-record MNE filter_data(200Hz,0.5Hz,None) on R9B 200Hz derivative cache before centering",
            "units": "uV; F1/F2/R1/R2 adapter divides by 100 once; C1/C2 use uV waves directly",
            "target": "R9B frozen residualized DiFuMo-64 target at frozen B360 support; 120x64; no target refit",
            "nuisance_design_columns": 33,
            "reference_variance": "per universe u and ROI: ddof=0 variance over 9 outer-fit training-core participants x 120 full B360 support frames of residualized target; evaluator-only, never used in fit/selection",
        },
        "representations": c.MODEL_ASSETS,
        "random_control_plan": {
            "R1": {"architecture": "F1", "seeds": list(c.RANDOM_SEEDS), "required": True,
                   "construction": "P6-C clean CPU construction after exact RNG seed order; no checkpoint load; no pretrained parameter leakage; state fingerprints from P6-C qualification verified"},
            "R2": {"architecture": "F2", "seeds": list(c.RANDOM_SEEDS), "required": False,
                   "included_in_frozen_R10": True,
                   "inclusion_basis": "P6-C architecture already qualified; synthetic/GPU smoke and fingerprint/source verification PASS; GPU/CPU/storage costs negligible within R10 caps; included before external outcome access",
                   "no_tokenizer_leakage": True},
            "all_seeds_reported": True, "seed_selection": False, "seeds_are_participants": False,
        },
        "allocation": {
            "source": "frozen R9B_ALLOCATION_MANIFEST_PRIVATE.json B360 only",
            "universes": 10, "draws": 12, "N_participants": [3, 6, 9],
            "frames_per_participant": [120, 60, 40], "total_frames_per_condition": 360,
            "per_representation_identical": True,
            "inner_partition": {
                "folds": 3, "validation_fraction": "1/3", "fit_fraction": "2/3",
                "seed_payload": "r10-inner3|20261222|<universe>|<pipe-joined sorted allocated private participant IDs>",
                "hash_to_uint64": "sha256(payload)[:8] big-endian -> numpy.random.default_rng -> permutation(0..N-1); split contiguous chunks",
                "participant_disjoint": True, "identical_across_representations_arms": True,
                "tie_rule": "lowest numeric normalized alpha",
            },
        },
        "readout_arms": {
            "primitive": "multi-output Ridge sklearn semantics solver=svd fit_intercept=True; train-only StandardScaler-equivalent mean/ddof=0 scale with zero-var scale=1; float64; alpha_actual=alpha_normalized*n_fit",
            "alpha_grid_extended": list(c.ALPHA_GRID_EXTENDED),
            "alpha_grid_historical": list(c.ALPHA_GRID_HISTORICAL),
            "A": {"role": "primary", "inner": "3-fold participant-grouped nested selection, mean validation participant/ROI-macro NMSE scaled by inner-fit target variance", "outer": "refit on all 360 allocated rows"},
            "H": {"role": "prespecified sensitivity", "inner": "Arm A inner curves restricted to historical 11-point grid", "outer": "refit at selected historical alpha"},
            "C": {"role": "prespecified matched-complexity control", "rho": c.FIXED_DF_RHO, "target_df": "0.01*n_fit", "mapping": "300-step bisection on fitting-partition standardized singular values, intercept excluded", "no_inner_selection": True},
            "pca_or_global_variants_in_R10": False,
        },
        "metrics": {
            "primary": "common_reference_nmse",
            "common_reference_formula": "per eval participant/universe/draw/N/arm: mean_{ROI} [mean_{120 frames}(y-pred)^2 / Var_{u,ROI}]",
            "secondary": ["raw_mse", "pearson_r", "r2_eval", "bias_signed", "prediction_variance", "target_variance", "calibration_slope", "calibration_intercept", "bias_sq_nmse", "scale_nmse", "corr_nmse"],
            "nmse_decomposition": "MSE=(mu_y-mu_p)^2+(sd_y-sd_p)^2+2*(sd_y*sd_p-cov); closure tolerance 1e-8 per scan/ROI",
            "orientation": "NMSE lower better; Pearson r and R2 higher better; G_r = NMSE(N3)-NMSE(N9); I_r=G_r-G_ref; signs preserved explicitly",
            "null_predictors": ["zero", "training-core full-support ROI mean predictor"],
        },
        "statistical_analysis": {
            "independent_unit": "evaluation participant, n=13",
            "hierarchy": "average over 10 universes and 12 draws within participant; random seeds averaged within participant first; universes/draws/frames/ROIs/seeds never inflate n",
            "primary_contrast": "I_F1_vs_C1 Arm A B360 N3-N9 common-reference NMSE",
            "key_secondary_contrasts": ["C2_vs_C1", "F2_vs_C1", "F1_vs_C2", "F2_vs_C2", "J_F1_G_pretrained_minus_random", "J_F2_G_pretrained_minus_random"],
            "primary_procedure": "two-sided paired t-test on 13 participant-level values, alpha=0.05, 95% t CI",
            "secondary_multiplicity": "Holm-Bonferroni across the six predeclared key secondary paired-t p-values",
            "bootstrap": {"replicates": c.BOOTSTRAP_REPLICATES, "seed": c.BOOTSTRAP_SEED, "type": "participant percentile 95% CI"},
            "signflip": {"assignments": 8192, "type": "exact two-sided sign-flip diagnostic; not a gate"},
            "assumptions": ["independent evaluation participants", "approximately symmetric/normal participant-level contrasts for paired t", "symmetric null for sign-flip diagnostic", "conditional on frozen 10-core training pool/10 overlapping universes/12 draws; not training-population uncertainty"],
            "classification_rules": {
                "implementation_correctness": "PASS only after fresh independent verification; else TECHNICALLY_INVALID",
                "absolute_predictive_validity": "SUPPORTED iff Arm A B360 F1 and C1 at N3,N9 have mean common-ref NMSE<1, 95%CI upper<1, and paired difference vs both zero and training-mean null has mean<0 and 95%CI upper<0; INCONCLUSIVE if some evidence; else NOT_SUPPORTED",
                "allocation_replication": "SUPPORTED iff I_F1C1 mean<0, 95%CI upper<0, p<0.05, >=9/13 negative, zero eval-LOO sign reversal; CONTRADICTORY_OPPOSITE_DIRECTION iff positive with CI lower>0,p<0.05,>=9/13 positive; else INCONCLUSIVE",
                "C1_baseline_dependence": "REFERENCE_ROBUST_NEGATIVE if F1 vs C1 and vs C2 both negative significant; C1_REFERENCE_DEPENDENT if exactly one significant or opposite signs; else REFERENCE_INCONCLUSIVE",
                "pretraining_attribution": "SUPPORTED_PRETRAINING_SPECIFIC_ALLOCATION_GAIN iff J_G mean<0, 95%CI upper<0, p<0.05, >=9/13 negative, eval-LOO stable, all 5 seed-LOO means negative; opposite p<0.05 & >=9/13 positive -> CONTRADICTORY_OPPOSITE_DIRECTION; else INCONCLUSIVE; F1 primary, F2 secondary rule same",
            },
        },
        "robustness_controls": {
            "temporal_shift": {"offsets_frames": list(c.SHIFT_FRAMES), "operation": "cyclic within-support shift shifted[j]=original[(j-K) mod 120] applied to training and eval features within each participant's frozen support; targets/allocations unchanged; Arm A all 14 reps/10 universes/12 draws/N3-N6-N9", "verification": "bijection, single boundary wrap, equal support/frame counts, no train/test contamination, features changed; empirical null reported descriptively, never used for tuning"},
            "period_composition": {"labels": ["frame_probe", "frame_response", "frame_transition", "frame_fixation_only", "hist_fixation_only"], "scope": "all support frames and N3/N6/N9 allocations; role aggregates"},
            "nuisance_only": "cross-universe OLS using frozen 33-column nuisance design predicting residualized and raw targets; in-sample raw/residual nuisance R2 and residual covariance audit",
            "decomposition_and_calibration": "prediction variance, target variance, shrinkage slope/intercept, signed bias, bias2/scale/correlation NMSE decomposition and additive primary interaction decomposition",
            "reference_sensitivity": "I vs C1 and I vs C2 for all reporting reps; complete pairwise contrasts among 14 individual representations for Arms A/H/C and N3-N9/N3-N6/N6-N9",
            "matched_random": "J_G, J_I vs C1, per-seed J, leave-one-seed-out, all seeds; no seed selection",
            "LOO": "training-universe/core LOO effects (10) and leave-one-universe-out; evaluation-participant LOO direction stability; descriptive",
        },
        "resource_plan": {
            "caps": c.R10_CAPS,
            "preflight_measured_smoke": {
                "training_core_conventional": "10 participants/120 frames C1+C2 13.7 s wall",
                "training_core_f1f2_gpu": "10 participants F1+F2 11.2 s wall / 9.2 s GPU, A6000, repeat exact",
                "training_core_r1_gpu": "5 seeds 15.3 s wall / 13.4 s GPU",
                "training_core_r2_gpu": "5 seeds 20.9 s wall / 18.9 s GPU",
                "projected_full_extraction": "≈0.1 GPU-h, ≈0.1 CPU-h, feature caches <0.2 GB",
                "projected_readout_and_shifts": "<=35 conservative CPU-h, <=8 workers",
                "projected_private_storage": "<=15 GB including main+2 shift prediction arrays, features, metadata, receipts",
            },
            "stop_if_caps_threatened": True,
            "failed_attempts_preserved_and_counted": True,
        },
        "public_private_boundary": {
            "public": "aggregate counts/metrics, anonymized contrast summaries, protocols/configs/verifier receipts; no participant IDs/private paths/private hashes/predictions/raw signals/checkpoints",
            "private_root_outside_git": True,
        },
        "preoutcome_code_files": [
            "r10_common.py", "r10_task1_audit.py", "r10_extract.py",
            "r10_readout_lib.py", "r10_stats.py", "r10_run_matrix.py",
            "r10_analyze.py", "r10_synthetic_tests.py", "r10_freeze.py",
        ],
    }
    c.write_json(HERE / "R10_FROZEN_CONFIG.json", cfg)
    pre = _pre_verification_receipt()
    if not pre["all_preoutcome_checks_pass"]:
        raise RuntimeError("pre-outcome verification checks did not pass")
    c.write_json(HERE / "PREOUTCOME_VERIFICATION_RECEIPT.json", pre)
    # Dependency closure hashes (public-safe source files only).
    dep_files = [
        "pilot/transfer/p6/p6a1/p6a1_common.py",
        "pilot/transfer/p6/p6a1/p6a1_data.py",
        "pilot/transfer/p6/p6a1/p6a1_conventional.py",
        "pilot/transfer/p6/p6a1/p6a1_cbramod.py",
        "pilot/transfer/p6/p6a1/p6a1_labram.py",
        "pilot/transfer/p6/p6b1/p6b1_common.py",
        "pilot/transfer/p6/p6b1/p6b1_fitting.py",
        "pilot/transfer/p6/p6c/p6c_common.py",
        "pilot/transfer/p6/p6c/p6c_random.py",
        "pilot/transfer/icme_r9b/EXTERNAL_EXPERIMENT_PROTOCOL_V1.md",
        "pilot/transfer/icme_r9b/R9B_EXTERNAL_PROTOCOL_FROZEN.json",
        "pilot/transfer/icme_r9b/PROTOCOL_AMENDMENT_V1.md",
        "pilot/transfer/icme_r9b/PROTOCOL_AMENDMENT_V2.md",
        "pilot/transfer/icme_r9b/PROTOCOL_AMENDMENT_V3.md",
        "pilot/transfer/icme_r9b/R9B_PROTOCOL_FREEZE_MANIFEST.json",
        "pilot/transfer/icme_r9b/R9B_PROTOCOL_AMENDMENT_MANIFEST.json",
        "pilot/transfer/icme_r9b/R9B_PROTOCOL_AMENDMENT_V2_MANIFEST.json",
        "pilot/transfer/icme_r9b/R9B_PROTOCOL_AMENDMENT_V3_MANIFEST.json",
    ]
    # Freeze manifest includes protocol/config/audit/preoutcome receipt/production scripts.
    frozen_files = [
        "R10_EXTERNAL_PROTOCOL_V1.md", "R10_FROZEN_CONFIG.json",
        "R9B_MANIFEST_AUDIT.md", "R9B_MANIFEST_AUDIT.json",
        "PREOUTCOME_VERIFICATION_RECEIPT.json",
        *cfg["preoutcome_code_files"],
    ]
    manifest = {
        "schema": "r10-protocol-freeze-manifest-v1",
        "stage": c.R10_STAGE,
        "created_utc": c.now_utc(),
        "starting_commit": c.R10_STARTING_HEAD,
        "frozen_before_sealed_evaluation_signal_feature_target_prediction_access": True,
        "sealed_eval_accessed_before_this_manifest": False,
        "frozen_files_sha256": {name: c.sha256_file(HERE / name) for name in frozen_files},
        "dependency_files_sha256": {rel: c.sha256_file(c.WT / rel) for rel in dep_files},
        "model_public_identities": {
            "F1_checkpoint_sha256": c.MODEL_ASSETS["F1"]["checkpoint_sha256"],
            "F2_checkpoint_sha256": c.MODEL_ASSETS["F2"]["checkpoint_sha256"],
            "R1_state_fingerprints": c.MODEL_ASSETS["R1"]["state_fingerprints_sha256"],
            "R2_state_fingerprints": c.MODEL_ASSETS["R2"]["state_fingerprints_sha256"],
        },
        "pre_outcome_commit_note": "This manifest is committed/pushed before any sealed evaluation signal/feature/target/prediction access; commit SHA is logged privately after push and in final report.",
    }
    c.write_json(HERE / "R10_PROTOCOL_FREEZE_MANIFEST.json", manifest)
    # Private pre-access receipt binding private R9B manifests and smoke receipts.
    private = {
        "schema": "r10-preaccess-freeze-private-v1",
        "created_utc": manifest["created_utc"],
        "starting_commit": c.R10_STARTING_HEAD,
        "public_manifest_sha256": c.sha256_file(HERE / "R10_PROTOCOL_FREEZE_MANIFEST.json"),
        "private_r9b_manifest_sha256": {
            n: c.sha256_file(c.R9B_PRIV / n) for n in [
                "R9B_COHORT_ELIGIBILITY_MANIFEST_PRIVATE.json",
                "R9B_SEALED_EVALUATION_PARTITION_PRIVATE.json",
                "R9B_ALLOCATION_MANIFEST_PRIVATE.json",
            ]
        },
        "public_asset_source_checks": {
            "cbramod_checkpoint_sha256": c.sha256_file(c.asset_paths()["CBRA_MOD_CHECKPOINT"]),
            "labram_checkpoint_sha256": c.sha256_file(c.asset_paths()["LABRAM_CHECKPOINT"]),
        },
        "sealed_eval_accessed": False,
    }
    c.write_json(PRIV / "receipts/R10_PREACCESS_FREEZE_PRIVATE.json", private, private=True)
    c.append_resource_event({"stage": "R10-freeze", "status": "PASS", "sealed_eval_accessed": False})
    print(json.dumps({
        "status": "PASS", "frozen_files": len(frozen_files), "dependencies": len(dep_files),
        "manifest_sha256": c.sha256_file(HERE / "R10_PROTOCOL_FREEZE_MANIFEST.json"),
        "preoutcome_checks_pass": pre["all_preoutcome_checks_pass"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
