#!/usr/bin/env python3
"""Freeze R11 protocol/config/code before new diagnostic execution."""
from __future__ import annotations

import json
import pathlib
import time

import r11_common as rc

HERE = rc.HERE
WT = rc.WT


def main():
    cfg = {
        "schema": "r11-frozen-config-v1", "stage": "ICME-R11",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "starting_head": rc.STARTING_HEAD,
        "scope": "Retrospective exploratory allocation validity and readout mechanism audit on frozen ds007216 B360 caches/allocations and public NeuroBOLT aggregates; no new datasets/payload/checkpoints/models.",
        "frozen_r10_artifacts_preserved": True,
        "task1": {
            "definitions": {
                "G": "NMSE(N3)-NMSE(N9); >0 means N9 improves",
                "I": "G_r-G_ref; >0 means r has greater N9/diversity gain than ref",
                "J": "G_pretrained-mean_seed(G_random); >0 means pretrained has greater N9/diversity gain than random",
            },
            "audit_outputs": ["R11_TASK1_AUDIT.json", "R11_R10_INTERPRETATION_CORRECTION.md"],
            "paired_A_minus_C": "participant-level I_A,p - I_C,p for F1-vs-C1 (n=13), plus H-C and A-H descriptive",
        },
        "task2_sweep": {
            "representations": rc.REPS, "reporting_representations": list(rc.REPORT_REPS),
            "rho_grid": list(rc.RHO_GRID), "allocations": "frozen R10 B360 10 universes x12 draws x N3/N6/N9",
            "rho_0.01_reuse_crosscheck": "R10 Arm C predictions read-only; R11 recomputes all rho metrics; new predictions stored only for non-0.01 rhos",
            "metrics": ["common_reference_nmse", "raw_mse", "pearson_r", "r2_eval", "bias_signed",
                        "prediction_variance", "target_variance", "calibration_slope", "calibration_intercept",
                        "energy_nmse", "alignment_nmse", "delta_nmse", "zero_nmse",
                        "train_common_reference_nmse", "eval_minus_train_gap"],
            "diagnostics": ["selected_alpha_normalized", "alpha_actual", "target_df", "achieved_df",
                            "achieved_df_fraction", "n_fit_rows", "design_rank", "n_features",
                            "min_singular_positive", "max_singular", "cond_ratio"],
            "no_outcome_based_rho_selection": True,
        },
        "task3_controls": {
            "error_decomposition": "MSE(y,p)-MSE(y,0)=E[p²]-2E[yp]; NMSE-normalized delta=energy+alignment; G/I/J component closure exact",
            "eval_shift": {"offsets_frames": list(rc.EVAL_SHIFT_OFFSETS), "arms": ["A", "C_rho0.01"], "training_unshifted": True, "eval_cyclic_within_120_support": True},
            "train_eval_shifts_refit": {"offsets_frames": list(rc.TRAIN_EVAL_SHIFT_OFFSETS), "new_offsets": [15, 45], "reused_r10_offsets": [0, 30, 60], "arms": ["A"], "all_participant_features_shifted": True},
            "participant_specific_offsets": {"draws": rc.PSHIFT_DRAWS, "seed": rc.PSHIFT_SEED,
                                             "formula": "uint64(sha256('r11-pshift|20261223|draw|private_participant_id')) mod 120",
                                             "both_training_and_eval_features_shifted_per_participant": True, "arms": ["A"]},
            "synthetic_null": {"draws": rc.SYNTH_NULL_DRAWS, "seed": rc.SYNTH_NULL_SEED,
                               "generator": "multivariate Fourier phase randomization shared phase per non-DC/non-Nyquist frequency across 64 ROIs; exact circular temporal/ROI covariance and mean preservation; finite-sample linear edge deviation quantified",
                               "arms": ["A", "C_rho0.01"], "common_reference_variance_recomputed_from_synthetic_targets": True},
            "known_signal": {"seeds": {k: list(v) for k, v in rc.KNOWN_SIGNAL_SEEDS.items()},
                             "families": {"C1_planted": "rank-4 linear map of 4 deterministic selected C1 columns (seed-chosen) common across participants + phase-randomized real-target residual noise scaled so signal RMS=2x noise RMS",
                                          "F1_planted": "same using F1 columns/features"},
                             "arms": ["A", "C_rho0.01"], "common_reference_variance_recomputed_from_synthetic_targets": True},
        },
        "statistics": {
            "independent_unit": "evaluation participant n=13",
            "hierarchy": "average over 10 universes and 12 draws; random seeds averaged within participant first",
            "primary_inference": "two-sided paired t 95% CI; percentile bootstrap 10,000 seed 20261222 corrected x[boot_idx]; exact 2^13 two-sided sign-flip diagnostic",
            "MC_uncertainty": "replicate mean/SD/2.5-97.5 percentiles; empirical add-one two-sided p where comparing observed to null or known controls",
            "training_conditional_only": True,
            "classifications": {
                "numerical_semantic_correctness": "PASS only after independent replay; else TECHNICALLY_INVALID",
                "readout_dependent_reversal": "READOUT_DEPENDENCE_SUPPORTED if ds007216 paired A-C interaction difference >0 with 95% t CI excluding 0 and rho sweep reports fixed-complexity contrast; else INCONCLUSIVE/NOT_SUPPORTED",
                "absolute_predictive_validity": "SUPPORTED iff Arm A and fixed rho=.01 C1/F1 N3/N9 have mean NMSE<1, CI upper<1 and beat both zero/train-mean nulls with 95% CI; INCONCLUSIVE if partial; else NOT_SUPPORTED",
                "temporal_specificity": "SUPPORTED iff observed primary Arm A F1-vs-C1 interaction is outside synthetic-null 95% interval (empirical two-sided p<=0.05) and eval-only/train+eval/participant-specific controls attenuate/do not reproduce aligned association; else ESTIMATION_VARIANCE_OR_NONSPECIFIC/INCONCLUSIVE",
                "estimation_variance_vs_prediction": "ALIGNMENT_SUPPORTED if alignment component has same sign as interaction, 95% t CI excludes zero, and null/shift controls overlap observed; else ESTIMATION_VARIANCE_DOMINATED_OR_INCONCLUSIVE",
                "pretraining_attribution": "corrected J>0 means pretrained greater diversity gain than random; report F1/R1 and F2/R2 across readouts; SUPPORTED if positive-sign CI excludes zero after Holm over two families at primary Arm A",
                "ICME_viability": "VIABLE_POSITIVE_REPLICATION_CLAIM only if absolute validity SUPPORTED and temporal specificity SUPPORTED and readout-robust same-sign interaction across all rho; VIABLE_METHODOLOGICAL_WARNING_PAPER if readout dependence/non-specificity/estimation variance established without positive replication; NOT_VIABLE otherwise",
            },
        },
        "resource_caps": rc.RESOURCE_CAPS,
        "diagnostic_code_files": ["r11_common.py", "r11_task1_audit.py", "r11_engine.py", "r11_sweep.py",
                                  "r11_controls.py", "r11_synthetic_tests.py", "r11_freeze.py"],
    }
    rc.write_json(HERE / "R11_FROZEN_CONFIG.json", cfg)
    frozen = ["R11_PROTOCOL.md", "R11_FROZEN_CONFIG.json", "R11_TASK1_AUDIT.json",
              "R11_R10_INTERPRETATION_CORRECTION.md", "R11_SYNTHETIC_TESTS_RECEIPT.json", *cfg["diagnostic_code_files"]]
    deps = [
        "pilot/transfer/icme_r10/r10_common.py", "pilot/transfer/icme_r10/r10_readout_lib.py",
        "pilot/transfer/icme_r10/r10_stats_v2.py", "pilot/transfer/icme_r10/R10_EXTERNAL_PROTOCOL_V1.md",
        "pilot/transfer/icme_r10/R10_FROZEN_CONFIG.json", "pilot/transfer/icme_r10/R10_PROTOCOL_FREEZE_MANIFEST.json",
        "pilot/transfer/p6/p6b1/p6b1_fitting.py", "pilot/transfer/p6/p6b1/p6b1_common.py",
    ]
    man = {
        "schema": "r11-protocol-freeze-manifest-v1", "stage": "ICME-R11",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "starting_head": rc.STARTING_HEAD,
        "frozen_before_new_r11_diagnostic_execution": True,
        "new_r11_diagnostics_executed_before_freeze": False,
        "frozen_files_sha256": {n: rc.sha_file(HERE / n) for n in frozen},
        "dependency_files_sha256": {r: rc.sha_file(WT / r) for r in deps},
    }
    rc.write_json(HERE / "R11_PROTOCOL_FREEZE_MANIFEST.json", man)
    prog = {
        "schema": "icme-r11-task-progress-v1", "stage": "ICME-R11",
        "status": "PRE_DIAGNOSTIC_FROZEN", "starting_head": rc.STARTING_HEAD,
        "created_utc": man["created_utc"],
        "tasks": {
            "Task1_interpretation_and_reversal_audit": {"status": "complete", "artifacts": ["R11_TASK1_AUDIT.json", "R11_R10_INTERPRETATION_CORRECTION.md"]},
            "Task2_readout_sweep": {"status": "frozen_pending_execution"},
            "Task3_decomposition_controls": {"status": "frozen_pending_execution"},
            "Task4_independent_verification": {"status": "pending"},
        },
    }
    rc.write_json(HERE / "TASK_PROGRESS.json", prog)
    print(json.dumps({"status": "PASS", "frozen_files": len(frozen), "dependencies": len(deps),
                      "manifest_sha256": rc.sha_file(HERE / "R11_PROTOCOL_FREEZE_MANIFEST.json")}, indent=2))


if __name__ == "__main__":
    main()
