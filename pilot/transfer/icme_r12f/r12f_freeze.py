#!/usr/bin/env python3
"""Create ICME-R12F frozen config and pre-execution freeze manifest."""
from __future__ import annotations

import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12f_common as rc  # noqa: E402


def main() -> int:
    mpath = HERE / "R12F_PROTOCOL_FREEZE_MANIFEST.json"
    if mpath.exists():
        raise SystemExit("R12F freeze manifest already exists; refusing overwrite")
    pre = rc.load(HERE / "R12F_PREEXECUTION_TESTS.json")
    der = rc.load(HERE / "R12F_B_DERIVATION_VERIFICATION.json")
    if pre.get("status") != "PASS" or int(pre.get("n_failures", 1)) != 0:
        raise SystemExit("pre-execution tests not PASS")
    if der.get("status") != "PASS" or int(der.get("n_failures", 1)) != 0:
        raise SystemExit("B derivation verification not PASS")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.WT, text=True).strip()
    if head != rc.STARTING_HEAD:
        raise SystemExit(f"starting HEAD mismatch {head} != {rc.STARTING_HEAD}")
    cfg = {
        "schema": "r12f-frozen-config-v1", "stage": rc.STAGE,
        "starting_head": rc.STARTING_HEAD,
        "authorization": "explicit researcher prompt 2026-12-23: R12F-A through R12F-D only; STOP after R12F; preserve R12/prior findings/frozen artifacts/exposures; no new data/checkpoints/downloads; no new NeuroBOLT access; no third dataset/R11G/ACM MM; no manuscript; no new mitigation search; resources CPU<=120 core-h, workers<=8, RAM<=48 GB, GPU 0, private storage<=15 GB",
        "data_scope": {
            "A": "frozen R12 synthetic private metrics read-only plus new additive shared-manifest synthetic sensitivity",
            "B": "analytical derivations and small deterministic numerical fixtures",
            "C": "controlled synthetic null/known-signal experiments only",
            "D": "frozen R10/R11/R12 ds007216 B360 caches/manifests read-only; public aggregates only; no third dataset",
        },
        "constants": {
            "scenarios_8": [s["name"] for s in rc.R12_SCENARIOS],
            "primary_scenarios_5": list(rc.PRIMARY_SCENARIOS),
            "primary_pairs_3": [list(p) for p in rc.PRIMARY_PAIRS],
            "diag_arms": list(rc.DIAG_ARMS),
            "fixed_arms": list(rc.FIXED_ARMS),
            "shared_manifest_reps": rc.SHARED_MANIFEST_REPS,
            "diag_reps": rc.DIAG_REPS,
            "surrogate_designs": rc.SURROGATE_DESIGNS,
            "surrogate_draws": rc.SURROGATE_DRAWS,
            "surrogate_test_draws": rc.SURROGATE_TEST_DRAWS,
            "known_reps": rc.KNOWN_REPS,
            "known_snrs": list(rc.KNOWN_SNRS),
            "known_surrogate_designs": rc.KNOWN_SURROGATE_DESIGNS,
            "known_surrogate_draws": rc.KNOWN_SURROGATE_DRAWS,
            "known_surrogate_test_draws": rc.KNOWN_SURROGATE_TEST_DRAWS,
            "taper_K": rc.TAPER_K,
            "ar_clip": rc.AR_CLIP,
            "retro_phase_draws": 199,
            "retro_phase_variants": ["mean_preserved", "centered"],
            "retro_primary_reps": ["F1", "C1"],
            "retro_sensitivity_reps": ["C2", "F2"],
            "retro_primary_arms": ["A_tuned_ridge", "fixed_df_0.01"],
            "retro_sensitivity_arms": ["fixed_norm_100"],
        },
        "seed_schemes": {
            "shared_manifest": "make_manifest_from_seed(hash_u64('r12f-shared-alloc|'+rep)); features identical R12 r12-synth-feat|scenario|rep; targets identical R12 r12-synth-target|group|rep",
            "diag_null": "feature r12f-feat|scenario|rep; target r12f-target|group|rep; manifest r12f-manifest|rep; all shared across scenarios within group/manifest across all; fixed V=1 primary plus estimated-V sensitivity from training-pool target variance",
            "surrogate_null": "reference r12f-surr-ref|group|design; source r12f-surr-source|group|design; test r12f-surr-test|group|design|h; tapered empirical K=20 covariance from reference training pool; Cholesky Gaussian full 22-participant draws",
            "known": "features r12f-known-feat|scenario|rep; signal r12f-known-signal|group|rep (4 random columns of aligned representation features, participant-time demeaned, SNR scaling); noise r12f-known-noise|group|rep|snr; manifest r12f-known-manifest|rep; surrogate ref/test analogous r12f-known-surr-*",
            "retro_phase": "phase r12f-retro-phase|variant|draw; multivariate Fourier phase randomization shared phases across ROIs per participant; variants mean_preserved and centered",
        },
        "diagnostics": {
            "methods": ["oracle_cov", "iid_proxy", "ar1_cov_train", "emp_taper_cov_train", "surrogate_full_pipeline"],
            "strict_trainonly_cv_methods": ["oracle_cv", "iid_cv", "ar1_cv", "emp_cv"],
            "dependency_labels": {
                "oracle_cov": "oracle true covariance + actual eval features (benchmark only)",
                "iid_proxy": "unlabeled-evaluation-feature-dependent iid covariance proxy; Arm A plug-in outcome-dependent",
                "ar1_cov_train": "train-only covariance estimation + unlabeled eval features (primary); Arm A plug-in outcome-dependent; strict CV variant inductive train-only",
                "emp_taper_cov_train": "train-only tapered empirical covariance + unlabeled eval features (primary); Arm A plug-in outcome-dependent; strict CV variant inductive train-only",
                "surrogate_full_pipeline": "outcome-dependent train-only tapered covariance parametric Gaussian full-pipeline refitting including Arm A inner CV",
            },
            "intervals": "normal predictive interval mu_hat +/- 1.96 sqrt(var_hat) for analytical diagnostics; surrogate 2.5/97.5 empirical quantiles; participant-t intervals from 13 eval participant values; explicit MC uncertainty",
            "estimated_V_sensitivity": "estimated V_r from full training pool target variance; fixed-V analytic formula not claimed exact; report descriptive",
        },
        "frozen_success_criteria": {
            "oracle_cov_valid": "fixed-arm cells: mean|bias|/rms(tau)<=0.02 (or abs<=1e-8), median var ratio in [0.85,1.15], predictive coverage in [0.90,0.98] for energy and total",
            "train_only_cov_valid": "both ar1_cov_train and emp_taper_cov_train on fixed arms: MAE(mu_hat)<=0.5x MAE(iid_proxy), Spearman(mu_hat,tau)>=0.85, median var ratio in [0.5,2.0], energy and total predictive coverage in [0.85,0.98]",
            "strict_trainonly_cv_valid": "MAE<=0.5x iid_cv MAE and CV energy coverage in [0.85,0.98] (separately classified)",
            "surrogate_null_calibrated": "nested test draws primary null method5 total/energy/alignment: rejection at alpha=.05 in [0.015,0.085], 95% surrogate quantile interval coverage in [0.90,0.98], |mean(surr_mean)-mean(I_obs)|/sd(I_obs)<=0.10, variance ratio in [0.80,1.25]",
            "participant_t_miscalibrated": "fixed-arm participant-t 95% CI coverage of tau_cond <0.85 or centered rejection >0.10 -> PARTICIPANT_T_MISCALIBRATED",
            "known_signal_discrimination": "SNR=8 at least one known group/arm/pair true signal-induced total interaction shift nonzero (95% CI excludes 0 and |shift|>2x null predictive SD) AND method5 null-calibrated total test rejects >=50% known-signal test draws with matched-null false rejection in [0.015,0.085]",
            "reversal_sign_accuracy": "sign agreement mu_hat vs tau_true on |tau_true|>2*MC_SE>=0.75 and readout reversal-pattern agreement; report all",
            "retrospective": "reproduce R10/R11 interactions; phase mean_preserved primary and centered sensitivity; observed vs surrogate null 95% quantile/add-one p; classify RETRO_OBSERVED_EXCEEDS_SURROGATE_NULL only if outside 95% interval and p<=0.05 with direction consistent; else RETRO_NO_EXCEEDANCE/RETRO_INCONCLUSIVE; exploratory only",
        },
        "R12F_B_verification": {"status": der["status"], "n_checks": der["n_checks"], "n_failures": der["n_failures"]},
        "R12F_preexecution_tests": {"status": pre["status"], "n_checks": pre["n_checks"], "n_failures": pre["n_failures"]},
        "resource_caps": rc.R12F_CAPS,
        "frozen_code_files": [
            "r12f_common.py", "r12f_analytical.py", "r12f_diag_engine.py",
            "r12f_shared_manifest.py", "r12f_diag_null.py", "r12f_surrogate.py",
            "r12f_known.py", "r12f_known_surrogate.py", "r12f_retro_phase.py",
            "r12f_derive_verify.py", "r12f_prefreeze_tests.py", "r12f_freeze.py",
        ],
        "frozen_document_files": [
            "R12F_A_STATISTICAL_REVIEW_AND_AUDIT.md", "R12F_A_LITERATURE_MATRIX.csv",
            "R12F_A_LITERATURE_MATRIX.json", "R12F_B_ANALYTICAL_PAIRED.md",
            "R12F_B_DERIVATION_VERIFICATION.json", "R12F_PROTOCOL.md",
            "R12F_PREEXECUTION_TESTS.json",
        ],
        "post_freeze_additive_expected": ["r12f_*_analyze.py", "r12f_decide.py", "r12f_figures.py", "r12f_resource_ledger.py", "r12f_independent_verify.py", "reports/docs/governance"],
    }
    rc.write_json(HERE / "R12F_FROZEN_CONFIG.json", cfg)
    files = cfg["frozen_code_files"] + cfg["frozen_document_files"]
    hashes = {n: rc.sha_file(HERE / n) for n in files}
    deps = [
        "pilot/transfer/icme_r12/r12_common.py", "pilot/transfer/icme_r12/r12_engine.py",
        "pilot/transfer/icme_r12/r12_synthetic.py", "pilot/transfer/icme_r12/R12_FROZEN_CONFIG.json",
        "pilot/transfer/icme_r12/R12_PROTOCOL_FREEZE_MANIFEST.json",
        "pilot/transfer/icme_r10/r10_common.py", "pilot/transfer/icme_r10/r10_readout_lib.py",
        "pilot/transfer/p6/p6b1/p6b1_fitting.py",
    ]
    dep_hashes = {rel: rc.sha_file(rc.WT / rel) for rel in deps}
    man = {
        "schema": "r12f-protocol-freeze-manifest-v1", "stage": "ICME-R12F",
        "created_utc": rc.now_utc(), "starting_head": rc.STARTING_HEAD,
        "frozen_before_new_experimental_outcomes": True,
        "pre_execution_tests": {"status": pre["status"], "n_checks": pre["n_checks"], "n_failures": pre["n_failures"]},
        "B_derivation_verification": {"status": der["status"], "n_checks": der["n_checks"], "n_failures": der["n_failures"]},
        "frozen_files_sha256": hashes,
        "dependency_files_sha256": dep_hashes,
        "config_sha256": rc.sha_file(HERE / "R12F_FROZEN_CONFIG.json"),
    }
    rc.write_json(mpath, man)
    print(f"Wrote R12F_FROZEN_CONFIG.json and R12F_PROTOCOL_FREEZE_MANIFEST.json ({len(hashes)} frozen files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
