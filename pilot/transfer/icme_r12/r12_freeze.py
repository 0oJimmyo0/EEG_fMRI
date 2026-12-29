#!/usr/bin/env python3
"""Create ICME-R12 frozen config and pre-execution freeze manifest."""
from __future__ import annotations

import hashlib
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12_common as rc  # noqa: E402
import r12_engine as eng  # noqa: E402
import r12_synthetic as syn  # noqa: E402


def main() -> int:
    manifest_path = HERE / "R12_PROTOCOL_FREEZE_MANIFEST.json"
    if manifest_path.exists():
        raise SystemExit("R12 freeze manifest already exists; refusing overwrite")
    pre = rc.load(HERE / "R12_PRE_FREEZE_SYNTHETIC_TESTS.json")
    der = rc.load(HERE / "R12B_DERIVATION_VERIFICATION.json")
    if pre.get("status") != "PASS" or int(pre.get("n_failures", 1)) != 0:
        raise SystemExit("pre-freeze synthetic tests not PASS")
    if der.get("status") != "PASS" or int(der.get("n_failures", 1)) != 0:
        raise SystemExit("derivation verification not PASS")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.WT, text=True).strip()
    if head != rc.STARTING_HEAD:
        raise SystemExit(f"starting HEAD mismatch: {head} != {rc.STARTING_HEAD}")

    cfg = {
        "schema": "r12-frozen-config-v1",
        "stage": rc.STAGE,
        "starting_head": rc.STARTING_HEAD,
        "authorization": "explicit researcher prompt 2026-12-23; STOP after R12; no manuscript drafting; no third-dataset execution",
        "data_scope": {
            "R12A_B": "public literature/repositories and synthetic fixtures only",
            "R12C_D": "controlled synthetic features/targets; no participant data",
            "R12E": "frozen ds007216 v1.2.0 caches/allocations and R11 frozen private/public outputs read-only; public NeuroBOLT historical aggregates only; no third dataset or new participant data",
            "private_outputs_outside_git": True,
        },
        "readout": {
            "standardization": "ddof=0, zero-variance scale=1, train-only",
            "centering": "train design mean; intercept unpenalized",
            "ridge": "alpha_actual=alpha_normalized*n_fit; SVD on centered standardized design",
            "fixed_df_bisection_iterations": 200,
            "fixed_df_rho_primary": rc.FIXED_DF_RHO,
            "fixed_df_rho_grid": [0.01, 0.05],
            "fixed_normalized_alpha_primary": rc.FIXED_NORM_ALPHA,
            "nec_rho0_primary": rc.NEC_RHO0,
            "nec_rho0_grid": list(rc.NEC_RHO0_GRID),
            "nec_target_formula": "G0 = rho0^2 * n_outer/(n_outer-1); solve G_train(alpha_norm)=G0 on inner participant folds; K_train=1/n_outer+G_train",
            "arms": list(syn.ARMS),
            "metric_keys": list(syn.METRIC_KEYS),
            "diag_keys": list(syn.DIAG_KEYS),
        },
        "analytical_verification": {
            "script": "r12_derive_verify.py",
            "receipt": "R12B_DERIVATION_VERIFICATION.json",
            "status": der["status"],
            "n_checks": der["n_checks"],
            "n_failures": der["n_failures"],
        },
        "pre_freeze_synthetic_tests": {
            "script": "r12_synthetic_tests.py",
            "receipt": "R12_PRE_FREEZE_SYNTHETIC_TESTS.json",
            "status": pre["status"],
            "n_checks": pre["n_checks"],
            "n_failures": pre["n_failures"],
            "full_monte_carlo_executed": False,
        },
        "synthetic": {
            "null_reps": rc.SYNTH_NULL_REPS,
            "known_reps": rc.SYNTH_KNOWN_REPS,
            "q_rois": rc.SYNTH_Q,
            "train_pool_participants": rc.SYNTH_TRAIN_POOL,
            "frames_per_support": rc.SYNTH_FRAMES,
            "eval_participants": rc.SYNTH_EVAL_PARTICIPANTS,
            "known_snr_levels": list(rc.SYNTH_KNOWN_SNRS),
            "seed_base": rc.SYNTH_SEED_BASE,
            "seed_scheme": "SHA-256 of frozen labels r12-synth-feat|scenario|rep, r12-synth-target|group|rep, r12-synth-alloc|scenario|rep|alloc, r12-synth-signal|scenario|rep, r12-synth-known-noise|scenario|rep|snr",
            "allocations": {"N3": {"n_participants": 3, "frames_per_participant": 120, "offset": 0},
                            "N9": {"n_participants": 9, "frames_per_participant": 40, "offsets": "uniform integer 0..80 per participant"}},
            "null_scenarios": list(syn.NULL_SCENARIOS),
            "known_scenarios": list(syn.KNOWN_SCENARIOS),
            "primary_pairs": [list(x) for x in syn.PRIMARY_PAIRS],
            "arms": list(syn.ARMS),
            "known_signal_construction": "rank-4 signal from 4 random feature columns per rep/scenario; centered over all 22 participants/frames; scaled to exact noise-variance ratio; independent noise per SNR; AR(1) noise phi_y=0.7 for correlated known scenario",
        },
        "retrospective": {
            "reps": list(rc.REPS),
            "universes": 10,
            "allocations": 360,
            "allocation_N": ["N3", "N6", "N9"],
            "r11_synthetic_null_draws": 10,
            "r11_synthetic_null_arms": ["A", "C_rho0.01"],
            "gates": {
                "retro_diagnostic_supported": "Spearman(K_exact, observed R11 synth-null energy) >= 0.90 for both fixed-df C and adaptive A; Spearman(K_train, observed) >= 0.80 for at least one stratum; Pearson predicted-vs-observed N3-N9 gap across cells >= 0.80",
                "retro_diagnostic_partial": "at least one threshold met",
                "real_control_labels": "REAL_INTERACTION_ATTENUATED if |I_NEC|<=0.5|I_A|; REAL_INTERACTION_SIMILAR if 0.5<ratio<1.5; REAL_INTERACTION_STRENGTHENED if ratio>=1.5; sign reversal reported separately",
            },
        },
        "decision_criteria": {
            "diagnostic_analytic_validation": "R12B exact fixtures PASS; i.i.d.-scenario fixed-arm synthetic mean realized energy within 5% relative or 3 MC SE of analytic K_exact; correlated-target ratio >1 reported",
            "diagnostic_rank_calibration": "fixed-arm null cells Spearman(K_train, realized energy) >= 0.80; NEC realized-energy max/min across scenarios/allocs <= 1.25 (or reported failure)",
            "null_mitigation": "NEC_0.05 vs A_tuned_ridge, fixed_df_0.01, fixed_df_0.05: H_null = mean over 5 primary pairs of |mean_reps I_pair|; require H_NEC <= 0.5*H_comp with paired-bootstrap 95% CI upper of H_NEC-H_comp < 0 (unless H_comp <=0.001, then H_NEC <=0.001); per-rep null significant rate reduced >=50%; mean |G| averaged over scenarios reduced",
            "known_signal_preservation": "at SNR=8.0 mean Imp_NEC>0 with 95% MC CI excluding 0 in every scenario; at SNR 0.5 and 2.0 pooled retention Imp_NEC/Imp_A >= 0.75; energy_NEC>1e-6; no scenario with Imp_NEC significantly negative while Arm A positive",
            "classification": "MITIGATION_SUPPORTED iff null mitigation AND known-signal preservation; NULL_CONTROL_TRADEOFF iff null mitigation but preservation fails; DIAGNOSTIC_VALID_BUT_CONTROL_INSUFFICIENT iff diagnostics valid but null mitigation fails; NOT_SUPPORTED otherwise",
            "mc_uncertainty": "sample mean/SD/SE normal 95% CI over independent reps; paired bootstrap over rep index 10,000 seed 20261222 for arm differences/ratios; exact sign-flip for n=13 real retrospective",
            "coverage_fixture": "fixed feature design, 600 independent target draws (i.i.d. and AR(1) phi=0.7), fixed arms; exact analytic conditional truth; participant t-CI coverage and MC CI coverage reported",
            "no_post_outcome_tuning": True,
            "no_evaluation_target_dependent_control_tuning": True,
            "explicit_stop_after_R12": True,
        },
        "resource_caps": rc.RESOURCE_CAPS,
        "frozen_code_files": [
            "r12_common.py", "r12_engine.py", "r12_derive_verify.py",
            "r12_synthetic.py", "r12_synthetic_tests.py", "r12_retrospective.py",
            "r12_freeze.py",
        ],
        "frozen_document_files": [
            "R12A_NOVELTY_REVIEW.md", "R12A_LITERATURE_MATRIX.csv", "R12A_LITERATURE_MATRIX.json",
            "R12B_ANALYTICAL_DERIVATIONS.md", "R12B_DERIVATION_VERIFICATION.json",
            "R12_PROTOCOL.md", "R12_PRE_FREEZE_SYNTHETIC_TESTS.json",
        ],
        "frozen_scope_exclusions": [
            "no new participant data/downloads/checkpoints/neural training",
            "no third-dataset worktree/outcomes",
            "no ACM MM modification",
            "no manuscript drafting",
        ],
    }
    rc.write_json(HERE / "R12_FROZEN_CONFIG.json", cfg)
    frozen_files = [HERE / f for f in cfg["frozen_code_files"] + cfg["frozen_document_files"]]
    frozen_hashes = {p.name: rc.sha_file(p) for p in frozen_files}
    dep_rels = [
        "pilot/transfer/icme_r10/r10_common.py",
        "pilot/transfer/icme_r10/r10_readout_lib.py",
        "pilot/transfer/icme_r10/R10_FROZEN_CONFIG.json",
        "pilot/transfer/icme_r10/R10_EXTERNAL_PROTOCOL_V1.md",
        "pilot/transfer/p6/p6b1/p6b1_fitting.py",
        "pilot/transfer/p6/p6b1/p6b1_common.py",
        "pilot/transfer/icme_r11/r11_engine.py",
        "pilot/transfer/icme_r11/r11_common.py",
        "pilot/transfer/icme_r11/R11_FROZEN_CONFIG.json",
        "pilot/transfer/icme_r11/R11_PROTOCOL_FREEZE_MANIFEST.json",
    ]
    dep_hashes = {}
    for rel in dep_rels:
        p = rc.WT / rel
        if not p.is_file():
            raise SystemExit(f"missing dependency {rel}")
        dep_hashes[rel] = rc.sha_file(p)
    manifest = {
        "schema": "r12-protocol-freeze-manifest-v1",
        "stage": "ICME-R12",
        "created_utc": rc.now_utc(),
        "starting_head": rc.STARTING_HEAD,
        "freeze_commit_base": rc.STARTING_HEAD,
        "frozen_before_R12C_synthetic_execution": True,
        "frozen_before_R12E_retrospective_execution": True,
        "full_synthetic_monte_carlo_executed_before_freeze": False,
        "retrospective_diagnostics_executed_before_freeze": False,
        "pre_freeze_derivation_verification": {"status": der["status"], "n_checks": der["n_checks"], "n_failures": der["n_failures"]},
        "pre_freeze_synthetic_implementation_tests": {"status": pre["status"], "n_checks": pre["n_checks"], "n_failures": pre["n_failures"]},
        "frozen_files_sha256": frozen_hashes,
        "dependency_files_sha256": dep_hashes,
        "config_sha256": rc.sha_file(HERE / "R12_FROZEN_CONFIG.json"),
    }
    rc.write_json(manifest_path, manifest)
    print(f"Wrote R12_FROZEN_CONFIG.json and R12_PROTOCOL_FREEZE_MANIFEST.json ({len(frozen_hashes)} frozen files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
