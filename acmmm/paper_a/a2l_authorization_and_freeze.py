"""A2-L L0 resumed authorization provenance and pre-score protocol freeze.

Records the researcher-confirmed author permission for academic research use of
the pinned official LSMI implementation (public-safe basis/scope summary; private
correspondence retained outside public Git by researcher), preserves the prior
license-block receipts, verifies static provenance/hashes, and freezes all L1
synthetic qualification, L2 36-fit real-data qualification, and L3 verification
settings before any new LSMI execution or assessment scoring. No official LSMI
code is imported/executed and no private feature data is read here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2l_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


def _git(cwd: Path, args: list[str]) -> str:
    return subprocess.check_output(["git", "-C", str(cwd)] + args, text=True).strip()


def _build_contract(
    *,
    scope_sha: str,
    authorization_sha: str,
    code_hashes: dict[str, str],
    feature_hashes: dict[str, str],
    official_commit: str,
    prior_blocker_sha: str,
    prior_closeout_sha: str,
) -> dict[str, Any]:
    return {
        "schema_version": "paper_a_a2l_pre_score_frozen_contract_v1",
        "stage": "A2-L LSMI Generalization Qualification",
        "status": "FROZEN_BEFORE_L1_L2_L3_EXECUTION_AND_ASSESSMENT_SCORING",
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "authorization_scope_receipt_sha256": scope_sha,
        "researcher_confirmed_authorization_receipt_sha256": authorization_sha,
        "prior_license_block_receipts_preserved": {
            "A2L_L0_PREFLIGHT_BLOCKED_RECEIPT.json": prior_blocker_sha,
            "A2L_L0_FINAL_CLOSEOUT_RECEIPT.json": prior_closeout_sha,
            "note": "Prior L0 license-block reports/receipts preserved historically; researcher then explicitly confirmed author permission obtained for academic research use of the pinned official third-party source code itself (not merely dataset/feature access).",
        },
        "prohibitions_confirmed": [
            "no new downloads/new packages/backbone training",
            "zero confirmation access",
            "do not execute P4 confirmation, P5 acquisition/additional benchmarks, or TIL-2; stop after A2-L",
            "preserve Gate I NOT_MET and Gate D not scientifically established",
            "preserve prior A1-E1C/A2-P and A2-L L0-blocked artifacts",
            "no official LSMI source modification; reuse pinned official implementation",
            "no assessment-role access during training/selection; exploratory assessment evaluation only after selection frozen",
            "no selection using predictive I, EMAP, or desired LSMI synergy values/agreement",
        ],
        "official_reference": {
            "repository_url": common.EXPECTED_OFFICIAL_LSMI_URL,
            "pinned_commit": official_commit,
            "source_hashes": dict(common.EXPECTED_LSMI_SOURCE_HASHES),
            "official_functions_reused_unchanged": [
                "utils.setup_seed",
                "utils.cls_network",
                "utils.feature_dataset",
                "entropy_estimation.MargKernel",
                "main_lsmi.obtain_feature_input",
                "main_lsmi.get_mutual_info",
                "main_lsmi.get_entropy",
                "main_lsmi.LSMI_estimation",
                "main_lsmi.RUS_adjustment",
            ],
            "official_code_modified": False,
            "documented_adaptation_scope": "Optional Adam weight_decay regularization, deterministic CPU DataLoader (shuffle=False, num_workers=0, drop_last=False), checkpoint state capture at frozen epochs, source_train-only fitting/PCA, source_select-only selection, and assessment evaluation separated after selection freeze. Official entropy training loop behavior (including absence of optimizer.zero_grad()) is preserved verbatim.",
            "environment": {
                "python_env": "acmmm-data/paper_a-a1e0/envs/lsmi_hydra",
                "torch": "2.12.1 CPU (cuda_available false observed)",
                "numpy": "2.4.2",
                "hydra": "1.3.2 real hydra no stub",
                "device": "cpu",
                "threads": 1,
                "dtype": "float32",
            },
            "license_note": "No public software license is claimed for the official repository; use is under the researcher-confirmed author permission recorded in the authorization receipt. Private correspondence/evidence stays outside public Git.",
        },
        "l1_synthetic_qualification_protocol": {
            "status": "FROZEN_REQUIRED_BEFORE_L2",
            "units_and_probes": {
                "perfect_2class_y_equals_x1_probe": "official get_mutual_info mean must equal ln2 within 1e-5 nats and differ from 1.0 bit by >0.1; natural-log nats verified",
                "rus_direct_probe": "3 frozen cases; official RUS_adjustment vs independent numpy implementation max abs diff <=1e-6 and total/R+U1/R+U2 sum preservation <=1e-6",
                "objective_fidelity": "official get_mutual_info per-sample values vs independent model forward + log_softmax formula max abs diff <=1e-5; sampling/order/class-prior checks exact",
                "sampling": "fixtures sampled with numpy default_rng fixed seeds; train seed = 1000 + seed, val size=256 with seed=2000+seed; deterministic Loader shuffle=False/num_workers=0/drop_last=False/batch_size=32; verify concatenated loader a,b,y bitwise equal input arrays and class counts/priors recorded",
                "state_immutability": "model state hashes before/after all official evaluations must be exactly equal",
                "reproducibility": "repeat representative control run must match all returned means and pointwise key summaries within 1e-6 nats",
                "known_state_controls": "30 frozen E0/E1C controls (5 regimes OR/AND/XOR/NOISY_XOR_0P1/ADDITIVE_LOGIT_SYNERGY_BETA4 x n_train 64/256 x seeds 0/1/2) run through adapted checkpoint-capturing path with H=64, weight_decay=0.0, 30/30 epochs, D=2; after discriminator training evaluate discriminator CE/accuracy on train then val loaders before entropy estimator creation (matching qualified E0/E1C adapter RNG-stream call order; DataLoader iterator creation consumes deterministic torch RNG); epoch-30 estimates must match preserved E0 official reference max abs diff <=1e-5 nats; all finite/identity/state gates pass; checkpoints at 5/10/20/30 captured",
            },
            "adapted_path_grid": {
                "fixtures": list(common.FIXTURES.keys()),
                "n_train": 256,
                "seed": 0,
                "hidden_dims": [16, 64],
                "weight_decay": 0.01,
                "input_dim": 2,
                "epochs": [5, 10, 20, 30],
                "purpose": "qualify adapted weight_decay>0 and checkpoint-selection path on every existing fixture; verify finite/identity/state-immutability/deterministic selection; descriptive selected vs epoch30 estimates, no outcome tuning",
            },
            "compression_population_vs_estimation_diagnostic": {
                "fixture": "existing exact XOR fixture p1=[[0,1],[1,0]] (balanced labels; exact discrete population known)",
                "representations": {
                    "full": "original 2-D one-hot binary features",
                    "invertible_permutation": "both modalities columns swapped [col1,col0] (deterministic bijection; exact population distribution is isomorphic and exactly preserved)",
                    "lossy_collapse": "both modalities mapped to constant vector [0.5,0.5] for every row (deterministic many-to-one lossy map; features carry zero label information)",
                },
                "sizes": [64, 256],
                "seeds": [0, 1, 2],
                "config": "input_dim=2, H=64, weight_decay=0.0, 30/30 epochs, checkpoint capture",
                "exact_population_optimal_discriminator_logscore_mi_nats": {
                    "full": {"I_X1Y": 0.0, "I_X2Y": 0.0, "I_X12Y": float(common.LN2)},
                    "invertible_permutation": {"I_X1Y": 0.0, "I_X2Y": 0.0, "I_X12Y": float(common.LN2)},
                    "lossy_collapse": {"I_X1Y": 0.0, "I_X2Y": 0.0, "I_X12Y": 0.0},
                },
                "exact_population_note": "For XOR with independent uniform binary X1,X2 and Y=X1 xor X2, Y is independent of each univariate feature X1 or X2, so Bayes-optimal uniform-prior log-score MI is exactly 0 for X1-Y and X2-Y; the joint (X1,X2) determines Y, so joint-Y exact value is ln2. Invertible permutation preserves (0,0,ln2); lossy constant features are independent of Y so exact limiting values are (0,0,0). Differences between full and invertible finite-sample estimates are estimation/optimization error at shared population estimand (0,0,ln2); lossy shift is a population estimand change (joint -ln2). Exact values analytically computed; report MAE across seeds/N vs exact population and full-vs-invertible vs full-vs-lossy comparison; no hard performance threshold beyond finite/identity/state gates (descriptive diagnostic with exact reference values).",
                "runs_count": 18,
            },
            "hard_gate_conditions": [
                "official source hashes match pinned commit",
                "units/RUS probes pass",
                "all 30 E0/E1C controls complete with finite outputs/pointwise arrays, identity ok, state unchanged, max abs diff vs E0 official reference <=1e-5",
                "adapted weight_decay>0 path runs finite/identity/state-unchanged with deterministic selection on all 5 fixtures x 2 hidden dims (10 runs)",
                "compression diagnostic 18 runs finite/identity/state-unchanged; exact population values verified",
                "deterministic repeat diff <=1e-6",
                "no output finite/identity/state/determinism failure",
            ],
            "failure_handling": "Any hard gate failure sets status L1_MATERIAL_VERIFICATION_FAILURE_STOP and stops before L2 training/selection/scoring; failed attempt/log preserved; no silent rerun or threshold relaxation.",
        },
        "l2_real_data_qualification_protocol": {
            "status": "FROZEN_BEFORE_TRAINING_SELECTION_AND_ASSESSMENT_SCORING",
            "feature_preprocessing": {
                "source_features": "existing A1-E1A frozen 512-D features selected by public A1E1A feature receipt hashes",
                "feature_hashes_expected": feature_hashes,
                "standardization": "per modality per feature on source_train only: mean = mean over source_train float64; std = max(std(ddof=0), 1e-6); z = ((raw - mean)/std).astype(float32); same stats applied to source_select and (only after selection freeze) assessment/development roles",
                "e1c_standardized_crosscheck": "D=512 standardized source_train/source_select arrays must be bitwise equal to preserved E1C standardized arrays (npz SHA 0a3ec24e...fe090); assessment standardized arrays crosschecked after selection freeze before exploratory scoring",
                "pca_for_D_less_than_512": "fit per modality on standardized source_train only in float64: center = train64.mean(axis=0); Xc = train64 - center; U,s,Vt = numpy.linalg.svd(Xc, full_matrices=False); deterministic sign convention per Vt row: j=argmax(abs(v)) first index; if v[j] < 0 multiply row by -1; top D rows P=Vt[:D]; projected = ((z_float64 - center) @ P.T).astype(float32); applied without refit to all roles",
                "D_512": "unprojected standardized 512-D features (official-default/E1C comparator input; no PCA projection)",
                "no_target_use_in_preprocessing": True,
                "selection_role_preprocessing_isolation": "prepare-features script reads only source_train/source_select raw feature arrays; assessment/development feature files are never opened until after selection freeze receipt exists",
            },
            "data_roles": {
                "fit_role": "source_train (2753 rows; 7 classes)",
                "selection_role": "source_select (628 rows; 7 classes)",
                "assessment_roles_exploratory_after_selection_freeze": ["source_assess (661 rows)", "development_assess (878 rows)"],
                "class_priors": "natural role empirical class priors; deterministic sequential sampling shuffle=False num_workers=0 drop_last=False batch_size=32; no class balancing/reweighting/resampling; all CE comparisons use identical role rows/order/labels",
                "confirmation_access": 0,
            },
            "grid": {
                "representation_dimensions": list(common.DIMS),
                "hidden_dimensions": list(common.HIDDEN_DIMS),
                "weight_decay": list(common.WEIGHT_DECAYS),
                "seeds": list(common.SEEDS),
                "checkpoint_epochs": list(common.CHECKPOINT_EPOCHS),
                "max_real_data_training_trajectories": common.TOTAL_TRAJECTORIES,
                "candidate_order": "nested ascending D, H, weight_decay, seed; global candidate_order 0..35",
                "total_trajectories": common.TOTAL_TRAJECTORIES,
                "total_checkpoint_candidates": common.TOTAL_TRAJECTORIES * len(common.CHECKPOINT_EPOCHS),
            },
            "density_ratio_sampling_and_objective": {
                "objective": "official uniform-prior log-score variational MI proxy log(K)+log softmax(out)[y] (natural-log nats, bits=nats/ln2; not exact MI)",
                "density_ratio_sampling": "discriminators trained on deterministic sequential source_train batches (batch_size=32, no resampling/class balancing, natural class priors); entropy MargKernel trained on marginal batches from same loader; evaluation on deterministic sequential loaders of the full role with identical row order/labels/class priors for model and baseline comparisons",
                "decomposition": "official LSMI_estimation RUS-adjusted R/U1/U2/S; negative components preserved unclipped; identity sum R+U1+U2+S == mean(I_X12Y) within 1e-5 nats and independent pointwise RUS recompute vs returned means <=1e-5",
                "units": "natural-log nats, explicit bits=nats/ln2",
            },
            "optimization": {
                "discriminator": "official cls_network(input_dim=D for unimodal, hidden_dim=H, output_dim=7; joint input_dim=2D); Adam lr=1e-3, weight_decay=grid wd (0.0 official default comparator or 0.01), StepLR step_size=15 gamma=0.1; loss=CE_uni1+CE_uni2+CE_joint; 30 epochs; optimizer.zero_grad per batch; deterministic CPU single-thread",
                "entropy": "official MargKernel(dim=D) K=5 full covariance lower-triangular; Adam lr=1e-3 weight_decay=grid wd, StepLR step_size=20 gamma=0.1; 30 epochs; official loop preserved verbatim INCLUDING absence of optimizer.zero_grad (documented upstream behavior; no local modification)",
                "random_seed": "utils.setup_seed(seed) once before discriminator model creation; after discriminator training evaluate discriminator CE/accuracy on source_train then source_select loaders only (pre-entropy discriminator CE evaluation; assessment roles not loaded) before entropy estimator creation; no reseed before entropy model creation. Preserves qualified E0/E1C adapter role-evaluation RNG-stream call order for available selection roles; deliberately omits E1C four-role pre-entropy assessment diagnostics to enforce source_select isolation (documented source-only isolation adaptation).",
                "checkpoint_capture": "state snapshots for discriminators and entropies saved at epochs 5,10,20,30 without altering training/RNG; all 36 trajectories saved to private checkpoint namespace",
            },
            "validation_ce_and_selection": {
                "validation_ce_definition": "full-role unclipped mean CrossEntropyLoss over deterministic sequential loader (batch_size=32, shuffle=False, num_workers=0, drop_last=False) for uni1, uni2, joint; selection_score(epoch) = CE_uni1(source_select)+CE_uni2(source_select)+CE_joint(source_select) (nats); computed from saved checkpoint states; source_train CE recorded for diagnostics not selection",
                "per_trajectory_checkpoint_selection": "choose epoch minimizing (selection_score, epoch) tuple by exact float ordering; tie -> smaller epoch",
                "global_primary_configuration_selection": "choose among 36 trajectory-selected checkpoints minimizing (selection_score, candidate_order); tie -> smaller candidate_order (ascending D,H,wd,seed); no use of source_assess/development_assess or synergy sign/value",
                "selection_freeze": "selection manifest with all checkpoint diagnostics, selected epoch per trajectory, primary trajectory and state file hashes written and public receipt committed/locked before any assessment feature read; evaluation script requires this receipt hash",
                "failure_handling": "each of 36 trajectories attempted once; crash/nonfinite/state/identity failure recorded with reason and log; failed trajectory excluded from selection but counted in resources; no automatic retry/replacement beyond 36 max (if a code-level failure occurs, preserve failure and stop/amend explicitly before further fits); if <1 valid trajectory stop; primary selected only among valid completed trajectories",
            },
            "no_information_discriminator_baselines": {
                "NOINFO_UNIFORM_CONSTANT": "feature-independent zero logits; CE=ln(7) exactly; official MI-proxy mean=0 exactly; evaluated/checked on identical role loader rows/labels/class priors",
                "NOINFO_PRIOR_CONSTANT": "feature-independent constant logits log(p_train_class) using source_train empirical class prior; CE_role = mean(-log p_train(y_role)); official MI-proxy mean = mean(log7 + log p_train(y_role)); computed from identical role loader labels/order/class counts used for candidate CE; report CE difference model-baseline and baseline-relative CE",
                "sampling_and_prior_verification": "for every role: verify loader concatenated a,b,y bitwise equals feature arrays, record row counts/class counts/priors; verify baseline CE formula from loader labels matches independent class-count formula within 1e-5; model and baseline use identical rows/order/no resampling; source_train prior fixed for all roles",
            },
            "information_identities_and_validity_thresholds": {
                "finite": "all CE, component estimates, pointwise arrays, losses finite",
                "identity_sum_error_max_nats": common.IDENTITY_TOL,
                "independent_recompute_max_abs_diff_nats": common.RECOMPUTE_TOL,
                "bits_conversion_tolerance": 1e-12,
                "state_unchanged_across_all_evals": "exact state hash pre/post evaluation equality required",
                "negative_components": "preserved unclipped and reported with counts/signs; not forced to zero; no positive synergy claim from near-zero/negative values",
                "heldout_joint_ce_ceiling_nats": common.HELDOUT_CE_CEILING,
                "heldout_joint_ce_margin_over_uniform_nats": common.HELDOUT_CE_MARGIN,
                "source_select_minus_source_train_joint_ce_gap_max_nats": common.SELECT_TRAIN_GAP_MAX,
                "per_trajectory_qualified": "numerical_valid (finite/identity/recompute/state unchanged) AND joint CE <= ln(7)+0.10 nats on source_select, source_assess, AND development_assess AND (source_select_joint_CE - source_train_joint_CE) <= 0.50 nats",
                "overall_qualification_classification_frozen": {
                    "QUALIFIED": "L1 all hard gates pass AND L3 independent replay verified AND global primary source_select-selected trajectory passes per-trajectory qualified criteria on both assessment roles",
                    "PARTIALLY_QUALIFIED": "L1 all hard gates pass AND L3 replay verified AND primary trajectory fails per-trajectory qualified criteria but at least one of the 36 selected trajectory checkpoints passes per-trajectory qualified criteria",
                    "NOT_QUALIFIED": "L1 hard gate fails OR L3 replay fails OR no selected trajectory checkpoint passes per-trajectory qualified criteria",
                },
            },
            "assessment_evaluation_after_selection_freeze": {
                "exploratory_only": True,
                "all_36_trajectory_selected_checkpoints_evaluated": "all four roles (train/select/assess/development) CE/accuracy, R/U1/U2/S nats/bits, identities, negative counts, generalization gaps, baseline-relative CE, state immutability, pointwise arrays saved privately for replay",
                "e1c_comparator": "epoch-30 endpoint states for D=512,H=64,wd=0.0,seeds 0,1,2 evaluated on all four roles; all-role discriminator CE compared to preserved E1C public receipt values (tolerance 1e-4 nats; discriminator states unaffected by pre-entropy eval call order); LSMI decomposition estimates reported descriptively versus preserved E1C results including known differences from source_train-only pre-entropy CE call-order RNG adaptation (2 source roles vs E1C 4 roles); no exact LSMI estimate equality requirement and no reselection",
                "sensitivity_aggregation": "aggregate over seeds 0..2 for each (D,H,wd) cell and marginals for D, H, weight_decay; report primary selected trajectory separately; comparison with preserved E1C results (source_train/source_select/source_assess/development) and negative components",
                "no_selection_using_I_EMAP_or_synergy": True,
                "no_generalization_beyond_tested_settings": True,
            },
        },
        "l3_verification_protocol": {
            "status": "FROZEN",
            "independent_replay_zero_production_imports": "standalone replay imports only stdlib + numpy/torch; AST guard rejects any acmmm/a1e1c/a2l production import or dynamic import; independent mlp/MargKernel definitions and forward/loss/RUS/preprocessing/PCA/no-info baseline/selection logic",
            "replay_scope": [
                "provenance/authorization/freeze/prior blocker/historical hashes/source hashes",
                "preprocessing replay from A1E1A raw features: source_train-only standardization/PCA, byte/tolerance comparisons, role-isolation checks (no assessment keys/reads before selection freeze)",
                "L1 units/RUS/objective fidelity/sampling/state immutability/30 controls parity/adapted path/compression exact population diagnostic",
                "L2 checkpoint selection replay from saved discriminator checkpoint states/source_select CE metrics; selected epochs/primary match frozen selection manifest",
                "saved-state forward replay for selected trajectories (independent modules) vs saved official outputs/pointwise arrays/CE/component identities within 1e-4/1e-5 tolerances",
                "validity gates/thresholds/negative components/classification recomputation; E1C comparator parity; failed fits/resource accounting/provenance",
                "fail-closed tamper checks >=10 categories",
            ],
            "tests": "additive A2-L qualification tests + complete Paper A suite + legacy acmmm/tests + legacy TIL tests; all must pass at closeout",
            "classification_boundary": "final QUALIFIED/PARTIALLY_QUALIFIED/NOT_QUALIFIED determined only by frozen criteria above; no post-hoc threshold/threshold relaxation or selection changes; no generalization beyond tested grid/settings",
            "stop_after": "A2-L only; no P4 confirmation, P5 acquisition, additional benchmarks, or TIL-2",
        },
        "resource_caps": {
            "cpu_core_hours": common.CPU_CAP_HOURS,
            "gpu_a6000_hours": common.GPU_CAP_HOURS,
            "max_concurrent_a6000_gpus": common.MAX_CONCURRENT_GPUS,
            "additional_storage_bytes": common.STORAGE_CAP_BYTES,
            "preferred_compute": "CPU if measured throughput sufficient (planned 8 single-thread CPU worker processes for 36 fits; no GPU planned)",
            "zero_downloads": True,
            "zero_packages": True,
            "zero_backbone_training": True,
            "zero_confirmation_access": True,
            "count_all_attempts_including_failed": True,
        },
        "verification_requirements": [
            "L1 all hard gates pass before L2; stop on material verification failure",
            "selection frozen without source_assess/development_assess access",
            "all 36 fits attempted once and reported incl failures/resources",
            "assessment roles evaluated only after selection freeze as exploratory qualification",
            "independent zero-production-import replay of preprocessing/selection/saved-state forwards/estimator outputs/validity/provenance",
            "complete Paper A and legacy regression tests pass",
            "resource caps enforced; all attempts counted; storage <=2 GiB; CPU <=12 core-hours; GPU <=2 h (planned 0)",
            "Gate I NOT_MET and Gate D false preserved; prior artifacts preserved unchanged",
        ],
        "code_hashes_at_freeze": code_hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--lsmi-root", type=Path, default=common.LSMI_REF_DEFAULT)
    parser.add_argument("--public-auth-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2L_L0_OFFICIAL_CODE_USE_AUTHORIZATION_RECEIPT.json")
    parser.add_argument("--public-freeze-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        # Worktree/static checks.
        head = _git(WORKTREE, ["rev-parse", "HEAD"])
        if head != common.EXPECTED_BASE_HEAD:
            raise ValueError(f"Worktree HEAD {head} != expected {common.EXPECTED_BASE_HEAD}")
        branch = _git(WORKTREE, ["branch", "--show-current"])
        if branch != "codex/acmmm-audit":
            raise ValueError(f"Unexpected branch {branch}")
        if _git(WORKTREE, ["diff", "--name-only"]):
            raise ValueError("Tracked worktree modifications present at A2-L resumed freeze")
        # Preserve prior L0-block evidence/receipts.
        prior_blocker = PUBLIC_RECEIPT_DIR / "A2L_L0_PREFLIGHT_BLOCKED_RECEIPT.json"
        prior_closeout = PUBLIC_RECEIPT_DIR / "A2L_L0_FINAL_CLOSEOUT_RECEIPT.json"
        if common.sha256_file(prior_blocker) != common.EXPECTED_PRIOR_BLOCKER_RECEIPT_SHA:
            raise ValueError("Prior A2-L blocker receipt hash changed")
        if common.sha256_file(prior_closeout) != common.EXPECTED_PRIOR_BLOCKER_CLOSEOUT_SHA:
            raise ValueError("Prior A2-L blocker closeout receipt hash changed")
        # Historical final receipts preserved.
        for name, exp in (
            ("A1E1C_FINAL_VERIFICATION_RECEIPT.json", common.EXPECTED_A1E1C_FINAL_SHA),
            ("A1Q_FINAL_VERIFICATION_RECEIPT.json", common.EXPECTED_A1Q_FINAL_SHA),
            ("A2P_FINAL_VERIFICATION_RECEIPT.json", common.EXPECTED_A2P_FINAL_SHA),
            ("A1E0_LSMI_QUALIFICATION_RECEIPT.json", common.EXPECTED_E0_LSMI_PUBLIC_SHA),
            ("A1E1C_LSMI_INFORMATION_RECEIPT.json", common.EXPECTED_A1E1C_LSMI_PUBLIC_SHA),
            ("A1E1A_FEATURE_QUALIFICATION_RECEIPT.json", common.EXPECTED_E1A_FEATURE_RECEIPT_SHA),
        ):
            if common.sha256_file(PUBLIC_RECEIPT_DIR / name) != exp:
                raise ValueError(f"Preserved public receipt hash mismatch: {name}")
        e1c_final = json.loads((PUBLIC_RECEIPT_DIR / "A1E1C_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
        if e1c_final["verification_summary"]["gate_i_outcome_preserved"] != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET" or e1c_final["verification_summary"]["gate_d_scientifically_established"] is not False:
            raise ValueError("Historical Gate I/Gate D flags changed")
        # Official source static verification + no public license claim.
        lsmi_root = Path(args.lsmi_root)
        official_commit = _git(lsmi_root, ["rev-parse", "HEAD"])
        if official_commit != common.EXPECTED_OFFICIAL_LSMI_COMMIT:
            raise ValueError("Official LSMI pinned commit mismatch")
        for rel, exp in common.EXPECTED_LSMI_SOURCE_HASHES.items():
            if common.sha256_file(lsmi_root / rel) != exp:
                raise ValueError(f"Official LSMI source hash mismatch: {rel}")
        tracked_tree = sorted(_git(lsmi_root, ["ls-tree", "-r", "--name-only", official_commit]).splitlines())
        license_like = [p for p in tracked_tree if any(Path(p).name.lower().startswith(x) for x in ("license", "licence", "copying", "notice", "copyright"))]
        if license_like:
            raise ValueError(f"Unexpected license-like file in official tree: {license_like}")
        # Public A1E1A feature expected hashes read from public receipt only.
        feat_receipt = json.loads((PUBLIC_RECEIPT_DIR / "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
        if feat_receipt.get("status") != "FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED":
            raise ValueError("Unexpected A1E1A feature receipt status")
        feature_hashes = {}
        for modality in ("video", "audio"):
            for role in common.ROLES:
                info = feat_receipt["results"][modality]["roles"][role]
                if int(info["n_rows"]) != common.ROLE_COUNTS[role] or info["feature_shape"] != [common.ROLE_COUNTS[role], 512]:
                    raise ValueError(f"A1E1A feature metadata mismatch {modality}/{role}")
                if info.get("all_finite") is not True or info.get("repeat_bitwise_equal") is not True:
                    raise ValueError(f"A1E1A feature verification flags failed {modality}/{role}")
                feature_hashes[f"{modality}/{role}"] = info["feature_array_sha256"]
        e1c_std_path = common.E1C_ROOT_DEFAULT / "lsmi_v1/standardized_features_private_v1.npz"
        if common.sha256_file(e1c_std_path) != common.EXPECTED_E1C_STANDARDIZED_NPZ_SHA:
            raise ValueError("Preserved E1C standardized feature npz hash mismatch")

        # Fresh private scope preflight v2 (v1 from blocked phase preserved).
        scope_dir = stage / "receipts"
        scope_dir.mkdir(parents=True, exist_ok=True)
        n_scope = 1
        while (scope_dir / f"a2l_scope_preflight_v{n_scope}.json").exists():
            n_scope += 1
        scope_path = scope_dir / f"a2l_scope_preflight_v{n_scope}.json"
        scope = {
            "schema_version": "paper_a_a2l_scope_preflight_v2_resumed_authorized",
            "stage": "A2-L LSMI Generalization Qualification — resumed L0-L3",
            "authorization": "Researcher A2-L prompt dated 2026-12-20 resumed after explicit researcher confirmation that author permission has been obtained for academic research use of the official third-party LSMI source code itself at pinned commit 13e4db2e033a3721d5ea7c0e31c540b3445a5532; prior L0 license-block receipts preserved historically.",
            "date": "2026-12-20",
            "base_head": head,
            "branch": branch,
            "worktree": str(WORKTREE),
            "tracked_worktree_clean_at_preflight": True,
            "budgets": {
                "cpu_core_hours": common.CPU_CAP_HOURS,
                "gpu_a6000_hours": common.GPU_CAP_HOURS,
                "max_concurrent_a6000_gpus": common.MAX_CONCURRENT_GPUS,
                "additional_storage_bytes": common.STORAGE_CAP_BYTES,
                "planned_cpu_workers": common.PLANNED_CPU_WORKERS,
                "planned_gpu_hours": 0.0,
            },
            "prohibitions": [
                "zero downloads/new packages/backbone training",
                "zero confirmation access",
                "stop after A2-L; no P4 confirmation, P5 acquisition/additional benchmarks, or TIL-2",
                "preserve historical Gate I NOT_MET / Gate D false and all prior artifacts",
                "no assessment access during training/selection; exploratory assessment scoring only after selection freeze",
                "no selection using predictive I/EMAP/desired LSMI synergy values/agreement",
            ],
            "persistent_output_namespace": str(stage),
            "free_bytes_at_scope_creation": int(os.statvfs(str(stage.parent)).f_bavail * os.statvfs(str(stage.parent)).f_frsize),
            "created_at_epoch": float(time.time()),
        }
        scope_path.write_text(json.dumps(common.json_safe(scope), indent=2), encoding="utf-8")
        scope_sha = common.sha256_file(scope_path)

        # Create public-safe authorization receipt (no private correspondence copied).
        if args.public_auth_receipt.exists():
            raise FileExistsError(f"Refusing to overwrite existing authorization receipt: {args.public_auth_receipt}")
        auth_priv_path = stage / "authorization_v1/a2l_authorization_private_v1.json"
        if auth_priv_path.exists():
            raise FileExistsError("Refusing to overwrite existing private authorization receipt")
        authorization = {
            "schema_version": "paper_a_a2l_official_code_use_authorization_receipt_v1",
            "status": "A2L_OFFICIAL_CODE_USE_AUTHORIZATION_RECORDED_LICENSE_GATE_RESOLVED_UNDER_RESEARCHER_CONFIRMED_AUTHOR_PERMISSION",
            "date": "2026-12-20",
            "repository_url": common.EXPECTED_OFFICIAL_LSMI_URL,
            "pinned_commit": official_commit,
            "source_hashes_verified": dict(common.EXPECTED_LSMI_SOURCE_HASHES),
            "researcher_confirmed_authorization_public_safe_scope": {
                "confirmer": "researcher/repository owner in A2-L session",
                "statement": "Researcher explicitly confirmed that author permission has been obtained to use the official LSMI implementation for academic research; this authorization concerns the third-party source code itself, not merely dataset or feature access; researcher confirmed official repository URL and pinned commit and directed resumption of A2-L from L0.",
                "scope": "academic research use of the pinned official GeWu-Lab/LSMI_Estimator source code at commit 13e4db2e033a3721d5ea7c0e31c540b3445a5532 for A2-L synthetic qualification and bounded real-data qualification",
            },
            "documented_basis": "Researcher-confirmed author permission for academic research use of the official third-party source code; private correspondence/evidence is retained by the researcher outside the public repository and is not copied into Git. No permission terms beyond this public-safe scope statement are invented.",
            "public_software_license_claimed": False,
            "official_repository_license_file_present": False,
            "official_tracked_license_like_paths": license_like,
            "public_repository_unlicensed_note": "Repository itself has no public software license file or license text; this record does not claim any public license and relies only on the researcher-confirmed author permission for academic research use.",
            "private_correspondence_committed": False,
            "private_correspondence_location": "retained outside public Git by researcher (not accessed or copied by this audit)",
            "prior_license_block_receipts_preserved": {
                "A2L_L0_PREFLIGHT_BLOCKED_RECEIPT.json": common.EXPECTED_PRIOR_BLOCKER_RECEIPT_SHA,
                "A2L_L0_FINAL_CLOSEOUT_RECEIPT.json": common.EXPECTED_PRIOR_BLOCKER_CLOSEOUT_SHA,
            },
            "scope_preflight_receipt_sha256": scope_sha,
            "license_gate_passed_under_researcher_confirmed_authorization": True,
            "no_new_execution_before_this_authorization_receipt": True,
            "checks": {
                "prior_block_receipt_preserved": True,
                "official_commit_source_hashes_verified": True,
                "no_public_license_claimed": True,
                "private_correspondence_not_committed": True,
                "scope_explicitly_covers_third_party_source_code": True,
                "researcher_confirmation_recorded": True,
            },
        }
        common.write_json(auth_priv_path, authorization)
        public_auth = dict(authorization)
        public_auth["private_results_sha256"] = common.sha256_file(auth_priv_path)
        public_auth["private_artifact_namespace"] = "acmmm-data/paper_a-a2l/authorization_v1"
        args.public_auth_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_auth_receipt.write_text(json.dumps(common.json_safe(public_auth), indent=2), encoding="utf-8")
        auth_sha = common.sha256_file(args.public_auth_receipt)

        # Code hashes at freeze.
        code_hashes = {}
        missing = []
        for rel in common.FROZEN_CODE_FILES:
            p = WORKTREE / rel
            if not p.is_file():
                missing.append(rel)
            else:
                code_hashes[rel] = common.sha256_file(p)
        if missing:
            raise FileNotFoundError(f"Frozen A2-L code files missing before freeze: {missing}")
        contract = _build_contract(
            scope_sha=scope_sha,
            authorization_sha=auth_sha,
            code_hashes=code_hashes,
            feature_hashes=feature_hashes,
            official_commit=official_commit,
            prior_blocker_sha=common.EXPECTED_PRIOR_BLOCKER_RECEIPT_SHA,
            prior_closeout_sha=common.EXPECTED_PRIOR_BLOCKER_CLOSEOUT_SHA,
        )
        contract_sha = common.canonical_sha(contract)
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a2l_pre_score_freeze_private_v1",
            "status": "A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "scope_preflight_receipt_sha256": scope_sha,
            "authorization_receipt_sha256": auth_sha,
            "frozen_contract_sha256": contract_sha,
            "frozen_contract": contract,
            "verified_inputs": {
                "official_commit": official_commit,
                "official_source_hashes": dict(common.EXPECTED_LSMI_SOURCE_HASHES),
                "feature_hashes": feature_hashes,
                "e1c_standardized_npz_sha256": common.EXPECTED_E1C_STANDARDIZED_NPZ_SHA,
                "prior_blocker_receipt_sha256": common.EXPECTED_PRIOR_BLOCKER_RECEIPT_SHA,
                "prior_blocker_closeout_sha256": common.EXPECTED_PRIOR_BLOCKER_CLOSEOUT_SHA,
                "historical_final_receipt_hashes": {
                    "A1E1C_FINAL_VERIFICATION_RECEIPT.json": common.EXPECTED_A1E1C_FINAL_SHA,
                    "A1Q_FINAL_VERIFICATION_RECEIPT.json": common.EXPECTED_A1Q_FINAL_SHA,
                    "A2P_FINAL_VERIFICATION_RECEIPT.json": common.EXPECTED_A2P_FINAL_SHA,
                },
            },
            "all_pre_score_checks_passed": True,
            "no_l1_l2_l3_scoring_before_freeze": True,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        freeze_priv_path = stage / "freeze_v1/a2l_pre_score_freeze_private_v1.json"
        if freeze_priv_path.exists():
            raise FileExistsError("Refusing to overwrite existing A2-L private freeze")
        common.write_json(freeze_priv_path, private)
        public = {
            "schema_version": "paper_a_a2l_pre_score_freeze_receipt_v1",
            "status": "A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "scope_preflight_receipt_sha256": scope_sha,
            "authorization_receipt_sha256": auth_sha,
            "frozen_contract_sha256": contract_sha,
            "frozen_contract": contract,
            "verified_inputs_summary": private["verified_inputs"],
            "all_pre_score_checks_passed": True,
            "no_l1_l2_l3_scoring_before_freeze": True,
            "private_results_sha256": common.sha256_file(freeze_priv_path),
            "private_artifact_namespace": "acmmm-data/paper_a-a2l/freeze_v1",
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        if args.public_freeze_receipt.exists():
            raise FileExistsError(f"Refusing to overwrite existing A2-L public freeze receipt")
        args.public_freeze_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log = common.write_versioned_log(log_root, "a2l_authorization_and_freeze_formal_run", json.dumps({
            "status": public["status"],
            "authorization_receipt_sha256": auth_sha,
            "scope_preflight_sha256": scope_sha,
            "frozen_contract_sha256": contract_sha,
            "freeze_public_sha256": common.sha256_file(args.public_freeze_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
        }, indent=2))
        print(json.dumps({
            "status": public["status"],
            "authorization_receipt_sha256": auth_sha,
            "scope_preflight_sha256": scope_sha,
            "frozen_contract_sha256": contract_sha,
            "freeze_public_sha256": common.sha256_file(args.public_freeze_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "log": str(log),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "a2l_authorization_and_freeze_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
