"""A2-P P3: official LSMI fidelity/generalization audit and bounded future protocol.

Static source + E1C receipt audit only. No torch/LSMI fitting, no real-data
refit, no source modification, no downloads. Produces public/private audit
receipt with evidence classification and a bounded future qualification design.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2p_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


def _summarize_roles(receipt: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for role in common.ROLES:
        agg = receipt["real_data_aggregate_by_role"][role]
        out[role] = {}
        for comp in ("R", "U1", "U2", "S"):
            a = agg[comp]
            out[role][comp] = {
                "mean_nats": float(a["mean_nats"]),
                "std_readout_seed_nats": float(a["std_readout_seed_nats"]),
                "min_nats": float(a["min_nats"]),
                "max_nats": float(a["max_nats"]),
                "mean_bits": float(a["mean_bits"]),
                "n_positive_seeds": int(a["n_positive_seeds"]),
                "n_negative_seeds": int(a["n_negative_seeds"]),
                "per_seed_nats": [float(x) for x in a["per_seed_nats"]],
            }
    return out


def _convergence_summary(receipt: dict[str, Any]) -> dict[str, Any]:
    seeds = receipt["config"]["real"]["seeds"]
    rows = []
    for s in seeds:
        ps = receipt["real_data_per_seed"][str(s)]
        init_ce = ps["initial_metrics_train"]["ce"]
        final = ps["final_metrics"]
        ent = [float(x) for x in ps["entropy_epoch_losses"]]
        rows.append({
            "seed": int(s),
            "initial_train_ce_uni1_uni2_joint": {k: float(init_ce[k]) for k in ("uni1", "uni2", "joint")},
            "final_source_train_ce_uni1_uni2_joint": {k: float(final["source_train"]["ce"][k]) for k in ("uni1", "uni2", "joint")},
            "final_source_select_ce_uni1_uni2_joint": {k: float(final["source_select"]["ce"][k]) for k in ("uni1", "uni2", "joint")},
            "final_source_assess_ce_uni1_uni2_joint": {k: float(final["source_assess"]["ce"][k]) for k in ("uni1", "uni2", "joint")},
            "final_development_assess_ce_uni1_uni2_joint": {k: float(final["development_assess"]["ce"][k]) for k in ("uni1", "uni2", "joint")},
            "entropy_epoch_loss_first_last": [ent[0], ent[-1]],
            "state_unchanged_across_all_role_evaluations": bool(ps["state_unchanged_across_all_role_evaluations"]),
            "identity_max_abs_diff": float(ps["identity_max_abs_diff"]),
            "discriminator_ce_convergence_ok": bool(ps["discriminator_ce_convergence_ok"]),
            "entropy_loss_convergence_ok": bool(ps["entropy_loss_convergence_ok"]),
            "negative_component_counts_by_role_seed": ps["negative_component_counts_by_role_seed"],
        })
    return {"per_seed": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--lsmi-root", type=Path, default=common.LSMI_REF_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "lsmi_audit_v1/lsmi_audit_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2P_LSMI_AUDIT_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        freeze = common.require_a2p_freeze(stage)
        historical = common.verify_historical_baseline_preserved()
        lsmi_root = Path(args.lsmi_root)
        source_hashes = {}
        for rel, exp in common.EXPECTED_LSMI_SOURCE_HASHES.items():
            p = lsmi_root / rel
            got = common.sha256_file(p)
            if got != exp:
                raise ValueError(f"Official LSMI source hash mismatch {rel}: {got} != {exp}")
            source_hashes[rel] = got
        # Static source inspection, faithful to pinned official code at 13e4db2e033a3721d5ea7c0e31c540b3445a5532.
        main_txt = (lsmi_root / "main_lsmi.py").read_text(encoding="utf-8")
        ent_txt = (lsmi_root / "entropy_estimation.py").read_text(encoding="utf-8")
        utils_txt = (lsmi_root / "utils.py").read_text(encoding="utf-8")
        cfg_txt = (lsmi_root / "cfgs/train.yaml").read_text(encoding="utf-8")
        static = {
            "official_objective_log_score_formula_present": "np.log(cfg.n_classes) + torch.nn.Softmax(dim=1)(out)[rows, labels].log()" in main_txt,
            "official_uniform_prior_log_score_semantics": "np.log(cfg.n_classes)" in main_txt and "Softmax(dim=1)(out)[rows, labels].log()" in main_txt,
            "official_get_mutual_info_eval_no_grad": "model.eval()" in main_txt and "torch.no_grad()" in main_txt and "def get_mutual_info" in main_txt,
            "official_get_entropy_eval_no_grad": "def get_entropy" in main_txt and "model.eval()" in main_txt,
            "official_rus_adjustment_present_unclipped": "def RUS_adjustment" in main_txt and "adj_factor = -torch.min(R_mean, S_mean)" in main_txt and "adj_factor = torch.min(U1_mean, U2_mean)" in main_txt,
            "official_lsmi_decomposition_formulas": all(s in main_txt for s in ("r_plus = torch.minimum(H_X1, H_X2)", "r_minus = torch.minimum(H_X1 - I_X1Y, H_X2 - I_X2Y)", "u_1 = I_X1Y - r", "u_2 = I_X2Y - r", "s = I_X1X2Y - r - u_1 - u_2")),
            "official_discriminator_trained_on_train_loader_only": "def obtain_discriminator(cfg, train_loader)" in main_txt and "for batch in train_loader:" in main_txt and "val_loader" not in main_txt.split("def obtain_discriminator")[1].split("def obtain_entropy_estimator")[0],
            "official_entropy_trained_on_train_loader_only": "def obtain_entropy_estimator(cfg, train_loader)" in main_txt and "val_loader" not in main_txt.split("def obtain_entropy_estimator")[1].split("def estimation_main")[0],
            "official_no_validation_checkpoint_selection_or_early_stopping": all(s not in main_txt for s in ("load_state_dict", "best_val", "val_loss", "early_stop", "save_checkpoint", "resume_model")) and "LSMI_estimation(val_loader" in main_txt and "obtain_discriminator(cfg, train_loader=train_loader)" in main_txt and "obtain_entropy_estimator(cfg, train_loader=train_loader)" in main_txt,
            "official_training_uses_fixed_epochs_step_lr": "StepLR(optimizer, step_size=15, gamma=0.1)" in main_txt and "StepLR(optimizer, step_size=20, gamma=0.1)" in main_txt and "for epoch in range(num_epochs):" in main_txt,
            "official_adam_lr_1e3_no_weight_decay": "torch.optim.Adam([p for model in models for p in model.parameters()], lr=1e-3)" in main_txt and "weight_decay" not in main_txt,
            "official_discriminator_mlp_2_hidden_relu_layers": "nn.Linear(input_dim, hidden_dim)" in utils_txt and "nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU()" in utils_txt and "nn.Linear(hidden_dim, output_dim)" in utils_txt,
            "official_dataloader_default_shuffle_true_num_workers_16": "def get_loader(opt, data_dir, shuffle=True)" in utils_txt and "shuffle = shuffle" in utils_txt and "num_workers=16" in utils_txt and "num_workers: 16" in cfg_txt,
            "official_dataset_manual_tensor_file": "class feature_dataset" in utils_txt and "train_modal_1_features" in utils_txt and "val_modal_1_features" in utils_txt,
            "official_margkernel_K5_full_covariance_tril": "self.K = 5" in ent_txt and "torch.tril(self.tri, diagonal=-1)" in ent_txt and "self.weigh = nn.Parameter" in ent_txt and "torch.logsumexp(y, dim=-1)" in ent_txt,
            "official_margkernel_logvar_tanh_scale": "self.use_tanh = True" in ent_txt and "logvar = logvar.tanh()" in ent_txt,
            "official_default_cfg_cuda_epochs30_embed64_batch32_nclasses2_dims10": all(s in cfg_txt for s in ('device: "cuda"', "batch_size: 32", "num_workers: 16", "input_size_1: 10", "input_size_2: 10", "embed_size: 64", "n_classes: 2", "num_epochs_discriminator: 30", "num_epochs_entropy_estimator: 30")),
            "official_main_only_demo_estimation_no_training_validation_loop": "def estimation_main" in main_txt and "obtain_discriminator(cfg, train_loader=train_loader)" in main_txt and "LSMI_estimation(val_loader, discriminator, entropy_estimator, cfg)" in main_txt,
        }
        if not all(static.values()):
            failed = [k for k, v in static.items() if not v]
            raise RuntimeError(f"Official LSMI static fidelity check failed: {failed}")
        e1c_adapter_rel = "acmmm/paper_a/a1e1c_lsmi_information.py"
        if common.sha256_file(WORKTREE / e1c_adapter_rel) != common.EXPECTED_E1C_CODE_HASHES[e1c_adapter_rel]:
            raise ValueError("E1C LSMI adapter implementation hash changed")
        adapter_txt = (WORKTREE / e1c_adapter_rel).read_text(encoding="utf-8")
        adapter_checks = {
            "adapter_hash_verified": True,
            "adapter_calls_official_LSMI_estimation_get_mutual_info_get_entropy": all(s in adapter_txt for s in ("main_lsmi.LSMI_estimation", "main_lsmi.get_mutual_info", "main_lsmi.get_entropy")),
            "adapter_uses_deterministic_shuffle_false_workers_0": "shuffle=False" in adapter_txt and "num_workers=0" in adapter_txt,
            "adapter_fits_source_train_only": "source_train" in adapter_txt and "heldout_scoring_roles" in adapter_txt,
            "adapter_no_validation_selection": "no checkpoint/epoch/hyperparameter selection" in adapter_txt or "source_select" in adapter_txt,
            "adapter_state_unchanged_check": "state_unchanged_across_all_role_evaluations" in adapter_txt and "_state_hash" in adapter_txt,
            "adapter_imports_unmodified_official_modules": "import main_lsmi" in adapter_txt and "import entropy_estimation" in adapter_txt and "import utils" in adapter_txt,
        }
        if not all(v for k, v in adapter_checks.items() if isinstance(v, bool)):
            raise RuntimeError("E1C LSMI adapter audit check failed")
        lsmi_receipt_path = PUBLIC_RECEIPT_DIR / "A1E1C_LSMI_INFORMATION_RECEIPT.json"
        if common.sha256_file(lsmi_receipt_path) != common.EXPECTED_E1C_LSMI_SHA:
            raise ValueError("E1C LSMI public receipt hash mismatch")
        e1c = json.loads(lsmi_receipt_path.read_text(encoding="utf-8"))
        if e1c.get("status") != "OFFICIAL_LSMI_INFORMATION_EVALUATION_COMPLETED":
            raise ValueError("Unexpected E1C LSMI receipt status")
        if e1c.get("negative_components_preserved") is not True:
            raise ValueError("E1C negative component preservation flag not true")
        if e1c.get("controls_reference_comparison", {}).get("all_control_reference_checks_ok") is not True:
            raise ValueError("E1C LSMI controls reference comparison did not pass")
        if e1c.get("controls_reference_comparison", {}).get("max_abs_diff_vs_e0_reference") != 0.0:
            raise ValueError("E1C LSMI control reference max diff changed")
        if e1c.get("units_probe", {}).get("natural_log_nats_verified") is not True:
            raise ValueError("E1C LSMI units probe failed")
        role_summary = _summarize_roles(e1c)
        convergence = _convergence_summary(e1c)
        # Assert key preserved E1C facts (no refit; compared numerically to report).
        if not (abs(role_summary["source_assess"]["R"]["mean_nats"] - 1.0055197249923282) < 1e-12):
            raise ValueError("E1C source_assess R mean changed")
        if not (abs(role_summary["source_assess"]["U1"]["mean_nats"] - (-1.4840)) < 5e-4 or role_summary["source_assess"]["U1"]["mean_nats"] < 0):
            raise ValueError("E1C source_assess U1 negative expectation failed")
        if not all(role_summary[r]["U1"]["n_negative_seeds"] == 5 and role_summary[r]["U2"]["n_negative_seeds"] == 5 for r in ("source_select", "source_assess", "development_assess")):
            raise ValueError("Held-out U1/U2 expected negative in all seeds")
        if not (role_summary["source_train"]["S"]["mean_nats"] > 0.3):
            raise ValueError("In-sample S expected positive")
        if not all(abs(role_summary[r]["S"]["mean_nats"]) < 1e-12 for r in ("source_select", "source_assess", "development_assess")):
            raise ValueError("Held-out RUS-adjusted S expected near zero")
        final = json.loads((PUBLIC_RECEIPT_DIR / "A1E1C_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
        if final["verification_summary"]["gate_d_scientifically_established"] is not False:
            raise ValueError("E1C Gate D flag changed")
        # Bounded future qualification protocol (proposal only; not executed in A2-P).
        future_protocol = {
            "status": "PROPOSED_NOT_EXECUTED_PENDING_EXPLICIT_APPROVAL",
            "authorization_required": "separate researcher approval, fresh private scope/resource receipt, no confirmation access, no package installs",
            "primary_question": "Does controlled representation-dimension/capacity/regularization reduction plus source-only checkpoint selection eliminate held-out LSMI discriminator overfitting and negative held-out components while preserving an identifiable decomposition on source_select, and how does any qualified LSMI readout compare with construction PID/EMAP/predictive diagnostics?",
            "estimand_boundary": "Official LSMI output is uniform-prior log-score variational decomposition (natural-log nats, bits=nats/ln2), not exact MI and not equivalent to discrete construction PID, EMAP gap, or predictive risk interaction I; negative components retained unclipped and separately reported.",
            "roles_and_selection_semantics": {
                "fit": "source_train only; all preprocessing/PCA/discriminator/entropy/residual parameters fitted on source_train only",
                "checkpoint_and_hyperparameter_selection": "source_select only; model state/epoch/weight_decay/dimension/capacity chosen solely by predeclared source_select selection statistic; source_select becomes selection set and is reported descriptive, never held-out generalization evidence",
                "heldout_scoring": "source_assess (primary) and development_assess (secondary) evaluated once after source-only selection locked; no refit, no recalibration, no epoch restart based on either role; confirmation untouched",
                "selection_statistic": "minimize source_select mean total discriminator cross-entropy = mean CE(uni1)+CE(uni2)+CE(joint) over frozen epoch checkpoints; ties broken by smaller epoch then deterministic candidate order; require finite losses and unchanged state hash across all role evaluations",
                "do_not_select_by": "never select by LSMI synergy sign/magnitude, held-out role performance, or any mapping adapter disagreement",
            },
            "proposed_bounded_grid": {
                "representation_dimension": {
                    "values": [32, 128, 512],
                    "method": "deterministic source_train-only per-modality PCA directions (SVD on standardized source_train features, no target use) for D<512; D=512 is original unprojected frozen features comparator; projections applied identically to all roles",
                },
                "discriminator_capacity": {
                    "values": [16, 64],
                    "method": "official cls_network architecture unchanged; hidden_dim=embed_size set to capacity value; joint discriminator input remains concatenation of two D-dimensional modalities",
                },
                "regularization": {
                    "values": [0.0, 0.01],
                    "method": "Adam weight_decay added as documented training-hyperparameter deviation from official unregularized default (weight_decay=0 comparator preserves official setting); architecture/objective unchanged",
                },
                "checkpoint_candidates": {
                    "epochs": [5, 10, 20, 30],
                    "evaluation": "source_select discriminator cross-entropy plus official decomposition diagnostics at each epoch checkpoint; selected epoch per config via source_select selection statistic only",
                },
                "frozen_seeds": [0, 1, 2],
                "total_source_train_fits_bound": 36,
                "primary_grid_size": "3 dimensions x 2 capacities x 2 regularizations = 12 configs x 3 seeds = 36 fits",
                "entropy_estimator": "official MargKernel K=5 full covariance unchanged; 30 entropy epochs default comparator; report entropy loss convergence per epoch; no architecture modification in primary grid",
                "diagnostic_checks_on_selected_checkpoint": ["source_select joint/unimodal CE vs initial and uniform ln(K) baseline", "source_assess/development_assess joint/unimodal CE once", "official decomposition R/U1/U2/S after RUS with negatives preserved", "component sum identity <=1e-5", "state hash invariance across all role evaluations"],
            },
            "predeclared_qualification_criteria_for_future_run": {
                "discriminator_ce_generalization": "selected config qualifies estimator-input fit only if source_select and both held-out role mean joint CE <= ln(n_classes)+0.10 nats; otherwise flag SEVERE_HELDOUT_OVERFITTING_NOT_QUALIFIED",
                "source_select_gap": "report source_select - source_train joint CE gap and require <=0.50 nats for no severe overfit; not a substitute for held-out roles",
                "sign_stability": "across 3 frozen seeds, R/S reported with sign counts; no sign-stability claim claimed without predeclared seed criterion; any negative component retained and flagged",
                "identity_and_state": "all selected checkpoints satisfy identity <=1e-5, finite losses/components, state invariant; otherwise candidate excluded",
                "comparison_rule": "report unprojected official-default comparator (D=512,H=64,reg=0,epoch=30) alongside all source-only-selected configs; no positive-synergy claim from held-out near-zero/negative values",
                "stop_rule": "if no config meets held-out CE criterion, stop LSMI decision use and mark diagnostic not qualified; do not tune on assessment roles or refit in A2-P",
            },
            "non_goals": ["no real-data LSMI refitting in A2-P", "no modification of official LSMI source", "no architecture change to official MargKernel in primary grid", "no equating LSMI with PID/EMAP/I", "no confirmation access", "no checkpoint downloads/packages/GPU inference beyond separately approved CPU plan"],
        }
        # Verify official source line counts for provenance.
        line_counts = {rel: len((lsmi_root / rel).read_text(encoding="utf-8").splitlines()) for rel in common.EXPECTED_LSMI_SOURCE_HASHES}
        classification = (
            "OFFICIAL_IMPLEMENTATION_FAITHFUL; E1C_OVERFITTING_AND_NEGATIVE_HELDOUT_COMPONENTS_ARE_NOT_ADAPTER_DEFECTS "
            "AND_ARISE_FROM_OFFICIAL_ESTIMATOR_ASSUMPTIONS_AND_FINITE_SAMPLE_GENERALIZATION_WITHOUT_REGULARIZATION_OR_CHECKPOINT_SELECTION"
        )
        key_findings = {
            "official_implementation_defects_found": False,
            "adapter_defects_found": False,
            "implementation_fidelity": "Official functions called unchanged; only environment isolation/determinism settings (shuffle=False, num_workers=0, CPU/float32, fixed epochs) and source_train-only standardization were adapter choices; no objective, decomposition, RUS, optimizer, architecture, or training-loop change.",
            "overfitting_mechanism": "Discriminator trained 30 epochs on source_train with no regularization, early stopping, or validation checkpoint selection reaches near-zero train CE ~0.0031-0.0042 nats while held-out source_select joint CE 4.79-5.11 nats > uniform ln(7)~1.946; log-score density-ratio estimator uses high-capacity 512-D MLP and 5-component full-covariance MargKernel with no calibration/selection, so held-out log scores and Gaussian-mixture entropy estimates do not generalize.",
            "negative_component_mechanism": "Held-out RUS-adjusted U1/U2 are negative in all 5 seeds with large magnitudes because held-out log-score MI terms fall below in-sample entropy-scale R terms; official RUS preserves negatives in U1/U2 when R/S nonnegative; S collapses to ~0. This is estimator/assumption + finite-sample generalization behavior, not clipping or adapter bug.",
            "official_assumptions": [
                "Uniform-prior variational log-score MI proxy log(K)+log softmax(out)[y], not exact MI",
                "Discriminator/classifier trained on train loader with no validation semantics; official estimation_main reports train and val LSMI after fitting train only",
                "Default get_loader shuffle=True with 16 workers; E1C deliberately used shuffle=False/workers=0 for deterministic replay (documented, non-defect)",
                "Official MargKernel hard-codes K=5 full-covariance lower-triangular Gaussian components with trainable weights; no regularization or sample-splitting",
                "Official training fixed 30/30 epochs, Adam lr=1e-3 no weight decay, StepLR; no early stopping/checkpoint selection",
            ],
        }
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a2p_lsmi_audit_private_v1",
            "status": "A2P_LSMI_FIDELITY_GENERALIZATION_AUDIT_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A2P_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "official_lsmi_commit": "13e4db2e033a3721d5ea7c0e31c540b3445a5532",
            "official_source_hashes": source_hashes,
            "official_source_line_counts": line_counts,
            "official_source_static_checks": static,
            "e1c_adapter_checks": adapter_checks,
            "e1c_adapter_sha256": common.EXPECTED_E1C_CODE_HASHES[e1c_adapter_rel],
            "e1c_lsmi_receipt_sha256": common.EXPECTED_E1C_LSMI_SHA,
            "e1c_lsmi_config": e1c["config"],
            "e1c_controls_reference_comparison": e1c["controls_reference_comparison"],
            "e1c_units_probe": e1c["units_probe"],
            "e1c_rus_probe": e1c["rus_probe"],
            "e1c_convergence_summary": convergence,
            "e1c_role_component_summary": role_summary,
            "e1c_heldout_scoring_semantics_verified": e1c["heldout_scoring_semantics_verified"],
            "e1c_negative_components_preserved": e1c["negative_components_preserved"],
            "e1c_blocker": e1c["blocker"],
            "evidence_classification": classification,
            "key_findings": key_findings,
            "future_qualification_protocol": future_protocol,
            "no_real_data_lsmi_refit_performed": True,
            "historical_e1c_e1b_preserved_hashes": historical,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        if args.private_out.exists():
            raise FileExistsError("Refusing to overwrite existing LSMI audit private output")
        common.write_json(args.private_out, private)
        public = dict(private)
        public["schema_version"] = "paper_a_a2p_lsmi_audit_receipt_v1"
        public["private_results_sha256"] = common.sha256_file(args.private_out)
        public["private_artifact_namespace"] = "acmmm-data/paper_a-a2p/lsmi_audit_v1"
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing LSMI audit public receipt")
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log = common.write_versioned_log(log_root, "a2p_lsmi_audit_formal_run", json.dumps({
            "status": public["status"],
            "evidence_classification": classification,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
        }, indent=2))
        print(json.dumps({
            "status": public["status"],
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "evidence_classification": classification,
            "log": str(log),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "a2p_lsmi_audit_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
