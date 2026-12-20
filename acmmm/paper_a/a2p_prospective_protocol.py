"""A2-P P4: prospective decision protocol for diagnostic-driven fusion selection.

Produces a frozen protocol proposal receipt only (no confirmation access,
no scoring, no training). Compares selection rules driven by PID, LSMI, EMAP,
and calibrated predictive utility on eligible predeclared fusion candidates,
with explicit selection regret, diagnostic thresholds, resource costs,
positive/negative controls, and independent confirmation requirements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2p_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


def canonical_sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(common.json_safe(obj), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "prospective_protocol_v1/prospective_decision_protocol_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2P_PROSPECTIVE_DECISION_PROTOCOL_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        freeze = common.require_a2p_freeze(stage)
        historical = common.verify_historical_baseline_preserved()
        # Existing evidence/role-exposure checks only; no confirmation data read.
        for name, exp in (
            ("A1Q_METADATA_RECEIPT.json", common.EXPECTED_A1Q_METADATA_PUBLIC_SHA),
            ("A1Q_ORACLE_RECEIPT.json", common.EXPECTED_A1Q_ORACLE_SHA),
            ("A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json", common.EXPECTED_E1B_PRED_SHA),
            ("A1E1C_GATE_D_RECEIPT.json", common.EXPECTED_E1C_GATED_SHA),
            ("A1E1C_FINAL_VERIFICATION_RECEIPT.json", common.EXPECTED_E1C_FINAL_SHA),
        ):
            if common.sha256_file(PUBLIC_RECEIPT_DIR / name) != exp:
                raise ValueError(f"Existing public receipt hash mismatch: {name}")
        a1q = json.loads((PUBLIC_RECEIPT_DIR / "A1Q_METADATA_RECEIPT.json").read_text(encoding="utf-8"))
        e1c_final = json.loads((PUBLIC_RECEIPT_DIR / "A1E1C_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
        gate_d = json.loads((PUBLIC_RECEIPT_DIR / "A1E1C_GATE_D_RECEIPT.json").read_text(encoding="utf-8"))
        if e1c_final["verification_summary"]["gate_d_scientifically_established"] is not False:
            raise ValueError("Historical Gate D flag changed")
        if e1c_final["verification_summary"]["gate_i_outcome_preserved"] != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET":
            raise ValueError("Historical Gate I outcome changed")
        if str(gate_d.get("gate_d_scientifically_established", False)).lower() not in ("false",):
            raise ValueError("Gate D receipt not false")
        crema_folds = a1q["crema_synib_fold_summary"]
        if not all(v["speaker_disjoint_across_roles"] for v in crema_folds.values()):
            raise ValueError("CREMA fold speaker disjointness not established")
        if a1q.get("hm_reference_metadata", {}).get("access_status") != "BLOCKED_ACCESS_ROUTE_METADATA_ONLY":
            raise ValueError("Unexpected historical Hateful Memes access status")
        exposed_crema_assessment_roles = ["source_assess", "development_assess"]
        protocol = {
            "schema_version": "paper_a_a2p_prospective_decision_protocol_v1",
            "status": "PROSPECTIVE_DECISION_PROTOCOL_PROPOSAL_FROZEN_NOT_EXECUTED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "objective": "Predeclare a prospective comparison of fusion-candidate selection rules driven by official PID synergy, official LSMI synergy, EMAP matched-support gap, or calibrated predictive utility, evaluated by confirmation-role selection regret, diagnostic validity, controls and resource cost; diagnostics remain distinct estimands and are never interchanged.",
            "scope_and_confirmands": {
                "no_confirmation_access_in_a2p": True,
                "prospective_confirmation_principle": "All selector scores, candidate eligibility, thresholds, tie-breaks, direction of preference and analysis code must be frozen before confirmation unsealing; confirmation outcomes never feed candidate training, calibration, diagnostic computation or selection.",
                "crema_d_irony": {
                    "authorization_status": "EXPOSED_DEVELOPMENT_ROLES_ONLY; sealed confirmation requires separate explicit unsealing/authorization",
                    "excluded_exposed_roles": exposed_crema_assessment_roles,
                    "exposed_roles_must_never_be_prospective_confirmation": True,
                    "allowed_confirmation_role": "sealed confirmation_assess from official fold-test 14 speakers (disjoint from fold-train/fold-val development roles) only if separately authorized and unsealed under fresh receipt",
                    "role_group_disjointness_requirement": "strict simultaneous speaker/video-donor/audio-source clip disjointness for confirmation vs all development roles; no replacement rows/groups by outcome; all 7 classes present",
                },
                "hateful_memes": {
                    "authorization_status": "BLOCKED_ACCESS_ROUTE_METADATA_ONLY; no payload/checkpoint acquisition authorized",
                    "exposed_development_roles_policy": "any roles inspected during development/qualification must be excluded from prospective confirmation; define new unexposed group-disjoint confirmation role manifest after authorized acquisition before scoring",
                    "allowed_confirmation_roles": ["newly_defined_group_disjoint_confirmation_role_after_authorized_acquisition_and_freeze"],
                    "test_unseen_unlabelled_never_target": True,
                    "image_subdir_primary": "img_clean",
                    "img_ocr_arm": "separate preregistered sensitivity arm only; never primary confirmation",
                    "confounder_grouping_requirement": "all declared families group_id, template_group_id, phrase_group_id, source_group_id, image_sha256 and normalized_text must be role-disjoint across confirmation and development",
                    "if_strict_group_disjoint_confirmation_impossible": "report limitation and block prospective confirmation; do not weaken grouping or reuse exposed roles",
                },
                "unit_of_analysis_and_uncertainty": "group-aware paired analysis over predeclared disjoint speaker/image/template/source groups; seed variability reported separately from group uncertainty; no independent-speaker significance claim",
            },
            "eligible_candidates": {
                "primary_fusion_pool": ["add_indep", "add_joint", "add_cap", "int_erm", "lowrank_bilinear", "frozen_selected_add_plus_res"],
                "reference_only_not_selectable_pool": ["unimodal_a", "unimodal_b"],
                "approved_families_source": "A1-P/A1-Q approved model families only; no new architectures invented in prospective protocol",
                "eligibility_criteria": [
                    "trained/frozen using source_train only with source_select-only checkpoint rule (group-macro unclipped NLL) and zero access to source_assess/development_assess/prospective confirmation for parameters/selection",
                    "approved architecture; matched capacity within capacity_tol=0.05 where applicable; frozen residual base invariant for frozen_selected_add_plus_res",
                    "calibration temperatures fit on source_select only per frozen micro objective; finite and strictly interior |logT| <= 2.99 for eligible calibrated predictions",
                    "deterministic seeds 0..4, passed adapter/feature/provenance/replay gates, valid group manifests and class coverage",
                    "missing, failed or noncompliant candidate marked ineligible with reason; no post hoc replacement/addition; at least two eligible fusion candidates required else block",
                ],
                "capacity_match_tol": 0.05,
                "tie_break": "deterministic ascending lexicographic candidate_id unless rule explicitly selects minimum risk with same lexicographic tie-break",
            },
            "selection_rules": {
                "all_rules_use_only_source_select_scores_after_source_only_training": True,
                "rules": {
                    "SEL_PID": {
                        "diagnostic": "official discrete PID synergy S (nats) on source_select features discretized with source_train-only KMeans at frozen grid resolutions {(2,2),(3,3),(4,4)} and seeds 0..4; official ECOS/CLARABEL path only; scs_invoked=false",
                        "score_definition": "mean nats across frozen grid seed-resolution cells of official RUS-adjusted synergy S from official PID decomposition",
                        "direction": "maximize",
                        "validity_requirements": "all grid solves accepted with identity residual <=1e-5 nats and constraints within frozen tolerances; complete scores for every eligible candidate; otherwise rule status INVALID_DIAGNOSTIC_NO_SELECTION",
                        "positive_support_threshold_nats": 0.005,
                    },
                    "SEL_LSMI": {
                        "diagnostic": "official LSMI synergy S (nats) on source_select using source_train-fitted official discriminator/entropy networks at source_only-selected checkpoint/config from proposed LSMI qualification protocol; no held-out-role tuning",
                        "score_definition": "source_select RUS-adjusted official LSMI synergy S mean across seeds 0..4 in nats",
                        "direction": "maximize",
                        "validity_requirements": "source_select mean joint discriminator CE <= ln(n_classes)+0.10 nats; finite components/losses, component identity <=1e-5 nats, state hash unchanged across evaluations; negative components retained unclipped; if gate fails status LSMI_DIAGNOSTIC_UNQUALIFIED (evaluated descriptively but not recommendable)",
                        "positive_support_threshold_nats": 0.005,
                    },
                    "SEL_EMAP": {
                        "diagnostic": "source_select matched-support EMAP non-additive gap D_micro_cal = R_micro_cal(EMAP projected/decomposed predictor) - R_micro_cal(frozen selected_add comparator) on identical frozen EMAP matched subsets per frozen A1E1B/A1E1C pipeline",
                        "score_definition": "source_select EMAP matched-support calibrated gap D_micro_cal (nats, lower NLL is better so positive gap means projected predictor has lower NLL)",
                        "direction": "maximize",
                        "validity_requirements": "source_select matched subset >=20 rows and >=5 groups, all calibrations interior finite, valid EMAP projection replay, actual changed-feature control fraction >0 for CC/GC checks; else status EMAP_DIAGNOSTIC_UNQUALIFIED",
                        "positive_support_threshold_nats": 0.005,
                    },
                    "SEL_CAL_UTIL": {
                        "diagnostic": "calibrated predictive utility: source_select group-macro unclipped NLL of the candidate under its source_select-only frozen calibration",
                        "score_definition": "group-macro unclipped NLL (nats) on source_select; lower is better",
                        "direction": "minimize",
                        "validity_requirements": "finite calibrated NLL and metrics, calibration temperatures finite interior |logT| <= 2.99 for all seeds; else rule status CALIBRATION_BOUNDARY_OR_INVALID",
                    },
                },
                "deterministic_tie_break": "candidate_id ascending lexical",
                "no_outcome_dependent_direction": True,
            },
            "diagnostic_thresholds": {
                "frozen_before_confirmation": True,
                "positive_support_threshold_nats": 0.005,
                "pid_identity_max_abs_nats": 1e-5,
                "lsmi_identity_max_abs_nats": 1e-5,
                "lsmi_source_select_joint_ce_margin_over_uniform_nats": 0.10,
                "emap_min_matched_support_rows": 20,
                "emap_min_matched_support_groups": 5,
                "calibration_interior_max_abs_logT": 2.99,
                "candidate_capacity_match_rel_tol": 0.05,
                "recommended_rule_success_thresholds": {
                    "mean_confirmation_regret_max_nats": 0.02,
                    "group_bootstrap_95pct_ci_upper_regret_max_nats": 0.05,
                    "worst_seed_fold_regret_max_nats": 0.10,
                    "must_pass_all_positive_and_negative_controls": True,
                    "must_complete_resource_accounting_within_caps": True,
                    "notes": "Thresholds fixed before confirmation; no post-hoc threshold revision allowed. Any rule not meeting all criteria is reported NOT_RECOMMENDED with full numbers, never dropped.",
                },
            },
            "selection_regret_and_primary_evaluation": {
                "confirmation_risk_primary": "candidate group-macro unclipped NLL (nats) on prospective confirmation role under calibration locked from source_select; lower is better",
                "secondary_metrics": ["macro-F1", "balanced accuracy", "accuracy", "SAR-class macro-F1 where applicable", "Brier score", "micro NLL"],
                "selected_candidate_definition": "candidate chosen by each rule's frozen source_select score and deterministic tie-break; selection vector locked and hashed before confirmation unseal",
                "oracle_best_on_confirmation": "argmin over eligible fusion candidates of confirmation primary risk; used only post hoc for regret evaluation, never for selection or recommended model choice",
                "selection_regret_nats": "Regret_rule = R_confirmation(selected_candidate_rule) - min_c R_confirmation(c) >= 0 numerically (report tiny numerical negative as 0 with raw value)",
                "also_report": [
                    "regret by seed and fold",
                    "paired regret differences between all rule pairs with group-level bootstrap 95% confidence intervals (deterministic bootstrap seed 0, 10000 resamples) and win/loss/tie counts",
                    "fraction of seeds/folds selecting oracle-best candidate",
                    "raw and calibrated predictive diagnostics identities and decomposition checks",
                    "selection-rule status flags, diagnostic validity failures and every non-selected candidate score",
                ],
                "no_significance_claim_rule": "if independent group support < predeclared threshold or intervals cross zero, report descriptive only; no p-values as decision gate",
            },
            "resource_costs": {
                "accounting_fields_per_rule_and_candidate": ["cpu_core_hours", "a6000_gpu_hours", "wall_hours", "peak_storage_bytes", "transfer_bytes", "diagnostic_solver_seconds", "cpu_threads", "gpu_count", "failed_or_retried_attempts_counted"],
                "shared_vs_rule_specific": "candidate training cost reported as shared pool; diagnostic computation/solver time attributed per rule; total and per-rule costs must be summed and reported with selection regret and utility per compute hour",
                "proposed_future_confirmation_caps_requiring_separate_approval": {"cpu_core_hours": 200.0, "a6000_gpu_hours": 20.0, "additional_storage_bytes": 20 * (1024 ** 3), "new_pretrained_downloads": 0, "new_packages": 0, "confirmation_unsealing_requires_explicit_authorization": True},
                "over_cap_rule": "if frozen caps would be exceeded, stop before confirmation and request separate approval; never silently drop candidates/rules",
                "a2p_actual_gpu_hours": 0.0,
            },
            "positive_and_negative_controls": {
                "positive_controls": [
                    "synthetic oracle risk table where candidate with known lowest confirmation risk is selected by a precomputed oracle selector: verifies regret=0 and correct regret arithmetic",
                    "synthetic calibrated-utility selector control where one candidate has strictly lower predeclared risk with interior calibration: verifies SEL_CAL_UTIL selects that candidate and regret=0",
                    "synthetic official PID/LSMI/EMAP diagnostic ranking controls with known rankings: verifies each selector picks its predeclared top-scoring candidate and that tie-break is deterministic",
                    "oracle-by-construction selector SEL_ORACLE reported only as sanity upper bound and never eligible for recommendation",
                ],
                "negative_controls": [
                    "label-permuted/known-null synthetic candidate: no selector may be recommended on null data; permutation distribution reported",
                    "random-prediction candidate must not beat oracle-best or be recommended on calibrated utility",
                    "metadata-only/template/phrase/source/unimodal shortcut controls and nuisance probes on confirmation as applicable; report all, no cherry-picking",
                    "group-leakage mutation negative tests: cross-role duplicate image/text/template/speaker injection must fail closed before scoring",
                    "OCR-leak img Hateful Memes arm excluded from primary confirmation; only separately preregistered sensitivity if ever approved",
                ],
                "control_failure_action": "any negative-control leakage or failed positive-control arithmetic invalidates the prospective run and blocks recommendation pending fix/re-freeze",
            },
            "independent_confirmation_requirements": {
                "confirmation_sealing": "prospective confirmation rows/features/labels physically excluded and cryptographically bound by role-group manifest hash before development scoring; no access in A2-P or during selector development",
                "preregistration_manifest": "freeze protocol JSON, code hashes, candidate manifest, role-group manifests, calibration/logit provenance hashes and selector selection vectors before unsealing",
                "single_confirmatory_pass": "one predeclared confirmation pass over all folds/seeds/candidates/rules; no outcome-driven reruns, candidate additions, threshold edits or role reassignment; failed attempts counted",
                "crema_d_no_exposed_confirmation_reuse": "source_assess and development_assess from A1E1B/A1E1C are exposed and must never serve as prospective confirmation; only separately authorized sealed fold-test confirmation_assess may be used",
                "hateful_memes_confirmation": "requires authorized access route/license/checksums, frozen img_clean primary, group-disjoint unexposed confirmation role, official encoder provenance, and separate approval; if blocked, report blocked",
                "independent_verification": "zero-production-import replay of candidate scores, selection rule execution, regret arithmetic, controls, resource accounting and provenance; fail-closed tamper tests; all results including failures preserved",
                "decision_boundary": "this protocol is a proposal only; it does not execute prospective confirmation, establish Gate D, promote any dataset positive control, unseal CREMA-D/HM confirmation rows, acquire payloads/checkpoints, install packages, train backbones or initiate TIL-2",
            },
        }
        # Fail-closed structural validations of the protocol proposal.
        checks = {
            "four_required_selection_rules_present": set(protocol["selection_rules"]["rules"].keys()) == {"SEL_PID", "SEL_LSMI", "SEL_EMAP", "SEL_CAL_UTIL"},
            "exposed_crema_roles_explicitly_excluded": set(protocol["scope_and_confirmands"]["crema_d_irony"]["excluded_exposed_roles"]) == set(exposed_crema_assessment_roles),
            "no_confirmation_access_declared": protocol["scope_and_confirmands"]["no_confirmation_access_in_a2p"] is True,
            "eligible_fusion_candidates_predeclared": len(protocol["eligible_candidates"]["primary_fusion_pool"]) == 6,
            "thresholds_frozen_before_confirmation": protocol["diagnostic_thresholds"]["frozen_before_confirmation"] is True,
            "regret_definition_present": "Regret_rule" in protocol["selection_regret_and_primary_evaluation"]["selection_regret_nats"],
            "resource_cost_fields_present": "cpu_core_hours" in protocol["resource_costs"]["accounting_fields_per_rule_and_candidate"],
            "positive_and_negative_controls_present": len(protocol["positive_and_negative_controls"]["positive_controls"]) >= 3 and len(protocol["positive_and_negative_controls"]["negative_controls"]) >= 4,
            "independent_confirmation_reqs_present": protocol["independent_confirmation_requirements"]["single_confirmatory_pass"].startswith("one predeclared confirmation pass"),
            "historical_gate_i_not_met_preserved": e1c_final["verification_summary"]["gate_i_outcome_preserved"] == "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "historical_gate_d_false_preserved": e1c_final["verification_summary"]["gate_d_scientifically_established"] is False,
            "hm_access_blocked_preserved": a1q["hm_reference_metadata"]["access_status"] == "BLOCKED_ACCESS_ROUTE_METADATA_ONLY",
            "crema_speaker_disjoint_across_folds": all(v["speaker_disjoint_across_roles"] for v in crema_folds.values()),
        }
        if not all(checks.values()):
            raise RuntimeError(f"Prospective protocol validation failed: {[k for k,v in checks.items() if not v]}")
        protocol_sha = canonical_sha(protocol)
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a2p_prospective_decision_protocol_private_v1",
            "status": "PROSPECTIVE_DECISION_PROTOCOL_PROPOSAL_FROZEN_NOT_EXECUTED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A2P_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "protocol": protocol,
            "protocol_canonical_sha256": protocol_sha,
            "validation_checks": checks,
            "existing_receipt_hashes": {
                "A1Q_METADATA_RECEIPT.json": common.EXPECTED_A1Q_METADATA_PUBLIC_SHA,
                "A1Q_ORACLE_RECEIPT.json": common.EXPECTED_A1Q_ORACLE_SHA,
                "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json": common.EXPECTED_E1B_PRED_SHA,
                "A1E1C_GATE_D_RECEIPT.json": common.EXPECTED_E1C_GATED_SHA,
                "A1E1C_FINAL_VERIFICATION_RECEIPT.json": common.EXPECTED_E1C_FINAL_SHA,
            },
            "historical_e1c_e1b_preserved_hashes": historical,
            "no_confirmation_data_read_or_unsealed": True,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        if args.private_out.exists():
            raise FileExistsError("Refusing to overwrite existing prospective protocol private output")
        common.write_json(args.private_out, private)
        public = dict(private)
        public["schema_version"] = "paper_a_a2p_prospective_decision_protocol_receipt_v1"
        public["private_results_sha256"] = common.sha256_file(args.private_out)
        public["private_artifact_namespace"] = "acmmm-data/paper_a-a2p/prospective_protocol_v1"
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing prospective protocol public receipt")
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log = common.write_versioned_log(log_root, "a2p_prospective_protocol_formal_run", json.dumps({
            "status": public["status"],
            "protocol_canonical_sha256": protocol_sha,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
        }, indent=2))
        print(json.dumps({
            "status": public["status"],
            "protocol_canonical_sha256": protocol_sha,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "all_validation_checks_passed": all(checks.values()),
            "log": str(log),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "a2p_prospective_protocol_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
