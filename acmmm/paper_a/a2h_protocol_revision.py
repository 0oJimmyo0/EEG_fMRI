"""A2-H H0 versioned evaluation-tier protocol revision (proposal only).

Defines R0 official reproduction, R1 known dependency/duplicate-group isolation,
R2 independent source-group confirmation, R3 domain-disjoint generalization,
with explicit evidence requirements, permitted claims and abstention rules.
Preserves historical decisions and never requires domain disjointness universally.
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

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2h_common as common  # noqa: E402


def build_protocol() -> dict[str, Any]:
    return {
        "schema_version": "paper_a_a2h_evaluation_tier_protocol_v1",
        "status": "PROPOSED_VERSIONED_PROTOCOL_REVISION_FROZEN_NOT_EXECUTED",
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "objective": "Distinguish four evaluation tiers (R0-R3) with explicit evidence requirements, permitted claims and abstention rules; never use one universal split requirement such as domain disjointness for all claims.",
        "tiers": {
            "R0": {
                "name": "Official reproduction",
                "summary": "Reproduce a published official pipeline, configuration, split, preprocessing, model/encoder, training/selection objective and evaluation procedure on the official release as documented, or explicitly label every deviation.",
                "required_evidence": [
                    "Pinned official source commit(s) and README/requirements/config hashes; license/use terms and access route verified; no silent upstream replacement or modification.",
                    "Official release/version, provider manifest/checksums/sizes/roles, authorized access confirmation, and exact row identity/label/split mapping for the original data or features used.",
                    "Exact official preprocessing/feature extraction, encoder/checkpoint identity (revision/hash), tokenizer/processor/normalization, model architecture, optimizer/scheduler/seed/early-stopping/checkpoint-selection and metric implementation verified against pinned source.",
                    "Official splits/folds preserved (or officially documented deviation), no test-time selection or leakage beyond the official protocol, complete source/checkpoint/data/environment provenance and independent zero-production-import replay of reported metrics.",
                ],
                "permitted_claims": [
                    "Claim 'official reproduction' only for components where every required R0 evidence item is verified; report exact numeric parity/known discrepancies and whether reproduction is exact, released-code bridge, or partial.",
                    "Compare against published official numbers only within the same official task/split/metric/version; report official data/access/router/license limitations explicitly.",
                ],
                "not_permitted_claims": [
                    "Do not call an adapted pipeline, substitute feature cache, modified split, changed objective, different encoder revision or missing official asset an 'exact official reproduction'.",
                    "Do not claim OCR-controlled image-text interaction or group generalization from an official OCR-leaking `img` reproduction; do not claim positive-control status from reproduction alone.",
                ],
                "abstention_rules": {
                    "R0_ABSTAIN_OFFICIAL_SOURCE_UNPINNED_OR_MODIFIED": "missing/unverifiable official commit, license/use terms, source/config parity or unexpected upstream modification",
                    "R0_ABSTAIN_ACCESS_OR_RELEASE_UNRESOLVED": "official data/access/DLA/manifest/revision/checksums/checkpoint authorization not verified; stop acquisition",
                    "R0_ABSTAIN_CONFIG_OR_METRIC_PARITY_UNVERIFIED": "official preprocessing/split/encoder/objective/selection/metric parity cannot be demonstrated or independent replay fails",
                    "R0_ABSTAIN_DOCUMENTATION_CONFLICT": "README/paper/code/config conflict unresolved; report all conflicting evidence and do not pick the favorable recipe silently",
                },
                "downgrade_if_unmet": "Label released-code bridge/partial reproduction/adapted evaluation and limit claims to verified components.",
            },
            "R1": {
                "name": "Known dependency/duplicate-group isolation",
                "summary": "Evaluate with roles isolated over observed known dependency and duplicate families (exact IDs, normalized text/image/template/phrase/source families, duplicate pairs and their connected dependency components).",
                "required_evidence": [
                    "Authorized row-level metadata and a deterministic, versioned dependency-edge audited manifest: duplicate IDs, normalized text, image hashes, template/phrase/source families, confounder pairs and connected components, with hashes/counts and provenance.",
                    "A frozen role-group manifest assigning whole connected dependency components and each known family atomically to source/development/confirmation roles; zero cross-role leakage across every declared observed family, and physical/sealed confirmation exclusion proven by negative tests.",
                    "Role size/class/group coverage and power reporting; group-aware uncertainty; disclosed residual unknown physical provenance/near-duplicate/OCR/unobserved-confounder uncertainty; independent replay of the partition/leakage audit and guards.",
                    "Evidence tier label R1 explicitly prevents claims that source/template/page families are independently sampled beyond observed families unless R2 requirements are also met.",
                ],
                "permitted_claims": [
                    "Claim 'known dependency/duplicate-group-isolated evaluation' for observed declared families and tested roles/splits; report observed components/families and residual unknown dependency caveats.",
                    "Report observed-group uncertainty and controls; compare with other tiers only within declared role/group construction.",
                ],
                "not_permitted_claims": [
                    "Do not claim independent source-group confirmation (R2) or domain-disjoint generalization (R3) from observed duplicate-component isolation alone.",
                    "Do not fabricate group/template/source identifiers, split one connected component or confounder family across roles, ignore missing group fields, or use dev/test-confounded results as R1 evidence.",
                ],
                "abstention_rules": {
                    "R1_ABSTAIN_NO_AUTHORIZED_ROW_METADATA": "authorized row-level metadata or required observed group fields are unavailable/unverifiable; fail closed rather than fabricate IDs",
                    "R1_ABSTAIN_DEPENDENCY_COMPONENT_CROSS_ROLE": "any connected component/family overlaps roles or a role cannot preserve class/component coverage",
                    "R1_ABSTAIN_CONFIRMATION_EXPOSURE_OR_SEAL_FAILURE": "confirmation rows/features entered development/fitting/selection or seal/hash checks fail",
                    "R1_ABSTAIN_PARTITION_INFEASIBLE": "strict role feasibility criteria cannot be met for the frozen task/metric; report limitation and stop before scoring",
                },
                "downgrade_if_unmet": "Report as exploratory/blocked; do not claim group-isolated evaluation.",
            },
            "R2": {
                "name": "Independent source-group confirmation",
                "summary": "Prospective confirmation on held-out independent source-group families (not merely deduplicated rows) with a physically/cryptographically sealed confirmation role untouched by development, fitting, selection, calibration or diagnostic tuning.",
                "required_evidence": [
                    "R1-style observed dependency/family audit plus reliable higher-level source-group identities appropriate to the task (e.g., source page/account/speaker/template/source family/domain-provenance unit) with explicit definition and coverage; all group families role-disjoint between development and confirmation.",
                    "Predeclared frozen protocol/code/config/candidate pool/primary metric/eligibility/controls/thresholds/selection rule/abstention policy and confirmation seal hash before any development scoring; one authorized confirmation pass after development freeze; all attempts/seeds/failures reported.",
                    "Sufficient independent group count/support for predeclared uncertainty/regret; group-level bootstrap/paired intervals, positive/negative/shortcut/leakage controls, zero-production-import replay of every score/selection/regret/control and confirmation-exclusion guard.",
                    "Source-group identities and manifest evidence authorized and checksum-bound; no reuse of exposed development/assessment roles as confirmation.",
                ],
                "permitted_claims": [
                    "Claim 'independent source-group confirmation' only for declared source-group family(ies), frozen task/metric/seed population and one-pass protocol; report group counts, seals, all results/regret, and validated claim boundaries.",
                    "Report prospective selection regret/uncertainty/estimator abstention and whether predeclared success thresholds were met; no claim of universal generalization beyond declared groups.",
                ],
                "not_permitted_claims": [
                    "Do not claim R2 from duplicate-group isolation alone, from an unsealed/retrospectively inspected confirmation role, from reassigned groups after outcomes, or from domain shift alone without source-group independence evidence.",
                    "Do not suppress failed seeds/roles/controls or change thresholds/metrics after confirmation access.",
                ],
                "abstention_rules": {
                    "R2_ABSTAIN_SOURCE_GROUP_IDENTITY_MISSING": "reliable source-group identities or independent group-family metadata unavailable/ambiguous or overlapping development roles",
                    "R2_ABSTAIN_SEAL_OR_PROTOCOL_UNVERIFIED": "protocol/code/manifest/seal not frozen before development or confirmation accessed/unsealed prematurely",
                    "R2_ABSTAIN_SINGLE_PASS_OR_REPLAY_FAILURE": "multiple adaptive confirmation passes, unreported/seeds dropped, or independent replay/guards fail",
                    "R2_ABSTAIN_INSUFFICIENT_GROUP_POWER": "independent group count/class support below predeclared minimum; report descriptive limitation rather than confirmatory claim",
                },
                "downgrade_if_unmet": "Report R1-only/descriptive results and abstain from independent source-group confirmation claim.",
            },
            "R3": {
                "name": "Domain-disjoint generalization",
                "summary": "Evaluation where confirmation/assessment is a predeclared disjoint domain (e.g., disjoint dataset/site/show/cohort/domain attribute) from source/development, testing transfer under explicit domain shift without target-domain tuning.",
                "required_evidence": [
                    "Reliable predeclared domain labels/domain grouping with versioned domain manifests; source/development and target/confirmation domains disjoint; no domain leakage through features, groups, duplicates or source provenance.",
                    "Target-domain rows/features never used for fitting, feature adaptation, normalization, calibration, checkpoint/early-stop/selection, diagnostic tuning or threshold editing; source-only fitting/selection/calibration and predeclared domain-shift evaluation metric/controls/abstention.",
                    "Multiple or adequately powered target domain group support; report domain confounds/shortcut controls, uncertainty and negative/null results; independent replay verifies domain isolation and asymmetric information flow.",
                    "R3 is optional and applied only when the research question/claim is explicitly domain-disjoint generalization; R1/R2 evaluations are valid without R3, and ordinary random/duplicate-isolated splits are not required to be domain-disjoint for non-R3 claims.",
                ],
                "permitted_claims": [
                    "Claim 'domain-disjoint generalization' only for the predeclared defined domain shift, task, metric and source-only adaptation protocol; report target domains, shift/control results and negative findings honestly.",
                    "Combine with R0/R1/R2 labels explicitly (e.g., 'R1 observed-group isolated + R3 domain-disjoint') and state which evidence supports each component.",
                ],
                "not_permitted_claims": [
                    "Do not universally require domain disjointness for every benchmark/evaluation, and do not label an evaluation R3 merely because held-out rows are random/duplicate-disjoint rather than a stated domain shift.",
                    "Do not claim domain generalization from a single in-domain/random split, target-domain-tuned normalization/features/calibration, leaked source-domain overlap, or insufficient target domains/groups.",
                ],
                "abstention_rules": {
                    "R3_ABSTAIN_DOMAIN_IDENTITY_MISSING_OR_AMBIGUOUS": "domain attributes/groups absent, ambiguous, fabricated or overlapping source/development/target",
                    "R3_ABSTAIN_TARGET_LEAKAGE_OR_TUNING": "target-domain rows/features/labels used in fitting/preprocessing/calibration/selection/tuning or leaked via groups/duplicates",
                    "R3_ABSTAIN_INSUFFICIENT_DOMAINS_OR_POWER": "too few disjoint domain groups or class support for predeclared claim/uncertainty",
                    "R3_ABSTAIN_REPLAY_OR_CONTROL_FAILURE": "independent domain-isolation replay, asymmetry controls or fail-closed tamper tests fail",
                },
                "downgrade_if_unmet": "Do not make a domain-disjoint generalization claim; report as R0/R1/R2 according to actually verified evidence.",
            },
        },
        "cross_tier_rules": {
            "no_universal_domain_disjointness_requirement": True,
            "no_automatic_tier_upgrade": "A claim at a higher tier requires all explicit evidence for that tier; R0/R1/R2/R3 are independently labeled and may be combined only when each component's evidence is verified.",
            "r2_and_r3_role_isolation": "Both R2 and R3 require strict role/confirmation sealing and zero leakage across the declared families; R3 additionally requires a predeclared domain-disjoint shift and no target-domain tuning.",
            "evidence_over_execution": "Successful code execution, favorable scores or metadata existence never substitute for methodological evidence; conflicts between paper/README/code/docs must be disclosed.",
            "abstention_behavior": "Any unmet hard evidence/abstention trigger stops dependent acquisition/scoring/claim, preserves failure logs and reports the exact abstention code; estimators may additionally abstain individually (LSMI preserved NOT_QUALIFIED; PID/EMAP/calibration rules as proposed) and a rule must abstain if any required diagnostic abstains.",
            "estimator_abstention_continuity": "Preserve A2-L LSMI NOT_QUALIFIED and no-LSMI-refit; preserve A2-M strict-group-isolation block/abstention; never assume Hateful Memes or MUStARD is interaction-positive.",
            "historical_decisions_preserved": {
                "A2L_final_classification": "NOT_QUALIFIED",
                "gate_i_outcome_preserved": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
                "gate_d_scientifically_established": False,
                "A2M_benchmark_classification": "PARTIALLY_READY",
                "A2M_strict_group_disjoint_roles_feasible": False,
                "A2M_confirmation_role_established": False,
                "A2P_second_benchmark_status": "BLOCKED_ACCESS_ROUTE_METADATA_ONLY",
                "A1Q_HM_access_status": "BLOCKED_ACCESS_ROUTE_METADATA_ONLY",
            },
            "paper_a_ocr_control_for_hateful_memes": {
                "official_reproduction_uses_official_release_image_variant_only_if_access_authorized": True,
                "paper_a_ocr_controlled_evaluation_requires_img_clean_or_verified_text_removal": True,
                "official_img_ocr_leak_warning": "SynIB hm_utils warns img bakes text into pixels and leaks OCR; official MMF/SynIB default scripts use img for challenge reproduction; Paper A OCR-controlled primary must use verified img_clean (or text-removal control), never silent img.",
                "interaction_positive_claim_requires_ocr_control_and_appropriate_tier": True,
            },
            "claim_language_template": "Report for every result: tier labels (R0/R1/R2/R3), exact official vs adapted distinctions, verified evidence, abstention/unresolved limitations, and no generalization beyond tested settings.",
        },
        "validation_requirements": [
            "Protocol JSON canonical hash and all required tier fields/evidence/claims/abstention rules independently replayed.",
            "No universal domain-disjointness requirement; no automatic tier upgrade; OCR-controlled HM distinction preserved.",
            "Historical A2-L NOT_QUALIFIED, Gate I NOT_MET, Gate D false, A2-M PARTIALLY_READY preserved.",
        ],
    }


def validate_protocol(protocol: dict[str, Any]) -> dict[str, bool]:
    tiers = protocol["tiers"]
    checks = {
        "four_tiers_present": set(tiers) == {"R0", "R1", "R2", "R3"},
        "all_tiers_have_name_summary": all(all(k in tiers[t] for k in ("name", "summary")) for t in tiers),
        "all_tiers_have_evidence": all(isinstance(tiers[t]["required_evidence"], list) and len(tiers[t]["required_evidence"]) >= 3 for t in tiers),
        "all_tiers_have_permitted_claims": all(isinstance(tiers[t]["permitted_claims"], list) and len(tiers[t]["permitted_claims"]) >= 1 for t in tiers),
        "all_tiers_have_not_permitted_claims": all(isinstance(tiers[t]["not_permitted_claims"], list) and len(tiers[t]["not_permitted_claims"]) >= 1 for t in tiers),
        "all_tiers_have_abstention_rules": all(isinstance(tiers[t]["abstention_rules"], dict) and len(tiers[t]["abstention_rules"]) >= 3 for t in tiers),
        "all_abstention_codes_prefixed_by_tier": all(all(k.startswith(t + "_ABSTAIN_") for k in tiers[t]["abstention_rules"]) for t in tiers),
        "r0_official_reproduction_defined": "official" in tiers["R0"]["name"].lower() and "reproduction" in tiers["R0"]["name"].lower(),
        "r1_dependency_duplicate_isolation_defined": "dependency" in tiers["R1"]["name"].lower() and "duplicate" in tiers["R1"]["name"].lower(),
        "r2_independent_source_group_confirmation_defined": "source-group confirmation" in tiers["R2"]["name"].lower(),
        "r3_domain_disjoint_generalization_defined": "domain-disjoint generalization" in tiers["R3"]["name"].lower(),
        "no_universal_domain_disjointness_requirement": protocol["cross_tier_rules"]["no_universal_domain_disjointness_requirement"] is True,
        "r3_explicitly_optional_not_universally_required": "optional" in tiers["R3"]["required_evidence"][-1].lower() and "valid without R3" in tiers["R3"]["required_evidence"][-1],
        "no_automatic_tier_upgrade": "no automatic" in protocol["cross_tier_rules"]["no_automatic_tier_upgrade"].lower() or "requires all explicit evidence" in protocol["cross_tier_rules"]["no_automatic_tier_upgrade"].lower(),
        "abstention_behavior_stops_dependent_work": "abstention" in protocol["cross_tier_rules"]["abstention_behavior"].lower() and "stops" in protocol["cross_tier_rules"]["abstention_behavior"].lower(),
        "estimator_abstention_continuity_preserves_a2l_a2m": "NOT_QUALIFIED" in protocol["cross_tier_rules"]["estimator_abstention_continuity"] and "A2-M" in protocol["cross_tier_rules"]["estimator_abstention_continuity"],
        "historical_a2l_not_qualified_preserved": protocol["cross_tier_rules"]["historical_decisions_preserved"]["A2L_final_classification"] == "NOT_QUALIFIED",
        "historical_gate_i_not_met_preserved": protocol["cross_tier_rules"]["historical_decisions_preserved"]["gate_i_outcome_preserved"] == "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
        "historical_gate_d_false_preserved": protocol["cross_tier_rules"]["historical_decisions_preserved"]["gate_d_scientifically_established"] is False,
        "historical_a2m_partially_ready_preserved": protocol["cross_tier_rules"]["historical_decisions_preserved"]["A2M_benchmark_classification"] == "PARTIALLY_READY",
        "ocr_img_clean_distinction_preserved": protocol["cross_tier_rules"]["paper_a_ocr_control_for_hateful_memes"]["paper_a_ocr_controlled_evaluation_requires_img_clean_or_verified_text_removal"] is True and protocol["cross_tier_rules"]["paper_a_ocr_control_for_hateful_memes"]["interaction_positive_claim_requires_ocr_control_and_appropriate_tier"] is True,
    }
    return checks


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    common.require_scope(stage)
    historical = common.verify_historical_preserved()
    protocol = build_protocol()
    proto_sha = common.canonical_sha(protocol)
    checks = validate_protocol(protocol)
    if not all(checks.values()):
        raise RuntimeError(f"Protocol validation failed: {[k for k, v in checks.items() if not v]}")
    status = "PROPOSED_VERSIONED_PROTOCOL_REVISION_FROZEN_NOT_EXECUTED"
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2h_protocol_revision_private_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "protocol": protocol,
        "protocol_canonical_sha256": proto_sha,
        "validation_checks": checks,
        "all_validation_checks_passed": True,
        "historical_preserved_hashes": historical,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv = stage / "protocol_v1/protocol_revision_private_v1.json"
    if priv.exists():
        raise FileExistsError("Refusing to overwrite protocol private result")
    common.write_json(priv, private)
    public = {
        "schema_version": "paper_a_a2h_protocol_revision_receipt_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "protocol": protocol,
        "protocol_canonical_sha256": proto_sha,
        "validation_checks": checks,
        "all_validation_checks_passed": True,
        "historical_preserved_hashes": historical,
        "historical_preservation_status": {
            "A2L_final_classification": "NOT_QUALIFIED",
            "gate_i_outcome_preserved": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "gate_d_scientifically_established": False,
            "A2M_benchmark_classification": "PARTIALLY_READY",
            "A2M_strict_group_disjoint_roles_feasible": False,
            "A2M_confirmation_role_established": False,
        },
        "no_fitting_scoring_acquisition_or_confirmation_access": True,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv),
        "private_artifact_namespace": "acmmm-data/paper_a-a2h/protocol_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite protocol public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(stage / "logs_v1", "a2h_protocol_revision_formal_run", json.dumps({
        "status": status,
        "protocol_canonical_sha256": proto_sha,
        "all_validation_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": status,
        "protocol_canonical_sha256": proto_sha,
        "all_validation_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
        "log": str(log),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=common.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2H_PROTOCOL_REVISION_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2h_protocol_revision_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
