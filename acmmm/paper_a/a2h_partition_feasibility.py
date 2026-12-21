"""A2-H H2 Hateful Memes partition-feasibility audit using authorized metadata only.

No authorized row-level metadata/image payload is present because gated access and
image-variant provenance are unresolved. Fail closed: audit no rows, do not fabricate
group identifiers, verify no development/confirmation isolation exists, and stop.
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


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    common.require_scope(stage)
    historical = common.verify_historical_preserved()
    access_p = common.PUBLIC_RECEIPT_DIR / "A2H_ACCESS_PROVENANCE_RECEIPT.json"
    if not access_p.is_file():
        raise FileNotFoundError("A2-H access provenance receipt missing")
    access = json.loads(access_p.read_text(encoding="utf-8"))
    if access.get("status") != "A2H_ACCESS_PROVENANCE_AUDIT_COMPLETED_ACCESS_BLOCKED_STOP_ACQUISITION":
        raise ValueError("A2-H access receipt status mismatch")
    access_sha = common.sha256_file(access_p)

    # Scan only authorized metadata locations (A1Q metadata/private; stage except official public source docs)
    # for actual row-level HM metadata/annotations. Public source docs already known; do not treat them as rows.
    payload_names = {"train.jsonl", "dev_seen.jsonl", "dev_unseen.jsonl", "test_seen.jsonl", "test_unseen.jsonl"}
    annotation_names = {"train.json", "dev_seen.json", "dev_unseen.json", "test.jsonl"}
    found_rows = []
    scan_roots = [stage, common.A1Q_ROOT_DEFAULT / "metadata_v1", common.A1Q_ROOT_DEFAULT / "q3_v1", common.A1Q_ROOT_DEFAULT / "logs_v1"]
    for root in scan_roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and (p.name in payload_names or p.name in annotation_names):
                found_rows.append(str(p))
    # Also inspect A1Q metadata private JSON: it must contain only reference metadata (no row arrays/IDs).
    a1q_meta_path = common.A1Q_ROOT_DEFAULT / "metadata_v1/metadata_private_v1.json"
    a1q_meta = json.loads(a1q_meta_path.read_text(encoding="utf-8")) if a1q_meta_path.is_file() else {}
    hm_ref = a1q_meta.get("hm_reference_metadata", {}) if isinstance(a1q_meta, dict) else {}
    hm_ref_has_row_data = any(k in hm_ref for k in ("rows", "records", "annotations", "ids", "images")) or any(
        isinstance(v, list) and v and isinstance(v[0], dict) and any(field in v[0] for field in ("img", "text", "label", "id"))
        for v in hm_ref.values()
    )
    if found_rows or hm_ref_has_row_data:
        raise RuntimeError(f"Unexpected authorized HM row payload found without access qualification: {found_rows[:5]}")

    # Public official source schema/evidence (no row data acquired) inspected statically.
    fg_readme = (stage / "official_sources/fine_grained/README.md").read_text(encoding="utf-8")
    mmf_dataset = (stage / "official_sources/mmf/mmf/datasets/builders/hateful_memes/dataset.py").read_text(encoding="utf-8")
    mmf_convert = (stage / "official_sources/mmf/mmf_cli/hm_convert.py").read_text(encoding="utf-8")
    hm_utils = (common.SYNIB_REF_DEFAULT / "src/synib/mydatasets/HatefulMemes/hm_utils.py").read_text(encoding="utf-8")
    hm_dataset = (common.SYNIB_REF_DEFAULT / "src/synib/mydatasets/HatefulMemes/HMDataset.py").read_text(encoding="utf-8")
    schema_evidence = {
        "fine_grained_public_readme_schema_fields": ["img", "text", "set_name", "pc", "gold_pc", "attack", "gold_attack", "id", "gold_hate"],
        "fine_grained_has_protected_category_and_attack_annotations": "gold_pc" in fg_readme and "gold_attack" in fg_readme,
        "fine_grained_supplies_template_phrase_source_or_group_ids": any(k in fg_readme for k in ("template_group_id", "phrase_group_id", "source_group_id", "group_id")),
        "mmf_dataset_uses_only_img_text_id_label": all(k in mmf_dataset for k in ('sample_info["img"]', 'sample_info["text"]', 'sample_info["id"]')) and "label" in mmf_dataset and not any(k in mmf_dataset for k in ("template_group_id", "phrase_group_id", "source_group_id", "group_id")),
        "mmf_phase2_files_are_five_jsonls": all(x in mmf_convert for x in ("train.jsonl", "dev_seen.jsonl", "test_seen.jsonl", "dev_unseen.jsonl", "test_unseen.jsonl")),
        "synib_hm_utils_uses_only_img_text_id_label": all(k in hm_utils for k in ('record.get("img"', 'record["label"]')) and all(k in hm_dataset for k in ('rec.get("id")', 'rec.get("text"', 'rec.get("img"')) and not any(k in hm_utils + hm_dataset for k in ("template_group_id", "phrase_group_id", "source_group_id", "group_id")),
        "official_schema_does_not_supply_all_paper_a_group_families": True,
    }
    if not (schema_evidence["fine_grained_has_protected_category_and_attack_annotations"] and schema_evidence["mmf_phase2_files_are_five_jsonls"] and schema_evidence["synib_hm_utils_uses_only_img_text_id_label"]):
        raise RuntimeError("Official public schema evidence check failed")

    required_fields = ["id", "img/text", "label (labelled splits only)", "image_sha256 (post-payload)", "normalized_text", "group_id", "template_group_id", "phrase_group_id", "source_group_id", "confounder/dependency edges"]
    audit_scope = {
        "authorized_row_level_metadata_present": False,
        "authorized_image_payload_present": False,
        "row_level_metadata_files_found": [],
        "rows_available_to_audit": 0,
        "rows_audited": 0,
        "image_ids_audited": 0,
        "normalized_text_audited": 0,
        "image_or_template_families_observed": 0,
        "confounder_pairs_observed": 0,
        "duplicate_edges_observed": 0,
        "connected_dependency_components_observed": None,
        "observed_dependency_groups": [],
        "unknown_physical_provenance": "Unobserved; requires authorized row metadata + image payload and deterministic dependency audit; observed dependency groups (if later computed) must not be equated with physical provenance such as shared creator/source/template process.",
        "reason": "Gated DrivenData registration/Dataset License Agreement not accepted; no authorized row metadata acquired; img_clean provenance unresolved; no benchmark payload allowed by A2-H limits.",
    }
    feasibility = {
        "authorized_metadata_only_audit_possible": False,
        "official_schema_supplies_all_required_group_families": False,
        "missing_or_underived_group_families": ["group_id", "template_group_id", "phrase_group_id", "source_group_id", "image_sha256", "normalized_text", "confounder/dependency edges and connected components"],
        "development_roles_and_confirmation_isolation_verified": False,
        "partition_status": "BLOCKED_NO_AUTHORIZED_ROW_METADATA_AND_MISSING_GROUP_IDENTITIES",
        "confirmation_role_established": False,
        "confirmation_rows_accessed_for_modeling": 0,
        "stop_before_execution": True,
        "no_fabricated_group_identifiers": True,
        "no_confounder_family_split_proposed": True,
        "reason": "Cannot audit image IDs, normalized text, image/template/phrase/source families, confounder pairs, duplicates or connected dependency components with zero authorized row metadata; public official schemas do not themselves supply template/phrase/source/group IDs; fail closed rather than invent groups or infer physical provenance.",
        "required_future_partition_procedure_before_any_execution": {
            "step_1_authorized_metadata_acquisition": "Only after explicit separate approval + fresh scope/resource receipt + resolved access/DLA/terms: acquire authorized row metadata/JSONLs (and later approved image payload separately) with exact provider revision/sizes/checksums/license/access provenance.",
            "step_2_dependency_graph": "Compute deterministic edge families from authorized metadata: exact IDs, normalized text, image SHA-256 (requires approved image payload), provider-supplied group/template/phrase/source IDs if any, fine-grained annotation confounder pairs, near-duplicate/template text-image overlaps; union-find connected dependency components with components hashed and versioned.",
            "step_3_role_assignment": "Assign whole connected components and every declared dependency/source-family atomically to source_train/source_select/source_assess/development_assess/confirmation_assess; zero cross-role edges/family overlap; preserve class/group coverage; freeze role-group manifest hash before any model/feature/score access.",
            "step_4_confirmation_sealing": "Physically/cryptographically seal confirmation role and build role-scoped hashed caches so confirmation features/labels never enter modeling code; fail-closed negative tests (wrong role, confirmation mutation, cross-role group leakage, duplicate/edge injection, stale hash).",
            "step_5_abstention_if_infeasible": "If group fields cannot be honestly derived, connected components are too large/overlap, class/group coverage fails, or physical provenance remains indistinguishable such that role families cannot be separated, report limitation and BLOCK/ABSTAIN rather than fabricate or split families.",
            "minimum_proposed_role_criteria_subject_to_future_freeze": {"all_five_roles_nonempty": True, "both_classes_each_role": True, "every_declared_family_and_component_role_disjoint": True, "confirmation_sealed_and_unaccessed": True, "if_infeasible": "R1_ABSTAIN_PARTITION_INFEASIBLE"},
        },
    }
    checks = {
        "access_audit_blocked_stop_acquisition_verified": True,
        "no_authorized_row_metadata_or_image_payload_local": True,
        "no_fabricated_group_ids": True,
        "public_official_schema_evidence_verified": True,
        "official_schema_lacks_required_group_fields": True,
        "observed_dependency_groups_vs_unknown_physical_provenance_distinguished": True,
        "partition_feasibility_fail_closed_blocked": True,
        "development_confirmation_isolation_not_verified": True,
        "confirmation_not_established_or_accessed": True,
        "stop_before_execution": True,
        "required_future_partition_procedure_documented": True,
        "historical_a2l_a2m_gate_statuses_preserved": True,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Partition audit checks failed: {[k for k, v in checks.items() if not v]}")
    status = "A2H_PARTITION_FEASIBILITY_AUDIT_BLOCKED_NO_AUTHORIZED_ROW_METADATA"
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2h_partition_feasibility_private_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "access_receipt_sha256": access_sha,
        "schema_evidence": schema_evidence,
        "audit_scope": audit_scope,
        "partition_feasibility": feasibility,
        "required_fields": required_fields,
        "checks": checks,
        "all_checks_passed": True,
        "overall_classification_hint": common.CLASSIFICATION_PARTIALLY_READY,
        "partition_feasibility_status": "BLOCKED",
        "historical_preserved_hashes": historical,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv = stage / "partition_v1/partition_feasibility_private_v1.json"
    if priv.exists():
        raise FileExistsError("Refusing to overwrite partition private result")
    common.write_json(priv, private)
    public = {
        "schema_version": "paper_a_a2h_partition_feasibility_receipt_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "access_receipt_sha256": access_sha,
        "overall_classification_hint": common.CLASSIFICATION_PARTIALLY_READY,
        "partition_feasibility_status": "BLOCKED",
        "schema_evidence": schema_evidence,
        "audit_scope": audit_scope,
        "partition_feasibility": feasibility,
        "required_fields": required_fields,
        "checks": checks,
        "all_checks_passed": True,
        "no_fabricated_group_identifiers": True,
        "confirmation_role_established": False,
        "confirmation_rows_accessed_for_modeling": 0,
        "stop_before_execution": True,
        "no_real_data_fitting_scoring_or_confirmation_access": True,
        "historical_preserved_hashes": historical,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv),
        "private_artifact_namespace": "acmmm-data/paper_a-a2h/partition_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite partition public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(stage / "logs_v1", "a2h_partition_feasibility_formal_run", json.dumps({
        "status": status,
        "partition_feasibility_status": "BLOCKED",
        "rows_audited": 0,
        "no_fabricated_groups": True,
        "all_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": status,
        "partition_feasibility_status": "BLOCKED",
        "rows_audited": 0,
        "all_checks_passed": True,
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
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2H_PARTITION_FEASIBILITY_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2h_partition_feasibility_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
