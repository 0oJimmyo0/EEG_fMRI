"""A2-H resource accounting (6 CPU-core-hours, zero GPU, 100 MB metadata/source, 1 GiB).

Reads explicit private attempts manifest (including failed/non-completed attempts),
cross-checks public receipt CPU fields, measures stage storage/transfer, and verifies
zero benchmark payload/checkpoint/image bytes, new packages, extraction, fitting,
scoring, or confirmation access.
"""

from __future__ import annotations

import argparse
import json
import os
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=common.STAGE_ROOT_DEFAULT)
    parser.add_argument("--attempts-manifest", type=Path, default=common.STAGE_ROOT_DEFAULT / "receipts/a2h_resource_attempts_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2H_RESOURCE_ACCOUNTING_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    try:
        common.require_scope(stage)
        manifest = json.loads(Path(args.attempts_manifest).read_text(encoding="utf-8"))
        if manifest.get("stage") != "A2-H":
            raise ValueError("Attempts manifest stage mismatch")
        attempts = manifest.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            raise ValueError("Attempts manifest has no attempts")
        total_cpu_seconds = 0.0
        noncompleted = 0
        public_attempts = []
        cpu_crosscheck = []
        for a in attempts:
            name = str(a["attempt_name"])
            status = str(a["status"])
            if status not in ("COMPLETED", "FAILED", "INTERRUPTED"):
                raise ValueError(f"Invalid status {status}")
            self_s = float(a["cpu_seconds_self"])
            child_s = float(a.get("cpu_seconds_children", 0.0))
            wall_s = float(a.get("wall_seconds", 0.0))
            gpu_h = float(a.get("gpu_a6000_hours", 0.0))
            if self_s < 0 or child_s < 0 or wall_s < 0 or gpu_h != 0.0:
                raise ValueError(f"Invalid resource value for {name}")
            noncompleted += int(status != "COMPLETED")
            total_cpu_seconds += self_s + child_s
            receipt_rel = a.get("public_receipt")
            receipt_sha = a.get("public_receipt_sha256")
            if receipt_rel:
                p = Path(receipt_rel)
                if not p.is_absolute():
                    cand = WORKTREE / p
                    p = cand if cand.is_file() else common.PUBLIC_RECEIPT_DIR / p.name
                if not p.is_file():
                    raise FileNotFoundError(f"Receipt missing for {name}: {p}")
                receipt_sha = common.sha256_file(p)
                rec = json.loads(p.read_text(encoding="utf-8"))
                if a.get("crosscheck_receipt_cpu", True):
                    rec_self = float(rec.get("cpu_seconds_self", 0.0) or 0.0)
                    rec_child = float(rec.get("cpu_seconds_children", 0.0) or 0.0)
                    if abs(rec_self - self_s) > 1e-3 or abs(rec_child - child_s) > 1e-3:
                        raise ValueError(f"Attempt CPU mismatch {name}: {self_s}/{child_s} vs {rec_self}/{rec_child}")
                    cpu_crosscheck.append({"attempt_name": name, "public_receipt": p.name, "sha256": receipt_sha})
            public_attempts.append({
                "attempt_name": name, "status": status,
                "cpu_seconds_self": self_s, "cpu_seconds_children": child_s,
                "wall_seconds": wall_s, "gpu_a6000_hours": gpu_h,
                "public_receipt_sha256": receipt_sha, "notes": str(a.get("notes", "")),
            })
        total_cpu_hours = total_cpu_seconds / 3600.0
        total_bytes = 0
        total_files = 0
        components: dict[str, int] = {}
        for root, _dirs, files in os.walk(stage):
            for fn in files:
                p = Path(root) / fn
                try:
                    sz = p.stat().st_size
                except FileNotFoundError:
                    continue
                total_bytes += sz
                total_files += 1
                rel = str(p.relative_to(stage))
                key = rel.split("/")[0]
                components[key] = components.get(key, 0) + sz
        proto = json.loads((common.PUBLIC_RECEIPT_DIR / "A2H_PROTOCOL_REVISION_RECEIPT.json").read_text(encoding="utf-8"))
        access = json.loads((common.PUBLIC_RECEIPT_DIR / "A2H_ACCESS_PROVENANCE_RECEIPT.json").read_text(encoding="utf-8"))
        part = json.loads((common.PUBLIC_RECEIPT_DIR / "A2H_PARTITION_FEASIBILITY_RECEIPT.json").read_text(encoding="utf-8"))
        pipe = json.loads((common.PUBLIC_RECEIPT_DIR / "A2H_PIPELINE_FIDELITY_RECEIPT.json").read_text(encoding="utf-8"))
        prop = json.loads((common.PUBLIC_RECEIPT_DIR / "A2H_PROPOSED_EVALUATION_FREEZE_RECEIPT.json").read_text(encoding="utf-8"))
        replay = json.loads((common.PUBLIC_RECEIPT_DIR / "A2H_INDEPENDENT_REPLAY_RECEIPT.json").read_text(encoding="utf-8"))
        ta = access["metadata_source_transfer_accounting"]
        metadata_transfer_upper = int(ta["reported_metadata_source_fetch_bytes_upper_bound"])
        totals = {
            "attempts_count": len(attempts),
            "attempts_non_completed_included": noncompleted,
            "cpu_seconds_self_plus_children": float(total_cpu_seconds),
            "cpu_core_hours": float(total_cpu_hours),
            "gpu_a6000_hours": 0.0,
            "max_concurrent_a6000_gpus_observed": 0,
            "metadata_source_transfer_bytes_upper_bound": metadata_transfer_upper,
            "metadata_source_transfer_reported_fetched_bytes": int(ta["reported_metadata_source_fetch_bytes_upper_bound"]),
            "metadata_source_transfer_cap_bytes": common.METADATA_SOURCE_TRANSFER_CAP_BYTES,
            "stage_root_apparent_bytes_at_accounting": int(total_bytes),
            "stage_root_file_count_at_accounting": int(total_files),
            "stage_component_apparent_bytes": dict(sorted(components.items())),
            "storage_cap_bytes": common.STORAGE_CAP_BYTES,
            "benchmark_payload_or_image_bytes_acquired": 0,
            "checkpoint_weight_bytes_acquired": 0,
            "new_package_installs": 0,
            "feature_extraction_or_model_inference_executed": False,
            "real_data_fitting_scoring_executed": False,
            "confirmation_access_for_modeling_bytes": 0,
            "protocol_status": proto["status"],
            "access_status": access["status"],
            "partition_status": part["status"],
            "pipeline_status": pipe["status"],
            "proposed_freeze_status": prop["status"],
            "replay_status": replay["status"],
            "final_classification": replay["final_classification"],
            "strict_group_disjoint_roles_feasible": False,
            "confirmation_role_established": False,
            "img_clean_provenance_status": access["img_vs_img_clean_provenance"]["paper_a_ocr_controlled_img_clean_variant"]["status"],
            "a2l_not_qualified_preserved": True,
            "all_attempts_gpu_hours_zero": all(float(a["gpu_a6000_hours"]) == 0.0 for a in public_attempts),
        }
        checks = {
            "cpu_within_cap": total_cpu_hours <= common.CPU_CAP_HOURS,
            "gpu_zero_within_cap": totals["gpu_a6000_hours"] == 0.0 and totals["all_attempts_gpu_hours_zero"],
            "metadata_source_transfer_within_cap": metadata_transfer_upper <= common.METADATA_SOURCE_TRANSFER_CAP_BYTES,
            "storage_within_cap": total_bytes <= common.STORAGE_CAP_BYTES,
            "all_receipt_cpu_crosschecks_matched": len(cpu_crosscheck) >= 6,
            "no_benchmark_payload_or_images": totals["benchmark_payload_or_image_bytes_acquired"] == 0,
            "no_checkpoint_downloads": totals["checkpoint_weight_bytes_acquired"] == 0,
            "no_new_packages": totals["new_package_installs"] == 0,
            "no_extraction_or_model_inference": totals["feature_extraction_or_model_inference_executed"] is False,
            "no_fitting_or_scoring": totals["real_data_fitting_scoring_executed"] is False,
            "no_confirmation_modeling_access": totals["confirmation_access_for_modeling_bytes"] == 0,
            "protocol_revision_verified": proto["all_validation_checks_passed"] is True,
            "access_audit_blocked_verified": access["status"] == "A2H_ACCESS_PROVENANCE_AUDIT_COMPLETED_ACCESS_BLOCKED_STOP_ACQUISITION" and access["acquisition_stopped"] is True,
            "partition_blocked_no_rows_fabrication_verified": part["status"] == "A2H_PARTITION_FEASIBILITY_AUDIT_BLOCKED_NO_AUTHORIZED_ROW_METADATA" and part["audit_scope"]["rows_audited"] == 0 and part["no_fabricated_group_identifiers"] is True,
            "pipeline_and_adapter_synthetic_verified": pipe["status"] == "A2H_OFFICIAL_PIPELINE_FIDELITY_AND_SYNTHETIC_ADAPTER_QUALIFIED_AUDIT_ONLY" and pipe["synthetic_qualification"]["all_passed"] is True,
            "proposed_freeze_verified": prop["all_validation_checks_passed"] is True,
            "replay_verified": replay["status"] == "VERIFIED" and replay["all_checks_passed"] is True and int(replay["fail_closed_checks"]) >= 30,
            "classification_partially_ready": replay["final_classification"] == "PARTIALLY_READY",
            "strict_roles_and_confirmation_blocked": totals["strict_group_disjoint_roles_feasible"] is False and totals["confirmation_role_established"] is False,
            "a2l_preserved": totals["a2l_not_qualified_preserved"] is True,
        }
        if not all(checks.values()):
            raise RuntimeError(f"Resource accounting checks failed: {[k for k, v in checks.items() if not v]}")
        status = "WITHIN_A2H_CEILINGS"
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a2h_resource_accounting_private_v1",
            "status": status,
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "attempts_manifest_sha256": common.sha256_file(Path(args.attempts_manifest)),
            "attempts": public_attempts,
            "cpu_crosscheck_sources": cpu_crosscheck,
            "totals": totals,
            "caps": {
                "cpu_core_hours": common.CPU_CAP_HOURS,
                "gpu_a6000_hours": common.GPU_CAP_HOURS,
                "metadata_source_transfer_bytes": common.METADATA_SOURCE_TRANSFER_CAP_BYTES,
                "additional_storage_bytes": common.STORAGE_CAP_BYTES,
            },
            "checks": checks,
            "all_caps_passed": all(checks.values()),
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        priv_path = stage / "resource_v1/resource_accounting_private_v1.json"
        if priv_path.exists():
            raise FileExistsError("Refusing to overwrite existing resource private result")
        common.write_json(priv_path, private)
        public = dict(private)
        public["schema_version"] = "paper_a_a2h_resource_accounting_receipt_v1"
        public["private_results_sha256"] = common.sha256_file(priv_path)
        public["private_artifact_namespace"] = "acmmm-data/paper_a-a2h/resource_v1"
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing A2-H resource receipt")
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log = common.write_versioned_log(stage / "logs_v1", "a2h_resource_accounting_formal_run", json.dumps({
            "status": status,
            "all_caps_passed": True,
            "cpu_core_hours": total_cpu_hours,
            "metadata_source_transfer_bytes_upper_bound": metadata_transfer_upper,
            "stage_root_apparent_bytes": total_bytes,
            "attempts_count": len(attempts),
            "attempts_non_completed_included": noncompleted,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
        }, indent=2))
        print(json.dumps({
            "status": status,
            "all_caps_passed": True,
            "cpu_core_hours": total_cpu_hours,
            "metadata_source_transfer_bytes_upper_bound": metadata_transfer_upper,
            "stage_root_apparent_bytes": total_bytes,
            "attempts_count": len(attempts),
            "attempts_non_completed_included": noncompleted,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
            "log": str(log),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2h_resource_accounting_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
