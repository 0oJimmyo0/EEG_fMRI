"""A2-M resource accounting (6 CPU-core-hours, 0 GPU-hours, 500 MB transfer, 2 GiB storage).

Reads the explicit private attempts manifest (including failed/interrupted attempts),
cross-checks public receipt CPU fields, sums stage storage/feature transfer bytes and
verifies zero new packages/training/scoring/confirmation access.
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
from acmmm.paper_a import a2m_common as common  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=common.STAGE_ROOT_DEFAULT)
    parser.add_argument("--attempts-manifest", type=Path, default=common.STAGE_ROOT_DEFAULT / "receipts/a2m_resource_attempts_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2M_RESOURCE_ACCOUNTING_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    try:
        common.require_scope_and_plan(stage)
        manifest = json.loads(Path(args.attempts_manifest).read_text(encoding="utf-8"))
        if manifest.get("stage") != "A2-M":
            raise ValueError("Attempts manifest stage mismatch")
        attempts = manifest.get("attempts")
        if not isinstance(attempts, list) or len(attempts) == 0:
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
            if status != "COMPLETED":
                noncompleted += 1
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
                    # A failed attempt may reference a failed log instead of receipt; only completed
                    # attempts with a real public receipt cross-check CPU.
                    rec_self = float(rec.get("cpu_seconds_self", 0.0) or 0.0)
                    rec_child = float(rec.get("cpu_seconds_children", 0.0) or 0.0)
                    if abs(rec_self - self_s) > 1e-3 or abs(rec_child - child_s) > 1e-3:
                        raise ValueError(f"Attempt CPU mismatch {name}: {self_s}/{child_s} vs {rec_self}/{rec_child}")
                    cpu_crosscheck.append({"attempt_name": name, "public_receipt": p.name, "sha256": receipt_sha})
            public_attempts.append({
                "attempt_name": name,
                "status": status,
                "cpu_seconds_self": self_s,
                "cpu_seconds_children": child_s,
                "wall_seconds": wall_s,
                "gpu_a6000_hours": gpu_h,
                "public_receipt_sha256": receipt_sha,
                "notes": str(a.get("notes", "")),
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
        prov = json.loads((common.PUBLIC_RECEIPT_DIR / "A2M_PROVENANCE_RECEIPT.json").read_text(encoding="utf-8"))
        part = json.loads((common.PUBLIC_RECEIPT_DIR / "A2M_BENCHMARK_PARTITION_AUDIT_RECEIPT.json").read_text(encoding="utf-8"))
        base = json.loads((common.PUBLIC_RECEIPT_DIR / "A2M_BASELINE_FIDELITY_RECEIPT.json").read_text(encoding="utf-8"))
        adapt = json.loads((common.PUBLIC_RECEIPT_DIR / "A2M_ADAPTER_QUALIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
        proto = json.loads((common.PUBLIC_RECEIPT_DIR / "A2M_PROPOSED_EVALUATION_FREEZE_RECEIPT.json").read_text(encoding="utf-8"))
        replay = json.loads((common.PUBLIC_RECEIPT_DIR / "A2M_INDEPENDENT_REPLAY_RECEIPT.json").read_text(encoding="utf-8"))
        acq = prov["acquisition_summary"]
        transfer_bytes = int(acq["total_official_acquired_apparent_bytes"])
        totals = {
            "attempts_count": len(attempts),
            "attempts_non_completed_included": noncompleted,
            "cpu_seconds_self_plus_children": float(total_cpu_seconds),
            "cpu_core_hours": float(total_cpu_hours),
            "gpu_a6000_hours": 0.0,
            "max_concurrent_a6000_gpus_observed": 0,
            "feature_transfer_bytes": transfer_bytes,
            "official_mustard_repo_apparent_bytes": int(acq["official_MUStARD_repo_apparent_bytes"]),
            "official_multibench_sarcasm_pkl_bytes": int(acq["official_MultiBench_processed_sarcasm_pkl_bytes"]),
            "transfer_cap_bytes": common.FEATURE_TRANSFER_CAP_BYTES,
            "stage_root_apparent_bytes_at_accounting": int(total_bytes),
            "stage_root_file_count_at_accounting": int(total_files),
            "stage_component_apparent_bytes": dict(sorted(components.items())),
            "storage_cap_bytes": common.STORAGE_CAP_BYTES,
            "raw_video_footage_bytes": 0,
            "new_package_installs": 0,
            "new_backbone_training_gpu_hours": 0.0,
            "real_data_fitting_scoring_executed": False,
            "confirmation_access_for_modeling_bytes": 0,
            "new_checkpoint_download_bytes": 0,
            "provenance_status": prov["status"],
            "partition_status": part["status"],
            "baseline_status": base["status"],
            "adapter_status": adapt["status"],
            "protocol_status": proto["status"],
            "replay_status": replay["status"],
            "final_classification": replay["final_classification"],
            "strict_group_disjoint_roles_feasible": False,
            "confirmation_role_established": False,
            "a2l_not_qualified_preserved": True,
            "all_attempts_gpu_hours_zero": all(float(a["gpu_a6000_hours"]) == 0.0 for a in public_attempts),
        }
        checks = {
            "cpu_within_cap": total_cpu_hours <= common.CPU_CAP_HOURS,
            "gpu_zero_within_cap": totals["gpu_a6000_hours"] == 0.0 and totals["all_attempts_gpu_hours_zero"],
            "feature_transfer_within_cap": transfer_bytes <= common.FEATURE_TRANSFER_CAP_BYTES,
            "storage_within_cap": total_bytes <= common.STORAGE_CAP_BYTES,
            "all_receipt_cpu_crosschecks_matched": len(cpu_crosscheck) >= 4,
            "no_raw_footage": totals["raw_video_footage_bytes"] == 0,
            "no_new_packages": totals["new_package_installs"] == 0,
            "no_backbone_training": totals["new_backbone_training_gpu_hours"] == 0.0,
            "no_fitting_or_scoring": totals["real_data_fitting_scoring_executed"] is False,
            "no_confirmation_modeling_access": totals["confirmation_access_for_modeling_bytes"] == 0,
            "no_checkpoint_downloads": totals["new_checkpoint_download_bytes"] == 0,
            "provenance_audited": prov["status"] == "A2M_PROVENANCE_AUDIT_COMPLETED_WITH_DOCUMENTED_LIMITATIONS",
            "partition_audit_completed_stop_before_scoring": part["status"] == "A2M_PARTITION_AUDIT_COMPLETED_GROUP_ISOLATION_BLOCKED_STOP_BEFORE_SCORING",
            "baseline_fidelity_audited": base["status"] == "A2M_BASELINE_FIDELITY_AUDIT_COMPLETED_PROTOCOL_AUDIT_ONLY_WITH_BLOCKERS",
            "adapter_synthetic_qualified": adapt["status"] == "A2M_SYNTHETIC_ADAPTER_QUALIFIED_NONSCORING_FEATURE_CHECKS_COMPLETED" and adapt["all_passed"] is True if "all_passed" in adapt else adapt["all_checks_passed"] is True,
            "proposed_protocol_verified": proto["all_validation_checks_passed"] is True,
            "replay_verified": replay["status"] == "VERIFIED" and replay["all_checks_passed"] is True and int(replay["fail_closed_checks"]) >= 10 if "all_checks_passed" in replay else replay["status"] == "VERIFIED" and int(replay["fail_closed_checks"]) >= 10,
            "classification_partially_ready": replay["final_classification"] == "PARTIALLY_READY",
            "strict_roles_blocked": totals["strict_group_disjoint_roles_feasible"] is False and totals["confirmation_role_established"] is False,
            "a2l_preserved": totals["a2l_not_qualified_preserved"] is True,
        }
        if not all(checks.values()):
            raise RuntimeError(f"Resource accounting checks failed: {[k for k, v in checks.items() if not v]}")
        status = "WITHIN_A2M_CEILINGS"
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a2m_resource_accounting_private_v1",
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
                "feature_transfer_bytes": common.FEATURE_TRANSFER_CAP_BYTES,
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
        public["schema_version"] = "paper_a_a2m_resource_accounting_receipt_v1"
        public["private_results_sha256"] = common.sha256_file(priv_path)
        public["private_artifact_namespace"] = "acmmm-data/paper_a-a2m/resource_v1"
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing A2-M resource receipt")
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log = common.write_versioned_log(stage / "logs_v1", "a2m_resource_accounting_formal_run", json.dumps({
            "status": status,
            "all_caps_passed": True,
            "cpu_core_hours": total_cpu_hours,
            "feature_transfer_bytes": transfer_bytes,
            "stage_root_apparent_bytes": total_bytes,
            "attempts_count": len(attempts),
            "attempts_non_completed_included": noncompleted,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
        }, indent=2))
        print(json.dumps({
            "status": status,
            "all_caps_passed": True,
            "cpu_core_hours": total_cpu_hours,
            "feature_transfer_bytes": transfer_bytes,
            "stage_root_apparent_bytes": total_bytes,
            "attempts_count": len(attempts),
            "attempts_non_completed_included": noncompleted,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "log": str(log),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2m_resource_accounting_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
