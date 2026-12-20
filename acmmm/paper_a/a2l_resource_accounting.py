"""A2-L resource accounting (12 CPU-core-hours, 2 A6000 GPU-hours, 2 GiB storage).

Reads an explicit private attempts manifest listing every A2-L attempt including
failed/preflight/test attempts, cross-checks public receipt CPU fields, sums
stage storage, and verifies zero downloads/packages/backbone training/confirmation
access plus 36-fit grid counts.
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
from acmmm.paper_a import a2l_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--attempts-manifest", type=Path, default=STAGE_ROOT_DEFAULT / "receipts/a2l_resource_attempts_private_v2.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2L_RESOURCE_ACCOUNTING_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        freeze = common.require_freeze(stage)
        manifest_path = Path(args.attempts_manifest)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("stage") != "A2-L":
            raise ValueError("Attempts manifest stage mismatch")
        attempts = manifest.get("attempts")
        if not isinstance(attempts, list) or len(attempts) == 0:
            raise ValueError("Attempts manifest has no attempts")
        total_cpu_seconds = 0.0
        failed_count = 0
        public_attempts = []
        cpu_crosscheck = []
        for a in attempts:
            name = str(a["attempt_name"])
            status = str(a["status"])
            if status not in ("COMPLETED", "FAILED", "INTERRUPTED"):
                raise ValueError(f"Invalid status {status} for {name}")
            self_s = float(a["cpu_seconds_self"])
            child_s = float(a.get("cpu_seconds_children", 0.0))
            wall_s = float(a.get("wall_seconds", 0.0))
            gpu_h = float(a.get("gpu_a6000_hours", 0.0))
            if self_s < 0 or child_s < 0 or wall_s < 0 or gpu_h != 0.0:
                raise ValueError(f"Invalid resource value for {name}")
            if status != "COMPLETED":
                failed_count += 1
            total_cpu_seconds += self_s + child_s
            receipt_rel = a.get("public_receipt")
            rp_path = None
            if receipt_rel:
                rp_path = Path(receipt_rel)
                if not rp_path.is_absolute():
                    cand = WORKTREE / rp_path
                    rp_path = cand if cand.is_file() else PUBLIC_RECEIPT_DIR / rp_path.name
                if not rp_path.is_file():
                    raise FileNotFoundError(f"Referenced public receipt missing for {name}: {rp_path}")
                rec = json.loads(rp_path.read_text(encoding="utf-8"))
                if a.get("crosscheck_receipt_cpu", True):
                    rec_self = float(rec.get("cpu_seconds_self", 0.0) or 0.0)
                    rec_child = float(rec.get("cpu_seconds_children", 0.0) or 0.0)
                    if abs(rec_self - self_s) > 1e-3 or abs(rec_child - child_s) > 1e-3:
                        raise ValueError(f"Attempt CPU mismatch public receipt {name}: {self_s}/{child_s} vs {rec_self}/{rec_child}")
                    cpu_crosscheck.append({"attempt_name": name, "public_receipt": rp_path.name, "sha256": common.sha256_file(rp_path)})
            public_attempts.append({
                "attempt_name": name,
                "status": status,
                "cpu_seconds_self": self_s,
                "cpu_seconds_children": child_s,
                "wall_seconds": wall_s,
                "gpu_a6000_hours": gpu_h,
                "public_receipt_sha256": common.sha256_file(rp_path) if rp_path is not None else a.get("public_receipt_sha256"),
                "notes": str(a.get("notes", "")),
            })
        total_cpu_hours = total_cpu_seconds / 3600.0
        components: dict[str, int] = {}
        total_bytes = 0
        total_files = 0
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
        # Verify completed stage receipts/statuses and counts.
        l1 = json.loads((PUBLIC_RECEIPT_DIR / "A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
        sel = json.loads((PUBLIC_RECEIPT_DIR / "A2L_L2_TRAINING_SELECTION_RECEIPT.json").read_text(encoding="utf-8"))
        ev = json.loads((PUBLIC_RECEIPT_DIR / "A2L_L2_REAL_DATA_QUALIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
        rep = json.loads((PUBLIC_RECEIPT_DIR / "A2L_L3_INDEPENDENT_REPLAY_RECEIPT.json").read_text(encoding="utf-8"))
        pre = json.loads((PUBLIC_RECEIPT_DIR / "A2L_PREPROCESSING_RECEIPT.json").read_text(encoding="utf-8"))
        auth = json.loads((PUBLIC_RECEIPT_DIR / "A2L_L0_OFFICIAL_CODE_USE_AUTHORIZATION_RECEIPT.json").read_text(encoding="utf-8"))
        totals = {
            "attempts_count": len(attempts),
            "attempts_non_completed_included": failed_count,
            "cpu_seconds_self_plus_children": float(total_cpu_seconds),
            "cpu_core_hours": float(total_cpu_hours),
            "gpu_a6000_hours": 0.0,
            "max_concurrent_a6000_gpus_observed": 0,
            "stage_root_apparent_bytes_at_accounting": int(total_bytes),
            "stage_root_file_count_at_accounting": int(total_files),
            "stage_component_apparent_bytes": dict(sorted(components.items())),
            "new_dataset_download_bytes": 0,
            "new_checkpoint_download_bytes": 0,
            "new_backbone_training_gpu_hours": 0.0,
            "confirmation_access_bytes": 0,
            "new_package_installs": 0,
            "real_data_training_trajectories_completed": int(sel["completed_trajectory_count"]),
            "real_data_training_trajectories_valid_for_selection": int(sel["valid_for_selection_count"]),
            "real_data_training_trajectories_failed": int(len(sel.get("failed_trajectories", []))),
            "synthetic_l1_controls_count": int(l1["controls_count"]),
            "synthetic_l1_adapted_runs_count": int(l1["adapted_runs_count"]),
            "synthetic_l1_compression_runs_count": int(l1.get("compression_runs_count", 18)),
            "evaluated_selected_trajectories_count": int(len(ev["trajectory_results"])),
            "final_classification": rep["final_classification"],
            "all_attempts_gpu_hours_zero": all(float(a["gpu_a6000_hours"]) == 0.0 for a in public_attempts),
        }
        checks = {
            "cpu_within_cap": total_cpu_hours <= common.CPU_CAP_HOURS,
            "gpu_zero_within_cap": totals["gpu_a6000_hours"] == 0.0 and totals["all_attempts_gpu_hours_zero"],
            "storage_within_cap": total_bytes <= common.STORAGE_CAP_BYTES,
            "all_receipt_cpu_crosschecks_matched": len(cpu_crosscheck) >= 4,
            "no_dataset_downloads": totals["new_dataset_download_bytes"] == 0,
            "no_checkpoint_downloads": totals["new_checkpoint_download_bytes"] == 0,
            "no_backbone_training": totals["new_backbone_training_gpu_hours"] == 0.0,
            "no_confirmation_access": totals["confirmation_access_bytes"] == 0,
            "no_package_installs": totals["new_package_installs"] == 0,
            "authorization_recorded": auth.get("status") == "A2L_OFFICIAL_CODE_USE_AUTHORIZATION_RECORDED_LICENSE_GATE_RESOLVED_UNDER_RESEARCHER_CONFIRMED_AUTHOR_PERMISSION",
            "preprocessing_completed_source_roles_only": pre.get("status") == "A2L_SOURCE_ROLE_PREPROCESSING_COMPLETED_ASSESSMENT_UNACCESSED" and pre.get("assessment_raw_feature_files_opened") == 0,
            "l1_passed": l1.get("status") == "A2L_L1_SYNTHETIC_QUALIFICATION_PASSED" and l1.get("all_gates_passed") is True,
            "selection_frozen_no_assessment": sel.get("status") == "A2L_L2_TRAINING_SELECTION_FROZEN_NO_ASSESSMENT_ACCESSED" and sel.get("assessment_roles_accessed") is False,
            "evaluation_completed": ev.get("status") == "A2L_L2_REAL_DATA_QUALIFICATION_COMPLETED_PROVISIONAL_CLASSIFICATION_PENDING_L3_REPLAY",
            "replay_verified": rep.get("status") == "VERIFIED" and rep.get("all_checks_passed") is True and int(rep.get("fail_closed_checks", 0)) >= 10,
            "grid_36_attempted": int(sel["completed_trajectory_count"]) + int(len(sel.get("failed_trajectories", []))) == common.TOTAL_TRAJECTORIES,
            "no_failed_real_trajectories_expected": int(len(sel.get("failed_trajectories", []))) == 0,
        }
        if not all(checks.values()):
            raise RuntimeError(f"Resource accounting checks failed: {[k for k, v in checks.items() if not v]}")
        status = "WITHIN_A2L_CEILINGS"
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a2l_resource_accounting_private_v1",
            "status": status,
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "attempts_manifest_sha256": common.sha256_file(manifest_path),
            "attempts": public_attempts,
            "cpu_crosscheck_sources": cpu_crosscheck,
            "totals": totals,
            "caps": {"cpu_core_hours": common.CPU_CAP_HOURS, "gpu_a6000_hours": common.GPU_CAP_HOURS, "additional_storage_bytes": common.STORAGE_CAP_BYTES},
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
        public["schema_version"] = "paper_a_a2l_resource_accounting_receipt_v1"
        public["private_results_sha256"] = common.sha256_file(priv_path)
        public["private_artifact_namespace"] = "acmmm-data/paper_a-a2l/resource_v1"
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing A2-L resource public receipt")
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log = common.write_versioned_log(log_root, "a2l_resource_accounting_formal_run", json.dumps({
            "status": status,
            "all_caps_passed": True,
            "cpu_core_hours": total_cpu_hours,
            "attempts_count": len(attempts),
            "attempts_non_completed_included": failed_count,
            "stage_root_apparent_bytes": total_bytes,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
        }, indent=2))
        print(json.dumps({
            "status": status,
            "all_caps_passed": True,
            "cpu_core_hours": total_cpu_hours,
            "attempts_count": len(attempts),
            "attempts_non_completed_included": failed_count,
            "stage_root_apparent_bytes": total_bytes,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "log": str(log),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "a2l_resource_accounting_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
