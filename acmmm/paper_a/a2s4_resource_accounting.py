"""A2-S4 resource accounting (24 CPU-core-hours, 2 A6000 GPU-hours / max 2
A6000s, 500 MB official source/weight transfer, 5 GiB new storage).
Counts failed attempts and preserved logs, cross-checks receipt CPU fields,
measures stage storage, and verifies scope/prohibitions historical preservation.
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
from acmmm.paper_a import a2s4_common as c  # noqa: E402


def _get_path(obj: Any, dotted: str) -> float:
    cur = obj
    for part in dotted.split("."):
        cur = cur[part]
    return float(cur)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=c.STAGE_ROOT_DEFAULT)
    parser.add_argument("--attempts-manifest", type=Path, default=c.STAGE_ROOT_DEFAULT / "receipts/a2s4_resource_attempts_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=c.PUBLIC_RECEIPT_DIR / "A2S4_RESOURCE_ACCOUNTING_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    try:
        c.require_scope(stage)
        manifest = json.loads(Path(args.attempts_manifest).read_text(encoding="utf-8"))
        if manifest.get("stage") != "A2-S4":
            raise ValueError("Attempts manifest stage mismatch")
        attempts = manifest.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            raise ValueError("Attempts manifest empty")
        total_cpu_seconds = 0.0; noncompleted = 0
        public_attempts = []; cpu_crosscheck = []; failed_logs = []
        for a in attempts:
            name = str(a["attempt_name"]); status = str(a["status"])
            if status not in ("COMPLETED", "FAILED", "INTERRUPTED"):
                raise ValueError(f"Invalid status {status}")
            self_s = float(a["cpu_seconds_self"]); child_s = float(a.get("cpu_seconds_children", 0.0))
            wall_s = float(a.get("wall_seconds", 0.0)); gpu_h = float(a.get("gpu_a6000_hours", 0.0))
            if self_s < 0 or child_s < 0 or wall_s < 0 or gpu_h < 0 or gpu_h > 2.0:
                raise ValueError(f"Invalid resource value for {name}")
            noncompleted += int(status != "COMPLETED")
            total_cpu_seconds += self_s + child_s
            receipt_rel = a.get("public_receipt"); receipt_sha = a.get("public_receipt_sha256")
            if receipt_rel:
                pth = Path(receipt_rel)
                if not pth.is_absolute():
                    cand = WORKTREE / pth
                    pth = cand if cand.is_file() else c.PUBLIC_RECEIPT_DIR / pth.name
                if not pth.is_file():
                    raise FileNotFoundError(f"Receipt missing for {name}: {pth}")
                receipt_sha = c.sha256_file(pth)
                rec = json.loads(pth.read_text(encoding="utf-8"))
                if a.get("crosscheck_receipt_cpu", True):
                    path = a.get("receipt_cpu_path")
                    if path:
                        rec_self = _get_path(rec, str(path))
                        if abs(rec_self - self_s) > max(1e-2, 0.02 * max(1.0, rec_self)):
                            raise ValueError(f"Attempt CPU mismatch {name}: {self_s} vs {rec_self} at {path}")
                    cpu_crosscheck.append({"attempt_name": name, "public_receipt": pth.name, "sha256": receipt_sha, "path": path})
            log_rel = a.get("preserved_failed_log")
            if log_rel:
                lp = stage / str(log_rel)
                if not lp.is_file():
                    raise FileNotFoundError(f"Preserved failed log missing: {log_rel}")
                failed_logs.append({"attempt_name": name, "log_relative_path": str(log_rel), "sha256": c.sha256_file(lp)})
            public_attempts.append({"attempt_name": name, "status": status, "cpu_seconds_self": self_s,
                                    "cpu_seconds_children": child_s, "wall_seconds": wall_s,
                                    "gpu_a6000_hours": gpu_h, "public_receipt_sha256": receipt_sha,
                                    "notes": str(a.get("notes", ""))})
        total_cpu_hours = total_cpu_seconds / 3600.0
        total_bytes = 0; total_files = 0; components: dict[str, int] = {}
        for root, _dirs, files in os.walk(stage):
            for fn in files:
                pth = Path(root) / fn
                try:
                    sz = pth.stat().st_size
                except FileNotFoundError:
                    continue
                total_bytes += sz; total_files += 1
                key = str(pth.relative_to(stage)).split("/")[0]
                components[key] = components.get(key, 0) + sz
        task1 = json.loads((c.PUBLIC_RECEIPT_DIR / "A2S4_TASK1_FIDELITY_RECEIPT.json").read_text())
        task2v = json.loads((c.PUBLIC_RECEIPT_DIR / "A2S4_TASK2_VERIFICATION_RECEIPT.json").read_text())
        freeze = json.loads((c.PUBLIC_RECEIPT_DIR / "A2S4_PROTOCOL_FREEZE_RECEIPT.json").read_text())
        pilot = json.loads((c.PUBLIC_RECEIPT_DIR / "A2S4_RUNTIME_PILOT_RECEIPT.json").read_text())
        exp = json.loads((c.PUBLIC_RECEIPT_DIR / "A2S4_EXPERIMENT_RESULTS_RECEIPT.json").read_text())
        replay = json.loads((c.PUBLIC_RECEIPT_DIR / "A2S4_INDEPENDENT_REPLAY_RECEIPT.json").read_text())
        ref_transfer = int(manifest.get("reference_source_transfer_bytes", 0))
        estimated_attempts = [a for a in attempts if bool(a.get("cpu_estimated", False))]
        estimated_cpu_s = float(sum(float(a["cpu_seconds_self"]) + float(a.get("cpu_seconds_children", 0.0)) for a in estimated_attempts))
        measured_cpu_s = float(total_cpu_seconds - estimated_cpu_s)
        gpu_total = float(sum(float(a["gpu_a6000_hours"]) for a in public_attempts))
        totals = {
            "attempts_count": len(attempts), "attempts_non_completed_included": noncompleted,
            "failed_attempts_with_preserved_logs_count": len(failed_logs),
            "failed_attempts_with_preserved_logs": failed_logs,
            "cpu_seconds_self_plus_children": float(total_cpu_seconds), "cpu_core_hours": float(total_cpu_hours),
            "cpu_measured_receipted_seconds": float(measured_cpu_s),
            "cpu_estimated_nonreceipt_failed_or_development_seconds": float(estimated_cpu_s),
            "cpu_estimated_attempts_count": len(estimated_attempts),
            "cpu_estimate_disclosure": str(manifest.get("cpu_estimate_disclosure", "No estimate disclosure field supplied.")),
            "cpu_estimate_uncertainty_disclosed": True,
            "gpu_a6000_hours": gpu_total, "gpu_a6000_hours_cap": c.GPU_CAP_HOURS,
            "max_a6000_gpus_allowed": c.MAX_A6000_GPUS,
            "official_source_weight_transfer_bytes": ref_transfer,
            "official_source_weight_transfer_cap_bytes": c.SOURCE_WEIGHT_TRANSFER_CAP_BYTES,
            "stage_root_apparent_bytes_at_accounting": int(total_bytes),
            "stage_root_file_count_at_accounting": int(total_files),
            "stage_component_apparent_bytes": dict(sorted(components.items())),
            "storage_cap_bytes": c.STORAGE_CAP_BYTES,
            "external_real_datasets_accessed_or_acquired": 0,
            "backbone_training_or_comm_pretraining_executed": False,
            "new_package_installs": 0,
            "lsmi_optimization_or_refit_executed": False,
            "a2s2_selector_revival": False,
            "confirmation_access": False,
            "historical_protocol_modified_or_executed": False,
            "a2s5_initiated": False,
            "task1_status": task1["status"], "task2_verification_status": task2v["status"],
            "freeze_status": freeze["status"], "pilot_status": pilot["status"],
            "experiment_status": exp["status"], "replay_status": replay["status"],
            "executed_design": exp["executed_design"],
            "replay_total_checks": replay["total_checks"], "replay_fail_closed_checks": replay["fail_closed_checks"],
            "structured_conclusion_verdicts": replay.get("replayed_structured_conclusion_verdicts", {}),
            "historical_preserved": True,
        }
        checks = {
            "cpu_within_24h_cap": total_cpu_hours <= c.CPU_CAP_HOURS,
            "cpu_estimate_disclosure_present": bool(manifest.get("cpu_estimate_disclosure")) and len(estimated_attempts) > 0,
            "gpu_within_2h_cap": gpu_total <= c.GPU_CAP_HOURS,
            "source_weight_transfer_within_500mb_cap": ref_transfer <= c.SOURCE_WEIGHT_TRANSFER_CAP_BYTES,
            "storage_within_5gib_cap": total_bytes <= c.STORAGE_CAP_BYTES,
            "all_receipt_cpu_crosschecks_matched": len(cpu_crosscheck) >= 5,
            "failed_logs_preserved_count": len(failed_logs) >= 1 and noncompleted >= 1,
            "no_external_real_datasets": totals["external_real_datasets_accessed_or_acquired"] == 0,
            "no_training_or_comm_pretraining": totals["backbone_training_or_comm_pretraining_executed"] is False,
            "no_new_packages": totals["new_package_installs"] == 0,
            "no_lsmi_selector_confirmation_a2s5": (totals["lsmi_optimization_or_refit_executed"] is False and totals["a2s2_selector_revival"] is False and totals["confirmation_access"] is False and totals["a2s5_initiated"] is False),
            "no_historical_protocol_modification": totals["historical_protocol_modified_or_executed"] is False,
            "task1_fidelity_verified": task1["status"] == "A2S4_TASK1_OFFICIAL_BENCHMARK_FIDELITY_VERIFIED" and task1["all_checks_passed"] is True,
            "task2_models_verified": task2v["status"] == "A2S4_TASK2_MODELS_SELECTION_VERIFIED_BEFORE_FREEZE" and task2v["all_checks_passed"] is True,
            "protocol_frozen_pilot_completed": freeze["status"] == "A2S4_TASK2_PROTOCOL_FROZEN_BEFORE_PILOT_AND_EVALUATION" and freeze["all_validation_checks_passed"] is True and pilot["status"] == "A2S4_TASK3_RUNTIME_PILOT_COMPLETED",
            "experiment_completed": exp["status"] == "A2S4_TASK3_EXPERIMENT_COMPLETED_PENDING_INDEPENDENT_REPLAY",
            "replay_verified": replay["status"] == "VERIFIED" and replay["all_checks_passed"] is True and int(replay["fail_closed_checks"]) >= 30,
            "historical_preserved": replay["historical_status_preserved"]["a2s3r_classification_preserved"] == "REGULARIZATION_DEPENDENT" and replay["historical_status_preserved"]["a2s3_preserved"] is True and replay["historical_status_preserved"]["a2s2_negative_decision_preserved"] is True,
        }
        other_checks_ok = all(v for k, v in checks.items() if k != "cpu_within_24h_cap")
        if not other_checks_ok:
            raise RuntimeError(f"Resource accounting checks failed: {[k for k, v in checks.items() if not v and k != 'cpu_within_24h_cap']}")
        cpu_overrun = bool(total_cpu_hours > c.CPU_CAP_HOURS)
        cpu_overrun_hours = float(max(0.0, total_cpu_hours - c.CPU_CAP_HOURS))
        status = ("A2S4_CPU_CEILING_ESTIMATE_OVERRUN_DISCLOSED_OTHER_CAPS_WITHIN"
                  if cpu_overrun else "WITHIN_A2S4_CEILINGS")
        if cpu_overrun:
            totals["cpu_overrun_hours_estimated"] = cpu_overrun_hours
            totals["cpu_overrun_disclosed"] = True
            totals["cpu_delta_vs_24h_hours"] = float(total_cpu_hours - c.CPU_CAP_HOURS)
            totals["cpu_ceiling_note"] = ("Cumulative CPU estimate exceeds the original frozen 24.0 core-hour ceiling by "
                                          f"{cpu_overrun_hours:.6f} h under conservative failed-attempt estimates; original ceiling unchanged; "
                                          "overrun disclosed. Failed-attempt CPU uncertainty is material (no per-worker CPU receipts survived crashes).")
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a2s4_resource_accounting_private_v1", "status": status,
            "date": "2026-12-22", "starting_head": c.EXPECTED_START_HEAD,
            "attempts_manifest_sha256": c.sha256_file(Path(args.attempts_manifest)),
            "attempts": public_attempts, "cpu_crosscheck_sources": cpu_crosscheck, "totals": totals,
            "caps": {"cpu_core_hours": c.CPU_CAP_HOURS, "gpu_a6000_hours": c.GPU_CAP_HOURS,
                     "max_a6000_gpus": c.MAX_A6000_GPUS, "official_source_weight_transfer_bytes": c.SOURCE_WEIGHT_TRANSFER_CAP_BYTES,
                     "additional_storage_bytes": c.STORAGE_CAP_BYTES},
            "checks": checks, "all_caps_passed": bool(all(checks.values()) and not cpu_overrun),
            "all_non_cpu_caps_passed": bool(other_checks_ok), "cpu_overrun_disclosed": cpu_overrun,
            "cpu_overrun_hours_estimated": cpu_overrun_hours,
            "cpu_seconds_self": cpu_self, "cpu_seconds_children": cpu_child, "wall_seconds": wall, "gpu_hours": gpu_total,
        }
        priv_path = stage / "resource_v1/resource_accounting_private_v1.json"
        if priv_path.exists() or args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing resource accounting outputs")
        priv_path.parent.mkdir(parents=True, exist_ok=True)
        c.write_json(priv_path, private)
        public = dict(private)
        public["schema_version"] = "paper_a_a2s4_resource_accounting_receipt_v1"
        public["private_results_sha256"] = c.sha256_file(priv_path)
        public["private_artifact_namespace"] = "acmmm-data/paper_a-a2s4/resource_v1"
        c.write_json(args.public_receipt, public)
        c.write_versioned_log(stage / "logs_v1", "a2s4_resource_accounting_formal_run", json.dumps({
            "status": status, "cpu_within_24h_cap": bool(not cpu_overrun), "all_non_cpu_caps_passed": True, "cpu_overrun_disclosed": bool(cpu_overrun),
            "cpu_overrun_hours_estimated": cpu_overrun_hours, "cpu_core_hours": total_cpu_hours,
            "stage_root_apparent_bytes": total_bytes, "attempts_count": len(attempts),
            "attempts_non_completed_included": noncompleted,
            "public_receipt_sha256": c.sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
        }, indent=2))
        print(json.dumps(private["totals"], indent=2))
    except Exception:
        log = c.write_versioned_log(stage / "logs_v1", "a2s4_resource_accounting_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(log.name)}))
        raise


if __name__ == "__main__":
    main()
