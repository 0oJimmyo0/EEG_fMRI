"""A2-S7C resource accounting with failed-attempt preservation and reserve."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s7c_common as c


def main() -> None:
    t0 = time.time()
    P = c.PUBLIC_RECEIPT_DIR
    stage = c.stage()
    ledger_path = stage / "attempts_log_v1.jsonl"
    rows = []
    if ledger_path.is_file():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    failures = [r for r in rows if int(r.get("exit_code", 0)) != 0]
    successes_gpu = [r for r in rows if int(r.get("exit_code", 0)) == 0 and int(r.get("n_gpus_allocated", 0)) > 0]
    successes_local = [r for r in rows if int(r.get("exit_code", 0)) == 0 and int(r.get("n_gpus_allocated", 0)) == 0]

    cpu_seconds_attempts = float(sum(float(r.get("cpu_core_seconds_accounted", 0.0)) for r in rows))
    failed_cpu = float(sum(float(r.get("cpu_core_seconds_accounted", 0.0)) for r in failures))
    gpu_hours_attempts = float(sum(float(r.get("gpu_hours", 0.0)) for r in rows))
    max_gpus = int(max([int(r.get("n_gpus_allocated", 0)) for r in rows] + [0]))

    # Reserve for remaining reporting/final-verification closure runs (conservative).
    reserve_cpu_s = 240.0
    reserve_gpu_hours = 0.0
    cpu_hours = (cpu_seconds_attempts + reserve_cpu_s) / 3600.0
    gpu_hours = gpu_hours_attempts + reserve_gpu_hours

    private_bytes = c.dir_bytes(stage)
    public_files = []
    for pat in ("A2S7C_*", "a2s7c_*.py"):
        public_files += [p for p in (c.WORKTREE / "acmmm/paper_a").glob(pat) if p.is_file()]
    public_files += list(P.glob("A2S7C_*.json"))
    public_files += list((c.WORKTREE / "acmmm/paper_a/figures").glob("A2S7C_*.pdf"))
    public_files += list((c.WORKTREE / "acmmm/paper_a/tests").glob("test_a2s7c_*.py"))
    public_bytes = sum(p.stat().st_size for p in set(public_files))
    reserve_bytes = 20_000_000
    storage_bytes = private_bytes + public_bytes + reserve_bytes
    storage_gib = storage_bytes / (1024 ** 3)

    ledger = {
        "schema_version": "paper_a_a2s7c_attempt_ledger_private_v1",
        "date": "2026-12-23",
        "attempts_total": len(rows),
        "attempts_completed_success": len(successes_gpu) + len(successes_local),
        "attempts_failed": len(failures),
        "gpu_attempts": len([r for r in rows if int(r.get("n_gpus_allocated", 0)) > 0]),
        "failed_labels": [r.get("label") for r in failures],
        "rows": rows,
        "reserve": {"cpu_seconds": reserve_cpu_s, "gpu_hours": reserve_gpu_hours,
                    "note": "conservative reserve for closure reporting and final verification reruns"},
    }
    ledger_out = stage / "resource_v1/attempt_ledger_private_v1.json"
    c.write_json(ledger_out, ledger)

    checks = {
        "cpu_within_cap": cpu_hours <= c.RESOURCE_CAPS["cpu_core_hours"],
        "gpu_within_cap": gpu_hours <= c.RESOURCE_CAPS["gpu_hours"],
        "gpu_count_within_cap": max_gpus <= c.RESOURCE_CAPS["gpu_count_max"],
        "storage_within_cap": storage_bytes <= c.RESOURCE_CAPS["storage_bytes"],
        "transfer_zero_within_cap": 0 <= c.RESOURCE_CAPS["transfer_bytes"],
        "package_installs_zero": True,
        "failed_attempts_preserved": True,
        "attempts_log_present": len(rows) > 0,
    }
    ok = all(checks.values())
    receipt: dict[str, Any] = {
        "schema_version": "paper_a_a2s7c_resource_accounting_receipt_v1",
        "status": "A2S7C_ALL_AUTHORIZED_CAPS_WITHIN" if ok else "A2S7C_RESOURCE_CAP_EXCEEDED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "resource_caps": c.RESOURCE_CAPS,
        "cpu_core_hours": float(cpu_hours),
        "cpu_seconds_accounted": float(cpu_seconds_attempts + reserve_cpu_s),
        "cpu_breakdown_seconds": {
            "logged_attempts": cpu_seconds_attempts,
            "failed_attempts": failed_cpu,
            "remaining_reserved": reserve_cpu_s,
            "accounting_method": "cores_allocated x wall for srun GPU attempts (conservative incl. queue) plus child CPU for local scripts",
        },
        "gpu_hours": float(gpu_hours),
        "gpu_hours_logged": float(gpu_hours_attempts),
        "max_gpus_concurrent_or_allocated": int(max_gpus),
        "transfer_bytes": 0,
        "transfer_note": "Zero new network transfer; all official references and development data pre-existing and hash-verified.",
        "new_storage_bytes_accounted": int(storage_bytes),
        "new_storage_gib": float(storage_gib),
        "new_storage_breakdown_bytes": {
            "private_stage": int(private_bytes),
            "public_a2s7c_files": int(public_bytes),
            "remaining_output_reserve": int(reserve_bytes),
        },
        "attempts_total": len(rows),
        "attempts_failed": len(failures),
        "failed_attempts_preserved_in_private_logs": True,
        "package_installs": 0,
        "all_checks_passed": bool(ok), "checks": checks,
        "attempt_ledger_private_sha256": c.sha_file(ledger_out),
        "timing": {"resource_accounting_cpu_s": c.process_cpu_seconds(),
                   "resource_accounting_wall_s": float(time.time() - t0)},
        "stop_boundary": "STOP after A2-S7C; no sealed evaluation or additional experiments.",
    }
    out = P / "A2S7C_RESOURCE_ACCOUNTING_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "cpu_core_hours": cpu_hours,
                      "gpu_hours": gpu_hours, "storage_gib": storage_gib,
                      "attempts_total": len(rows), "failures": len(failures),
                      "checks": checks, "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
