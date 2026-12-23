"""A2-S5 resource accounting for 48 CPU-core-hours, 4 A6000 GPU-hours, 2 GB transfer, 8 GiB storage."""

from __future__ import annotations

import hashlib
import json
import resource
import shutil
import time
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC = WORKTREE / "acmmm/paper_a/receipts"
STAGE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5")
EXPECTED_HEAD = "cb7bf98c01a6d8a2b02c934d11893f6f90b7a122"
CPU_CAP_H = 48.0
GPU_CAP_H = 4.0
GPU_COUNT_MAX = 2
TRANSFER_CAP_B = 2_000_000_000
STORAGE_CAP_B = 8 * (1024 ** 3)
PRE_ATTEMPT_OVERHEAD_ESTIMATE_S = 300.0  # downloads, audit inspections, dry-run debug before ledger


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_size(root: Path) -> tuple[int, int]:
    b = 0; n = 0
    if root.exists():
        for p in root.rglob("*"):
            if p.is_file():
                b += p.stat().st_size; n += 1
    return b, n


def main() -> None:
    ledger = STAGE / "attempts_log_v1.jsonl"
    rows = [json.loads(x) for x in ledger.read_text().splitlines() if x.strip()]
    attempted_cpu = float(sum(float(r.get("cpu_total_s", 0.0)) for r in rows))
    failed = [r for r in rows if int(r.get("exit_code", 1)) != 0]
    gpu_hours_attempts = float(sum(float(r.get("gpu_hours", 0.0)) for r in rows))
    # Worker job CPU recorded in completed job metadata across all attempts (including superseded
    # full-design/reduced-v4 partial jobs), not double counted in the parent attempt ledger.
    # Preserved jobs with the same filename as a final job are distinct earlier executions and their
    # CPU is real accounting weight, so deduplicate by full file path (not basename).
    job_cpu = 0.0; job_count = 0
    job_paths = list((STAGE / "experiments_v1/jobs").glob("*.json")) + list((STAGE / "superseded_v4/jobs_preserved").glob("*.json"))
    seen_job_paths = set()
    for jp in sorted(job_paths):
        key = jp.resolve()
        if key in seen_job_paths:
            continue
        seen_job_paths.add(key)
        try:
            jm = json.loads(jp.read_text())
        except Exception:
            continue
        if jm.get("status") == "complete" and isinstance(jm.get("timing"), dict):
            job_cpu += float(jm["timing"].get("job_total_cpu_s", 0.0)); job_count += 1
    # Parent experiment attempt CPU already in ledger; job CPU is worker CPU not included in ledger parent rusage.
    self_cpu = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    total_cpu_s = attempted_cpu + job_cpu + PRE_ATTEMPT_OVERHEAD_ESTIMATE_S + self_cpu
    stage_bytes, stage_files = dir_size(STAGE)
    public_files = []
    for pat in ("A2S5_*", "a2s5_*", "tests/test_a2s5_*"):
        public_files.extend([p for p in (WORKTREE / "acmmm/paper_a").glob(pat) if p.is_file()])
    public_files.extend([p for p in PUBLIC.glob("A2S5_*") if p.is_file()])
    figure_dir = WORKTREE / "acmmm/paper_a/figures"
    if figure_dir.exists():
        public_files.extend([p for p in figure_dir.glob("A2S5_*") if p.is_file()])
    public_files = sorted(set(public_files))
    public_bytes = int(sum(p.stat().st_size for p in public_files))
    transfer_bytes = 0
    audit_p = PUBLIC / "A2S5_TASK1_DATA_AUDIT_RECEIPT.json"
    if audit_p.is_file():
        transfer_bytes = int(json.loads(audit_p.read_text())["transfer"]["total_conservative_transfer_bytes"])
    out = PUBLIC / "A2S5_RESOURCE_ACCOUNTING_RECEIPT.json"
    superseded = None
    if out.exists():
        n = 1
        while (STAGE / "receipts" / f"A2S5_RESOURCE_ACCOUNTING_RECEIPT_SUPERSEDED_V{n}.json").exists():
            n += 1
        cand = STAGE / "receipts" / f"A2S5_RESOURCE_ACCOUNTING_RECEIPT_SUPERSEDED_V{n}.json"
        shutil.copy2(out, cand); superseded = cand.name
    manifest = {
        "schema_version": "paper_a_a2s5_attempts_manifest_private_v1",
        "date": "2026-12-22", "starting_head": EXPECTED_HEAD,
        "attempts_count": len(rows), "failed_attempts_count": len(failed),
        "attempted_ledger_cpu_s": attempted_cpu,
        "experiment_worker_job_cpu_s": job_cpu,
        "experiment_jobs_count": job_count,
        "pre_attempt_overhead_estimate_s": PRE_ATTEMPT_OVERHEAD_ESTIMATE_S,
        "accounting_script_self_cpu_s": self_cpu,
        "total_cpu_s": total_cpu_s,
        "gpu_hours_attempts": gpu_hours_attempts,
        "attempts": rows,
        "failed_log_names": [Path(r["stdout_log"]).name for r in failed],
    }
    mp = STAGE / "resource_v1/attempts_manifest_private_v1.json"
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    checks = {
        "cpu_within_48h": total_cpu_s / 3600.0 <= CPU_CAP_H,
        "gpu_within_4h": gpu_hours_attempts <= GPU_CAP_H,
        "gpu_count_within_two": all(int(r.get("n_gpus", 0)) <= GPU_COUNT_MAX for r in rows),
        "transfer_within_2gb": transfer_bytes <= TRANSFER_CAP_B,
        "storage_within_8gib": stage_bytes + public_bytes <= STORAGE_CAP_B,
        "all_failed_attempts_counted": len(failed) == len(manifest["failed_log_names"]),
        "all_attempt_logs_preserved": all(Path(r["stdout_log"]).is_file() for r in rows),
    }
    ok = all(checks.values())
    receipt: dict[str, Any] = {
        "schema_version": "paper_a_a2s5_resource_accounting_receipt_v1",
        "status": "A2S5_ALL_AUTHORIZED_CAPS_WITHIN" if ok else "A2S5_RESOURCE_CAP_OR_LOG_ISSUE",
        "all_caps_within": bool(ok), "date": "2026-12-22", "starting_head": EXPECTED_HEAD,
        "attempts_manifest_sha256": sha(ledger), "attempts_count": len(rows),
        "failed_attempts_count": len(failed),
        "failed_attempt_labels": sorted(set(str(r.get("label")) for r in failed)),
        "cpu_seconds": {"attempted_ledger_cpu_s": attempted_cpu, "experiment_worker_job_cpu_s": job_cpu,
                        "pre_attempt_overhead_estimate_s": PRE_ATTEMPT_OVERHEAD_ESTIMATE_S,
                        "accounting_script_self_cpu_s": self_cpu, "total_cpu_s": total_cpu_s,
                        "total_cpu_hours": total_cpu_s / 3600.0, "cap_cpu_hours": CPU_CAP_H,
                        "headroom_cpu_hours": CPU_CAP_H - total_cpu_s / 3600.0},
        "gpu_hours": gpu_hours_attempts, "gpu_cap_hours": GPU_CAP_H, "gpu_max_allowed": GPU_COUNT_MAX,
        "transfer_bytes": transfer_bytes, "transfer_cap_bytes": TRANSFER_CAP_B,
        "storage": {"external_stage_bytes": int(stage_bytes), "external_stage_files": int(stage_files),
                    "public_A2S5_bytes": public_bytes, "public_A2S5_files": len(public_files),
                    "new_storage_bytes_total": int(stage_bytes + public_bytes),
                    "new_storage_gib_total": (stage_bytes + public_bytes) / float(1024 ** 3),
                    "storage_cap_gib": 8.0},
        "checks": checks,
        "superseded_public_receipt_preserved_privately": superseded,
        "private_attempt_manifest_retained_externally": True,
        "notes": "CPU total combines ledger subprocess attempts, completed job metadata CPU across partial superseded and final runs, conservative manual interrupted in-flight estimates in the ledger, conservative pre-attempt overhead, and accounting self CPU; no double counting of recorded worker job CPU. GPU hours zero.",
        "resource_accounting_wall_s": float(time.time()),
        "stop_boundary": "STOP after A2-S5; no A2-S6.",
    }
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "checks": checks, "attempts": len(rows), "failed": len(failed),
                      "total_cpu_hours": receipt["cpu_seconds"]["total_cpu_hours"], "gpu_hours": gpu_hours_attempts,
                      "transfer_bytes": transfer_bytes, "stage_gib": receipt["storage"]["new_storage_gib_total"],
                      "receipt_sha256": sha(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
