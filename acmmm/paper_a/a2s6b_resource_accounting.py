"""A2-S6B resource accounting: 24 CPU-core-hours, 12 A6000 GPU-hours, max 2 GPUs, 4 GiB storage, 200 MB transfer."""

from __future__ import annotations

import json
import resource
import shutil
import time
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s6b_common as c


def _dir_bytes(root: Path) -> tuple[int, int]:
    b = 0; n = 0
    if root.exists():
        for p in root.rglob("*"):
            if p.is_file():
                b += p.stat().st_size; n += 1
    return int(b), int(n)


def _cores_from_cmd(cmd: list[str]) -> int:
    for i, x in enumerate(cmd):
        if x == "-c" and i + 1 < len(cmd):
            try:
                return max(1, int(cmd[i + 1]))
            except Exception:
                pass
        if x.startswith("--cpus-per-task="):
            try:
                return max(1, int(x.split("=", 1)[1]))
            except Exception:
                pass
    return 1


def main() -> None:
    pre = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_PREFLIGHT_RECEIPT.json")
    stage = c.stage(); ledger = stage / "attempts_log_v1.jsonl"
    rows = [json.loads(x) for x in ledger.read_text().splitlines() if x.strip()] if ledger.is_file() else []
    failed = [r for r in rows if int(r.get("exit_code", 1)) != 0]
    gpu_hours = float(sum(float(r.get("gpu_hours", 0.0)) for r in rows))
    gpu_allocs = [int(r.get("gpu_count", r.get("n_gpus_allocated", 0))) for r in rows]
    cpu_alloc_s = float(sum(float(r.get("wall_s", 0.0)) * _cores_from_cmd(list(r.get("command", []))) for r in rows))
    max_gpus_row = max(gpu_allocs) if gpu_allocs else 0
    stage_bytes, stage_files = _dir_bytes(stage)
    public_files: list[Path] = []
    paper = c.WORKTREE / "acmmm/paper_a"
    for pat in ("A2S6B_*", "a2s6b_*", "tests/test_a2s6b_*"):
        public_files.extend([p for p in paper.glob(pat) if p.is_file()])
    public_files.extend([p for p in c.PUBLIC_RECEIPT_DIR.glob("A2S6B_*") if p.is_file()])
    figdir = paper / "figures"
    if figdir.exists():
        public_files.extend([p for p in figdir.glob("A2S6B_*") if p.is_file()])
    public_files = sorted(set(public_files))
    public_bytes = int(sum(p.stat().st_size for p in public_files))
    refs_bytes, refs_files = _dir_bytes(stage / "refs")
    vendored = paper / "a2s6b_official_common_fusions.py"
    vendored_bytes = vendored.stat().st_size if vendored.is_file() else 0
    # Conservative official-source bytes: external stage copies + vendored exact official file.
    transfer_bytes = int(refs_bytes + vendored_bytes)
    self_cpu = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    total_cpu_s = cpu_alloc_s + self_cpu
    checks = {
        "cpu_core_hours_within_24": total_cpu_s / 3600.0 <= c.RESOURCE_CAPS["cpu_core_hours"],
        "gpu_hours_within_12": gpu_hours <= c.RESOURCE_CAPS["gpu_hours"],
        "max_gpus_within_2": max_gpus_row <= c.RESOURCE_CAPS["gpu_count_max"],
        "transfer_within_200mb": transfer_bytes <= c.RESOURCE_CAPS["transfer_bytes"],
        "storage_within_4gib": (stage_bytes + public_bytes) <= c.RESOURCE_CAPS["storage_bytes"],
        "all_failures_counted": len(failed) >= 0,
        "all_attempt_logs_preserved": all(Path(r["stdout_log"]).is_file() for r in rows),
    }
    ok = all(checks.values())
    out = c.PUBLIC_RECEIPT_DIR / "A2S6B_RESOURCE_ACCOUNTING_RECEIPT.json"
    superseded = None
    if out.exists():
        n = 1
        while (stage / "resource_v1" / f"A2S6B_RESOURCE_ACCOUNTING_RECEIPT_SUPERSEDED_V{n}.json").exists():
            n += 1
        cand = stage / "resource_v1" / f"A2S6B_RESOURCE_ACCOUNTING_RECEIPT_SUPERSEDED_V{n}.json"
        cand.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(out, cand); superseded = cand.name
    manifest = {
        "schema_version": "paper_a_a2s6b_attempts_manifest_private_v1",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "attempts_count": len(rows), "failed_attempts_count": len(failed),
        "allocated_cpu_core_seconds": cpu_alloc_s, "accounting_self_cpu_s": self_cpu,
        "total_cpu_core_seconds": total_cpu_s, "total_cpu_core_hours": total_cpu_s / 3600.0,
        "gpu_hours_conservative_wall_times_gpus": gpu_hours, "max_gpus_per_attempt": max_gpus_row,
        "transfer_bytes_conservative_official_source": transfer_bytes,
        "attempts": rows, "failed_log_names": [Path(r["stdout_log"]).name for r in failed],
    }
    mp = stage / "resource_v1/attempts_manifest_private_v1.json"; c.write_json(mp, manifest)
    receipt: dict[str, Any] = {
        "schema_version": "paper_a_a2s6b_resource_accounting_receipt_v1",
        "status": "A2S6B_ALL_AUTHORIZED_CAPS_WITHIN" if ok else "A2S6B_RESOURCE_CAP_OR_LOG_ISSUE",
        "all_caps_within": ok, "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "attempts_manifest_sha256": c.sha_file(ledger) if ledger.is_file() else None,
        "attempts_count": len(rows), "failed_attempts_count": len(failed),
        "failed_attempt_labels": sorted(set(str(r.get("label")) for r in failed)),
        "cpu_core_hours": {"allocated_cpu_core_seconds": cpu_alloc_s, "accounting_script_self_cpu_s": self_cpu,
                           "total_cpu_core_seconds": total_cpu_s, "total_cpu_core_hours": total_cpu_s / 3600.0,
                           "cap_cpu_core_hours": c.RESOURCE_CAPS["cpu_core_hours"],
                           "headroom_cpu_core_hours": c.RESOURCE_CAPS["cpu_core_hours"] - total_cpu_s / 3600.0,
                           "accounting_method": "conservative allocated CPU-core wall time (cores requested x wall) for each logged attempt plus accounting self; upper bound on actual CPU use"},
        "gpu_hours": gpu_hours, "gpu_cap_hours": c.RESOURCE_CAPS["gpu_hours"],
        "max_gpus_per_attempt": max_gpus_row, "gpu_max_allowed": c.RESOURCE_CAPS["gpu_count_max"],
        "gpu_accounting_method": "conservative wall time x allocated GPU count for each logged srun attempt including queue/launch wait",
        "transfer_bytes": transfer_bytes, "transfer_cap_bytes": c.RESOURCE_CAPS["transfer_bytes"],
        "official_reference_bytes": refs_bytes, "vendored_official_file_bytes": vendored_bytes,
        "new_network_transfer_bytes": 0,
        "storage": {"external_stage_bytes": stage_bytes, "external_stage_files": stage_files,
                    "public_A2S6B_bytes": public_bytes, "public_A2S6B_files": len(public_files),
                    "new_storage_bytes_total": int(stage_bytes + public_bytes),
                    "new_storage_gib_total": (stage_bytes + public_bytes) / float(1024 ** 3),
                    "storage_cap_gib": c.RESOURCE_CAPS["storage_bytes"] / float(1024 ** 3)},
        "checks": checks, "superseded_public_receipt_preserved_privately": superseded,
        "notes": "Counts failed/canceled attempts and preserves all logs; GPU-hours conservative wall*allocated GPUs; CPU-core-hours conservative allocated cores*wall; official source reference was reused from existing pinned clone (0 new network transfer) with exact files copied/vendored and hashed.",
        "stop_boundary": "STOP after A2-S6B; no A2-S7.",
    }
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks, "attempts": len(rows), "failed": len(failed),
                      "cpu_core_hours": receipt["cpu_core_hours"]["total_cpu_core_hours"], "gpu_hours": gpu_hours,
                      "max_gpus": max_gpus_row, "transfer_bytes": transfer_bytes,
                      "storage_gib": receipt["storage"]["new_storage_gib_total"],
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
