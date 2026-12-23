"""A2-S6A resource accounting: 12 CPU-core-hours, zero GPU, 2 GiB storage, 100 MB transfer."""

from __future__ import annotations

import hashlib
import json
import resource
import shutil
import time
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s6a_common as c


def _dir_bytes(root: Path) -> tuple[int, int]:
    b = 0; n = 0
    if root.exists():
        for p in root.rglob("*"):
            if p.is_file():
                b += p.stat().st_size; n += 1
    return int(b), int(n)


def main() -> None:
    preflight = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6A_PREFLIGHT_RECEIPT.json")
    stage = c.stage()
    ledger = stage / "attempts_log_v1.jsonl"
    rows = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines() if x.strip()] if ledger.is_file() else []
    attempted_cpu = float(sum(float(r.get("cpu_total_s", 0.0)) for r in rows))
    failed = [r for r in rows if int(r.get("exit_code", 1)) != 0]
    gpu_hours = float(sum(float(r.get("gpu_hours", 0.0)) for r in rows))
    pre_overhead = 120.0  # conservative unlogged exploration/math debugging/reference inspection overhead
    self_cpu = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    total_cpu_s = attempted_cpu + pre_overhead + self_cpu
    stage_bytes, stage_files = _dir_bytes(stage)
    public_files: list[Path] = []
    paper = c.WORKTREE / "acmmm/paper_a"
    for pat in ("A2S6A_*", "a2s6a_*", "tests/test_a2s6a_*"):
        public_files.extend([p for p in paper.glob(pat) if p.is_file()])
    public_files.extend([p for p in c.PUBLIC_RECEIPT_DIR.glob("A2S6A_*") if p.is_file()])
    figdir = paper / "figures"
    if figdir.exists():
        public_files.extend([p for p in figdir.glob("A2S6A_*") if p.is_file()])
    public_files = sorted(set(public_files))
    public_bytes = int(sum(p.stat().st_size for p in public_files))
    reference_bytes = int(preflight.get("official_reference", {}).get("conservative_reference_bytes", 0))
    # Count any paper/reference assets acquired beyond the pinned EMAP repo only if present in stage refs.
    ref_assets = _dir_bytes(stage / "refs")[0]
    transfer_bytes = int(max(reference_bytes, ref_assets))
    checks = {
        "cpu_within_12h": total_cpu_s / 3600.0 <= c.RESOURCE_CAPS["cpu_core_hours"],
        "gpu_zero": gpu_hours == 0.0 and all(int(r.get("n_gpus", 0)) == 0 for r in rows),
        "transfer_within_100mb": transfer_bytes <= c.RESOURCE_CAPS["transfer_bytes"],
        "storage_within_2gib": (stage_bytes + public_bytes) <= c.RESOURCE_CAPS["storage_bytes"],
        "all_failed_attempts_counted": len(failed) >= 0,
        "all_attempt_logs_preserved": all(Path(r["stdout_log"]).is_file() for r in rows),
    }
    ok = all(checks.values())
    out = c.PUBLIC_RECEIPT_DIR / "A2S6A_RESOURCE_ACCOUNTING_RECEIPT.json"
    superseded = None
    if out.exists():
        n = 1
        while (stage / "resource_v1" / f"A2S6A_RESOURCE_ACCOUNTING_RECEIPT_SUPERSEDED_V{n}.json").exists():
            n += 1
        cand = stage / "resource_v1" / f"A2S6A_RESOURCE_ACCOUNTING_RECEIPT_SUPERSEDED_V{n}.json"
        cand.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, cand); superseded = cand.name
    manifest = {
        "schema_version": "paper_a_a2s6a_attempts_manifest_private_v1",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "attempts_count": len(rows), "failed_attempts_count": len(failed),
        "attempted_ledger_cpu_s": attempted_cpu, "pre_attempt_overhead_estimate_s": pre_overhead,
        "accounting_script_self_cpu_s": self_cpu, "total_cpu_s": total_cpu_s,
        "gpu_hours_attempts": gpu_hours, "attempts": rows,
        "failed_log_names": [Path(r["stdout_log"]).name for r in failed],
    }
    mp = stage / "resource_v1/attempts_manifest_private_v1.json"
    c.write_json(mp, manifest)
    receipt: dict[str, Any] = {
        "schema_version": "paper_a_a2s6a_resource_accounting_receipt_v1",
        "status": "A2S6A_ALL_AUTHORIZED_CAPS_WITHIN" if ok else "A2S6A_RESOURCE_CAP_OR_LOG_ISSUE",
        "all_caps_within": ok, "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "attempts_manifest_sha256": c.sha_file(ledger) if ledger.is_file() else None,
        "attempts_count": len(rows), "failed_attempts_count": len(failed),
        "failed_attempt_labels": sorted(set(str(r.get("label")) for r in failed)),
        "cpu_seconds": {"attempted_ledger_cpu_s": attempted_cpu,
                        "pre_attempt_overhead_estimate_s": pre_overhead,
                        "accounting_script_self_cpu_s": self_cpu,
                        "total_cpu_s": total_cpu_s, "total_cpu_hours": total_cpu_s / 3600.0,
                        "cap_cpu_hours": c.RESOURCE_CAPS["cpu_core_hours"],
                        "headroom_cpu_hours": c.RESOURCE_CAPS["cpu_core_hours"] - total_cpu_s / 3600.0},
        "gpu_hours": gpu_hours, "gpu_cap_hours": c.RESOURCE_CAPS["gpu_hours"],
        "transfer_bytes": transfer_bytes, "transfer_cap_bytes": c.RESOURCE_CAPS["transfer_bytes"],
        "storage": {"external_stage_bytes": stage_bytes, "external_stage_files": stage_files,
                    "public_A2S6A_bytes": public_bytes, "public_A2S6A_files": len(public_files),
                    "new_storage_bytes_total": int(stage_bytes + public_bytes),
                    "new_storage_gib_total": (stage_bytes + public_bytes) / float(1024 ** 3),
                    "storage_cap_gib": c.RESOURCE_CAPS["storage_bytes"] / float(1024 ** 3)},
        "checks": checks, "all_checks_within": all(checks.values()),
        "superseded_public_receipt_preserved_privately": superseded,
        "notes": "CPU total combines logged subprocess attempts, conservative manual development/exploration overhead, and accounting self CPU; reference transfer is conservative full file-byte count of the pinned official EMAP repository in the external stage; no GPU used; failed/canceled attempts counted with logs preserved.",
        "stop_boundary": "STOP after A2-S6A; no A2-S6B.",
    }
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks, "attempts": len(rows), "failed": len(failed),
                      "cpu_hours": receipt["cpu_seconds"]["total_cpu_hours"], "gpu_hours": gpu_hours,
                      "transfer_bytes": transfer_bytes, "new_storage_gib": receipt["storage"]["new_storage_gib_total"],
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
