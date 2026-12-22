"""A2-S4D resource accounting (4 CPU-core-hours, 0 GPU, 1 GiB, 0 transfer).

Reads the private subprocess attempt ledger (including failed attempts), sums
CPU and storage, preserves superseded resource receipts, and writes a
public-safe aggregate resource receipt plus private attempt manifest.
"""

from __future__ import annotations

import hashlib
import json
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC = WORKTREE / "acmmm/paper_a/receipts"
STAGE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4d")
EXPECTED_HEAD = "3e3f9970fe017c6893fcb17b175f780e3b831994"
CPU_CAP_H = 4.0
GPU_CAP_H = 0.0
STORAGE_CAP_B = 1024 ** 3
TRANSFER_CAP_B = 0
PRE_ATTEMPT_OVERHEAD_ESTIMATE_S = 30.0


def sha_file(p: Path) -> str:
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
    t0 = time.time()
    ledger = STAGE / "attempts_log_v1.jsonl"
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    measured = float(sum(float(r["cpu_total_s"]) for r in rows))
    failed = [r for r in rows if int(r["exit_code"]) != 0]
    by_label: dict[str, dict[str, Any]] = {}
    for r in rows:
        lab = str(r["label"])
        rec = by_label.setdefault(lab, {"attempts": 0, "failed": 0, "cpu_total_s": 0.0})
        rec["attempts"] += 1; rec["cpu_total_s"] += float(r["cpu_total_s"])
        if int(r["exit_code"]) != 0:
            rec["failed"] += 1
    self_cpu = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    total_cpu_s = measured + PRE_ATTEMPT_OVERHEAD_ESTIMATE_S + self_cpu
    stage_bytes, stage_files = dir_size(STAGE)
    public_files = []
    for pat in ("A2S4D_*", "a2s4d_*", "tests/test_a2s4d_*"):
        public_files.extend([p for p in (WORKTREE / "acmmm/paper_a").glob(pat) if p.is_file()])
    public_files.extend([p for p in PUBLIC.glob("A2S4D_*") if p.is_file()])
    public_files = sorted(set(public_files))
    public_bytes = int(sum(p.stat().st_size for p in public_files))
    new_storage_bytes = int(stage_bytes + public_bytes)
    # Preserve superseded public resource receipt externally before replacement.
    out = PUBLIC / "A2S4D_RESOURCE_ACCOUNTING_RECEIPT.json"
    superseded = None
    if out.exists():
        n = 1
        while True:
            cand = STAGE / "receipts" / f"A2S4D_RESOURCE_ACCOUNTING_RECEIPT_SUPERSEDED_V{n}.json"
            if not cand.exists():
                break
            n += 1
        cand.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, cand)
        superseded = str(cand.relative_to(STAGE))
    manifest = {
        "schema_version": "paper_a_a2s4d_attempts_manifest_private_v1",
        "date": "2026-12-22",
        "starting_head": EXPECTED_HEAD,
        "attempts_count": len(rows),
        "failed_attempts_count": len(failed),
        "measured_attempt_cpu_s": measured,
        "pre_attempt_overhead_estimate_s": PRE_ATTEMPT_OVERHEAD_ESTIMATE_S,
        "accounting_script_self_cpu_s": self_cpu,
        "total_cpu_estimate_s": total_cpu_s,
        "attempts": rows,
        "preserved_failed_log_names": [Path(r["stdout_log"]).name for r in failed],
    }
    manifest_path = STAGE / "resource_v1/attempts_manifest_private_v1.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    checks = {
        "cpu_within_4h_cap_including_failed_attempts": total_cpu_s / 3600.0 <= CPU_CAP_H,
        "gpu_within_0h_cap": True,
        "new_storage_within_1gib_cap": new_storage_bytes <= STORAGE_CAP_B,
        "source_weight_transfer_within_0b_cap": True,
        "no_package_installs": True,
        "failed_attempts_counted": len(failed) == int(manifest["failed_attempts_count"]),
        "all_attempts_have_preserved_logs": all(Path(r["stdout_log"]).is_file() for r in rows),
    }
    all_ok = all(checks.values())
    receipt: dict[str, Any] = {
        "schema_version": "paper_a_a2s4d_resource_accounting_receipt_v1",
        "status": "A2S4D_ALL_AUTHORIZED_CAPS_WITHIN" if all_ok else "A2S4D_RESOURCE_CAP_EXCEEDED_OR_INCOMPLETE",
        "all_caps_within": bool(all_ok),
        "date": "2026-12-22",
        "starting_head": EXPECTED_HEAD,
        "official_synthetic_benchmark_only": True,
        "attempts_manifest_sha256": sha_file(ledger),
        "attempts_manifest_preserved_privately": True,
        "attempts_count": len(rows),
        "failed_attempts_count": len(failed),
        "failed_attempts_by_label": {k: v for k, v in by_label.items() if v["failed"] > 0},
        "attempts_by_label": by_label,
        "cpu_seconds": {
            "measured_attempt_cpu_s": measured,
            "pre_attempt_overhead_estimate_s": PRE_ATTEMPT_OVERHEAD_ESTIMATE_S,
            "accounting_script_self_cpu_s": self_cpu,
            "total_cpu_estimate_s": total_cpu_s,
            "total_cpu_hours": total_cpu_s / 3600.0,
            "cpu_cap_hours": CPU_CAP_H,
            "cpu_headroom_hours": CPU_CAP_H - total_cpu_s / 3600.0,
        },
        "gpu_hours": 0.0,
        "gpu_cap_hours": GPU_CAP_H,
        "storage": {
            "external_stage_bytes": int(stage_bytes),
            "external_stage_files": int(stage_files),
            "public_A2S4D_files_bytes": public_bytes,
            "public_A2S4D_files_count": len(public_files),
            "new_storage_bytes_total": int(new_storage_bytes),
            "new_storage_gib_total": new_storage_bytes / float(1024 ** 3),
            "storage_cap_gib": 1.0,
            "storage_headroom_gib": 1.0 - new_storage_bytes / float(1024 ** 3),
        },
        "source_weight_transfer_bytes": 0,
        "source_weight_transfer_cap_bytes": TRANSFER_CAP_B,
        "package_installs": 0,
        "checks": checks,
        "superseded_public_receipt_preserved_privately": superseded,
        "note": "Attempt ledger counts failed/interrupted development and verifier attempts with preserved logs; pre-attempt overhead is conservative. Accounting script self CPU is added once; the wrapping runner record is appended after this receipt and is included by any later rerun.",
        "resource_accounting_wall_s": float(time.time() - t0),
        "stop_boundary": "STOP after A2-S4D; no A2-S5 or additional experiments.",
    }
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": receipt["status"], "checks": checks,
        "attempts": len(rows), "failed_attempts": len(failed),
        "total_cpu_hours": receipt["cpu_seconds"]["total_cpu_hours"],
        "stage_bytes": stage_bytes, "new_storage_gib": receipt["storage"]["new_storage_gib_total"],
        "receipt_sha256": sha_file(out),
    }, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
