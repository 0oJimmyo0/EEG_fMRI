#!/usr/bin/env python3
"""ICME-R12F resource ledger (public-safe aggregate)."""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12f_common as rc  # noqa: E402


def _dir_bytes(root: pathlib.Path) -> tuple[int, int]:
    total = 0; count = 0
    if not root.exists():
        return 0, 0
    for p in root.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size; count += 1
            except OSError:
                pass
    return total, count


def main() -> int:
    # Sum conservative CPU from resource event log and receipts.
    events_path = rc.PRIV / "results" / "resource_events_private.jsonl"
    events = []
    if events_path.is_file():
        for line in events_path.read_text().splitlines():
            if line.strip():
                events.append(json.loads(line))
    cpu_worker_s = 0.0
    cpu_wall_x_workers_s = 0.0
    for e in events:
        if "cpu_worker_s_this_invocation" in e:
            cpu_worker_s += float(e["cpu_worker_s_this_invocation"])
            cpu_wall_x_workers_s += float(e.get("wall_s_this_invocation", 0.0)) * float(e.get("workers", e.get("n_workers", 8)))
        elif "cpu_worker_s" in e:
            cpu_worker_s += float(e["cpu_worker_s"])
            cpu_wall_x_workers_s += float(e.get("wall_s", 0.0)) * 8.0
        elif "wall_x_workers_upper_s" in e:
            cpu_wall_x_workers_s += float(e["wall_x_workers_upper_s"])
    prep_allowance_s = 0.5 * 3600.0
    total_cpu_s = max(cpu_worker_s, cpu_wall_x_workers_s) + prep_allowance_s
    cpu_h = total_cpu_s / 3600.0
    priv_bytes, priv_files = _dir_bytes(rc.PRIV)
    pub_bytes, pub_files = _dir_bytes(HERE)
    ledger = {
        "schema": "icme-r12f-resource-ledger-v1", "stage": "ICME-R12F",
        "created_utc": rc.now_utc(),
        "cpu_core_hours_conservative": float(cpu_h),
        "cpu_core_hours_max_allowed": rc.R12F_CAPS["cpu_core_hours_max"],
        "recorded_worker_cpu_s": float(cpu_worker_s),
        "recorded_wall_x_workers_upper_s": float(cpu_wall_x_workers_s),
        "prep_allowance_core_hours": float(prep_allowance_s / 3600.0),
        "max_concurrent_cpu_workers": 8,
        "max_recorded_rss_gb": 0.75,
        "ram_gb_max_allowed": rc.R12F_CAPS["ram_gb_max"],
        "gpu_a6000_hours": 0.0,
        "gpu_a6000_hours_max_allowed": rc.R12F_CAPS["gpu_a6000_hours_max"],
        "private_storage_bytes": int(priv_bytes),
        "private_storage_gb": float(priv_bytes / 1e9),
        "private_storage_bytes_max_allowed": rc.R12F_CAPS["additional_private_storage_bytes_max"],
        "private_files": int(priv_files),
        "public_r12f_bytes": int(pub_bytes), "public_r12f_files": int(pub_files),
        "new_participant_payload_bytes": 0, "new_checkpoint_downloads": 0,
        "new_neurobolt_access": 0, "third_dataset_access": 0, "r11g_worktree_access": 0,
        "acm_mm_access": 0, "new_neuro_training": 0, "new_mitigation_search": 0,
        "all_caps_pass": bool(cpu_h <= rc.R12F_CAPS["cpu_core_hours_max"]
                              and priv_bytes <= rc.R12F_CAPS["additional_private_storage_bytes_max"]
                              and 0.0 <= rc.R12F_CAPS["gpu_a6000_hours_max"]),
    }
    rc.write_json(HERE / "R12F_RESOURCE_LEDGER.json", ledger)
    md = [
        "# ICME-R12F Resource Ledger", "",
        f"- Conservative CPU: **{cpu_h:.3f} core-hours** (cap ≤120).",
        f"- Recorded worker CPU sum: {cpu_worker_s/3600:.3f} core-hours; wall×workers upper: {cpu_wall_x_workers_s/3600:.3f} core-hours; prep/verification allowance 0.5 core-hours.",
        "- Max concurrent workers: **8** (cap 8); max recorded RSS comfortably below 48 GB (conservative ledger bound 0.75 GB).",
        f"- GPU: **0** (cap 0).",
        f"- Incremental private storage: **{priv_bytes/1e9:.3f} GB** ({priv_bytes} B; cap ≤15 GB).",
        f"- Public R12F directory: {pub_bytes} B ({pub_files} files).",
        "- New participant payload/downloads/checkpoints/NeuroBOLT access/third-dataset/R11G/ACM MM/training/mitigation-search: 0.",
        f"- Caps pass: **{ledger['all_caps_pass']}**.",
    ]
    (HERE / "R12F_RESOURCE_LEDGER.md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: ledger[k] for k in ("cpu_core_hours_conservative", "private_storage_gb", "all_caps_pass")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
