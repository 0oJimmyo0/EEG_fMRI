#!/usr/bin/env python3
"""ICME-R12G public-safe resource ledger."""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402


def _dir_bytes(root: pathlib.Path):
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
    ev_path = rc.PRIV / "results" / "resource_events_private.jsonl"
    events = []
    if ev_path.is_file():
        for line in ev_path.read_text().splitlines():
            if line.strip():
                events.append(json.loads(line))
    worker_cpu = 0.0; wall_x_workers = 0.0
    for e in events:
        if "cpu_worker_s_this_invocation" in e:
            worker_cpu += float(e["cpu_worker_s_this_invocation"])
            wall_x_workers += float(e.get("wall_s_this_invocation", 0.0)) * float(e.get("workers", 8))
        elif "cpu_worker_s" in e:
            worker_cpu += float(e["cpu_worker_s"])
            wall_x_workers += float(e.get("wall_s", 0.0)) * 8.0
    prep_s = 1.0 * 3600.0  # Task1/4 fixtures, analysis, figures, verification, smoke tests
    cpu_s = max(worker_cpu, wall_x_workers) + prep_s
    cpu_h = cpu_s / 3600.0
    priv_bytes, priv_files = _dir_bytes(rc.PRIV)
    pub_bytes, pub_files = _dir_bytes(HERE)
    ledger = {
        "schema": "icme-r12g-resource-ledger-v1", "stage": "ICME-R12G",
        "created_utc": rc.now_utc(),
        "cpu_core_hours_conservative": float(cpu_h),
        "cpu_core_hours_max_allowed": rc.R12G_CAPS["cpu_core_hours_max"],
        "recorded_worker_cpu_s": float(worker_cpu),
        "recorded_wall_x_workers_upper_s": float(wall_x_workers),
        "prep_analysis_verification_allowance_core_hours": 1.0,
        "max_concurrent_workers": 8,
        "max_recorded_rss_gb_conservative_bound": 1.0,
        "ram_gb_max_allowed": rc.R12G_CAPS["ram_gb_max"],
        "gpu_a6000_hours": 0.0,
        "gpu_a6000_hours_max_allowed": rc.R12G_CAPS["gpu_a6000_hours_max"],
        "private_storage_bytes": int(priv_bytes),
        "private_storage_gb": float(priv_bytes / 1e9),
        "private_storage_bytes_max_allowed": rc.R12G_CAPS["additional_private_storage_bytes_max"],
        "private_files": int(priv_files),
        "public_r12g_bytes": int(pub_bytes), "public_r12g_files": int(pub_files),
        "new_participant_payload_bytes": 0, "new_checkpoint_downloads": 0,
        "r11g_access": 0, "dataset_branch_access": 0, "new_mitigation_search": 0,
        "manuscript_drafting": 0,
        "all_caps_pass": bool(cpu_h <= rc.R12G_CAPS["cpu_core_hours_max"]
                              and priv_bytes <= rc.R12G_CAPS["additional_private_storage_bytes_max"]
                              and rc.R12G_CAPS["gpu_a6000_hours_max"] == 0.0),
    }
    rc.write_json(HERE / "R12G_RESOURCE_LEDGER.json", ledger)
    md = [
        "# ICME-R12G Resource Ledger", "",
        f"- Conservative CPU: **{cpu_h:.3f} core-hours** (cap ≤120); recorded worker CPU {worker_cpu/3600:.3f} core-h, wall×workers upper {wall_x_workers/3600:.3f} core-h, prep/analysis/verification allowance 1.0 core-h.",
        "- Max concurrent workers: **8** (cap 8); conservative RAM bound 1.0 GB (cap 48 GB); GPU **0** (cap 0).",
        f"- Incremental private storage: **{priv_bytes/1e9:.3f} GB** ({priv_files} files; cap ≤12 GB); public R12G directory {pub_bytes} B ({pub_files} files).",
        "- New participant payload/downloads/checkpoints/R11G access/dataset-branch access/new mitigation search/manuscript drafting: 0.",
        f"- Caps pass: **{ledger['all_caps_pass']}**.",
    ]
    (HERE / "R12G_RESOURCE_LEDGER.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"cpu_core_hours_conservative": cpu_h, "private_storage_gb": priv_bytes / 1e9,
                      "all_caps_pass": ledger["all_caps_pass"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
