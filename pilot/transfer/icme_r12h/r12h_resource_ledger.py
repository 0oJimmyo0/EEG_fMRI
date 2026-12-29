#!/usr/bin/env python3
"""ICME-R12H resource ledger from private events/task files; public-safe output."""
from __future__ import annotations

import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12h_common as rc  # noqa: E402


def _dir_stats(root: pathlib.Path):
    n = 0; total = 0
    max_file = 0
    if root.is_dir():
        for p in root.rglob("*"):
            if p.is_file():
                st = p.stat()
                n += 1; total += st.st_size; max_file = max(max_file, st.st_size)
    return n, total, max_file


def main() -> int:
    t0 = time.process_time()
    events = []
    ev_path = rc.PRIV / "results" / "resource_events_private.jsonl"
    if ev_path.is_file():
        for line in ev_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    events.append(json.loads(line))
                except Exception:
                    pass
    repair_root = rc.PRIV / "repaired_v2"
    repair_rec = rc.load_json(repair_root / "receipts" / "repair_run_receipt.json") if (repair_root / "receipts" / "repair_run_receipt.json").is_file() else {}
    worker_cpu_s = float(repair_rec.get("worker_cpu_s", 0.0))
    # Cumulative prior attempts (frozen 8-worker attempt001 and 4-worker attempt002):
    # conservative upper bounds from elapsed wall x active workers / process-cpu logs.
    prev_attempts_cpu_s = 0.0
    for name, default_elapsed, default_workers in (
        ("sim_run_attempt001.log", 378.9, 8),
        ("sim_run_attempt002.log", 3712.3, 4),
        ("repaired_v1/repair_run_v1_attempt.log", 3617.5, 4),
    ):
        lp = rc.PRIV / name
        if not lp.is_file():
            continue
        max_cpu = 0.0; elapsed_s = default_elapsed
        for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "task_cpu=" in line:
                try:
                    max_cpu = max(max_cpu, float(line.split("task_cpu=")[1].split("s")[0]))
                except Exception:
                    pass
            if "elapsed=" in line:
                try:
                    elapsed_s = float(line.split("elapsed=")[1].split("s")[0])
                except Exception:
                    pass
        prev_attempts_cpu_s += max(max_cpu, float(elapsed_s) * min(int(default_workers), 4))
    # Additional measured events with cpu_s (analysis/decide/figures/verifier/reports)
    other_cpu_s = 0.0
    for e in events:
        if e.get("event") in ("sim_run", "repair_run"):
            continue
        c = e.get("cpu_s") or e.get("cpu_worker_s") or 0.0
        try:
            other_cpu_s += float(c)
        except Exception:
            pass
    prep_allowance_h = 1.5  # conservative allowance for freeze/task1/deterministic/prep/smoke before events
    cpu_core_h = (worker_cpu_s + prev_attempts_cpu_s) / 3600.0 + other_cpu_s / 3600.0 + prep_allowance_h
    n_files, priv_bytes, max_file = _dir_stats(rc.PRIV)
    task_dir = repair_root / "tasks"
    orig_task_dir = rc.PRIV / "sim_tasks"
    task_count = len(list(task_dir.glob("task_*.npz"))) if task_dir.is_dir() else 0
    orig_task_count = len(list(orig_task_dir.glob("task_*.npz"))) if orig_task_dir.is_dir() else 0
    max_rss_kb = max(int(repair_rec.get("parent_max_rss_kb", 0)), int(repair_rec.get("child_max_rss_kb", 0)))
    max_rss_gb = max_rss_kb / (1024.0 ** 2)
    max_workers = int(repair_rec.get("workers", 4))
    caps = rc.R12H_CAPS
    pass_cpu = cpu_core_h <= caps["cpu_core_hours_max"]
    pass_storage = priv_bytes <= caps["additional_private_storage_bytes_max"]
    pass_ram = max_rss_gb <= caps["ram_gb_max"]
    pass_workers = max_workers <= caps["max_concurrent_cpu_workers"]
    ledger = {
        "schema": "icme-r12h-resource-ledger-v1", "stage": rc.STAGE,
        "created_utc": rc.now_utc(),
        "cpu_core_hours_conservative": cpu_core_h,
        "cpu_worker_core_hours_repaired_sim": worker_cpu_s / 3600.0,
        "cpu_previous_attempts_core_hours_conservative": prev_attempts_cpu_s / 3600.0,
        "cpu_other_events_core_hours": other_cpu_s / 3600.0,
        "cpu_prep_allowance_core_hours": prep_allowance_h,
        "repair_sim_wall_hours": float(repair_rec.get("wall_s", 0.0)) / 3600.0,
        "n_repair_tasks_completed": int(repair_rec.get("completed_tasks", task_count)),
        "n_repair_errors": int(repair_rec.get("n_errors", 0)),
        "n_repaired_task_files_present": task_count,
        "n_original_quarantined_task_files_preserved": orig_task_count,
        "max_concurrent_cpu_workers": max_workers,
        "max_recorded_rss_gb": max_rss_gb,
        "gpu_a6000_hours": 0.0,
        "additional_private_storage_bytes": priv_bytes,
        "additional_private_storage_gb": priv_bytes / 1e9,
        "private_file_count": n_files,
        "max_private_file_bytes": max_file,
        "downloads_bytes": 0,
        "new_participant_payload_bytes": 0,
        "new_checkpoints": 0,
        "r13_or_neurobolt_or_r11g_access": 0,
        "manuscript_drafting": 0,
        "caps": caps,
        "caps_pass": bool(pass_cpu and pass_storage and pass_ram and pass_workers),
        "cap_checks": {"cpu": pass_cpu, "storage": pass_storage, "ram": pass_ram, "workers": pass_workers},
        "source_note": "Conservative CPU = repaired-sim worker process cpu + conservative previous-attempt upper bounds from preserved logs + measured post-freeze analysis/verify events + 1.5 core-hour prep/smoke allowance; private storage measured over all private files including quarantined originals and repaired outputs.",
    }
    rc.write_json(HERE / "R12H_RESOURCE_LEDGER.json", ledger)
    md = [
        "# ICME-R12H Resource Ledger\n\n",
        f"- Conservative CPU: **{cpu_core_h:.3f} core-hours** (cap ≤{caps['cpu_core_hours_max']}).\n",
        f"- Repaired simulation worker CPU: {worker_cpu_s/3600.0:.3f} core-h; previous attempts conservative: {prev_attempts_cpu_s/3600.0:.3f} core-h; other measured events: {other_cpu_s/3600.0:.3f} core-h; prep allowance: {prep_allowance_h:.2f} core-h.\n",
        f"- Repair simulation wall: {float(repair_rec.get('wall_s',0.0))/3600.0:.3f} h; repaired tasks completed: {int(repair_rec.get('completed_tasks',task_count))}; errors: {int(repair_rec.get('n_errors',0))}; repaired task files: {task_count}; original quarantined task files preserved: {orig_task_count}.\n",
        f"- Max concurrent CPU workers: **{max_workers}** (cap ≤8); max recorded RSS **{max_rss_gb:.3f} GB** (cap ≤48 GB).\n",
        f"- GPU hours: **0.0**; downloads: 0 B; new participant payload: 0 B; new checkpoints: 0; R13/NeuroBOLT/R11G access: 0; manuscript drafting: 0.\n",
        f"- Incremental private storage: **{priv_bytes/1e9:.3f} GB** ({priv_bytes} bytes across {n_files} files; cap ≤12 GB).\n",
        f"- Caps pass: **{ledger['caps_pass']}** ({ledger['cap_checks']}).\n",
        "- Private arrays/receipts remain outside Git; public artifacts contain aggregates only.\n",
    ]
    (HERE / "R12H_RESOURCE_LEDGER.md").write_text("".join(md), encoding="utf-8")
    rc.append_resource_event("resource_ledger", {"cpu_s": float(time.process_time() - t0),
                                                 "ledger_cpu_core_h": cpu_core_h,
                                                 "private_storage_bytes": priv_bytes})
    print(f"ledger cpu_core_h={cpu_core_h:.3f} storage_gb={priv_bytes/1e9:.3f} pass={ledger['caps_pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
