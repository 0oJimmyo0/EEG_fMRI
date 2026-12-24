"""Logged subprocess runner for A2-S7D resource accounting and failed-attempt preservation."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import resource
import subprocess
import time
from pathlib import Path

from acmmm.paper_a import a2s7d_common as c


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def child_cpu() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--stage", type=Path, default=c.STAGE_DEFAULT)
    ap.add_argument("--gpus", type=int, default=0)
    ap.add_argument("--cores", type=int, default=0)
    ap.add_argument("--gpu-hours", type=float, default=None)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("no command supplied")
    log_dir = args.stage / "logs_v1"
    log_dir.mkdir(parents=True, exist_ok=True)
    ledger = args.stage / "attempts_log_v1.jsonl"
    n = 1
    while True:
        log_path = log_dir / f"{args.label}__attempt{n:04d}.log"
        if not log_path.exists():
            break
        n += 1
    cpu0 = child_cpu()
    t0 = time.time()
    start = utc_now()
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    t1 = time.time()
    end = utc_now()
    wall = float(t1 - t0)
    gpu_hours = (
        float(args.gpu_hours)
        if args.gpu_hours is not None
        else wall * max(0, int(args.gpus)) / 3600.0
    )
    cpu_child = float(child_cpu() - cpu0)
    cpu_accounted = wall * float(args.cores) if int(args.cores) > 0 else cpu_child
    rec = {
        "schema_version": "paper_a_a2s7d_attempt_v1",
        "label": args.label,
        "command": cmd,
        "start_utc": start,
        "end_utc": end,
        "exit_code": int(p.returncode),
        "status": "completed" if p.returncode == 0 else "failed",
        "wall_s": wall,
        "n_gpus_allocated": int(args.gpus),
        "gpu_count": int(args.gpus),
        "gpu_hours": gpu_hours,
        "cores_allocated": int(args.cores),
        "child_cpu_seconds": cpu_child,
        "cpu_core_seconds_accounted": cpu_accounted,
        "stdout_log": str(log_path),
    }
    with open(ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                k: rec[k]
                for k in (
                    "label",
                    "exit_code",
                    "status",
                    "wall_s",
                    "gpu_hours",
                    "cpu_core_seconds_accounted",
                    "stdout_log",
                )
            }
        )
    )
    return int(p.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
