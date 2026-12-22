"""Run and account a subprocess attempt for A2-S4D.

Every diagnostic step is executed through this wrapper so CPU consumption,
wall time, exit status, and failure logs are counted in the private attempt
ledger.  The runner never modifies the command being run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4d"
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--stage", type=Path, default=STAGE_DEFAULT)
    parser.add_argument("--stdout-log", type=Path, default=None)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("no command supplied")

    stage = args.stage
    log_dir = stage / "logs_v1"
    log_dir.mkdir(parents=True, exist_ok=True)
    ledger = stage / "attempts_log_v1.jsonl"
    n = 1
    while True:
        log_path = log_dir / f"{args.label}__attempt{n:04d}.log"
        if not log_path.exists():
            break
        n += 1
    if args.stdout_log is not None:
        args.stdout_log.parent.mkdir(parents=True, exist_ok=True)
        log_path = args.stdout_log

    ru_self0 = resource.getrusage(resource.RUSAGE_SELF)
    ru_child0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    start = _utc_now()
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT)
    t1 = time.time()
    end = _utc_now()
    ru_self1 = resource.getrusage(resource.RUSAGE_SELF)
    ru_child1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    self_cpu = (ru_self1.ru_utime + ru_self1.ru_stime) - (ru_self0.ru_utime + ru_self0.ru_stime)
    child_cpu = (ru_child1.ru_utime + ru_child1.ru_stime) - (ru_child0.ru_utime + ru_child0.ru_stime)
    rec = {
        "schema_version": "paper_a_a2s4d_attempt_v1",
        "label": args.label,
        "command": cmd,
        "start_utc": start,
        "end_utc": end,
        "exit_code": int(proc.returncode),
        "status": "completed" if proc.returncode == 0 else "failed",
        "cpu_self_s": float(self_cpu),
        "cpu_children_s": float(child_cpu),
        "cpu_total_s": float(self_cpu + child_cpu),
        "wall_s": float(t1 - t0),
        "stdout_log": str(log_path),
    }
    with open(ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    print(json.dumps({k: rec[k] for k in ("label", "exit_code", "status", "cpu_total_s", "wall_s", "stdout_log")}))
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
