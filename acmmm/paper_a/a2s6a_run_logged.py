"""Logged subprocess runner for A2-S6A resource accounting."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import resource
import subprocess
import time
from pathlib import Path

STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6a"
)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--stage", type=Path, default=STAGE_DEFAULT)
    ap.add_argument("--gpu-hours", type=float, default=0.0)
    ap.add_argument("--n-gpus", type=int, default=0)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("no command supplied")
    stage = args.stage
    log_dir = stage / "logs_v1"; log_dir.mkdir(parents=True, exist_ok=True)
    ledger = stage / "attempts_log_v1.jsonl"
    n = 1
    while True:
        log_path = log_dir / f"{args.label}__attempt{n:04d}.log"
        if not log_path.exists():
            break
        n += 1
    ru_s0 = resource.getrusage(resource.RUSAGE_SELF); ru_c0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time(); start = utc_now()
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    t1 = time.time(); end = utc_now()
    ru_s1 = resource.getrusage(resource.RUSAGE_SELF); ru_c1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    self_cpu = (ru_s1.ru_utime + ru_s1.ru_stime) - (ru_s0.ru_utime + ru_s0.ru_stime)
    child_cpu = (ru_c1.ru_utime + ru_c1.ru_stime) - (ru_c0.ru_utime + ru_c0.ru_stime)
    rec = {"schema_version": "paper_a_a2s6a_attempt_v1", "label": args.label, "command": cmd,
           "start_utc": start, "end_utc": end, "exit_code": int(p.returncode),
           "status": "completed" if p.returncode == 0 else "failed",
           "cpu_self_s": float(self_cpu), "cpu_children_s": float(child_cpu),
           "cpu_total_s": float(self_cpu + child_cpu), "wall_s": float(t1 - t0),
           "gpu_hours": float(args.gpu_hours), "n_gpus": int(args.n_gpus),
           "stdout_log": str(log_path)}
    with open(ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    print(json.dumps({k: rec[k] for k in ("label", "exit_code", "status", "cpu_total_s", "wall_s", "stdout_log")}))
    return int(p.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
