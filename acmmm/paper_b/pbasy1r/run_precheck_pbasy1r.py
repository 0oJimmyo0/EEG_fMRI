#!/usr/bin/env python3
"""Run PB-ASY1R synthetic prechecks and save public receipt + private log."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbasy1r"
PB_REL = os.path.abspath(os.path.join(HERE, ".."))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    cmd = [sys.executable, os.path.join(HERE, "test_pbasy1r_unit.py")]
    res = subprocess.run(cmd, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                                  OMP_NUM_THREADS="4", MKL_NUM_THREADS="4"))
    out = res.stdout + res.stderr
    passed = re.findall(r"PASS (\S+)", out)
    arrival_m = re.search(r"ARRIVAL_GRAD_OK True ([0-9.eE+-]+)", out)
    corr_m = {m.group(1): float(m.group(2))
              for m in re.finditer(r"CORRECTABLE_GRAD_OK (R1|R2) ([0-9.eE+-]+)", out)}
    read_m = {m.group(1): float(m.group(2))
              for m in re.finditer(r"READOUT_GRAD_OK (R1|R2|R3) ([0-9.eE+-]+)", out)}
    bpar = re.search(r"BOUNDED_REPLAY_PARITY_OK ([0-9.eE+-]+) LITERAL_REPLAY_PARITY_OK ([0-9.eE+-]+)", out)
    corrupt = re.search(r"CORRUPTION_INVARIANCE_OK ([0-9.eE+-]+)", out)
    ri = re.search(r"READOUT_INDEPENDENCE_OK ([0-9.eE+-]+) ([0-9.eE+-]+) ([0-9.eE+-]+) ([0-9.eE+-]+)", out)
    par = re.search(r"PARAM_COUNTS_OK (\{.*\})", out)
    param_counts = ast.literal_eval(par.group(1)) if par else None
    needed = ["PBASY1R_UNIT_OK", "ARRIVAL_GRAD_OK", "CORRECTABLE_GRADIENT_PARITY_OK",
              "READOUT_GRADIENT_PARITY_OK", "CHUNK_TRUNCATION_OK", "R3_TIMESTAMP_SEMANTICS_OK",
              "READOUT_INDEPENDENCE_OK", "BOUNDED_REPLAY_PARITY_OK", "LITERAL_REPLAY_PARITY_OK",
              "BOUNDED_ACCESS_OK", "TRANSPORT_SEMANTICS_OK", "CORRUPTION_INVARIANCE_OK",
              "PARAM_COUNTS_OK"]
    ok = res.returncode == 0 and all(x in out for x in needed)
    os.makedirs(os.path.join(PRIVATE, "jobs"), exist_ok=True)
    log_path = os.path.join(PRIVATE, "jobs", "precheck_pbasy1r.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(out)
    src_names = ["pbasy1r_common.py", "pbasy1r_models.py", "pbasy1r_core.py",
                 "pbasy1r_bounded_replay.py", "test_pbasy1r_unit.py"]
    rec = {
        "schema": "cmj-pbasy1r-precheck-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": sha(os.path.join(HERE, "CMJ_PBASY1R_PROTOCOL_FROZEN.json")),
        "status": "PASSED" if ok else "FAILED",
        "tests_passed_names": passed, "tests_passed": len(passed),
        "returncode": int(res.returncode),
        "required_markers_present": {x: (x in out) for x in needed},
        "arrival_gradient_max_abs": float(arrival_m.group(1)) if arrival_m else None,
        "correctable_gradient_max_abs": corr_m,
        "readout_gradient_max_abs": read_m,
        "bounded_replay_parity_max_abs": float(bpar.group(1)) if bpar else None,
        "literal_replay_parity_max_abs": float(bpar.group(2)) if bpar else None,
        "corruption_invariance_max_abs": float(corrupt.group(1)) if corrupt else None,
        "readout_independence": {
            "recurrence_change_max_abs": float(ri.group(1)) if ri else None,
            "logits_change_max_abs": float(ri.group(2)) if ri else None,
            "visual_feedback_into_recurrence_max_abs": float(ri.group(3)) if ri else None,
            "memory_change_max_abs": float(ri.group(4)) if ri else None,
        },
        "parameter_counts": param_counts,
        "gradient_check_tolerances": {"atol": 1e-8, "rtol": 1e-6, "metric": "float64 synthetic"},
        "parity_tolerances": {"float32_logits_atol": 1e-5, "float32_logits_rtol": 1e-4},
        "source_sha256": {n: sha(os.path.join(HERE, n)) for n in src_names},
        "private_log_path": log_path,
        "private_log_sha256": sha(log_path),
    }
    out_p = os.path.join(HERE, "CMJ_PBASY1R_PRECHECK_RECEIPT.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2); f.write("\n")
    print(json.dumps(rec, indent=2))
    sys.exit(0 if rec["status"] == "PASSED" else 1)


if __name__ == "__main__":
    main()
