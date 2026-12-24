"""Run complete Paper A unittest regression suite for A2-S7C-R2 closeout."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

from acmmm.paper_a import a2s7cr2_common as c


def main() -> None:
    t0 = time.time()
    stage = c.stage()
    log_dir = stage / "logs_v1"; log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "regression_suite_r2.txt"
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(c.WORKTREE)})
    cmd = ["python", "-m", "unittest", "discover", "-s", "acmmm/paper_a/tests",
           "-p", "test_*.py", "-q"]
    with open(log_path, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=c.WORKTREE, env=env, stdout=f, stderr=subprocess.STDOUT)
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    tail = "\n".join(txt.splitlines()[-10:])
    m = re.search(r"Ran\s+(\d+)\s+tests?", txt)
    ran = int(m.group(1)) if m else 0
    ok = (p.returncode == 0 and "OK" in tail and "FAILED" not in txt)
    rec = {"schema_version": "paper_a_a2s7cr2_regression_suite_receipt_v1",
           "status": "A2S7CR2_REGRESSION_SUITE_PASSED" if ok else "A2S7CR2_REGRESSION_SUITE_FAILED",
           "all_checks_passed": bool(ok), "command": cmd, "exit_code": int(p.returncode),
           "passed": ran if ok else 0, "failed": 0 if ok else max(1, ran), "errors": 0 if ok else max(1, ran),
           "log_tail": tail, "log_sha256": c.sha_file(log_path),
           "wall_s": float(time.time() - t0), "starting_head": c.AUDIT_START_HEAD}
    out = c.PUBLIC_RECEIPT_DIR / "A2S7CR2_REGRESSION_SUITE_RECEIPT.json"
    c.write_json(out, rec)
    print(json.dumps({k: rec[k] for k in ("status", "passed", "failed", "errors",
                                          "exit_code", "wall_s")}))
    print(json.dumps({"receipt_sha256": c.sha_file(out)}))
    if not ok:
        print(tail)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
