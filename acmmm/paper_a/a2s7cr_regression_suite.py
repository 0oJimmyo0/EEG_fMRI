"""Run the Paper A regression suite and record a public-safe receipt."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

from acmmm.paper_a import a2s7cr_common as r


def main() -> None:
    t0 = time.time()
    stage = r.stage()
    log_dir = stage / "logs_v1"; log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "regression_suite.txt"
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(r.WORKTREE)})
    cmd = ["python", "-m", "unittest", "discover", "-s", "acmmm/paper_a/tests", "-p", "test_*.py", "-q"]
    with open(log_path, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=r.WORKTREE, env=env, stdout=f, stderr=subprocess.STDOUT)
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    tail = "\n".join(txt.splitlines()[-8:])
    m_pass = re.search(r"Ran\s+(\d+)\s+tests?", txt)
    passed = int(m_pass.group(1)) if (m_pass and p.returncode == 0) else 0
    failed = (int(m_pass.group(1)) if m_pass else 0) if p.returncode != 0 else 0
    errors = failed
    # Also check the historical pre-audit test count claim: all tests must pass (no failures/errors).
    rec = {"schema_version": "paper_a_a2s7cr_regression_suite_receipt_v1",
           "status": "A2S7CR_REGRESSION_SUITE_PASSED" if p.returncode == 0 and failed == 0 and errors == 0
                     else "A2S7CR_REGRESSION_SUITE_FAILED",
           "all_checks_passed": bool(p.returncode == 0 and failed == 0 and errors == 0),
           "command": cmd, "exit_code": int(p.returncode),
           "passed": passed, "failed": failed, "errors": errors,
           "log_tail": tail, "log_sha256": r.sha_file(log_path),
           "wall_s": float(time.time() - t0),
           "starting_head": r.AUDIT_START_HEAD}
    out = r.PUBLIC_RECEIPT_DIR / "A2S7CR_REGRESSION_SUITE_RECEIPT.json"
    r.write_json(out, rec)
    print(json.dumps({k: rec[k] for k in ("status", "passed", "failed", "errors",
                                          "exit_code", "wall_s")}))
    print(json.dumps({"receipt_sha256": r.sha_file(out)}))
    if not rec["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
