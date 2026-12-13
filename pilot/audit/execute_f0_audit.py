"""Run actual static, shell-syntax and P0 synthetic checks; no signal reads."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from inventory import CLONES, EXTENSIONS, ROOT

SKIP = {".git", ".work", ".venv", "venv", "__pycache__", "node_modules"}


def candidates():
    roots = [ROOT, *(ROOT / name for name in CLONES), ROOT / ".work/working/NeuroBOLT",
             ROOT / ".work/working/UnEBOLT", ROOT / ".work/working/CBraMod"]
    seen = set()
    for top in roots:
        if not top.exists():
            continue
        for path in top.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            rel = path.relative_to(ROOT)
            if any(part in SKIP for part in rel.parts):
                continue
            if rel.as_posix() in seen:
                continue
            seen.add(rel.as_posix())
            yield path


def main():
    result = {"python_compile": [], "shell_syntax": [], "regression_suite": {}, "inventory": {}}
    active_failures = []
    for path in candidates():
        rel = path.relative_to(ROOT).as_posix()
        if path.suffix.lower() == ".py":
            try:
                compile(path.read_text(encoding="utf-8"), rel, "exec")
                status, detail = "PASS", "compile() succeeded"
            except Exception as exc:
                status, detail = "FAIL", f"{type(exc).__name__}: {exc}"
                if rel.startswith(("pilot/p0/", "pilot/audit/")):
                    active_failures.append(rel)
            result["python_compile"].append({"path": rel, "status": status, "detail": detail})
        elif path.suffix.lower() in {".sh", ".sbatch"}:
            check = subprocess.run(["bash", "-n", str(path)], cwd=ROOT, capture_output=True, text=True)
            status = "PASS" if check.returncode == 0 else "FAIL"
            result["shell_syntax"].append({"path": rel, "status": status,
                                           "detail": check.stderr.strip() or "bash -n"})
            if check.returncode and rel.startswith(("pilot/p0/", "pilot/audit/")):
                active_failures.append(rel)

    env = os.environ.copy()
    ordered = ["CBraMod", "pilot/p0", "pilot/cbramod", "pilot/icme", "pilot/stage_c", "pilot/stage_d", "pilot"]
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *(str(ROOT / p) for p in ordered)]) + os.pathsep + env.get("PYTHONPATH", "")
    tests = [
        ([sys.executable, "-m", "unittest", "discover", "-s", "pilot/p0", "-p", "test_*.py"], "p0"),
        ([sys.executable, "-m", "unittest", "discover", "-s", "pilot/audit", "-p", "test_*.py"], "audit"),
    ]
    for command, label in tests:
        test_env = env.copy()
        if label == "audit":
            test_env["PYTHONPATH"] = str(ROOT / "pilot/audit") + os.pathsep + test_env["PYTHONPATH"]
        check = subprocess.run(command, cwd=ROOT, env=test_env, capture_output=True, text=True)
        result["regression_suite"][label] = {"return_code": check.returncode,
                                             "stdout": check.stdout, "stderr": check.stderr,
                                             "status": "PASS" if check.returncode == 0 else "FAIL"}
        if check.returncode:
            active_failures.append(f"test-suite:{label}")

    inv = subprocess.run([sys.executable, "pilot/audit/inventory.py"], cwd=ROOT, env=env,
                         capture_output=True, text=True)
    result["inventory"] = {"return_code": inv.returncode, "stdout": inv.stdout,
                            "stderr": inv.stderr, "status": "PASS" if inv.returncode == 0 else "FAIL"}
    if inv.returncode:
        active_failures.append("script-inventory")
    result["active_scope_status"] = "FAIL" if active_failures else "PASS"
    result["active_failures"] = active_failures
    result["review_coverage"] = {
        "python_files_compiled": len(result["python_compile"]),
        "python_compile_failures": sum(x["status"] == "FAIL" for x in result["python_compile"]),
        "shell_files_checked": len(result["shell_syntax"]),
        "shell_syntax_failures": sum(x["status"] == "FAIL" for x in result["shell_syntax"]),
        "semantic_review_scope": "P0 active paths and four official model source/README contracts; remaining historical scripts inventoried and syntax-checked only",
    }
    out = ROOT / ".work/audit/f0-static-results.json"
    out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    out.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    out.chmod(0o600)
    print(json.dumps({"active_scope_status": result["active_scope_status"],
                      "coverage": result["review_coverage"],
                      "active_failures": active_failures}, sort_keys=True))
    return 0 if not active_failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
