#!/usr/bin/env python3
"""Run PB-ASY1 differentiable short-sequence prechecks and save public receipt."""
import hashlib, json, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
PBL = os.path.abspath(os.path.join(HERE, "..", "pbasy"))
cmd = [sys.executable, os.path.join(HERE, "test_pbasy1_unit.py")]
res = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2"))
out = res.stdout + res.stderr
passed = re.findall(r"PASS (\S+)", out)
grads = {m.group(1): float(m.group(2)) for m in re.finditer(r"ARRIVAL_GRAD_OK (True|False) ([0-9.eE+-]+)", out)}
corr = re.search(r"CORRECTABLE_GRAD_OK ([0-9.eE+-]+)", out)
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
rec = {
 "schema": "cmj-pbasy1-precheck-receipt-v1",
 "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
 "status": "PASSED" if (res.returncode == 0 and "PBASY1_UNIT_OK" in out) else "FAILED",
 "tests_passed_names": passed, "tests_passed": len(passed), "returncode": res.returncode,
 "arrival_gradient_max_abs": grads,
 "correctable_gradient_max_abs": float(corr.group(1)) if corr else None,
 "chunk_boundary_truncation_checked": ("CHUNK_TRUNCATION_OK" in out),
 "transport_semantics_checked": ("TRANSPORT_SEMANTICS_OK" in out),
 "source_sha256": {p: sha(os.path.join(PBL, p)) for p in ["pbasy_models.py", "pbasy_common.py"]},
 "test_source_sha256": sha(os.path.join(HERE, "test_pbasy1_unit.py")),
 "stdout_complete_private_log": "pbasy/jobs/precheck_pbasy1.log",
}
with open(os.path.join(HERE, "CMJ_PBASY1_PRECHECK_RECEIPT.json"), "w") as f:
 json.dump(rec, f, indent=2); f.write("\n")
os.makedirs(os.path.join(PBL, "..", "..", "..", "..", "acmmm-data", "paper-b", "pbasy", "jobs"), exist_ok=True) if False else None
open("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbasy/jobs/precheck_pbasy1.log", "w").write(out)
print(json.dumps(rec, indent=2))
sys.exit(0 if rec["status"] == "PASSED" else 1)
