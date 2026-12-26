#!/usr/bin/env python3
"""ICME-R12I 0B.C regression tests.

Covers:
1. Distinct source/destination row indices in repaired_v2 sensitivity mapping.
2. Condition-tagged sentinel tensors proving row isolation across primary,
   correlated participant-varying, and iid conditions.
3. Null condition behavior (c_s=0, c_e=1; zero signal contribution).
4. All allocation labels (N3, N6, N9) counts and 360-frame budget.
5. Both draw namespaces (test vs reference) disjointness and determinism.
6. Checkpoint provenance guard (hash/schema check rejects stale/corrupt files).
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import tempfile
import time

import numpy as np

AUDIT_DIR = pathlib.Path(__file__).resolve().parent
WT = AUDIT_DIR.parents[2]
R12H_DIR = WT / "pilot/transfer/icme_r12h"
for d in (R12H_DIR, WT / "pilot/transfer/icme_r10"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import r12h_common as rc  # noqa: E402
import r12h_generator as gen  # noqa: E402
import r12h_sim_repair_v2 as rep2  # noqa: E402


def _verify_checkpoint_provenance(path: pathlib.Path, expected_schema: str, expected_sha256: str) -> tuple[bool, str]:
    """Fail-closed checkpoint provenance check (never trust file existence alone)."""
    if not path.is_file():
        return False, "missing"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    got_sha = h.hexdigest()
    if got_sha != expected_sha256:
        return False, "sha256_mismatch"
    try:
        with np.load(path, allow_pickle=True) as z:
            if "schema" not in z.files or str(z["schema"]) != expected_schema:
                return False, "schema_mismatch"
    except Exception:
        return False, "corrupt_npz"
    return True, "ok"


def main() -> int:
    t0 = time.time()
    checks = []

    def ck(name: str, ok: bool, detail: dict):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # 1. Distinct source/destination indices
    nP = len(rc.PRIMARY_COND_NAMES)
    primary_rows = list(range(nP))
    src = list(rep2.VAR_CORR_SOURCE_ROWS)
    dst = list(rep2.VAR_CORR_DEST_ROWS)
    sens_iid = [rep2.SENS_ROW[n] for n in rep2.IID_NAMES]
    ck(
        "distinct_source_dest_indices",
        len(set(primary_rows) & set(src)) == 0
        and len(set(dst) & set(sens_iid)) == 0
        and len(src) == 9
        and len(dst) == 9
        and src == list(range(10, 19))
        and dst == list(range(1, 10)),
        {"primary_rows": primary_rows, "source_rows": src, "dest_rows": dst, "iid_rows_count": len(sens_iid)},
    )

    # 2. Condition-tagged sentinel tensors proving exact row routing without copying primary rows
    active_names = list(rc.PRIMARY_COND_NAMES) + list(rep2.VAR_CORR_NAMES)
    sentinel_met = np.zeros((len(active_names), len(rc.ARMS), len(rc.METRICS)), dtype=np.float64)
    for i, name in enumerate(active_names):
        sentinel_met[i, :, :] = float(1000 + i)
    sens_dest_buf = np.full((len(rc.SENSITIVITY_COND_NAMES), len(rc.ARMS), len(rc.METRICS)), -1.0, dtype=np.float64)
    sens_dest_buf[dst] = sentinel_met[src]
    # Verify every destination row carries its exact source condition tag (1010..1018), NOT primary (1001..1009)
    expected_tags = np.array([1010.0 + j for j in range(9)], dtype=np.float64)
    got_tags = sens_dest_buf[dst, 0, 0]
    primary_tags = sentinel_met[primary_rows[1:10], 0, 0]
    iid_untouched = np.all(sens_dest_buf[sens_iid] == -1.0)
    ck(
        "condition_tagged_sentinel_routing",
        np.array_equal(got_tags, expected_tags)
        and np.all(got_tags != primary_tags)
        and bool(iid_untouched),
        {"got_tags": got_tags.tolist(), "primary_tags": primary_tags.tolist(), "iid_untouched": bool(iid_untouched)},
    )

    # 3. Null conditions
    null_conds = [c for c in rc.CONDITIONS if c["teacher"] is None]
    null_ok = len(null_conds) == 2 and all(c["c_s"] == 0.0 and c["c_e"] == 1.0 and c["snr"] == 0.0 for c in null_conds)
    dummy_e = np.ones((2, 3, 4), dtype=np.float64) * 2.5
    dummy_y = gen.combined_target(None, dummy_e, 0.0, 1.0)
    ck(
        "null_conditions_zero_signal",
        null_ok and np.array_equal(dummy_y, dummy_e),
        {"null_names": [c["name"] for c in null_conds]},
    )

    # 4. All allocation labels (N3, N6, N9) and 360-frame budget
    bundle = gen.load_bundle(reps=("C1",))
    counts = {"N3": 0, "N6": 0, "N9": 0}
    budgets_ok = True
    eval_set = set(int(x) for x in bundle["eval_indices"])
    disjoint_ok = True
    for alloc in bundle["allocations"]:
        counts[alloc["label"]] += 1
        if int(alloc["lengths"].sum()) != 360:
            budgets_ok = False
        if set(int(x) for x in alloc["slot_pid_idx"]) & eval_set:
            disjoint_ok = False
    ck(
        "all_allocation_labels_and_budget",
        counts == {"N3": 120, "N6": 120, "N9": 120} and budgets_ok and disjoint_ok,
        {"counts": counts, "budgets_ok": budgets_ok, "disjoint_ok": disjoint_ok},
    )

    # 5. Both draw namespaces disjoint and deterministic
    e_test_a = gen.generate_residual_draws("correlated", 1, "test")[0]
    e_test_b = gen.generate_residual_draws("correlated", 1, "test")[0]
    e_ref_a = gen.generate_residual_draws("correlated", 1, "reference")[0]
    e_ref_b = gen.generate_residual_draws("correlated", 1, "reference")[0]
    corr_tr = float(np.corrcoef(e_test_a.ravel(), e_ref_a.ravel())[0, 1])
    ck(
        "both_draw_namespaces_deterministic_and_disjoint",
        np.array_equal(e_test_a, e_test_b)
        and np.array_equal(e_ref_a, e_ref_b)
        and not np.array_equal(e_test_a, e_ref_a)
        and abs(corr_tr) < 0.05,
        {"test_ref_corr": corr_tr},
    )

    # 6. Checkpoint provenance guard (existence alone MUST NOT pass)
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "ckpt.npz"
        np.savez(p, schema=np.asarray("icme-r12i-f64-v1"), val=np.array([1.0, 2.0]))
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        ok_valid, msg_valid = _verify_checkpoint_provenance(p, "icme-r12i-f64-v1", h)
        ok_bad_sha, msg_bad_sha = _verify_checkpoint_provenance(p, "icme-r12i-f64-v1", "0" * 64)
        ok_bad_schema, msg_bad_schema = _verify_checkpoint_provenance(p, "wrong-schema", h)
        # Overwrite with same filename, different content
        np.savez(p, schema=np.asarray("icme-r12i-f64-v1"), val=np.array([9.0, 9.0]))
        ok_tampered, msg_tampered = _verify_checkpoint_provenance(p, "icme-r12i-f64-v1", h)
    # Also document historical existence-only reuse defect in r12h_sim_repair_v2.py
    rep2_src = (R12H_DIR / "r12h_sim_repair_v2.py").read_text(encoding="utf-8")
    legacy_existence_only = ("if dst_path.is_file():" in rep2_src) and ("sha256" not in rep2_src)
    ck(
        "checkpoint_provenance_guard_and_legacy_audit",
        ok_valid and (not ok_bad_sha) and (not ok_bad_schema) and (not ok_tampered),
        {
            "valid": msg_valid,
            "bad_sha": msg_bad_sha,
            "bad_schema": msg_bad_schema,
            "tampered": msg_tampered,
            "legacy_r12h_v2_uses_existence_only_check": bool(legacy_existence_only),
        },
    )

    n_pass = sum(1 for c in checks if c["ok"])
    out = {
        "schema": "icme-r12i-0b-regression-tests-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "status": "PASS" if n_pass == len(checks) else "FAIL",
        "n_checks": len(checks),
        "n_pass": n_pass,
        "n_fail": len(checks) - n_pass,
        "checks": checks,
    }
    (AUDIT_DIR / "R12I_0BC_REGRESSION_TESTS.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[0B.C regression] {out['status']} {n_pass}/{len(checks)}")
    return 0 if out["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
