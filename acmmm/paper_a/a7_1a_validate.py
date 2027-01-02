"""A7-1A — Lightweight standalone validation CLI for manifest bundles."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def validate_manifest_structure(bundle: dict) -> list[str]:
    errs = []
    req = [
        "schema_version", "protocol_sha256", "seeds", "draws", "predicates",
        "family_a_interventions", "family_b_b60p4", "family_b_b62p2",
        "family_b_infeasible", "unique_arms", "schedules",
    ]
    for k in req:
        if k not in bundle:
            errs.append(f"MISSING_KEY:{k}")
    if errs:
        return errs

    arms = bundle["unique_arms"]
    arm_by_id = {v["arm_id"]: v for v in arms.values()}
    scheds = bundle["schedules"]

    for label, lst, exp_core, exp_sub, exp_tgt in [
        ("FA", bundle["family_a_interventions"], 60, 4, 4),
        ("FB4", bundle["family_b_b60p4"], 60, 4, 4),
        ("FB2", bundle["family_b_b62p2"], 62, 2, 6),
    ]:
        for r in lst:
            if r["shared_core_size"] != exp_core or r["substitution_size"] != exp_sub:
                errs.append(f"SIZE_MISMATCH:{label}:{r['intervention_id']}")
                continue
            la = arm_by_id.get(r["local_arm_id"])
            da = arm_by_id.get(r["distant_arm_id"])
            if la is None or da is None:
                errs.append(f"MISSING_ARM:{r['intervention_id']}")
                continue
            if la["pair_keys"][:exp_core] != da["pair_keys"][:exp_core]:
                errs.append(f"SHARED_CORE_MISMATCH:{r['intervention_id']}")
            if len(la["pair_keys"]) != 64 or len(da["pair_keys"]) != 64:
                errs.append(f"ARM_LEN_ERR:{r['intervention_id']}")
            if len(r["target_pair_keys"]) != exp_tgt:
                errs.append(f"TGT_LEN_ERR:{r['intervention_id']}")
            tset = set(r["target_pair_keys"])
            if tset & set(la["pair_keys"]) or tset & set(da["pair_keys"]):
                errs.append(f"TARGET_LEAKAGE:{r['intervention_id']}")
            if r["schedule_key"] not in scheds:
                errs.append(f"MISSING_SCHEDULE:{r['intervention_id']}")
            lp = collections.Counter(p[3] for p in la["pairs"])
            dp = collections.Counter(p[3] for p in da["pairs"])
            if set(lp.values()) != {16} or set(dp.values()) != {16}:
                errs.append(f"PRED_IMBALANCE:{r['intervention_id']}")
            if r["local_arm_id"] == r["distant_arm_id"]:
                errs.append(f"IDENTICAL_LOCAL_DISTANT:{r['intervention_id']}")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate A7-1A manifest bundle")
    ap.add_argument(
        "--bundle",
        default=os.path.join(
            os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"),
            "paper_a-a7_1a",
            "a7_1a_manifests_and_schedules_private.json",
        ),
    )
    ap.add_argument("--expected-sha256", default=None)
    args = ap.parse_args()

    if not os.path.exists(args.bundle):
        print(f"ERROR: bundle not found: {args.bundle}", file=sys.stderr)
        return 1
    actual_sha = sha256_file(args.bundle)
    if args.expected_sha256 and actual_sha != args.expected_sha256:
        print(f"ERROR: sha256 mismatch: {actual_sha} != {args.expected_sha256}", file=sys.stderr)
        return 1
    bundle = json.load(open(args.bundle))
    errs = validate_manifest_structure(bundle)
    if errs:
        print(f"VALIDATION FAILED ({len(errs)} errors): {errs[:10]}", file=sys.stderr)
        return 1
    print(f"VALIDATION PASS: sha256={actual_sha[:16]}... "
          f"FA={len(bundle['family_a_interventions'])} "
          f"FB4={len(bundle['family_b_b60p4'])} "
          f"FB2={len(bundle['family_b_b62p2'])} "
          f"INF={len(bundle['family_b_infeasible'])} "
          f"UNIQ_ARMS={len(bundle['unique_arms'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
