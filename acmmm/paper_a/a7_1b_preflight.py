"""A7-1B Step 1 — Preflight verification and cohort/reference audit (CPU-only, zero training/inference)."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import time

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R_DIR = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
A71A_BUNDLE = os.path.join(DATA, "paper_a-a7_1a", "a7_1a_manifests_and_schedules_private.json")
A51C2_CKPT = os.path.join(DATA, "paper_a-a5_1c2", "checkpoints")
A52A_CKPT = os.path.join(DATA, "paper_a-a5_2a", "checkpoints")
A52A_MAN = os.path.join(DATA, "paper_a-a5_2a", "a5_2a_manifests_and_schedules_private.json")
OUT_PRIV = os.path.join(DATA, "paper_a-a7_1b")

EXPECTED_A71A_SHA = "7f4e2bc8a6c854c53bdd529afa55eb0f85d788b3f1861b923f23a14716c54c15"
SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = ["TB_R4_d0", "TB_R4_d1", "TB_R4_d2"]
PREDS = ["in|s", "of|s", "on|s", "wearing|o"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)

    actual_sha = sha256_file(A71A_BUNDLE)
    assert actual_sha == EXPECTED_A71A_SHA, f"SHA mismatch: {actual_sha}"
    bundle = json.load(open(A71A_BUNDLE))
    a52a = json.load(open(A52A_MAN))

    arm_by_id = {v["arm_id"]: v for v in bundle["unique_arms"].values()}
    scheds = bundle["schedules"]
    fa = bundle["family_a_interventions"]
    fb4 = bundle["family_b_b60p4"]
    fb2 = bundle["family_b_b62p2"]
    inf = bundle["family_b_infeasible"]

    assert len(fa) == 960 and len(fb4) == 303 and len(fb2) == 115 and len(inf) == 62
    assert len(fa) + len(fb4) + len(fb2) == 1378
    assert len(bundle["unique_arms"]) == 1796

    # Check u0 & REPLAY128 checkpoints + bg schedules exist
    for sd in SEEDS:
        assert os.path.exists(os.path.join(A51C2_CKPT, f"CONTROLLED__MUL__s{sd}__e10.pt"))
        assert str(sd) in a52a["bg_sched_idx"]
        assert len(a52a["bg_sched_idx"][str(sd)]) == 160
        for u in (80, 160):
            assert os.path.exists(os.path.join(A52A_CKPT, f"REPLAY128__s{sd}__u{u}.pt"))

    # Verify structural integrity of all 1,378 interventions
    for label, lst, core_n, sub_n, tgt_n in [("FA", fa, 60, 4, 4), ("FB4", fb4, 60, 4, 4), ("FB2", fb2, 62, 2, 6)]:
        for r in lst:
            assert r["shared_core_size"] == core_n and r["substitution_size"] == sub_n
            la = arm_by_id[r["local_arm_id"]]
            da = arm_by_id[r["distant_arm_id"]]
            assert la["pair_keys"][:core_n] == da["pair_keys"][:core_n]
            assert la["schedule_key"] == da["schedule_key"] == r["schedule_key"]
            assert r["schedule_key"] in scheds
            assert len(r["target_pair_keys"]) == tgt_n
            tset = set(r["target_pair_keys"])
            assert not (tset & set(la["pair_keys"])) and not (tset & set(da["pair_keys"]))
            assert len(set(r["cohorts"]["INIT_FAIL"]) | set(r["cohorts"]["INIT_MAST"])) == tgt_n

    # Check whether opposite Family A rotations provide exact matched direct references
    # For (seed, draw, focal_comp, r): target is trained directly in local_arm of (seed, draw, focal_comp, 1-r).
    # Exact match requires IDENTICAL shared core B60, IDENTICAL distant arm (alt_comp), AND IDENTICAL schedule_key.
    fa_idx = {(r["seed"], r["draw"], r["focal_comp"], r["focal_rotation"]): r for r in fa}
    opp_core_eq = 0
    opp_sched_eq = 0
    opp_exact_direct = 0
    opp_target_trained = 0
    for r in fa:
        opp = fa_idx[(r["seed"], r["draw"], r["focal_comp"], 1 - r["focal_rotation"])]
        la = arm_by_id[r["local_arm_id"]]
        opp_la = arm_by_id[opp["local_arm_id"]]
        if set(r["target_pair_keys"]) <= set(opp_la["pair_keys"][60:]):
            opp_target_trained += 1
        c_eq = (la["pair_keys"][:60] == opp_la["pair_keys"][:60])
        s_eq = (r["schedule_key"] == opp["schedule_key"])
        if c_eq:
            opp_core_eq += 1
        if s_eq:
            opp_sched_eq += 1
        if c_eq and s_eq and set(r["target_pair_keys"]) <= set(opp_la["pair_keys"][60:]):
            opp_exact_direct += 1

    # Report actual remaining INIT_FAIL / INIT_MAST target counts by family, seed, draw, predicate
    cohort_rows = []
    fam_totals = {}
    for fam_name, lst in [("FAMILY_A_B60P4", fa), ("FAMILY_B_B60P4", fb4), ("FAMILY_B_B62P2", fb2)]:
        n_int = len(lst)
        n_empty_fail = sum(1 for r in lst if len(r["cohorts"]["INIT_FAIL"]) == 0)
        n_empty_mast = sum(1 for r in lst if len(r["cohorts"]["INIT_MAST"]) == 0)
        tot_fail = sum(len(r["cohorts"]["INIT_FAIL"]) for r in lst)
        tot_mast = sum(len(r["cohorts"]["INIT_MAST"]) for r in lst)
        fam_totals[fam_name] = {
            "n_interventions": n_int,
            "n_empty_init_fail": n_empty_fail,
            "n_nonempty_init_fail": n_int - n_empty_fail,
            "n_empty_init_mast": n_empty_mast,
            "total_init_fail_targets": tot_fail,
            "total_init_mast_targets": tot_mast,
            "total_all_targets": tot_fail + tot_mast,
        }
        for sd in SEEDS:
            for dk in DRAWS:
                for pr in PREDS:
                    sub = [r for r in lst if r["seed"] == sd and r["draw"] == dk and r["predicate"] == pr]
                    if not sub:
                        continue
                    cohort_rows.append({
                        "family": fam_name,
                        "seed": sd,
                        "draw": dk,
                        "predicate": pr,
                        "n_interventions": len(sub),
                        "n_empty_init_fail": sum(1 for r in sub if len(r["cohorts"]["INIT_FAIL"]) == 0),
                        "n_empty_init_mast": sum(1 for r in sub if len(r["cohorts"]["INIT_MAST"]) == 0),
                        "total_init_fail": sum(len(r["cohorts"]["INIT_FAIL"]) for r in sub),
                        "total_init_mast": sum(len(r["cohorts"]["INIT_MAST"]) for r in sub),
                        "total_all": sum(len(r["cohorts"]["ALL"]) for r in sub),
                    })

    csv_path = os.path.join(P, "A7_1B_PREFLIGHT_COHORTS.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cohort_rows[0].keys()))
        w.writeheader()
        w.writerows(cohort_rows)

    receipt = {
        "schema_version": "paper_a_a7_1b_preflight_receipt_v1",
        "stage": "A7-1B",
        "date": "2027-01-01",
        "status": "A7_1B_PREFLIGHT_PASS",
        "a7_1a_bundle_sha256_verified": actual_sha,
        "n_interventions_verified": 1378,
        "n_unique_arms_verified": 1796,
        "replay128_checkpoints_verified": True,
        "u0_checkpoints_verified": True,
        "family_cohort_totals": fam_totals,
        "opposite_rotation_direct_check": {
            "n_family_a": len(fa),
            "opp_target_trained_in_local_sub": opp_target_trained,
            "opp_shared_core_equal": opp_core_eq,
            "opp_schedule_key_equal": opp_sched_eq,
            "opp_exact_matched_direct_available": opp_exact_direct,
            "verdict": "AVAILABLE" if opp_exact_direct == len(fa) else "UNAVAILABLE_SCHEDULE_DIFFERS",
        },
        "preflight_csv_sha256": sha256_file(csv_path),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A7_1B_PREFLIGHT_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"A7_1B_PREFLIGHT_PASS: totals={fam_totals}, opp_direct={receipt['opposite_rotation_direct_check']}, elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
