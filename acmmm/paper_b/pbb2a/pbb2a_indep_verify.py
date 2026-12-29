#!/usr/bin/env python3
"""PB-B2A Task 5 — Independent verification (ZERO production imports)."""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

FORBIDDEN_PREFIXES = ("pbb2a_", "pbb1_", "pbr1", "pbr2")
PRIV_PBB1 = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
REPO_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb2a"


def main():
    assert not any(m.startswith(FORBIDDEN_PREFIXES) for m in sys.modules)
    checks = []

    def chk(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": str(detail)})

    proto = json.load(open(os.path.join(REPO_OUT, "CMJ_PBB2A_PROTOCOL_FROZEN.json")))
    res = json.load(open(os.path.join(REPO_OUT, "CMJ_PBB2A_RESULTS.json")))
    pbb1 = json.load(open(os.path.join(os.path.dirname(REPO_OUT), "pbb1", "CMJ_PBB1_PROCEDURAL_QUAL_RESULTS.json")))

    # 1. Zero forbidden users accessed
    exp_perm = set(proto["authorized_sensor_access"]["s1_visual_source"]["users"] + proto["authorized_sensor_access"]["u02_exposed_qualification"]["users"])
    chk("only_permitted_users", set(res["permitted_users"]) == exp_perm and len(res["forbidden_users_accessed"]) == 0, str(res["permitted_users"]))

    # 2. Parity with PB-B1 null/exclude counts & within-box transitions
    chk("pbb1_null_8100_parity", res["null_exclude_seconds"]["8100"] == pbb1["null_exclude_seconds"]["8100"], f"{res['null_exclude_seconds']['8100']} vs {pbb1['null_exclude_seconds']['8100']}")
    chk("pbb1_null_8200_parity", res["null_exclude_seconds"]["8200"] == pbb1["null_exclude_seconds"]["8200"], f"{res['null_exclude_seconds']['8200']} vs {pbb1['null_exclude_seconds']['8200']}")
    tot_h3 = sum(res["attrition_by_horizon"]["3"].values())
    chk("pbb1_within_box_count_parity", tot_h3 == pbb1["n_within_box_transitions"], f"{tot_h3} vs {pbb1['n_within_box_transitions']}")

    # 3. Edge support sum identity
    es = res["s1_edge_support_for_u02"]
    chk("u02_edge_support_sum", es["u02_dev_seen_common_ge5_in_s1"] + es["u02_dev_seen_rare_1_to_4_in_s1"] + es["u02_dev_unseen_0_in_s1"] == es["u02_deviation"], str(es))

    # 4. Probe arms evaluated on identical U02 count
    h3 = res["horizon_results"]["3"]
    ns = {arm: h3["source_only_visual_probes"][arm]["u02_all"]["n"] for arm in ("history", "history_timing", "history_visual", "history_timing_visual")}
    chk("probe_identical_u02_events", len(set(ns.values())) == 1 and next(iter(ns.values())) == h3["n_u02_valid_both"], str(ns))

    # 5. Permutation p-values strictly in (0, 1]
    s3 = h3["u02_conditional_similarity"]
    p_ok = all(0.0 < s3[k] <= 1.0 for k in ("vis_perm_p_one_sided", "imu_perm_p_one_sided", "cross_modal_perm_p_one_sided"))
    chk("perm_pvalues_valid_range", p_ok, f"v={s3['vis_perm_p_one_sided']} i={s3['imu_perm_p_one_sided']} cm={s3['cross_modal_perm_p_one_sided']}")

    # 6. Independent check of raw U0206 kpt2d strictly readable & non-empty
    kp = os.path.join(PRIV_PBB1, "U0206", "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", "S0100.json")
    kd = json.load(open(kp))["annotations"]
    chk("u0206_s0100_kpt_nonempty", len(kd) > 1000, f"n={len(kd)}")

    # 7. Task 4 recommendation in allowed set
    allowed_recs = {"PROCEED_TO_TRANSFER_PILOT", "REDESIGN_SOURCE_SUPERVISION", "INSUFFICIENT_SUPPORT", "PAUSE"}
    chk("task4_rec_valid", res["task4_classification"]["recommendation"] in allowed_recs, res["task4_classification"]["recommendation"])

    rec = {
        "schema": "pbb2a-indep-verify-v1",
        "zero_production_imports": True,
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["passed"]),
        "all_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }
    with open(os.path.join(REPO_OUT, "CMJ_PBB2A_FINAL_VERIFICATION_RECEIPT.json"), "w") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    print(f"PBB2A_VERIFY passed={rec['n_passed']}/{rec['n_checks']} all_passed={rec['all_passed']}")
    for c in checks:
        if not c["passed"]:
            print("  FAIL:", c)


if __name__ == "__main__":
    main()
