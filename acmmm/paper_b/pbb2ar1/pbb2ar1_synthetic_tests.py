#!/usr/bin/env python3
"""PB-B2A-R1 Task 4 — Synthetic validation of repaired statistical & optimizer machinery."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pbb2ar1_repaired_lib as L

REPO_OUT = os.path.dirname(os.path.abspath(__file__))


def main():
    rng = np.random.default_rng(42)
    results = {}

    # 1. Positive planted signal (same label -> aligned motion)
    n = 60
    y = np.array([0] * 30 + [1] * 30)
    proto = np.array([[2.0, 0.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 0.0]])
    Xv = proto[y] + 0.4 * rng.standard_normal((n, 4))
    Xi = proto[y] + 0.4 * rng.standard_normal((n, 4))
    strata = ["A"] * n
    boxes = [f"b{i}" for i in range(n)]
    pos = L.stratified_similarity_and_cross_modal(Xv, Xi, y, strata, boxes, n_perm=300, seed=42)
    results["positive_signal"] = pos

    # 2. Pure null (independent labels & motion)
    y_null = rng.integers(0, 2, size=n)
    Xv_n = rng.standard_normal((n, 4))
    Xi_n = rng.standard_normal((n, 4))
    null_r = L.stratified_similarity_and_cross_modal(Xv_n, Xi_n, y_null, strata, boxes, n_perm=300, seed=42)
    results["pure_null"] = null_r

    # 3. Worker-confounded Simpson's paradox case (positive within each worker, negative pooled!)
    # Worker 0 favors y=0 with shift +5; Worker 1 favors y=1 with shift -5; within both, y=1 shifts +1
    w_id = np.array([0] * 30 + [1] * 30)
    y_s = np.concatenate([np.array([0] * 24 + [1] * 6), np.array([0] * 6 + [1] * 24)])
    shift_w = np.where(w_id == 0, 5.0, -5.0)[:, None] * np.array([[1, 0, 0, 0]])
    shift_y = np.where(y_s == 0, 0.8, -0.8)[:, None] * np.array([[0, 1, 0, 0]])
    Xv_s = shift_w + shift_y + 0.3 * rng.standard_normal((n, 4))
    Xi_s = shift_w + shift_y + 0.3 * rng.standard_normal((n, 4))
    pooled_s = L.stratified_similarity_and_cross_modal(Xv_s, Xi_s, y_s, ["C"] * n, boxes, n_perm=300, seed=42)
    strat_s = L.stratified_similarity_and_cross_modal(Xv_s, Xi_s, y_s, [f"W{w}" for w in w_id], boxes, n_perm=300, seed=42)
    results["simpsons_pooled"] = pooled_s
    results["simpsons_worker_stratified"] = strat_s

    # 4. Event regime checks (A/B/C)
    r_ok = L.classify_event_regime(t_trans_ms=20000, cur_start_ms=10000, box_start_ms=0, horizon_s=3)
    r_cross = L.classify_event_regime(t_trans_ms=20000, cur_start_ms=15500, box_start_ms=0, horizon_s=3)
    r_after = L.classify_event_regime(t_trans_ms=20000, cur_start_ms=18000, box_start_ms=0, horizon_s=3)
    results["regime_checks"] = {"ok": r_ok, "crosses_earlier_op": r_cross, "cur_starts_after_cutoff": r_after}

    # 5. Optimizer KKT audit on synthetic separable-ish multiclass
    Xs = rng.standard_normal((80, 6))
    ys = rng.integers(0, 4, size=80)
    _, _, audit = L.fit_logreg_l2_audited(Xs, ys, C=1.0, n_classes=4)
    results["logreg_kkt_audit"] = audit

    # 6. Exact loss decomposition identity test
    pb = np.full((10, 3), 1 / 3)
    pa = np.array([[0.7, 0.2, 0.1]] * 10)
    yt = np.array([0, 1, 2, 0, 1, 0, 2, 1, 0, 1])
    ic = np.array([True] * 6 + [False] * 4)
    sc = np.array([10, 10, 10, 2, 2, 0, 10, 2, 0, 0])
    ld = L.decompose_ll_delta(pb, pa, yt, ic, sc)
    results["loss_decomp_identity"] = ld

    checks = {
        "pos_vis_sig": pos["pair_weighted"]["vis_obs"] > 0.3 and pos["pair_weighted"]["vis_p_one_sided"] < 0.05,
        "pos_cm_sig": pos["cross_modal_node_perm"]["spearman_obs"] > 0.3 and pos["cross_modal_node_perm"]["p_one_sided"] < 0.05,
        "null_vis_not_sig": abs(null_r["pair_weighted"]["vis_obs_minus_null"]) < 0.15,
        "simpsons_strat_recovers_positive": strat_s["pair_weighted"]["vis_obs"] > 0.05 and strat_s["pair_weighted"]["vis_p_one_sided"] < 0.05,
        "regime_ok_all_true": r_ok["A_historical_oracle"] and r_ok["B_cutoff_valid"] and r_ok["C_full_window_cur_op"],
        "regime_cross_c_false": r_cross["B_cutoff_valid"] and (not r_cross["C_full_window_cur_op"]),
        "regime_after_b_false": r_after["A_historical_oracle"] and (not r_after["B_cutoff_valid"]),
        "logreg_converged_kkt": audit["success"] and audit["grad_inf"] <= 1e-6,
        "loss_decomp_exact": ld["identity_err_can_dev"] < 1e-12 and ld["identity_err_support"] < 1e-12,
    }
    out = {"schema": "pbb2ar1-synthetic-tests-v1", "all_passed": all(checks.values()), "checks": checks, "details": results}
    with open(os.path.join(REPO_OUT, "CMJ_PBB2AR1_SYNTHETIC_TESTS.json"), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"PBB2AR1_SYN passed={sum(checks.values())}/{len(checks)} all_passed={out['all_passed']}")
    for k, v in checks.items():
        if not v:
            print("  FAIL:", k)


if __name__ == "__main__":
    main()
