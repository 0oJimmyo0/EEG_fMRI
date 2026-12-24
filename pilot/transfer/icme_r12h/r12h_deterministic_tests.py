#!/usr/bin/env python3
"""ICME-R12H pre-freeze deterministic parity/interface tests (no full grids)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12h_common as rc  # noqa: E402
import r12h_engine as eng  # noqa: E402
import r12h_generator as gen  # noqa: E402

R10_DIR = rc.WT / "pilot/transfer/icme_r10"
R11_DIR = rc.WT / "pilot/transfer/icme_r11"
P6B1_DIR = rc.WT / "pilot/transfer/p6/p6b1"
for d in (R10_DIR, R11_DIR, P6B1_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(rc.R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(rc.R9B_PRIV))
import r10_readout_lib as rl  # noqa: E402
import p6b1_fitting as fit  # noqa: E402
import r11_engine as r11  # noqa: E402


def main() -> int:
    checks = []

    def check(name, ok, detail=None):
        checks.append({"name": name, "ok": bool(ok), "detail": detail if detail is not None else {}})

    bundle = gen.load_bundle()
    meta = bundle["meta"]
    signals = gen.build_teacher_signals(bundle["features"])
    check("bundle_allocation_count", len(bundle["allocations"]) == 360,
          {"n": len(bundle["allocations"])})
    labels = np.asarray([a["label"] for a in bundle["allocations"]])
    check("allocation_label_counts", all(int(np.sum(labels == lab)) == 120 for lab in rc.ALLOC_LABELS),
          {lab: int(np.sum(labels == lab)) for lab in rc.ALLOC_LABELS})
    check("eval_indices_count", len(bundle["eval_indices"]) == 13,
          {"n": len(bundle["eval_indices"])})
    check("universe_core_count", len(bundle["universe_core"]) == 10
          and all(len(x) == 9 for x in bundle["universe_core"]), {})
    check("feature_dims", all(bundle["features"][r].shape == (23, 120, {"C1": 380, "C2": 1140, "F1": 800, "F2": 800}[r])
                              for r in rc.REPS), {r: list(bundle["features"][r].shape) for r in rc.REPS})
    # Allocation contract: support slices, total budget, shared universe sets
    ok_budget = True
    for a in bundle["allocations"]:
        if int(a["lengths"].sum()) != 360:
            ok_budget = False
        if np.any(a["offsets"] < 0) or np.any(a["offsets"] + a["lengths"] > 120):
            ok_budget = False
    check("allocation_budget_slices", ok_budget, {})
    # Teacher invariants/recoverability minimal
    sig_rms = [float(np.sqrt(np.mean(signals[k] ** 2))) for k in sorted(signals)]
    sig_tmean = [float(np.max(np.abs(signals[k].mean(axis=1)))) for k in sorted(signals)]
    check("teacher_unit_rms", max(abs(x - 1.0) for x in sig_rms) <= 1e-9, {"rms": sig_rms})
    check("teacher_temporal_demean", max(sig_tmean) <= 1e-10, {"max": max(sig_tmean)})
    # residual determinism and normalization
    e1 = gen.generate_residual_draws("correlated", 2, "test")
    e2 = gen.generate_residual_draws("correlated", 2, "test")
    er = gen.generate_residual_draws("iid", 1, "reference")
    check("residual_determinism", np.array_equal(e1, e2), {})
    check("residual_rms", abs(float(np.sqrt(np.mean(e1[0] ** 2))) - 1.0) <= 1e-12
          and abs(float(np.sqrt(np.mean(er[0] ** 2))) - 1.0) <= 1e-12, {})
    check("residual_namespace_disjoint", not np.array_equal(e1, gen.generate_residual_draws("correlated", 2, "reference")[:2]), {})
    # Engine parity on allocation 0/C1 with synthetic targets (condition 1)
    raw_plan = rl.build_allocation_plan(meta)
    raw_alloc = raw_plan["allocations"][0]
    alloc = bundle["allocations"][0]
    pc = eng.precompute_allocation(alloc, bundle["features"]["C1"], bundle["eval_indices"],
                                   signals, sorted(signals.keys()), bundle["universe_core"])
    active = [rc.COND_BY_NAME[n] for n in rc.PRIMARY_COND_NAMES]
    E = e1[0]
    folds = eng.compute_inner_curves(pc, E, active)
    res = eng.evaluate_draw_metrics(pc, E, active, signals, fold_scores=folds)
    cond = active[1]
    Yall = gen.combined_target(signals[rc.signal_key(cond["teacher"], cond["mapping"])],
                               E, cond["c_s"], cond["c_e"])
    targets = {p: Yall[i] for i, p in enumerate(bundle["pids_sorted_private"])}
    features_dict = {p: bundle["features"]["C1"][i].astype(np.float32)
                     for i, p in enumerate(bundle["pids_sorted_private"])}
    eval_pids = [bundle["pids_sorted_private"][i] for i in bundle["eval_indices"]]
    out = rl.predict_allocation(raw_alloc, features_dict, targets, eval_pids, arms=("A", "H", "C"))
    Ytrain = Yall[alloc["train_pid_idx"], alloc["train_frame_idx"], :]
    # Compare selected alpha and predictions against R10 production (float32 output tolerance)
    for ai, arm in ((0, "A"), (1, "H"), (2, "C")):
        alpha_ours = float(pc["candidates"][int(res["alpha_idx"][1, ai])])
        alpha_r10 = float(out["arm_meta"][arm]["selected_alpha_normalized"])
        P_ours = (pc["L_maps"][int(res["alpha_idx"][1, ai])] @ Ytrain).reshape(13, 120, 64)
        diff = float(np.max(np.abs(P_ours - out["predictions"][arm])))
        check(f"r10_prediction_parity_{arm}", abs(alpha_ours - alpha_r10) <= 1e-12 and diff <= 1e-6,
              {"alpha_ours": alpha_ours, "alpha_r10": alpha_r10, "max_abs_pred_diff": diff})
    # fixed_norm100 parity with p6b1 fit_outer
    segs, _ = rl._segments_from_plan(raw_alloc, features_dict, targets)
    outer = fit.fit_outer(segs, alpha_normalized=100.0)
    P_fixed = np.stack([fit.predict_params(outer["state"], outer["params"],
                                           np.asarray(features_dict[p], dtype=np.float64))
                        for p in eval_pids], axis=0)
    P_fixed_ours = (pc["L_maps"][pc["fixed_norm_index"]] @ Ytrain).reshape(13, 120, 64)
    diff_fixed = float(np.max(np.abs(P_fixed - P_fixed_ours)))
    check("fixed_norm100_parity", diff_fixed <= 1e-10, {"max_abs_pred_diff": diff_fixed})
    # Inner curve parity with p6b1 inner_selection on this condition/alloc
    inner_folds = rl.inner_folds_for_universe(raw_alloc["universe"], sorted(raw_alloc["pids"]))
    inner = fit.inner_selection(segs, inner_folds, alpha_grid=rc.ALPHA_GRID,
                                pca_rank=None, budget=360, return_states=False)
    curve_p6 = np.asarray([inner["alpha_curve_by_string"][str(a)] for a in rc.ALPHA_GRID])
    curve_ours = folds[:, 1, :].mean(axis=0)
    diff_curve = float(np.max(np.abs(curve_p6 - curve_ours)))
    check("inner_curve_parity", diff_curve <= 1e-12 and
          int(res["grid_idx_A"][1]) == int(np.argmin(curve_p6)), {"max_curve_diff": diff_curve})
    # H restricted selection parity
    h_sel_p6 = float(fit.arm_h_selection_from_arm_a(inner)["selected_alpha_normalized"])
    h_sel_ours = float(rc.ALPHA_GRID_HIST[res["grid_idx_H"][1]])
    check("arm_h_selection_parity", abs(h_sel_p6 - h_sel_ours) <= 1e-12,
          {"H_p6": h_sel_p6, "H_ours": h_sel_ours})
    # fixed_df mapping parity
    c_map_p6 = fit.fixed_df_mapping(outer["state"], rc.FIXED_DF_RHO)
    check("fixed_df_mapping_parity",
          abs(float(c_map_p6["alpha_actual"]) - pc["c_alpha_norm"] * 360.0) <= 1e-8
          and abs(float(c_map_p6["achieved_df"]) - pc["c_achieved_df"]) <= 1e-8,
          {"alpha_norm_ours": pc["c_alpha_norm"],
           "alpha_norm_p6": float(c_map_p6["alpha_actual"]) / 360.0})
    # CV 1-SE synthetic fixture exact rule
    fs = np.zeros((3, 2, 13), dtype=np.float64)
    # cond0: best at idx5 mean 1.0, fold scores [0.8,1.0,1.2] SE=.2, threshold=1.2; eligible idx 5..8?
    fs[:, 0, :] = 2.0
    fs[:, 0, 5] = [0.8, 1.0, 1.2]
    for j, v in enumerate([1.10, 1.10, 1.20, 1.30], start=6):
        fs[:, 0, j] = [v - 0.05, v, v + 0.05]
    # cond1: all fold identical -> best mean=0.5 at idx4 and idx7=0.5 tie lowest idx4; eligible means <=0.5 includes idx4,7 choose max idx7
    fs[:, 1, :] = 3.0
    fs[:, 1, 4] = 0.5; fs[:, 1, 7] = 0.5
    sel = eng.select_arms_from_curves(fs)
    check("cv1se_rule_fixture", int(sel["CV1SE_grid_idx"][0]) == 7 and int(sel["CV1SE_grid_idx"][1]) == 7
          and int(sel["A_grid_idx"][1]) == 4, {
              "cv_idx": sel["CV1SE_grid_idx"].tolist(), "A_idx": sel["A_grid_idx"].tolist(),
              "se": sel["se_best"].tolist()})
    # Verify actual CV1SE output eligible/largest for all active conditions in this fixture draw
    ok_cv = True
    mean_curve = folds.mean(axis=0)
    for c in range(len(active)):
        b = int(res["grid_idx_A"][c])
        se = float(np.std(folds[:, c, b], ddof=1) / np.sqrt(3.0))
        thr = float(mean_curve[c, b] + se)
        elig = np.where(mean_curve[c] <= thr)[0]
        if int(res["grid_idx_CV1SE"][c]) != int(elig.max()):
            ok_cv = False
    check("cv1se_actual_eligibility", ok_cv, {})
    # Metrics parity with p6b1 scan + R11 eval_metrics
    P_A = (pc["L_maps"][int(res["alpha_idx"][1, 0])] @ Ytrain).reshape(13, 120, 64)
    core_idx = pc["core_idx"]
    V = Yall[core_idx].reshape(-1, 64).var(axis=0, ddof=0)
    ybar = Ytrain.mean(axis=0)
    pm, cl = eng.participant_metrics(P_A, Yall[bundle["eval_indices"]], V, ybar)
    scan, cl2, _ = rl.scan_metrics(P_A[0], Yall[bundle["eval_indices"][0]], V)
    diffs_scan = [abs(pm[0, 0] - scan["common_reference_nmse"]),
                  abs(pm[0, 1] - scan["raw_mse"]),
                  abs(pm[0, 8] - scan["pearson_r"]),
                  abs(pm[0, 9] - scan["r2_eval"])]
    check("metrics_p6b1_scan_parity", max(diffs_scan) <= 1e-12 and cl <= 1e-12,
          {"max_abs_diff": max(diffs_scan), "closure": cl})
    zero_p = r11.zero_nmse_for_targets(Yall[bundle["eval_indices"]], V)
    r11m, r11cl = r11.eval_metrics(P_A.astype(np.float32), Yall[bundle["eval_indices"]], V, zero_p)
    # R11 metric names positions: 0 nmse,1 raw_mse,2 pearson_r,3 r2_eval,9 energy,10 alignment,11 delta,12 zero
    d11 = max(abs(float(np.mean(r11m[:, 0])) - float(np.mean(pm[:, 0]))),
              abs(float(np.mean(r11m[:, 9])) - float(np.mean(pm[:, 2]))),
              abs(float(np.mean(r11m[:, 10])) - float(np.mean(pm[:, 3]))),
              abs(float(np.mean(r11m[:, 12])) - float(np.mean(pm[:, 4]))))
    check("metrics_r11_engine_parity", d11 <= 1e-6 and r11cl <= 1e-10,
          {"max_abs_diff": d11, "r11_closure": r11cl})
    batch_diff = max(abs(float(res["metrics"][1, 0, k]) - float(np.mean(pm[:, k])))
                     for k in range(len(rc.METRICS)))
    check("batch_vs_direct_metrics_parity", batch_diff <= 1e-12,
          {"max_abs_diff": batch_diff, "batch_closure": res["max_closure"]})
    # improvement identities
    imp_zero_ok = np.max(np.abs(pm[:, 6] - (pm[:, 4] - pm[:, 0]))) <= 1e-14
    imp_tm_ok = np.max(np.abs(pm[:, 7] - (pm[:, 5] - pm[:, 0]))) <= 1e-14
    check("improvement_identity", bool(imp_zero_ok and imp_tm_ok), {})
    # Task1 audit JSON exists and passed
    audit_path = HERE / "R12H_TASK1_TEACHER_AUDIT.json"
    audit = rc.load_json(audit_path) if audit_path.is_file() else None
    check("task1_audit_pass", bool(audit and audit.get("status") == "PASS" and audit.get("n_fail") == 0),
          {"n_pass": audit.get("n_pass") if audit else None, "n_checks": audit.get("n_checks") if audit else None})
    n_pass = int(sum(c["ok"] for c in checks))
    out = {"schema": "icme-r12h-deterministic-tests-v1", "stage": rc.STAGE,
           "created_utc": rc.now_utc(), "n_checks": len(checks), "n_pass": n_pass,
           "n_fail": len(checks) - n_pass,
           "status": "PASS" if n_pass == len(checks) else "FAIL", "checks": checks}
    rc.write_json(HERE / "R12H_DETERMINISTIC_TESTS.json", out)
    print(f"Deterministic tests {out['status']} {n_pass}/{len(checks)}")
    if out["status"] != "PASS":
        for c in checks:
            if not c["ok"]:
                print("FAIL", c)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
