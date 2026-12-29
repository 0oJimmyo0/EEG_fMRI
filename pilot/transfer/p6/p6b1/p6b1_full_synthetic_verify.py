#!/usr/bin/env python3
"""Synthetic/fail-closed verification of new full P6-B1 orchestration, store, scoring and replay code.

Runs without real participant data. Verifies:
- ShardWriter binary/index hashing/readback/refusal behaviors;
- full cache validator/loader complete-contract pass and fail-closed mutation;
- production fitting vs independent replay fitting math (including PCA/fixed-df/Arm H/Arm C/sklearn);
- production scoring helpers vs independent replay metrics/condition/contrast/sign-flip/classification;
- boundary semantics of amended A1 classification.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from p6b1_full_common import (
    ALL_VARIANTS,
    BRIDGE_VARIANTS,
    FULL_CONFIG_PATH,
    GLOBAL_VARIANTS,
    PRIMARY_VARIANTS,
    SUPPORT_COUNT,
    TASK_SPECS,
    FullContractError,
    load_json,
    load_full_feature_arrays,
    sha256_file,
    validate_full_feature_caches,
    write_json,
)
from p6b1_full_store import ShardWriter, read_array_from_index, read_prediction_from_index
import p6b1_fitting as fit
import p6b1_full_replay as rp
import p6b1_full_score as score
from p6b1_common import ALPHA_GRID_EXTENDED, ALPHA_GRID_HISTORICAL, FIXED_DF_RHO

CHECKS = 0
FAILURES: list[str] = []


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILURES.append(msg)


def close(a: Any, b: Any, atol: float = 1e-10, rtol: float = 0.0) -> bool:
    return bool(np.allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), atol=atol, rtol=rtol))


def test_store(tmp_root: Path) -> None:
    root = tmp_root / "store_test"
    w = ShardWriter(root, "toy_task", 0)
    rng = np.random.default_rng(20261220)
    meta = {"schema": "p6b1-full-fit-record-meta-v1", "allocation_id": "toy", "arm": "A", "pca_rank": None,
            "universe": 0, "nested": {"a": 1.5}, "nullable": None}
    arrays = {"coef": rng.normal(size=(7, 64)), "intercept": rng.normal(size=(64,)),
              "feature_mean": rng.normal(size=(7,)), "feature_scale": np.abs(rng.normal(size=(7,))) + 0.1,
              "singular_values": np.linspace(1.0, 0.1, 10)}
    preds = rng.normal(size=(2, SUPPORT_COUNT, 64)).astype(np.float32)
    w.add_record(meta, arrays, preds)
    rec = w.finalize()
    check(rec["record_count"] == 1, "store record count")
    check(rec["artifact_sha256"] == sha256_file(root / rec["artifact_bin_relative"]), "store artifact sha")
    check(rec["prediction_sha256"] == sha256_file(root / rec["prediction_bin_relative"]), "store pred sha")
    for k, arr in arrays.items():
        got = read_array_from_index(root, rec["artifact_index_relative"], "toy_task", 0, 0, k)
        check(np.array_equal(got, arr), f"store array readback {k}")
    gotp, gotrec = read_prediction_from_index(root, rec["artifact_index_relative"], "toy_task", 0, 0)
    check(np.array_equal(gotp, preds) and gotrec["allocation_id"] == "toy", "store prediction readback")
    try:
        ShardWriter(root, "toy_task", 0)
        check(False, "store overwrite refusal")
    except FileExistsError:
        check(True, "store overwrite refusal")
    root2 = tmp_root / "store_nonfinite"
    w2 = ShardWriter(root2, "toy_task", 0)
    bad = dict(arrays); bad["coef"] = bad["coef"].copy(); bad["coef"][0, 0] = np.nan
    try:
        w2.add_record(meta, bad, preds)
        check(False, "store nonfinite artifact refusal")
    except ValueError:
        check(True, "store nonfinite artifact refusal")
    w2._af.close(); w2._pf.close()  # close partially opened handles for temp cleanup
    bad_pred = preds.copy(); bad_pred[0, 0, 0] = np.inf
    root3 = tmp_root / "store_badpred"
    w3 = ShardWriter(root3, "toy_task", 0)
    try:
        w3.add_record(meta, arrays, bad_pred)
        check(False, "store nonfinite prediction refusal")
    except ValueError:
        check(True, "store nonfinite prediction refusal")
    w3._af.close(); w3._pf.close()


def test_cache_validator(tmp_root: Path) -> None:
    root = tmp_root / "cache_test"
    aliases = [f"scan_{i:03d}" for i in range(1, 16)]
    jobs = {
        "conventional": ["C1_ordered", "C1_global", "C2_ordered", "C2_global", "C1_bridge26", "C2_bridge26"],
        "f1f2": ["F1_ordered", "F1_global", "F1_bridge26", "F2_ordered", "F2_global", "F2_bridge26"],
        "m1": ["M1_ordered", "M1_global"],
        "m2": ["M2_native"],
    }
    for alias in aliases:
        d = root / "full" / "features" / alias
        d.mkdir(parents=True, exist_ok=True)
        for job, keys in jobs.items():
            arrays = {"support_frames": np.arange(33, 534, dtype=np.int64)}
            for k in keys:
                arrays[k] = np.zeros((SUPPORT_COUNT, ALL_VARIANTS[k][2]), dtype=np.float32)
            p = d / f"{job}.npz"
            np.savez_compressed(p, **arrays)
            meta = {"schema": "p6b1-full-feature-partial-v1", "job": job, "alias": alias,
                    "variant_keys": sorted(keys), "support_frames_first_last": [33, 533],
                    "bytes": p.stat().st_size, "sha256": sha256_file(p), "target_source_opened": False}
            write_json(d / f"{job}.meta.json", meta, private=True)
    rb = {"all_scan_aliases": aliases}
    summary = validate_full_feature_caches(root, {}, rb)
    check(summary["scan_count"] == 15 and summary["variant_count"] == len(ALL_VARIANTS), "cache validator PASS counts")
    feats = load_full_feature_arrays(root, {}, rb)
    check(len(feats) == 15 and set(feats["scan_001"]) == set(ALL_VARIANTS), "cache loader complete")
    # Fail-closed mutation: target_source_opened flag true.
    mp = root / "full" / "features" / aliases[0] / "m2.meta.json"
    m = load_json(mp); m["target_source_opened"] = True; write_json(mp, m, private=True)
    try:
        validate_full_feature_caches(root, {}, rb)
        check(False, "cache target-free fail-closed")
    except FullContractError:
        check(True, "cache target-free fail-closed")


def test_fitting_parity() -> None:
    rng = np.random.default_rng(20261221)
    dim = 24
    segments = {}
    for slot, L in zip((0, 1, 2), (120, 120, 120)):
        x = rng.normal(size=(L, dim)).astype(np.float64)
        y = rng.normal(size=(L, 64)).astype(np.float64)
        segments[slot] = {"x": x, "y": y, "length": L}
    folds = [{"inner_fold": 0, "fit_slots": [1, 2], "validation_slots": [0]},
             {"inner_fold": 1, "fit_slots": [0, 2], "validation_slots": [1]},
             {"inner_fold": 2, "fit_slots": [0, 1], "validation_slots": [2]}]
    budget = 360
    for K in (None, 8):
        prod_inner = fit.inner_selection(segments, folds, alpha_grid=ALPHA_GRID_EXTENDED, pca_rank=K, budget=budget, return_states=True)
        own_inner = rp.rp_inner_select(segments, folds, budget, K)
        check(float(prod_inner["selected_alpha_normalized"]) == float(own_inner["selected_alpha_normalized"]), f"fitting inner selected alpha K={K}")
        for a in ALPHA_GRID_EXTENDED:
            check(abs(float(prod_inner["alpha_curve_by_string"][str(a)]) - float(own_inner["curve"][float(a)])) <= 1e-10, f"fitting inner curve {K}/{a}")
        check(abs(float(prod_inner["inner_fold_best_agrees_fraction"]) - float(own_inner["inner_fold_best_agrees_fraction"])) <= 1e-15, f"fitting inner agreement K={K}")
        for rec in prod_inner["inner_folds"]:
            st = rec["state"]
            pm = fit.fixed_df_mapping(st, FIXED_DF_RHO)
            om = rp.rp_bisect_fixed_df(st["singular_values"], st["n_train"], FIXED_DF_RHO)
            check(abs(float(pm["target_df"]) - 0.01 * 240) <= 1e-12, "fitting inner fixed-df target")
            check(abs(float(pm["alpha_actual"]) - float(om["alpha_actual"])) / max(om["alpha_actual"], 1e-300) <= 1e-10, "fitting inner fixed-df alpha parity")
            check(abs(float(pm["achieved_df"]) - float(om["achieved_df"])) <= 1e-10, "fitting inner fixed-df df parity")
            check(float(pm["target_rel_error"]) <= 1e-6, "fitting inner fixed-df target rel")
        sel = float(prod_inner["selected_alpha_normalized"])
        prod_outer = fit.fit_outer(segments, alpha_normalized=sel, pca_rank=K)
        Xo = np.concatenate([segments[s]["x"] for s in sorted(segments)], axis=0)
        Yo = np.concatenate([segments[s]["y"] for s in sorted(segments)], axis=0)
        own_state = rp.rp_prepare(Xo, Yo, K)
        own_params = rp.rp_params(own_state, sel * own_state["n_train"])
        check(close(prod_outer["state"]["feature_mean"], own_state["feature_mean"], atol=1e-10), f"fitting outer scaler mean K={K}")
        check(close(prod_outer["state"]["feature_scale"], own_state["feature_scale"], atol=1e-10), f"fitting outer scaler scale K={K}")
        check(close(prod_outer["state"]["singular_values"], own_state["singular_values"], atol=1e-8), f"fitting outer singular K={K}")
        check(close(prod_outer["params"]["coef"], own_params["coef"], atol=1e-8), f"fitting outer coef K={K}")
        check(close(prod_outer["params"]["intercept"], own_params["intercept"], atol=1e-8), f"fitting outer intercept K={K}")
        check(abs(float(prod_outer["achieved_df"]) - rp.rp_df(own_state["singular_values"], sel * own_state["n_train"])) <= 1e-8, f"fitting outer df K={K}")
        if K is not None:
            check(close(prod_outer["state"]["pca"]["explained_variance_ratio"], own_state["pca"]["explained_variance_ratio"], atol=1e-10), "fitting PCA explained")
            check(close(prod_outer["state"]["pca"]["components"], own_state["pca"]["components"], atol=1e-8), "fitting PCA components")
        xe = rng.normal(size=(10, dim))
        check(close(fit.predict_params(prod_outer["state"], prod_outer["params"], xe), rp.rp_predict(own_state, own_params, xe), atol=1e-8), f"fitting outer prediction K={K}")
        # sklearn outer parity (official reference implementation)
        from sklearn.decomposition import PCA
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(Xo); Zf = sc.transform(Xo); Ze = sc.transform(xe)
        if K is not None:
            pca_obj = PCA(n_components=K, svd_solver="full").fit(Zf)
            check(close(pca_obj.explained_variance_ratio_, prod_outer["state"]["pca"]["explained_variance_ratio"], atol=1e-10), "sklearn PCA explained")
            Zf = pca_obj.transform(Zf); Ze = pca_obj.transform(Ze)
        sk = Ridge(alpha=sel * len(Xo), fit_intercept=True, solver="svd").fit(Zf, Yo)
        check(close(sk.coef_.T, prod_outer["params"]["coef"], atol=1e-7), f"sklearn coef parity K={K}")
        check(close(sk.intercept_, prod_outer["params"]["intercept"], atol=1e-8), f"sklearn intercept parity K={K}")
        check(close(sk.predict(Ze), fit.predict_params(prod_outer["state"], prod_outer["params"], xe), atol=1e-6), f"sklearn prediction parity K={K}")
        # Arm H and Arm C outer mappings (for non-PCA)
        if K is None:
            hres = fit.arm_h_selection_from_arm_a(prod_inner)
            own_hist = {float(a): float(own_inner["curve"][float(a)]) for a in ALPHA_GRID_HISTORICAL}
            own_sel_h = min(ALPHA_GRID_HISTORICAL, key=lambda a: (own_hist[float(a)], float(a)))
            check(float(hres["selected_alpha_normalized"]) == float(own_sel_h), "Arm H selected alpha parity")
            pc = fit.fixed_df_mapping(prod_outer["state"], FIXED_DF_RHO)
            oc = rp.rp_bisect_fixed_df(own_state["singular_values"], own_state["n_train"], FIXED_DF_RHO)
            check(abs(float(pc["target_df"]) - 0.01 * len(Xo)) <= 1e-12, "Arm C outer target df")
            check(abs(float(pc["alpha_actual"]) - float(oc["alpha_actual"])) / max(oc["alpha_actual"], 1e-300) <= 1e-10, "Arm C outer alpha parity")
            check(abs(float(pc["achieved_df"]) - float(oc["achieved_df"])) <= 1e-10, "Arm C outer df parity")


def test_metrics_and_aggregation() -> None:
    rng = np.random.default_rng(20261222)
    P = rng.normal(size=(SUPPORT_COUNT, 64)).astype(np.float64)
    Y = P * 0.5 + rng.normal(size=(SUPPORT_COUNT, 64))
    ref = np.abs(rng.normal(size=64)) + 0.5
    fitv = np.abs(rng.normal(size=64)) + 0.4
    pm, proi = score._scan_metrics(P, Y, ref, fitv)
    om, oroi = rp.rp_metrics(P, Y, ref, fitv)
    for k in score.METRIC_NAMES:
        check(abs(float(pm[k]) - float(om[k])) <= 1e-12 * max(1.0, abs(float(pm[k]))), f"metric scalar parity {k}")
    check(close(proi, oroi, atol=1e-12), "metric ROI vector parity")
    check(abs(pm["B2_var"] + pm["A2_var"] + pm["U_var"] - pm["common_reference_nmse"]) <= 1e-10, "metric decomposition BAU closure")
    check(abs(pm["B2_var"] + pm["S2_var"] + pm["R_var"] - pm["common_reference_nmse"]) <= 1e-10, "metric decomposition BSR closure")
    # inverse scaling of common-reference denominator only (all normalized decomposition terms scale inversely)
    pm_scaled, _ = score._scan_metrics(P, Y, ref * 1000.0, fitv)
    check(abs(pm_scaled["common_reference_nmse"] * 1000.0 - pm["common_reference_nmse"]) <= 1e-12, "metric NMSE inverse scaling")
    check(abs(pm_scaled["B2_var"] * 1000.0 - pm["B2_var"]) <= 1e-12, "metric B2 inverse scaling")
    # constant prediction behavior
    Pc = np.repeat(P.mean(axis=0, keepdims=True), SUPPORT_COUNT, axis=0)
    pc, _ = score._scan_metrics(Pc, Y, ref, fitv)
    check(abs(pc["pearson_r"]) <= 1e-15 and abs(pc["prediction_variance"]) <= 1e-15, "constant prediction r=0/var=0")
    try:
        score._scan_metrics(P, np.ones((SUPPORT_COUNT, 64)), ref, fitv)
        check(False, "near-constant target fail-closed")
    except FullContractError:
        check(True, "near-constant target fail-closed")
    # 432-group synthetic condition/contrast parity between production and replay builders.
    groups = set()
    for spec in TASK_SPECS:
        for alloc_budget in (1440, 720, 360):
            for npart in (3, 6, 9):
                for arm in spec["arms"]:
                    if spec["group"] == "pca":
                        for rank in spec["pca_ranks"]:
                            groups.add((spec["group"], spec["variant"], arm, int(rank), alloc_budget, npart))
                    else:
                        groups.add((spec["group"], spec["variant"], arm, None, alloc_budget, npart))
    gkeys = sorted(groups, key=lambda k: (k[0], k[1], k[2], -1 if k[3] is None else k[3], k[4], k[5]))
    check(len(gkeys) == 432, "synthetic group key count 432")
    metric_arrays = {name: rng.normal(loc=1.0, scale=0.1, size=(432, 12, 12)) for name in score.METRIC_NAMES}
    # Ensure positive NMSE-like metrics and random ROI arrays.
    for name in ("common_reference_nmse", "raw_mse", "budget_local_nmse", "B2_var", "A2_var", "U_var", "S2_var", "R_var"):
        metric_arrays[name] = np.abs(metric_arrays[name]) + 0.05
    roi_arrays = np.abs(rng.normal(loc=1.0, scale=0.1, size=(432, 64, 12, 12))) + 0.05
    group_dicts = [{"group": k[0], "variant": k[1], "arm": k[2], "pca_rank": k[3], "budget": k[4], "n_participants": k[5]} for k in gkeys]
    gindex = {k: i for i, k in enumerate(gkeys)}
    puniverse = {p: p // 3 for p in range(12)}
    prod_cond = score.build_condition_summaries(metric_arrays, group_dicts)
    prod_con = score.build_contrasts(metric_arrays, roi_arrays, gindex, group_dicts, puniverse)
    own_cond = {}
    for i, k in enumerate(group_dicts):
        p_vals = metric_arrays["common_reference_nmse"][i].mean(axis=0)
        c = {
            "group": k["group"], "variant": k["variant"], "arm": k["arm"], "pca_rank": k["pca_rank"],
            "budget": k["budget"], "n_participants": k["n_participants"],
            "condition_nmse_mean": float(p_vals.mean()),
            "condition_nmse_participant_sd_sample": float(np.std(p_vals, ddof=1)),
            "condition_nmse_participant_values_sorted_anonymized": [float(x) for x in sorted(p_vals.tolist())],
            "condition_nmse_draw_sd_sample": float(np.std(metric_arrays["common_reference_nmse"][i].mean(axis=1), ddof=1)),
            "per_draw_condition_mean": [float(x) for x in metric_arrays["common_reference_nmse"][i].mean(axis=1).tolist()],
            "metric_means": {name: float(metric_arrays[name][i].mean()) for name in score.METRIC_NAMES},
        }
        for name in score.METRIC_NAMES[1:]:
            c[f"{name}_mean"] = float(metric_arrays[name][i].mean())
        own_cond[f"{k['group']}|{k['variant']}|{k['arm']}|{k['pca_rank']}|B{k['budget']}|N{k['n_participants']}"] = c
    if isinstance(prod_con, dict) and "contrasts" in prod_con and isinstance(prod_con["contrasts"], dict):
        prod_con = prod_con["contrasts"]
    # Stack metric arrays for independent replay contrasts.
    mi = np.stack([metric_arrays[name] for name in score.METRIC_NAMES], axis=1)  # (432,13,12,12)
    own_con = rp.rp_contrasts(mi, roi_arrays, gindex, puniverse)
    tol = {k: float(v) for k, v in load_json(FULL_CONFIG_PATH)["verification_tolerances"].items() if isinstance(v, (int, float))}
    errors: list[str] = []; md: dict[str, float] = {}
    rp._compare_tree(prod_cond, own_cond, "cond", tol, errors, md)
    rp._compare_tree(prod_con, own_con, "contrast", tol, errors, md)
    check(len(errors) == 0, f"condition/contrast production-vs-replay parity errors={errors[:3]}")
    # Sign-flip/Holm production vs replay parity and classification boundaries.
    interactions = {f"I_{r}({b})": list(rng.normal(loc=-0.05, scale=0.02, size=12)) for r in ("C2", "F1", "F2", "M1", "M2") for b in (1440, 720)}
    pd = fit.exact_signflip_holm_diagnostics(interactions)
    od = rp.rp_signflip_holm(interactions)
    prow = {row["contrast_id"]: row for row in pd["rows"]}; orow = {row["contrast_id"]: row for row in od["rows"]}
    check(set(prow) == set(orow), "signflip row names parity")
    for cid in prow:
        for fld in ("observed_mean", "one_sided_signflip_p_arithmetic", "two_sided_signflip_p_arithmetic", "holm_stepdown_value_arithmetic"):
            check(abs(float(prow[cid][fld]) - float(orow[cid][fld])) <= 1e-12, f"signflip parity {cid}/{fld}")
        for fld in ("one_sided_extreme_count_of_4096", "two_sided_extreme_count_of_4096"):
            check(int(prow[cid][fld]) == int(orow[cid][fld]), f"signflip count parity {cid}/{fld}")
    cases = [
        (-0.01, -1e-9, [-0.01] * 9 + [0.0] * 3, [-0.02, -0.02, -0.02, -0.02], "DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"),
        (-0.009999, -1e-9, [-0.01] * 9 + [0.0] * 3, [-0.02, -0.02, -0.02, -0.02], "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"),
        (-0.02, 0.0, [-0.01] * 9 + [0.0] * 3, [-0.02, -0.02, -0.02, -0.02], "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"),
        (-0.02, -1e-9, [-0.01] * 8 + [0.0, 0.0, 0.0, 0.0], [-0.02, -0.02, -0.02, -0.02], "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"),
        (-0.02, -1e-9, [-0.01] * 9 + [0.0] * 3, [-0.02, -0.02, -0.02, 0.0], "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"),
    ]
    for I1440, I720, parts, folds, expected in cases:
        pcl = fit.classify_representation(I1440, I720, parts, folds, technical_invalidation=False)
        ocl = rp.rp_classify(I1440, I720, parts, folds)
        check(pcl["label"] == expected and ocl["label"] == expected, f"classification boundary {I1440}/{I720}")
        check(pcl["criteria"] == ocl["criteria"], "classification criteria parity")
    tech = fit.classify_representation(-0.02, -1e-9, [-0.01] * 12, [-0.02] * 4, technical_invalidation=True)
    check(tech["label"] == "TECHNICAL_INVALID_OR_BLOCKED", "classification technical invalidation label")


def main() -> int:
    tmp_base = os.environ.get("P6B1_SYNTH_TMP")
    with tempfile.TemporaryDirectory(prefix="p6b1-full-synthetic-", dir=tmp_base) as td:
        tmp_root = Path(td)
        test_store(tmp_root)
        test_cache_validator(tmp_root)
    test_fitting_parity()
    test_metrics_and_aggregation()
    passed = len(FAILURES) == 0
    print(json.dumps({"status": "PASS" if passed else "FAIL", "checks": CHECKS, "failures": len(FAILURES),
                      "failure_messages": FAILURES[:20]}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
