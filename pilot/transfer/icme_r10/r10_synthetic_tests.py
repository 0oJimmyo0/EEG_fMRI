#!/usr/bin/env python3
"""ICME-R10 synthetic fixtures and mathematical verification suite.

Never opens R9B participant signal, target or feature caches. CPU suite tests
representation math, Ridge/SVD parity, effective-df mapping, metric closure,
allocation/fold isolation with synthetic arrays, and statistical helpers.
GPU suite tests official-source/checkpoint identities and deterministic forward
shapes for F1/F2 and all R1/R2 random seeds on synthetic waveforms.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np

import r10_common as c
import r10_readout_lib as rl
import r10_stats as st

WT = c.WT
for _d in [str(WT / "pilot/transfer/p6/p6a1"), str(WT / "pilot/transfer/p6/p6b1"),
           str(WT / "pilot/transfer/p6/p6c")]:
    if _d not in sys.path:
        sys.path.insert(0, _d)


def _check(results: list[dict[str, Any]], name: str, cond: bool, detail: str = "") -> None:
    results.append({"name": name, "passed": bool(cond), "detail": detail})


def cpu_suite() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    rng = np.random.default_rng(20261222)
    # 1. Conventional extraction math against independent Welch.
    from p6a1_conventional import extract_c1, extract_c2
    waves = rng.normal(scale=15.0, size=(3, 19, 3200)).astype(np.float32)
    c1 = extract_c1(waves, n_channels=19)
    c2 = extract_c2(waves, n_channels=19)
    _check(checks, "C1_shape_3x380", c1.shape == (3, 380) and np.isfinite(c1).all())
    _check(checks, "C2_shape_3x1140", c2.shape == (3, 1140) and np.isfinite(c2).all())
    from scipy.signal import welch
    fr, dens = welch(waves[0].astype(np.float64).reshape(19, 4, 800), fs=200.0, nperseg=400, axis=-1)
    bands = [(0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
    manual = np.stack([np.log(np.maximum(dens[..., (fr >= lo) & (fr < hi)].sum(-1), 1e-12)) for lo, hi in bands], axis=-1)
    manual = manual.transpose(1, 0, 2).reshape(380)  # block, channel, band
    _check(checks, "C1_independent_welch_match", float(np.max(np.abs(c1[0] - manual))) <= 1e-5,
           f"max_abs={float(np.max(np.abs(c1[0] - manual))):.3e}")
    _check(checks, "C2_equals_C1_plus_760_cov", c2.shape[1] == 380 + 760 and
           float(np.max(np.abs(c2[:, :380] - c1))) == 0.0)
    c1b = extract_c1(waves, n_channels=19)
    c2b = extract_c2(waves, n_channels=19)
    _check(checks, "conventional_repeat_exact", bool(np.array_equal(c1, c1b) and np.array_equal(c2, c2b)))

    # 2. Ridge/SVD vs independent scikit-learn Ridge after train-only standardization.
    from p6b1_fitting import prepare_design_state, ridge_params, predict_params, fixed_df_mapping
    from sklearn.linear_model import Ridge
    X = rng.normal(size=(90, 20)); Y = rng.normal(size=(90, 64))
    X[:, 0] = 5.0  # zero-variance feature
    state = prepare_design_state(X, Y)
    alpha_actual = 0.7
    params = ridge_params(state, alpha_actual)
    Xeval = rng.normal(size=(11, 20)); Xeval[:, 0] = 5.0
    pred = predict_params(state, params, Xeval)
    mean = X.mean(axis=0); sd = X.std(axis=0, ddof=0); sd = np.where(sd <= 0, 1.0, sd)
    Z = (X - mean) / sd; Zev = (Xeval - mean) / sd
    sk = Ridge(alpha=alpha_actual, solver="svd", fit_intercept=True).fit(Z, Y)
    pred_sk = sk.predict(Zev)
    _check(checks, "ridge_svd_prediction_matches_sklearn", float(np.max(np.abs(pred - pred_sk))) <= 1e-8,
           f"max_abs={float(np.max(np.abs(pred - pred_sk))):.3e}")
    _check(checks, "ridge_zero_variance_column_handled", bool(abs(params["coef"][0, 0]) <= 1e-12))
    _check(checks, "standardization_ddof0_zero_var_scale1", bool(state["zero_variance_columns"][0] and
           state["feature_scale"][0] == 1.0))
    mp = fixed_df_mapping(state, 0.01)
    _check(checks, "armC_fixed_df_mapping_rel_error_le_1e-6",
           mp["target_rel_error"] <= 1e-6 and mp["achieved_df"] > 0,
           f"target_df={mp['target_df']:.4f} rel={mp['target_rel_error']:.3e}")

    # 3. Metric definitions and scan/ROI decomposition closure.
    Yt = rng.normal(size=(120, 64)) * 1.3 + 0.4
    ref = Yt.var(axis=0, ddof=0) * 1.7
    Pcopy = Yt.copy(); Pzero = np.zeros_like(Yt); Pmean = np.tile(Yt.mean(axis=0), (120, 1))
    m_copy, cl_copy, _ = rl.scan_metrics(Pcopy, Yt, ref)
    m_zero, cl_zero, _ = rl.scan_metrics(Pzero, Yt, ref)
    m_mean, cl_mean, _ = rl.scan_metrics(Pmean, Yt, ref)
    _check(checks, "metric_copy_nmse0_r1_r2_1",
           abs(m_copy["common_reference_nmse"]) <= 1e-12 and abs(m_copy["pearson_r"] - 1) <= 1e-12
           and abs(m_copy["r2_eval"] - 1) <= 1e-12)
    manual_nmse_zero = float(np.mean((Yt ** 2).mean(axis=0) / ref))
    _check(checks, "metric_zero_predictor_manual_nmse",
           abs(m_zero["common_reference_nmse"] - manual_nmse_zero) <= 1e-12)
    _check(checks, "metric_constant_prediction_r0_flag",
           abs(m_zero["pearson_r"]) <= 1e-12 and m_zero["constant_prediction_roi_count"] == 64
           and abs(m_mean["constant_prediction_roi_count"] - 64) <= 0)
    _check(checks, "metric_decomposition_closure",
           max(cl_copy, cl_zero, cl_mean) <= 1e-10, f"max={max(cl_copy, cl_zero, cl_mean):.3e}")
    try:
        bad = Yt.copy(); bad[:, 0] = 3.0
        rl.scan_metrics(Pmean, bad, ref)
        zero_var_failed_closed = False
    except RuntimeError:
        zero_var_failed_closed = True
    _check(checks, "metric_zero_variance_target_fails_closed", zero_var_failed_closed)

    # 4. Allocation/fold isolation with synthetic arrays on the frozen R9B metadata.
    meta = c.load_r9b_metadata()
    plan = rl.build_allocation_plan(meta)
    _check(checks, "allocation_plan_360_B360_only", len(plan["allocations"]) == 360)
    all_pids = sorted(meta["alias_by_pid"])
    synth_features = {pid: rng.normal(size=(120, 12)).astype(np.float32) for pid in all_pids}
    synth_targets = {pid: rng.normal(size=(120, 64)).astype(np.float32) for pid in all_pids}
    alloc = plan["by_universe"][0][0]
    res1 = rl.predict_allocation(alloc, synth_features, synth_targets, meta["eval_pids"], arms=("A", "H", "C"))
    _check(checks, "synthetic_allocation_pred_shapes",
           all(v.shape == (13, 120, 64) and np.isfinite(v).all() for v in res1["predictions"].values()))
    # Eval target perturbation must not change predictions.
    pert_targets = {p: v.copy() for p, v in synth_targets.items()}
    for p in meta["eval_pids"]:
        pert_targets[p] = pert_targets[p] + 999.0
    res2 = rl.predict_allocation(alloc, synth_features, pert_targets, meta["eval_pids"], arms=("A", "H", "C"))
    same = all(np.array_equal(res1["predictions"][a], res2["predictions"][a]) for a in ("A", "H", "C"))
    _check(checks, "eval_targets_never_enter_fit_or_predictions", bool(same))
    # Perturb an unallocated training participant feature -> predictions unchanged.
    allocated = set(alloc["pids"]); unalloc = sorted(set(meta["train_pids"]) - allocated)
    pert_feat = {p: v.copy() for p, v in synth_features.items()}
    for p in unalloc:
        pert_feat[p] = pert_feat[p] + 123.0
    res3 = rl.predict_allocation(alloc, pert_feat, synth_targets, meta["eval_pids"], arms=("A", "H", "C"))
    same3 = all(np.array_equal(res1["predictions"][a], res3["predictions"][a]) for a in ("A", "H", "C"))
    _check(checks, "unallocated_training_features_not_used", bool(same3))
    # Perturb one eval participant's features -> only that participant's predictions change.
    pert_feat2 = {p: v.copy() for p, v in synth_features.items()}
    j = 0; pj = meta["eval_pids"][j]
    pert_feat2[pj] = pert_feat2[pj] + 5.0
    res4 = rl.predict_allocation(alloc, pert_feat2, synth_targets, meta["eval_pids"], arms=("A", "H", "C"))
    changed_only = True
    for a in ("A", "H", "C"):
        diff = np.abs(res4["predictions"][a].astype(np.float64) - res1["predictions"][a].astype(np.float64))
        changed_only &= bool(diff[j].max() > 0 and all(diff[k].max() == 0 for k in range(13) if k != j))
    _check(checks, "eval_participants_independent_at_prediction", changed_only)
    # All three allocations sizes and inner folds disjoint/proper.
    fold_ok = True
    for a in plan["by_universe"][0][:3]:
        pids = sorted(a["pids"]); folds = rl.inner_folds_for_universe(a["universe"], pids)
        for f in folds:
            fold_ok &= len(f["validation_slots"]) == len(pids) // 3 and len(f["fit_slots"]) == 2 * (len(pids) // 3)
            fold_ok &= not (set(f["fit_slots"]) & set(f["validation_slots"]))
        fold_ok &= sum(a["segments"][p]["length"] for p in pids) == 360
    _check(checks, "inner_folds_participant_disjoint_exact_frames", fold_ok)
    # Repeating allocation is deterministic.
    res1b = rl.predict_allocation(alloc, synth_features, synth_targets, meta["eval_pids"], arms=("A", "H", "C"))
    _check(checks, "synthetic_allocation_deterministic", all(
        res1["arm_meta"][a]["selected_alpha_normalized"] == res1b["arm_meta"][a]["selected_alpha_normalized"]
        and np.array_equal(res1["predictions"][a], res1b["predictions"][a]) for a in ("A", "H", "C")))

    # 5. Statistical helpers and synthetic known/null-effect classification.
    boot = st.bootstrap_indices()
    signs = st.signflip_signs()
    known = np.array([-0.02 + 0.002 * (i % 3) for i in range(13)], dtype=float)
    s_known = st.inference_summary(known, boot_idx=boot, signs=signs)
    cls_known = st.classify_allocation_replication(s_known)
    _check(checks, "stats_known_negative_effect_recovered", cls_known["label"] == "SUPPORTED",
           f"mean={s_known['mean']:.4f} ci={s_known['ci95_t']}")
    null = np.array([0.001 * (-1) ** i for i in range(13)], dtype=float)
    s_null = st.inference_summary(null, boot_idx=boot, signs=signs)
    cls_null = st.classify_allocation_replication(s_null)
    _check(checks, "stats_null_effect_not_supported", cls_null["label"] != "SUPPORTED")
    pos = -known
    cls_pos = st.classify_allocation_replication(st.inference_summary(pos, boot_idx=boot, signs=signs))
    _check(checks, "stats_opposite_effect_classified_contradictory",
           cls_pos["label"] == "CONTRADICTORY_OPPOSITE_DIRECTION")
    holm = st.holm_adjust({"a": 0.01, "b": 0.04, "c": 0.2})
    _check(checks, "stats_holm_monotone_and_bounded",
           all(0 <= v <= 1 for v in holm.values()) and holm["a"] >= 0.03 and holm["c"] >= 0.2)
    _check(checks, "stats_participant_unit_n13",
           s_known["n"] == 13 and s_known["bootstrap_replicates"] == 10000 and s_known["signflip_n_assignments"] == 8192)
    return {"suite": "cpu", "checks": checks, "n_checks": len(checks),
            "n_passed": sum(1 for x in checks if x["passed"]),
            "all_passed": all(x["passed"] for x in checks),
            "sealed_data_accessed": False}


def gpu_suite() -> dict[str, Any]:
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU suite requires one CUDA GPU")
    if "A6000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("GPU suite requires A6000")
    device = torch.device("cuda")
    paths = c.asset_paths()
    checks: list[dict[str, Any]] = []
    import p6a1_cbramod as cb
    import p6a1_labram as lb
    # Checkpoint/source identity through official loaders.
    cb_model, cb_info = cb.load_cbramod(paths["CBRA_MOD_SOURCE"], paths["CBRA_MOD_CHECKPOINT"], device)
    lb_model, lb_info, vocab = lb.load_labram(paths["LABRAM_SOURCE"], paths["LABRAM_CHECKPOINT"], device)
    _check(checks, "F1_official_source_checkpoint_loaded_state",
           cb_info.get("loaded_state_sha256") == c.MODEL_ASSETS["F1"]["loaded_state_sha256"]
           and cb_info.get("checkpoint_sha256") == c.MODEL_ASSETS["F1"]["checkpoint_sha256"])
    _check(checks, "F2_official_source_checkpoint_loaded_state_f02",
           lb_info.get("loaded_state_sha256") == c.MODEL_ASSETS["F2"]["loaded_state_sha256"]
           and lb_info.get("checkpoint_sha256") == c.MODEL_ASSETS["F2"]["checkpoint_sha256"]
           and lb_info.get("f02_fingerprint_matches_historical_audit") is True)
    required_channels = list(c.CHANNELS_19)
    picks = lb.input_chans_for_channels(vocab, required_channels)
    _check(checks, "F2_standard1020_channel_mapping_len20_unique", len(picks) == 20 and picks[0] == 0
           and len(set(picks)) == 20, f"picks={picks}")
    rng = np.random.default_rng(777)
    t = np.arange(3200) / 200.0
    waves = np.empty((4, 19, 3200), dtype=np.float32)
    for i in range(4):
        base = rng.normal(scale=10.0, size=(19, 3200))
        base[:, :] += 8.0 * np.sin(2 * np.pi * (6.0 + i) * t)[None, :]
        waves[i] = base.astype(np.float32)
    cb0 = cb.state_fingerprint(cb_model)
    p1 = cb.encode_pooled(waves, cb_model, device, batch_size=2, autocast_cuda_fp16=True)
    p1b = cb.encode_pooled(waves, cb_model, device, batch_size=2, autocast_cuda_fp16=True)
    _check(checks, "F1_synthetic_shape_finite_deterministic",
           p1["ordered4"].shape == (4, 800) and np.isfinite(p1["ordered4"]).all()
           and bool(np.allclose(p1["ordered4"], p1b["ordered4"], atol=1e-4, rtol=1e-3))
           and cb.state_fingerprint(cb_model) == cb0)
    lb0 = lb.state_fingerprint(lb_model)
    q1 = lb.encode_pooled(waves, lb_model, vocab, list(c.CHANNELS_19), device, batch_size=2, autocast_cuda_fp16=True)
    q1b = lb.encode_pooled(waves, lb_model, vocab, list(c.CHANNELS_19), device, batch_size=2, autocast_cuda_fp16=True)
    _check(checks, "F2_synthetic_shape_finite_deterministic",
           q1["ordered4"].shape == (4, 800) and np.isfinite(q1["ordered4"]).all()
           and bool(np.allclose(q1["ordered4"], q1b["ordered4"], atol=1e-4, rtol=1e-3))
           and lb.state_fingerprint(lb_model) == lb0)
    del cb_model, lb_model
    torch.cuda.empty_cache()
    # Random encoder identities/fingerprints and synthetic forward.
    from p6c_random import build_random_encoder, encode_random_pooled
    for arch, rkey, source in [("F1", "R1", paths["CBRA_MOD_SOURCE"]), ("F2", "R2", paths["LABRAM_SOURCE"])]:
        for seed in c.RANDOM_SEEDS:
            model, info = build_random_encoder(arch, int(seed), pathlib.Path(source), device=device)
            expected = c.MODEL_ASSETS[rkey]["state_fingerprints_sha256"][str(seed)]
            ok = (
                info.get("state_fingerprint_sha256") == expected
                and info.get("key_layout_sha256") == c.MODEL_ASSETS[rkey]["key_layout_sha256"]
                and info.get("checkpoint_loaded") is False
                and info.get("pretrained_state_loaded") is False
                and info.get("tokenizer_quantizer_instantiated") is False
                and info.get("state_fingerprint_after_device_move_matches") is True
            )
            _check(checks, f"{rkey}_seed{seed}_random_fingerprint_no_checkpoint", ok)
            enc = encode_random_pooled(arch, model, waves, device, vocab=vocab,
                                       batch_size=2, autocast_cuda_fp16=True)
            _check(checks, f"{rkey}_seed{seed}_synthetic_shape_finite",
                   enc["ordered4"].shape == (4, 800) and np.isfinite(enc["ordered4"]).all()
                   and bool(np.max(np.abs(enc["ordered4"] - (p1["ordered4"] if arch == "F1" else q1["ordered4"]))) > 1e-6))
            del model
            torch.cuda.empty_cache()
    return {"suite": "gpu", "checks": checks, "n_checks": len(checks),
            "n_passed": sum(1 for x in checks if x["passed"]),
            "all_passed": all(x["passed"] for x in checks),
            "sealed_data_accessed": False,
            "gpu_name": torch.cuda.get_device_name(0), "torch_version": str(torch.__version__),
            "cuda_runtime": str(torch.version.cuda)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", choices=["cpu", "gpu", "all"], default="cpu")
    ap.add_argument("--tag", default="synthetic")
    args = ap.parse_args()
    results = {}
    if args.suite in ("cpu", "all"):
        results["cpu"] = cpu_suite()
    if args.suite in ("gpu", "all"):
        results["gpu"] = gpu_suite()
    all_pass = all(v["all_passed"] for v in results.values())
    receipt = {"schema": "r10-synthetic-tests-receipt-v1", "stage": "ICME-R10",
               "created_utc": c.now_utc(), "suite_requested": args.suite,
               "results": results, "all_passed": all_pass}
    c.write_json(c.PRIV / "receipts" / f"{args.tag}_{args.suite}_private.json", receipt, private=True)
    public = {
        "schema": "r10-synthetic-tests-public-v1", "stage": "ICME-R10",
        "created_utc": receipt["created_utc"], "suite": args.suite,
        "all_passed": all_pass,
        **{k: {"n_checks": v["n_checks"], "n_passed": v["n_passed"],
               "all_passed": v["all_passed"], "failed": [x["name"] for x in v["checks"] if not x["passed"]]}
           for k, v in results.items()},
        "sealed_data_accessed": False,
    }
    c.write_json(c.PRIV / "receipts" / f"{args.tag}_{args.suite}_public.json", public, private=True)
    c.append_resource_event({"stage": f"R10-synthetic-{args.suite}", "status": "PASS" if all_pass else "FAIL",
                             "n_passed": sum(v["n_passed"] for v in results.values()),
                             "n_checks": sum(v["n_checks"] for v in results.values())})
    print(json.dumps(public, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
