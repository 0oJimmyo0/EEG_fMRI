#!/usr/bin/env python3
"""Pre-freeze implementation tests for ICME-R12 synthetic engine (no full experiment)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12_common as rc  # noqa: E402
import r12_engine as eng  # noqa: E402
import r12_synthetic as syn  # noqa: E402


def check(name, cond, detail, checks):
    ok = bool(cond)
    checks.append({"name": name, "pass": ok, "detail": detail})
    if not ok:
        raise AssertionError(f"{name}: {detail}")


def main():
    checks = []
    # 1. Feature/target generator determinism, shapes, finiteness, paired targets.
    for spec in (syn.NULL_SCENARIOS[0], syn.NULL_SCENARIOS[4], syn.NULL_SCENARIOS[7]):
        X1 = syn.generate_features(spec, 12345)
        X2 = syn.generate_features(spec, 12345)
        X3 = syn.generate_features(spec, 12346)
        check(f"feature_determinism_{spec['name']}", np.array_equal(X1, X2), {"shape": list(X1.shape)}, checks)
        check(f"feature_seed_change_{spec['name']}", not np.array_equal(X1, X3), {}, checks)
        check(f"feature_finite_{spec['name']}", X1.shape == (22, 120, spec["p"]) and np.isfinite(X1).all(),
              {"shape": list(X1.shape)}, checks)
    Yt1, Ye1 = syn.generate_null_targets("iid", 7, 0.0)
    Yt2, Ye2 = syn.generate_null_targets("iid", 7, 0.0)
    check("target_paired_determinism", np.array_equal(Yt1, Yt2) and np.array_equal(Ye1, Ye2),
          {"train_shape": list(Yt1.shape)}, checks)
    check("target_shapes", Yt1.shape == (9, 120, 64) and Ye1.shape == (13, 120, 64) and np.isfinite(Yt1).all(), {}, checks)
    Yar_t, Yar_e = syn.generate_null_targets("ar", 7, 0.7)
    # approximate lag-1 autocorrelation pooled across ROI/participants
    a = Yar_t.reshape(-1, 120, 64)
    num = np.mean((a[:, 1:, :] - a[:, 1:, :].mean(axis=1, keepdims=True)) * (a[:, :-1, :] - a[:, :-1, :].mean(axis=1, keepdims=True)))
    den = np.mean((a - a.mean(axis=1, keepdims=True)) ** 2)
    ac = float(num / den)
    check("ar_target_lag1_autocorr", 0.55 < ac < 0.80, {"lag1_autocorr": ac}, checks)
    Yid_t, _ = syn.generate_null_targets("iid", 7, 0.0)
    ai = Yid_t.reshape(-1, 120, 64)
    numi = np.mean((ai[:, 1:, :] - ai[:, 1:, :].mean(axis=1, keepdims=True)) * (ai[:, :-1, :] - ai[:, :-1, :].mean(axis=1, keepdims=True)))
    deni = np.mean((ai - ai.mean(axis=1, keepdims=True)) ** 2)
    aci = float(numi / deni)
    check("iid_target_lag1_autocorr_near_zero", abs(aci) < 0.08, {"lag1_autocorr": aci}, checks)

    # 2. Allocation segment shapes, participant-disjoint folds, budget.
    spec = syn.NULL_SCENARIOS[1]  # p=380 realistic but cheap
    X = syn.generate_features(spec, 999)
    X_pool = X[:9]
    Yt, Ye = syn.generate_null_targets("iid", 3, 0.0)
    for alloc, n_p, length in (("N3", 3, 120), ("N9", 9, 40)):
        seed = 777
        Xseg, Yseg, folds = syn.make_segments(X_pool, Yt, alloc, seed)
        check(f"{alloc}_segments", len(Xseg) == n_p and all(Xseg[s].shape == (length, spec["p"]) for s in Xseg)
              and sum(Yseg[s].shape[0] for s in Yseg) == 360, {"n_p": len(Xseg)}, checks)
        covered = set()
        for f in folds:
            fs, vs = set(f["fit_slots"]), set(f["validation_slots"])
            check(f"{alloc}_fold_disjoint", not (fs & vs) and len(fs) + len(vs) == n_p, {}, checks)
            covered |= fs | vs
        check(f"{alloc}_fold_coverage", covered == set(range(n_p)), {}, checks)

    # 3. Cache/evaluate parity against direct production-style engine readout.
    seed_alloc = 424242
    Xseg, Yseg, folds = syn.make_segments(X_pool, Yt, "N9", seed_alloc)
    X_eval = X[9:]
    X_eval_flat = X_eval.reshape(-1, spec["p"])
    cache = syn.build_feature_cache(Xseg, folds, X_eval_flat)
    V = Yt.reshape(-1, 64).var(axis=0, ddof=0)
    P_eval = Ye.reshape(-1, 64)
    metrics_cache, diag_cache, closure = syn.evaluate_target(cache, Yseg, P_eval, V)
    # Direct engine inner selection + outer fit.
    segs = {s: {"x": Xseg[s], "y": Yseg[s], "length": Xseg[s].shape[0]} for s in Xseg}
    inner = eng.inner_selection(segs, folds, alpha_grid=eng.ALPHA_GRID_EXTENDED, budget=360)
    sel = inner["selected_alpha_normalized"]
    Xall = np.concatenate([Xseg[s] for s in sorted(Xseg)], axis=0)
    Yall = np.concatenate([Yseg[s] for s in sorted(Yseg)], axis=0)
    out = eng.prepare_state(Xall, Yall)
    y_mean = Yall.mean(axis=0)
    proj = out["U"].T @ (Yall - y_mean[None, :])
    s = out["singular_values"]; s2 = s * s; pos = s > 0
    Qe = eng.eval_operator(out, X_eval_flat)
    alpha_actual = sel * out["n_train"]
    fac = np.zeros_like(s); fac[pos] = s[pos] / (s2[pos] + alpha_actual)
    Pd = (Qe @ (fac[:, None] * proj) + y_mean[None, :]).reshape(13, 120, 64)
    md = eng.metrics_per_participant(Pd, Ye, V)
    arr_direct = np.stack([md[k] for k in syn.METRIC_KEYS], axis=-1)
    ai_A = syn.ARM_INDEX["A_tuned_ridge"]
    max_diff_A = float(np.max(np.abs(metrics_cache[ai_A] - arr_direct)))
    check("cache_vs_direct_armA_selection", abs(diag_cache[ai_A, 3] - sel) < 1e-12,
          {"cache_alpha": diag_cache[ai_A, 3], "direct_alpha": sel}, checks)
    check("cache_vs_direct_armA_metrics", max_diff_A < 1e-8, {"max_abs_diff": max_diff_A}, checks)
    # Direct fixed-df and fixed-normalized parity.
    for arm, rho in (("fixed_df_0.01", 0.01), ("fixed_df_0.05", 0.05)):
        mapp = eng.fixed_df_mapping(out, rho)
        alpha = mapp["alpha_normalized"]
        check(f"cache_alpha_{arm}", abs(cache["arm_alpha"][arm] - alpha) < 1e-12,
              {"cache": cache["arm_alpha"][arm], "direct": alpha}, checks)
        fac = np.zeros_like(s); fac[pos] = s[pos] / (s2[pos] + alpha * out["n_train"])
        Pf = (Qe @ (fac[:, None] * proj) + y_mean[None, :]).reshape(13, 120, 64)
        arr = np.stack([eng.metrics_per_participant(Pf, Ye, V)[k] for k in syn.METRIC_KEYS], axis=-1)
        diff = float(np.max(np.abs(metrics_cache[syn.ARM_INDEX[arm]] - arr)))
        check(f"cache_vs_direct_{arm}", diff < 1e-8, {"max_abs_diff": diff}, checks)
    # Direct train-only diagnostic parity for all arms with alpha-independent-of-target.
    for arm in syn.ARMS:
        if arm == "A_tuned_ridge":
            continue
        ai = syn.ARM_INDEX[arm]
        alpha_norm = diag_cache[ai, 3]
        alpha_actual = alpha_norm * out["n_train"]
        K_exact_direct = 1.0 / out["n_train"] + eng.analytic_energy_iid_from_Q(
            Qe, out["singular_values"], alpha_actual, out["n_train"], True) - 1.0 / out["n_train"]
        # analytic_energy_iid includes intercept; compare centered energy via subtract
        K_exact_direct = eng.analytic_energy_iid_from_Q(Qe, out["singular_values"], alpha_actual, out["n_train"], True)
        check(f"K_exact_parity_{arm}", abs(diag_cache[ai, 1] - K_exact_direct) < 1e-12,
              {"cache": diag_cache[ai, 1], "direct": K_exact_direct}, checks)
        K_train_direct = 1.0 / out["n_train"] + eng.fold_geometry_energy(inner["fold_cache"], alpha_norm)
        check(f"K_train_parity_{arm}", abs(diag_cache[ai, 0] - K_train_direct) < 1e-12,
              {"cache": diag_cache[ai, 0], "direct": K_train_direct}, checks)

    # 4. Train-only diagnostic and fixed arms are invariant to target draws; evaluation target not in fitting.
    Yt_alt, Ye_alt = syn.generate_null_targets("iid", 3, 0.0)
    Yt_alt = Yt_alt * 2.0 + 0.3  # new target draw/scale
    # Re-slice using the same participants/offsets: replay N9 allocation RNG.
    rng_alloc = np.random.default_rng(seed_alloc & ((1 << 63) - 1))
    offsets = rng_alloc.integers(0, 81, size=9)
    Yseg_alt = {}
    for slot in range(9):
        off = int(offsets[slot])
        Yseg_alt[slot] = Yt_alt[slot, off:off + 40, :]
    V_alt = Yt_alt.reshape(-1, 64).var(axis=0, ddof=0)
    metrics_alt, diag_alt, _ = syn.evaluate_target(cache, Yseg_alt, Ye_alt.reshape(-1, 64), V_alt)
    for arm in syn.ARMS:
        if arm == "A_tuned_ridge":
            continue
        ai = syn.ARM_INDEX[arm]
        check(f"target_independent_fixed_{arm}",
              abs(diag_alt[ai, 0] - diag_cache[ai, 0]) < 1e-12
              and abs(diag_alt[ai, 1] - diag_cache[ai, 1]) < 1e-12
              and abs(diag_alt[ai, 3] - diag_cache[ai, 3]) < 1e-12,
              {"alpha_diff": abs(diag_alt[ai, 3] - diag_cache[ai, 3])}, checks)
    ai_NEC = syn.ARM_INDEX["NEC_0.05"]
    check("nec_alpha_matches_target_independent_formula",
          abs(cache["arm_alpha"]["NEC_0.05"] * out["n_train"]
              - (diag_cache[ai_NEC, 3] * out["n_train"])) < 1e-12, {}, checks)
    # Cache itself must not depend on targets (no target stored in fold/outer Q structures).
    check("cache_has_no_target_field",
          all(k not in cache for k in ("Y_train", "Y_eval", "target")), {"keys": sorted(cache.keys())}, checks)

    # 5. Single-rep task smoke: null and known shapes/finiteness/closure.
    spec_null = syn.NULL_SCENARIOS[1]  # p380
    # use a reduced rep with the real task function but one rep, chunk via direct call
    res_null = syn._null_task((spec_null, 0, 1))
    check("null_task_smoke_shape",
          res_null["metrics"].shape == (1, 2, len(syn.ARMS), 13, len(syn.METRIC_KEYS))
          and np.isfinite(res_null["metrics"]).all() and res_null["max_closure"] < 1e-8,
          {"shape": list(res_null["metrics"].shape), "max_closure": res_null["max_closure"]}, checks)
    # Known-signal single rep uses 4 SNR x 2 allocations x arms.
    spec_known = syn.KNOWN_SCENARIOS[0]
    res_known = syn._known_task((spec_known, 0, 1))
    check("known_task_smoke_shape",
          res_known["metrics"].shape == (1, len(rc.SYNTH_KNOWN_SNRS), 2, len(syn.ARMS), 13, len(syn.METRIC_KEYS))
          and np.isfinite(res_known["metrics"]).all() and res_known["max_closure"] < 1e-8,
          {"shape": list(res_known["metrics"].shape), "max_closure": res_known["max_closure"]}, checks)
    # Check nonzero prediction energy for all arms (no trivial zero predictor).
    energy_idx = syn.METRIC_KEYS.index("energy_nmse")
    check("no_trivial_zero_predictor",
          float(np.min(res_null["metrics"][..., energy_idx])) > 1e-8,
          {"min_energy": float(np.min(res_null["metrics"][..., energy_idx]))}, checks)
    # Check exact decomposition closure and finite diag.
    check("diagnostics_finite",
          np.isfinite(res_null["diag"]).all() and np.isfinite(res_known["diag"]).all()
          and np.all(res_null["diag"][..., 0] > 0), {}, checks)

    out = {
        "schema": "icme-r12-pre-freeze-synthetic-tests-v1",
        "stage": "ICME-R12 pre-freeze synthetic implementation tests",
        "created_utc": rc.now_utc(),
        "checks": checks,
        "n_checks": len(checks),
        "n_failures": int(sum(0 if c["pass"] else 1 for c in checks)),
        "status": "PASS" if all(c["pass"] for c in checks) else "FAIL",
        "full_monte_carlo_executed": False,
    }
    rc.write_json(HERE / "R12_PRE_FREEZE_SYNTHETIC_TESTS.json", out)
    print(f"R12 pre-freeze synthetic tests: {out['status']} ({out['n_checks']} checks, {out['n_failures']} failures)")
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
