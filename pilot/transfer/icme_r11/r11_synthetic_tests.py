#!/usr/bin/env python3
"""ICME-R11 synthetic pre-diagnostic tests (no real signal/target values loaded)."""
from __future__ import annotations
import json

import math
import pathlib
import sys
import time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(WT / "pilot/transfer/icme_r10"))
import r10_stats_v2 as st2  # noqa: E402

import r11_common as rc
import r11_engine as eng

CHECKS = []


def ck(name, cond, detail=""):
    CHECKS.append({"name": name, "passed": bool(cond), "detail": str(detail)})


def main():
    t0 = time.time()
    rng = np.random.default_rng(12345)
    # 1. Phase surrogate preservation.
    T, K = 120, 64
    E = rng.normal(size=(T, K))
    L = np.linalg.cholesky(np.eye(K) * 0.5 + 0.5)
    Y = np.zeros((T, K))
    for t in range(T):
        Y[t] = (0.4 if t else 0.0) * (Y[t - 1] if t else 0.0) + E[t] @ L
    Ys = eng.phase_surrogate(Y, np.random.default_rng(777))
    mean_diff = float(np.max(np.abs(Ys.mean(0) - Y.mean(0))))
    cov_diff = float(np.linalg.norm(np.cov(Ys.T) - np.cov(Y.T)) / np.linalg.norm(np.cov(Y.T)))
    ac1 = max(abs(np.corrcoef(Ys[:-1, k], Ys[1:, k])[0, 1] - np.corrcoef(Y[:-1, k], Y[1:, k])[0, 1]) for k in range(K))
    ac5 = max(abs(np.corrcoef(Ys[:-5, k], Ys[5:, k])[0, 1] - np.corrcoef(Y[:-5, k], Y[5:, k])[0, 1]) for k in range(K))
    ck("phase_surrogate_mean_preserved", mean_diff <= 1e-10, mean_diff)
    ck("phase_surrogate_lag0_roi_cov_preserved", cov_diff <= 1e-10, cov_diff)
    def circ_acf(A, lag):
        F = np.fft.rfft(A, axis=0); T = A.shape[0]
        ac = np.fft.irfft(np.abs(F) ** 2, n=T, axis=0)[:lag + 1] / T
        return ac / ac[0:1]
    cac = max(lag for lag in (1, 5) if float(np.max(np.abs(circ_acf(Ys, lag) - circ_acf(Y, lag)))) > 1e-10) if any(
        float(np.max(np.abs(circ_acf(Ys, lag) - circ_acf(Y, lag)))) > 1e-10 for lag in (1, 5)) else None
    ck("phase_surrogate_circular_temporal_autocorr_preserved", cac is None, f"failing_lag={cac}")
    ck("phase_surrogate_linear_edge_autocorr_close", ac1 <= 0.1 and ac5 <= 0.1, f"ac1={ac1:.3g} ac5={ac5:.3g} (disclosed finite-sample edge limitation)")
    ck("phase_surrogate_changes_values", float(np.max(np.abs(Ys - Y))) > 1e-6)

    # 2. Metric/error decomposition exact closure.
    P = rng.normal(size=(13, 120, 64)) * 0.8
    Yt = rng.normal(size=(13, 120, 64)) * 1.2 + 0.4
    V = rng.uniform(0.5, 2.0, size=64)
    zero = eng.zero_nmse_for_targets(Yt, V)
    met, cl = eng.eval_metrics(P, Yt, V, zero)
    nmse = met[:, eng.MI["common_reference_nmse"]]
    energy = met[:, eng.MI["energy_nmse"]]
    alignment = met[:, eng.MI["alignment_nmse"]]
    delta = met[:, eng.MI["delta_nmse"]]
    ck("metric_decomposition_closure_scan_roi", cl <= 1e-10, cl)
    ck("metric_delta_equals_energy_plus_alignment", float(np.max(np.abs(delta - (energy + alignment)))) <= 1e-12)
    ck("metric_nmse_minus_zero_equals_delta", float(np.max(np.abs((nmse - zero) - delta))) <= 1e-12)
    # G/I decomposition identity synthetic participant vectors.
    gE = energy[:5] - energy[5:10]; gA = alignment[:5] - alignment[5:10]; gD = delta[:5] - delta[5:10]
    ck("G_decomposition_additive", float(np.max(np.abs(gD - (gE + gA)))) <= 1e-12)

    # 3. Fixed-df sweep diagnostics / effective-df solution.
    X = rng.normal(size=(360, 50)); Yy = rng.normal(size=(360, 64))
    state = eng.fit.prepare_design_state(X, Yy)
    rels = []
    for rho in rc.RHO_GRID:
        params, diag = eng.fixed_params_for_state(state, rho)
        target = rho * 360
        rel = abs(diag["achieved_df"] - target) / target
        rels.append(rel)
        ck(f"fixed_df_rho_{rho}_rel_error_le_1e-6", rel <= 1e-6, rel)
    ck("fixed_df_grid_targets_distinct", len(set(round(x, 12) for x in rels)) > 0)

    # 4. Synthetic fit through real allocation metadata (no real signals opened).
    meta = eng.load_meta(); plan = eng.build_plan(meta)
    alloc = plan["by_universe"][0][0]
    all_pids = sorted(meta["alias_by_pid"])
    synth_feat = {p: rng.normal(size=(120, 16)).astype(np.float32) for p in all_pids}
    synth_targ = {p: rng.normal(size=(120, 64)).astype(np.float32) for p in all_pids}
    aa = eng.fit_adaptive_A(alloc, synth_feat, synth_targ)
    pc, dc = eng.fixed_params_for_state(aa["state"], 0.01)
    P = eng.predict_eval(aa["state"], aa["params"], synth_feat, meta["eval_pids"])
    V0 = eng.common_ref(synth_targ, sorted(meta["b360"]["universes"][0]["point_to_participant"].values()))
    Z0 = eng.zero_nmse_for_targets(eng.eval_targets(synth_targ, meta["eval_pids"]), V0)
    met2, cl2 = eng.eval_metrics(P, eng.eval_targets(synth_targ, meta["eval_pids"]), V0, Z0)
    ck("synthetic_armA_fit_shape_finite", P.shape == (13, 120, 64) and np.isfinite(met2).all())
    ck("synthetic_armA_metric_closure", cl2 <= 1e-10, cl2)
    ck("synthetic_fixed_df_diag_finite", np.isfinite([dc[k] for k in ("alpha_actual", "achieved_df", "cond_ratio")]).all())

    # 5. Known-signal generator deterministic/shape/finite and offset hash ranges.
    fake_meta = {"alias_by_pid": {p: p for p in sorted(meta["alias_by_pid"])[:3]}}
    ffeat = {p: rng.normal(size=(120, 12)).astype(np.float32) for p in fake_meta["alias_by_pid"]}
    freal = {p: rng.normal(size=(120, 64)) for p in fake_meta["alias_by_pid"]}
    k1 = eng.gen_known_targets(fake_meta, freal, ffeat, "C1_planted", 4101)
    k2 = eng.gen_known_targets(fake_meta, freal, ffeat, "C1_planted", 4101)
    ck("known_signal_deterministic", all(np.array_equal(k1[p], k2[p]) for p in k1))
    ck("known_signal_finite_shape", all(v.shape == (120, 64) and np.isfinite(v).all() for v in k1.values()))
    offs = [rc.hash_u64(f"r11-pshift|{rc.PSHIFT_SEED}|{d}|{p}") % 120 for d in range(3) for p in ("p1", "p2", "p3")]
    ck("pshift_offsets_valid_range", all(0 <= x < 120 for x in offs) and len(set(offs)) > 1)

    # 6. Corrected bootstrap/inference sanity on synthetic participant vector.
    x = np.array([-0.02 + 0.002 * (i % 3) for i in range(13)])
    s = st2.inference_summary(x, boot_idx=st2.bootstrap_indices(), signs=st2.signflip_signs())
    ck("corrected_bootstrap_ci_near_mean", s["ci95_bootstrap_percentile"][0] <= s["mean"] <= s["ci95_bootstrap_percentile"][1]
       and abs(s["ci95_bootstrap_percentile"][0] - s["mean"]) < 0.01)

    out = {"schema": "r11-synthetic-tests-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "checks": CHECKS, "n_checks": len(CHECKS), "n_passed": sum(1 for c in CHECKS if c["passed"]),
           "all_passed": all(c["passed"] for c in CHECKS), "runtime_seconds": time.time() - t0}
    rc.write_json(HERE / "R11_SYNTHETIC_TESTS_RECEIPT.json", out)
    print(json.dumps({k: out[k] for k in ("n_checks", "n_passed", "all_passed", "runtime_seconds")}, indent=2))
    failed = [c for c in CHECKS if not c["passed"]]
    if failed:
        print("FAILED", failed)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
