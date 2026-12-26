#!/usr/bin/env python3
"""ICME-R12G deterministic synthetic fixtures and parity tests for the versioned
reference diagnostic implementation (dataset-branch compatible interface)."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402
import r12g_engine as eng  # noqa: E402
import r12g_dgp as dgp  # noqa: E402
import r12g_reference_diagnostic as ref  # noqa: E402


class Checks:
    def __init__(self): self.items = []
    def check(self, name, cond, detail=None):
        ok = bool(cond)
        self.items.append({"name": name, "pass": ok, "detail": detail})
        if not ok:
            print(f"[FAIL] {name}: {detail}", flush=True)
        return ok


def _generic_manifest_r12f(seed_u64: int):
    m = eng.make_manifest_r12f(seed_u64)
    allocs = {
        "N3": {"pids": list(m["n3_pids"]),
               "offsets": {p: 0 for p in m["n3_pids"]}, "length": 120,
               "folds": m["folds_n3"]},
        "N9": {"pids": list(range(9)),
               "offsets": {p: int(m["n9_offsets"][p]) for p in range(9)}, "length": 40,
               "folds": m["folds_n9"]},
    }
    return {"allocs": allocs}


def _direct_dense_predict_metrics(Xseg, Yseg, Xeval, Yev, V, alpha_norm):
    Xall = np.concatenate([Xseg[s] for s in sorted(Xseg)], axis=0)
    Yall = np.concatenate([Yseg[s] for s in sorted(Yseg)], axis=0)
    fm = Xall.mean(axis=0); fs = Xall.std(axis=0, ddof=0); fs = np.where(fs > 0, fs, 1.0)
    Z = (Xall - fm) / fs; dm = Z.mean(axis=0); Zc = Z - dm
    Zev = (Xeval - fm) / fs - dm
    n = Xall.shape[0]
    W = np.linalg.solve(Zc.T @ Zc + float(alpha_norm) * n * np.eye(Zc.shape[1]),
                        Zc.T @ (Yall - Yall.mean(axis=0)))
    P = Zev @ W + Yall.mean(axis=0)[None, :]
    return eng.metrics_per_participant(P.reshape(Yev.shape), Yev, V)


def run_fixture_r12f_like():
    seed = 20261224
    p = 48
    spec_iso = {"name": "iso", "p": p, "spectrum": "iso", "rho_feat": 0.0, "phi_x": 0.0,
                "shift": 0.0, "spike_rank": 0, "spike_strength": 0.0}
    spec_pl = {"name": "pl", "p": p, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.0,
               "shift": 0.0, "spike_rank": 0, "spike_strength": 0.0}
    Xiso = dgp.generate_features_general(spec_iso, rc.hash_u64("r12g-fixture-r12f-iso"), 22)
    Xpl = dgp.generate_features_general(spec_pl, rc.hash_u64("r12g-fixture-r12f-pl"), 22)
    fu = {"iso": Xiso[:9], "pl": Xpl[:9]}
    fe = {"iso": Xiso[9:], "pl": Xpl[9:]}
    manifest = _generic_manifest_r12f(rc.hash_u64("r12g-fixture-r12f-manifest"))
    Ytr, Yev = dgp.sample_targets_general("ar1", rc.hash_u64("r12g-fixture-r12f-target"), 9, 13,
                                          T=120, q=64, phi=0.7)
    caches = ref.prepare_design_caches(fu, fe, manifest, ["N3", "N9"])
    V = np.ones(64)
    contrasts = {"N3_minus_N9": ("N3", "N9")}
    obs, _ = ref.observed_interactions(fu, caches, manifest, Ytr, Yev, ("pl", "iso"), contrasts, V,
                                       V_alt=V, arms=("fixed_norm_100",))
    # independent direct dense solve for fixed_norm_100
    maxdiff = 0.0
    for name in ("pl", "iso"):
        for label in ("N3", "N9"):
            Xseg, Yseg, folds, pids = ref._local_segments_from_manifest(fu[name], Ytr, manifest, label)
            md = _direct_dense_predict_metrics(Xseg, Yseg, fe[name].reshape(-1, p), Yev, V, 100.0)
            arr = np.stack([md[k] for k in eng.METRIC_KEYS], axis=-1)
            # compare metric via fresh fast_eval target call
            m, _, _, _ = eng.fast_eval_target(caches[(name, label)], Yseg, Yev.reshape(-1, 64), V,
                                              arms=("fixed_norm_100",), n_eval=13, T=120, q=64)
            maxdiff = max(maxdiff, float(np.max(np.abs(arr - m[0]))))
    # fixed full-grid operator and direct dense moment check
    C, L = ref.build_contrast_operators(caches, manifest, ("pl", "iso"), ("N3", "N9"),
                                        "fixed_norm_100", 9, 13, ("fixed_norm_100",))
    Yfull = Ytr.reshape(9 * 120, 64)
    quad_energy = float(np.sum(Yfull * (C @ Yfull)) / 64.0)
    metric_energy = float(obs["N3_minus_N9"][0, 0])
    R = eng.ar1_cov_time(0.7, 120)
    blocks_train = [(pid * 120, (pid + 1) * 120, R) for pid in range(9)]
    blocks_eval = [(j * 120, (j + 1) * 120, R) for j in range(13)]
    moms = ref.fixed_arm_moments(C, L, blocks_train, blocks_eval, P_eval=13, q=64)
    # independent dense trace calculation on full grid
    N = 9 * 120; m = 13 * 120
    Sigma_y = np.zeros((N, N))
    for pid in range(9):
        Sigma_y[pid * 120:(pid + 1) * 120, pid * 120:(pid + 1) * 120] = R
    tr1 = float(np.sum(C * Sigma_y.T))
    M = C @ Sigma_y
    tr2 = float(np.sum(M * M.T))
    ta = 0.0
    for j in range(13):
        Lj = L[j * 120:(j + 1) * 120, :]
        ta += float(np.sum((R @ Lj) * (Lj @ Sigma_y)))
    e_mean_dense = tr1; e_var_dense = (2.0 / 64.0) * tr2
    a_var_dense = (4.0 / (m * m * 64.0)) * ta
    # strict CV contrast observed operation symmetric / finite
    Ccv = ref.strict_cv_contrast_operator(caches, manifest, ("pl", "iso"), ("N3", "N9"),
                                          "fixed_norm_100", 9)
    strict_obs = float(np.sum(Yfull * (Ccv @ Yfull)) / 64.0)
    # surrogate deterministic + phase property check
    est = eng.estimate_tapered_empirical(Ytr, K=20)
    gen1 = ref.parametric_surrogate_targets(est, 1, 9, 13, 777, T=120, q=64)
    gen2 = ref.parametric_surrogate_targets(est, 1, 9, 13, 777, T=120, q=64)
    y1 = next(gen1); y2 = next(gen2)
    param_det = bool(np.array_equal(y1[0], y2[0]) and np.array_equal(y1[1], y2[1]))
    ph1 = next(ref.phase_surrogate_targets(Ytr, Yev, 1, 888, center=False))
    ph2 = next(ref.phase_surrogate_targets(Ytr, Yev, 1, 888, center=False))
    phase_det = bool(np.array_equal(ph1[0], ph2[0]) and np.array_equal(ph1[1], ph2[1]))
    # phase preserves per-participant spectra (train+eval stacked)
    Ypool = np.concatenate([Ytr, Yev], axis=0); Ph = np.concatenate([ph1[0], ph1[1]], axis=0)
    spec_pres = float(np.max(np.abs(np.abs(np.fft.rfft(Ypool, axis=1)) - np.abs(np.fft.rfft(Ph, axis=1)))))
    # deterministic pvalue check on a small sample
    sv = np.linspace(-1.0, 1.0, 41); pv = ref.surrogate_pvalue_and_interval(sv, 1.0, alpha=0.05)
    expected = {
        "fixture": "r12f_like_dataset_branch_compatible",
        "geometry": {"train_pool": 9, "eval_participants": 13, "frames": 120, "q_rois": 64, "p": p},
        "seeds": {"manifest": "r12g-fixture-r12f-manifest", "target": "r12g-fixture-r12f-target",
                  "features_iso": "r12g-fixture-r12f-iso", "features_pl": "r12g-fixture-r12f-pl"},
        "observed_energy_interaction_fixed_norm_100": metric_energy,
        "fixed_moment_energy_mean": moms["energy_mean"],
        "fixed_moment_energy_var": moms["energy_var"],
        "fixed_moment_alignment_var": moms["alignment_var"],
        "fixed_moment_total_mean": moms["total_mean"],
        "fixed_moment_total_var": moms["total_var"],
        "strict_cv_energy_interaction_observed": strict_obs,
        "pvalue_interval_fixture": pv,
    }
    return expected, {
        "max_direct_readout_diff": maxdiff,
        "energy_quadratic_identity_diff": abs(quad_energy - metric_energy),
        "dense_trace_diffs": [abs(tr1 - moms["energy_mean"]), abs(e_var_dense - moms["energy_var"]),
                              abs(a_var_dense - moms["alignment_var"])],
        "param_deterministic": param_det, "phase_deterministic": phase_det,
        "phase_spectrum_max_diff": spec_pres,
    }


def run_fixture_b360_small_like():
    p = 32
    spec_iso = {"name": "iso", "p": p, "spectrum": "iso", "rho_feat": 0.0, "phi_x": 0.0,
                "shift": 0.0, "spike_rank": 0, "spike_strength": 0.0}
    spec_pl = {"name": "pl", "p": p, "spectrum": "powerlaw", "rho_feat": 0.9, "phi_x": 0.0,
               "shift": 0.0, "spike_rank": 0, "spike_strength": 0.0}
    Xiso = dgp.generate_features_general(spec_iso, rc.hash_u64("r12g-fixture-b360-iso"), 11)
    Xpl = dgp.generate_features_general(spec_pl, rc.hash_u64("r12g-fixture-b360-pl"), 11)
    fu = {"iso": Xiso[:6], "pl": Xpl[:6]}
    fe = {"iso": Xiso[6:], "pl": Xpl[6:]}
    cfg = [c for c in rc.T3_CONFIGS if c["name"] == "B360_small"][0]
    man3 = dgp.make_t3_manifest(cfg, 2026, 0)
    allocs = {}
    for label in ("N3", "N6"):
        a = man3["allocs"][label]
        allocs[label] = {"pids": list(a["pids"]), "offsets": dict(a["offsets"]),
                         "length": int(a["length"]), "folds": a["folds"]}
    manifest = {"allocs": allocs}
    Ytr, Yev = dgp.sample_targets_general("ma2", rc.hash_u64("r12g-fixture-b360-target"), 6, 5, T=120, q=64)
    caches = ref.prepare_design_caches(fu, fe, manifest, ["N3", "N6"], T=120)
    V = np.ones(64)
    obs, _ = ref.observed_interactions(fu, caches, manifest, Ytr, Yev, ("pl", "iso"),
                                       {"N3_minus_N6": ("N3", "N6")}, V, V_alt=V,
                                       arms=("A_tuned_ridge", "fixed_norm_100"))
    C, L = ref.build_contrast_operators(caches, manifest, ("pl", "iso"), ("N3", "N6"),
                                        "fixed_norm_100", 6, 5, ("fixed_norm_100",))
    # ma2 covariance independent dense trace
    R = eng.ma2_cov_time(0.9, -0.8, 120)
    blocks_train = [(pid * 120, (pid + 1) * 120, R) for pid in range(6)]
    blocks_eval = [(j * 120, (j + 1) * 120, R) for j in range(5)]
    moms = ref.fixed_arm_moments(C, L, blocks_train, blocks_eval, P_eval=5, q=64)
    N = 6 * 120; m = 5 * 120
    Sigma_y = np.zeros((N, N))
    for pid in range(6):
        Sigma_y[pid * 120:(pid + 1) * 120, pid * 120:(pid + 1) * 120] = R
    tr1 = float(np.sum(C * Sigma_y.T)); M = C @ Sigma_y; tr2 = float(np.sum(M * M.T))
    ta = 0.0
    for j in range(5):
        Lj = L[j * 120:(j + 1) * 120, :]
        ta += float(np.sum((R @ Lj) * (Lj @ Sigma_y)))
    expected = {
        "fixture": "b360_small_6train_5eval_N3_N6",
        "geometry": {"train_participants": 6, "eval_participants": 5, "frames": 120, "q_rois": 64, "p": p,
                     "allocations": {"N3": 120, "N6": 60}},
        "seeds": {"manifest": "r12g-t3-manifest|B360_small|2026|0", "target": "r12g-fixture-b360-target"},
        "observed_total_interaction_fixed_norm_100": float(obs["N3_minus_N6"][1, 2]),
        "observed_total_interaction_arm_A": float(obs["N3_minus_N6"][0, 2]),
        "fixed_moment_energy_mean": moms["energy_mean"],
        "fixed_moment_energy_var": moms["energy_var"],
        "fixed_moment_total_mean": moms["total_mean"],
        "fixed_moment_total_var": moms["total_var"],
    }
    return expected, {
        "dense_trace_diffs": [abs(tr1 - moms["energy_mean"]),
                              abs((2.0 / 64.0) * tr2 - moms["energy_var"]),
                              abs((4.0 / (m * m * 64.0)) * ta - moms["alignment_var"])],
    }


def main() -> int:
    ck = Checks()
    f1, d1 = run_fixture_r12f_like()
    f2, d2 = run_fixture_b360_small_like()
    ck.check("fixture_r12f_direct_readout_parity", d1["max_direct_readout_diff"] < 1e-8, d1)
    ck.check("fixture_r12f_quadratic_identity", d1["energy_quadratic_identity_diff"] < 1e-10, d1)
    ck.check("fixture_r12f_dense_moments_parity", max(d1["dense_trace_diffs"]) < 1e-7, d1)
    ck.check("fixture_r12f_surrogates_deterministic_and_phase", d1["param_deterministic"] and d1["phase_deterministic"]
             and d1["phase_spectrum_max_diff"] < 1e-9, d1)
    ck.check("fixture_b360_dense_moments_parity", max(d2["dense_trace_diffs"]) < 1e-7, d2)
    ck.check("fixture_pvalue_interval_shape",
             abs(f1["pvalue_interval_fixture"]["p_two_sided_add1"] - (4.0 / 42.0)) < 1e-12
             and f1["pvalue_interval_fixture"]["reject"] is False)
    fixtures = {
        "schema": "icme-r12g-deterministic-fixtures-v1", "stage": "ICME-R12G",
        "created_utc": rc.now_utc(), "diagnostic_version": ref.DIAGNOSTIC_VERSION,
        "fixtures": [f1, f2],
        "parity_summary": {"r12f_like": d1, "b360_small_like": d2},
    }
    rc.write_json(HERE / "R12G_DETERMINISTIC_FIXTURES.json", fixtures)
    out = {"schema": "icme-r12g-reference-tests-v1", "stage": "ICME-R12G",
           "created_utc": rc.now_utc(), "diagnostic_version": ref.DIAGNOSTIC_VERSION,
           "checks": ck.items, "n_checks": len(ck.items),
           "n_failures": int(sum(0 if c["pass"] else 1 for c in ck.items)),
           "status": "PASS" if all(c["pass"] for c in ck.items) else "FAIL"}
    rc.write_json(HERE / "R12G_REFERENCE_TESTS.json", out)
    print(f"R12G reference tests: {out['status']} ({out['n_checks']} checks, {out['n_failures']} failures)")
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
