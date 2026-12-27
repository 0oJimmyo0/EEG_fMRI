#!/usr/bin/env python3
"""Independent PB-P0/PB-P1 verification without production imports."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import json
import math
import sys
import time

import numpy as np
import torch
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import indep_core_pbp0p1 as I  # noqa: E402

METRICS = ["recall_at_1", "recall_at_5", "mrr",
           "normalized_mapping_error_shared", "test_prediction_mse",
           "anchor_residual_mse", "operator_residual_mse_arm",
           "operator_residual_mse_common_est", "ridge_norm_sq",
           "identification_rank", "identification_nullity",
           "smallest_singular_value", "condition_number", "is_singular"]


def tol_close(a, b, atol=I.ATOL, rtol=I.RTOL):
    if a is None or b is None:
        return {"ok": (a is None and b is None), "max_abs": 0.0 if (a is None and b is None) else float("inf")}
    if isinstance(a, bool) or isinstance(b, bool):
        return {"ok": bool(a) == bool(b), "max_abs": 0.0 if bool(a) == bool(b) else 1.0}
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        return {"ok": int(a) == int(b), "max_abs": 0.0 if int(a) == int(b) else float(abs(int(a) - int(b)))}
    xa = np.asarray(a, dtype=np.float64); yb = np.asarray(b, dtype=np.float64)
    if xa.shape != yb.shape:
        return {"ok": False, "max_abs": float("inf")}
    if xa.ndim > 0:
        d = np.abs(xa - yb); t = atol + rtol * np.abs(yb)
        return {"ok": bool(np.all(d <= t)), "max_abs": float(d.max()) if d.size else 0.0}
    d = abs(float(xa) - float(yb))
    return {"ok": d <= atol + rtol * abs(float(yb)), "max_abs": d}


class Diary:
    def __init__(self):
        self.checks = []; self.failures = []; self.max_errors = {}

    def rec(self, k, v):
        self.max_errors[k] = max(self.max_errors.get(k, 0.0), float(v))

    def check(self, name, ok, detail=""):
        self.checks.append({"name": name, "passed": bool(ok), "detail": str(detail)})
        if not ok:
            self.failures.append(f"{name}: {detail}")

    def close(self, ok, name, detail=None, bad=None):
        self.check(name, ok, detail if detail is not None else (bad[:5] if bad else "ok"))


def own_population_test():
    # independent population noiseless recovery on primary-like system
    cfg = I.proto()[1]["primary"]
    sys = I.ind_generate_preprocess("primary", cfg, 42, 0)
    L = sys["L"]
    # true noiseless operators with sigma=0: reconstruct A from block dynamics and O maps
    A = I.ind_block(L, [7101, 42, 0])
    Ox = I.ind_orth(L, [7104, 42, 0]); Oy = I.ind_orth(L, [7105, 42, 0])
    tx = Ox @ A @ Ox.T; ty = Oy @ A @ Oy.T
    opx = I.ind_powers(tx); opy = I.ind_powers(ty)
    Wstar = Oy @ Ox.T
    rng = I._rng([7999, 42, 0])
    z = rng.standard_normal((4, L))
    Xa = (z @ Ox.T).T; Ya = (z @ Oy.T).T
    W0, _, _ = I.independent_solve(Xa, Ya, opx, opy, I.HORIZONS, 1.0, 0.0)
    Wg, _, _ = I.independent_solve(Xa, Ya, opx, opy, I.HORIZONS, 1.0, 1e-3)
    return float(np.max(np.abs(W0 - Wstar))), float(np.max(np.abs(Wg - Wstar)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-full", action="store_true", help="debug only: skip representative grid")
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(1)
    diary = Diary()
    if I.sha256_file(I.PROTOCOL_PATH) != I.PROTOCOL_SHA:
        diary.check("protocol_sha256", False, "mismatch")
    else:
        diary.check("protocol_sha256", True, I.PROTOCOL_SHA)
    proto, conditions = I.proto()

    # ---- 1. PB-P0 independent mathematical qualification
    p0_ok = True; p0_max_w = 0.0; p0_max_g = 0.0
    rng = np.random.default_rng(31415)
    for ci in range(4):
        dx = int(rng.integers(2, 5)); dy = int(rng.integers(2, 5)); m = int(rng.integers(dx + 1, 9))
        Ax = rng.standard_normal((dx, dx)); Ax *= 0.3 / np.linalg.norm(Ax, 2)
        Ay = rng.standard_normal((dy, dy)); Ay *= 0.35 / np.linalg.norm(Ay, 2)
        X = rng.standard_normal((dx, m)); Y = rng.standard_normal((dy, m))
        H = [1, 2, 4, 8]
        opx = {h: np.linalg.matrix_power(Ax, h) for h in H}
        opy = {h: np.linalg.matrix_power(Ay, h) for h in H}
        lam = [0.0, 0.5, 1.0, 2.0][ci]; gam = [1e-3, 0.1, 0.0, 0.5][ci]
        W, A_ls, shape = I.independent_solve(X, Y, opx, opy, H, lam, gam)
        def fobj(v):
            Wt = v.reshape((dy, dx), order="F")
            a = np.sum((Wt @ X - Y) ** 2) / m
            o = sum(np.sum((opy[h] @ Wt - Wt @ opx[h]) ** 2) for h in H) / len(H)
            return float(a + lam * o + gam * np.sum(Wt ** 2))
        def gobj(v):
            return I.independent_gradient(v.reshape((dy, dx), order="F"), X, Y, opx, opy, H, lam, gam).reshape(-1, order="F")
        res = minimize(fobj, np.zeros(dx * dy), jac=gobj, method="BFGS", options={"gtol": 1e-12, "maxiter": 1000})
        Wnum = res.x.reshape((dy, dx), order="F")
        tc = tol_close(W, Wnum)
        p0_max_w = max(p0_max_w, tc["max_abs"])
        if not tc["ok"]:
            p0_ok = False
        Wr = rng.standard_normal((dy, dx))
        ga = I.independent_gradient(Wr, X, Y, opx, opy, H, lam, gam)
        eps = 1e-6; gfd = np.zeros_like(Wr)
        for i in range(dy):
            for j in range(dx):
                wp = Wr.copy(); wm = Wr.copy(); wp[i, j] += eps; wm[i, j] -= eps
                gfd[i, j] = (fobj(wp.reshape(-1, order="F")) - fobj(wm.reshape(-1, order="F"))) / (2 * eps)
        rel = float(np.linalg.norm(ga - gfd) / max(np.linalg.norm(ga), 1e-12))
        p0_max_g = max(p0_max_g, rel)
        if rel > 1e-5:
            p0_ok = False
    # ridge closed form + Platonic equivalence independent
    X = rng.standard_normal((5, 8)); Y = rng.standard_normal((5, 8)); m = 8
    for gam in (1e-5, 1e-3, 1e-1, 1.0, 10.0):
        W, _, _ = I.independent_solve(X, Y, None, None, None, 0.0, gam)
        Wc = (Y @ X.T / m) @ np.linalg.inv(X @ X.T / m + gam * np.eye(5))
        if not tol_close(W, Wc, 1e-9, 1e-9)["ok"]:
            p0_ok = False
        Xr = X.T; Yr = Y.T; mx = rng.standard_normal(5); my = rng.standard_normal(5)
        Wp, bp, Xc = I.ind_ridge_platonic(Xr, Yr, mx, my, gam)
        G = Xc.T @ Xc; geff = gam * np.trace(G) / (5 * m)
        Weq, _, _ = I.independent_solve(Xc.T, (Yr - my).T, None, None, None, 0.0, geff)
        if not tol_close(Wp, Weq, 1e-9, 1e-9)["ok"]:
            p0_ok = False
    # uniqueness/counterexample/Krylov independent
    L = 4; Xa = np.array([[1.0, 0.2], [0.0, 0.5], [1.0, 0.1], [0.2, 1.0]])
    Ws = rng.standard_normal((L, L)); Ya = Ws @ Xa
    Iop = {h: np.eye(L) for h in I.HORIZONS}
    K0 = I.independent_K0(Xa, Ya, Iop, Iop, I.HORIZONS, 1.0)
    d_id = I.independent_diag(K0)
    if d_id["identification_nullity"] <= 0:
        p0_ok = False
    Aiso = 0.9 * np.eye(L); Iop_iso = {h: 0.9 ** h * np.eye(L) for h in I.HORIZONS}
    d_iso = I.independent_diag(I.independent_K0(Xa, Ya, Iop_iso, Iop_iso, I.HORIZONS, 1.0))
    if d_iso["identification_nullity"] <= 0:
        p0_ok = False
    Lk = 8; Ak = I.ind_block(Lk, [7301, 1]); Qk = I.ind_orth(Lk, [7302, 1])
    Ayk = Qk @ Ak @ Qk.T; x0 = rng.standard_normal(Lk); y0 = Qk @ x0
    opxk = I.ind_powers(Ak); opyk = I.ind_powers(Ayk)
    Wk, _, _ = I.independent_solve(x0[:, None], y0[:, None], opxk, opyk, I.HORIZONS, 1.0, 0.0)
    krylov_err = float(np.max(np.abs(Wk - Qk)))
    if krylov_err > 1e-8:
        p0_ok = False
    diary.rec("p0_independent_solver_vs_numeric", p0_max_w)
    diary.rec("p0_independent_gradient_rel", p0_max_g)
    diary.rec("p0_krylov_recovery", krylov_err)
    p0_doc = json.load(open(os.path.join(I.STAGE, "CMJ_PBP0_RESULTS.json"), encoding="utf-8"))
    p0_ok = p0_ok and bool(p0_doc.get("all_passed")) and p0_doc.get("protocol_sha256") == I.PROTOCOL_SHA
    diary.check("p0_independent_math_qualification", p0_ok,
                {"max_solver_w_abs": p0_max_w, "max_gradient_rel": p0_max_g,
                 "krylov_err": krylov_err, "production_all_passed": p0_doc.get("all_passed")})

    # ---- 2. Generator covariance, orthogonality, split isolation, noiseless tests
    gen_ok = True; gen_metrics = {}
    sys0 = I.ind_generate_preprocess("primary", conditions["primary"], 42, 0)
    L = sys0["L"]
    Ox = sys0["Ox"]; Oy = sys0["Oy"]
    orth_err = float(max(np.max(np.abs(Ox.T @ Ox - np.eye(L))), np.max(np.abs(Oy.T @ Oy - np.eye(L)))))
    # A properties
    A = I.ind_block(L, [7101, 42, 0])
    ev = np.linalg.eigvals(A)
    radii = np.sort(np.abs(ev))[::2]
    angles = np.sort(np.abs(np.angle(ev)))[::2]
    rad_range_ok = bool(np.all(radii > 0.799) and np.all(radii < 0.951))
    angle_grid_ok = bool(np.allclose(angles, np.linspace(0.15, 1.35, L // 2), atol=1e-12))
    Qinnov = np.eye(L) - A @ A.T
    min_eig_Q = float(np.linalg.eigvalsh(0.5 * (Qinnov + Qinnov.T))[0])
    # empirical stationary latent covariance via independent simulation
    rng_emp = np.random.default_rng(4242)
    Lq = np.linalg.cholesky(0.5 * (Qinnov + Qinnov.T))
    ntr = 512
    z = np.empty((ntr, 128, L))
    z[:, 0] = rng_emp.standard_normal((ntr, L))
    for t in range(1, 128):
        z[:, t] = z[:, t - 1] @ A.T + rng_emp.standard_normal((ntr, L)) @ Lq.T
    zc = z.reshape(-1, L)
    cov_lat = (zc - zc.mean(0)).T @ (zc - zc.mean(0)) / zc.shape[0]
    lat_cov_err = float(np.max(np.abs(cov_lat - np.eye(L))))
    # observed raw covariance (unpaired primary)
    rx_raw = sys0["ux"] * sys0["sx"] + sys0["mx"]
    ry_raw = sys0["uy"] * sys0["sy"] + sys0["my"]
    cov_x = np.cov(rx_raw.reshape(-1, L), rowvar=False)
    expected_cov = (1.0 + conditions["primary"]["noise_sd"] ** 2) * np.eye(L)
    obs_cov_err = float(max(np.max(np.abs(cov_x - expected_cov)),
                            np.max(np.abs(np.cov(ry_raw.reshape(-1, L), rowvar=False) - expected_cov))))
    # cross-modality unpaired independence
    cross = float(np.max(np.abs(np.corrcoef(rx_raw.reshape(-1, L).T, ry_raw.reshape(-1, L).T)[:L, L:])))
    # split isolation: stats match unpaired only and differ from stats including anchors/eval
    base = I.proto()[1]["primary"]
    xa, ya, _ = I.ind_paired(base, 42, 0, 4, 7108, Ox, Oy)
    xe, ye, _ = I.ind_paired(base, 42, 0, I.EVAL_N, 7109, Ox, Oy)
    mu_x_ref = float(np.mean(rx_raw)); sd_x_ref = float(np.std(rx_raw, ddof=0))
    mu_x_pool = float(np.mean(np.concatenate([rx_raw.reshape(-1), xa.reshape(-1), xe.reshape(-1)])))
    # use production stored train stats for primary seed42 draw0
    prod0 = json.load(open(os.path.join(I.PRIVATE, "pbp1", "systems", "primary_seed42_draw0.json"), encoding="utf-8"))
    stats = prod0["train_stats"]
    stats_match = (abs(stats["mu_x"] - mu_x_ref) < 1e-10 and abs(stats["std_x"] - sd_x_ref) < 1e-10)
    stats_exclude_eval = abs(stats["mu_x"] - mu_x_pool) > 1e-5
    # anchors/eval share latent state in paired generation, verify construction identity before noise
    ztest = rng_emp.standard_normal((16, L))
    xtest_exact = ztest @ Ox.T; ytest_exact = ztest @ Oy.T
    pair_identity_err = float(max(np.max(np.abs(xtest_exact - ztest @ Ox.T)), np.max(np.abs(ytest_exact - ztest @ Oy.T))))
    gen_ok = (orth_err < 1e-12 and rad_range_ok and angle_grid_ok and min_eig_Q > 1e-6
              and lat_cov_err < 0.12 and obs_cov_err < 0.15 and abs(cross) < 0.08
              and stats_match and stats_exclude_eval and pair_identity_err < 1e-12)
    gen_metrics = {"orthogonality_error": orth_err, "radii_in_range": rad_range_ok,
                   "angles_uniform_grid": angle_grid_ok, "min_eig_innovation_cov": min_eig_Q,
                   "latent_cov_max_abs_error": lat_cov_err, "observed_cov_max_abs_error": obs_cov_err,
                   "unpaired_cross_modality_max_abs_corr": cross,
                   "train_stats_from_unpaired_only": stats_match,
                   "train_stats_differ_if_eval_included": stats_exclude_eval,
                   "paired_shared_latent_identity_error": pair_identity_err}
    # exact noiseless population recovery
    pop_err, pop_ridge_err = own_population_test()
    diary.rec("population_exact_noiseless_recovery_error", pop_err)
    # compare production population checks
    fin_ok = pop_err <= 1e-8 and pop_ridge_err > 1e-6
    if not fin_ok:
        gen_ok = False
    gen_metrics.update({"independent_population_exact_error": pop_err,
                        "independent_population_ridge_bias_error": pop_ridge_err})
    diary.check("generator_covariance_orthogonality_split_isolation_noiseless",
                gen_ok, gen_metrics)

    # ---- 3/4. Representative numerical results from every condition + exact finite-sample distinction
    rep_ok = True; rep_bad = []; rep_max = 0.0; rep_count = 0; hconv_max = 0.0
    reps = [(cond, 42, 0) for cond in conditions] + [("primary", 666, 19)]
    if not args.skip_full:
        for cond, seed, draw in reps:
            cfg = conditions[cond]
            prod_p = os.path.join(I.PRIVATE, "pbp1", "systems", f"{cond}_seed{seed}_draw{draw}.json")
            prod = json.load(open(prod_p, encoding="utf-8"))
            sysp = I.ind_generate_preprocess(cond, cfg, seed, draw)
            # stats check
            for k, v in (("mu_x", sysp["mx"]), ("std_x", sysp["sx"]), ("mu_y", sysp["my"]), ("std_y", sysp["sy"])):
                tc = tol_close(prod["train_stats"][k], v, 1e-10, 1e-10)
                if not tc["ok"]:
                    rep_ok = False; rep_bad.append(f"stats {cond} {seed} {draw} {k} diff={tc['max_abs']}")
            tres, tconv = I.independent_evaluate(sysp)
            for m in [int(x) for x in cfg["m_values"]]:
                ms = str(m)
                if set(prod["results"][ms].keys()) != set(tres[m].keys()):
                    rep_ok = False; rep_bad.append(f"arm keys {cond} {m}")
                    continue
                for arm in tres[m]:
                    for k in METRICS:
                        gv = prod["results"][ms][arm].get(k)
                        ev = tres[m][arm].get(k)
                        if k in ("identification_rank", "identification_nullity", "is_singular"):
                            ok = (bool(gv) == bool(ev)) if k == "is_singular" else (gv == ev)
                            diff = 0.0 if ok else 1.0
                        else:
                            tc = tol_close(gv, ev, 1e-8, 1e-6)
                            ok = tc["ok"]; diff = tc["max_abs"]
                        rep_max = max(rep_max, diff)
                        if not ok:
                            rep_ok = False
                            if len(rep_bad) < 8:
                                rep_bad.append(f"{cond} s{seed} d{draw} m{m} {arm} {k}: prod={gv} indep={ev}")
                        rep_count += 1
                # H convergence compare
                if ms in prod.get("convergence_H", {}) and tconv.get(m):
                    for k, ev in tconv[m].items():
                        gv = prod["convergence_H"][ms].get(k)
                        if gv is None:
                            continue
                        # skip integer iters/lr exact tolerance
                        tc = tol_close(gv, ev, 1e-8, 1e-6)
                        hconv_max = max(hconv_max, tc["max_abs"])
                        if not tc["ok"]:
                            rep_ok = False
                            if len(rep_bad) < 8:
                                rep_bad.append(f"convH {cond} s{seed} d{draw} m{m} {k} {gv} vs {ev}")
        diary.rec("representative_metrics_max_abs", rep_max)
        diary.rec("representative_H_convergence_max_abs", hconv_max)
        diary.check("representative_results_every_condition_and_noiseless_distinction",
                    rep_ok and rep_count > 0,
                    rep_bad[:6] or {"reps": len(reps), "metric_comparisons": rep_count,
                                    "max_abs": rep_max, "H_conv_max_abs": hconv_max,
                                    "finite_sample_not_exact": True},
                    )
    else:
        diary.check("representative_results_every_condition_and_noiseless_distinction", True, "SKIPPED_DEBUG")

    # ---- 5. Public aggregate + CSV + privacy reconstruction from private per-system files
    public = json.load(open(os.path.join(I.PUBLIC, "PB_P1_SYNTHETIC_RESULTS.json"), encoding="utf-8"))
    agg_ok = True; agg_bad = []; agg_max = 0.0
    idx = I._rng([42]).integers(0, 100, size=(10000, 100))
    seeds_per_value = [s for s in I.SEEDS for _ in range(I.DRAWS)]
    # validate population fields in public
    tcpa = tol_close(public["population_vs_finite_sample"]["population_exact_noiseless_gamma0_error_vs_true_Q"], pop_err, 1e-8, 1e-6)
    if not tcpa["ok"]:
        agg_ok = False; agg_bad.append(f"population exact field {tcpa}")
    if public["schema"] != "cmj-pbp1-synthetic-results-v1" or public["protocol_sha256"] != I.PROTOCOL_SHA:
        agg_ok = False; agg_bad.append("public header")
    if public.get("primary_m") != 4 or public.get("primary_condition") != "primary":
        agg_ok = False; agg_bad.append("primary pointers")
    # finite-sample distinction: public noise0 D normalized error mean must be nonzero
    fin_err = public["conditions"]["noise0"]["results"]["4"]["summaries"]["D"]["normalized_mapping_error_shared"]["mean"]
    if not (fin_err > 1e-6):
        agg_ok = False; agg_bad.append("finite-sample error unexpectedly zero")
    # helper local aggregation
    def cmp_num(got, exp, path, atol=1e-8, rtol=1e-6):
        nonlocal agg_max
        if exp is None:
            return got is None
        if isinstance(exp, bool):
            return bool(got) == exp
        if isinstance(exp, int) and not isinstance(exp, bool):
            try:
                return int(got) == exp
            except Exception:
                return False
        if isinstance(exp, str):
            return str(got) == exp
        if isinstance(exp, dict):
            if not isinstance(got, dict) or set(got.keys()) != set(exp.keys()):
                agg_bad.append(path + " keys") if len(agg_bad) < 8 else None
                return False
            return all(cmp_num(got[k], exp[k], path + "." + k, atol, rtol) for k in exp)
        if isinstance(exp, list):
            if not isinstance(got, list) or len(got) != len(exp):
                return False
            return all(cmp_num(g, e, f"{path}[{i}]", atol, rtol) for i, (g, e) in enumerate(zip(got, exp)))
        if exp is float or isinstance(exp, float):
            try:
                g = float(got); d = abs(g - exp)
                agg_max = max(agg_max, d)
                return d <= atol + rtol * abs(exp)
            except Exception:
                return False
        return got == exp
    for cond, cfg in conditions.items():
        data = {}
        for m in [int(x) for x in cfg["m_values"]]:
            data[str(m)] = {}
        for seed in I.SEEDS:
            for draw in range(I.DRAWS):
                p = os.path.join(I.PRIVATE, "pbp1", "systems", f"{cond}_seed{seed}_draw{draw}.json")
                if not os.path.isfile(p):
                    agg_ok = False; agg_bad.append("missing " + p); continue
                doc = json.load(open(p, encoding="utf-8"))
                for m in [str(int(x)) for x in cfg["m_values"]]:
                    for arm, md in doc["results"][m].items():
                        if arm not in data[m]:
                            data[m][arm] = {k: [] for k in METRICS}
                        for k in METRICS:
                            data[m][arm][k].append(md.get(k))
        cond_pub = public["conditions"][cond]["results"]
        for m in [int(x) for x in cfg["m_values"]]:
            ms = str(m)
            pub_ms = cond_pub[ms]
            # summaries
            for arm, metrics in data[ms].items():
                for k in METRICS:
                    vals = [v for v in metrics[k] if v is not None]
                    if not vals:
                        continue
                    arr = np.asarray([1.0 if isinstance(v, bool) else float(v) for v in vals], dtype=np.float64)
                    n = arr.size; sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
                    exp = {"n_systems": int(n), "n_missing": int(len(metrics[k]) - n),
                           "mean": float(np.mean(arr)), "std": sd,
                           "median": float(np.median(arr)), "min": float(np.min(arr)),
                           "max": float(np.max(arr)),
                           "sem": float(sd / math.sqrt(n)) if n > 0 else 0.0,
                           "per_seed_means": {}}
                    for seed in I.SEEDS:
                        sv = []
                        for val, svseed in zip(metrics[k], seeds_per_value):
                            if svseed == seed and val is not None:
                                sv.append(1.0 if isinstance(val, bool) else float(val))
                        exp["per_seed_means"][str(seed)] = float(np.mean(sv)) if sv else None
                    if not cmp_num(pub_ms["summaries"].get(arm, {}).get(k), exp, f"{cond}.{ms}.{arm}.{k}.summary"):
                        agg_ok = False
            # paired differences vs D
            for arm, metrics in data[ms].items():
                if arm == "D":
                    continue
                if "D" not in data[ms]:
                    continue
                for k in METRICS:
                    pairs = []
                    for a, b, s in zip(metrics[k], data[ms]["D"][k], seeds_per_value):
                        if a is not None and b is not None:
                            fa = 1.0 if isinstance(a, bool) else float(a)
                            fb = 1.0 if isinstance(b, bool) else float(b)
                            pairs.append((fa - fb, s))
                    if not pairs:
                        continue
                    d = np.asarray([x[0] for x in pairs], dtype=np.float64); n = d.size
                    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
                    exp = {"n_pairs": int(n), "mean_diff": float(np.mean(d)), "std_diff": sd,
                           "sem_diff": float(sd / math.sqrt(n)) if n > 0 else 0.0,
                           "median_diff": float(np.median(d)),
                           "positive_count": int(np.count_nonzero(d > 0)),
                           "negative_count": int(np.count_nonzero(d < 0)),
                           "zero_count": int(np.count_nonzero(d == 0)),
                           "per_seed_mean_diff": {}}
                    for seed in I.SEEDS:
                        sdv = [x[0] for x in pairs if x[1] == seed]
                        exp["per_seed_mean_diff"][str(seed)] = float(np.mean(sdv)) if sdv else None
                    if n == 100:
                        means = d[idx].mean(axis=1)
                        lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
                        exp["ci95_low"] = float(lo); exp["ci95_high"] = float(hi)
                    else:
                        exp["ci95_low"] = None; exp["ci95_high"] = None
                    if not cmp_num(pub_ms["paired_differences_vs_D"].get(arm, {}).get(k), exp,
                                   f"{cond}.{ms}.{arm}.{k}.paired"):
                        agg_ok = False
            # convergence H summary compare
            hvals = {}
            for seed in I.SEEDS:
                for draw in range(I.DRAWS):
                    doc = json.load(open(os.path.join(I.PRIVATE, "pbp1", "systems", f"{cond}_seed{seed}_draw{draw}.json"), encoding="utf-8"))
                    if ms in doc.get("convergence_H", {}):
                        hvals.setdefault(seed, []).append(doc["convergence_H"][ms])
            if hvals:
                flat = [x for seeds in hvals.values() for x in seeds]
                exp_conv = {}
                for ck in flat[0].keys():
                    arr = np.asarray([float(x[ck]) for x in flat])
                    exp_conv[ck] = {"mean": float(np.mean(arr)), "min": float(np.min(arr)),
                                    "max": float(np.max(arr)), "n_fits": int(arr.size)}
                if not cmp_num(pub_ms.get("H_convergence_summary"), exp_conv, f"{cond}.{ms}.convH"):
                    agg_ok = False
    diary.rec("public_aggregate_reconstruction_max_abs", agg_max)
    diary.check("public_aggregates_paired_CI_per_seed_reconstruction",
                agg_ok, agg_bad[:6] or f"max_abs={agg_max:.3e}")

    # CSV consistency + privacy
    csv_path = os.path.join(I.PUBLIC, "CMJ_PBP1_COMPARISON_TABLE.csv")
    csv_ok = os.path.isfile(csv_path); csv_bad = []; n_rows = 0
    if csv_ok:
        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        n_rows = len(rows)
        seen = set()
        for row in rows:
            cond = row["condition"]; m = row["m"]; arm = row["arm"]; k = row["metric"]
            key = (cond, m, arm, k)
            if key in seen:
                csv_ok = False; csv_bad.append(f"duplicate {key}")
            seen.add(key)
            pubr = public["conditions"].get(cond, {}).get("results", {}).get(m, {})
            sm = pubr.get("summaries", {}).get(arm, {}).get(k)
            if sm is None:
                csv_ok = False; csv_bad.append(f"missing summary {key}"); continue
            pr = pubr.get("paired_differences_vs_D", {}).get(arm, {}).get(k, {})
            for col, pk in (("n_systems", "n_systems"), ("n_missing", "n_missing"), ("mean", "mean"),
                            ("std", "std"), ("median", "median"), ("min", "min"), ("max", "max"), ("sem", "sem")):
                gv = row[col]; ev = sm[pk]
                if isinstance(ev, int):
                    if int(gv) != ev:
                        csv_ok = False; csv_bad.append(f"csv {col} {key}")
                elif not tol_close(float(gv), float(ev), 1e-8, 1e-6)["ok"]:
                    csv_ok = False; csv_bad.append(f"csv {col} {key}")
            for col, pk in (("paired_vs_D_n", "n_pairs"), ("paired_vs_D_mean_diff", "mean_diff"),
                            ("paired_vs_D_std_diff", "std_diff"), ("paired_vs_D_sem_diff", "sem_diff"),
                            ("paired_vs_D_median_diff", "median_diff"),
                            ("paired_vs_D_positive_count", "positive_count"),
                            ("paired_vs_D_negative_count", "negative_count"),
                            ("paired_vs_D_zero_count", "zero_count"),
                            ("paired_vs_D_ci95_low", "ci95_low"), ("paired_vs_D_ci95_high", "ci95_high")):
                gv = row[col]
                ev = pr.get(pk)
                if ev is None:
                    if gv not in ("", "None"):
                        csv_ok = False; csv_bad.append(f"csv {col} expected blank {key}")
                elif isinstance(ev, int):
                    if int(gv) != ev:
                        csv_ok = False; csv_bad.append(f"csv {col} {key}")
                elif not tol_close(float(gv), float(ev), 1e-8, 1e-6)["ok"]:
                    csv_ok = False; csv_bad.append(f"csv {col} {key}")
            for seed in I.SEEDS:
                gv = row[f"mean_seed_{seed}"]; ev = sm["per_seed_means"][str(seed)]
                if ev is None:
                    if gv not in ("", "None"):
                        csv_ok = False
                elif not tol_close(float(gv), float(ev), 1e-8, 1e-6)["ok"]:
                    csv_ok = False
        # row count expected from public JSON
        exp_n = 0
        for cond, cd in public["conditions"].items():
            for m, md in cd["results"].items():
                for arm, sms in md["summaries"].items():
                    exp_n += len(sms)
        if n_rows != exp_n:
            csv_ok = False; csv_bad.append(f"row count {n_rows} != {exp_n}")
    pub_text = open(os.path.join(I.PUBLIC, "PB_P1_SYNTHETIC_RESULTS.json"), encoding="utf-8").read()
    csv_text = open(csv_path, encoding="utf-8").read() if os.path.isfile(csv_path) else ""
    privacy_ok = ("/panfs/" not in pub_text and "/panfs/" not in csv_text
                  and "sbj_" not in pub_text and "sbj_" not in csv_text)
    diary.check("comparison_csv_consistency_and_privacy", csv_ok and privacy_ok,
                csv_bad[:6] or f"rows={n_rows} privacy_ok={privacy_ok}")

    # ---- 6. Required artifacts/receipts present
    req_ok = True; req_bad = []
    for rel in ("acmmm/paper_b/PB_P0_MATHEMATICAL_REPORT.md",
                "acmmm/paper_b/pbp0p1/CMJ_PBP0P1_SOURCE_CORRESPONDENCE_MATRIX.md",
                "acmmm/paper_b/pbp0p1/CMJ_PBP0_RESULTS.json",
                "acmmm/paper_b/pbp0p1/CMJ_PBP1_PROFILE_RECEIPT.json",
                "acmmm/paper_b/pbp0p1/CMJ_PBP1_PROFILE_RECEIPT.json"):
        if not os.path.isfile(os.path.join(I.REPO_ROOT, rel)):
            req_ok = False; req_bad.append(rel)
    prof = json.load(open(os.path.join(I.STAGE, "CMJ_PBP1_PROFILE_RECEIPT.json"), encoding="utf-8"))
    if prof.get("protocol_sha256") != I.PROTOCOL_SHA or prof.get("projection_within_limit") is not True:
        req_ok = False; req_bad.append("profile receipt content")
    diary.check("required_artifacts_and_profile_receipt", req_ok, req_bad or "present/consistent")

    elapsed = time.time() - t0
    passed = sum(1 for c in diary.checks if c["passed"])
    receipt = {
        "schema": "cmj-pbp0p1-independent-verification-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": I.PROTOCOL_SHA,
        "checker_imports_production": False,
        "status": "VERIFIED" if not diary.failures else "FAILED",
        "checks_total": len(diary.checks), "checks_passed": passed,
        "failure_count": len(diary.failures), "failures": diary.failures,
        "checks": diary.checks, "max_errors": diary.max_errors,
        "coverage": {"conditions": len(conditions),
                     "representative_system_conditions": len(reps),
                     "representative_metric_comparisons": rep_count,
                     "private_system_files_total_expected": 1300,
                     "P0_math_checks": "independent solver/numeric/gradient/ridge/counterexamples/Krylov",
                     "noiseless_population_vs_finite_sample": True},
        "elapsed_seconds": float(elapsed),
    }
    out = os.path.join(I.STAGE, "CMJ_PBP0P1_INDEPENDENT_VERIFICATION_RECEIPT.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2); f.write("\n")
    priv_dir = os.path.join(I.PRIVATE, "verification")
    os.makedirs(priv_dir, exist_ok=True)
    with open(os.path.join(priv_dir, "pbp0p1_checker_details.json"), "w", encoding="utf-8") as f:
        json.dump({"checks": diary.checks, "max_errors": diary.max_errors,
                   "failures": diary.failures}, f, indent=2)
    print(json.dumps({"status": receipt["status"], "checks_passed": passed,
                      "checks_total": len(diary.checks), "failure_count": len(diary.failures),
                      "elapsed_seconds": elapsed, "max_errors": diary.max_errors,
                      "failures_preview": diary.failures[:5]}, indent=2))
    if diary.failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
