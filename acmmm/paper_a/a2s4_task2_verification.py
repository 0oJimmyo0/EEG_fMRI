"""A2-S4 Task 2 pre-score verification of models, reductions, rank comparator,
preprocessing isolation, metrics and selection. Verification-only synthetic data;
no prospective benchmark outcomes scored.
"""

from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import math
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s4_common as c  # noqa: E402
from acmmm.paper_a import a2s4_models as m  # noqa: E402
from acmmm.paper_a import a2s4_pipeline as p  # noqa: E402

VERIFY_SEED = 20261222


def _nll(eta: np.ndarray, y: np.ndarray, K: int) -> float:
    return float(np.mean(m.nll_obs_from_eta(eta, y, K)))


def _fd_check(fun, theta: np.ndarray, eps: float = 1e-6) -> float:
    f0, g0 = fun(theta)
    g_fd = np.empty_like(theta)
    for j in range(theta.size):
        tp = theta.copy(); tm = theta.copy(); tp[j] += eps; tm[j] -= eps
        g_fd[j] = (fun(tp)[0] - fun(tm)[0]) / (2.0 * eps)
    return float(np.max(np.abs(g0 - g_fd)))


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    c.require_scope(stage)
    c.verify_historical()
    rng = np.random.default_rng(VERIFY_SEED)
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {"synthetic_verification_only": True}

    # 1. Multiclass FD gradient.
    n_g, p_g, K_g = 48, 7, 4
    X = rng.normal(size=(n_g, p_g)); y = rng.integers(0, K_g, n_g)
    W0 = rng.normal(0, 0.1, size=(p_g, K_g)); b0 = rng.normal(0, 0.1, size=K_g); pen = rng.uniform(0.1, 10.0, size=p_g)
    th0 = np.concatenate([W0.ravel(), b0])
    def fun_multi(th):
        W = th[:p_g * K_g].reshape(p_g, K_g); b = th[p_g * K_g:]
        obj, gW, gb = m.multiclass_obj_grad(X, y, W, b, pen, K_g)
        return obj, np.concatenate([gW.ravel(), gb])
    fd_multi = _fd_check(fun_multi, th0)
    checks["multiclass_finite_difference_grad_ok"] = bool(fd_multi <= 1e-5)
    details["multiclass_fd"] = {"max_abs_grad_error": fd_multi, "tolerance": 1e-5, "K": K_g, "p": p_g}

    # 2. Rank binary + multiclass FD gradients.
    d = 3; r = 2; nb = 32
    Z1 = rng.normal(size=(nb, d)); Z2 = rng.normal(size=(nb, d)); yb = rng.integers(0, 2, nb)
    theta_b = np.concatenate([[0.1], rng.normal(0, 0.05, size=2 * d), rng.normal(0, 0.1, size=d * r), rng.normal(0, 0.1, size=d * r)])
    fd_rank_b = _fd_check(lambda th: m.rank_obj_grad(Z1, Z2, yb, th, 3.0, 2, d, r), theta_b)
    Km = 4; nm = 40
    Z1m = rng.normal(size=(nm, d)); Z2m = rng.normal(size=(nm, d)); ym = rng.integers(0, Km, nm)
    rb = 1
    theta_m = np.concatenate([rng.normal(0, 0.1, size=Km), rng.normal(0, 0.05, size=2 * d * Km),
                              rng.normal(0, 0.05, size=Km * d * rb), rng.normal(0, 0.05, size=Km * d * rb)])
    fd_rank_m = _fd_check(lambda th: m.rank_obj_grad(Z1m, Z2m, ym, th, 2.0, Km, d, rb), theta_m)
    checks["rank_finite_difference_grad_ok"] = bool(fd_rank_b <= 1e-5 and fd_rank_m <= 1e-5)
    details["rank_fd"] = {"binary_max_abs_grad_error": fd_rank_b, "multiclass_max_abs_grad_error": fd_rank_m, "tolerance": 1e-5}

    # 3. Binary A2-S3R parity and C/D reductions for binary + multiclass.
    nred = 128; dred = 4; nval = 64
    Z1r = rng.normal(size=(nred, dred)); Z2r = rng.normal(size=(nred, dred))
    Z1v = rng.normal(size=(nval, dred)); Z2v = rng.normal(size=(nval, dred))
    dtr = p.build_design(dred, Z1r, Z2r); dva = p.build_design(dred, Z1v, Z2v)
    yb_tr = rng.integers(0, 2, nred); yb_va = rng.integers(0, 2, nval)
    ym_tr = rng.integers(0, 10, nred); ym_va = rng.integers(0, 10, nval)
    red_records = []
    max_obj_diff = 0.0; max_prob_diff = 0.0; max_nll_diff = 0.0; max_inf_diff = 0.0
    for Kc, ytr, yva, tag in ((2, yb_tr, yb_va, "binary"), (10, ym_tr, ym_va, "multiclass")):
        for lam in (0.1, 10.0, 100000.0):
            fA = m.fit_shared_model(dtr["XA"], ytr, lam, Kc)
            fB = m.fit_shared_model(dtr["XB"], ytr, lam, Kc)
            fCeq = m.fit_separate_model(dtr["XA"], dtr["Xint"], ytr, lam, lam, Kc)
            fCinf = m.fit_separate_model(dtr["XA"], dtr["Xint"], ytr, lam, math.inf, Kc)
            etaB = m.predict_eta(fB, X=dva["XB"]); etaCeq = m.predict_eta(fCeq, XB=dva["XB"])
            pB = m.probs_from_eta(etaB, Kc); pCeq = m.probs_from_eta(etaCeq, Kc)
            obj_d = abs(fB["objective"] - fCeq["objective"]); prob_d = float(np.max(np.abs(pB - pCeq)))
            nll_d = abs(_nll(etaB, yva, Kc) - _nll(etaCeq, yva, Kc))
            etaA = m.predict_eta(fA, X=dva["XA"]); etaCinf = m.predict_eta(fCinf, XB=dva["XB"])
            inf_d = abs(fA["objective"] - fCinf["objective"]) + float(np.max(np.abs(etaA - etaCinf))) + float(np.max(np.abs(fCinf["coef_int"])))
            max_obj_diff = max(max_obj_diff, obj_d, inf_d); max_prob_diff = max(max_prob_diff, prob_d); max_nll_diff = max(max_nll_diff, nll_d)
            max_inf_diff = max(max_inf_diff, inf_d)
            red_records.append({"K": Kc, "lambda": lam, "tag": tag, "C_eq_B_obj_diff": obj_d, "C_eq_B_prob_diff": prob_d,
                                "C_eq_B_risk_diff": nll_d, "C_inf_A_sum_diff": inf_d,
                                "C_inf_interaction_norm": float(np.linalg.norm(fCinf["coef_int"])),
                                "Ceq_grad": float(fCeq["grad_inf"]), "B_grad": float(fB["grad_inf"]),
                                "Cinf_grad": float(fCinf["grad_inf"])})
    checks["C_equals_B_equal_penalties_and_C_equals_A_inf_binary_multiclass"] = bool(
        max_obj_diff <= 1e-6 and max_prob_diff <= 1e-5 and max_nll_diff <= 1e-6 and max_inf_diff <= 1e-9)
    details["reductions"] = {"max_obj_or_inf_sum_diff": max_obj_diff, "max_prob_diff": max_prob_diff,
                             "max_risk_diff": max_nll_diff, "max_Cinf_diff": max_inf_diff, "records": red_records}

    # 4. Multiclass convergence across representative synthetic fits (d=8 and d=32; n=256) including extreme penalties.
    conv_records = []
    max_grad_conv = 0.0; max_obj_recompute = 0.0
    for dd, nn, KK in ((8, 256, 10), (8, 256, 2), (32, 256, 10)):
        z1 = rng.normal(size=(nn, dd)); z2 = rng.normal(size=(nn, dd))
        des = p.build_design(dd, z1, z2)
        yy = rng.integers(0, KK, nn)
        for family in ("A", "B", "C"):
            if family == "A":
                for lam in (0.01, 10.0, 100000.0):
                    fit = m.fit_shared_model(des["XA"], yy, lam, KK)
                    # recompute objective
                    if KK == 2:
                        obj = float(np.sum(m.nll_obs_from_eta(m.predict_eta(fit, X=des["XA"]), yy, 2)) + 0.5 * lam * np.dot(fit["coef_add"], fit["coef_add"]))
                    else:
                        obj, _, _ = m.multiclass_obj_grad(des["XA"], yy, fit["coef_add"], fit["intercept"], np.full(des["XA"].shape[1], lam), KK)
                    diff = abs(float(obj) - float(fit["objective"]))
                    max_grad_conv = max(max_grad_conv, float(fit["grad_inf"])); max_obj_recompute = max(max_obj_recompute, diff)
                    conv_records.append({"d": dd, "K": KK, "family": "A", "lambda": lam, "grad_inf": float(fit["grad_inf"]), "obj_recompute_diff": diff, "solver": fit["solver_used"]})
            elif family == "B":
                for lam in (0.01, 100.0, 100000.0):
                    fit = m.fit_shared_model(des["XB"], yy, lam, KK)
                    if KK == 2:
                        obj = float(np.sum(m.nll_obs_from_eta(m.predict_eta(fit, X=des["XB"]), yy, 2)) + 0.5 * lam * np.dot(fit["coef_add"], fit["coef_add"]))
                    else:
                        obj, _, _ = m.multiclass_obj_grad(des["XB"], yy, fit["coef_add"], fit["intercept"], np.full(des["XB"].shape[1], lam), KK)
                    diff = abs(float(obj) - float(fit["objective"]))
                    max_grad_conv = max(max_grad_conv, float(fit["grad_inf"])); max_obj_recompute = max(max_obj_recompute, diff)
                    conv_records.append({"d": dd, "K": KK, "family": "B", "lambda": lam, "grad_inf": float(fit["grad_inf"]), "obj_recompute_diff": diff, "solver": fit["solver_used"]})
            else:
                for la, li in ((0.01, 100000.0), (100000.0, 0.01), (10.0, 10.0)):
                    fit = m.fit_separate_model(des["XA"], des["Xint"], yy, la, li, KK)
                    if KK == 2:
                        pen = np.concatenate([np.full(2 * dd, la), np.full(dd * dd, li)])
                        eta = m.predict_eta(fit, XB=des["XB"])
                        obj = float(np.sum(m.nll_obs_from_eta(eta, yy, 2)) + 0.5 * np.sum(pen * np.concatenate([fit["coef_add"], fit["coef_int"]]) ** 2))
                    else:
                        pen = np.concatenate([np.full(2 * dd, la), np.full(dd * dd, li)])
                        Wfull = np.concatenate([fit["coef_add"], fit["coef_int"]], axis=0)
                        obj, _, _ = m.multiclass_obj_grad(des["XB"], yy, Wfull, fit["intercept"], pen, KK)
                    diff = abs(float(obj) - float(fit["objective"]))
                    max_grad_conv = max(max_grad_conv, float(fit["grad_inf"])); max_obj_recompute = max(max_obj_recompute, diff)
                    conv_records.append({"d": dd, "K": KK, "family": "C", "lambda_add": la, "lambda_int": li, "grad_inf": float(fit["grad_inf"]), "obj_recompute_diff": diff, "solver": fit["solver_used"]})
    checks["representative_solver_convergence_binary_multiclass"] = bool(max_grad_conv <= 1e-4 and max_obj_recompute <= 1e-8)
    details["representative_convergence"] = {"max_grad_inf": max_grad_conv, "max_objective_recompute_diff": max_obj_recompute,
                                             "records": conv_records}

    # 5. Rank-constrained comparator verification: rank, multistart init checks, convergence, control behavior.
    rank_records = []
    rank_ok = True
    for dd, nn, KK in ((4, 128, 2), (8, 256, 10)):
        z1 = rng.normal(size=(nn, dd)); z2 = rng.normal(size=(nn, dd)); yy = rng.integers(0, KK, nn)
        # Construct strong rank-structured interaction signal for positive control.
        if KK == 2:
            Wtrue = rng.normal(size=(dd, 1)) @ rng.normal(size=(1, dd)) * 0.4
            eta_true = np.einsum("ni,ij,nj->n", z1, Wtrue, z2)
            yy = np.where(eta_true + rng.normal(0, 0.3, nn) > 0, 1, 0)
        des = p.build_design(dd, z1, z2)
        initB = m.fit_shared_model(des["XB"], yy, 10.0, KK)
        for rk in (1, 4):
            if rk > dd:
                continue
            fbrecs = []
            fit = m.fit_rank_model(z1, z2, yy, 10.0, KK, rk, initB, seed=VERIFY_SEED + dd + rk, stats=m._new_stats(),
                                   fallback_records=fbrecs,
                                   context={"stage": "verification", "record_rank_init": True})
            # Check exact factorized rank via singular values.
            if KK == 2:
                Wint = fit["U"] @ fit["V"].T
                sv = np.linalg.svd(Wint, compute_uv=False)
                rank_actual = int(np.sum(sv > max(1e-8, sv[0] * 1e-7)))
            else:
                Wk = np.einsum("kdr,kvr->kdv", fit["U"], fit["V"])
                rank_actual = max(int(np.sum(np.linalg.svd(Wk[k], compute_uv=False) > max(1e-8, np.linalg.svd(Wk[k], compute_uv=False)[0] * 1e-7))) for k in range(KK))
            init_stats = fit["init_stats"]
            ok = (fit["grad_inf"] <= 1e-4 and len(init_stats) == 2 and rank_actual <= rk
                  and fit["solver_used"] == "approx_rank_multistart_lbfgsb"
                  and "approximate" in fit.get("approx_exact_note", ""))
            rank_ok = rank_ok and ok
            rank_records.append({"d": dd, "n": nn, "K": KK, "rank": rk, "grad_inf": float(fit["grad_inf"]),
                                 "init_stats": init_stats, "init_used": fit["init_used"], "rank_actual": rank_actual,
                                 "objective": float(fit["objective"]), "ok": bool(ok)})
    checks["rank_constrained_comparator_rank_init_convergence_ok"] = bool(rank_ok)
    details["rank_comparator"] = {"implementation_note": "Approximate nonconvex multistart rank-constrained fitting; ranks {1,4}; deterministic SVD-of-full-B + random starts; gradient convergence checked; not certified global exact rank-constrained optimum.",
                                  "records": rank_records}

    # 6. Metrics sanity (Brier/ECE/balanced accuracy).
    ptrue = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.1, 0.9]])
    ytrue = np.array([0, 1, 1, 1])
    met = c.summary_metrics(-np.log(ptrue[np.arange(4), ytrue]), ytrue, ptrue)
    brier_expected = float(np.mean((ptrue[:, 1] - ytrue) ** 2))
    checks["metric_sanity_ok"] = bool(abs(met["brier"] - brier_expected) < 1e-12 and abs(met["balanced_accuracy"] - 0.5 * (1.0 + 2.0 / 3.0)) < 1e-12 and met["accuracy"] == 0.75)
    details["metrics_check"] = met

    # 7. PCA/preprocessing isolation: test/held-out feature perturbations do not alter fitted transforms.
    tr_feat = rng.normal(size=(30, 12)); te_feat = rng.normal(size=(10, 12))
    pairs = np.array([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=np.int64)
    pf1 = p.fit_pca_pair_features(tr_feat, te_feat, pairs, 4, need_test=True)
    te_pert = te_feat.copy(); te_pert[:, :] = 1e6
    tr_pert = tr_feat.copy(); tr_pert[29, :] = -1e6  # held-out source index not in training pairs
    pf2 = p.fit_pca_pair_features(tr_pert, te_pert, pairs, 4, need_test=True)
    # Since held-out source 29 not in pairs, fitted PCA components/means identical.
    pca_iso = bool(np.max(np.abs(pf1["pca1_components"] - pf2["pca1_components"])) <= 1e-12
                   and np.max(np.abs(pf1["pca1_mean"] - pf2["pca1_mean"])) <= 1e-12
                   and np.max(np.abs(pf1["pca2_components"] - pf2["pca2_components"])) <= 1e-12)
    checks["pca_training_only_preprocessing_isolation_ok"] = pca_iso
    details["pca_isolation"] = {"max_component_diff": float(np.max(np.abs(pf1["pca1_components"] - pf2["pca1_components"]))),
                                "max_mean_diff": float(np.max(np.abs(pf1["pca1_mean"] - pf2["pca1_mean"]))),
                                "n_unique_m1": pf1["n_unique_m1"], "n_unique_m2": pf1["n_unique_m2"]}

    # 8. Synthetic controls: predictive interaction signal favors bilinear B/C over additive A in training/eval NLL; pure additive signal does not.
    ctrl_records = []
    for kind in ("interaction", "additive"):
        ntr, nte = 256, 256
        z1 = rng.normal(size=(ntr + nte, 4)); z2 = rng.normal(size=(ntr + nte, 4))
        if kind == "interaction":
            logit = 1.5 * (z1[:, 0] * z2[:, 0]) + 0.5 * (z1[:, 1] - z2[:, 1])
        else:
            logit = 1.5 * z1[:, 0] - 0.8 * z2[:, 1]
        probs = 1.0 / (1.0 + np.exp(-logit))
        yall = (rng.uniform(size=ntr + nte) < probs).astype(np.int64)
        des_tr = p.build_design(4, z1[:ntr], z2[:ntr]); des_te = p.build_design(4, z1[ntr:], z2[ntr:])
        fA = m.fit_shared_model(des_tr["XA"], yall[:ntr], 1.0, 2)
        fB = m.fit_shared_model(des_tr["XB"], yall[:ntr], 1.0, 2)
        nllA = _nll(m.predict_eta(fA, X=des_te["XA"]), yall[ntr:], 2)
        nllB = _nll(m.predict_eta(fB, X=des_te["XB"]), yall[ntr:], 2)
        ctrl_records.append({"kind": kind, "nll_A": nllA, "nll_B": nllB, "B_minus_A": nllB - nllA})
    inter = [r for r in ctrl_records if r["kind"] == "interaction"][0]
    add = [r for r in ctrl_records if r["kind"] == "additive"][0]
    checks["synthetic_interaction_and_additive_controls_ok"] = bool(inter["B_minus_A"] < -0.01 and add["B_minus_A"] > -0.02)
    details["synthetic_controls"] = ctrl_records

    # 9. Selection tie-breaking / F/C/D on synthetic prepare/evaluate condition.
    dsel = 4; ntrs = 64; nvals = 32; nevs = 64
    def mk(n):
        return p.build_design(dsel, rng.normal(size=(n, dsel)), rng.normal(size=(n, dsel)))
    folds_syn = [{"train": mk(ntrs), "val": mk(nvals), "n_train": ntrs, "n_val": nvals} for _ in range(3)]
    outer_syn = {"train": mk(ntrs), "eval": mk(nevs), "n_train": ntrs, "n_eval": nevs}
    dp_syn = {"folds": folds_syn, "outer": outer_syn, "dim": dsel, "budget": ntrs}
    ytrs = rng.integers(0, 2, ntrs); yevs = rng.integers(0, 2, nevs)
    yfs_tr = [rng.integers(0, 2, ntrs) for _ in range(3)]; yfs_va = [rng.integers(0, 2, nvals) for _ in range(3)]
    stats_syn = m._new_stats(); fb = []
    out_syn = p.evaluate_condition(dp_syn, "synergy", ytrs, yevs, yfs_tr, yfs_va,
                                   base_context={"generation_seed": VERIFY_SEED, "task": "synergy", "dim": dsel, "budget": ntrs},
                                   stats=stats_syn, fallback_records=fb, include_matched_search=True)
    sel = out_syn["selection"]
    C_val = np.asarray(out_syn["selected_cv_totals"]["C_matrix"])
    D_val = C_val[:, :8]
    cmin = float(np.min(C_val)); dmin = float(np.min(D_val)); amin = float(np.min(out_syn["selected_cv_totals"]["A"])); bmin = float(np.min(out_syn["selected_cv_totals"]["B"]))
    f_ok = abs(sel["F"]["val_nll"] - min(amin, bmin)) <= 1e-10
    if amin <= bmin:
        f_ok = f_ok and sel["F"]["family"] == "A" and abs(sel["F"]["lambda"] - out_syn["selection"]["A"]["lambda"]) <= 1e-12
    else:
        f_ok = f_ok and sel["F"]["family"] == "B" and abs(sel["F"]["lambda"] - out_syn["selection"]["B"]["lambda"]) <= 1e-12
    sel_ok = bool(abs(sel["C"]["val_nll"] - cmin) <= 1e-10 and abs(sel["D"]["val_nll"] - dmin) <= 1e-10
                  and sel["C"]["val_nll"] <= sel["D"]["val_nll"] + 1e-12 and f_ok
                  and sel["F_matched"]["candidate_count"] == 72 and sel["matched_grid_size_per_family"] == 36
                  and "A_matched" in out_syn["models"] and "B_matched" in out_syn["models"] and "F_matched" in out_syn["models"])
    checks["selection_C_D_F_matched_rules_ok"] = sel_ok
    details["selection_check"] = {"C_val": sel["C"]["val_nll"], "D_val": sel["D"]["val_nll"], "A_val": amin, "B_val": bmin,
                                  "F_selected": sel["F"], "C_selected": sel["C"], "D_selected": sel["D"],
                                  "F_matched_candidate_count": sel["F_matched"]["candidate_count"]}

    checks["all_checks_passed"] = all(checks.values())
    if not all(checks.values()):
        raise RuntimeError(f"Task2 verification failed: {[k for k, v in checks.items() if not v]}")
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    wall = float(time.time() - t0)
    private = {"schema_version": "paper_a_a2s4_task2_verification_private_v1",
               "status": "A2S4_TASK2_MODELS_SELECTION_VERIFIED_BEFORE_FREEZE",
               "date": "2026-12-21", "all_checks_passed": True, "checks": checks, "details": details,
               "resource_summary": {"cpu_seconds_self": cpu_self, "wall_seconds": wall, "gpu_hours": 0.0, "synthetic_only": True},
               "starting_head": c.EXPECTED_START_HEAD, "scope_preflight_sha256": c.EXPECTED_SCOPE_SHA}
    priv_path = Path(stage) / "task2_verification_v1/task2_verification_private_v1.json"
    if priv_path.exists() or public_receipt.exists():
        raise FileExistsError("Refusing to overwrite Task2 verification outputs")
    c.write_json(priv_path, private)
    public = {"schema_version": "paper_a_a2s4_task2_verification_receipt_v1",
              "status": private["status"], "date": private["date"], "all_checks_passed": True,
              "starting_head": c.EXPECTED_START_HEAD, "scope_preflight_sha256": c.EXPECTED_SCOPE_SHA,
              "synthetic_verification_only": True, "verification_only_seeds": VERIFY_SEED,
              "checks": checks,
              "verification_summary": {
                  "checks_total": len(checks), "checks_passed": int(sum(bool(v) for v in checks.values())),
                  "multiclass_fd_max_abs_grad_error": fd_multi,
                  "rank_fd_binary_max_abs_grad_error": fd_rank_b,
                  "rank_fd_multiclass_max_abs_grad_error": fd_rank_m,
                  "C_eq_B_and_C_inf_A_max_obj_prob_risk_diff": [max_obj_diff, max_prob_diff, max_nll_diff],
                  "representative_max_grad_inf": max_grad_conv,
                  "representative_max_objective_recompute_diff": max_obj_recompute,
                  "rank_comparator_records": rank_records,
                  "metrics_check": met,
                  "pca_isolation": details["pca_isolation"],
                  "synthetic_controls": ctrl_records,
                  "selection_check": details["selection_check"],
                  "approx_rank_note": details["rank_comparator"]["implementation_note"],
              },
              "resource_summary": private["resource_summary"],
              "private_results_file_sha256": c.sha256_file(priv_path),
              "stop_boundary": "STOP after A2-S4; no A2-S5, external real data, backbone retraining, CoMM pretraining, LSMI, confirmation, selector revival or historical protocol modification."}
    c.write_json(public_receipt, public)
    c.write_versioned_log(Path(stage) / "logs_v1", "a2s4_task2_verification_formal_run", json.dumps({
        "status": public["status"], "checks": len(checks), "all_pass": True,
        "cpu_seconds": cpu_self, "wall_seconds": wall, "receipt_sha256": c.sha256_file(public_receipt)}))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=c.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=c.PUBLIC_RECEIPT_DIR / "A2S4_TASK2_VERIFICATION_RECEIPT.json")
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_receipt)
        print(json.dumps({"status": out["status"], "all_checks_passed": out["all_checks_passed"],
                          "checks": out["checks"], "receipt_sha256": c.sha256_file(args.public_receipt)}, indent=2))
    except Exception:
        log = c.write_versioned_log(Path(args.stage_root) / "logs_v1", "a2s4_task2_verification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()
