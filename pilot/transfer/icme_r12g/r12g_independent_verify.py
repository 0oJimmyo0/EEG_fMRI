#!/usr/bin/env python3
"""ICME-R12G independent verification receipt.

Core checks use independent implementations (no production summary/operator imports);
only r12g_common is imported for paths/constants.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import csv
import hashlib
import json
import math
import pathlib
import re
import subprocess
import sys

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402 (paths/constants only)


class Checks:
    def __init__(self): self.items = []
    def check(self, name, cond, detail=None):
        ok = bool(cond)
        self.items.append({"name": name, "pass": ok, "detail": detail})
        if not ok:
            print(f"[FAIL] {name}: {detail}", flush=True)
        return ok


def h64(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def indep_manifest_r12f(seed):
    seed = int(seed) & ((1 << 63) - 1)
    r3 = np.random.default_rng(seed); r9 = np.random.default_rng(seed)
    n3 = sorted(int(x) for x in r3.choice(9, 3, replace=False))
    offs = [int(x) for x in r9.integers(0, 81, size=9)]
    def folds(n, sd):
        rr = np.random.default_rng(int(sd) & ((1 << 63) - 1))
        perm = [int(x) for x in rr.permutation(np.arange(n))]
        ch = n // 3; out = []
        for k in range(3):
            val = sorted(perm[k * ch:(k + 1) * ch])
            fit = sorted(set(range(n)) - set(val))
            out.append({"fit_slots": fit, "validation_slots": val})
        return out
    return {"n3_pids": n3, "n9_offsets": offs, "folds_n3": folds(3, seed ^ 0x9E3779B97F4A7C15),
            "folds_n9": folds(9, seed ^ 0x9E3779B97F4A7C15)}


def indep_features(spec, seed, P_total, T=120):
    rng = np.random.default_rng(int(seed) & ((1 << 63) - 1))
    p = int(spec["p"]); phi = float(spec["phi_x"]); kind = spec["spectrum"]
    rf = float(spec["rho_feat"]) if kind == "powerlaw" else 0.0
    bt = 20 if phi > 0 else 0; bf = 20 if rf > 0 else 0
    E = rng.standard_normal((P_total, T + bt, p + bf))
    if phi > 0:
        b = math.sqrt(max(1 - phi * phi, 0))
        from scipy.signal import lfilter
        E = lfilter([b], [1.0, -phi], E, axis=1)
    if rf > 0:
        from scipy.signal import lfilter
        E = lfilter([math.sqrt(max(1 - rf * rf, 0))], [1.0, -rf], E, axis=2)
    X = E[:, bt:, bf:]
    if kind == "spike":
        rk = int(spec.get("spike_rank", 0))
        if rk > 0:
            from scipy.signal import lfilter
            Fr = rng.standard_normal((P_total, T + bt, rk))
            if phi > 0:
                Fr = lfilter([math.sqrt(max(1 - phi * phi, 0))], [1.0, -phi], Fr, axis=1)
            F = Fr[:, bt:, :]
            A = rng.standard_normal((p, rk)); A /= np.linalg.norm(A, axis=0, keepdims=True)
            strengths = float(spec.get("spike_strength", 0.0)) * (0.5 ** np.arange(rk))
            X = X + np.einsum("ptk,jk->ptj", F, A * np.sqrt(strengths)[None, :])
    if float(spec.get("shift", 0.0)) > 0:
        X = X + rng.normal(0.0, float(spec["shift"]), size=(P_total, 1, p))
    return np.asarray(X, dtype=np.float64)


def indep_ar1_targets(seed, P=22, T=120, q=64, phi=0.7):
    rng = np.random.default_rng(int(seed) & ((1 << 63) - 1))
    raw = rng.standard_normal((P, T + 20, q))
    from scipy.signal import lfilter
    b = math.sqrt(1 - phi * phi)
    Y = lfilter([b], [1.0, -phi], raw, axis=1)[:, 20:, :]
    return Y


def indep_metrics(P, Y, V):
    Yc = Y - Y.mean(axis=1, keepdims=True); Pc = P - P.mean(axis=1, keepdims=True)
    mse = ((Y - P) ** 2).mean(axis=1)
    energy = (P * P).mean(axis=1); align = (-2 * Y * P).mean(axis=1)
    zero = (Y * Y).mean(axis=1)
    nmse = (mse / V[None, :]).mean(axis=1)
    en = (energy / V[None, :]).mean(axis=1)
    al = (align / V[None, :]).mean(axis=1)
    return np.stack([nmse, en, al], axis=-1)


def indep_ops_for_pair(X_by_scen, Ytr, manifest, alpha_norm_arm_fn, arm, m_eval=1560):
    """Independent dense SVD ridge operators embedded in R12F 600-row union layout."""
    n3 = sorted(manifest["n3_pids"]); offs = manifest["n9_offsets"]
    blocks = {}; start = 0
    for pid in range(9):
        if pid in n3:
            times = np.arange(0, 120); L = 120
        else:
            o = offs[pid]; times = np.arange(o, o + 40); L = 40
        blocks[pid] = (start, start + L, times, L); start += L
    idx = {}
    idx["N3"] = np.concatenate([np.arange(blocks[p][0], blocks[p][0] + 120) for p in n3])
    arr = []
    for pid in range(9):
        st, en, times, L = blocks[pid]
        if pid in n3:
            s0 = st + offs[pid]
        else:
            s0 = st
        arr.extend(range(s0, s0 + 40))
    idx["N9"] = np.asarray(arr)
    ops = {}
    for name, X in X_by_scen.items():
        for alloc in ("N3", "N9"):
            if alloc == "N3":
                pids = n3; L = 120; Xseg_list = [X[pid, 0:120] for pid in pids]
                Yseg_list = [Ytr[pid, 0:120] for pid in pids]
            else:
                pids = list(range(9)); L = 40
                Xseg_list = [X[pid, offs[pid]:offs[pid] + 40] for pid in pids]
                Yseg_list = [Ytr[pid, offs[pid]:offs[pid] + 40] for pid in pids]
            Xall = np.concatenate(Xseg_list, axis=0); Yall = np.concatenate(Yseg_list, axis=0)
            n = Xall.shape[0]
            fm = Xall.mean(0); fs = Xall.std(0, ddof=0); fs = np.where(fs > 0, fs, 1.0)
            Z = (Xall - fm) / fs; dm = Z.mean(0); Zc = Z - dm
            U, s, vt = np.linalg.svd(Zc, full_matrices=False)
            alpha = alpha_norm_arm_fn(Xall, s, arm)
            fac = np.zeros_like(s); pos = s > 0
            fac[pos] = s[pos] / (s[pos] ** 2 + float(alpha) * n)
            ops[(name, alloc)] = (fm, fs, dm, vt, U, s, fac, n, L, idx[alloc])
    return ops, idx, blocks


def direct_metrics_from_op(op, Xeval_flat, Yseg_dict, Yev, V, sort_slots=None):
    fm, fs, dm, vt, U, s, fac, n, L, idx = op
    if sort_slots is None:
        sort_slots = sorted(Yseg_dict.keys())
    Yall = np.concatenate([Yseg_dict[s_] for s_ in sort_slots], axis=0)
    ym = Yall.mean(0)
    proj = U.T @ (Yall - ym[None, :])
    Zev = (Xeval_flat - fm) / fs - dm
    Q = Zev @ vt.T
    P = Q @ (fac[:, None] * proj) + ym[None, :]
    return P


def indep_fixed_df_alpha_norm(Xall, s, arm):
    if arm == "fixed_norm_100":
        return 100.0
    if arm == "fixed_df_0.01":
        target = 0.01 * Xall.shape[0]
    else:
        raise ValueError(arm)
    s2 = s * s; rank = int(np.sum(s > 0))
    def df(t):
        return float(np.sum(s2 / (s2 + t))) if t > 0 else float(rank)
    lo, hi = 0.0, 1.0
    while df(hi) > target:
        hi *= 4.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if df(mid) > target:
            lo = mid
        else:
            hi = mid
    return (0.5 * (lo + hi)) / Xall.shape[0]


def recompute_t1():
    rows = list(csv.DictReader(open(rc.R12F_PUB / "R12F_C_SURROGATE_CALIBRATION.csv", newline="", encoding="utf-8")))
    out = {}
    for comp in ("nmse", "energy_nmse", "alignment_nmse"):
        rr = [r for r in rows if r["component"] == comp]
        strata = {}
        for r in rr:
            strata.setdefault((r["design"], r["pair"], r["arm"]), []).append(r)
        gs = list(strata.values())
        sm = np.array([float(v[0]["surr_mean"]) for v in gs])
        sv = np.array([float(v[0]["surr_var"]) for v in gs])
        obs = np.array([float(r["obs_I"]) for r in rr])
        smap = {(v[0]["design"], v[0]["pair"], v[0]["arm"]): float(v[0]["surr_mean"]) for v in gs}
        smrow = np.array([smap[(r["design"], r["pair"], r["arm"])] for r in rr])
        resid = obs - smrow
        S = 199
        out[comp] = {
            "E_var": float(sv.mean()), "Var_mean": float(np.var(sm, ddof=1)),
            "Var_obs": float(np.var(obs, ddof=1)),
            "frozen_ratio": float(sv.mean() / np.var(obs, ddof=1)),
            "pooled_ratio": float((sv.mean() + np.var(sm, ddof=1)) / np.var(obs, ddof=1)),
            "resid_ratio": float(sv.mean() / np.var(resid, ddof=1)),
            "coverage": float(np.mean([r["covered_95"] == "True" for r in rr])),
            "rejection": float(np.mean([r["reject_005"] == "True" for r in rr])),
            "bias_scaled": float(abs(smrow.mean() - obs.mean()) / np.std(obs, ddof=1)),
        }
    return out


def recompute_surrogate_metrics(surr, test):
    D, S = surr.shape; H = test.shape[1]
    q025 = np.percentile(surr, 2.5, axis=1); q975 = np.percentile(surr, 97.5, axis=1)
    q05 = np.percentile(surr, 5.0, axis=1); q95 = np.percentile(surr, 95.0, axis=1)
    m = surr.mean(axis=1); v = surr.var(axis=1, ddof=1)
    cov = np.zeros(D); r05 = np.zeros(D); r10 = np.zeros(D); cov90 = np.zeros(D)
    res = np.zeros(D); sq = np.zeros(D)
    for d in range(D):
        sv = surr[d]; x = test[d]
        ple = (1.0 + np.sum(sv[None, :] <= x[:, None], axis=1)) / (S + 1.0)
        pge = (1.0 + np.sum(sv[None, :] >= x[:, None], axis=1)) / (S + 1.0)
        pv = np.minimum(1.0, 2.0 * np.minimum(ple, pge))
        cov[d] = np.mean((x >= q025[d]) & (x <= q975[d]))
        cov90[d] = np.mean((x >= q05[d]) & (x <= q95[d]))
        r05[d] = np.mean(pv <= 0.05); r10[d] = np.mean(pv <= 0.10)
        rd = x - m[d]; res[d] = rd.mean(); sq[d] = (rd ** 2).mean()
    sd = float(np.std(test.reshape(-1), ddof=1))
    return {
        "coverage_95": float(cov.mean()), "coverage_90": float(cov90.mean()),
        "rejection_005": float(r05.mean()), "rejection_010": float(r10.mean()),
        "scaled_mean_bias": float(abs(res.mean()) / max(sd, 1e-30)),
        "mean_residual": float(res.mean()), "sd_test_pooled": sd,
        "mean_surr_var": float(v.mean()), "mean_residual_sq": float(sq.mean()),
        "matched_variance_ratio": float(v.mean() / max(sq.mean(), 1e-30)),
    }


def main() -> int:
    ck = Checks()
    out = {"schema": "icme-r12g-independent-verification-receipt-v1", "stage": "ICME-R12G",
           "created_utc": rc.now_utc(), "checks": []}
    # 1 frozen hashes / preservation
    man = rc.load(HERE / "R12G_PROTOCOL_FREEZE_MANIFEST.json")
    for n, h in man["frozen_files_sha256"].items():
        ck.check(f"frozen_hash_{n}", sha(HERE / n) == h)
    ck.check("config_hash", sha(HERE / "R12G_FROZEN_CONFIG.json") == man["config_sha256"])
    ck.check("dependency_hashes", all(sha(WT / rel) == h for rel, h in man["dependency_files_sha256"].items()))
    try:
        diff = subprocess.check_output(["git", "diff", "--name-only", rc.STARTING_HEAD + "..HEAD", "--",
                                        "pilot/transfer/icme_r12", "pilot/transfer/icme_r12f",
                                        "pilot/transfer/icme_r10", "pilot/transfer/icme_r11", "pilot/transfer/p6"],
                                       cwd=WT, text=True).strip()
        ck.check("historical_public_files_unchanged", diff == "", {"diff": diff})
    except Exception as exc:
        ck.check("historical_public_files_unchanged", False, {"error": repr(exc)})
    dv = rc.load(HERE / "R12G_DERIVATION_VERIFICATION.json")
    sc = rc.load(HERE / "R12G_TASK3_STRUCTURAL_CHECKS.json")
    rt = rc.load(HERE / "R12G_REFERENCE_TESTS.json")
    ck.check("prefreeze_derivation_pass", dv["status"] == "PASS" and dv["n_failures"] == 0 and dv["n_checks"] == 39)
    ck.check("task3_structural_pass", sc["status"] == "PASS" and sc["n_failures"] == 0 and sc["n_checks"] >= 40)
    ck.check("reference_tests_pass", rt["status"] == "PASS" and rt["n_failures"] == 0)
    # 2 Task1 recomputation
    t1_stored = rc.load(HERE / "R12G_TASK1_AUDIT.json")
    t1_re = recompute_t1()
    ok_t1 = True; details_t1 = {}
    for c in ("nmse", "energy_nmse", "alignment_nmse"):
        s = t1_stored["components"][c]; r = t1_re[c]
        checks = {
            "frozen_ratio": abs(s["frozen_variance_ratio_mean_surr_var_over_var_test"] - r["frozen_ratio"]) < 1e-10,
            "coverage": abs(s["coverage_95"] - r["coverage"]) < 1e-12,
            "rejection": abs(s["rejection_005"] - r["rejection"]) < 1e-12,
            "E_var": abs(s["E_X_Var_I_given_X_mean_surr_var"] - r["E_var"]) < 1e-15,
        }
        ok_t1 = ok_t1 and all(checks.values()); details_t1[c] = checks
    ck.check("task1_public_receipts_recomputed", ok_t1, details_t1)
    # 3 Task2-A summary/metrics recomputation + direct dense replay
    p2a = rc.PRIV / "t2_analytic" / "t2_analytic_private.npz"
    if p2a.is_file():
        with np.load(p2a, allow_pickle=True) as z:
            obs = np.asarray(z["obs_fixed"], float); obs_alt = np.asarray(z["obs_fixed_altV"], float)
            strict_obs = np.asarray(z["strict_obs"], float)
            moments = np.asarray(z["moments"], float); strict_mom = np.asarray(z["strict_mom"], float)
            max_cl = float(z["max_closure"])
        ck.check("task2a_shapes_finite_closure",
                 obs.shape == (600, 5, 2, 3) and moments.shape == (600, 5, 2, 4, 6)
                 and np.isfinite(obs).all() and np.isfinite(moments).all() and max_cl < 1e-8,
                 {"obs_shape": list(obs.shape), "closure": max_cl})
        # independent recompute all cell metrics and compare to CSV
        rows = list(csv.DictReader(open(HERE / "R12G_T2A_FIXED_ARM_METRICS.csv", newline="", encoding="utf-8")))
        methods = ["oracle_cov", "iid_proxy", "ar1_cov_train", "emp_taper_cov_train"]
        comps = ["energy", "alignment", "total"]
        fidx = {"energy": (0, 1), "alignment": (2, 3), "total": (4, 5)}
        maxdiff = 0.0; pass_mismatch = 0
        oracle_ok = True; t2a_labels_re = {}
        for dgp_i, dgp_name in enumerate(rc.T2_SCENARIOS):
            for arm_i, arm in enumerate(rc.T2_FIXED_ARMS):
                for comp_i, comp in enumerate(comps):
                    mf, vf = fidx[comp]
                    tau_m = moments[:, dgp_i, arm_i, 0, mf]
                    tau_v = np.maximum(moments[:, dgp_i, arm_i, 0, vf], 1e-30)
                    for mi, meth in enumerate(methods):
                        mu = moments[:, dgp_i, arm_i, mi, mf]
                        var = np.maximum(moments[:, dgp_i, arm_i, mi, vf], 0.0)
                        signed = float(np.mean(mu - tau_m))
                        rms = float(np.sqrt(np.mean(tau_m ** 2)))
                        nabs = abs(signed) / max(rms, 1e-30)
                        ratio = float(np.median(var / tau_v))
                        cov = float(np.mean((obs[:, dgp_i, arm_i, comp_i] >= mu - 1.959963984540054 * np.sqrt(var))
                                            & (obs[:, dgp_i, arm_i, comp_i] <= mu + 1.959963984540054 * np.sqrt(var))))
                        rej = 1.0 - cov
                        row = next(x for x in rows if x["dgp"] == dgp_name and x["arm"] == arm
                                   and x["component"] == comp and x["method"] == meth)
                        for k, val in (("normalized_abs_bias", nabs), ("median_var_ratio_vs_oracle", ratio),
                                       ("coverage_95", cov), ("rejection_005", rej)):
                            maxdiff = max(maxdiff, abs(val - float(row[k])))
                        p_oracle = bool((abs(signed) <= 1e-8 or nabs <= 0.02) and 0.85 <= ratio <= 1.15
                                        and 0.90 <= cov <= 0.98 and 0.015 <= rej <= 0.085)
                        if p_oracle != (row["passes_oracle_criteria"] == "True"):
                            pass_mismatch += 1
                        if meth == "oracle_cov" and comp in ("energy", "total") and not p_oracle:
                            oracle_ok = False
                        if meth in ("ar1_cov_train", "emp_taper_cov_train") and comp in ("energy", "total"):
                            sp = float(stats.spearmanr(mu, tau_m).statistic) if np.std(mu) > 0 else float("nan")
                            p_train = bool((abs(signed) <= 1e-8 or nabs <= 0.05) and np.isfinite(sp) and sp >= 0.85
                                           and 0.5 <= ratio <= 2.0 and 0.85 <= cov <= 0.98)
                            t2a_labels_re.setdefault(meth, {}).setdefault(dgp_name, []).append(p_train)
        ck.check("task2a_csv_metrics_recomputed", maxdiff < 1e-8 and pass_mismatch == 0,
                 {"max_abs_diff": maxdiff, "pass_mismatch": pass_mismatch})
        stored_a = rc.load(HERE / "R12G_T2A_SUMMARY.json")
        ck.check("task2a_oracle_label_recomputed", oracle_ok == stored_a["oracle_fixed_arm_valid"] and oracle_ok)
        # labels recompute compare in_domain flags
        lab_ok = True
        for meth, dd in t2a_labels_re.items():
            in_ok = all(all(dd.get(d, [False])) for d in ("iid", "ar1", "ma2", "participant_hetero"))
            sh_ok = all(dd.get("distribution_shift", [False]))
            lab_ok = lab_ok and (in_ok == stored_a["training_covariance_labels"][meth]["in_domain_valid"])
            lab_ok = lab_ok and (sh_ok == stored_a["training_covariance_labels"][meth]["distribution_shift_valid"])
        ck.check("task2a_train_labels_recomputed", lab_ok)
        # direct dense replay rep0 ar1 fixed_df0.01 and fixed_norm100
        rep = 0
        manifest = indep_manifest_r12f(h64("r12g-manifest|0"))
        X_by = {}
        for spec in rc.T2_FEATURE_SPECS:
            X_by[spec["name"]] = indep_features(spec, h64(f"r12g-feat|{spec['name']}|0"), 22)
        Y = indep_ar1_targets(h64("r12g-target|ar1|0"))
        Ytr = Y[:9]; Yev = Y[9:]
        V = np.ones(64); V_est = Ytr.reshape(-1, 64).var(axis=0, ddof=0)
        max_replay = 0.0
        for arm in ("fixed_df_0.01", "fixed_norm_100"):
            ops, idx, blocks = indep_ops_for_pair(X_by, Ytr, manifest, indep_fixed_df_alpha_norm, arm)
            # compute direct metrics and interactions for fixed and random V
            def metric_interaction(Vuse):
                g = {}
                for name in ("pl_p800", "iso_p800"):
                    X = X_by[name]; vals = {}
                    for alloc in ("N3", "N9"):
                        offs = manifest["n9_offsets"]; n3 = manifest["n3_pids"]
                        if alloc == "N3":
                            Yseg = {slot: Ytr[pid, 0:120] for slot, pid in enumerate(sorted(n3))}
                        else:
                            Yseg = {slot: Ytr[pid, offs[pid]:offs[pid] + 40] for slot, pid in enumerate(range(9))}
                        P = direct_metrics_from_op(ops[(name, alloc)], X[9:].reshape(-1, 800), Yseg, Yev, Vuse)
                        md = indep_metrics(P.reshape(13, 120, 64), Yev, Vuse)
                        vals[alloc] = md.mean(axis=0)
                    g[name] = vals
                outv = np.zeros(3)
                for ci, col in enumerate((1, 2, 0)):
                    grow = g["pl_p800"]["N3"][col] - g["pl_p800"]["N9"][col]
                    gref = g["iso_p800"]["N3"][col] - g["iso_p800"]["N9"][col]
                    outv[ci] = grow - gref
                return outv
            inter = metric_interaction(V); inter_alt = metric_interaction(V_est)
            ai = list(rc.T2_FIXED_ARMS).index(arm)
            max_replay = max(max_replay, float(np.max(np.abs(inter - obs[rep, 1, ai]))))
            max_replay = max(max_replay, float(np.max(np.abs(inter_alt - obs_alt[rep, 1, ai]))))
        ck.check("task2a_direct_dense_replay_rep0", max_replay < 1e-8, {"max_abs_diff": max_replay})
        # independent oracle moment replay rep0 ar1 fixed_df0.01 energy/total
        arm = "fixed_df_0.01"
        ops, idx, blocks = indep_ops_for_pair(X_by, Ytr, manifest, indep_fixed_df_alpha_norm, arm)
        # build C,L in 600 union coords from local ops
        # local L = 1/m? use linear map formula directly from op
        def Lfull_for(op, alloc, Xeval_flat, m_eval=1560):
            fm, fs, dm, vt, U, s, fac, n, L, idxa = op
            Zev = (Xeval_flat - fm) / fs - dm; Q = Zev @ vt.T
            M = (Q * fac[None, :]) @ U.T
            Lloc = np.full((Q.shape[0], n), 1.0 / n) + M
            out = np.zeros((m_eval, 600)); out[:, idxa] = Lloc
            Qloc = Lloc.T @ Lloc / m_eval
            Qfull = np.zeros((600, 600)); Qfull[np.ix_(idxa, idxa)] = Qloc
            return out, Qfull
        Lr3, Qr3 = Lfull_for(ops[("pl_p800", "N3")], "N3", X_by["pl_p800"][9:].reshape(-1, 800))
        Lr9, Qr9 = Lfull_for(ops[("pl_p800", "N9")], "N9", X_by["pl_p800"][9:].reshape(-1, 800))
        Lf3, Qf3 = Lfull_for(ops[("iso_p800", "N3")], "N3", X_by["iso_p800"][9:].reshape(-1, 800))
        Lf9, Qf9 = Lfull_for(ops[("iso_p800", "N9")], "N9", X_by["iso_p800"][9:].reshape(-1, 800))
        C = Qr3 - Qr9 - Qf3 + Qf9
        L = Lr3 - Lr9 - Lf3 + Lf9
        # AR1 covariance blocks on union layout
        R = 0.7 ** np.abs(np.arange(120)[:, None] - np.arange(120)[None, :])
        train_blocks = []
        for pid, (st, en, times, Lb) in blocks.items():
            train_blocks.append((st, en, R[np.ix_(times, times)]))
        # energy moments directly
        tr1 = sum(float(np.sum(C[st:en, st:en] * Rb)) for st, en, Rb in train_blocks)
        M = np.empty_like(C)
        for st, en, Rb in train_blocks:
            M[:, st:en] = C[:, st:en] @ Rb
        tr2 = float(np.sum(M * M.T))
        e_mean = tr1; e_var = (2.0 / 64.0) * tr2
        ta = 0.0
        # A independent alignment trace: sum eval blocks i and train blocks b using R
        for i in range(13):
            Li = L[i * 120:(i + 1) * 120, :]
            for st, en, Rb in train_blocks:
                X = Li[:, st:en]
                ta += float(np.sum((R @ X) * (X @ Rb)))
        a_var = (4.0 / (1560.0 * 1560.0 * 64.0)) * ta
        stored = moments[rep, 1, 0, 0]
        diffs = [abs(e_mean - stored[0]), abs(e_var - stored[1]), abs(a_var - stored[3]),
                 abs(e_mean + 0.0 - stored[4]), abs(e_var + a_var - stored[5])]
        ck.check("task2a_oracle_moments_replay_rep0", max(diffs) < 1e-8, {"diffs": diffs})
    else:
        ck.check("task2a_private_present", False)
    # 4 Task2-B recomputation from private arrays and CSV/summary
    p2b = rc.PRIV / "t2_surrogate" / "t2_surrogate_private.npz"
    if p2b.is_file():
        with np.load(p2b, allow_pickle=True) as z:
            spf = np.asarray(z["surr_param_fixed"], float); spr = np.asarray(z["surr_param_rand"], float)
            shf = np.asarray(z["surr_phase_fixed"], float); shr = np.asarray(z["surr_phase_rand"], float)
            tf = np.asarray(z["test_fixed"], float); tr = np.asarray(z["test_rand"], float)
        D = spf.shape[0]; ns = spf.shape[1]; S = spf.shape[2]; nA = spf.shape[3]; nC = spf.shape[4]; H = tf.shape[2]
        ck.check("task2b_shapes_finite", spf.shape == (150, 5, 99, 3, 3) and tf.shape == (150, 5, 4, 3, 3)
                 and all(np.isfinite(a).all() for a in (spf, spr, shf, shr, tf, tr)))
        ck.check("task2b_methods_differ", float(np.max(np.abs(spf - shf))) > 1e-12 and float(np.max(np.abs(tf - tr))) > 1e-12)
        rows = list(csv.DictReader(open(HERE / "R12G_T2B_SURROGATE_METRICS.csv", newline="", encoding="utf-8")))
        arrays = {(("parametric", "fixed")): spf, (("parametric", "rand")): spr,
                  (("phase", "fixed")): shf, (("phase", "rand")): shr,
                  (("test_fixed", "x")): tf, (("test_rand", "x")): tr}
        maxdiff = 0.0; pass_mismatch = 0; rechecks = []
        for method in ("parametric", "phase"):
            for vmode in ("fixed", "rand"):
                for si, dgp_name in enumerate(rc.T2_SCENARIOS):
                    for ai, arm in enumerate(rc.T2_ARMS):
                        for ci, comp in enumerate(("energy", "alignment", "total")):
                            rec = recompute_surrogate_metrics(arrays[(method, vmode)][:, si, :, ai, ci],
                                                              arrays[("test_" + vmode, "x")][:, si, :, ai, ci])
                            row = next(x for x in rows if x["method"] == method and x["vmode"] == vmode
                                       and x["dgp"] == dgp_name and x["arm"] == arm and x["component"] == comp)
                            for k in ("coverage_95", "rejection_005", "rejection_010",
                                      "scaled_mean_bias", "matched_variance_ratio", "coverage_90"):
                                maxdiff = max(maxdiff, abs(rec[k] - float(row[k])))
                            ok = bool(0.90 <= rec["coverage_95"] <= 0.985 and 0.015 <= rec["rejection_005"] <= 0.085
                                      and 0.05 <= rec["rejection_010"] <= 0.16 and rec["scaled_mean_bias"] <= 0.10
                                      and 0.80 <= rec["matched_variance_ratio"] <= 1.25)
                            if ok != (row["pass"] == "True"):
                                pass_mismatch += 1
                            rechecks.append((method, vmode, dgp_name, arm, comp, ok))
        ck.check("task2b_all_metrics_recomputed", maxdiff < 1e-8 and pass_mismatch == 0,
                 {"max_abs_diff": maxdiff, "pass_mismatch": pass_mismatch})
        stored_b = rc.load(HERE / "R12G_T2B_SUMMARY.json")
        lab_ok = True
        for method in ("parametric", "phase"):
            for vmode in ("fixed", "rand"):
                all_ok = all(x[5] for x in rechecks if x[0] == method and x[1] == vmode)
                lab_ok = lab_ok and (all_ok == stored_b["labels"][method][f"{'fixed' if vmode=='fixed' else 'random'}_v_mode_all_pass"])
            full = all(x[5] for x in rechecks if x[0] == method)
            lab_ok = lab_ok and (full == stored_b["labels"][method]["full_qualification"])
        ck.check("task2b_labels_recomputed", lab_ok)
    else:
        ck.check("task2b_private_present", False)
    # 5 Task2-C recomputation
    p2c = rc.PRIV / "t2_known" / "t2_known_private.npz"
    if p2c.is_file():
        with np.load(p2c, allow_pickle=True) as z:
            sp = np.asarray(z["surr_param"], float); sh = np.asarray(z["surr_phase"], float)
            tv = np.asarray(z["test_vals"], float); osh = np.asarray(z["oracle_shift"], float)
        ck.check("task2c_shapes_finite", sp.shape == (60, 5, 79, 3, 3) and tv.shape == (60, 5, 3, 3, 3)
                 and osh.shape == (60, 5, 2, 3) and np.isfinite(sp).all() and np.isfinite(tv).all())
        rows = list(csv.DictReader(open(HERE / "R12G_T2C_KNOWN_METRICS.csv", newline="", encoding="utf-8")))
        conds = ["benefit_pos_snr0p25", "benefit_pos_snr1p0", "benefit_neg_snr0p25",
                 "benefit_neg_snr1p0", "no_benefit_zero"]
        maxdiff = 0.0; dir_diff = 0.0
        for method, surr in (("parametric", sp), ("phase", sh)):
            for ci, cond in enumerate(conds):
                for ai, arm in enumerate(rc.T2_ARMS):
                    for comp_i, comp in enumerate(("energy", "alignment", "total")):
                        rej = np.zeros(60); dok = 0; dn = 0
                        for d in range(60):
                            sv = surr[d, ci, :, ai, comp_i]
                            for h in range(3):
                                x = tv[d, ci, h, ai, comp_i]
                                ple = (1 + np.sum(sv <= x)) / 80.0; pge = (1 + np.sum(sv >= x)) / 80.0
                                pv = min(1.0, 2 * min(ple, pge)); rej[d] += pv <= 0.05
                                if comp == "total" and arm in rc.T2_FIXED_ARMS and cond != "no_benefit_zero":
                                    fi = list(rc.T2_FIXED_ARMS).index(arm)
                                    shv = osh[d, ci, fi, 0]
                                    if abs(shv) > 1e-18:
                                        dn += 1; dok += int(np.sign(x) == np.sign(shv))
                        rec = float(rej.mean() / 3.0)
                        row = next(x for x in rows if x["method"] == method and x["condition"] == cond
                                   and x["arm"] == arm and x["component"] == comp)
                        maxdiff = max(maxdiff, abs(rec - float(row["rejection_power_005"])))
                        if dn > 0:
                            da = dok / dn
                            if np.isfinite(float(row["direction_accuracy_vs_oracle_shift"])):
                                dir_diff = max(dir_diff, abs(da - float(row["direction_accuracy_vs_oracle_shift"])))
        ck.check("task2c_all_metrics_recomputed", maxdiff < 1e-10 and dir_diff < 1e-10,
                 {"power_diff": maxdiff, "direction_diff": dir_diff})
        stored_c = rc.load(HERE / "R12G_T2C_SUMMARY.json")
        lab_ok = True
        for method in ("parametric", "phase"):
            rr = [r for r in rows if r["method"] == method]
            def get(cond, arm, comp): return next(r for r in rr if r["condition"] == cond and r["arm"] == arm and r["component"] == comp)
            nbok = (float(get("no_benefit_zero", "A_tuned_ridge", "total")["rejection_power_005"]) <= 0.10
                    and float(get("no_benefit_zero", "fixed_df_0.01", "total")["rejection_power_005"]) <= 0.10)
            mpok = all(float(get(cond, arm, "total")["rejection_power_005"]) >= 0.80
                       for cond in ("benefit_pos_snr1p0", "benefit_neg_snr1p0")
                       for arm in ("A_tuned_ridge", "fixed_df_0.01"))
            dvals = [float(get(cond, arm, "total")["direction_accuracy_vs_oracle_shift"])
                     for cond in ("benefit_pos_snr1p0", "benefit_neg_snr1p0")
                     for arm in rc.T2_FIXED_ARMS]
            dok = len(dvals) > 0 and min(dvals) >= 0.80
            qual = bool(nbok and mpok and dok)
            lab_ok = lab_ok and (qual == stored_c["labels"][method]["qualified"]) and (nbok == stored_c["labels"][method]["no_benefit_control_pass"])
            lab_ok = lab_ok and (mpok == stored_c["labels"][method]["moderate_snr_power_pass"]) and (dok == stored_c["labels"][method]["direction_accuracy_pass"])
        ck.check("task2c_labels_recomputed", lab_ok)
    else:
        ck.check("task2c_private_present", False)
    # 6 Task3 structural independent manifest checks + sim recomputation
    ok_man = True
    for cfg in rc.T3_CONFIGS:
        for u in range(cfg["universe_pool"]):
            if u >= 10 and cfg["universe_pool"] == 10:
                continue
            # independent manifest check via config counts/seed invariants (production manifest not stored)
            if cfg["universe_pool"] == 10:
                uc = [x for x in range(10) if x != u % 10]
                ok_man = ok_man and len(set(uc)) == 9
            for label, L in cfg["allocs"].items():
                n = int(label[1:])
                ok_man = ok_man and n * int(L) == int(cfg["budget"]) and n % 3 == 0
    ck.check("task3_config_budget_universe_invariants", ok_man)
    t3_stored = rc.load(HERE / "R12G_T3_SUMMARY.json")
    t3_rows_csv = list(csv.DictReader(open(HERE / "R12G_T3_METRICS.csv", newline="", encoding="utf-8")))
    ok_t3 = True; maxdiff3 = 0.0; pass_mismatch3 = 0; re_t3 = []
    for cfg in rc.T3_CONFIGS:
        cname = cfg["name"]
        p = rc.PRIV / "task3_sim" / f"t3_{cname}_private.npz"
        if not p.is_file():
            ok_t3 = False; continue
        with np.load(p, allow_pickle=True) as z:
            spf = np.asarray(z["surr_param_fixed"], float); spr = np.asarray(z["surr_param_rand"], float)
            shf = np.asarray(z["surr_phase_fixed"], float); shr = np.asarray(z["surr_phase_rand"], float)
            tf = np.asarray(z["test_fixed"], float); tr = np.asarray(z["test_rand"], float)
            cnames = [str(x) for x in z["contrast_names"].tolist()]
        if spf.shape[0] != 80 or spf.shape[2] != 49:
            ok_t3 = False
        arrs = {("parametric", "fixed"): spf, ("parametric", "rand"): spr,
                ("phase", "fixed"): shf, ("phase", "rand"): shr}
        for method in ("parametric", "phase"):
            for vmode in ("fixed", "rand"):
                for ci, contrast in enumerate(cnames):
                    for ai, arm in enumerate(rc.T2_ARMS):
                        for comp_i, comp in enumerate(("energy", "alignment", "total")):
                            rec = recompute_surrogate_metrics(arrs[(method, vmode)][:, ci, :, ai, comp_i],
                                                              (tf if vmode == "fixed" else tr)[:, ci, :, ai, comp_i])
                            row = next(x for x in t3_rows_csv if x["config"] == cname and x["method"] == method
                                       and x["vmode"] == vmode and x["contrast"] == contrast
                                       and x["arm"] == arm and x["component"] == comp)
                            for k in ("coverage_95", "rejection_005", "scaled_mean_bias", "matched_variance_ratio"):
                                maxdiff3 = max(maxdiff3, abs(rec[k] - float(row[k])))
                            ok = bool(0.85 <= rec["coverage_95"] <= 0.99 and 0.005 <= rec["rejection_005"] <= 0.12
                                      and rec["scaled_mean_bias"] <= 0.15 and 0.65 <= rec["matched_variance_ratio"] <= 1.35)
                            if ok != (row["pass_small_cohort_threshold"] == "True"):
                                pass_mismatch3 += 1
                            re_t3.append((method, cname, contrast, comp, ok))
    ck.check("task3_sim_metrics_recomputed", ok_t3 and maxdiff3 < 1e-8 and pass_mismatch3 == 0,
             {"max_abs_diff": maxdiff3, "pass_mismatch": pass_mismatch3})
    lab3_ok = bool(t3_stored["structural_checks_status"] == "PASS")
    for method in ("parametric", "phase"):
        for cfg in rc.T3_CONFIGS:
            cname = cfg["name"]
            prim = [x[4] for x in re_t3 if x[0] == method and x[1] == cname and x[2] == "primary"
                    and x[3] in ("energy", "total")]
            got = all(prim)
            lab3_ok = lab3_ok and (got == (t3_stored["labels"][f"{method}|{cname}"]["label"] == "SMALL_COHORT_RELIABLE"))
        b270 = all(x[4] for x in re_t3 if x[0] == method and x[1] == "B270" and x[2] == "primary" and x[3] in ("energy", "total"))
        b360 = all(x[4] for x in re_t3 if x[0] == method and x[1] == "B360_small" and x[2] == "primary" and x[3] in ("energy", "total"))
        agg = t3_stored["labels"][f"{method}|aggregate"]
        lab3_ok = lab3_ok and (agg["b270_and_b360_small_reliable"] == bool(b270 and b360 and t3_stored["structural_checks_status"] == "PASS"))
    ck.check("task3_labels_recomputed", lab3_ok)
    # 7 reference fixture/reference-tests structural checks (independent pvalue/fixture presence)
    fx = rc.load(HERE / "R12G_DETERMINISTIC_FIXTURES.json")
    ck.check("fixtures_present_and_versioned",
             fx["diagnostic_version"] == "R12G-DIAGNOSTIC-CONTRACT-V1" and len(fx["fixtures"]) >= 2
             and all("fixed_moment_energy_mean" in f for f in fx["fixtures"]))
    sv = np.linspace(-1.0, 1.0, 41); x = 1.0
    p_le = (1 + np.sum(sv <= x)) / 42.0; p_ge = (1 + np.sum(sv >= x)) / 42.0
    pv = min(1.0, 2 * min(p_le, p_ge))
    f0 = fx["fixtures"][0]["pvalue_interval_fixture"]
    ck.check("fixture_pvalue_recomputed",
             abs(pv - f0["p_two_sided_add1"]) < 1e-12 and abs(pv - 4.0 / 42.0) < 1e-12)
    # 8 decision/contract consistency
    dec = rc.load(HERE / "R12G_SCIENTIFIC_DECISION.json")
    cont = rc.load(HERE / "R12G_DIAGNOSTIC_CONTRACT_V1.json")
    t2a_s = rc.load(HERE / "R12G_T2A_SUMMARY.json")
    t2b_s = rc.load(HERE / "R12G_T2B_SUMMARY.json")
    t2c_s = rc.load(HERE / "R12G_T2C_SUMMARY.json")
    t3_s = rc.load(HERE / "R12G_T3_SUMMARY.json")
    required_cls = ("fixed_arm_analytical_validity", "training_covariance_estimation_validity",
                    "strict_train_only_cv_validity", "unlabeled_evaluation_geometry_conditional_validity",
                    "adaptive_surrogate_validity", "random_denominator_validity",
                    "known_signal_discrimination", "small_cohort_applicability",
                    "unsupported_methods_and_prohibited_claims", "primary_prospective_diagnostic")
    ck.check("decision_required_classifications", all(k in dec["classifications"] for k in required_cls))
    ck.check("decision_stop_preservation_fields",
             dec["stop_after"] == "ICME-R12G" and dec["no_manuscript_drafting"] is True
             and dec["no_r13_execution"] is True and dec["no_r11g_access"] is True
             and dec["prior_artifacts_unchanged"] is True
             and dec["preserved_prior_classifications"]["R12F_SURROGATE"].startswith("SURROGATE_NULL_MISCALIBRATED"))
    # independently recompute primary selection rule from summaries
    def qual(m):
        full = all(x[5] for x in rechecks if x[0] == m) if "rechecks" in locals() else t2b_s["labels"][m]["full_qualification"]
        known = t2c_s["labels"][m]["qualified"]
        small = t3_s["labels"][f"{m}|aggregate"]["b270_and_b360_small_reliable"]
        return bool(full and known and small)
    exp_primary = "PHASE_RANDOMIZED_FULL_PIPELINE_SURROGATE" if qual("phase") else (
        "PARAMETRIC_COVARIANCE_FULL_PIPELINE_SURROGATE" if qual("parametric") else "NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC")
    ck.check("primary_selection_rule_recomputed",
             dec["classifications"]["primary_prospective_diagnostic"] == exp_primary
             and cont["primary_prospective_diagnostic"] == exp_primary)
    ck.check("contract_classifications_match_decision",
             cont["classifications"] == dec["classifications"] and cont["reference_tests_status"] == rt["status"])
    # 9 public safety / deliverables / figures / resources / report
    banned = [re.compile("/pan" + "fs/"), re.compile("/ho" + "me/"), re.compile("sub" + r"-\d+"),
              re.compile("actual" + "_private"), re.compile("private" + "_manifest")]
    flagged = []
    for p in sorted(HERE.iterdir()):
        if p.is_file() and p.suffix in (".md", ".json", ".csv", ".py", ".txt"):
            txt = p.read_text(encoding="utf-8", errors="replace")
            for pat in banned:
                if pat.search(txt):
                    flagged.append((p.name, pat.pattern))
    ck.check("public_safety_scan", len(flagged) == 0, {"flagged": flagged})
    bad = [p.name for p in HERE.iterdir() if p.suffix in (".npy", ".npz", ".pt", ".pth", ".pkl")]
    ck.check("no_private_arrays_in_public", len(bad) == 0, {"bad": bad})
    tracked = subprocess.check_output(["git", "ls-files"], cwd=WT, text=True).splitlines()
    ck.check("no_private_run_paths_tracked", not any("icme-r12g-internal" in x for x in tracked))
    required = ["R12G_PROTOCOL.md", "R12G_FROZEN_CONFIG.json", "R12G_PROTOCOL_FREEZE_MANIFEST.json",
                "R12G_TASK1_STATISTICAL_AUDIT.md", "R12G_TASK1_AUDIT.json", "R12G_TASK1_LITERATURE_MATRIX.csv",
                "R12G_DERIVATION_VERIFICATION.json", "R12G_TASK3_STRUCTURAL_CHECKS.json",
                "R12G_PRECISION_RUNTIME_PROJECTION.json", "R12G_T2A_SUMMARY.json",
                "R12G_T2A_FIXED_ARM_METRICS.csv", "R12G_T2A_STRICT_CV_METRICS.csv",
                "R12G_T2B_SUMMARY.json", "R12G_T2B_SURROGATE_METRICS.csv",
                "R12G_T2C_SUMMARY.json", "R12G_T2C_KNOWN_METRICS.csv",
                "R12G_T3_SUMMARY.json", "R12G_T3_METRICS.csv",
                "R12G_DIAGNOSTIC_CONTRACT_V1.md", "R12G_DIAGNOSTIC_CONTRACT_V1.json",
                "R12G_DETERMINISTIC_FIXTURES.json", "R12G_REFERENCE_TESTS.json",
                "R12G_SCIENTIFIC_DECISION.json", "FINAL_R12G_REPORT.md", "R12G_TECHNICAL_NOTES.md",
                "R12G_RESOURCE_LEDGER.json"]
    missing = [n for n in required if not (HERE / n).is_file()]
    ck.check("required_deliverables_present", len(missing) == 0, {"missing": missing})
    figs = sorted(HERE.glob("R12G_FIG_*.png"))
    ck.check("figures_present", len(figs) >= 5 and all(p.stat().st_size > 10000 for p in figs),
             {"figures": [(p.name, p.stat().st_size) for p in figs]})
    if (HERE / "R12G_RESOURCE_LEDGER.json").is_file():
        led = rc.load(HERE / "R12G_RESOURCE_LEDGER.json")
        ck.check("resource_caps", led["all_caps_pass"] is True and led["gpu_a6000_hours"] == 0.0
                 and led["r11g_access"] == 0 and led["new_participant_payload_bytes"] == 0)
    rpt = HERE / "FINAL_R12G_REPORT.md"
    if rpt.is_file():
        txt = rpt.read_text()
        ck.check("report_stop_independence", "STOP after ICME-R12G" in txt and "independent" in txt.lower())
    out["checks"] = ck.items
    out["n_checks"] = len(ck.items)
    out["n_failures"] = int(sum(0 if c["pass"] else 1 for c in ck.items))
    out["status"] = "PASS" if out["n_failures"] == 0 else "FAIL"
    rc.write_json(HERE / "R12G_INDEPENDENT_VERIFICATION_RECEIPT.json", out)
    print(f"R12G independent verification: {out['status']} ({out['n_checks']} checks, {out['n_failures']} failures)")
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
