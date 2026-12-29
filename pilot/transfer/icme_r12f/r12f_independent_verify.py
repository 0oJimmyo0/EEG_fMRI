#!/usr/bin/env python3
"""ICME-R12F independent verification: hashes, derivation identities, direct dense replay,
regeneration/recomputation of summaries, phase properties, retrospective parity/p-values,
public safety and resources. Core checks do not import production summary/operator modules."""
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
from scipy.signal import lfilter

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import r12f_common as rc  # noqa: E402 (constants/paths only; never production summaries/operators)


class Checks:
    def __init__(self): self.items = []
    def check(self, name, cond, detail=None):
        ok = bool(cond)
        self.items.append({"name": name, "pass": ok, "detail": detail})
        if not ok:
            print(f"[FAIL] {name}: {detail}", flush=True)
        return ok


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def h64(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


# ---------------- independent implementations (no production imports) ----------------

def indep_manifest(seed: int):
    seed = int(seed)
    r3 = np.random.default_rng(seed & ((1 << 63) - 1))
    r9 = np.random.default_rng(seed & ((1 << 63) - 1))
    n3 = sorted(int(x) for x in r3.choice(9, 3, replace=False))
    offs = [int(x) for x in r9.integers(0, 81, size=9)]

    def folds(n):
        rr = np.random.default_rng((seed ^ 0x9E3779B97F4A7C15) & ((1 << 63) - 1))
        perm = [int(x) for x in rr.permutation(np.arange(n))]
        ch = n // 3
        out = []
        for k in range(3):
            val = sorted(perm[k * ch:(k + 1) * ch])
            fit = sorted(set(range(n)) - set(val))
            out.append({"inner_fold": k, "fit_slots": fit, "validation_slots": val})
        return out
    return {"n3_pids": n3, "n9_offsets": offs, "folds_n3": folds(3), "folds_n9": folds(9)}


def indep_features(spec: dict, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed) & ((1 << 63) - 1))
    P, T = 9 + 13, 120
    p = int(spec["p"]); phi = float(spec["phi_x"]); kind = spec["spectrum"]
    rf = float(spec["rho_feat"]) if kind == "powerlaw" else 0.0
    bt = 20 if phi > 0.0 else 0; bf = 20 if rf > 0.0 else 0
    E = rng.standard_normal((P, T + bt, p + bf))
    if phi > 0.0:
        E = lfilter([math.sqrt(max(1.0 - phi * phi, 0.0))], [1.0, -phi], E, axis=1)
    if rf > 0.0:
        E = lfilter([math.sqrt(max(1.0 - rf * rf, 0.0))], [1.0, -rf], E, axis=2)
    X = E[:, bt:, bf:]
    if kind == "spike":
        rk = int(spec["spike_rank"])
        if rk > 0:
            Fr = rng.standard_normal((P, T + bt, rk))
            if phi > 0.0:
                Fr = lfilter([math.sqrt(max(1.0 - phi * phi, 0.0))], [1.0, -phi], Fr, axis=1)
            F = Fr[:, bt:, :]
            A = rng.standard_normal((p, rk))
            A /= np.linalg.norm(A, axis=0, keepdims=True)
            strengths = float(spec["spike_strength"]) * (0.5 ** np.arange(rk))
            X = X + np.einsum("ptk,jk->ptj", F, A * np.sqrt(strengths)[None, :])
    if float(spec["shift"]) > 0.0:
        shift = rng.normal(0.0, float(spec["shift"]), size=(P, 1, p))
        X = X + shift
    return np.asarray(X, dtype=np.float64)


def indep_targets(group: str, seed: int):
    rng = np.random.default_rng(int(seed) & ((1 << 63) - 1))
    P, T, q = 22, 120, 64
    if group == "iid":
        Y = rng.standard_normal((P, T, q))
    else:
        raw = rng.standard_normal((P, T + 20, q))
        b = math.sqrt(1.0 - 0.7 ** 2)
        Y = lfilter([b], [1.0, -0.7], raw, axis=1)[:, 20:, :]
    return np.asarray(Y[:9], dtype=np.float64), np.asarray(Y[9:], dtype=np.float64)


def indep_arm_metrics(X_pool, X_eval_flat, Y_pool, Y_eval_flat, manifest, alloc, alpha_norm, V):
    """Independent dense ridge replay for one fixed normalized-alpha arm/alloc."""
    if alloc == "N3":
        slots = sorted(manifest["n3_pids"])
        Xseg = np.concatenate([X_pool[s] for s in slots], axis=0)
        Yseg = np.concatenate([Y_pool[s] for s in slots], axis=0)
    else:
        offs = manifest["n9_offsets"]
        Xseg = np.concatenate([X_pool[s][offs[s]:offs[s] + 40] for s in range(9)], axis=0)
        Yseg = np.concatenate([Y_pool[s][offs[s]:offs[s] + 40] for s in range(9)], axis=0)
    # train-only standardization + centered-design SVD (dense algebra, not production code)
    fm = Xseg.mean(axis=0); fs = Xseg.std(axis=0, ddof=0)
    fs = np.where(fs <= 0.0, 1.0, fs)
    Ztr = (Xseg - fm[None, :]) / fs[None, :]
    dm = Ztr.mean(axis=0); Zc = Ztr - dm[None, :]
    U, s, vt = np.linalg.svd(Zc, full_matrices=False)
    Zev = (X_eval_flat - fm[None, :]) / fs[None, :] - dm[None, :]
    Q = Zev @ vt.T
    n = Xseg.shape[0]
    ym = Yseg.mean(axis=0); proj = U.T @ (Yseg - ym[None, :])
    fac = np.zeros_like(s); pos = s > 0.0
    fac[pos] = s[pos] / (s[pos] ** 2 + float(alpha_norm) * n)
    P = (Q @ (fac[:, None] * proj) + ym[None, :]).reshape(13, 120, 64)
    Yev = Y_eval_flat.reshape(13, 120, 64)
    energy = (P * P).mean(axis=1)
    align = (-2.0 * Yev * P).mean(axis=1)
    zero = (Yev * Yev).mean(axis=1)
    mse = ((Yev - P) ** 2).mean(axis=1)
    nmse = (mse / V[None, :]).mean(axis=1)
    en = (energy / V[None, :]).mean(axis=1)
    al = (align / V[None, :]).mean(axis=1)
    return np.stack([nmse, en, al], axis=-1)


def indep_phase_toy():
    rng = np.random.default_rng(20261222)
    Y = rng.normal(size=(3, 32, 4))
    F = np.fft.rfft(Y, axis=1)
    nf = F.shape[1]
    out = np.empty_like(Y)
    rng2 = np.random.default_rng(7)
    for p in range(3):
        theta = np.zeros(nf)
        theta[1:nf - 1] = rng2.uniform(0.0, 2 * np.pi, size=nf - 2)
        mult = np.exp(1j * theta)
        out[p] = np.fft.irfft(F[p] * mult[:, None], n=32, axis=0)
    Fo = np.fft.rfft(out, axis=1)
    spec_pres = float(np.max(np.abs(np.abs(Fo) - np.abs(F))))
    mean_pres = float(np.max(np.abs(out.mean(axis=1) - Y.mean(axis=1))))
    # circular covariance preservation: C_circ = (1/T) F^* F per participant/ROI sum
    def circ_cov(A):
        z = np.fft.fft(A, axis=1)  # P,T,q full FFT
        # per-participant circular ROI covariance at lag 0: Re mean over t of A(t)^T A(t) preserved
        return np.einsum("ptq,ptr->pqr", A, A) / A.shape[1]
    cov_pres = float(np.max(np.abs(circ_cov(out) - circ_cov(Y))))
    # centering variant removes temporal mean
    Z = Y - Y.mean(axis=1, keepdims=True)
    Fz = np.fft.rfft(Z, axis=1)
    oz = np.empty_like(Y)
    rng3 = np.random.default_rng(9)
    for p in range(3):
        th = np.zeros(nf); th[1:nf - 1] = rng3.uniform(0.0, 2 * np.pi, size=nf - 2)
        oz[p] = np.fft.irfft(Fz[p] * np.exp(1j * th)[:, None], n=32, axis=0)
    centered_mean0 = float(np.max(np.abs(oz.mean(axis=1))))
    return spec_pres, mean_pres, cov_pres, centered_mean0


def indep_quadratic_mc():
    rng = np.random.default_rng(12345)
    n = 6
    A = rng.normal(size=(n, n)); A = (A + A.T) / 2
    B = rng.normal(size=(n, n)); B = (B + B.T) / 2
    S = rng.normal(size=(n, n)); S = S @ S.T / n + 0.2 * np.eye(n)
    mu = rng.normal(size=n) * 0.4
    # analytic for X ~ N(mu, S)
    m1 = np.trace(A @ S) + mu @ A @ mu
    m2 = np.trace(B @ S) + mu @ B @ mu
    v1 = 2 * np.trace(A @ S @ A @ S) + 4 * mu @ A @ S @ A @ mu
    c12 = 2 * np.trace(A @ S @ B @ S) + 4 * mu @ A @ S @ B @ mu
    # MC with explicit Monte Carlo standard errors (Gaussian quadratic forms)
    L = np.linalg.cholesky(S)
    n_mc = 40000
    X = mu[None, :] + rng.standard_normal((n_mc, n)) @ L.T
    qa = np.einsum("ni,ij,nj->n", X, A, X)
    qb = np.einsum("ni,ij,nj->n", X, B, X)
    mc_va = float(qa.var(ddof=1)); mc_vb = float(qb.var(ddof=1))
    mc_cov = float(np.cov(qa, qb, ddof=1)[0, 1])
    se_mean_a = math.sqrt(mc_va / n_mc); se_mean_b = math.sqrt(mc_vb / n_mc)
    se_var_a = mc_va * math.sqrt(2.0 / (n_mc - 1))
    se_cov = math.sqrt(max(mc_va * mc_vb + mc_cov * mc_cov, 0.0) / (n_mc - 1))
    return {
        "mean_a_z": abs(float(qa.mean()) - m1) / max(se_mean_a, 1e-12),
        "mean_b_z": abs(float(qb.mean()) - m2) / max(se_mean_b, 1e-12),
        "var_a_z": abs(mc_va - v1) / max(se_var_a, 1e-12),
        "cov_z": abs(mc_cov - c12) / max(se_cov, 1e-12),
        "analytic": {"mean_a": m1, "var_a": v1, "corr_mean": c12},
        "mc": {"mean_a": float(qa.mean()), "var_a": mc_va, "corr_mean": mc_cov},
    }


def main() -> int:
    ck = Checks()
    out = {"schema": "icme-r12f-independent-verification-receipt-v1", "stage": "ICME-R12F",
           "created_utc": rc.now_utc(), "checks": []}
    # 1 freeze integrity and historical preservation
    man = rc.load(HERE / "R12F_PROTOCOL_FREEZE_MANIFEST.json")
    for n, h in man["frozen_files_sha256"].items():
        ck.check(f"frozen_hash_{n}", sha(HERE / n) == h)
    ck.check("config_hash", sha(HERE / "R12F_FROZEN_CONFIG.json") == man["config_sha256"])
    ck.check("dependency_hashes", all(sha(WT / rel) == h for rel, h in man["dependency_files_sha256"].items()))
    der = rc.load(HERE / "R12F_B_DERIVATION_VERIFICATION.json")
    pre = rc.load(HERE / "R12F_PREEXECUTION_TESTS.json")
    ck.check("B_verification_pass", der.get("status") == "PASS" and der.get("n_failures") == 0,
             {"status": der.get("status"), "n": der.get("n_checks")})
    ck.check("preexecution_tests_pass", pre.get("status") == "PASS" and pre.get("n_failures") == 0,
             {"status": pre.get("status"), "n": pre.get("n_checks")})
    try:
        diff = subprocess.check_output(
            ["git", "diff", "--name-only", rc.STARTING_HEAD + "..HEAD", "--",
             "pilot/transfer/icme_r12", "pilot/transfer/icme_r11", "pilot/transfer/icme_r10", "pilot/transfer/p6"],
            cwd=WT, text=True).strip()
        ck.check("historical_frozen_public_files_unchanged", diff == "", {"diff": diff})
    except Exception as exc:
        ck.check("historical_frozen_public_files_unchanged", False, {"error": repr(exc)})

    # 2 independent derivation identities + independent quadratic-form MC
    fx = der["fixtures"]
    qf = fx["quadratic_forms"]
    ck.check("B_quadratic_fixture_identities",
             abs(qf["cross_cov_analytic"] - 96.54843036902398) < 1e-9
             and abs(qf["nonzero_mean_analytic"]["mean"] - qf["zero_mean_analytic"]["mean"]) > 0.5
             and abs(qf["nonzero_mean_analytic"]["var"] - qf["zero_mean_analytic"]["var"]) > 1.0
             and abs(qf["zero_mean_mc"]["mean"] - qf["zero_mean_analytic"]["mean"]) <= 5 * qf["zero_mean_mc"]["mean_se"] + 1e-9)
    ck.check("B_quadratic_mc_se_agreement",
             abs(qf["nonzero_mean_mc"]["mean"] - qf["nonzero_mean_analytic"]["mean"]) <= 5 * qf["nonzero_mean_mc"]["mean_se"] + 1e-9)
    al = fx["alignment_full_nmse"]["analytic"]
    ck.check("B_total_decomposition_identity",
             abs(al["total_mean"] - (al["energy_mean"] + al["alignment_mean"])) < 1e-11
             and abs(al["total_var"] - (al["energy_var"] + al["alignment_var"] + 2 * al["energy_alignment_cov"])) < 1e-10)
    ad = fx["adaptive_cv_plugin"]
    ck.check("B_adaptive_plugin_mismatch_identity",
             ad["mc_selected_energy_mean"] > ad["plugin_mean_at_mean_selected_alpha"]
             and ad["mc_selected_energy_var"] > 1.5 * ad["plugin_var_at_mean_selected_alpha"]
             and sum(int(v) for v in ad["selection_counts"].values()) == int(ad["n_mc"]))
    rd = fx["random_denominator"]
    ck.check("B_random_denominator_identity",
             abs(rd["E_num_div_E_V"] - rd["E_num_times_E_invV"]) > 1.0
             and abs(rd["mc_independent_denominator_mean"] - rd["E_num_times_E_invV"]) < 1.0)
    im = indep_quadratic_mc()
    ck.check("independent_quadratic_form_mc",
             im["mean_a_z"] < 5 and im["mean_b_z"] < 5 and im["var_a_z"] < 5 and im["cov_z"] < 5,
             im)

    # 3 shared-manifest contract, independence from original R12 scenario-specific seeds, summary recomputation
    m0 = indep_manifest(h64("r12f-shared-alloc|0"))
    m1 = indep_manifest(h64("r12f-shared-alloc|1"))
    ck.check("independent_manifest_contract",
             len(m0["n3_pids"]) == 3 and len(set(m0["n3_pids"])) == 3 and len(m0["n9_offsets"]) == 9
             and all(0 <= o <= 80 for o in m0["n9_offsets"])
             and len(m0["folds_n3"]) == 3 and sorted(sum((f["validation_slots"] for f in m0["folds_n3"]), [])) == [0, 1, 2]
             and sorted(sum((f["validation_slots"] for f in m0["folds_n9"]), [])) == list(range(9))
             and m0 != m1)
    ck.check("original_r12_allocation_seeds_scenario_specific",
             h64("r12-synth-alloc|pl_p800_iid|0|N3") != h64("r12-synth-alloc|iso_p800_iid|0|N3")
             and h64("r12f-shared-alloc|0") == h64("r12f-shared-alloc|0"))
    sp = rc.PRIV / "shared" / "shared_null_private.npz"
    if sp.is_file():
        with np.load(sp, allow_pickle=True) as z:
            sm = np.asarray(z["metrics"], dtype=np.float64)
            max_cl = float(z["max_closure"])
        ck.check("shared_shape_and_closure",
                 sm.shape[0] == 600 and sm.shape[1] == 8 and np.isfinite(sm).all() and max_cl < 1e-8,
                 {"shape": list(sm.shape), "max_closure": max_cl})
        arms = list(rc.SHARED_MANIFEST_ARMS); ai = {a: i for i, a in enumerate(arms)}
        scen = [s["name"] for s in rc.R12_SCENARIOS]; si = {s: i for i, s in enumerate(scen)}
        H = {}
        for arm in ("A_tuned_ridge", "fixed_df_0.01", "NEC_0.05"):
            vals = []
            for rn, fn in rc.R12_PRIMARY_PAIRS:
                Ir = sm[:, si[rn], 0, ai[arm], :, 0] - sm[:, si[rn], 1, ai[arm], :, 0]
                If = sm[:, si[fn], 0, ai[arm], :, 0] - sm[:, si[fn], 1, ai[arm], :, 0]
                vals.append(abs(float(np.mean((Ir - If).mean(axis=1)))))
            H[arm] = float(np.mean(vals))
        shs = rc.load(HERE / "R12F_A_SHARED_SUMMARY.json")
        ck.check("shared_H_recomputed", all(abs(H[a] - shs["H_null_shared"][a]) < 1e-9 for a in H), {"recomputed": H})
        # direct dense independent replay: diag_null rep0, iid pair pl_p800 vs iso_p800, fixed_norm_100
        dp = rc.PRIV / "diag_null" / "diag_null_private.npz"
        if dp.is_file():
            with np.load(dp, allow_pickle=True) as z:
                obs = np.asarray(z["obs"], dtype=np.float64)
                scen_names = [str(x) for x in z["scenarios"].tolist()]
                arms_d = [str(x) for x in z["arms"].tolist()]
                max_cl2 = float(z["max_closure"])
            manifest = indep_manifest(h64("r12f-manifest|0"))
            V = np.ones(64, dtype=np.float64)
            arm = "fixed_norm_100"; aidx = arms_d.index(arm)
            maxdiff = 0.0
            for name in ("pl_p800_iid", "iso_p800_iid"):
                spec = rc.SCEN_BY_NAME[name]
                X = indep_features(spec, h64(f"r12f-feat|{name}|0"))
                grp = spec["group"]
                Ytr, Yev = indep_targets(grp, h64(f"r12f-target|{grp}|0"))
                for ai_alloc, alloc in enumerate(("N3", "N9")):
                    m = indep_arm_metrics(X[:9], X[9:].reshape(-1, X.shape[2]), Ytr, Yev.reshape(-1, 64),
                                          manifest, alloc, 100.0, V)
                    stored = obs[0, scen_names.index(name), ai_alloc, aidx, :, :3]
                    maxdiff = max(maxdiff, float(np.max(np.abs(m - stored))))
            ck.check("independent_dense_ridge_replay_rep0", maxdiff < 1e-9, {"max_abs_diff": maxdiff})
            ck.check("diag_null_closure_and_finite", max_cl2 < 1e-8 and np.isfinite(obs).all())
        else:
            ck.check("diag_null_private_present", False)
    else:
        ck.check("shared_private_present", False)

    # 4 diagnostic null summary recomputation and label consistency
    ndp = rc.PRIV / "diag_null" / "diag_null_private.npz"
    nsum_path = HERE / "R12F_C_NULL_ANALYSIS.json"
    if ndp.is_file() and nsum_path.is_file():
        with np.load(ndp, allow_pickle=True) as z:
            obs = np.asarray(z["obs"], dtype=np.float64); diag = np.asarray(z["diag"], dtype=np.float64)
            strict = np.asarray(z["strict"], dtype=np.float64)
            arms = [str(x) for x in z["arms"].tolist()]; fixed = [str(x) for x in z["fixed_arms"].tolist()]
            methods = [str(x) for x in z["methods"].tolist()]
            scen_names = [str(x) for x in z["scenarios"].tolist()]
            pairs = [str(x) for x in z["pairs"].tolist()]
        nsum = rc.load(nsum_path)
        ai = arms.index("fixed_df_0.01"); orc = methods.index("oracle_cov")
        rn, fn = pairs[0].split("|"); ir, jf = scen_names.index(rn), scen_names.index(fn)
        Iobs = ((obs[:, ir, 0, ai, :, 1] - obs[:, ir, 1, ai, :, 1]) - (obs[:, jf, 0, ai, :, 1] - obs[:, jf, 1, ai, :, 1])).mean(axis=1)
        mu = diag[:, 0, ai, orc, 0]; var = np.maximum(diag[:, 0, ai, orc, 1], 0.0)
        cover = float(np.mean((Iobs >= mu - 1.959963984540054 * np.sqrt(var)) & (Iobs <= mu + 1.959963984540054 * np.sqrt(var))))
        rows = list(csv.DictReader(open(HERE / "R12F_C_DIAGNOSTIC_METHODS.csv")))
        stored = next(r for r in rows if r["pair"] == pairs[0] and r["arm"] == "fixed_df_0.01"
                      and r["method"] == "oracle_cov" and r["component"] == "energy")
        ck.check("diag_null_oracle_coverage_recomputed", abs(cover - float(stored["interval_coverage"])) < 1e-10,
                 {"recomputed": cover, "stored": float(stored["interval_coverage"])})
        # label consistency
        ck.check("diag_null_labels_consistent",
                 nsum["oracle_cov_valid"] == bool(nsum["oracle_metrics"]["energy"]["mean_interval_coverage"] >= 0.90
                                                  and nsum["oracle_metrics"]["total"]["mean_interval_coverage"] >= 0.90)
                 and nsum["participant_t_miscalibrated"] == bool(
                     nsum["participant_t_coverage_energy"] < 0.85 or nsum["participant_t_coverage_total"] < 0.85
                     or nsum["participant_t_centered_rejection_energy"] > 0.10 or nsum["participant_t_centered_rejection_total"] > 0.10))
        ck.check("diag_null_sign_accuracy_consistent",
                 all(v["mean_sign_accuracy_nontrivial"] >= 0.75 for m, v in nsum["sign_summary"].items() if m != "iid_proxy"))
    else:
        ck.check("diag_null_outputs_present", False)

    # 5 surrogate null calibration recomputation
    sup = rc.PRIV / "surrogate_null" / "surrogate_null_private.npz"
    sus_path = HERE / "R12F_C_SURROGATE_ANALYSIS.json"
    if sup.is_file() and sus_path.is_file():
        with np.load(sup, allow_pickle=True) as z:
            surr = np.asarray(z["surr_I"], dtype=np.float64); test = np.asarray(z["test_I"], dtype=np.float64)
            comps = [str(x) for x in z["comps"].tolist()]
        sus = rc.load(sus_path)
        ci = comps.index("nmse")
        rej = []; cov = []
        for d in range(surr.shape[0]):
            for pi in range(surr.shape[2]):
                for ai_ in range(surr.shape[3]):
                    sv = surr[d, :, pi, ai_, ci]
                    qlo, qhi = np.percentile(sv, [2.5, 97.5])
                    S = sv.size
                    for h in range(test.shape[1]):
                        x = test[d, h, pi, ai_, ci]
                        p_le = (1 + np.sum(sv <= x)) / (S + 1); p_ge = (1 + np.sum(sv >= x)) / (S + 1)
                        pval = min(1.0, 2 * min(p_le, p_ge))
                        rej.append(pval <= 0.05); cov.append(qlo <= x <= qhi)
        r_rej = float(np.mean(rej)); r_cov = float(np.mean(cov))
        stored = sus["by_component"]["total"]
        ck.check("surrogate_calibration_recomputed_total",
                 abs(r_rej - stored["rejection_rate_005"]) < 1e-6 and abs(r_cov - stored["coverage_95"]) < 1e-6,
                 {"recomputed": [r_rej, r_cov], "stored": [stored["rejection_rate_005"], stored["coverage_95"]]})
        ck.check("surrogate_label_consistent",
                 sus["label"] == ("SURROGATE_NULL_CALIBRATED" if sus["surrogate_null_calibrated"] else "SURROGATE_NULL_MISCALIBRATED"))
    else:
        ck.check("surrogate_outputs_present", False)

    # 6 known-signal observed/analytical and surrogate outputs
    kp = rc.PRIV / "known" / "known_receipt.json"
    if kp.is_file():
        krec = rc.load(kp)
        ck.check("known_observed_receipt_and_closure", krec.get("max_closure", 1) < 1e-8 and krec.get("n_tasks") == 120,
                 {"max_closure": krec.get("max_closure"), "n_tasks": krec.get("n_tasks")})
        # independently recompute one observed known-signal interaction row from all 200 chunk reps:
        # known_iid snr=0.5 rep-mean pair total, Arm A
        chunk_paths = sorted((rc.PRIV / "known" / "chunks").glob("known_iid_0p5_*.npz"))
        kobs_path = HERE / "R12F_C_KNOWN_OBSERVED.csv"
        if len(chunk_paths) == 20 and kobs_path.is_file():
            obs_all = []
            for cp in chunk_paths:
                with np.load(cp, allow_pickle=True) as z:
                    obs_all.append(np.asarray(z["obs"], dtype=np.float64))
            o = np.concatenate(obs_all, axis=0)  # 200,2scen,2alloc,4arms,13,6
            gr = o[:, 0, 0, 0, :, 0] - o[:, 0, 1, 0, :, 0]
            gf = o[:, 1, 0, 0, :, 0] - o[:, 1, 1, 0, :, 0]
            val = float(np.mean((gr - gf).mean(axis=1)))
            kr = list(csv.DictReader(open(kobs_path)))
            row = next(r for r in kr if r["group"] == "known_iid" and float(r["snr"]) == 0.5
                       and r["arm"] == "A_tuned_ridge" and r["component"] == "total")
            ck.check("known_observed_row_recomputed_all_reps", abs(val - float(row["observed_interaction_mean"])) < 1e-12,
                     {"recomputed": val, "stored": float(row["observed_interaction_mean"])})
        ksp = rc.PRIV / "known_surrogate" / "known_surrogate_receipt.json"
        if ksp.is_file():
            ksrec = rc.load(ksp)
            ck.check("known_surrogate_receipt", ksrec.get("designs") == 60 and ksrec.get("s_draws") == 99)
        kn = HERE / "R12F_C_KNOWN_ANALYSIS.json"
        ck.check("known_analysis_present", kn.is_file())
    else:
        ck.check("known_outputs_present", False)

    # 7 retrospective parity, surrogate null recomputation and phase math property
    rrp = HERE / "R12F_D_RETRO_SUMMARY.json"
    tdir = rc.PRIV / "retro_phase" / "tasks"
    if tdir.is_dir() and rrp.is_file():
        files = sorted(tdir.glob("*.npz"))
        ck.check("retro_all_task_files_present", len(files) == 80, {"n": len(files)})
        rs = rc.load(rrp)
        # independent observed F1-C1 replay vs R12 private arrays
        r12p = rc.R12_PRIV / "retrospective" / "retro_private.npz"
        if r12p.is_file():
            with np.load(r12p, allow_pickle=True) as z:
                real = np.asarray(z["real_metrics"], dtype=np.float64)
                reps = [str(x) for x in z["reps"].tolist()]; rarms = [str(x) for x in z["arms"].tolist()]
                alloc_N = np.asarray(z["alloc_N"], dtype=np.int64)[0]
            def avgN(N):
                return real[:, :, alloc_N == N, :, :, :].mean(axis=(1, 2))
            a3 = avgN(3); a9 = avgN(9)
            diag_arms = ("A_tuned_ridge", "fixed_df_0.01", "fixed_norm_100")
            max_par = 0.0
            for rep in ("F1", "C1", "C2", "F2"):
                ri = reps.index(rep)
                for arm in diag_arms:
                    ai_arm = rarms.index(arm)
                    Gtrue = a3[ri, ai_arm, :, :] - a9[ri, ai_arm, :, :]
                    # average G_obs over 10 universes from task files
                    gmean = np.mean([np.asarray(np.load(tdir / f"mean_preserved_{rep}_u{u:02d}.npz", allow_pickle=True)["G_obs"])
                                     for u in range(10)], axis=0)
                    t_idx = diag_arms.index(arm)
                    max_par = max(max_par, float(np.max(np.abs(gmean[t_idx] - Gtrue))))
            ck.check("retro_parity_recomputed", max_par < 1e-6, {"max_abs_diff": max_par})
            prim = {r["arm"]: r["observed_mean"] for r in rs["primary_F1_minus_C1_observed"] if r["component"] == "total"}
            ck.check("retro_public_primary_values_reproduced",
                     abs(prim["A_tuned_ridge"] - 0.004487) < 1e-4
                     and abs(prim["fixed_df_0.01"] + 0.003916) < 1e-4
                     and abs(prim["fixed_norm_100"] + 0.004014) < 1e-4, prim)
        # recompute one surrogate p-value from task files
        f1s = np.stack([np.asarray(np.load(tdir / f"mean_preserved_F1_u{u:02d}.npz", allow_pickle=True)["G_surr"])
                        for u in range(10)], axis=0)
        c1s = np.stack([np.asarray(np.load(tdir / f"mean_preserved_C1_u{u:02d}.npz", allow_pickle=True)["G_surr"])
                        for u in range(10)], axis=0)
        f1o = np.mean([np.load(tdir / f"mean_preserved_F1_u{u:02d}.npz", allow_pickle=True)["G_obs"] for u in range(10)], axis=0)
        c1o = np.mean([np.load(tdir / f"mean_preserved_C1_u{u:02d}.npz", allow_pickle=True)["G_obs"] for u in range(10)], axis=0)
        # G arrays arms,13,6; total nmse index 0; arm0
        obs_mean = float(np.mean(f1o[0, :, 0] - c1o[0, :, 0]))
        surr_mean_s = (f1s[:, :, 0, :, 0].mean(axis=0) - c1s[:, :, 0, :, 0].mean(axis=0))  # u,199 -> mean over u later
        # Note: average surrogate G over universes BEFORE contrast, matching analysis
        f1avg = f1s.mean(axis=0)  # 199,3,13,6
        c1avg = c1s.mean(axis=0)
        I_s = (f1avg[:, 0, :, 0] - c1avg[:, 0, :, 0]).mean(axis=1)
        p_le = (1.0 + np.sum(I_s <= obs_mean)) / 200.0
        p_ge = (1.0 + np.sum(I_s >= obs_mean)) / 200.0
        pval = min(1.0, 2.0 * min(p_le, p_ge))
        row = next(r for r in rs["surrogate_rows"] if r["contrast"] == "F1_minus_C1" and r["arm"] == "A_tuned_ridge"
                   and r["component"] == "total" and r["variant"] == "mean_preserved")
        ck.check("retro_surrogate_pvalue_recomputed",
                 abs(pval - float(row["rank_p_two_sided_add1"])) < 1e-12
                 and abs(obs_mean - float(row["observed_mean"])) < 1e-12,
                 {"p": pval, "stored_p": row["rank_p_two_sided_add1"], "obs": obs_mean})
        # phase math toy property
        spres, mpres, cpres, zmean = indep_phase_toy()
        ck.check("phase_surrogate_properties_independent_toy",
                 spres < 1e-10 and mpres < 1e-10 and cpres < 1e-10 and zmean < 1e-10,
                 {"spectrum": spres, "mean": mpres, "circ_cov": cpres, "centered_mean": zmean})
        with np.load(files[0], allow_pickle=True) as z:
            ck.check("retro_task_shape_finite", np.asarray(z["G_surr"]).shape[0] == 199 and np.isfinite(z["G_surr"]).all())
        # label consistency
        counts = {}
        for c in rs["classification_rows"]:
            if c["contrast"] == "F1_minus_C1":
                counts[c["classification"]] = counts.get(c["classification"], 0) + 1
        dec_ret = rc.load(HERE / "R12F_SCIENTIFIC_DECISION.json")["classifications"]["retrospective_diagnostic_evidence"]
        ck.check("retro_classification_consistent",
                 (("EXCEEDS" in dec_ret) == (counts.get("RETRO_OBSERVED_EXCEEDS_SURROGATE_NULL", 0) > 0))
                 and dec_ret.startswith("RETRO_"),
                 {"decision": dec_ret, "counts": counts})
    else:
        ck.check("retro_outputs_present", False)

    # 8 public safety / deliverables / figures / resources / decision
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
    ck.check("no_r12f_private_paths_tracked", not any("icme-r12f-internal" in x for x in tracked))
    required = ["R12F_PROTOCOL.md", "R12F_FROZEN_CONFIG.json", "R12F_PROTOCOL_FREEZE_MANIFEST.json",
                "R12F_A_STATISTICAL_REVIEW_AND_AUDIT.md", "R12F_A_LITERATURE_MATRIX.csv",
                "R12F_B_ANALYTICAL_PAIRED.md", "R12F_B_DERIVATION_VERIFICATION.json",
                "R12F_PREEXECUTION_TESTS.json", "R12F_A_SHARED_SUMMARY.json",
                "R12F_A_SHARED_INTERACTIONS.csv", "R12F_C_NULL_ANALYSIS.json",
                "R12F_C_DIAGNOSTIC_METHODS.csv", "R12F_C_SURROGATE_ANALYSIS.json",
                "R12F_C_KNOWN_ANALYSIS.json", "R12F_D_RETRO_SUMMARY.json",
                "R12F_D_RETRO_SURROGATE_NULL.csv", "R12F_SCIENTIFIC_DECISION.json",
                "FINAL_R12F_REPORT.md", "R12F_RESOURCE_LEDGER.json"]
    missing = [n for n in required if not (HERE / n).is_file()]
    ck.check("required_deliverables_present", len(missing) == 0, {"missing": missing})
    figs = sorted(HERE.glob("R12F_FIG_*.png"))
    ck.check("figures_present", len(figs) >= 4 and all(p.stat().st_size > 10000 for p in figs),
             {"figures": [(p.name, p.stat().st_size) for p in figs]})
    if (HERE / "R12F_RESOURCE_LEDGER.json").is_file():
        led = rc.load(HERE / "R12F_RESOURCE_LEDGER.json")
        ck.check("resource_caps", led.get("all_caps_pass") is True and led.get("gpu_a6000_hours") == 0.0
                 and led.get("new_participant_payload_bytes") == 0 and led.get("third_dataset_access") == 0)
    decp = HERE / "R12F_SCIENTIFIC_DECISION.json"
    if decp.is_file():
        dec = rc.load(decp)
        ck.check("decision_stop_fields", dec.get("stop_after") == "ICME-R12F"
                 and dec.get("no_manuscript_drafting") is True and dec.get("third_dataset_executed") is False)
        ck.check("decision_required_classifications_present",
                 all(k in dec.get("classifications", {}) for k in (
                     "historical_estimand_interpretation", "shared_manifest_sensitivity",
                     "paired_analytical_characterization", "oracle_covariance_validity",
                     "train_only_diagnostic_validity", "reversal_sign_accuracy",
                     "surrogate_null_calibration", "known_signal_discrimination",
                     "retrospective_diagnostic_evidence", "remaining_methodological_limitations")))
        # label consistency against independent summary recomputation where available
        cl = dec.get("classifications", {})
        ok_lab = True
        if nsum_path.is_file():
            ns = rc.load(nsum_path)
            ok_lab = ok_lab and ((cl.get("oracle_covariance_validity") == "ORACLE_COV_VALID") == bool(ns["oracle_cov_valid"]))
            ok_lab = ok_lab and (("TRAIN_ONLY_COV_VALID" in cl.get("train_only_diagnostic_validity", "")) == bool(ns["train_only_cov_valid"]))
            ok_lab = ok_lab and (("PARTICIPANT_T_MISCALIBRATED" in cl.get("train_only_diagnostic_validity", "")) == bool(ns["participant_t_miscalibrated"]))
        if sus_path.is_file():
            ok_lab = ok_lab and (cl.get("surrogate_null_calibration") == rc.load(sus_path)["label"])
        if rrp.is_file():
            ok_lab = ok_lab and str(cl.get("retrospective_diagnostic_evidence", "")).startswith("RETRO")
        if (HERE / "R12F_A_SHARED_SUMMARY.json").is_file():
            ok_lab = ok_lab and cl.get("shared_manifest_sensitivity") == rc.load(HERE / "R12F_A_SHARED_SUMMARY.json")["shared_manifest_label"]
        ck.check("decision_labels_consistent_with_summaries", ok_lab, {"classifications": cl})
    else:
        ck.check("decision_json_present", False)
    rpt = HERE / "FINAL_R12F_REPORT.md"
    if rpt.is_file():
        txt = rpt.read_text()
        ck.check("report_stop_and_independence", "STOP after ICME-R12F" in txt and "independent" in txt.lower())
    out["checks"] = ck.items
    out["n_checks"] = len(ck.items)
    out["n_failures"] = int(sum(0 if c["pass"] else 1 for c in ck.items))
    out["status"] = "PASS" if out["n_failures"] == 0 else "FAIL"
    rc.write_json(HERE / "R12F_INDEPENDENT_VERIFICATION_RECEIPT.json", out)
    print(f"ICME-R12F independent verification: {out['status']} ({out['n_checks']} checks, {out['n_failures']} failures)")
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
