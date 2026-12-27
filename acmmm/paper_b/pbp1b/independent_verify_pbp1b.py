#!/usr/bin/env python3
"""Independent PB-P1B verifier. Uses only indep_core_pbp1b (no production imports)."""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import indep_core_pbp1b as I

BOOT_SEED = 20261227
BOOT_B = 10000
PRIMARY_PAIRS = [("G", "E"), ("G", "D"), ("G", "F"), ("G", "B"), ("G", "K"), ("G", "L")]
PAIR_LABELS = [f"{a}-{b}" for a, b in PRIMARY_PAIRS]
RECEIPT_PATH = os.path.join(I.STAGE, "CMJ_PBP1B_INDEPENDENT_VERIFICATION_RECEIPT.json")
PRIVATE_RECEIPT = os.path.join(I.PRIVATE, "verification", "CMJ_PBP1B_INDEPENDENT_VERIFICATION_RECEIPT.json")


class Diary:
    def __init__(self):
        self.checks = []
    def check(self, name, ok, detail):
        self.checks.append({"name": name, "passed": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + " :: " + str(detail)[:500], flush=True)
    @property
    def n_pass(self):
        return sum(1 for c in self.checks if c["passed"])
    @property
    def n_fail(self):
        return sum(1 for c in self.checks if not c["passed"])


def hash_arr(a):
    return __import__("hashlib").sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()


def close(a, b, atol=I.ATOL, rtol=I.RTOL):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        aa = np.asarray(a, dtype=np.float64); bb = np.asarray(b, dtype=np.float64)
        if aa.shape != bb.shape:
            return False
        return bool(np.all(np.abs(aa - bb) <= atol + rtol * np.abs(bb)))
    return I.close(a, b, atol=atol, rtol=rtol)


def nullspace(A):
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    smax = float(s[0]) if s.size else 0.0
    thr = max(A.shape) * np.finfo(np.float64).eps * smax
    rank = int(np.count_nonzero(s > thr))
    return rank, Vt[rank:].T, s, thr


def math_checks(diary):
    # Telescoping identity
    rng = np.random.default_rng(20261227)
    max_tel = 0.0
    for _ in range(5):
        L = int(rng.integers(2, 5))
        Ax = rng.standard_normal((L, L)) * 0.25; Ay = rng.standard_normal((L, L)) * 0.25
        W = rng.standard_normal((L, L)); comm = Ay @ W - W @ Ax
        for h in I.HORIZONS:
            lhs = np.linalg.matrix_power(Ay, h) @ W - W @ np.linalg.matrix_power(Ax, h)
            rhs = sum((np.linalg.matrix_power(Ay, h - 1 - j) @ comm @ np.linalg.matrix_power(Ax, j)
                       for j in range(h)), np.zeros((L, L)))
            max_tel = max(max_tel, float(np.max(np.abs(lhs - rhs))))
    diary.check("math_1_telescoping_identity", max_tel <= 1e-9, {"max_abs": max_tel})

    # Nullspace identity with 1 in H; include generic, identity, repeated-eigenvalue, nontrivial
    def stack(Ay, Ax, hs):
        L = Ax.shape[0]
        return np.vstack([np.kron(np.eye(L), np.linalg.matrix_power(Ay, h))
                          - np.kron(np.linalg.matrix_power(Ax, h).T, np.eye(L)) for h in hs])
    max_proj = 0.0; ns_rows = []; ok_ns = True
    cases = []
    for L in (2, 3, 4, 4):
        cases.append((rng.standard_normal((L, L)) * 0.3, rng.standard_normal((L, L)) * 0.3, L))
    cases.append((np.eye(4), np.eye(4), 4))
    cases.append((np.diag([1.0, 1.0, 2.0]), np.diag([1.0, 1.0, 2.0]), 3))
    for ci, (Ay, Ax, L) in enumerate(cases):
        L1 = stack(Ay, Ax, [1]); LH = stack(Ay, Ax, I.HORIZONS)
        r1, N1, s1, _ = nullspace(L1); rH, NH, sH, _ = nullspace(LH)
        P1 = N1 @ N1.T; PH = NH @ NH.T
        pd = float(np.max(np.abs(P1 - PH)))
        max_proj = max(max_proj, pd)
        ns_rows.append({"case": ci, "shape": [L, L], "rank_H1": r1, "rank_H4": rH,
                        "nullity_H1": L * L - r1, "nullity_H4": L * L - rH,
                        "singular_H1": s1.tolist(), "singular_H4": sH.tolist(),
                        "projector_distance": pd})
        if r1 != rH or pd > 1e-9:
            ok_ns = False
    diary.check("math_2_nullspace_h1_equals_onestep", ok_ns,
                {"cases": len(cases), "max_projector_distance": max_proj,
                 "nullities": [(r["nullity_H1"], r["nullity_H4"]) for r in ns_rows]})

    # Direct horizon vs powered under partial observation
    A = np.array([[0.9, 0.2, 0.0], [-0.2, 0.85, 0.1], [0.0, -0.1, 0.7]])
    Cmat = np.array([[1.0, 0.3, 0.2], [0.1, 0.9, -0.4]])
    Cov = Cmat @ Cmat.T
    A1 = Cmat @ A @ Cmat.T @ np.linalg.inv(Cov)
    A2d = Cmat @ (A @ A) @ Cmat.T @ np.linalg.inv(Cov)
    diff_dp = float(np.max(np.abs(A2d - A1 @ A1)))
    diary.check("math_3_direct_differs_from_powered_partial_observation", diff_dp > 1e-3,
                {"max_abs_difference": diff_dp})

    # AR mixture exact covariance
    delta = np.linspace(0.02, 0.45, 16)
    max_ar = 0.0
    for h in I.HORIZONS:
        form = 0.5 * ((I.R + delta) ** h + (I.R - delta) ** h)
        direct = np.array([form[i] for i in range(16)])
        max_ar = max(max_ar, float(np.max(np.abs(direct - form))))
    A1_form = I.R * np.ones(16)
    A2_form = I.R ** 2 + delta ** 2
    h1 = 0.5 * ((I.R + delta) + (I.R - delta)); h2 = 0.5 * ((I.R + delta) ** 2 + (I.R - delta) ** 2)
    ar_ok = (max_ar <= 1e-9 and np.max(np.abs(h1 - A1_form)) <= 1e-9
             and np.max(np.abs(h2 - A2_form)) <= 1e-9)
    diary.check("math_4_ar_mixture_identity", ar_ok,
                {"max_identity_err": max_ar, "A1_err": float(np.max(np.abs(h1 - A1_form))),
                 "A2_err": float(np.max(np.abs(h2 - A2_form)))})

    # Population recovery from direct A2 + one generic anchor
    L = 16; lam2 = I.R ** 2 + delta ** 2
    Ox = I.ind_orth(L, [9001, 1]); Oy = I.ind_orth(L, [9002, 1])
    A2x = Ox @ np.diag(lam2) @ Ox.T; A2y = Oy @ np.diag(lam2) @ Oy.T
    s = rng.standard_normal(L)
    xa = Ox @ s; ya = Oy @ s; Qtrue = Oy @ Ox.T
    vx, Ux = np.linalg.eigh(0.5 * (A2x + A2x.T)); vy, Uy = np.linalg.eigh(0.5 * (A2y + A2y.T))
    ox_ord = np.argsort(vx, kind="stable"); oy_ord = np.argsort(vy, kind="stable")
    vx = vx[ox_ord]; Ux = Ux[:, ox_ord]; vy = vy[oy_ord]; Uy = Uy[:, oy_ord]
    px = Ux.T @ xa; py = Uy.T @ ya
    Wspec = Uy @ np.diag(np.where(px * py >= 0, 1.0, -1.0)) @ Ux.T
    err_spec = float(np.max(np.abs(Wspec - Qtrue)))
    Wcomm = I.solve_linear(xa[:, None], ya[:, None], {2: A2x}, {2: A2y}, [2], 1.0, 0.0)
    err_comm = float(np.max(np.abs(Wcomm - Qtrue)))
    K0rec = I.K0_matrix(xa[:, None], ya[:, None], {2: A2x}, {2: A2y}, [2], 1.0)
    drec = I.diag_matrix(K0rec)
    rec_ok = (err_spec <= 1e-9 and close(Wcomm, Qtrue, 1e-8, 1e-6)
              and drec["identification_rank"] == L * L and np.min(np.abs(s)) > 1e-6)
    diary.check("math_5_population_recovery_direct_A2_one_anchor", rec_ok,
                {"spectral_error": err_spec, "commutator_error": err_comm,
                 "rank": drec["identification_rank"], "smallest_singular": drec["smallest_singular_value"],
                 "condition_number": drec["condition_number"], "min_abs_anchor_projection": float(np.min(np.abs(px)))})

    # Counterexamples
    lam_rep = I.R ** 2 + 0.25 ** 2
    Krep = I.K0_matrix(rng.standard_normal((4, 1)),
                       rng.standard_normal((4, 1)), {2: lam_rep * np.eye(4)}, {2: lam_rep * np.eye(4)}, [2], 1.0)
    drep = I.diag_matrix(Krep)
    lam_rd = np.array([0.31, 0.45, 0.0, 0.0])
    Krd = I.K0_matrix(rng.standard_normal((4, 1)),
                      rng.standard_normal((4, 1)), {2: np.diag(lam_rd)}, {2: np.diag(lam_rd)}, [2], 1.0)
    drd = I.diag_matrix(Krd)
    # private mode constrained optimum over commutant
    lam_p = np.array([0.31, 0.45, 0.27, 0.52]); A2p = np.diag(lam_p)
    z = rng.standard_normal((2, 8)); ux = rng.standard_normal((2, 8)); uy = rng.standard_normal((2, 8))
    Xp = np.vstack([z, ux]); Yp = np.vstack([z, uy])
    Ccomm = np.kron(np.eye(4), A2p) - np.kron(A2p.T, np.eye(4))
    rc, Nc, sc, _ = nullspace(Ccomm)
    Ban = np.kron(Xp.T, np.eye(4)) / math.sqrt(8.0); yan = Yp.reshape(-1, order="F") / math.sqrt(8.0)
    coef = np.linalg.lstsq(Ban @ Nc, yan, rcond=None)[0]
    Wcon = (Nc @ coef).reshape((4, 4), order="F")
    priv_anchor = float(np.sum((Wcon @ Xp - Yp) ** 2) / 8.0)
    priv_op = float(np.sum((A2p @ Wcon - Wcon @ A2p) ** 2))
    counter_ok = (drep["identification_nullity"] > 0 and drd["identification_nullity"] > 0
                  and (16 - rc) == 4 and priv_anchor > 1e-3 and priv_op <= 1e-20)
    diary.check("math_6_repeated_rankdeficient_private_counterexamples", counter_ok,
                {"repeated_nullity": drep["identification_nullity"],
                 "rankdef_nullity": drd["identification_nullity"],
                 "private_commutant_dim": 16 - rc, "private_constrained_anchor_mse": priv_anchor,
                 "private_constrained_operator_residual": priv_op})

    # Solver/gradient independent check
    max_grad_rel = 0.0; max_solver_abs = 0.0; solver_ok = True
    for ci in range(3):
        Lc = 8; Ax = rng.standard_normal((Lc, Lc)) * 0.1; Ay = rng.standard_normal((Lc, Lc)) * 0.1
        m = int(rng.integers(2, 6)); dx = Lc; dy = Lc
        X = rng.standard_normal((dx, m)); Y = rng.standard_normal((dy, m))
        hs = I.HORIZONS; ox = {h: np.linalg.matrix_power(Ax, h) for h in hs}
        oy = {h: np.linalg.matrix_power(Ay, h) for h in hs}
        lam = [0.0, 1.0, 3.0][ci]; gam = [1e-3, 0.0, 0.1][ci]
        W = I.solve_linear(X, Y, ox, oy, hs, lam, gam)
        Wr = rng.standard_normal((dy, dx))
        def obj(Wt):
            a = float(np.sum((Wt @ X - Y) ** 2) / m)
            o = 0.0
            if lam > 0:
                o = float(lam * sum(np.sum((oy[h] @ Wt - Wt @ ox[h]) ** 2) for h in hs) / len(hs))
            return a + o + gam * float(np.sum(Wt ** 2))
        G = (2.0 / m) * (Wr @ X - Y) @ X.T
        if lam > 0:
            for h in hs:
                D = oy[h] @ Wr - Wr @ ox[h]
                G += (2.0 * lam / len(hs)) * (oy[h].T @ D - D @ ox[h].T)
        G += 2.0 * gam * Wr
        eps = 1e-6; Gfd = np.zeros_like(Wr)
        for i in range(dy):
            for j in range(dx):
                wp = Wr.copy(); wm = Wr.copy(); wp[i, j] += eps; wm[i, j] -= eps
                Gfd[i, j] = (obj(wp) - obj(wm)) / (2 * eps)
        rel = float(np.linalg.norm(G - Gfd) / max(np.linalg.norm(G), 1e-12))
        max_grad_rel = max(max_grad_rel, rel)
        # stationary gradient at solution (tiny if gamma>0; unregularized stationary too)
        Gs = (2.0 / m) * (W @ X - Y) @ X.T
        if lam > 0:
            for h in hs:
                D = oy[h] @ W - W @ ox[h]
                Gs += (2.0 * lam / len(hs)) * (oy[h].T @ D - D @ ox[h].T)
        Gs += 2.0 * gam * W
        gstat = float(np.max(np.abs(Gs)))
        if rel > 1e-5 or gstat > 1e-6:
            solver_ok = False
    diary.check("math_7_gradient_and_solver_checks", solver_ok and max_grad_rel <= 1e-5,
                {"max_gradient_relative_error": max_grad_rel, "max_solution_gradient_inf": gstat})

    # Public math results artifact consistency
    mp = os.path.join(I.STAGE, "CMJ_PBP1B_MATH_RESULTS.json")
    mj = json.load(open(mp, encoding="utf-8")) if os.path.isfile(mp) else None
    ok_m = bool(mj and mj.get("all_passed") and all(v.get("passed") for v in mj.get("checks", {}).values()))
    diary.check("math_8_math_results_artifact_consistent", ok_m,
                {"artifact_present": bool(mj), "all_passed": bool(mj.get("all_passed")) if mj else None,
                 "checks": list(mj.get("checks", {}).keys()) if mj else []})


def protocol_and_pins_checks(diary):
    p = json.load(open(I.PROTOCOL_PATH, encoding="utf-8"))
    h = I.sha256_file(I.PROTOCOL_PATH)
    pins = [
        ("platonic", "214d2d8e9025b4cea17d89783381f972a8bfdb9d"),
        ("DSA", "9cb5d770f42d8a8d6b0905c5f8feb59a6d7bd451"),
        ("lfmap", "9371aa3e92859c690869d48a1a5a75ae96c17f9e"),
        ("unpaired_rosetta", "fdfad84ea488f29702a61a455be71622c4ff5d49"),
        ("lejepa", "c293d291ca87cd4fddee9d3fffe4e914c7272052"),
    ]
    pins_ok = True; pin_details = {}
    reused = p["official_reference_pins"]["reused_pinned_sources_under_pbp0p1_private_references"]
    for k, exp in pins:
        got = reused[k]["full"]
        pin_details[k] = got
        if got != exp:
            pins_ok = False
    fast = p["official_reference_pins"]["additional_sources_resolved_before_freeze"]["fastDSA"]["full"]
    pin_details["fastDSA"] = fast
    if fast != "9e58de27a8866b8970c6ef8c62b0c34930dd8331":
        pins_ok = False
    ref_a = os.path.join(os.path.dirname(I.PRIVATE), "pbp0p1", "references")
    ref_b = os.path.join(I.PRIVATE, "references")
    ref_ok = all(os.path.isdir(os.path.join(ref_a, d)) for d in ("platonic", "dsa", "lfmap", "rosetta", "lejepa")) \
        and os.path.isdir(os.path.join(ref_b, "fastDSA"))
    total_ref = 0
    for root in (ref_a, ref_b):
        for dp, dn, fn in os.walk(root):
            for f in fn:
                total_ref += os.path.getsize(os.path.join(dp, f))
    ok = (h == I.PROTOCOL_SHA and p.get("status") == "FROZEN_BEFORE_SCORING"
          and pins_ok and ref_ok and total_ref <= 100_000_000)
    diary.check("protocol_hash_pins_and_reference_sources", ok,
                {"protocol_sha256": h, "pins": pin_details, "reference_dirs_present": ref_ok,
                 "reference_source_bytes": total_ref})


def parse_float(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    return float(v)


def summarize_vals(vals, seeds_vals):
    arr = [parse_float(v) for v in vals]
    defined = [x for x in arr if x is not None]
    n = len(defined)
    if n == 0:
        return None
    v = np.asarray(defined, dtype=np.float64)
    std = float(np.std(v, ddof=1)) if n > 1 else 0.0
    out = {"n_systems": int(n), "n_missing": int(len(arr) - n),
           "mean": float(np.mean(v)), "std": std, "median": float(np.median(v)),
           "min": float(np.min(v)), "max": float(np.max(v)), "sem": float(std / math.sqrt(n)),
           "per_seed_means": {}}
    for seed in I.SEEDS:
        sv = [parse_float(val) for val, s in zip(vals, seeds_vals)
              if s == seed and parse_float(val) is not None]
        out["per_seed_means"][str(seed)] = float(np.mean(sv)) if sv else None
    return out


def paired_diff_ind(vals_a, vals_b, seeds_vals, cid, m, mi, ci):
    pairs = []
    for a, b, s in zip(vals_a, vals_b, seeds_vals):
        fa = parse_float(a); fb = parse_float(b)
        if fa is not None and fb is not None:
            pairs.append((fa - fb, s))
    n = len(pairs)
    if n == 0:
        return None
    d = np.asarray([x[0] for x in pairs], dtype=np.float64)
    std = float(np.std(d, ddof=1)) if n > 1 else 0.0
    out = {"n_pairs": int(n), "mean_diff": float(np.mean(d)), "std_diff": std,
           "sem_diff": float(std / math.sqrt(n)), "median_diff": float(np.median(d)),
           "positive_count": int(np.count_nonzero(d > 0)),
           "negative_count": int(np.count_nonzero(d < 0)),
           "zero_count": int(np.count_nonzero(d == 0)),
           "per_seed_mean_diff": {},
           "ci_bootstrap_draws": BOOT_B,
           "ci_bootstrap_seed_sequence": [BOOT_SEED, int(cid), int(m), int(mi), int(ci)]}
    for seed in I.SEEDS:
        sd = [x[0] for x in pairs if x[1] == seed]
        out["per_seed_mean_diff"][str(seed)] = float(np.mean(sd)) if sd else None
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [BOOT_SEED, int(cid), int(m), int(mi), int(ci)])))
    idx = rng.integers(0, n, size=(BOOT_B, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
    out["ci95_low"] = float(lo); out["ci95_high"] = float(hi)
    return out


def compare_dict(diary_detail, got, exp, atol=I.ATOL, rtol=I.RTOL, prefix=""):
    bad = []
    if isinstance(exp, dict):
        for k, v in exp.items():
            if k not in got:
                bad.append(f"missing {prefix}{k}")
                continue
            if isinstance(v, dict) or isinstance(v, list):
                continue
            if not close(got[k], v, atol, rtol):
                bad.append(f"{prefix}{k}: got={got[k]} exp={v}")
    return bad


def representative_replay_checks(diary):
    reps = {}
    for cond in I.CONDITION_M:
        p = os.path.join(I.PRIVATE, "systems", f"{cond}_seed42_draw0.json")
        if not os.path.isfile(p):
            diary.check(f"replay_file_present_{cond}", False, "missing representative private file")
            return None
        reps[cond] = json.load(open(p, encoding="utf-8"))
    data_ok = True; data_bad = []
    stat_ok = True; stat_bad = []
    hash_ok = True; hash_bad = []
    orth_ok = True; cov_ok = True; cov_details = {}
    est_ok = True; est_bad = []; est_max = 0.0
    replay_bad = []
    baseline_max = {"A": 0.0, "B": 0.0, "C": 0.0, "K": 0.0, "L": 0.0}
    sobi_sweep_diff = 0; sobi_cost_max = 0.0; sobi_orth_max = 0.0
    dsa_bad = []; lambda_bad = []
    dsa_loss_max = 0.0; dsa_metric_max = 0.0; lambda_metric_max = 0.0
    for cond in I.CONDITION_M:
        doc = reps[cond]
        s = 42; d = 0
        base = I.generate_system(cond, s, d)
        # hashes raw/unpaired/anchors/eval
        hash_pairs = {
            "raw_x": base["rx"], "raw_y": base["ry"],
            "anchors_raw_x_max32": base["xa32"], "anchors_raw_y_max32": base["ya32"],
            "eval_x_raw": base["xe"], "eval_y_raw": base["ye"], "eval_z": base["ze"],
            "O_x": base["Ox"], "O_y": base["Oy"],
        }
        for k, arr in hash_pairs.items():
            if hash_arr(arr) != doc["data_hashes_sha256"].get(k):
                hash_ok = False; hash_bad.append(f"{cond}:{k}")
        # stats from unpaired only
        L = base["L"]; rx = base["rx"]; ry = base["ry"]
        mu_x = rx.reshape(-1, L).mean(axis=0); sx = rx.reshape(-1, L).std(axis=0, ddof=0)
        mu_y = ry.reshape(-1, L).mean(axis=0); sy = ry.reshape(-1, L).std(axis=0, ddof=0)
        sx = np.maximum(sx, 1e-12); sy = np.maximum(sy, 1e-12)
        ts = doc["train_stats"]
        for nm, got, exp in (("mu_x", ts["mu_x_per_feature"], mu_x),
                             ("scale_x", ts["scale_x_per_feature"], sx),
                             ("mu_y", ts["mu_y_per_feature"], mu_y),
                             ("scale_y", ts["scale_y_per_feature"], sy)):
            g = np.asarray(got); e = np.asarray(exp)
            if np.max(np.abs(g - e)) > 1e-10:
                stat_ok = False; stat_bad.append(f"{cond}:{nm}")
        S = I.preprocess(base)
        for nm, got, exp in (("feat_mx", ts["feature_mean_x_std"], S["feat_mx"]),
                             ("feat_my", ts["feature_mean_y_std"], S["feat_my"])):
            if np.max(np.abs(np.asarray(got) - np.asarray(exp))) > 1e-10:
                stat_ok = False; stat_bad.append(f"{cond}:{nm}")
        # standardization properties + orthogonality
        if (np.max(np.abs(S["ux"].reshape(-1, L).mean(axis=0))) > 1e-10
                or np.max(np.abs(S["ux"].reshape(-1, L).std(axis=0) - 1.0)) > 1e-10
                or np.max(np.abs(S["uy"].reshape(-1, L).mean(axis=0))) > 1e-10
                or np.max(np.abs(S["uy"].reshape(-1, L).std(axis=0) - 1.0)) > 1e-10):
            stat_ok = False; stat_bad.append(f"{cond}:standardized_unpaired")
        oerr = max(float(np.max(np.abs(base["Ox"].T @ base["Ox"] - np.eye(L)))),
                   float(np.max(np.abs(base["Oy"].T @ base["Oy"] - np.eye(L)))))
        if oerr > 1e-12:
            orth_ok = False
        # covariance / stationarity on representative condition1 and 2
        if cond in ("1_pb_p1_primary", "2_ar_mixture_primary"):
            sig = 0.1
            var_emp = float(np.mean(rx.reshape(-1, L).var(axis=0)))
            target_var = 1.0 + sig ** 2
            rel_var = abs(var_emp - target_var) / target_var
            half = I.STEPS // 2
            m1 = rx[:, :half, :].reshape(-1, L).mean(axis=0)
            m2 = rx[:, half:, :].reshape(-1, L).mean(axis=0)
            stat_diff = float(np.max(np.abs(m1 - m2)))
            # lag covariance trace consistent with AR mixture formula or block A
            if cond == "2_ar_mixture_primary":
                lag1_theory = float(np.sum(I.lambda_h(I.SHARED_DELTA, 1)))
                lag1_emp = float(np.mean(np.sum(rx[:, 1:, :] * rx[:, :-1, :], axis=2)))
                lag2_theory = float(np.sum(I.lambda_h(I.SHARED_DELTA, 2)))
                lag2_emp = float(np.mean(np.sum(rx[:, 2:, :] * rx[:, :-2, :], axis=2)))
                lag_ok = (abs(lag1_emp - lag1_theory) / lag1_theory < 0.05
                          and abs(lag2_emp - lag2_theory) / lag2_theory < 0.05)
                cov_details[cond] = {"mean_feature_variance": var_emp, "theoretical_variance": target_var,
                                     "relative_variance_error": rel_var, "stationarity_mean_diff": stat_diff,
                                     "lag1_empirical": lag1_emp, "lag1_theory": lag1_theory,
                                     "lag2_empirical": lag2_emp, "lag2_theory": lag2_theory}
            else:
                A = base["A_shared"]
                # stationary covariance I: A A^T + chol(I-AA^T) chol^T = I
                Lq = I.ind_chol(A)
                st_ok = float(np.max(np.abs(A @ A.T + Lq @ Lq.T - np.eye(L)))) <= 1e-12
                ev = np.linalg.eigvals(A)
                rho = float(np.max(np.abs(ev)))
                lag1_emp = float(np.mean(np.sum(rx[:, 1:, :] * rx[:, :-1, :], axis=2)))
                lag1_theory = float(np.trace(base["Ox"] @ A @ base["Ox"].T))
                lag_ok = st_ok and rho < 1.0 and abs(lag1_emp - lag1_theory) / abs(lag1_theory) < 0.05
                cov_details[cond] = {"mean_feature_variance": var_emp, "theoretical_variance": target_var,
                                     "relative_variance_error": rel_var, "stationarity_mean_diff": stat_diff,
                                     "spectral_radius": rho, "lag1_empirical": lag1_emp,
                                     "lag1_theory": lag1_theory, "innovation_identity_error":
                                     float(np.max(np.abs(A @ A.T + Lq @ Lq.T - np.eye(L))))}
            if rel_var > 0.05 or stat_diff > 0.15 or not lag_ok:
                cov_ok = False
        # estimation errors
        for k, exp in doc["operator_estimation_errors"].items():
            if k not in S["est_errors"]:
                est_ok = False; est_bad.append(f"{cond}:missing:{k}"); continue
            gv = S["est_errors"][k]; ev = exp
            if (gv is None) != (ev is None):
                est_ok = False; est_bad.append(f"{cond}:{k}:none"); continue
            if gv is not None:
                if not close(gv, ev, 1e-8, 1e-6):
                    est_ok = False; est_bad.append(f"{cond}:{k}:{gv}!={ev}")
                est_max = max(est_max, abs(gv - ev))
        # direct vs powered artifact (h=2 errors differ)
        if cond in ("1_pb_p1_primary", "2_ar_mixture_primary"):
            d2 = S["est_errors"]["G_direct_x_h2_abs"]; e2 = S["est_errors"]["E_powered_x_h2_abs"]
            if abs(d2 - e2) <= 1e-6:
                est_ok = False; est_bad.append(f"{cond}:direct_equals_powered")
        # methods replay all m
        for m in I.CONDITION_M[cond]:
            saved_m = doc["results"][str(m)]
            indep_m = I.evaluate_methods(S, m)
            for arm in I.METHODS:
                for k in I.METRICS:
                    if k in I.DETERMINISTIC_SKIP or k == "sobi_jacobi_sweeps":
                        continue
                    gv = indep_m[arm].get(k); ev = saved_m[arm].get(k)
                    if not close(gv, ev, 1e-8, 1e-6):
                        replay_bad.append(f"{cond}:m{m}:{arm}:{k}:{gv}!={ev}")
                    if arm in baseline_max and ev is not None:
                        if isinstance(ev, (int, float)) and not isinstance(ev, bool):
                            baseline_max[arm] = max(baseline_max[arm], abs(float(gv) - float(ev)))
                # SOBI sweeps/cost/orth
                if arm == "L":
                    gs = indep_m[arm].get("sobi_assignment_cost"); es = saved_m[arm].get("sobi_assignment_cost")
                    if not close(gs, es, 1e-8, 1e-6):
                        replay_bad.append(f"{cond}:m{m}:L:sobi_assignment_cost")
                    sobi_cost_max = max(sobi_cost_max, abs(gs - es))
                    go = indep_m[arm].get("sobi_orthogonality_error"); eo = saved_m[arm].get("sobi_orthogonality_error")
                    if not close(go, eo, 1e-8, 1e-6):
                        replay_bad.append(f"{cond}:m{m}:L:sobi_orthogonality_error")
                    sobi_orth_max = max(sobi_orth_max, abs(go - eo))
                    gw = indep_m[arm].get("sobi_jacobi_sweeps"); ew = saved_m[arm].get("sobi_jacobi_sweeps")
                    if abs(int(gw) - int(ew)) > 1:
                        replay_bad.append(f"{cond}:m{m}:L:sweeps:{gw}!={ew}")
                    sobi_sweep_diff = max(sobi_sweep_diff, abs(int(gw) - int(ew)))
            # DSA controls replay
            if cond in I.DSA_CONDITIONS and m in I.DSA_M:
                indep_d = I.evaluate_dsa(S, m)
                saved_d = doc["dsa_controls"][str(m)]
                for tag in ("powered", "direct", "delay_block"):
                    g = indep_d[tag]; e = saved_d[tag]
                    gc = g["convergence"]; ec = e["convergence"]
                    loss_diff = abs(float(gc["selected_final_loss"]) - float(ec["selected_final_loss"]))
                    dsa_loss_max = max(dsa_loss_max, loss_diff)
                    if loss_diff > 1e-6:
                        dsa_bad.append(f"{cond}:m{m}:{tag}:loss_diff={loss_diff}")
                    if bool(gc["selected_det_positive"]) != bool(ec["selected_det_positive"]):
                        dsa_bad.append(f"{cond}:m{m}:{tag}:det_sign")
                    if not (gc["det_plus_explored"] == 3 and gc["det_minus_explored"] == 3
                            and len(gc["restarts"]) == 6 and ec["det_plus_explored"] == 3
                            and ec["det_minus_explored"] == 3 and len(ec["restarts"]) == 6):
                        dsa_bad.append(f"{cond}:m{m}:{tag}:branch_coverage")
                    if gc["selected_orthogonality_error"] > 1e-10 or ec["selected_orthogonality_error"] > 1e-10:
                        dsa_bad.append(f"{cond}:m{m}:{tag}:orth_error")
                    # selected objective equals minimum recorded restart
                    min_restart = min(float(r["final_loss"]) for r in ec["restarts"])
                    if abs(float(ec["selected_final_loss"]) - min_restart) > 1e-12:
                        dsa_bad.append(f"{cond}:m{m}:{tag}:selected_not_min")
                    for k in I.METRICS:
                        if k in I.DETERMINISTIC_SKIP:
                            continue
                        gv = g["metrics"].get(k); ev = e["metrics"].get(k)
                        if k in ("identification_rank", "identification_nullity", "is_singular",
                                 "method_peak_working_bytes"):
                            okm = close(gv, ev, 1e-8, 1e-6)
                        elif k in ("anchor_residual_mse", "operator_commutator_residual_arm",
                                   "operator_commutator_residual_population"):
                            okm = close(gv, ev, 1e-6, 1e-6)
                        else:
                            okm = close(gv, ev, 1e-5, 1e-5)
                        if not okm:
                            dsa_bad.append(f"{cond}:m{m}:{tag}:{k}:{gv}!={ev}")
                        if ev is not None and isinstance(ev, (int, float)) and not isinstance(ev, bool):
                            dsa_metric_max = max(dsa_metric_max, abs(float(gv) - float(ev)))
                if cond in I.LAMBDA_CONDITIONS:
                    indep_l = I.evaluate_lambda_grid(S, m)
                    saved_l = doc["lambda_grid"][str(m)]
                    for arm in ("D", "E", "G"):
                        for lam in I.LAMBDA_VALUES:
                            lk = f"{lam:g}"
                            for k in I.METRICS:
                                if k in I.DETERMINISTIC_SKIP:
                                    continue
                                gv = indep_l[arm][lk].get(k); ev = saved_l[arm][lk].get(k)
                                if not close(gv, ev, 1e-8, 1e-6):
                                    lambda_bad.append(f"{cond}:m{m}:{arm}:{lk}:{k}:{gv}!={ev}")
                                if ev is not None and isinstance(ev, (int, float)) and not isinstance(ev, bool):
                                    lambda_metric_max = max(lambda_metric_max, abs(float(gv) - float(ev)))
    diary.check("replay_generator_hashes_and_nested_anchors", hash_ok,
                {"representative_systems": 10, "bad": hash_bad[:5]})
    diary.check("replay_standardization_unpaired_only_and_train_stats", stat_ok,
                {"bad": stat_bad[:5]})
    diary.check("replay_orthogonal_maps_and_covariance_stationarity", orth_ok and cov_ok,
                {"orthogonality_ok": orth_ok, "covariance_stationarity": cov_details})
    diary.check("replay_direct_vs_powered_estimation_errors_present", est_ok,
                {"max_abs_error_diff": est_max, "bad": est_bad[:5]})
    diary.check("replay_all_methods_all_conditions_all_m", len(replay_bad) == 0,
                {"bad_count": len(replay_bad), "bad": replay_bad[:8], "baseline_max_abs_diff": baseline_max})
    diary.check("replay_baseline_fidelity_platonic_procrustes_sobi", len(replay_bad) == 0,
                {"platonic_max_A": baseline_max["A"], "procrustes_max_C": baseline_max["C"],
                 "sobi_cost_max_abs": sobi_cost_max, "sobi_orth_max_abs": sobi_orth_max,
                 "sobi_sweeps_max_diff": sobi_sweep_diff})
    diary.check("replay_dsa_controls_determinant_and_objective", len(dsa_bad) == 0,
                {"bad_count": len(dsa_bad), "bad": dsa_bad[:8],
                 "max_selected_objective_diff": dsa_loss_max, "max_dsa_metric_diff": dsa_metric_max})
    diary.check("replay_lambda_grid_all_conditions_m_methods", len(lambda_bad) == 0,
                {"bad_count": len(lambda_bad), "bad": lambda_bad[:8],
                 "max_lambda_metric_diff": lambda_metric_max})
    return reps


def full_grid_and_aggregate_checks(diary):
    seeds_vals = [seed for seed in I.SEEDS for _ in range(I.DRAWS)]
    public_path = os.path.join(I.PUBLIC, "PB_P1B_RESULTS.json")
    csv_path = os.path.join(I.PUBLIC, "CMJ_PBP1B_COMPARISON_TABLE.csv")
    if not (os.path.isfile(public_path) and os.path.isfile(csv_path)):
        diary.check("aggregate_public_artifacts_present", False, "missing results/csv")
        return
    public = json.load(open(public_path, encoding="utf-8"))
    # Load all 1000 docs and validate coverage + branch coverage structural
    docs = {}
    missing = []; n_files = 0
    struct_bad = []; det_bad = []; branch_total = 0
    for cond in I.CONDITION_M:
        docs[cond] = {}
        expected = set()
        for seed in I.SEEDS:
            for draw in range(I.DRAWS):
                expected.add((seed, draw))
                p = os.path.join(I.PRIVATE, "systems", f"{cond}_seed{seed}_draw{draw}.json")
                if not os.path.isfile(p):
                    missing.append(f"{cond}:{seed}:{draw}"); continue
                doc = json.load(open(p, encoding="utf-8"))
                docs[cond][(seed, draw)] = doc
                n_files += 1
                if doc.get("protocol_sha256") != I.PROTOCOL_SHA:
                    struct_bad.append(f"{cond}:{seed}:{draw}:protocol")
                for m in I.CONDITION_M[cond]:
                    ms = str(m)
                    if ms not in doc.get("results", {}):
                        struct_bad.append(f"{cond}:{seed}:{draw}:missing_m{ms}"); continue
                    if set(doc["results"][ms].keys()) != set(I.METHODS):
                        struct_bad.append(f"{cond}:{seed}:{draw}:m{ms}:arms")
                    for arm in I.METHODS:
                        if not set(I.METRICS).issubset(set(doc["results"][ms][arm].keys())):
                            struct_bad.append(f"{cond}:{seed}:{draw}:m{ms}:{arm}:metrics")
                    if cond in I.DSA_CONDITIONS and m in I.DSA_M:
                        if ms not in doc.get("dsa_controls", {}):
                            struct_bad.append(f"{cond}:{seed}:{draw}:missing_dsa{ms}")
                        else:
                            for tag in ("powered", "direct", "delay_block"):
                                if tag not in doc["dsa_controls"][ms]:
                                    struct_bad.append(f"{cond}:{seed}:{draw}:m{ms}:missing_dsa_{tag}")
                                    continue
                                c = doc["dsa_controls"][ms][tag]["convergence"]
                                branch_total += len(c.get("restarts", []))
                                if not (c.get("det_plus_explored") == 3 and c.get("det_minus_explored") == 3
                                        and len(c.get("restarts", [])) == 6):
                                    det_bad.append(f"{cond}:{seed}:{draw}:m{ms}:{tag}:branches")
                                if abs(abs(float(c.get("selected_det_value", 0))) - 1.0) > 1e-9:
                                    det_bad.append(f"{cond}:{seed}:{draw}:m{ms}:{tag}:det_value")
                                if c.get("selected_orthogonality_error", 1.0) > 1e-10:
                                    det_bad.append(f"{cond}:{seed}:{draw}:m{ms}:{tag}:orth")
                                rl = [float(r["final_loss"]) for r in c.get("restarts", [])]
                                if rl and abs(float(c["selected_final_loss"]) - min(rl)) > 1e-12:
                                    det_bad.append(f"{cond}:{seed}:{draw}:m{ms}:{tag}:not_min")
                    if cond in I.LAMBDA_CONDITIONS and m in I.DSA_M:
                        if ms not in doc.get("lambda_grid", {}):
                            struct_bad.append(f"{cond}:{seed}:{draw}:missing_lambda{ms}")
                        else:
                            for arm in ("D", "E", "G"):
                                for lam in I.LAMBDA_VALUES:
                                    if f"{lam:g}" not in doc["lambda_grid"][ms].get(arm, {}):
                                        struct_bad.append(f"{cond}:{seed}:{draw}:m{ms}:lambda:{arm}:{lam:g}")
        seen = set((int(k[0]), int(k[1])) for k in docs[cond].keys())
        if seen != expected:
            missing.append(f"{cond}:set_mismatch")
    diary.check("full_grid_1000_system_files_and_structure", n_files == 1000 and not missing and not struct_bad,
                {"files": n_files, "missing": missing[:5], "struct_bad": struct_bad[:5]})
    diary.check("full_grid_determinant_branch_coverage_and_orthogonality", not det_bad and branch_total > 0,
                {"restart_records_checked": branch_total, "bad": det_bad[:5]})

    # Aggregate reconstruction
    agg_bad = []; paired_bad = []; dsa_agg_bad = []; lam_agg_bad = []
    pub_ok = (public.get("protocol_sha256") == I.PROTOCOL_SHA
              and public.get("private_system_files_read") == 1000
              and public.get("metric_order") == I.METRICS
              and public.get("primary_comparisons") == PAIR_LABELS)
    for cond in I.CONDITION_M:
        cid = I.CONDITION_CID[cond]
        pc = public["conditions"][cond]
        data = {str(m): {arm: {k: [] for k in I.METRICS} for arm in I.METHODS}
                for m in I.CONDITION_M[cond]}
        dsa_data = {str(m): [] for m in I.CONDITION_M[cond]} if cond in I.DSA_CONDITIONS else {}
        lam_data = {str(m): [] for m in I.CONDITION_M[cond]} if cond in I.LAMBDA_CONDITIONS else {}
        for seed in I.SEEDS:
            for draw in range(I.DRAWS):
                doc = docs[cond].get((seed, draw))
                if doc is None:
                    continue
                for m in I.CONDITION_M[cond]:
                    ms = str(m)
                    for arm in I.METHODS:
                        md = doc["results"][ms][arm]
                        for k in I.METRICS:
                            data[ms][arm][k].append(md.get(k))
                    if cond in I.DSA_CONDITIONS and m in I.DSA_M:
                        dsa_data[ms].append(doc["dsa_controls"][ms])
                    if cond in I.LAMBDA_CONDITIONS and m in I.DSA_M:
                        lam_data[ms].append(doc["lambda_grid"][ms])
        for m in I.CONDITION_M[cond]:
            ms = str(m); pm = pc["results"][ms]
            for arm in I.METHODS:
                for k in I.METRICS:
                    sm = summarize_vals(data[ms][arm][k], seeds_vals)
                    exp = pm["summaries"].get(arm, {}).get(k)
                    if (sm is None) != (exp is None):
                        agg_bad.append(f"{cond}:m{m}:{arm}:{k}:presence"); continue
                    if sm is not None:
                        bad = compare_dict(None, exp, sm, 1e-8, 1e-6, f"{cond}:m{m}:{arm}:{k}:")
                        if bad:
                            agg_bad.extend(bad[:2])
            for ci, (aa, bb) in enumerate(PRIMARY_PAIRS):
                label = f"{aa}-{bb}"
                for mi, k in enumerate(I.METRICS):
                    pr = paired_diff_ind(data[ms][aa][k], data[ms][bb][k], seeds_vals,
                                         cid, m, mi, ci)
                    exp = pm.get("paired_differences", {}).get(label, {}).get(k)
                    if (pr is None) != (exp is None):
                        paired_bad.append(f"{cond}:m{m}:{label}:{k}:presence"); continue
                    if pr is not None:
                        bad = compare_dict(None, exp, pr, 1e-8, 1e-6, f"{cond}:m{m}:{label}:{k}:")
                        if bad:
                            paired_bad.extend(bad[:2])
            if cond in I.DSA_CONDITIONS and m in I.DSA_M and "dsa_controls" in pm:
                for tag in ("powered", "direct", "delay_block"):
                    dd = [x[tag] for x in dsa_data[ms]]
                    for k in I.METRICS:
                        sm = summarize_vals([x["metrics"].get(k) for x in dd], seeds_vals)
                        exp = pm["dsa_controls"][tag]["metrics_summaries"].get(k)
                        if (sm is None) != (exp is None):
                            dsa_agg_bad.append(f"{cond}:m{m}:{tag}:{k}:presence"); continue
                        if sm is not None:
                            bad = compare_dict(None, exp, sm, 1e-8, 1e-6, f"{cond}:m{m}:{tag}:{k}:")
                            if bad:
                                dsa_agg_bad.extend(bad[:2])
                    cs = pm["dsa_controls"][tag]["convergence_summary"]
                    if cs.get("systems") != len(dd) or cs.get("restart_records_total") != 6 * len(dd):
                        dsa_agg_bad.append(f"{cond}:m{m}:{tag}:counts")
                    key_map = {"selected_steps": "steps",
                               "selected_final_loss": "final_loss",
                               "selected_final_grad_inf": "final_grad_inf",
                               "selected_orthogonality_error": "orthogonality_error"}
                    for ck in ("selected_steps", "selected_final_loss", "selected_final_grad_inf",
                               "selected_orthogonality_error"):
                        vals = [x["convergence"]["selected"][key_map[ck]] for x in dd]
                        if not close(cs[ck]["mean"], float(np.mean(vals)), 1e-8, 1e-6):
                            dsa_agg_bad.append(f"{cond}:m{m}:{tag}:{ck}:mean")
                    pos = sum(1 for x in dd if x["convergence"]["selected_det_positive"])
                    if cs.get("selected_det_positive_count") != pos or cs.get("selected_det_negative_count") != len(dd) - pos:
                        dsa_agg_bad.append(f"{cond}:m{m}:{tag}:det_counts")
            if cond in I.LAMBDA_CONDITIONS and m in I.DSA_M and "lambda_grid" in pm:
                for arm in ("D", "E", "G"):
                    for lam in I.LAMBDA_VALUES:
                        lk = f"{lam:g}"
                        for k in I.METRICS:
                            sm = summarize_vals([x[arm][lk].get(k) for x in lam_data[ms]], seeds_vals)
                            exp = pm["lambda_grid"].get(arm, {}).get(lk, {}).get(k)
                            if (sm is None) != (exp is None):
                                lam_agg_bad.append(f"{cond}:m{m}:{arm}:{lk}:{k}:presence"); continue
                            if sm is not None:
                                bad = compare_dict(None, exp, sm, 1e-8, 1e-6, f"{cond}:m{m}:{arm}:{lk}:{k}:")
                                if bad:
                                    lam_agg_bad.extend(bad[:2])
    diary.check("aggregate_public_metadata_and_main_summaries", pub_ok and not agg_bad,
                {"pub_ok": pub_ok, "bad_count": len(agg_bad), "bad": agg_bad[:8]})
    diary.check("aggregate_paired_differences_and_bootstrap_ci", len(paired_bad) == 0,
                {"comparisons": PAIR_LABELS, "bootstrap_draws": BOOT_B,
                 "bad_count": len(paired_bad), "bad": paired_bad[:8]})
    diary.check("aggregate_dsa_and_lambda_grid_public_summaries",
                not dsa_agg_bad and not lam_agg_bad,
                {"dsa_bad": dsa_agg_bad[:5], "lambda_bad": lam_agg_bad[:5]})

    # CSV reconstruction
    csv_bad = []; n_rows = 0
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    n_rows = len(rows); seen = set()
    expected_rows = 0
    for cond in I.CONDITION_M:
        for m in I.CONDITION_M[cond]:
            pm = public["conditions"][cond]["results"][str(m)]
            for arm in I.METHODS:
                expected_rows += sum(1 for sm in pm["summaries"].get(arm, {}).values() if sm is not None)
    for row in rows:
        key = (row["condition"], int(row["m"]), row["arm"], row["metric"])
        if key in seen:
            csv_bad.append(f"duplicate {key}")
        seen.add(key)
        cond, m, arm, k = key
        sm = public["conditions"][cond]["results"][str(m)]["summaries"][arm][k]
        for col in ("n_systems", "n_missing", "mean", "std", "median", "min", "max", "sem"):
            val = row[col]
            if not close(float(val), sm[col], 1e-8, 1e-6):
                csv_bad.append(f"{key}:{col}")
        for seed in I.SEEDS:
            exp = sm["per_seed_means"].get(str(seed))
            gv = row[f"mean_seed_{seed}"]
            if exp is None:
                if gv not in ("", "None"):
                    csv_bad.append(f"{key}:seed{seed}")
            elif not close(float(gv), exp, 1e-8, 1e-6):
                csv_bad.append(f"{key}:seed{seed}")
        if arm == "G":
            for label in PAIR_LABELS:
                pref = label.replace("-", "_")
                pr = public["conditions"][cond]["results"][str(m)]["paired_differences"].get(label, {}).get(k)
                if pr is None:
                    continue
                for pk in ("n_pairs", "mean_diff", "std_diff", "sem_diff", "median_diff",
                           "positive_count", "negative_count", "zero_count", "ci95_low", "ci95_high"):
                    gv = row[f"{pref}_{pk}"]
                    exp = pr[pk]
                    if exp is None:
                        if gv not in ("", "None"):
                            csv_bad.append(f"{key}:{label}:{pk}")
                    elif not close(float(gv), float(exp), 1e-8, 1e-6):
                        csv_bad.append(f"{key}:{label}:{pk}")
    pub_text = open(public_path, encoding="utf-8").read()
    csv_text = open(csv_path, encoding="utf-8").read()
    privacy_ok = ("/panfs/" not in pub_text and "/panfs/" not in csv_text
                  and "sbj_" not in pub_text and "sbj_" not in csv_text)
    diary.check("aggregate_csv_consistency_and_privacy", n_rows == expected_rows and not csv_bad and privacy_ok,
                {"csv_rows": n_rows, "expected_rows": expected_rows,
                 "bad": csv_bad[:5], "privacy_ok": privacy_ok})

    # Resource caps & storage quick checks at checker time
    total_private = 0
    for dp, dn, fn in os.walk(I.PRIVATE):
        for f in fn:
            total_private += os.path.getsize(os.path.join(dp, f))
    pub_bytes = 0
    for dp, dn, fn in os.walk(I.STAGE):
        for f in fn:
            pub_bytes += os.path.getsize(os.path.join(dp, f))
    diary.check("privacy_and_resource_storage_caps",
                total_private <= 4_000_000_000 and pub_bytes <= 20_000_000,
                {"new_private_bytes": total_private, "stage_public_bytes": pub_bytes,
                 "private_cap_bytes": 4_000_000_000, "public_stage_bytes_cap": 20_000_000})


def main():
    t0 = time.time()
    diary = Diary()
    I.sha256_file(I.PROTOCOL_PATH)
    protocol_and_pins_checks(diary)
    math_checks(diary)
    representative_replay_checks(diary)
    full_grid_and_aggregate_checks(diary)
    elapsed = time.time() - t0
    status = "VERIFIED" if diary.n_fail == 0 else "FAILED"
    receipt = {
        "schema": "cmj-pbp1b-independent-verification-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": I.PROTOCOL_SHA,
        "status": status,
        "checks_total": len(diary.checks),
        "checks_passed": diary.n_pass,
        "checks_failed": diary.n_fail,
        "failure_count": diary.n_fail,
        "elapsed_seconds": float(elapsed),
        "verifier": "acmmm/paper_b/pbp1b/independent_verify_pbp1b.py",
        "independent_core": "acmmm/paper_b/pbp1b/indep_core_pbp1b.py",
        "no_production_imports": True,
        "tolerances": {"default_atol": 1e-8, "default_rtol": 1e-6,
                       "population_identities_atol": 1e-9,
                       "gradient_relative_error_max": 1e-5,
                       "iterative_dsa_controls": "documented in CMJ_PBP1B_NUMERICAL_CONVENTION_ADDENDUM.md before scoring",
                       "sobi_sweeps_allowance": "documented boundary iteration +/-1 before scoring"},
        "checks": diary.checks,
        "failure_details": [c for c in diary.checks if not c["passed"]],
    }
    os.makedirs(os.path.dirname(RECEIPT_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(PRIVATE_RECEIPT), exist_ok=True)
    for path in (RECEIPT_PATH, PRIVATE_RECEIPT):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2); f.write("\n")
    print(json.dumps({"status": status, "checks_passed": diary.n_pass,
                      "checks_failed": diary.n_fail, "checks_total": len(diary.checks),
                      "elapsed_seconds": elapsed}, indent=2))
    if diary.n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
