#!/usr/bin/env python3
"""Independent PB-P1B-R corrected verification (no production imports).

Verifies frozen contract/pins/original hashes, corrected SOBI convention,
condition10 finite-T population identity, representative corrected replay for
every condition/m, complete affected/unchanged field inventory and parity,
corrected aggregate/CSV/bootstrap reconstruction, and unchanged public fields.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import indep_core_pbp1b as I

REPO_ROOT = I.REPO_ROOT
PUBLIC = I.PUBLIC
STAGE = I.STAGE
PRIVATE = I.PRIVATE
FROZEN_SYSTEMS = os.path.join(PRIVATE, "systems")
CORRECTED_SYSTEMS = os.path.join(PRIVATE, "correction_r1", "systems")
CONTRACT_PATH = os.path.join(STAGE, "CMJ_PBP1B_R_CORRECTION_CONTRACT_FROZEN.json")
CORRECTED_RESULTS = os.path.join(PUBLIC, "PB_P1B_R_RESULTS.json")
CORRECTED_CSV = os.path.join(PUBLIC, "CMJ_PBP1B_R_COMPARISON_TABLE.csv")
FROZEN_RESULTS = os.path.join(PUBLIC, "PB_P1B_RESULTS.json")
FROZEN_CSV = os.path.join(PUBLIC, "CMJ_PBP1B_COMPARISON_TABLE.csv")
RECEIPT = os.path.join(STAGE, "CMJ_PBP1B_R_INDEPENDENT_VERIFICATION_RECEIPT.json")
CONTRACT_SHA = "8f371e1211c084d370ed146cb864f2395f2ae3867577358995df2c319aed4d3b"
FROZEN_RESULTS_SHA = "1e314b5a473b616e049605ac5c017106e81487400ca982ec9604f20687911f01"
FROZEN_CSV_SHA = "aea7f9ea4342807c65e1108dc84c4b2a20a554a58d4ddcc95dae7bde2f4d9b86"
FROZEN_MANIFEST_DIGEST = "8d4b9457333bd449b14b183f85ec1301af8b74df47fb64a97cb734f453427ab8"
BOOT_SEED = 20261227
BOOT_B = 10000
PRIMARY_PAIRS = [("G", "E"), ("G", "D"), ("G", "F"), ("G", "B"), ("G", "K"), ("G", "L")]
PAIR_LABELS = [f"{a}-{b}" for a, b in PRIMARY_PAIRS]
L_AFFECTED = ["recall_at_1", "recall_at_5", "mrr", "shared_reconstruction_error",
              "anchor_residual_mse", "operator_commutator_residual_arm",
              "operator_commutator_residual_population"]
J_AFFECTED = ["recall_at_1", "recall_at_5", "mrr", "shared_reconstruction_error",
              "anchor_residual_mse", "operator_commutator_residual_arm",
              "operator_commutator_residual_population", "identification_rank",
              "identification_nullity", "smallest_singular_value",
              "condition_number", "is_singular"]
META_TOP_ALLOWED = {"correction_version", "correction_contract_sha256",
                    "correction_runtime_seconds", "correction_parity"}
PUBLIC_META_ALLOWED = {"generated_utc", "schema", "correction_version",
                       "correction_contract_sha256", "frozen_reference_results_sha256",
                       "frozen_reference_csv_sha256", "pre_correction_commit",
                       "base_head", "p1b_audit_root_commit"}


class Diary:
    def __init__(self):
        self.checks = []
    def check(self, name, ok, detail):
        self.checks.append({"name": name, "passed": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + " :: " + str(detail)[:400], flush=True)
    @property
    def n_fail(self):
        return sum(1 for c in self.checks if not c["passed"])


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load(p):
    return json.load(open(p, encoding="utf-8"))


def close(a, b, atol=1e-8, rtol=1e-6):
    if isinstance(a, (np.ndarray,)) or isinstance(b, (np.ndarray,)):
        aa = np.asarray(a, float); bb = np.asarray(b, float)
        return aa.shape == bb.shape and bool(np.all(np.abs(aa - bb) <= atol + rtol * np.abs(bb)))
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    return abs(float(a) - float(b)) <= atol + rtol * abs(float(b))


def exact_equal(a, b):
    if type(a) != type(b):
        # JSON int vs float: require exact numeric value and type parity for frozen copies
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(exact_equal(x, y) for x, y in zip(a, b))
    return a == b


extra_checks = {}

def check_contract_and_history(diary):
    csha = sha_file(CONTRACT_PATH)
    contract = load(CONTRACT_PATH)
    pins_ok = True; bad = []
    for rel, exp in contract["pinned_original_artifacts_sha256"].items():
        got = sha_file(os.path.join(REPO_ROOT, rel))
        if got != exp:
            pins_ok = False; bad.append(rel)
    priv = contract["pinned_private_original_artifacts_sha256"]
    pv1 = sha_file(os.path.join(PRIVATE, "audit", "frozen_public_v1", "PB_P1B_RESULTS.json"))
    pv2 = sha_file(os.path.join(PRIVATE, "audit", "frozen_public_v1", "CMJ_PBP1B_COMPARISON_TABLE.csv"))
    # 1000 original manifest digest
    names = sorted(f for f in os.listdir(FROZEN_SYSTEMS) if f.endswith(".json"))
    hh = []
    for n in names:
        hh.append((n, sha_file(os.path.join(FROZEN_SYSTEMS, n))))
    digest = hashlib.sha256("".join(f"{n}:{h}\n" for n, h in hh).encode()).hexdigest()
    ok = (csha == CONTRACT_SHA and contract.get("status") == "FROZEN_BEFORE_RESCORING"
          and pins_ok and pv1 == priv["frozen_public_v1_results"]
          and pv2 == priv["frozen_public_v1_csv"]
          and len(hh) == 1000 and digest == priv["frozen_1000_systems_manifest_digest_sha256"]
          and sha_file(FROZEN_RESULTS) == FROZEN_RESULTS_SHA
          and sha_file(FROZEN_CSV) == FROZEN_CSV_SHA)
    diary.check("contract_pins_and_original_historical_hashes_unchanged", ok,
                {"contract_sha256": csha, "pins_bad": bad, "original_systems": len(hh),
                 "original_manifest_digest": digest, "frozen_results_sha": sha_file(FROZEN_RESULTS),
                 "frozen_csv_sha": sha_file(FROZEN_CSV)})
    extra_checks["original_manifest_digest"] = digest
    extra_checks["original_systems_count"] = len(hh)


def independent_corrected_sobi(S, m):
    L = S["L"]
    def prep(U):
        rows = U.reshape(-1, L)
        rows = rows - rows.mean(axis=0, keepdims=True)
        N = rows.shape[0]
        C0 = (rows.T @ rows) / float(N)
        vals, vecs = np.linalg.eigh(0.5 * (C0 + C0.T))
        vals = np.maximum(vals, 1e-12)
        P = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
        Pinv = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
        Bs = []
        for h in I.HORIZONS:
            prev = U[:, :-h, :].reshape(-1, L)
            nxt = U[:, h:, :].reshape(-1, L)
            prev = prev - prev.mean(axis=0, keepdims=True)
            nxt = nxt - nxt.mean(axis=0, keepdims=True)
            Rh = (nxt.T @ prev) / float(prev.shape[0])
            Sh = 0.5 * (Rh + Rh.T)
            Bs.append(P @ Sh @ P)
        V, sweeps, rel = I.jacobi_joint(Bs)
        sig = np.stack([np.diag(V.T @ B @ V) for B in Bs], axis=0)
        return P, Pinv, V, sig, sweeps
    Px, Pinvx, Vx, Sx, swx = prep(S["ux"])
    Py, Pinvy, Vy, Sy, swy = prep(S["uy"])
    cost = np.sum((Sx[:, :, None] - Sy[:, None, :]) ** 2, axis=0)
    ri, ci = linear_sum_assignment(cost)
    assign = {int(i): int(j) for i, j in zip(ri, ci)}
    Vy_m = np.column_stack([Vy[:, assign[i]] for i in range(L)])
    Xa, Ya = S["anchors"][m]
    pxw = Vx.T @ (Px @ Xa.T)
    pyw = Vy_m.T @ (Py @ Ya.T)
    signs = np.where(np.sum(pxw * pyw, axis=1) >= 0.0, 1.0, -1.0)
    W = Pinvy @ (Vy_m @ (signs[:, None] * (Vx.T @ Px)))
    total_cost = float(np.sum([cost[i, assign[i]] for i in range(L)]))
    orth = float(max(np.max(np.abs(Vx.T @ Vx - np.eye(L))), np.max(np.abs(Vy.T @ Vy - np.eye(L)))))
    aux = {"cost": total_cost, "sweeps": int(max(swx, swy)), "orth": orth,
           "assign": [assign[i] for i in range(L)], "signs": signs.tolist()}
    return W, aux


def independent_correction_ops_condition10(S):
    L = S["L"]; T = 128; r = 0.5
    def bperm(d):
        b = np.zeros(L)
        for k in range(1, T):
            lam = 0.5 * ((r + d[:L]) ** k + (r - d[:L]) ** k)
            b += (T - k) * (2.0 * lam)
        return b / (T * (T - 1))
    out = {}
    for mod, O, scale, delta in ((0, S["Ox"], S["sx"], S["dx"]), (1, S["Oy"], S["sy"], S["dy"])):
        b = bperm(delta)
        D = np.diag(1.0 / scale); Di = np.diag(scale)
        ops = {}
        for h in I.HORIZONS:
            ops[h] = (1.0 / (1.0 + float(S["sigma"]) ** 2)) * (D @ O @ np.diag(b) @ O.T @ Di)
        out[mod] = ops
    return out[0], out[1]


def independent_scores(S, W, m, opx, opy, hs, popx, popy):
    Xa, Ya = S["anchors"][m]
    M = S["eval_x"] @ W.T
    Yn = S["eval_y"]
    Mn = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    Ynorm = Yn / np.maximum(np.linalg.norm(Yn, axis=1, keepdims=True), 1e-12)
    Ssim = Mn @ Ynorm.T
    dg = np.diag(Ssim)
    ranks = 1 + np.count_nonzero(Ssim > dg[:, None], axis=1)
    out = {
        "recall_at_1": float(np.mean(ranks == 1)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "mrr": float(np.mean(1.0 / ranks)),
        "shared_reconstruction_error": float(
            np.linalg.norm(S["xsig"] @ W.T - S["ysig"]) / (np.linalg.norm(S["ysig"]) + 1e-12)),
        "anchor_residual_mse": float(np.sum((Xa @ W.T - Ya) ** 2) / m),
        "operator_commutator_residual_arm": float(
            sum(np.sum((opy[h] @ W - W @ opx[h]) ** 2) for h in hs) / len(hs)) if (opx is not None and opy is not None and hs) else None,
        "operator_commutator_residual_population": float(
            sum(np.sum((popy[h] @ W - W @ popx[h]) ** 2) for h in I.HORIZONS) / len(I.HORIZONS)),
    }
    K0 = I.K0_matrix(Xa.T, Ya.T, popx, popy, I.HORIZONS, 1.0)
    dgK = I.diag_matrix(K0)
    out.update(dgK)
    return out


def independent_W(S, arm, m, popx, popy, W_L):
    Xa, Ya = S["anchors"][m]; Xc = Xa.T; Yc = Ya.T
    if arm == "A":
        return I.ridge_platonic(Xa, Ya, S["feat_mx"], S["feat_my"], 1e-3)[0]
    if arm == "B":
        return I.solve_linear(Xc, Yc, None, None, None, 0.0, I.GAMMA)
    if arm == "C":
        return I.procrustes(Xa, Ya)
    if arm == "D":
        return I.solve_linear(Xc, Yc, S["ops_D_x"], S["ops_D_y"], [1], 1.0, I.GAMMA)
    if arm == "E":
        return I.solve_linear(Xc, Yc, S["ops_E_x"], S["ops_E_y"], I.HORIZONS, 1.0, I.GAMMA)
    if arm == "F":
        return I.solve_linear(Xc, Yc, S["ops_F_x"], S["ops_F_y"], [2], 1.0, I.GAMMA)
    if arm == "G":
        return I.solve_linear(Xc, Yc, S["ops_G_x"], S["ops_G_y"], I.HORIZONS, 1.0, I.GAMMA)
    if arm == "H":
        return I.solve_linear(Xc, Yc, S["ops_H_x"], S["ops_H_y"], I.HORIZONS, 1.0, I.GAMMA)
    if arm == "I":
        return I.solve_linear(Xc, Yc, S["ops_I_x"], S["ops_I_y"], I.HORIZONS, 1.0, I.GAMMA)
    if arm == "J":
        return I.solve_linear(Xc, Yc, popx, popy, I.HORIZONS, 1.0, I.GAMMA)
    if arm == "K":
        return I.spectral_align(S, Xa, Ya)[0]
    if arm == "L":
        return W_L
    raise ValueError(arm)


def independent_synthetic_and_formula(diary):
    # SOBI exact synthetic nonidentity whitening
    rng = np.random.default_rng(7)
    L = 6; T = 256; n = 8; rho = np.array([0.1, 0.25, 0.4, 0.55, 0.7, 0.85])
    z = np.empty((n, T, L)); z[:, 0, :] = rng.standard_normal((n, L))
    for t in range(1, T):
        z[:, t, :] = rho[None, :] * z[:, t - 1, :] + np.sqrt(1 - rho ** 2)[None, :] * rng.standard_normal((n, L))
    Ax = rng.standard_normal((L, L)) @ np.diag(np.linspace(0.5, 2.0, L)) @ rng.standard_normal((L, L)).T
    Ay = rng.standard_normal((L, L)) @ np.diag(np.linspace(0.7, 1.8, L))
    Wtrue = Ay @ np.linalg.inv(Ax)
    X = z @ Ax.T; Y = z @ Ay.T
    za = rng.standard_normal((32, L)); Xa = za @ Ax.T; Ya = za @ Ay.T
    ze = rng.standard_normal((100, L)); xe = ze @ Ax.T; ye = ze @ Ay.T
    def prep(U):
        rows = U.reshape(-1, L); rows = rows - rows.mean(0, keepdims=True); N = rows.shape[0]
        C0 = rows.T @ rows / N; vals, vecs = np.linalg.eigh(0.5 * (C0 + C0.T)); vals = np.maximum(vals, 1e-12)
        P = vecs @ np.diag(1 / np.sqrt(vals)) @ vecs.T; Pinv = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
        Bs = []
        for h in I.HORIZONS:
            prev = U[:, :-h, :].reshape(-1, L); nxt = U[:, h:, :].reshape(-1, L)
            prev = prev - prev.mean(0, keepdims=True); nxt = nxt - nxt.mean(0, keepdims=True)
            Rh = nxt.T @ prev / prev.shape[0]; Bs.append(P @ (0.5 * (Rh + Rh.T)) @ P)
        V, sw, rel = I.jacobi_joint(Bs)
        sig = np.stack([np.diag(V.T @ B @ V) for B in Bs], axis=0)
        return P, Pinv, V, sig
    Px, Pinvx, Vx, Sx = prep(X); Py, Pinvy, Vy, Sy = prep(Y)
    cost = np.sum((Sx[:, :, None] - Sy[:, None, :]) ** 2, axis=0)
    ri, ci = linear_sum_assignment(cost); assign = {int(i): int(j) for i, j in zip(ri, ci)}
    Vy_m = np.column_stack([Vy[:, assign[i]] for i in range(L)])
    Wold = Vy_m @ np.diag(np.where(np.sum((Vx.T @ Xa.T) * (Vy_m.T @ Ya.T), axis=1) >= 0, 1.0, -1.0)) @ Vx.T
    signs = np.where(np.sum((Vx.T @ Px @ Xa.T) * (Vy_m.T @ Py @ Ya.T), axis=1) >= 0, 1.0, -1.0)
    Wnew = Pinvy @ Vy_m @ np.diag(signs) @ Vx.T @ Px
    diag_id = float(np.max(np.abs(Vy_m.T @ (Py @ (Wnew @ xe.T)) - signs[:, None] * (Vx.T @ (Px @ xe.T)))))
    syn_ok = (float(np.max(np.abs(Wnew - Wtrue))) <= 1e-8
              and float(np.linalg.norm(xe @ Wnew.T - ye) / np.linalg.norm(ye)) <= 1e-8
              and float(np.max(np.abs(Wold - Wtrue))) > 1e-2 and diag_id <= 1e-8)
    # condition10 ordered pair identity
    T = 128; r = 0.5; delta = np.linspace(0.02, 0.45, 16)
    formula = np.zeros_like(delta)
    for k in range(1, T):
        lam = 0.5 * ((r + delta) ** k + (r - delta) ** k)
        formula += (T - k) * (2.0 * lam)
    formula /= (T * (T - 1))
    direct = np.zeros_like(delta)
    for a in range(T):
        for b in range(T):
            if a != b:
                direct += 0.5 * ((r + delta) ** abs(a - b) + (r - delta) ** abs(a - b))
    direct /= (T * (T - 1))
    c10_err = float(np.max(np.abs(formula - direct)))
    diary.check("corrected_sobi_synthetic_and_condition10_identity",
                syn_ok and c10_err <= 1e-9,
                {"sobi_frozen_err": float(np.max(np.abs(Wold - Wtrue))),
                 "sobi_corrected_err": float(np.max(np.abs(Wnew - Wtrue))),
                 "sobi_corrected_eval_rel": float(np.linalg.norm(xe @ Wnew.T - ye) / np.linalg.norm(ye)),
                 "sobi_diag_identity_err": diag_id,
                 "cond10_identity_max_abs": c10_err, "bperm_min_max": [float(formula.min()), float(formula.max())]})


def replay_and_parity(diary):
    conds = I.CONDITION_M; seeds = I.SEEDS; draws = I.DRAWS
    # ---- complete parity / inventory over all 1000 pairs ----
    allowed_cells = 0; changed_cells = 0; unchanged_cells = 0; disallowed = []
    allowed_metric_cells = 0; allowed_est_cells = 0
    inv = collections.Counter(); changed_inv = collections.Counter()
    # storage for independent aggregate reconstruction
    data = {c: {str(m): {a: {k: [] for k in I.METRICS} for a in I.METHODS} for m in ms} for c, ms in conds.items()}
    op_err = {c: [] for c in conds}; sys_rss = {c: [] for c in conds}; sys_elapsed = {c: [] for c in conds}
    dsa_docs = {c: {str(m): [] for m in I.DSA_M} for c in I.DSA_CONDITIONS}
    lam_docs = {c: {str(m): [] for m in I.DSA_M} for c in I.LAMBDA_CONDITIONS}
    corrected_docs = {}  # for replay/aggregate maybe store only reps? keep aggregate arrays above
    for cond, ms in conds.items():
        for seed in seeds:
            for draw in range(draws):
                fn = f"{cond}_seed{seed}_draw{draw}.json"
                orig = load(os.path.join(FROZEN_SYSTEMS, fn))
                corr = load(os.path.join(CORRECTED_SYSTEMS, fn))
                if corr.get("correction_version") != "PB-P1B-R-v1" or corr.get("correction_contract_sha256") != CONTRACT_SHA:
                    disallowed.append(f"{fn}:metadata")
                # top-level keys
                for k in orig:
                    if k not in corr:
                        disallowed.append(f"{fn}:missing_top:{k}"); continue
                    if k == "results":
                        for m in ms:
                            ms_s = str(m)
                            if set(orig["results"][ms_s].keys()) != set(corr["results"].get(ms_s, {}).keys()):
                                disallowed.append(f"{fn}:m{m}:arm_keys")
                            for arm in I.METHODS:
                                o_md = orig["results"][ms_s][arm]
                                c_md = corr["results"].get(ms_s, {}).get(arm, {})
                                if set(o_md.keys()) != set(c_md.keys()):
                                    disallowed.append(f"{fn}:m{m}:{arm}:metric_keys")
                                for kk, vv in o_md.items():
                                    allowed = False; cat = None
                                    if arm == "L" and kk in L_AFFECTED:
                                        allowed = True; cat = "L_affected"
                                    if cond == "10_ar_temporal_permutation":
                                        if arm == "J" and kk in J_AFFECTED:
                                            allowed = True; cat = "C10_J_affected"
                                        elif arm not in ("J", "L") and kk == "operator_commutator_residual_population":
                                            allowed = True; cat = "C10_popres_nonJL"
                                    if kk not in c_md:
                                        disallowed.append(f"{fn}:m{m}:{arm}:{kk}:missing"); continue
                                    if allowed:
                                        allowed_cells += 1; allowed_metric_cells += 1; inv[cat] += 1
                                        cv = c_md[kk]
                                        if isinstance(cv, float) and not math.isfinite(cv):
                                            disallowed.append(f"{fn}:m{m}:{arm}:{kk}:nonfinite")
                                        if not exact_equal(vv, cv):
                                            changed_cells += 1; changed_inv[cat] += 1
                                    else:
                                        unchanged_cells += 1
                                        if not exact_equal(vv, c_md[kk]):
                                            disallowed.append(f"{fn}:m{m}:{arm}:{kk}:unexpected_change")
                    elif k == "operator_estimation_errors":
                        if cond == "10_ar_temporal_permutation":
                            if set(orig[k].keys()) != set(corr.get(k, {}).keys()):
                                disallowed.append(f"{fn}:est_keys")
                            for ek, ev in orig[k].items():
                                allowed_cells += 1; allowed_est_cells += 1; inv["C10_est_error_keys"] += 1
                                cv = corr[k].get(ek)
                                if cv is None or (isinstance(cv, float) and not math.isfinite(cv)):
                                    disallowed.append(f"{fn}:est:{ek}:missing_or_nonfinite")
                                if not exact_equal(ev, cv):
                                    changed_cells += 1; changed_inv["C10_est_error_keys"] += 1
                        else:
                            unchanged_cells += 1
                            if not exact_equal(orig[k], corr.get(k)):
                                disallowed.append(f"{fn}:est_unexpected_change")
                    else:
                        unchanged_cells += 1
                        if not exact_equal(orig[k], corr.get(k)):
                            disallowed.append(f"{fn}:top:{k}:unexpected_change")
                # allowed new top-level metadata keys only
                extra_top = set(corr.keys()) - set(orig.keys())
                if not extra_top.issubset(META_TOP_ALLOWED):
                    disallowed.append(f"{fn}:unexpected_top_keys:{sorted(extra_top - META_TOP_ALLOWED)}")
                # collect corrected data for independent aggregate reconstruction
                for m in ms:
                    ms_s = str(m)
                    for arm in I.METHODS:
                        for k in I.METRICS:
                            data[cond][ms_s][arm][k].append(corr["results"][ms_s][arm].get(k))
                op_err[cond].append(corr["operator_estimation_errors"])
                sys_rss[cond].append(corr.get("memory", {}).get("ru_maxrss_bytes"))
                sys_elapsed[cond].append(corr.get("elapsed_seconds", {}).get("total"))
                if cond in I.DSA_CONDITIONS:
                    for m in I.DSA_M:
                        dsa_docs[cond][str(m)].append(corr["dsa_controls"][str(m)])
                if cond in I.LAMBDA_CONDITIONS:
                    for m in I.DSA_M:
                        lam_docs[cond][str(m)].append(corr["lambda_grid"][str(m)])
    diary.check("complete_affected_inventory_and_unchanged_field_exact_parity",
                not disallowed and allowed_metric_cells == 22600 and allowed_est_cells == 6400,
                {"allowed_cells_checked": allowed_cells, "allowed_metric_cells": allowed_metric_cells,
                 "expected_metric_cells": 22600, "allowed_estimation_error_keys": allowed_est_cells,
                 "expected_estimation_error_keys": 6400,
                 "changed_allowed_cells": changed_cells, "unchanged_cells_checked": unchanged_cells,
                 "inventory_expected": dict(inv), "changed_by_category": dict(changed_inv),
                 "disallowed_count": len(disallowed), "disallowed": disallowed[:10]})
    extra_checks["parity_inventory"] = {"allowed_cells": allowed_cells,
                                        "allowed_metric_cells": allowed_metric_cells,
                                        "allowed_estimation_error_keys": allowed_est_cells,
                                        "changed_cells": changed_cells,
                                        "unchanged_cells": unchanged_cells,
                                        "inventory": dict(inv), "changed_inventory": dict(changed_inv)}
    # ---- representative corrected replay every condition/m ----
    replay_bad = []; replay_detail = []; max_sobi_parity = 0.0
    for cond, ms in conds.items():
        S = I.preprocess(I.generate_system(cond, 42, 0))
        corr = load(os.path.join(CORRECTED_SYSTEMS, f"{cond}_seed42_draw0.json"))
        is_c10 = cond == "10_ar_temporal_permutation"
        if is_c10:
            popx, popy = independent_correction_ops_condition10(S)
        else:
            popx, popy = S["ops_J_x"], S["ops_J_y"]
        cacheL = {}
        for m in ms:
            ms_s = str(m)
            W_L, auxL = independent_corrected_sobi(S, m)
            cacheL[int(m)] = (W_L, auxL)
            # verify SOBI diagnostic parity against frozen original fields (copied exact in corrected doc)
            ldoc = corr["results"][ms_s]["L"]
            orig = load(os.path.join(FROZEN_SYSTEMS, f"{cond}_seed42_draw0.json"))
            for fk, lv in (("sobi_assignment_cost", auxL["cost"]),
                           ("sobi_jacobi_sweeps", auxL["sweeps"]),
                           ("sobi_orthogonality_error", auxL["orth"])):
                if not close(ldoc[fk], lv):
                    replay_bad.append(f"{cond}:m{m}:L:{fk}:{ldoc[fk]}:{lv}")
                if fk == "sobi_jacobi_sweeps":
                    if int(ldoc[fk]) != int(lv): replay_bad.append(f"{cond}:m{m}:L:sweeps_exact")
                else:
                    max_sobi_parity = max(max_sobi_parity, abs(float(ldoc[fk]) - float(lv)))
                if not exact_equal(orig["results"][ms_s]["L"][fk], ldoc[fk]):
                    replay_bad.append(f"{cond}:m{m}:L:frozen_diag_changed:{fk}")
            if [int(x) for x in ldoc.get("sobi_matched_assignment", [])] != [int(x) for x in auxL["assign"]]:
                replay_bad.append(f"{cond}:m{m}:L:assignment")
            # corrected L metrics
            l_local = independent_scores(S, W_L, m, S["ops_G_x"], S["ops_G_y"], I.HORIZONS, popx, popy)
            for k in L_AFFECTED:
                if not close(ldoc[k], l_local[k]):
                    replay_bad.append(f"{cond}:m{m}:L:{k}:{ldoc[k]}:{l_local[k]}")
            if is_c10:
                W_J = independent_W(S, "J", m, popx, popy, W_L)
                j_local = independent_scores(S, W_J, m, popx, popy, I.HORIZONS, popx, popy)
                jdoc = corr["results"][ms_s]["J"]
                for k in J_AFFECTED:
                    if not close(jdoc[k], j_local[k]):
                        replay_bad.append(f"{cond}:m{m}:J:{k}:{jdoc[k]}:{j_local[k]}")
                for arm in I.METHODS:
                    W = W_J if arm == "J" else (W_L if arm == "L" else independent_W(S, arm, m, popx, popy, W_L))
                    popres = float(sum(np.sum((popy[h] @ W - W @ popx[h]) ** 2) for h in I.HORIZONS) / len(I.HORIZONS))
                    if not close(corr["results"][ms_s][arm]["operator_commutator_residual_population"], popres):
                        replay_bad.append(f"{cond}:m{m}:{arm}:popres")
                # estimation errors vs corrected population
                est = {}
                for fam, ox, oy in (("G_direct", S["ops_G_x"], S["ops_G_y"]),
                                    ("E_powered", S["ops_E_x"], S["ops_E_y"]),
                                    ("H_shuffled_direct", S["ops_H_x"], S["ops_H_y"]),
                                    ("I_random_conjugated", S["ops_I_x"], S["ops_I_y"])):
                    for h in I.HORIZONS:
                        for mod, ops, pops in (("x", ox, popx), ("y", oy, popy)):
                            Dd = ops[h] - pops[h]
                            ab = float(np.linalg.norm(Dd, "fro"))
                            rf = float(np.linalg.norm(pops[h], "fro"))
                            est[f"{fam}_{mod}_h{h}_abs"] = ab
                            est[f"{fam}_{mod}_h{h}_rel"] = float(ab / rf) if rf > 1e-12 else None
                if set(est.keys()) != set(corr["operator_estimation_errors"].keys()):
                    replay_bad.append(f"{cond}:m{m}:est_keys")
                for ek, ev in est.items():
                    if not close(corr["operator_estimation_errors"].get(ek), ev):
                        replay_bad.append(f"{cond}:m{m}:est:{ek}:{corr['operator_estimation_errors'].get(ek)}:{ev}")
        replay_detail.append({"condition": cond, "max_sobi_diag_parity_diff_so_far": max_sobi_parity})
    diary.check("representative_corrected_replay_every_condition_m",
                len(replay_bad) == 0,
                {"bad_count": len(replay_bad), "bad": replay_bad[:10],
                 "conditions": len(conds), "system_m_replayed": len(replay_detail),
                 "max_sobi_cost_orth_replay_parity_diff": max_sobi_parity})
    extra_checks["replay_sobi_parity_max_diff"] = max_sobi_parity
    return data, op_err, dsa_docs, lam_docs


def summarize_vals(vals, seeds_vals):
    arr = [None if v is None else (1.0 if isinstance(v, bool) and v else (0.0 if isinstance(v, bool) else float(v))) for v in vals]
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
        sv = [None if x is None else float(x) for x, s in zip(arr, seeds_vals) if s == seed and x is not None]
        out["per_seed_means"][str(seed)] = float(np.mean(sv)) if sv else None
    return out


def paired_diff_ind(vals_a, vals_b, seeds_vals, cid, m, mi, ci):
    pairs = []
    for a, b, s in zip(vals_a, vals_b, seeds_vals):
        fa = None if a is None else (1.0 if isinstance(a, bool) and a else (0.0 if isinstance(a, bool) else float(a)))
        fb = None if b is None else (1.0 if isinstance(b, bool) and b else (0.0 if isinstance(b, bool) else float(b)))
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
           "ci_bootstrap_draws": BOOT_B,
           "ci_bootstrap_seed_sequence": [BOOT_SEED, int(cid), int(m), int(mi), int(ci)],
           "per_seed_mean_diff": {}}
    for seed in I.SEEDS:
        sd = [x[0] for x in pairs if x[1] == seed]
        out["per_seed_mean_diff"][str(seed)] = float(np.mean(sd)) if sd else None
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([BOOT_SEED, int(cid), int(m), int(mi), int(ci)])))
    idx = rng.integers(0, n, size=(BOOT_B, n))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5], method="linear")
    out["ci95_low"] = float(lo); out["ci95_high"] = float(hi)
    return out


def compare_subset(got, exp, path, allowed_fn, diffs, allowed_changed):
    # exp=frozen, got=corrected
    if path and allowed_fn(path):
        if not exact_equal(exp, got):
            allowed_changed.add(path)
        return
    if isinstance(exp, dict):
        if not isinstance(got, dict):
            diffs.append(f"{path}:type"); return
        for k in exp:
            if k not in got:
                diffs.append(f"{path}/{k}:missing"); continue
            compare_subset(got[k], exp[k], path + "/" + str(k), allowed_fn, diffs, allowed_changed)
        for k in got:
            if k not in exp:
                p2 = path + "/" + str(k)
                if not allowed_fn(p2):
                    diffs.append(f"{p2}:unexpected_new_key")
    elif isinstance(exp, list):
        if not isinstance(got, list) or len(exp) != len(got):
            diffs.append(f"{path}:list"); return
        for i, (e, g) in enumerate(zip(exp, got)):
            compare_subset(g, e, path + f"/{i}", allowed_fn, diffs, allowed_changed)
    else:
        if not exact_equal(exp, got):
            diffs.append(f"{path}:{exp}!={got}")


def independent_aggregate_and_public_checks(diary, data, op_err, dsa_docs, lam_docs):
    conds = I.CONDITION_M
    seeds_vals = [seed for seed in I.SEEDS for _ in range(I.DRAWS)]
    pub = load(CORRECTED_RESULTS); frozen = load(FROZEN_RESULTS)
    # public metadata / contract
    meta_ok = (pub.get("schema") == "cmj-pbp1b-r-results-v1"
               and pub.get("correction_version") == "PB-P1B-R-v1"
               and pub.get("correction_contract_sha256") == CONTRACT_SHA
               and pub.get("protocol_sha256") == I.PROTOCOL_SHA
               and pub.get("private_system_files_read") == 1000
               and pub.get("metric_order") == I.METRICS
               and pub.get("primary_comparisons") == PAIR_LABELS)
    diary.check("corrected_public_metadata", meta_ok,
                {"schema": pub.get("schema"), "correction_version": pub.get("correction_version"),
                 "contract_sha": pub.get("correction_contract_sha256"), "files_read": pub.get("private_system_files_read")})
    # Compare frozen vs corrected public JSON allowing only contract-defined affected paths and metadata
    def allowed_public(path):
        p = path.strip("/").split("/") if path else []
        if len(p) == 1 and p[0] in PUBLIC_META_ALLOWED:
            return True
        if len(p) >= 3 and p[0] == "conditions" and p[2] == "operator_estimation_errors_summary" and p[1] == "10_ar_temporal_permutation":
            return True
        if len(p) >= 6 and p[0] == "conditions":
            cond = p[1]
            if p[2] == "results" and len(p) >= 4:
                ms = p[3]
                if p[4] == "summaries" and len(p) >= 7:
                    arm = p[5]; metric = p[6]
                    if arm == "L" and metric in L_AFFECTED:
                        return True
                    if cond == "10_ar_temporal_permutation" and arm == "J" and metric in J_AFFECTED:
                        return True
                    if cond == "10_ar_temporal_permutation" and metric == "operator_commutator_residual_population" and arm in I.METHODS:
                        return True
                if p[4] == "paired_differences" and len(p) >= 7:
                    label = p[5]; metric = p[6]
                    if label == "G-L" and metric in L_AFFECTED:
                        return True
                    if cond == "10_ar_temporal_permutation" and metric == "operator_commutator_residual_population" and label in PAIR_LABELS:
                        return True
            if p[2] == "operator_estimation_errors_summary" and cond == "10_ar_temporal_permutation":
                return True
        return False
    pub_diffs = []; allowed_changed = set()
    compare_subset(pub, frozen, "", allowed_public, pub_diffs, allowed_changed)
    # corrected condition10 est summary must have all 64 keys (frozen had only abs 32; rel additions are allowed)
    oe = pub["conditions"]["10_ar_temporal_permutation"]["operator_estimation_errors_summary"]
    fam = ("G_direct", "E_powered", "H_shuffled_direct", "I_random_conjugated")
    expected_oe_keys = {f"{f}_{m}_h{h}_{s}" for f in fam for m in ("x", "y") for h in I.HORIZONS for s in ("abs", "rel")}
    oe_ok = set(oe.keys()) == expected_oe_keys
    diary.check("corrected_public_affected_inventory_and_unaffected_exact_parity",
                not pub_diffs and oe_ok,
                {"allowed_paths_changed_count": len(allowed_changed),
                 "public_disallowed_diff_count": len(pub_diffs), "public_disallowed": pub_diffs[:10],
                 "cond10_est_keys_ok": oe_ok})
    extra_checks["public_allowed_changed_paths_count"] = len(allowed_changed)
    # Reconstruct all summaries/paired from corrected private docs
    agg_bad = []; paired_bad = []; dsa_bad = []; lam_bad = []
    sum_ok = 0; pair_ok = 0
    for cond, ms in conds.items():
        cid = I.CONDITION_CID[cond]
        pc = pub["conditions"][cond]
        pc_f = frozen["conditions"][cond]
        for m in ms:
            ms_s = str(m); pm = pc["results"][ms_s]; pmf = pc_f["results"][ms_s]
            for arm in I.METHODS:
                for k in I.METRICS:
                    sm = summarize_vals(data[cond][ms_s][arm][k], seeds_vals)
                    exp = pm["summaries"].get(arm, {}).get(k)
                    if (sm is None) != (exp is None):
                        agg_bad.append(f"{cond}:m{m}:{arm}:{k}:presence"); continue
                    if sm is not None:
                        for fld in ("n_systems", "n_missing", "mean", "std", "median", "min", "max", "sem"):
                            if not close(exp[fld], sm[fld]):
                                agg_bad.append(f"{cond}:m{m}:{arm}:{k}:{fld}")
                        for seed in I.SEEDS:
                            ev = exp["per_seed_means"].get(str(seed)); gv = sm["per_seed_means"].get(str(seed))
                            if (ev is None) != (gv is None) or (ev is not None and not close(ev, gv)):
                                agg_bad.append(f"{cond}:m{m}:{arm}:{k}:seed{seed}")
                        sum_ok += 1
            for ci, (aa, bb) in enumerate(PRIMARY_PAIRS):
                label = f"{aa}-{bb}"
                for mi, k in enumerate(I.METRICS):
                    pr = paired_diff_ind(data[cond][ms_s][aa][k], data[cond][ms_s][bb][k], seeds_vals, cid, m, mi, ci)
                    exp = pm.get("paired_differences", {}).get(label, {}).get(k)
                    if (pr is None) != (exp is None):
                        paired_bad.append(f"{cond}:m{m}:{label}:{k}:presence"); continue
                    if pr is not None:
                        for fld in ("n_pairs", "mean_diff", "std_diff", "sem_diff", "median_diff",
                                    "positive_count", "negative_count", "zero_count", "ci95_low", "ci95_high"):
                            if not close(exp[fld], pr[fld]):
                                paired_bad.append(f"{cond}:m{m}:{label}:{k}:{fld}")
                        for seed in I.SEEDS:
                            ev = exp["per_seed_mean_diff"].get(str(seed)); gv = pr["per_seed_mean_diff"].get(str(seed))
                            if (ev is None) != (gv is None) or (ev is not None and not close(ev, gv)):
                                paired_bad.append(f"{cond}:m{m}:{label}:{k}:seed_diff{seed}")
                        pair_ok += 1
            if cond in I.DSA_CONDITIONS and m in I.DSA_M:
                for tag in ("powered", "direct", "delay_block"):
                    dd = [x[tag] for x in dsa_docs[cond][ms_s]]
                    for k in I.METRICS:
                        sm = summarize_vals([x["metrics"].get(k) for x in dd], seeds_vals)
                        exp = pm["dsa_controls"][tag]["metrics_summaries"].get(k)
                        if (sm is None) != (exp is None):
                            dsa_bad.append(f"{cond}:m{m}:{tag}:{k}:presence"); continue
                        if sm is not None:
                            for fld in ("n_systems", "mean", "std", "median", "min", "max", "sem"):
                                if not close(exp[fld], sm[fld]):
                                    dsa_bad.append(f"{cond}:m{m}:{tag}:{k}:{fld}")
                if pm.get("dsa_controls") != pmf.get("dsa_controls"):
                    dsa_bad.append(f"{cond}:m{m}:dsa_changed_vs_frozen")
            if cond in I.LAMBDA_CONDITIONS and m in I.DSA_M:
                for arm in ("D", "E", "G"):
                    for lam in I.LAMBDA_VALUES:
                        lk = f"{lam:g}"
                        for k in I.METRICS:
                            sm = summarize_vals([x[arm][lk].get(k) for x in lam_docs[cond][ms_s]], seeds_vals)
                            exp = pm["lambda_grid"][arm][lk].get(k)
                            if (sm is None) != (exp is None):
                                lam_bad.append(f"{cond}:m{m}:{arm}:{lk}:{k}:presence"); continue
                            if sm is not None:
                                for fld in ("n_systems", "mean", "std", "median", "min", "max", "sem"):
                                    if not close(exp[fld], sm[fld]):
                                        lam_bad.append(f"{cond}:m{m}:{arm}:{lk}:{k}:{fld}")
                if pm.get("lambda_grid") != pmf.get("lambda_grid"):
                    lam_bad.append(f"{cond}:m{m}:lambda_changed_vs_frozen")
            # corrected condition10 est errors summary reconstruction
            if cond == "10_ar_temporal_permutation":
                for ek in ("G_direct_x_h1_abs", "G_direct_x_h1_rel", "H_shuffled_direct_x_h4_abs", "I_random_conjugated_y_h8_rel"):
                    vals = [x.get(ek) for x in op_err[cond]]
                    sm = summarize_vals(vals, seeds_vals)
                    exp = pc["operator_estimation_errors_summary"].get(ek)
                    if sm is None or exp is None:
                        agg_bad.append(f"cond10_est:{ek}:missing")
                    else:
                        if int(exp["n"]) != int(sm["n_systems"]):
                            agg_bad.append(f"cond10_est:{ek}:n")
                        for fld in ("mean", "std", "median", "min", "max", "sem"):
                            if not close(exp[fld], sm[fld]):
                                agg_bad.append(f"cond10_est:{ek}:{fld}")
    expected_summary_cells = sum(1 for c in conds for m in conds[c]
                                 for arm in I.METHODS for k in I.METRICS
                                 if pub["conditions"][c]["results"][str(m)]["summaries"].get(arm, {}).get(k) is not None)
    diary.check("corrected_aggregate_summaries_independent_reconstruction",
                not agg_bad and sum_ok == expected_summary_cells,
                {"summary_cells_reconstructed": sum_ok,
                 "expected_summary_cells": expected_summary_cells,
                 "bad_count": len(agg_bad), "bad": agg_bad[:8]})
    diary.check("corrected_paired_differences_10000_bootstrap_independent_reconstruction",
                not paired_bad,
                {"paired_comparisons_reconstructed": pair_ok, "bootstrap_draws": BOOT_B,
                 "bad_count": len(paired_bad), "bad": paired_bad[:8]})
    diary.check("corrected_DSA_lambda_grids_exact_frozen_parity",
                not dsa_bad and not lam_bad,
                {"dsa_bad": dsa_bad[:5], "lambda_bad": lam_bad[:5]})
    # CSV reconstruction + frozen-vs-corrected cell parity
    frozen_rows = list(csv.DictReader(open(FROZEN_CSV, encoding="utf-8", newline="")))
    corr_rows = list(csv.DictReader(open(CORRECTED_CSV, encoding="utf-8", newline="")))
    csv_bad = []; cell_changed = 0; cell_unchanged = 0; cell_disallowed = 0
    new_allowed_rows = []
    frozen_map = {(r["condition"], r["m"], r["arm"], r["metric"]): r for r in frozen_rows}
    corr_map = {(r["condition"], r["m"], r["arm"], r["metric"]): r for r in corr_rows}
    missing_keys = set(frozen_map) - set(corr_map)
    extra_keys = set(corr_map) - set(frozen_map)
    csv_ok = (len(missing_keys) == 0)
    if missing_keys:
        csv_bad.append(f"missing_rows:{sorted(missing_keys)[:5]}")
    def allowed_summary_cell(cond, arm, metric):
        return ((arm == "L" and metric in L_AFFECTED)
                or (cond == "10_ar_temporal_permutation" and arm == "J" and metric in J_AFFECTED)
                or (cond == "10_ar_temporal_permutation" and metric == "operator_commutator_residual_population" and arm in I.METHODS))
    # Validate corrected-CSV summary cells against corrected public JSON for every row.
    for key, cr in corr_map.items():
        cond, ms, arm, metric = key
        if arm not in I.METHODS:
            continue
        sm = pub["conditions"][cond]["results"][ms]["summaries"].get(arm, {}).get(metric)
        if sm is None:
            csv_bad.append(f"{key}:public_summary_missing"); continue
        for fld in ("n_systems", "n_missing", "mean", "std", "median", "min", "max", "sem"):
            if not close(float(cr[fld]), float(sm[fld])):
                csv_bad.append(f"{key}:public:{fld}")
        for seed in I.SEEDS:
            ev = sm["per_seed_means"].get(str(seed)); gv = cr[f"mean_seed_{seed}"]
            if ev is None:
                if gv not in ("", "None"): csv_bad.append(f"{key}:seed{seed}")
            elif not close(float(gv), float(ev)):
                csv_bad.append(f"{key}:seed{seed}")
        if arm == "G":
            for lab in PAIR_LABELS:
                pr = pub["conditions"][cond]["results"][ms].get("paired_differences", {}).get(lab, {}).get(metric)
                if pr is None:
                    continue
                pref = lab.replace("-", "_")
                for pk in ("n_pairs", "mean_diff", "std_diff", "sem_diff", "median_diff",
                           "positive_count", "negative_count", "zero_count", "ci95_low", "ci95_high"):
                    gv = cr[f"{pref}_{pk}"]; ev = pr.get(pk)
                    if ev is None:
                        if gv not in ("", "None"): csv_bad.append(f"{key}:{lab}:{pk}")
                    elif not close(float(gv), float(ev)):
                        csv_bad.append(f"{key}:{lab}:{pk}")
    # Extra rows allowed only for affected summaries (e.g., condition10 J condition_number newly finite).
    for key in extra_keys:
        cond, ms, arm, metric = key
        if allowed_summary_cell(cond, arm, metric):
            new_allowed_rows.append(key)
        else:
            csv_bad.append(f"{key}:unexpected_extra_row")
    # Frozen-vs-corrected cell parity for shared rows
    for key, fr in frozen_map.items():
        cr = corr_map.get(key)
        if cr is None:
            continue
        cond, ms, arm, metric = key
        if set(fr.keys()) != set(cr.keys()):
            csv_ok = False; csv_bad.append(f"{key}:cols"); continue
        allowed_summary = allowed_summary_cell(cond, arm, metric)
        for col in fr:
            if col in ("condition", "m", "arm", "metric"):
                if cr[col] != fr[col]: cell_disallowed += 1; csv_bad.append(f"{key}:{col}")
                continue
            allowed = False
            if col in ("n_systems", "n_missing", "mean", "std", "median", "min", "max", "sem") or col.startswith("mean_seed_"):
                allowed = allowed_summary
            elif arm == "G":
                pair_pref = None
                for lab in PAIR_LABELS:
                    pref = lab.replace("-", "_")
                    if col.startswith(pref + "_"):
                        pair_pref = lab; break
                if pair_pref is not None:
                    if pair_pref == "G-L" and metric in L_AFFECTED:
                        allowed = True
                    if cond == "10_ar_temporal_permutation" and metric == "operator_commutator_residual_population" and pair_pref in PAIR_LABELS:
                        allowed = True
            if allowed:
                if cr[col] != fr[col]:
                    cell_changed += 1
            else:
                cell_unchanged += 1
                if cr[col] != fr[col]:
                    cell_disallowed += 1; csv_bad.append(f"{key}:{col}:changed")
    diary.check("corrected_csv_reconstruction_and_unaffected_cell_parity",
                csv_ok and not csv_bad,
                {"frozen_rows": len(frozen_rows), "corrected_rows": len(corr_rows),
                 "allowed_new_rows": len(new_allowed_rows), "changed_allowed_cells": cell_changed,
                 "unchanged_cells": cell_unchanged, "disallowed_changed_cells": cell_disallowed,
                 "bad_count": len(csv_bad), "bad": csv_bad[:8]})
    extra_checks["csv_inventory"] = {"frozen_rows": len(frozen_rows), "corrected_rows": len(corr_rows),
                                     "allowed_new_rows": [list(x) for x in new_allowed_rows],
                                     "changed_allowed_cells": cell_changed,
                                     "unchanged_cells": cell_unchanged,
                                     "disallowed_changed_cells": cell_disallowed}


def main():
    t0 = time.time()
    diary = Diary()
    check_contract_and_history(diary)
    independent_synthetic_and_formula(diary)
    data, op_err, dsa_docs, lam_docs = replay_and_parity(diary)
    independent_aggregate_and_public_checks(diary, data, op_err, dsa_docs, lam_docs)
    status = "VERIFIED" if diary.n_fail == 0 else "FAILED"
    receipt = {
        "schema": "cmj-pbp1b-r-independent-verification-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": I.PROTOCOL_SHA,
        "correction_contract_sha256": CONTRACT_SHA,
        "status": status,
        "checks_total": len(diary.checks),
        "checks_passed": sum(1 for c in diary.checks if c["passed"]),
        "checks_failed": diary.n_fail,
        "elapsed_seconds": float(time.time() - t0),
        "verifier": "acmmm/paper_b/pbp1b/indep_verify_pbp1b_r.py",
        "no_production_imports": True,
        "tolerances": {"default_atol": 1e-8, "default_rtol": 1e-6,
                       "population_identity_atol": 1e-9,
                       "existing_iterative_qualifications_retained": True,
                       "no_tolerance_relaxation": True},
        "checks": diary.checks,
        "failure_details": [c for c in diary.checks if not c["passed"]],
        "extra_summaries": extra_checks,
    }
    for path in (RECEIPT, os.path.join(PRIVATE, "correction_r1", "CMJ_PBP1B_R_INDEPENDENT_VERIFICATION_RECEIPT.json")):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2); f.write("\n")
    print(json.dumps({"status": status, "checks_passed": receipt["checks_passed"],
                      "checks_failed": receipt["checks_failed"], "elapsed_seconds": receipt["elapsed_seconds"]}, indent=2))
    if diary.n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
