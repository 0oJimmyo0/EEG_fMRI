#!/usr/bin/env python3
"""PB-P1B-R targeted correction worker (SOBI L + condition10 population only).

Writes versioned corrected per-system records to a NEW private directory,
copying all unaffected fields exactly from frozen originals. Original frozen
systems are read-only and never overwritten. Resume-skips existing outputs.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp1b_core as C
import pbp1b_erratum_v1 as E

CONTRACT_PATH = os.path.join(HERE, "CMJ_PBP1B_R_CORRECTION_CONTRACT_FROZEN.json")
CONTRACT_SHA256 = "8f371e1211c084d370ed146cb864f2395f2ae3867577358995df2c319aed4d3b"
ORIGINAL_SYSTEMS = os.path.join(C.PRIVATE_ROOT, "systems")
CORRECTED_ROOT = os.path.join(C.PRIVATE_ROOT, "correction_r1")
CORRECTED_SYSTEMS = os.path.join(CORRECTED_ROOT, "systems")
AFFECTED_L_METRICS = [
    "recall_at_1", "recall_at_5", "mrr", "shared_reconstruction_error",
    "anchor_residual_mse", "operator_commutator_residual_arm",
    "operator_commutator_residual_population",
]
AFFECTED_J_METRICS = [
    "recall_at_1", "recall_at_5", "mrr", "shared_reconstruction_error",
    "anchor_residual_mse", "operator_commutator_residual_arm",
    "operator_commutator_residual_population", "identification_rank",
    "identification_nullity", "smallest_singular_value", "condition_number",
    "is_singular",
]


def verify_contract():
    if not os.path.isfile(CONTRACT_PATH):
        raise FileNotFoundError(CONTRACT_PATH)
    h = hashlib.sha256(open(CONTRACT_PATH, "rb").read()).hexdigest()
    if h != CONTRACT_SHA256:
        raise RuntimeError(f"PB-P1B-R contract hash mismatch {h}")
    d = json.load(open(CONTRACT_PATH, encoding="utf-8"))
    if d.get("status") != "FROZEN_BEFORE_RESCORING":
        raise RuntimeError("contract not frozen")
    return h


import hashlib


def affected_scores(S, W, b, m, op_arm_x, op_arm_y, hs, op_pop_x, op_pop_y):
    L = S["L"]; Xa, Ya = S["anchors_std"][int(m)]
    bb = np.zeros(L) if b is None else np.asarray(b, dtype=np.float64)
    M = S["eval_x_std"] @ W.T + bb[None, :]
    Yn = S["eval_y_std"]
    Mn = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    Ynorm = Yn / np.maximum(np.linalg.norm(Yn, axis=1, keepdims=True), 1e-12)
    SSim = Mn @ Ynorm.T
    dg = np.diag(SSim)
    ranks = 1 + np.count_nonzero(SSim > dg[:, None], axis=1)
    out = {
        "recall_at_1": float(np.mean(ranks == 1)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "mrr": float(np.mean(1.0 / ranks)),
        "shared_reconstruction_error": float(
            np.linalg.norm(S["x_sig_std"] @ W.T + bb[None, :] - S["y_sig_std"])
            / (np.linalg.norm(S["y_sig_std"]) + 1e-12)),
        "anchor_residual_mse": float(np.sum((Xa @ W.T + bb[None, :] - Ya) ** 2) / int(m)),
    }
    if op_arm_x is not None and op_arm_y is not None and hs:
        out["operator_commutator_residual_arm"] = float(
            sum(float(np.sum((op_arm_y[h] @ W - W @ op_arm_x[h]) ** 2)) for h in hs) / len(hs))
    else:
        out["operator_commutator_residual_arm"] = None
    out["operator_commutator_residual_population"] = float(
        sum(float(np.sum((op_pop_y[h] @ W - W @ op_pop_x[h]) ** 2)) for h in C.HORIZONS) / len(C.HORIZONS))
    return out


def corrected_sobi_system_cache(S):
    x = E.sobi_preprocess_corrected(S["unpaired_std_x"])
    y = E.sobi_preprocess_corrected(S["unpaired_std_y"])
    L = S["L"]
    Vx, Vy = x["V"], y["V"]
    Sx, Sy = x["sig"], y["sig"]
    cost = np.sum((Sx[:, :, None] - Sy[:, None, :]) ** 2, axis=0)
    ri, ci = linear_sum_assignment(cost)
    assign = {int(i): int(j) for i, j in zip(ri, ci)}
    Vy_m = np.column_stack([Vy[:, assign[i]] for i in range(L)])
    total_cost = float(sum(cost[i, assign[i]] for i in range(L)))
    orth = float(max(np.max(np.abs(Vx.T @ Vx - np.eye(L))),
                     np.max(np.abs(Vy.T @ Vy - np.eye(L)))))
    return {
        "x": x, "y": y, "Vx": Vx, "Vy": Vy, "Px": x["P"], "Py": y["P"],
        "Vy_m": Vy_m, "assign": assign, "total_cost": total_cost,
        "sweeps": int(max(x["sweeps"], y["sweeps"])), "orth": orth,
        "signs_by_m": {}, "W_by_m": {},
    }


def corrected_sobi_for_m(S, cache, Xa, Ya, m):
    L = S["L"]
    pxw = cache["Vx"].T @ (cache["Px"] @ Xa.T)
    pyw = cache["Vy_m"].T @ (cache["Py"] @ Ya.T)
    signs = np.where(np.sum(pxw * pyw, axis=1) >= 0.0, 1.0, -1.0)
    W = cache["y"]["Pinv"] @ (cache["Vy_m"] @ (signs[:, None] * (cache["Vx"].T @ cache["Px"])))
    cache["signs_by_m"][int(m)] = signs.tolist()
    cache["W_by_m"][int(m)] = W
    return W, signs


def corrected_pop_ops_condition10(S):
    out = {}
    for mod in (0, 1):
        d = {}
        for h in C.HORIZONS:
            d[h] = E.condition10_population_operator(S, mod, h)
        out[mod] = d
    return out[0], out[1]


def frozen_W_for_arm(S, arm, m, Xa, Ya, Xc, Yc, W_L):
    if arm == "A":
        return C.P1.fit_platonic_ridge(Xa, Ya, S["feature_mean_x_std"], S["feature_mean_y_std"], 1e-3)[0]
    if arm == "B":
        return C.P1.solve_alignment(Xc, Yc, None, None, None, 0.0, C.GAMMA)[0]
    if arm == "C":
        return C.P1.fit_procrustes(Xa, Ya)
    if arm == "D":
        return C.P1.solve_alignment(Xc, Yc, S["ops_D_x"], S["ops_D_y"], [1], 1.0, C.GAMMA)[0]
    if arm == "E":
        return C.P1.solve_alignment(Xc, Yc, S["ops_E_x"], S["ops_E_y"], C.HORIZONS, 1.0, C.GAMMA)[0]
    if arm == "F":
        return C.P1.solve_alignment(Xc, Yc, S["ops_F_x"], S["ops_F_y"], [2], 1.0, C.GAMMA)[0]
    if arm == "G":
        return C.P1.solve_alignment(Xc, Yc, S["ops_G_x"], S["ops_G_y"], C.HORIZONS, 1.0, C.GAMMA)[0]
    if arm == "H":
        return C.P1.solve_alignment(Xc, Yc, S["ops_H_x"], S["ops_H_y"], C.HORIZONS, 1.0, C.GAMMA)[0]
    if arm == "I":
        return C.P1.solve_alignment(Xc, Yc, S["ops_I_x"], S["ops_I_y"], C.HORIZONS, 1.0, C.GAMMA)[0]
    if arm == "K":
        return C.fit_spectral_alignment(S, Xa, Ya)[0]
    if arm == "L":
        return W_L
    raise ValueError(arm)


def correct_system(condition, seed, draw, out_dir, overwrite=False, allow_profile_seed=False,
                   contract_sha=None, original_dir=None):
    if not allow_profile_seed and seed not in C.SEEDS:
        raise ValueError("seed not in frozen seeds")
    cs = C.CONDITIONS[condition]
    orig_dir = original_dir or ORIGINAL_SYSTEMS
    orig_path = os.path.join(orig_dir, f"{condition}_seed{seed}_draw{draw}.json")
    if not os.path.isfile(orig_path):
        raise FileNotFoundError(orig_path)
    out_path = os.path.join(out_dir, f"{condition}_seed{seed}_draw{draw}.json")
    if os.path.isfile(out_path) and not overwrite:
        return {"skipped": True, "path": out_path}
    t0 = time.perf_counter()
    frozen = json.load(open(orig_path, encoding="utf-8"))
    base = C.make_base_system(condition, int(seed), int(draw))
    S = C.preprocess_system(base)
    new = copy.deepcopy(frozen)
    new["correction_version"] = "PB-P1B-R-v1"
    new["correction_contract_sha256"] = contract_sha
    # parity accumulators
    parity = {"sobi_cost_max_diff": 0.0, "sobi_sweeps_diff": 0, "sobi_orth_max_diff": 0.0,
              "sobi_assignment_match": True}
    cache = corrected_sobi_system_cache(S)
    is_c10 = condition == "10_ar_temporal_permutation"
    if is_c10:
        popx, popy = corrected_pop_ops_condition10(S)
        # recompute condition10 estimation errors vs corrected population operators
        est = {}
        for family, ox, oy in (("G_direct", S["ops_G_x"], S["ops_G_y"]),
                               ("E_powered", S["ops_E_x"], S["ops_E_y"]),
                               ("H_shuffled_direct", S["ops_H_x"], S["ops_H_y"]),
                               ("I_random_conjugated", S["ops_I_x"], S["ops_I_y"])):
            for h in C.HORIZONS:
                for mod, ops, pops in (("x", ox, popx), ("y", oy, popy)):
                    Dd = ops[h] - pops[h]
                    ab = float(np.linalg.norm(Dd, "fro"))
                    rf = float(np.linalg.norm(pops[h], "fro"))
                    est[f"{family}_{mod}_h{h}_abs"] = ab
                    est[f"{family}_{mod}_h{h}_rel"] = float(ab / rf) if rf > 1e-12 else None
        new["operator_estimation_errors"] = est
    else:
        popx, popy = S["ops_J_x"], S["ops_J_y"]
    for m in [int(x) for x in cs["m_values"]]:
        ms = str(m)
        Xa, Ya = S["anchors_std"][m]
        Xc, Yc = Xa.T, Ya.T
        # ---- Corrected SOBI L ----
        W_L, signs = corrected_sobi_for_m(S, cache, Xa, Ya, m)
        lm = new["results"][ms]["L"]
        # parity checks against frozen assignment/cost/sweeps/orth diagnostics
        parity["sobi_cost_max_diff"] = max(parity["sobi_cost_max_diff"],
                                           abs(float(lm["sobi_assignment_cost"]) - cache["total_cost"]))
        parity["sobi_sweeps_diff"] = max(parity["sobi_sweeps_diff"],
                                         abs(int(lm["sobi_jacobi_sweeps"]) - cache["sweeps"]))
        parity["sobi_orth_max_diff"] = max(parity["sobi_orth_max_diff"],
                                           abs(float(lm["sobi_orthogonality_error"]) - cache["orth"]))
        frozen_assign = lm.get("sobi_matched_assignment")
        if frozen_assign is not None:
            if [int(x) for x in frozen_assign] != [int(cache["assign"][i]) for i in range(S["L"])]:
                parity["sobi_assignment_match"] = False
        lfix = affected_scores(S, W_L, None, m, S["ops_G_x"], S["ops_G_y"], C.HORIZONS, popx, popy)
        for k in AFFECTED_L_METRICS:
            lm[k] = lfix[k]
        # ---- Condition-10 population correction for J and all-arm population residual ----
        if is_c10:
            # J corrected W and all J W-dependent + identification metrics
            W_J, _, _, _ = C.P1.solve_alignment(Xc, Yc, popx, popy, C.HORIZONS, 1.0, C.GAMMA)
            jfix = affected_scores(S, W_J, None, m, popx, popy, C.HORIZONS, popx, popy)
            K0 = C.K0_linear(Xc, popx, popy, C.HORIZONS, 1.0)
            diag = C.P1.identification_diagnostics(K0)
            jfix.update({"identification_rank": diag["identification_rank"],
                         "identification_nullity": diag["identification_nullity"],
                         "smallest_singular_value": diag["smallest_singular_value"],
                         "condition_number": diag["condition_number"],
                         "is_singular": diag["is_singular"]})
            jm = new["results"][ms]["J"]
            for k in AFFECTED_J_METRICS:
                jm[k] = jfix[k]
            # population residual for every arm A-L
            for arm in C.METHODS:
                if arm == "J":
                    continue  # already updated as part of jfix
                if arm == "L":
                    continue  # already updated using corrected L W above
                W = frozen_W_for_arm(S, arm, m, Xa, Ya, Xc, Yc, W_L)
                arm_m = new["results"][ms][arm]
                arm_m["operator_commutator_residual_population"] = float(
                    sum(float(np.sum((popy[h] @ W - W @ popx[h]) ** 2)) for h in C.HORIZONS) / len(C.HORIZONS))
    runtime = time.perf_counter() - t0
    new["correction_runtime_seconds"] = float(runtime)
    new["correction_parity"] = parity
    os.makedirs(out_dir, exist_ok=True)
    C.save_json_atomic(out_path, new)
    return {"skipped": False, "path": out_path, "runtime_seconds": float(runtime),
            "parity": parity}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--draw-start", type=int, default=0)
    ap.add_argument("--draw-end", type=int, default=C.DRAWS_PER_SEED)
    ap.add_argument("--out-dir", default=CORRECTED_SYSTEMS)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--allow-profile-seed", action="store_true")
    ap.add_argument("--original-dir", default=ORIGINAL_SYSTEMS)
    args = ap.parse_args()
    contract_sha = verify_contract()
    if args.condition not in C.CONDITIONS:
        raise SystemExit("unknown condition")
    t0 = time.perf_counter(); n = 0; maxcost = 0.0; maxorth = 0.0; sweepdiff = 0; assign_ok = True
    for d in range(args.draw_start, args.draw_end):
        r = correct_system(args.condition, args.seed, d, args.out_dir, overwrite=args.overwrite,
                           allow_profile_seed=args.allow_profile_seed, contract_sha=contract_sha,
                           original_dir=args.original_dir)
        n += 1
        if not r.get("skipped"):
            p = r["parity"]
            maxcost = max(maxcost, p["sobi_cost_max_diff"])
            maxorth = max(maxorth, p["sobi_orth_max_diff"])
            sweepdiff = max(sweepdiff, p["sobi_sweeps_diff"])
            assign_ok = assign_ok and p["sobi_assignment_match"]
            print(f"PBP1BR_DONE condition={args.condition} seed={args.seed} draw={d} "
                  f"runtime={r['runtime_seconds']:.3f}s", flush=True)
    print(f"PBP1BR_TASK_DONE condition={args.condition} seed={args.seed} n={n} "
          f"elapsed={time.perf_counter()-t0:.1f}s parity_cost_diff={maxcost} "
          f"parity_sweeps_diff={sweepdiff} parity_orth_diff={maxorth} assignment_match={assign_ok}", flush=True)


if __name__ == "__main__":
    main()
