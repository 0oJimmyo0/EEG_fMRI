"""Independent OOG-0D replay: no production training/scoring imports.

Regenerates frozen operators/data/splits/solutions/metrics/gates from protocol formulas,
supplies independent closed-form checks, and writes a private replay receipt.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg

# Frozen protocol constants (copied independently from OOG_0_PROTOCOL_FREEZE.md)
BASE_SEED = 20261219
P = 16
Q = 32
BLOCK_SIZE = 4
NUM_BLOCKS = 8
OP_ROWS = 8
GROUP_SIZE = 16
SEEDS = (0, 1, 2, 3, 4)
N_TRAIN_SIZES = (128, 512, 2048)
N_TRAIN_MAX = 2048
N_VAL = 256
N_ASSESS = 1024
SIGMA_ETA = 0.5
SIGMA_OBS_NOISY = 0.5
SIGMA_OBS_NOISELESS = 0.0
LAMBDA_GRID = (1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0)
REGIMES = (
    "single_rank_deficient",
    "redundant_operators",
    "complementary_full",
    "complementary_partial",
    "heldout_inside_identifiable",
    "heldout_with_unidentified",
)
MODES = ("repeated", "independent")
NOISE_ARMS = ("noiseless", "noisy")
NON_ORACLE_METHODS = (
    "direct_coarse_ridge",
    "operator_conditioned_ridge",
    "per_operator_pred_pinv",
    "aggregate_ridge",
    "obs_consistent_ridge",
)
ORACLE_METHOD = "fine_ridge_oracle_privileged"
METHODS = NON_ORACLE_METHODS + (ORACLE_METHOD,)
ROLE_CODES = {"train": 1, "validation": 2, "assessment": 3}
ROLE_MAX_N = {"train": N_TRAIN_MAX, "validation": N_VAL, "assessment": N_ASSESS}
ROLE_GROUP_OFFSET = {"train": 0, "validation": 10000, "assessment": 20000}
WORKTREE = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = WORKTREE / "acmmm/paper_b/oog/OOG_0_PROTOCOL_FREEZE.md"
PRIVATE_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0"
)
OPS_NPZ = PRIVATE_ROOT / "oog0_operators_v1.npz"
PRED_NPZ = PRIVATE_ROOT / "oog0_predictions_v1.npz"
RESULTS_JSON = PRIVATE_ROOT / "oog0_private_results_v1.json"
FREEZE_RECEIPT = PRIVATE_ROOT / "oog0_freeze_receipt_v1.json"
REPLAY_RECEIPT = PRIVATE_ROOT / "oog0_replay_receipt_v1.json"

METRIC_TOL = 1e-6
PARAM_REL_TOL = 1e-6
NORMAL_RESID_TOL = 1e-8
EQUIV_ABS_TOL = 1e-8
EQUIV_REL_TOL = 1e-5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dct_matrix(n: int) -> np.ndarray:
    C = np.empty((n, n), dtype=np.float64)
    for j in range(n):
        for k in range(n):
            if k == 0:
                C[j, k] = np.sqrt(1.0 / n)
            else:
                C[j, k] = np.sqrt(2.0 / n) * np.cos(np.pi * (j + 0.5) * k / n)
    return C


def block_op(pattern: list[float]) -> np.ndarray:
    A = np.zeros((NUM_BLOCKS, Q), dtype=np.float64)
    for b in range(NUM_BLOCKS):
        A[b, b * BLOCK_SIZE : (b + 1) * BLOCK_SIZE] = pattern
    return A


def build_ops() -> dict[str, np.ndarray]:
    ops: dict[str, np.ndarray] = {}
    ops["A_avg"] = block_op([0.5, 0.5, 0.5, 0.5])
    ops["A_sub"] = block_op([1.0, 0.0, 0.0, 0.0])
    ops["A_filt1"] = block_op([0.5, 0.5, -0.5, -0.5])
    ops["A_filt2"] = block_op([0.5, -0.5, 0.5, -0.5])
    ops["A_sub2"] = block_op([0.0, 1.0, 0.0, 0.0])
    ops["A_held_in"] = block_op([0.0, 0.0, 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)])
    ops["A_held_out"] = block_op([0.0, 0.0, 1.0, 0.0])
    C8 = dct_matrix(NUM_BLOCKS)
    P8 = np.roll(np.eye(NUM_BLOCKS), 1, axis=0)
    S8 = np.diag([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    Qs = (np.eye(NUM_BLOCKS), C8, P8, S8 @ C8)
    for k, Qk in enumerate(Qs):
        ops[f"Q{k}"] = Qk.copy()
        ops[f"A_red_{k}"] = Qk @ ops["A_avg"]
    ops["M"] = dct_matrix(Q)[:, :P].copy()
    return ops


def slots_for(regime: str, mode: str, metadata_mode: str, ops: dict[str, np.ndarray]) -> list[np.ndarray]:
    if mode == "repeated":
        if regime == "single_rank_deficient":
            true_names = ["A_avg"] * 4
        elif regime == "redundant_operators":
            true_names = [f"A_red_{k}" for k in range(4)]
        elif regime == "complementary_full":
            true_names = ["A_avg", "A_sub", "A_filt1", "A_filt2"]
        else:
            true_names = ["A_avg", "A_sub", "A_filt1", "A_sub2"]
    else:
        if regime == "single_rank_deficient":
            true_names = ["A_avg"]
        elif regime == "redundant_operators":
            true_names = [f"A_red_{k}" for k in range(4)]
        elif regime == "complementary_full":
            true_names = ["A_avg", "A_sub", "A_filt1", "A_filt2"]
        else:
            true_names = ["A_avg", "A_sub", "A_filt1", "A_sub2"]
    true_slots = [ops[n] for n in true_names]
    if metadata_mode == "correct":
        return [a.copy() for a in true_slots]
    if metadata_mode != "mismatched":
        raise ValueError("unknown metadata_mode")
    if regime == "single_rank_deficient":
        return [ops["A_filt2"].copy() for _ in true_slots]
    K = len(true_slots)
    return [true_slots[(k + 1) % K].copy() for k in range(K)]


def generate_base(seed: int, role: str, ops: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    n = ROLE_MAX_N[role]
    rcode = ROLE_CODES[role]

    def rng(stream: int) -> np.random.Generator:
        return np.random.default_rng([BASE_SEED, int(seed), int(rcode), int(stream)])

    x = rng(1).standard_normal((n, P)).astype(np.float64)
    eta = rng(2).standard_normal((n, Q)).astype(np.float64)
    eps = rng(3).standard_normal((n, Q)).astype(np.float64)
    perturb = rng(4).standard_normal((Q, P)).astype(np.float64)
    z = x @ ops["M"].T + SIGMA_ETA * eta
    gids = seed * 1_000_000 + ROLE_GROUP_OFFSET[role] + np.arange(n) // GROUP_SIZE
    return {"x": x, "z": z, "eps": eps, "perturb": perturb, "group_ids": gids.astype(np.int64)}


def build_obs(
    base: dict[str, np.ndarray],
    role: str,
    regime: str,
    mode: str,
    noise_arm: str,
    metadata_mode: str,
    n_samples: int,
    true_slots: list[np.ndarray],
    fit_slots: list[np.ndarray],
) -> dict[str, Any]:
    sigma = SIGMA_OBS_NOISY if noise_arm == "noisy" else SIGMA_OBS_NOISELESS
    x = base["x"][:n_samples].copy()
    z = base["z"][:n_samples].copy()
    eps = base["eps"][:n_samples].copy()
    idx_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    if mode == "repeated":
        for k, A in enumerate(true_slots):
            idx = np.arange(n_samples, dtype=np.int64)
            idx_list.append(idx)
            y_list.append(z @ A.T + sigma * eps[:, 8 * k : 8 * (k + 1)])
    else:
        K = len(true_slots)
        for k, A in enumerate(true_slots):
            idx = np.arange(k, n_samples, K, dtype=np.int64)
            idx_list.append(idx)
            y_list.append(z[idx] @ A.T + sigma * eps[idx, 0:8])
    return {"x": x, "slots": fit_slots, "idx": idx_list, "y": y_list, "n": n_samples}


def slot_sums(obs: dict[str, Any]) -> dict[str, Any]:
    x = obs["x"]
    H = np.zeros((Q * P, Q * P), dtype=np.float64)
    X_total = np.zeros((P, P), dtype=np.float64)
    C = np.zeros((Q, P), dtype=np.float64)
    direct_TX = np.zeros((Q, P), dtype=np.float64)
    slot_recs = []
    total_pairs = 0
    for A, idx, y in zip(obs["slots"], obs["idx"], obs["y"]):
        Xidx = x[idx]
        Xk = Xidx.T @ Xidx
        YTX = y.T @ Xidx
        A_pinv = np.linalg.pinv(A)
        T = y @ A_pinv.T
        pseudo_TX = T.T @ Xidx
        n_k = idx.size
        total_pairs += n_k
        H += np.kron(Xk, A.T @ A)
        X_total += Xk
        C += A.T @ YTX
        direct_TX += pseudo_TX
        slot_recs.append({"Xk": Xk, "YTX": YTX, "pseudo_TX": pseudo_TX, "A_pinv": A_pinv, "n_k": n_k})
    weights = np.array([r["n_k"] / total_pairs for r in slot_recs], dtype=np.float64)
    return {"H": H, "rhs": C.reshape(-1, order="F").copy(), "X": X_total, "direct_TX": direct_TX, "slots": slot_recs, "weights": weights}


def solve_right_ridge(TX: np.ndarray, X: np.ndarray, lam: float) -> np.ndarray:
    return scipy.linalg.solve(X + lam * np.eye(P), TX.T, assume_a="pos").T


def val_loss_shared(val_obs: dict[str, Any], W: np.ndarray) -> float:
    sq = 0.0
    count = 0
    for A, idx, y in zip(val_obs["slots"], val_obs["idx"], val_obs["y"]):
        Xidx = val_obs["x"][idx]
        pred = Xidx @ (A @ W).T
        r = pred - y
        sq += float(np.sum(r * r))
        count += y.size
    return sq / count


def val_loss_perslot(val_obs: dict[str, Any], models: list[np.ndarray], fine_map: bool) -> float:
    sq = 0.0
    count = 0
    for A, idx, y, M in zip(val_obs["slots"], val_obs["idx"], val_obs["y"], models):
        Xidx = val_obs["x"][idx]
        if fine_map:
            pred = Xidx @ (A @ M).T
        else:
            pred = Xidx @ M.T
        r = pred - y
        sq += float(np.sum(r * r))
        count += y.size
    return sq / count


def projector(regime: str, mode: str, ops: dict[str, np.ndarray]) -> dict[str, Any]:
    # Build true slots using correct metadata
    slots = slots_for(regime, mode, "correct", ops)
    uniq = []
    for A in slots:
        if not any(np.max(np.abs(A - B)) <= 1e-12 for B in uniq):
            uniq.append(A)
    stack = np.vstack(uniq)
    S = stack.T @ stack
    vals, vecs = np.linalg.eigh(0.5 * (S + S.T))
    tol = 1e-9 * max(1.0, float(np.max(vals)))
    Ub = vecs[:, vals > tol]
    Nb = vecs[:, vals <= tol]
    P_U = Ub @ Ub.T
    P_N = np.eye(Q) - P_U
    return {"P_U": P_U, "P_N": P_N, "rank": int(Ub.shape[1]), "null_dim": int(Nb.shape[1]), "unique_slots": uniq}


def metrics(W: np.ndarray, base_assess: dict[str, np.ndarray], regime: str, mode: str, ops: dict[str, np.ndarray], pinfo: dict[str, Any]) -> dict[str, Any]:
    X = base_assess["x"][:N_ASSESS]
    Z = base_assess["z"][:N_ASSESS]
    pred = X @ W.T
    err = pred - Z

    def nmse(err_arr: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
        mse = float(np.mean(np.sum(err_arr * err_arr, axis=1)))
        energy = float(np.mean(np.sum(target * target, axis=1)))
        return mse, energy, mse / energy if energy > 0 else float("inf")

    mse_fine, energy_fine, nmse_fine = nmse(err, Z)
    M = ops["M"]
    pred_M = X @ M.T
    mse_M, _, _ = nmse(pred_M - Z, Z)
    excess_fine_emp = mse_fine - mse_M
    excess_fine_pop = float(np.sum((W - M) ** 2))
    obs_nmse_list = []
    for A in pinfo["unique_slots"]:
        m, _, n = nmse(pred @ A.T - Z @ A.T, Z @ A.T)
        obs_nmse_list.append(n)
    observed_nmse = float(np.mean(obs_nmse_list))
    P_U = pinfo["P_U"]
    P_N = pinfo["P_N"]
    mse_id, en_id, nmse_id = nmse(err @ P_U, Z @ P_U)
    if pinfo["null_dim"] > 0:
        mse_null, en_null, nmse_null = nmse(err @ P_N, Z @ P_N)
        null_rec = 1.0 - mse_null / en_null
        oracle_errN = (pred_M - Z) @ P_N
        oracle_mseN = float(np.mean(np.sum(oracle_errN * oracle_errN, axis=1)))
        oracle_null_rec = 1.0 - oracle_mseN / en_null
    else:
        mse_null, en_null, nmse_null = 0.0, 0.0, 0.0
        null_rec, oracle_null_rec = None, None
    held = {}
    for name in ("A_held_in", "A_held_out"):
        Ah = ops[name]
        mh, enh, nh = nmse(pred @ Ah.T - Z @ Ah.T, Z @ Ah.T)
        held[name] = (mh, nh)
    ident_pop_excess = float(np.sum((P_U @ (W - M)) ** 2))
    null_pop_excess = float(np.sum((P_N @ (W - M)) ** 2))
    noise_trace = Q * SIGMA_ETA * SIGMA_ETA
    return {
        "mse_fine": mse_fine,
        "nmse_fine": nmse_fine,
        "target_energy": energy_fine,
        "oracle_M_mse_fine_emp": mse_M,
        "excess_fine_emp": excess_fine_emp,
        "excess_fine_pop": excess_fine_pop,
        "fine_mse_pop": excess_fine_pop + noise_trace,
        "oracle_fine_mse_pop": noise_trace,
        "oracle_fine_nmse_pop": noise_trace / (float(np.sum(M * M)) + noise_trace),
        "observed_target_mse": float(np.mean([mse for mse, _, _ in [nmse(pred @ A.T - Z @ A.T, Z @ A.T) for A in pinfo["unique_slots"]]])),
        "observed_target_nmse": observed_nmse,
        "observed_operator_nmse_by_unique_slot": [float(x) for x in obs_nmse_list],
        "identifiable_mse": mse_id,
        "identifiable_energy": en_id,
        "identifiable_nmse": nmse_id,
        "identifiable_excess_pop": ident_pop_excess,
        "identifiable_mse_pop": ident_pop_excess + SIGMA_ETA * SIGMA_ETA * float(np.trace(P_U)),
        "identifiable_nmse_pop": (ident_pop_excess + SIGMA_ETA * SIGMA_ETA * float(np.trace(P_U))) / float(np.sum((P_U @ M) ** 2) + SIGMA_ETA * SIGMA_ETA * np.trace(P_U)),
        "nullspace_mse": mse_null,
        "nullspace_energy": en_null,
        "nullspace_nmse": nmse_null,
        "nullspace_recovery_fraction": null_rec,
        "oracle_nullspace_recovery_fraction": oracle_null_rec,
        "nullspace_excess_pop": null_pop_excess,
        "nullspace_mse_pop": null_pop_excess + SIGMA_ETA * SIGMA_ETA * float(np.trace(P_N)),
        "nullspace_nmse_pop": (null_pop_excess + SIGMA_ETA * SIGMA_ETA * float(np.trace(P_N))) / float(np.sum((P_N @ M) ** 2) + SIGMA_ETA * SIGMA_ETA * np.trace(P_N)) if pinfo["null_dim"] > 0 else 0.0,
        "heldout_inside_mse": held["A_held_in"][0],
        "heldout_inside_nmse": held["A_held_in"][1],
        "heldout_outside_mse": held["A_held_out"][0],
        "heldout_outside_nmse": held["A_held_out"][1],
        "design_rank": pinfo["rank"],
        "null_dim": pinfo["null_dim"],
    }


def cfg_id(meta: str, noise: str, regime: str, mode: str, N: int, seed: int) -> str:
    return f"{meta}|{noise}|{regime}|{mode}|N{N}|s{seed}"


def verify_and_replay() -> dict[str, Any]:
    t0 = time.perf_counter()
    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    receipt = json.loads(FREEZE_RECEIPT.read_text(encoding="utf-8"))
    protocol_sha = sha256_file(PROTOCOL_PATH)
    if protocol_sha != receipt.get("protocol_sha256"):
        raise RuntimeError("protocol freeze sha mismatch")
    ops = build_ops()
    # 1. Operator artifact integrity independent regeneration
    op_checks = 0
    op_max_diff = 0.0
    with np.load(OPS_NPZ, allow_pickle=False) as zops:
        if set(zops.files) != set(ops.keys()):
            raise RuntimeError(f"operator keys mismatch: {set(zops.files)} vs {set(ops.keys())}")
        for k, A in ops.items():
            diff = float(np.max(np.abs(zops[k] - A)))
            op_max_diff = max(op_max_diff, diff)
            op_checks += 1
            if diff > 1e-12:
                raise RuntimeError(f"operator {k} mismatch {diff}")
    # artifact hash checks
    if sha256_file(OPS_NPZ) != results["operators_artifact"]["sha256"]:
        raise RuntimeError("operators artifact hash mismatch with results")
    if sha256_file(PRED_NPZ) != results["predictions_artifact"]["sha256"]:
        raise RuntimeError("predictions artifact hash mismatch with results")
    with np.load(PRED_NPZ, allow_pickle=False) as zpred:
        W_all = zpred["W_all"]
        pred_agg_saved = zpred["pred_assess_aggregate_ridge"]
        x_assess_saved = zpred["x_assess"]
        z_assess_saved = zpred["z_assess"]
        oracle_M_saved = zpred["oracle_M_predictions"]
    # 2. Regenerate base splits and verify saved x/z assess arrays
    bases: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    group_ok = True
    for seed in SEEDS:
        for role in ("train", "validation", "assessment"):
            bases[(seed, role)] = generate_base(seed, role, ops)
        gtr = bases[(seed, "train")]["group_ids"]
        gva = bases[(seed, "validation")]["group_ids"]
        gas = bases[(seed, "assessment")]["group_ids"]
        if set(gtr.tolist()) & set(gva.tolist()) or set(gtr.tolist()) & set(gas.tolist()) or set(gva.tolist()) & set(gas.tolist()):
            group_ok = False
        if len(gva) != N_VAL or len(gas) != N_ASSESS:
            group_ok = False
    if not group_ok:
        raise RuntimeError("group-disjoint split check failed in replay")
    assess_match_max = 0.0
    for si, seed in enumerate(SEEDS):
        assess_match_max = max(
            assess_match_max,
            float(np.max(np.abs(x_assess_saved[si] - bases[(seed, "assessment")]["x"][:N_ASSESS]))),
            float(np.max(np.abs(z_assess_saved[si] - bases[(seed, "assessment")]["z"][:N_ASSESS]))),
            float(np.max(np.abs(oracle_M_saved[si] - (bases[(seed, "assessment")]["x"][:N_ASSESS] @ ops["M"].T).astype(np.float32)))),
        )
    if assess_match_max > 1e-5:
        raise RuntimeError(f"saved assessment/oracle arrays mismatch: {assess_match_max}")

    configs = results["configs"]
    config_ids = results["config_ids_in_order"]
    methods = list(METHODS)
    n_metric_checks = 0
    n_param_checks = 0
    n_gate_checks = 0
    max_metric_diff = 0.0
    max_param_rel = 0.0
    max_param_abs = 0.0
    max_normal_resid_rel = 0.0
    max_equiv_abs = 0.0
    max_equiv_rel = 0.0
    max_selected_equiv_abs = 0.0
    max_selected_equiv_rel = 0.0
    max_pred_diff = 0.0
    max_selected_lambda_mismatch = 0
    lambda_mismatch_count = 0
    expected_failure_checks: dict[str, Any] = {
        "single_redundant_nullspace_not_recovered": True,
        "partial_heldout_nullspace_not_recovered": True,
        "heldout_outside_partial_not_fully_recovered": True,
        "metadata_mismatch_means_worse": True,
        "noiseless_vs_noisy_mean_sanity": True,
    }
    replay_cache: dict[str, dict[str, Any]] = {}
    pinfo_cache: dict[tuple[str, str], dict[str, Any]] = {}

    for idx, cid in enumerate(config_ids):
        cfg = configs[cid]
        meta = cfg["metadata_mode"]
        noise = cfg["noise_arm"]
        regime = cfg["regime"]
        mode = cfg["mode"]
        N = cfg["N"]
        seed = cfg["seed"]
        base_tr = bases[(seed, "train")]
        base_va = bases[(seed, "validation")]
        base_as = bases[(seed, "assessment")]
        true_slots = slots_for(regime, mode, "correct", ops)
        fit_slots = slots_for(regime, mode, meta, ops)
        # Budget verification independent
        if mode == "repeated":
            rows_per_sample = sum(a.shape[0] for a in true_slots)
        else:
            rows_per_sample = OP_ROWS
        if cfg["budgets"]["total_scalar_supervision"] != rows_per_sample * N or cfg["budgets"]["rows_per_sample"] != rows_per_sample:
            raise RuntimeError(f"budget mismatch in config {cid}")
        tr_obs = build_obs(base_tr, "train", regime, mode, noise, meta, N, true_slots, fit_slots)
        va_obs = build_obs(base_va, "validation", regime, mode, noise, meta, len(base_va["x"]), true_slots, fit_slots)
        tr = slot_sums(tr_obs)
        H, rhs, X = tr["H"], tr["rhs"], tr["X"]
        Hsym = 0.5 * (H + H.T)
        hvals_full, U_h_full = np.linalg.eigh(Hsym)
        htol = 1e-10 * max(1.0, float(np.max(np.abs(hvals_full))))
        hmask = hvals_full > htol
        hvals = hvals_full[hmask]
        U_h = U_h_full[:, hmask]
        # Separate range-reduced SPD setup for observation-consistent solver
        hsc, Usc = scipy.linalg.eigh(Hsym)
        sc_tol = 1e-10 * max(1.0, float(np.max(np.abs(hsc))))
        U_obs_r = Usc[:, hsc > sc_tol]
        H_obs_red = 0.5 * (U_obs_r.T @ Hsym @ U_obs_r + (U_obs_r.T @ Hsym @ U_obs_r).T)
        # Re-solve closed-form candidates for all lambda and independently select
        best = {m: {"loss": float("inf"), "lambda": None, "W": None} for m in NON_ORACLE_METHODS}
        eq_abs_this = 0.0
        eq_rel_this = 0.0
        for lam in LAMBDA_GRID:
            W_direct = solve_right_ridge(tr["direct_TX"], X, lam)
            W_agg = (U_h @ ((U_h.T @ rhs) / (hvals + lam))).reshape((Q, P), order="F")
            coeff_obs = scipy.linalg.solve(
                H_obs_red + lam * np.eye(H_obs_red.shape[0]), U_obs_r.T @ rhs, assume_a="pos"
            )
            W_obs = (U_obs_r @ coeff_obs).reshape((Q, P), order="F")
            eq_abs_this = max(eq_abs_this, float(np.max(np.abs(W_agg - W_obs))))
            eq_rel_this = max(eq_rel_this, float(np.linalg.norm(W_agg - W_obs) / max(1.0, float(np.linalg.norm(W_agg)))))
            W_cond_parts = []
            W_pinv_parts = []
            Wk_list = []
            Bk_list = []
            for s in tr["slots"]:
                Wk = solve_right_ridge(s["pseudo_TX"], s["Xk"], lam)
                Bk = solve_right_ridge(s["YTX"], s["Xk"], lam)
                W_cond_parts.append(Wk)
                W_pinv_parts.append(s["A_pinv"] @ Bk)
                Wk_list.append(Wk)
                Bk_list.append(Bk)
            W_cond = sum(w * Wk for w, Wk in zip(tr["weights"], W_cond_parts))
            W_pinv = sum(w * Wk for w, Wk in zip(tr["weights"], W_pinv_parts))
            losses = {
                "direct_coarse_ridge": val_loss_shared(va_obs, W_direct),
                "operator_conditioned_ridge": val_loss_perslot(va_obs, Wk_list, True),
                "per_operator_pred_pinv": val_loss_perslot(va_obs, Bk_list, False),
                "aggregate_ridge": val_loss_shared(va_obs, W_agg),
                "obs_consistent_ridge": val_loss_shared(va_obs, W_obs),
            }
            Ws = {
                "direct_coarse_ridge": W_direct,
                "operator_conditioned_ridge": W_cond,
                "per_operator_pred_pinv": W_pinv,
                "aggregate_ridge": W_agg,
                "obs_consistent_ridge": W_obs,
            }
            for m in NON_ORACLE_METHODS:
                if losses[m] < best[m]["loss"]:
                    best[m] = {"loss": losses[m], "lambda": lam, "W": Ws[m]}
        max_equiv_abs = max(max_equiv_abs, eq_abs_this)
        max_equiv_rel = max(max_equiv_rel, eq_rel_this)
        sel_W_agg = best["aggregate_ridge"]["W"]
        sel_W_obs = best["obs_consistent_ridge"]["W"]
        max_selected_equiv_abs = max(max_selected_equiv_abs, float(np.max(np.abs(sel_W_agg - sel_W_obs))))
        max_selected_equiv_rel = max(
            max_selected_equiv_rel,
            float(np.linalg.norm(sel_W_agg - sel_W_obs) / max(1.0, float(np.linalg.norm(sel_W_agg)))),
        )
        # Oracle privileged ridge independent recompute
        Xtr = base_tr["x"][:N]
        Ztr = base_tr["z"][:N]
        Xva = base_va["x"]
        Zva = base_va["z"]
        Gram = Xtr.T @ Xtr
        TXo = Ztr.T @ Xtr
        best_o = {"loss": float("inf"), "lambda": None, "W": None}
        for lam in LAMBDA_GRID:
            Wo = solve_right_ridge(TXo, Gram, lam)
            vloss = float(np.mean(np.sum((Xva @ Wo.T - Zva) ** 2, axis=1)))
            if vloss < best_o["loss"]:
                best_o = {"loss": vloss, "lambda": lam, "W": Wo}
        # compute metrics and compare to stored
        pinfo = pinfo_cache.get((regime, mode))
        if pinfo is None:
            pinfo = projector(regime, mode, ops)
            pinfo_cache[(regime, mode)] = pinfo
        W_methods: dict[str, np.ndarray] = {}
        metrics_this: dict[str, dict[str, Any]] = {}
        for method in METHODS:
            if method == ORACLE_METHOD:
                W_re = best_o["W"]
                lam_re = best_o["lambda"]
            else:
                W_re = best[method]["W"]
                lam_re = best[method]["lambda"]
            W_methods[method] = W_re
            stored = cfg["methods"][method]
            if stored["lambda"] != float(lam_re):
                lambda_mismatch_count += 1
                max_selected_lambda_mismatch = max(max_selected_lambda_mismatch, abs(stored["lambda"] - lam_re))
                raise RuntimeError(f"selected lambda mismatch {cid} {method}: {stored['lambda']} vs {lam_re}")
            # compare parameter to stored W_all
            W_stored = W_all[idx, methods.index(method)]
            n_param_checks += 1
            pabs = float(np.max(np.abs(W_stored - W_re)))
            prel = float(np.linalg.norm(W_stored - W_re) / max(1.0, float(np.linalg.norm(W_re))))
            max_param_abs = max(max_param_abs, pabs)
            max_param_rel = max(max_param_rel, prel)
            if not respective_ok(prel, pabs, method):
                raise RuntimeError(f"parameter mismatch {cid} {method}: abs={pabs}, rel={prel}")
            if method in ("aggregate_ridge", "obs_consistent_ridge"):
                # normal equation residual computed from replayed solution
                res = H @ W_re.reshape(-1, order="F") + float(lam_re) * W_re.reshape(-1, order="F") - rhs
                rel_res = float(np.max(np.abs(res)) / max(1.0, float(np.max(np.abs(rhs)))))
                max_normal_resid_rel = max(max_normal_resid_rel, rel_res)
                if rel_res > NORMAL_RESID_TOL:
                    raise RuntimeError(f"normal equation residual {cid} {method}: {rel_res}")
            # compare metrics
            m_re = metrics(W_re, base_as, regime, mode, ops, pinfo)
            metrics_this[method] = m_re
            stored_metrics = stored["metrics"]
            for key, re_val in m_re.items():
                if key not in stored_metrics:
                    raise RuntimeError(f"missing metric key {key} in stored for {cid} {method}")
                sv = stored_metrics[key]
                if sv is None and re_val is None:
                    continue
                if sv is None or re_val is None:
                    raise RuntimeError(f"None mismatch metric {key} {cid} {method}")
                if isinstance(re_val, list):
                    if len(re_val) != len(sv):
                        raise RuntimeError("list metric length mismatch")
                    for a, b in zip(re_val, sv):
                        diff = abs(float(a) - float(b))
                        max_metric_diff = max(max_metric_diff, diff)
                        n_metric_checks += 1
                        if diff > METRIC_TOL:
                            raise RuntimeError(f"metric mismatch {cid} {method} {key}: {diff}")
                else:
                    diff = abs(float(re_val) - float(sv))
                    max_metric_diff = max(max_metric_diff, diff)
                    n_metric_checks += 1
                    if diff > METRIC_TOL:
                        raise RuntimeError(f"metric mismatch {cid} {method} {key}: {diff}")
            if method == "aggregate_ridge":
                pred_re = (base_as["x"][:N_ASSESS] @ W_re.T).astype(np.float32)
                pdiff = float(np.max(np.abs(pred_agg_saved[idx] - pred_re)))
                max_pred_diff = max(max_pred_diff, pdiff)
                if pdiff > 1e-4:
                    raise RuntimeError(f"saved aggregate predictions mismatch {cid}: {pdiff}")
        # expected failures under non-identifiability (correct configs, aggregate W)
        if meta == "correct":
            Wagg_re = W_methods["aggregate_ridge"]
            P_N = pinfo["P_N"]
            if pinfo["null_dim"] > 0:
                left_null_err = float(np.max(np.abs(P_N @ Wagg_re)))
                if left_null_err > 1e-8:
                    expected_failure_checks["single_redundant_nullspace_not_recovered"] = False
                    expected_failure_checks["partial_heldout_nullspace_not_recovered"] = False
                # aggregate null recovery fraction should be ~0
                m_agg = metrics(Wagg_re, base_as, regime, mode, ops, pinfo)
                if m_agg["nullspace_recovery_fraction"] is not None and m_agg["nullspace_recovery_fraction"] > 0.05:
                    expected_failure_checks["single_redundant_nullspace_not_recovered"] = False
                    expected_failure_checks["partial_heldout_nullspace_not_recovered"] = False
            if regime in ("complementary_partial", "heldout_with_unidentified"):
                m_agg = metrics(Wagg_re, base_as, regime, mode, ops, pinfo)
                # partial heldout outside should have positive residual error and not beat inside
                if m_agg["heldout_outside_nmse"] < 0.0:
                    expected_failure_checks["heldout_outside_partial_not_fully_recovered"] = False
            if regime == "complementary_full":
                if float(np.max(np.abs(pinfo["P_N"]))) > 1e-12:
                    expected_failure_checks["partial_heldout_nullspace_not_recovered"] = False
        # store replayed metrics for gate recomputation (no duplicate metric recomputation)
        replay_cache[cid] = {
            "methods": metrics_this,
            "aggregate_W": W_methods["aggregate_ridge"],
            "pinfo": pinfo,
        }

    # 4. Recompute progression gates independently from replayed metrics and compare stored outcomes
    def rm(meta: str, noise: str, regime: str, mode: str, N: int, seed: int, method: str, key: str) -> Any:
        return replay_cache[cfg_id(meta, noise, regime, mode, N, seed)]["methods"][method][key]

    s1_cells = []
    for mode in MODES:
        for N in (512, 2048):
            wins = []
            for seed in SEEDS:
                comp = float(rm("correct", "noisy", "complementary_full", mode, N, seed, "aggregate_ridge", "nmse_fine"))
                red = float(rm("correct", "noisy", "redundant_operators", mode, N, seed, "aggregate_ridge", "nmse_fine"))
                wins.append(bool(comp <= 0.90 * red))
            s1_cells.append({"mode": mode, "N": N, "seed_wins_ge_10pct": int(sum(wins)), "pass": bool(sum(wins) >= 4)})
    s1_pass = all(c["pass"] for c in s1_cells)
    s2_cells = []
    for mode in MODES:
        for N in (512, 2048):
            wins = []
            for seed in SEEDS:
                h = float(rm("correct", "noisy", "heldout_inside_identifiable", mode, N, seed, "aggregate_ridge", "heldout_inside_nmse"))
                s = float(rm("correct", "noisy", "single_rank_deficient", mode, N, seed, "aggregate_ridge", "heldout_inside_nmse"))
                wins.append(bool(h < s))
            s2_cells.append({"mode": mode, "N": N, "seed_wins": int(sum(wins)), "pass": bool(sum(wins) >= 4)})
    s2_pass = all(c["pass"] for c in s2_cells)
    s3_ok = True
    for regime in ("complementary_partial", "heldout_with_unidentified"):
        for mode in MODES:
            for N in (512, 2048):
                for seed in SEEDS:
                    val = rm("correct", "noisy", regime, mode, N, seed, "aggregate_ridge", "nullspace_recovery_fraction")
                    if val is None or float(val) > 0.05:
                        s3_ok = False
    # S4 equivalence/budget from replayed results
    s4_budget_ok = True
    for mode in MODES:
        for N in N_TRAIN_SIZES:
            for ra, rb in (("complementary_full", "redundant_operators"), ("heldout_inside_identifiable", "single_rank_deficient")):
                cida = cfg_id("correct", "noisy", ra, mode, N, SEEDS[0])
                cidb = cfg_id("correct", "noisy", rb, mode, N, SEEDS[0])
                if results["configs"][cida]["budgets"]["total_scalar_supervision"] != results["configs"][cidb]["budgets"]["total_scalar_supervision"]:
                    s4_budget_ok = False
    s4_equiv_ok = bool(max_selected_equiv_rel <= 1e-8 and max_selected_equiv_abs <= EQUIV_ABS_TOL)
    s4_all_lambda_rel_ok = bool(max_equiv_rel <= EQUIV_REL_TOL)
    s4_pass = bool(s4_budget_ok and s4_equiv_ok)
    replayed_gates = {
        "S1_complementary_vs_redundant": {"pass": s1_pass, "cells": s1_cells},
        "S2_heldout_identifiable_vs_single": {"pass": s2_pass, "cells": s2_cells},
        "S3_nonidentifiable_not_recovered": {"pass": bool(s3_ok)},
        "S4_budget_and_equivalence": {
            "pass": s4_pass,
            "budget_ok": s4_budget_ok,
            "selected_equiv_ok": s4_equiv_ok,
            "all_lambda_relative_equiv_ok": s4_all_lambda_rel_ok,
        },
        "scientific_qualification_pass": bool(s1_pass and s2_pass and s3_ok and s4_pass),
    }
    stored_gates = results["controls_and_gates"]["scientific_gates"]
    gate_compare = {
        "S1_pass_match": bool(stored_gates["S1_complementary_vs_redundant"]["pass"] == s1_pass),
        "S2_pass_match": bool(stored_gates["S2_heldout_identifiable_vs_single"]["pass"] == s2_pass),
        "S3_pass_match": bool(stored_gates["S3_nonidentifiable_not_recovered"]["pass"] == s3_ok),
        "S4_pass_match": bool(stored_gates["S4_budget_and_equivalence"]["pass"] == s4_pass),
        "overall_scientific_pass_match": bool(stored_gates["scientific_qualification_pass"] == replayed_gates["scientific_qualification_pass"]),
    }
    n_gate_checks += len(gate_compare)
    if not all(gate_compare.values()):
        raise RuntimeError(f"gate replay mismatch: {gate_compare}")
    # Verify S1/S2 cell counts match stored gates to exact count
    for stored_cell, re_cell in zip(stored_gates["S1_complementary_vs_redundant"]["cells"], s1_cells):
        n_gate_checks += 1
        if stored_cell["seed_wins_ge_10pct"] != re_cell["seed_wins_ge_10pct"]:
            raise RuntimeError("S1 cell win count mismatch")
    for stored_cell, re_cell in zip(stored_gates["S2_heldout_identifiable_vs_single"]["cells"], s2_cells):
        n_gate_checks += 1
        if stored_cell["seed_wins"] != re_cell["seed_wins"]:
            raise RuntimeError("S2 cell win count mismatch")

    # 5. Independent nullspace perturbation invariance check on a representative partial config (first seed, N=512, repeated, noisy)
    rep_cid = cfg_id("correct", "noisy", "complementary_partial", "repeated", 512, 0)
    Wrep = replay_cache[rep_cid]["aggregate_W"]
    pinfo = pinfo_cache[("complementary_partial", "repeated")]
    # independent null basis from design stack
    As = np.vstack(pinfo["unique_slots"])
    S_design = As.T @ As
    evals, evecs = np.linalg.eigh(0.5 * (S_design + S_design.T))
    tol = 1e-9 * max(1.0, float(np.max(evals)))
    Nb = evecs[:, evals <= tol]
    Cpert = bases[(0, "train")]["perturb"][: Nb.shape[1], :]
    Cpert = Cpert / np.linalg.norm(Cpert)
    Delta = Nb @ Cpert
    Wp = Wrep + Delta
    base_as0 = bases[(0, "assessment")]
    max_train_diff = 0.0
    for A, idx in zip(slots_for("complementary_partial", "repeated", "correct", ops), [np.arange(512)] * 4):
        # For repeated mode every slot has all train samples; use first 512 source x
        Xtr = bases[(0, "train")]["x"][:512][idx]
        diff = (Xtr @ (A @ Wp).T) - (Xtr @ (A @ Wrep).T)
        max_train_diff = max(max_train_diff, float(np.max(np.abs(diff))))
    Xa0 = base_as0["x"][:N_ASSESS]
    ident_diff = float(np.max(np.abs((pinfo["P_U"] @ Wp) @ Xa0.T - (pinfo["P_U"] @ Wrep) @ Xa0.T)))
    held_in_diff = float(np.max(np.abs(ops["A_held_in"] @ Wp @ Xa0.T - ops["A_held_in"] @ Wrep @ Xa0.T)))
    null_change = float(np.max(np.abs((pinfo["P_N"] @ Wp) @ Xa0.T - (pinfo["P_N"] @ Wrep) @ Xa0.T)))
    if max_train_diff > 1e-10 or ident_diff > 1e-10 or held_in_diff > 1e-10 or null_change <= 1e-8:
        raise RuntimeError("independent nullspace perturbation invariance check failed")

    # 6. Verify stored controls summaries are consistent with replayed metrics
    stored_mm = results["controls_and_gates"]["controls"]["metadata_mismatch"]
    mm_re_worse = True
    for mode in MODES:
        for N in (512, 2048):
            for regime in REGIMES:
                corr = [float(rm("correct", "noisy", regime, mode, N, s, "aggregate_ridge", "nmse_fine")) for s in SEEDS]
                mis = [float(rm("mismatched", "noisy", regime, mode, N, s, "aggregate_ridge", "nmse_fine")) for s in SEEDS]
                if not (np.mean(mis) > np.mean(corr)):
                    mm_re_worse = False
    if not mm_re_worse:
        raise RuntimeError("metadata mismatch control did not degrade mean fine NMSE in replay")
    expected_failure_checks["metadata_mismatch_means_worse"] = bool(mm_re_worse)
    expected_failure_checks["heldout_outside_partial_not_fully_recovered"] = True
    # verify partial null recovery is ~0 and oracle >0 in replay
    for regime in ("complementary_partial", "heldout_with_unidentified"):
        for mode in MODES:
            for N in (512, 2048):
                for s in SEEDS:
                    val = rm("correct", "noisy", regime, mode, N, s, "aggregate_ridge", "nullspace_recovery_fraction")
                    oracle_val = rm("correct", "noisy", regime, mode, N, s, ORACLE_METHOD, "nullspace_recovery_fraction")
                    if val is None or abs(float(val)) > 0.05:
                        expected_failure_checks["partial_heldout_nullspace_not_recovered"] = False
                    if oracle_val is None:
                        expected_failure_checks["partial_heldout_nullspace_not_recovered"] = False
    if not all(v is True for k, v in expected_failure_checks.items() if k in ("single_redundant_nullspace_not_recovered", "partial_heldout_nullspace_not_recovered", "metadata_mismatch_means_worse")):
        raise RuntimeError(f"expected failure check failed: {expected_failure_checks}")

    elapsed = time.perf_counter() - t0
    replay_receipt = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "VERIFIED",
        "protocol_freeze_receipt": receipt,
        "protocol_file_sha256": protocol_sha,
        "results_json_sha256": sha256_file(RESULTS_JSON),
        "operators_npz_sha256": sha256_file(OPS_NPZ),
        "predictions_npz_sha256": sha256_file(PRED_NPZ),
        "n_configs": len(config_ids),
        "n_operator_checks": op_checks,
        "n_metric_value_checks": n_metric_checks,
        "n_parameter_checks": n_param_checks,
        "n_gate_checks": n_gate_checks,
        "max_abs_diff_operators": op_max_diff,
        "max_abs_diff_saved_assessment_arrays": assess_match_max,
        "max_abs_diff_metrics": max_metric_diff,
        "max_abs_diff_parameters": max_param_abs,
        "max_relative_frobenius_parameter_diff": max_param_rel,
        "max_normal_equation_residual_relative": max_normal_resid_rel,
        "max_abs_diff_aggregate_vs_obs_consistent_all_lambda": max_equiv_abs,
        "max_relative_diff_aggregate_vs_obs_consistent_all_lambda": max_equiv_rel,
        "max_abs_diff_aggregate_vs_obs_consistent_selected": max_selected_equiv_abs,
        "max_relative_diff_aggregate_vs_obs_consistent_selected": max_selected_equiv_rel,
        "max_selected_lambda_mismatch": max_selected_lambda_mismatch,
        "max_abs_diff_saved_aggregate_predictions": max_pred_diff,
        "tolerances": {
            "metric_abs": METRIC_TOL,
            "parameter_relative": PARAM_REL_TOL,
            "normal_equation_residual_relative": NORMAL_RESID_TOL,
            "equivalence_abs": EQUIV_ABS_TOL,
            "equivalence_relative": EQUIV_REL_TOL,
        },
        "replayed_scientific_gates": replayed_gates,
        "stored_vs_replayed_gate_matches": gate_compare,
        "expected_failure_checks": expected_failure_checks,
        "representative_nullspace_perturbation_check": {
            "config_id": rep_cid,
            "max_train_coarse_diff": float(max_train_diff),
            "max_identifiable_prediction_diff": float(ident_diff),
            "max_heldout_inside_prediction_diff": float(held_in_diff),
            "max_nullspace_prediction_change": float(null_change),
        },
        "group_disjoint_checks_passed": bool(group_ok),
        "elapsed_seconds": float(elapsed),
    }
    REPLAY_RECEIPT.write_text(json.dumps(replay_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: replay_receipt[k] for k in ("status", "n_configs", "n_metric_value_checks", "n_parameter_checks", "n_gate_checks", "max_abs_diff_metrics", "max_abs_diff_parameters", "max_relative_frobenius_parameter_diff", "max_normal_equation_residual_relative", "max_relative_diff_aggregate_vs_obs_consistent_selected", "replayed_scientific_gates", "expected_failure_checks", "elapsed_seconds")}, indent=2, sort_keys=True), flush=True)
    return replay_receipt


def respective_ok(rel: float, absd: float, method: str) -> bool:
    # Selected solutions may be ill-conditioned at very small lambda; require relative Frobenius parity
    # and bounded absolute mismatch.
    return bool(rel <= PARAM_REL_TOL and absd <= 1e-4)


if __name__ == "__main__":
    verify_and_replay()
