"""CMST-0V independent replay (no production cmst0v scoring imports).

Regenerates/verifies frozen original H1/H2 operators from protocol formulas,
independently replays Task A exact support bounds and applicable small fixtures,
independently re-executes the frozen Task B search and verifies every stored witness,
checks erratum ordering/decision mapping/resources, and writes a private replay receipt.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import resource
import subprocess
import time
import traceback
from datetime import datetime, timezone
from itertools import combinations, product
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# Frozen constants from CMST-0V protocol / historical CMST-0 inputs
BASE_SEED = 20261221
PARAM_SEED = 20261222
SEEDS = tuple(range(30000, 30030))
SMALL_SEEDS = tuple(range(31000, 31008))
SCENARIOS = ("informative_view1_better", "reversed_view2_better", "no_signal")
PRIMARY_SCENARIO = "informative_view1_better"
PRIMARY_CONDITION = "partial_train_partial_test"
PRIMARY_BLOCK_SIZE = 2
INIT_SEED = 20261223
N_INITS = 16
MAX_SWEEPS = 3
T = 8
R_LATENT = 6
D_VIEW = 12
N_GROUPS = 24
GROUP_SIZE = 4
N_OBS = 96
N_TRAIN_OBS = 64
N_TEST_OBS = 32
RIDGE_LAMBDA = 1.0
GROUP_WEIGHT = 0.7
OBS_WEIGHT = 0.7
TASK_ALPHA = 1.5
SCENARIO_SIGMAS = {
    "informative_view1_better": (0.30, 1.50),
    "reversed_view2_better": (1.50, 0.30),
    "no_signal": (0.90, 0.90),
}
ALG_TOL = 1e-10
PARITY_TOL = 1e-7
CONSTRAINT_TOL = 1e-9
ENUM_TOL = 1e-9
CERT_EPS = 1e-9
SIGN_EPS = 1e-12
SWAP_TOL = 1e-12
REPLAY_NUM_TOL = 1e-9
REPLAY_OP_TOL = 1e-9
CPU_CAP_CORE_HOURS = 1.0
STORAGE_CAP_BYTES = 100_000_000
EXPECTED_PARAM_HASHES = {
    "L1": "1de214ff97a6c3f3e173a94699bae051845e3ecccb45428a7ec75fdd52f8c67e",
    "L2": "3253889666dfd3d2e9e42889373e008fa08688c45d0272e2fe751cdb955a34df",
    "B": "82edff2c3eaaa3644087d0fa712b14f1db67f11b06a2005093b42df7f0d5ee47",
    "bias": "9fdda94498e9b49c6bbeec11acce5d56a497f6303b172cc676122c87f054af7a",
}
EXPECTED_HIST_HASHES = {
    "cmst0_private_results_v1.json": "182b722c146828db586a4cd4f5e48297044f461181747cdb5d1562b3440baeda",
    "cmst0_private_arrays_v1.npz": "f52eed1412c95dcf8773eded6819b804aef1e3ea8485fa4e4379c7b65c2c7eea",
    "cmst0_public_summary_v1.json": "39947bac03a66ffb9af4fe8b351449371d900dfc09ecce4309b41650cf317c22",
    "cmst0_resource_receipt_v1.json": "4a28a0763290651aabc857d962e136c28e233cda49780c03a63e1fd8b0c71c13",
}
CMST0_FROZEN_DECISION = "TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE"
FINAL_DECISIONS = (
    "FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED",
    "RELAXATION FAILURE ESTABLISHED IN EXACT TEST-ONLY CASES",
    "MIXED OR UNRESOLVED FAILURE MECHANISM",
)
WORKTREE = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = WORKTREE / "acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md"
HIST_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0"
)
PRIVATE_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0v"
)
FREEZE_RECEIPT = PRIVATE_ROOT / "cmst0v_freeze_receipt_v1.json"
RESULTS_JSON = PRIVATE_ROOT / "cmst0v_private_results_v1.json"
PUBLIC_SUMMARY = PRIVATE_ROOT / "cmst0v_public_summary_v1.json"
WITNESS_NPZ = PRIVATE_ROOT / "cmst0v_witnesses_v1.npz"
RESOURCE_RECEIPT = PRIVATE_ROOT / "cmst0v_resource_receipt_v1.json"
REPLAY_RECEIPT = PRIVATE_ROOT / "cmst0v_replay_receipt_v1.json"
HIST_RESULTS = HIST_ROOT / "cmst0_private_results_v1.json"
HIST_NPZ = HIST_ROOT / "cmst0_private_arrays_v1.npz"
HIST_PUBLIC = HIST_ROOT / "cmst0_public_summary_v1.json"
HIST_RESOURCE = HIST_ROOT / "cmst0_resource_receipt_v1.json"
CORE_SOURCE = WORKTREE / "acmmm/cmst/cmst0v_core.py"
RUNNER_SOURCE = WORKTREE / "acmmm/cmst/cmst0v_runner.py"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def source_import_guard() -> dict[str, Any]:
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    bad = [m for m in imports if m == "acmmm" or m.startswith("acmmm.") or m == "cmst0v_core" or m == "cmst0v_runner"]
    return {"imports": sorted(set(imports)), "production_imports_found": sorted(set(bad)), "passed": len(bad) == 0}


# ---------------------------------------------------------------------------
# Independent operators/data regeneration (feature-only; no labels)
# ---------------------------------------------------------------------------

def generate_parameters() -> dict[str, Any]:
    rng = np.random.default_rng(PARAM_SEED)
    raw1 = rng.standard_normal((D_VIEW, R_LATENT))
    Q1, _ = np.linalg.qr(raw1)
    L1 = np.asarray(Q1[:, :R_LATENT], dtype=np.float64)
    raw2 = rng.standard_normal((D_VIEW, R_LATENT))
    Q2, _ = np.linalg.qr(raw2)
    L2 = np.asarray(Q2[:, :R_LATENT], dtype=np.float64)
    rawB = rng.standard_normal((T, R_LATENT))
    B = np.asarray(rawB / np.linalg.norm(rawB, axis=1, keepdims=True), dtype=np.float64)
    bias = np.asarray(0.2 * rng.standard_normal(T), dtype=np.float64)
    hashes = {k: array_sha256(v) for k, v in {"L1": L1, "L2": L2, "B": B, "bias": bias}.items()}
    return {"L1": L1, "L2": L2, "B": B, "bias": bias, "sha256": hashes}


def generate_feature_data(seed: int, scenario: str, params: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    def stream(code: int) -> np.random.Generator:
        return np.random.default_rng([BASE_SEED, int(seed), int(code)])

    U_g = stream(10).standard_normal((N_GROUPS, R_LATENT)).astype(np.float64)
    E_obs = stream(11).standard_normal((N_OBS, R_LATENT)).astype(np.float64)
    E_v1 = stream(13).standard_normal((N_OBS, D_VIEW)).astype(np.float64)
    E_v2 = stream(14).standard_normal((N_OBS, D_VIEW)).astype(np.float64)
    gidx = np.repeat(np.arange(N_GROUPS, dtype=np.int64), GROUP_SIZE)
    G = GROUP_WEIGHT * U_g[gidx] + OBS_WEIGHT * E_obs
    s1, s2 = SCENARIO_SIGMAS[scenario]
    X1 = G @ np.asarray(params["L1"]).T + s1 * E_v1
    X2 = G @ np.asarray(params["L2"]).T + s2 * E_v2
    return np.asarray(X1, dtype=np.float64), np.asarray(X2, dtype=np.float64)


def independent_ridge_H(X_train_raw: np.ndarray, X_test_raw: np.ndarray) -> np.ndarray:
    Xtr = np.asarray(X_train_raw, dtype=np.float64)
    Xte = np.asarray(X_test_raw, dtype=np.float64)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0, ddof=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Ztr = (Xtr - mu) / sd
    Zte = (Xte - mu) / sd
    cmean = Ztr.mean(axis=0)
    A = Ztr - cmean
    B = Zte - cmean
    n_tr = A.shape[0]
    n_te = B.shape[0]
    P = np.eye(n_tr) - np.ones((n_tr, n_tr)) / float(n_tr)
    G = np.linalg.solve(A.T @ A + RIDGE_LAMBDA * np.eye(A.shape[1]), A.T @ P)
    H = np.ones((n_te, n_tr)) / float(n_tr) + B @ G
    if float(np.max(np.abs(H @ np.ones(n_tr) - np.ones(n_te)))) > 1e-8:
        raise RuntimeError("replay explicit ridge H affine invariant failed")
    return H


# ---------------------------------------------------------------------------
# Independent measurement / exact support / constructive search
# ---------------------------------------------------------------------------

def measurement_matrix(
    n_train_obs: int, n_test_obs: int, target_len: int, block_size: int, condition: str
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if target_len % block_size != 0:
        raise ValueError("block size must divide T")
    n_total = n_train_obs + n_test_obs
    n_labels = n_total * target_len
    rows: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []

    def add(obs: int, start: int, b: int, is_train: bool, local: int) -> None:
        row = np.zeros(n_labels)
        idx = np.arange(obs * target_len + start, obs * target_len + start + b, dtype=np.int64)
        row[idx] = 1.0 / float(b)
        rows.append(row)
        meta.append({
            "row": len(rows) - 1, "obs": int(obs), "local_block": int(local),
            "indices": idx, "size": int(b), "is_train": bool(is_train),
        })

    if condition == "full_train_partial_test":
        for obs in range(n_train_obs):
            for t in range(target_len):
                add(obs, t, 1, True, t)
        for obs in range(n_train_obs, n_total):
            for local, start in enumerate(range(0, target_len, block_size)):
                add(obs, start, block_size, False, local)
    elif condition == "partial_train_partial_test":
        for obs in range(n_total):
            is_train = obs < n_train_obs
            for local, start in enumerate(range(0, target_len, block_size)):
                add(obs, start, block_size, is_train, local)
    else:
        raise ValueError("unknown condition")
    return np.vstack(rows).astype(np.float64), meta


def independent_exact_support_bounds(
    H1: np.ndarray,
    H2: np.ndarray,
    c: np.ndarray,
    block_size: int,
    n_train_obs: int = N_TRAIN_OBS,
    n_test_obs: int = N_TEST_OBS,
    target_len: int = T,
) -> dict[str, Any]:
    A, meta = measurement_matrix(n_train_obs, n_test_obs, target_len, block_size, "full_train_partial_test")
    if A.shape[0] != c.shape[0]:
        raise ValueError("c length mismatch")
    n_tr_lab = n_train_obs * target_len
    Y_train = np.full((n_train_obs, target_len), np.nan)
    seen = np.zeros(n_tr_lab, dtype=np.int64)
    for blk in meta:
        if blk["is_train"]:
            if blk["size"] != 1:
                raise ValueError("training block not exact")
            val = float(c[blk["row"]])
            if abs(val) <= CONSTRAINT_TOL:
                bval = 0.0
            elif abs(val - 1.0) <= CONSTRAINT_TOL:
                bval = 1.0
            else:
                raise ValueError("non-binary observed training entry")
            gi = int(blk["indices"][0])
            Y_train[gi // target_len, gi % target_len] = bval
            seen[gi] += 1
    if np.any(seen != 1) or not np.all(np.isfinite(Y_train)):
        raise ValueError("incomplete observed training labels")
    p1 = H1 @ Y_train
    p2 = H2 @ Y_train
    denom = float(n_test_obs * target_len)
    const = float(np.sum(p1 ** 2) - np.sum(p2 ** 2))
    K = 2.0 * (p2 - p1)
    Kflat = K.reshape(-1)
    Ymin = np.zeros((n_test_obs, target_len))
    Ymax = np.zeros((n_test_obs, target_len))
    blocks = []
    tie_blocks = 0
    patterns_checked = 0
    for blk in meta:
        if blk["is_train"]:
            continue
        b = int(blk["size"])
        s = b * float(c[blk["row"]])
        k = int(round(s))
        if abs(s - k) > CONSTRAINT_TOL * max(1.0, float(b)) or k < 0 or k > b:
            raise ValueError("invalid observed test block mean")
        loc = blk["indices"] - n_tr_lab
        vals = Kflat[loc]
        order = np.argsort(vals, kind="stable")
        if k:
            Ymin.reshape(-1)[loc[order[:k]]] = 1.0
            Ymax.reshape(-1)[loc[order[-k:]]] = 1.0
        # Independent exhaustive per-block pattern check
        sums = [float(np.sum(vals[list(comb)])) for comb in combinations(range(b), k)]
        patterns_checked += len(sums)
        selmin = float(np.sum(vals[order[:k]])) if k else 0.0
        selmax = float(np.sum(vals[order[-k:]])) if k else 0.0
        if abs(selmin - min(sums)) > ALG_TOL or abs(selmax - max(sums)) > ALG_TOL:
            raise RuntimeError("block sorted-choice vs exhaustive mismatch")
        svals = vals[order]
        if 0 < k < b and abs(float(svals[k - 1]) - float(svals[k])) <= 1e-12:
            tie_blocks += 1
        blocks.append({"obs": blk["obs"], "local": blk["local_block"], "b": b, "k": k})
    L = float((const + np.sum(K * Ymin)) / denom)
    U = float((const + np.sum(K * Ymax)) / denom)
    zmin = np.concatenate([Y_train.reshape(-1), Ymin.reshape(-1)])
    zmax = np.concatenate([Y_train.reshape(-1), Ymax.reshape(-1)])
    parity = max(float(np.max(np.abs(A @ zmin - c))), float(np.max(np.abs(A @ zmax - c))))
    if parity > CONSTRAINT_TOL:
        raise RuntimeError("exact support parity failed")
    if not (set(np.unique(zmin).tolist()).issubset({0.0, 1.0}) and set(np.unique(zmax).tolist()).issubset({0.0, 1.0})):
        raise RuntimeError("exact support non-binary")
    # direct risk parity
    p1 = H1 @ Y_train
    p2 = H2 @ Y_train
    dmin_direct = float((np.sum((Ymin - p1) ** 2) - np.sum((Ymin - p2) ** 2)) / denom)
    dmax_direct = float((np.sum((Ymax - p1) ** 2) - np.sum((Ymax - p2) ** 2)) / denom)
    if abs(dmin_direct - L) > ALG_TOL or abs(dmax_direct - U) > ALG_TOL:
        raise RuntimeError("direct risk parity failed")
    return {
        "min": L, "max": U, "width": float(U - L),
        "Y_train": Y_train, "Y_test_min": Ymin, "Y_test_max": Ymax,
        "parity_max_abs": parity, "direct_parity_max_abs": max(abs(dmin_direct - L), abs(dmax_direct - U)),
        "n_blocks": len(blocks), "tie_blocks": int(tie_blocks),
        "patterns_checked": int(patterns_checked),
    }


def sign_interval(L: float, U: float) -> int:
    if L > CERT_EPS:
        return 1
    if U < -CERT_EPS:
        return -1
    return 0


def category_interval(L: float, U: float) -> str:
    if L > CERT_EPS:
        return "positive_certificate"
    if U < -CERT_EPS:
        return "negative_certificate"
    if L < -CERT_EPS and U > CERT_EPS:
        return "genuine_opposite_sign_ambiguity"
    return "numerical_tie_or_zero_touch"


def prepare_problem(c: np.ndarray, n_train_obs: int = N_TRAIN_OBS, n_test_obs: int = N_TEST_OBS) -> dict[str, Any]:
    A, meta = measurement_matrix(n_train_obs, n_test_obs, T, 2, PRIMARY_CONDITION)
    if A.shape[0] != c.shape[0]:
        raise ValueError("c length mismatch")
    bpo = T // 2
    k_train = np.zeros((n_train_obs, bpo), dtype=np.int64)
    k_test = np.zeros((n_test_obs, bpo), dtype=np.int64)
    fixed_train = np.zeros((n_train_obs, T), dtype=np.float64)
    mixed = []
    for blk in meta:
        obs = int(blk["obs"])
        local = int(blk["local_block"])
        s = 2.0 * float(c[blk["row"]])
        k = int(round(s))
        if abs(s - k) > CONSTRAINT_TOL * 2.0 or k < 0 or k > 2:
            raise ValueError("invalid b=2 observed mean")
        if blk["is_train"]:
            k_train[obs, local] = k
            t0 = local * 2
            if k == 2:
                fixed_train[obs, t0 : t0 + 2] = 1.0
            elif k == 1:
                mixed.append({
                    "obs_idx": obs, "local_block": local,
                    "global_block_idx": obs * bpo + local,
                    "t0": t0, "t1": t0 + 1,
                })
        else:
            k_test[obs - n_train_obs, local] = k
    mixed.sort(key=lambda x: x["global_block_idx"])
    return {
        "A": A, "c": c, "n_train": n_train_obs, "n_test": n_test_obs, "bpo": bpo,
        "k_train": k_train, "k_test": k_test, "fixed_train": fixed_train,
        "mixed": mixed, "n_mixed": len(mixed),
    }


def make_train(problem: Mapping[str, Any], orient: np.ndarray) -> np.ndarray:
    Y = problem["fixed_train"].copy()
    for j, blk in enumerate(problem["mixed"]):
        o = int(orient[j])
        Y[int(blk["obs_idx"]), int(blk["t0"])] = float(1 - o)
        Y[int(blk["obs_idx"]), int(blk["t1"])] = float(o)
    return Y


def make_inits(problem: Mapping[str, Any], seed: int) -> list[np.ndarray]:
    mixed = problem["mixed"]
    m = len(mixed)
    out = [
        np.zeros(m, dtype=np.int64),
        np.ones(m, dtype=np.int64),
        np.asarray([int(b["global_block_idx"]) % 2 for b in mixed], dtype=np.int64),
        np.asarray([int(b["obs_idx"]) % 2 for b in mixed], dtype=np.int64),
    ]
    for r in range(4, N_INITS):
        rng = np.random.default_rng([INIT_SEED, int(seed), 4000 + r])
        out.append(rng.integers(0, 2, size=m).astype(np.int64))
    return out


def cond_test_opt(problem: Mapping[str, Any], p1: np.ndarray, p2: np.ndarray, want_labels: bool = False) -> dict[str, Any]:
    n_te = problem["n_test"]
    bpo = problem["bpo"]
    k = problem["k_test"]
    denom = float(n_te * T)
    const = float(np.sum(p1 ** 2) - np.sum(p2 ** 2))
    K = 2.0 * (p2 - p1)
    v = K.reshape(n_te, bpo, 2)
    v0, v1 = v[:, :, 0], v[:, :, 1]
    kf = k.astype(float)
    minpair = np.where(k == 0, 0.0, np.where(k == 2, v0 + v1, np.minimum(v0, v1)))
    maxpair = np.where(k == 0, 0.0, np.where(k == 2, v0 + v1, np.maximum(v0, v1)))
    out = {
        "delta_min": float((const + np.sum(minpair)) / denom),
        "delta_max": float((const + np.sum(maxpair)) / denom),
    }
    if want_labels:
        minb0 = np.where(k == 0, 0.0, np.where(k == 2, 1.0, (v0 <= v1).astype(float)))
        minb1 = kf - minb0
        maxb0 = np.where(k == 0, 0.0, np.where(k == 2, 1.0, (v0 > v1).astype(float)))
        maxb1 = kf - maxb0
        out["Y_min"] = np.stack([minb0, minb1], axis=2).reshape(n_te, T)
        out["Y_max"] = np.stack([maxb0, maxb1], axis=2).reshape(n_te, T)
    return out


def direct_delta(H1: np.ndarray, H2: np.ndarray, Ytr: np.ndarray, Yte: np.ndarray) -> dict[str, float]:
    p1 = H1 @ Ytr
    p2 = H2 @ Ytr
    denom = float(Yte.shape[0] * Yte.shape[1])
    r1 = float(np.sum((Yte - p1) ** 2) / denom)
    r2 = float(np.sum((Yte - p2) ** 2) / denom)
    d = r1 - r2
    f = float((np.sum(p1 ** 2) - np.sum(p2 ** 2) + 2.0 * np.sum((p2 - p1) * Yte)) / denom)
    return {"risk1": r1, "risk2": r2, "delta": d, "formula": f, "parity": abs(d - f)}


def replay_search_direct(
    H1: np.ndarray, H2: np.ndarray, c: np.ndarray, seed: int,
    n_train_obs: int = N_TRAIN_OBS, n_test_obs: int = N_TEST_OBS,
) -> dict[str, Any]:
    """Independent direct-recompute implementation of frozen Task B search."""
    prob = prepare_problem(c, n_train_obs, n_test_obs)
    inits = make_inits(prob, seed)
    mixed = prob["mixed"]
    best_min = math.inf
    best_max = -math.inf
    best_min_o = None
    best_max_o = None
    cand_count = 0
    accepted_total = 0
    sweeps_total = 0
    init_stats = []
    for r, init_o in enumerate(inits):
        orient = np.asarray(init_o, dtype=np.int64).copy()
        Y = make_train(prob, orient)
        p1 = H1 @ Y
        p2 = H2 @ Y
        ev = cond_test_opt(prob, p1, p2, False)
        cur_min = float(ev["delta_min"])
        cur_max = float(ev["delta_max"])
        cand_count += 1
        if cur_min < best_min:
            best_min, best_min_o = cur_min, orient.copy()
        if cur_max > best_max:
            best_max, best_max_o = cur_max, orient.copy()
        accepted = 0
        sweeps_run = 0
        for sweep in range(1, MAX_SWEEPS + 1):
            sweeps_run = sweep
            improved = False
            for j, blk in enumerate(mixed):
                obs = int(blk["obs_idx"])
                t0 = int(blk["t0"])
                t1 = int(blk["t1"])
                # Swap within the observed mixed block directly on the label matrix.
                Y[obs, t0], Y[obs, t1] = Y[obs, t1], Y[obs, t0]
                orient[j] = 1 - int(orient[j])
                p1 = H1 @ Y
                p2 = H2 @ Y
                ev_c = cond_test_opt(prob, p1, p2, False)
                cmin = float(ev_c["delta_min"])
                cmax = float(ev_c["delta_max"])
                cand_count += 1
                if cmin < best_min:
                    best_min, best_min_o = cmin, orient.copy()
                if cmax > best_max:
                    best_max, best_max_o = cmax, orient.copy()
                if (cmin < cur_min - SWAP_TOL) or (cmax > cur_max + SWAP_TOL):
                    cur_min, cur_max = cmin, cmax
                    improved = True
                    accepted += 1
                else:
                    Y[obs, t0], Y[obs, t1] = Y[obs, t1], Y[obs, t0]
                    orient[j] = 1 - int(orient[j])
            if not improved:
                break
        accepted_total += accepted
        sweeps_total += sweeps_run
        init_stats.append({"accepted": accepted, "sweeps": sweeps_run})
    Ytr_min = make_train(prob, best_min_o)
    Ytr_max = make_train(prob, best_max_o)
    cond_min = cond_test_opt(prob, H1 @ Ytr_min, H2 @ Ytr_min, True)
    cond_max = cond_test_opt(prob, H1 @ Ytr_max, H2 @ Ytr_max, True)
    Yte_min = cond_min["Y_min"]
    Yte_max = cond_max["Y_max"]
    dmin = direct_delta(H1, H2, Ytr_min, Yte_min)
    dmax = direct_delta(H1, H2, Ytr_max, Yte_max)
    ambiguous = bool(dmin["delta"] < -CERT_EPS and dmax["delta"] > CERT_EPS)
    return {
        "classification": "PROVABLY AMBIGUOUS" if ambiguous else "UNRESOLVED",
        "best_min_delta": float(dmin["delta"]),
        "best_max_delta": float(dmax["delta"]),
        "search_tracked_best_min": float(best_min),
        "search_tracked_best_max": float(best_max),
        "candidates_evaluated": int(cand_count),
        "accepted_swaps": int(accepted_total),
        "sweeps_run": int(sweeps_total),
        "Y_train_neg": Ytr_min,
        "Y_test_neg": Yte_min,
        "Y_train_pos": Ytr_max,
        "Y_test_pos": Yte_max,
        "init_stats": init_stats,
    }


def replay_erratum_check() -> dict[str, Any]:
    rng = np.random.default_rng(20261223)
    checks = []
    for target_len in (2, 3):
        H1 = rng.normal(scale=0.25, size=(3, 4))
        H2 = rng.normal(scale=0.25, size=(3, 4))
        Ytr = rng.integers(0, 2, size=(4, target_len)).astype(float)
        Yte = rng.integers(0, 2, size=(3, target_len)).astype(float)
        y = np.concatenate([Ytr.reshape(-1), Yte.reshape(-1)])
        eye_te = np.eye(3)
        eye_t = np.eye(target_len)
        L1o = np.hstack([-H1, eye_te])
        L2o = np.hstack([-H2, eye_te])
        L1c = np.kron(L1o, eye_t)
        L2c = np.kron(L2o, eye_t)
        res1 = (Yte - H1 @ Ytr).reshape(-1)
        res2 = (Yte - H2 @ Ytr).reshape(-1)
        p_correct = max(float(np.max(np.abs(L1c @ y - res1))), float(np.max(np.abs(L2c @ y - res2))))
        p_wrong = float(np.max(np.abs(np.kron(eye_t, L1o) @ y - res1)))
        Gap = L1c.T @ L1c - L2c.T @ L2c
        Gapk = np.kron(L1o.T @ L1o - L2o.T @ L2o, eye_t)
        gapdiff = float(np.max(np.abs(Gap - Gapk)))
        ddirect = float((np.sum((Yte - H1 @ Ytr) ** 2) - np.sum((Yte - H2 @ Ytr) ** 2)) / (3 * target_len))
        dquad = float(y @ (Gap @ y) / (3 * target_len))
        checks.append({
            "target_len": target_len,
            "correct_parity_max_abs": p_correct,
            "wrong_ordering_residual_diff_max_abs": p_wrong,
            "gap_literal_vs_kron_diff_max_abs": gapdiff,
            "delta_direct_vs_quad_abs": abs(ddirect - dquad),
            "passed": bool(p_correct <= ALG_TOL and gapdiff <= ALG_TOL and abs(ddirect - dquad) <= ALG_TOL and p_wrong > 1e-6),
        })
    return {"passed": bool(all(c["passed"] for c in checks)), "checks": checks}


def enumerate_small_full_train(c: np.ndarray, b: int) -> np.ndarray:
    """Independently enumerate test completions for 2 train + 1 test small full-train fixture."""
    n_train_labels = 2 * T
    n_test_labels = 1 * T
    train = np.zeros(n_train_labels)
    for i in range(n_train_labels):
        val = float(c[i])
        if abs(val) <= CONSTRAINT_TOL:
            train[i] = 0.0
        elif abs(val - 1.0) <= CONSTRAINT_TOL:
            train[i] = 1.0
        else:
            raise ValueError("non-binary small fixture training entry")
    choices = []
    for local in range(T // b):
        m = float(c[n_train_labels + local])
        s = b * m
        k = int(round(s))
        if abs(s - k) > CONSTRAINT_TOL * max(1.0, float(b)) or k < 0 or k > b:
            raise ValueError("invalid small fixture test block")
        choices.append([tuple(comb) for comb in combinations(range(b), k)])
    combos = list(product(*choices))
    out = np.zeros((len(combos), (3) * T))
    for ri, selection in enumerate(combos):
        out[ri, :n_train_labels] = train
        for local, pat in enumerate(selection):
            base = n_train_labels + local * b
            for pos in pat:
                out[ri, base + pos] = 1.0
    return out


def small_case_fixture(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng_h = np.random.default_rng([BASE_SEED, int(seed), 98])
    d1 = float(rng_h.uniform(-0.4, 0.4))
    d2 = float(rng_h.uniform(-0.4, 0.4))
    if abs(d1 - d2) < 0.15:
        d2 = float(np.clip(d2 + 0.3 * (-1.0 if d2 > d1 else 1.0), -0.45, 0.45))
    H1 = np.array([[0.5 + d1, 0.5 - d1]])
    H2 = np.array([[0.5 + d2, 0.5 - d2]])
    rng_y = np.random.default_rng([BASE_SEED, int(seed), 99])
    hidden = (rng_y.random((3, T)) < 0.5).astype(np.float64)
    return H1, H2, hidden


def _replay_task_a_aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    def agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        cats = [r["exact_category"] for r in sub]
        signs = [int(r["exact_cert_sign"]) for r in sub]
        out: dict[str, Any] = {
            "n_cells": n,
            "exact_certified_count": int(sum(1 for s in signs if s != 0)),
            "exact_positive_certificate_count": int(sum(1 for s in signs if s > 0)),
            "exact_negative_certificate_count": int(sum(1 for s in signs if s < 0)),
            "exact_certification_rate": float(sum(1 for s in signs if s != 0) / n),
            "genuine_opposite_sign_ambiguity_count": int(sum(1 for c in cats if c == "genuine_opposite_sign_ambiguity")),
            "genuine_opposite_sign_ambiguity_rate": float(sum(1 for c in cats if c == "genuine_opposite_sign_ambiguity") / n),
            "numerical_tie_or_zero_touch_count": int(sum(1 for c in cats if c == "numerical_tie_or_zero_touch")),
            "numerical_tie_or_zero_touch_rate": float(sum(1 for c in cats if c == "numerical_tie_or_zero_touch") / n),
            "strict_raw_opposite_sign_count": int(sum(1 for r in sub if r["strict_raw_opposite_sign"])),
            "endpoint_tie_count": int(sum(1 for r in sub if r["endpoint_tie"])),
            "zero_width_count": int(sum(1 for r in sub if r["exact_width"] == 0.0)),
            "exact_width_mean": float(np.mean([r["exact_width"] for r in sub])),
            "exact_width_min": float(np.min([r["exact_width"] for r in sub])),
            "exact_width_max": float(np.max([r["exact_width"] for r in sub])),
            "block_patterns_checked_total": int(sum(r["block_patterns_checked"] for r in sub)),
            "block_coefficient_tie_blocks_total": int(sum(r["block_coefficient_tie_blocks"] for r in sub)),
            "max_observed_parity_abs": float(max(r["observed_parity_max_abs"] for r in sub)),
            "max_formula_parity_abs": float(max(r["formula_parity_max_abs"] for r in sub)),
            "max_linear_direct_abs": float(max(r["linear_direct_max_abs"] for r in sub)),
        }
        for method in (
            "conservative_direct_contrast_bound",
            "separate_individual_energy_ball_bounds",
            "dense_joint_trust_region",
            "lowrank_joint_trust_region",
        ):
            hs = [r["historical"][method] for r in sub]
            out[f"method::{method}"] = {
                "historical_certified_count": int(sum(1 for x in hs if x["sign"] != 0)),
                "historical_certification_rate": float(sum(1 for x in hs if x["sign"] != 0) / n),
                "recovered_certificate_count": int(sum(1 for x in hs if x["recovered"])),
                "containment_violations": int(sum(1 for x in hs if not x["contains_exact"])),
                "width_gap_mean": float(np.mean([x["width_gap"] for x in hs])),
                "width_gap_min": float(np.min([x["width_gap"] for x in hs])),
                "width_gap_max": float(np.max([x["width_gap"] for x in hs])),
                "lower_gap_mean": float(np.mean([x["lower_gap"] for x in hs])),
                "lower_gap_min": float(np.min([x["lower_gap"] for x in hs])),
                "upper_gap_mean": float(np.mean([x["upper_gap"] for x in hs])),
                "upper_gap_min": float(np.min([x["upper_gap"] for x in hs])),
            }
        return out

    return {
        "overall": agg(records),
        "by_block": {f"b{b}": agg([r for r in records if r["block_size"] == b]) for b in (2, 4, 8)},
        "by_scenario": {sc: agg([r for r in records if r["scenario"] == sc]) for sc in SCENARIOS},
        "by_scenario_block": {
            f"{sc}|b{b}": agg([r for r in records if r["scenario"] == sc and r["block_size"] == b])
            for sc in SCENARIOS for b in (2, 4, 8)
        },
    }


def run_replay(write_receipt: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    failures: list[str] = []
    max_diffs: dict[str, float] = {
        "operator_H_abs": 0.0,
        "task_a_bounds_abs": 0.0,
        "task_a_observed_parity": 0.0,
        "task_a_formula_parity": 0.0,
        "task_b_best_min_abs": 0.0,
        "task_b_best_max_abs": 0.0,
        "witness_direct_delta_abs": 0.0,
        "witness_observed_parity_abs": 0.0,
        "witness_formula_parity_abs": 0.0,
        "witness_pair_measurement_parity_abs": 0.0,
        "small_support_abs": 0.0,
        "erratum_ordering_parity_abs": 0.0,
    }

    def check(cond: bool, msg: str) -> bool:
        if not cond and len(failures) < 500:
            failures.append(msg)
        return bool(cond)

    try:
        guard = source_import_guard()
        check(guard["passed"], f"replay imports production modules: {guard['production_imports_found']}")
        required = [
            PROTOCOL_PATH, FREEZE_RECEIPT, RESULTS_JSON, PUBLIC_SUMMARY, WITNESS_NPZ,
            RESOURCE_RECEIPT, HIST_RESULTS, HIST_NPZ, HIST_PUBLIC, HIST_RESOURCE, CORE_SOURCE, RUNNER_SOURCE,
        ]
        for pth in required:
            if not pth.exists():
                raise FileNotFoundError(pth)
        # Historical artifact hashes must still match expected immutable inputs.
        for name, sha_exp in EXPECTED_HIST_HASHES.items():
            if name.startswith("cmst0_private_results"):
                p = HIST_RESULTS
            elif name.startswith("cmst0_private_arrays"):
                p = HIST_NPZ
            elif name.startswith("cmst0_public_summary"):
                p = HIST_PUBLIC
            else:
                p = HIST_RESOURCE
            check(sha256_file(p) == sha_exp, f"historical artifact modified: {name}")
        protocol_sha = sha256_file(PROTOCOL_PATH)
        freeze = json.loads(FREEZE_RECEIPT.read_text(encoding="utf-8"))
        results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        public_summary = json.loads(PUBLIC_SUMMARY.read_text(encoding="utf-8"))
        resource_receipt = json.loads(RESOURCE_RECEIPT.read_text(encoding="utf-8"))
        check(freeze.get("protocol_sha256") == protocol_sha, "protocol SHA mismatch freeze receipt")
        protocol_commit = subprocess.check_output(
            ["git", "-C", str(WORKTREE), "log", "-1", "--format=%H", "--",
             str(PROTOCOL_PATH.relative_to(WORKTREE))], text=True
        ).strip()
        check(freeze.get("protocol_commit") == protocol_commit, "protocol commit mismatch")
        check(results.get("protocol_freeze_receipt") == freeze, "results freeze receipt mismatch")
        check(public_summary.get("protocol_freeze_receipt") == freeze, "summary freeze receipt mismatch")
        check(resource_receipt.get("protocol_freeze") == freeze, "resource receipt freeze mismatch")
        check(resource_receipt.get("artifact_sha256", {}).get("results_json") == sha256_file(RESULTS_JSON), "results SHA mismatch")
        check(resource_receipt.get("artifact_sha256", {}).get("public_summary") == sha256_file(PUBLIC_SUMMARY), "summary SHA mismatch")
        check(resource_receipt.get("artifact_sha256", {}).get("witnesses_npz") == sha256_file(WITNESS_NPZ), "witness NPZ SHA mismatch")
        check(resource_receipt.get("artifact_sha256", {}).get("freeze_receipt") == sha256_file(FREEZE_RECEIPT), "freeze receipt hash mismatch")
        check(freeze.get("source_sha256_at_receipt_creation", {}).get("core") == sha256_file(CORE_SOURCE), "core source changed after freeze receipt")
        check(freeze.get("source_sha256_at_receipt_creation", {}).get("runner") == sha256_file(RUNNER_SOURCE), "runner source changed after freeze receipt")
        check(results.get("preserved_cmst0_decision") == CMST0_FROZEN_DECISION, "CMST-0 preserved decision changed")
        check(results.get("historical_artifacts_unmodified") is True, "production historical unmodified flag false")
        check(results.get("hidden_label_search_guard", {}).get("passed") is True, "production hidden-label search guard failed")
        check(results.get("task_a_small_fixture_verification", {}).get("all_passed") is True, "production small fixture verification failed")
        check(results.get("task_b_summary", {}).get("all_witness_checks_passed") is True, "production witness verification flag false")

        # Regenerate original H1/H2 operators from frozen feature formulas (no labels).
        params = generate_parameters()
        check(params["sha256"] == EXPECTED_PARAM_HASHES, "parameter hashes mismatch")
        npz_hist = np.load(HIST_NPZ, allow_pickle=False)
        hist_scenarios = [str(x) for x in npz_hist["scenario_names"]]
        hist_seeds = [int(x) for x in np.asarray(npz_hist["seeds"], dtype=np.int64)]
        H1_all = np.asarray(npz_hist["H1_all"], dtype=np.float64)
        H2_all = np.asarray(npz_hist["H2_all"], dtype=np.float64)
        check(hist_scenarios == list(SCENARIOS), f"historical scenario order {hist_scenarios} != {SCENARIOS}")
        check(hist_seeds == list(SEEDS), "historical seeds mismatch")
        for si, seed in enumerate(SEEDS):
            for sci, scenario in enumerate(SCENARIOS):
                X1, X2 = generate_feature_data(seed, scenario, params)
                H1 = independent_ridge_H(X1[:N_TRAIN_OBS], X1[N_TRAIN_OBS:])
                H2 = independent_ridge_H(X2[:N_TRAIN_OBS], X2[N_TRAIN_OBS:])
                d1 = float(np.max(np.abs(H1 - H1_all[si, sci])))
                d2 = float(np.max(np.abs(H2 - H2_all[si, sci])))
                max_diffs["operator_H_abs"] = max(max_diffs["operator_H_abs"], d1, d2)
                check(d1 <= REPLAY_OP_TOL and d2 <= REPLAY_OP_TOL, f"H mismatch seed={seed} scenario={scenario}")
        # Historical observed c maps + production Task A map.
        hist_results = json.loads(HIST_RESULTS.read_text(encoding="utf-8"))
        hist_records = hist_results["seed_records"]
        hist_by_key = {
            (int(r["seed"]), str(r["scenario"]), str(r["condition"]), int(r["block_size"])): r
            for r in hist_records
        }
        c_vals = np.asarray(npz_hist["c_values"], dtype=np.float64)
        c_offs = np.asarray(npz_hist["c_offsets"], dtype=np.int64)
        c_idxs = np.asarray(npz_hist["c_cell_indices"], dtype=np.int64)
        c_by_record_idx = {
            int(cell_idx): np.asarray(c_vals[int(c_offs[pos]) : int(c_offs[pos + 1])], dtype=np.float64)
            for pos, cell_idx in enumerate(c_idxs.tolist())
        }
        hist_rec_idx = {k: i for i, k in enumerate(hist_by_key)}
        # Replay Task A independently.
        prod_a = {
            (int(r["seed"]), str(r["scenario"]), int(r["block_size"])): r
            for r in results["task_a_records"]
        }
        check(len(prod_a) == 270, "production task A record count != 270")
        replay_a_records = []
        for seed in SEEDS:
            si = list(SEEDS).index(seed)
            for scenario in SCENARIOS:
                sci = list(SCENARIOS).index(scenario)
                H1 = H1_all[si, sci]
                H2 = H2_all[si, sci]
                for b in (2, 4, 8):
                    key_hist = (int(seed), str(scenario), "full_train_partial_test", int(b))
                    rec_idx = hist_rec_idx[key_hist]
                    c = c_by_record_idx[rec_idx]
                    rec_h = hist_by_key[key_hist]
                    check(array_sha256(c) == rec_h.get("observed_c_sha256"), f"Task A c hash mismatch {key_hist}")
                    ex = independent_exact_support_bounds(H1, H2, c, int(b), N_TRAIN_OBS, N_TEST_OBS, T)
                    sign = sign_interval(ex["min"], ex["max"])
                    cat = category_interval(ex["min"], ex["max"])
                    prod_rec = prod_a.get((int(seed), str(scenario), int(b)))
                    if prod_rec is None:
                        check(False, f"missing production Task A record {(seed, scenario, b)}")
                        continue
                    dL = abs(ex["min"] - float(prod_rec["exact_min"]))
                    dU = abs(ex["max"] - float(prod_rec["exact_max"]))
                    max_diffs["task_a_bounds_abs"] = max(max_diffs["task_a_bounds_abs"], dL, dU)
                    max_diffs["task_a_observed_parity"] = max(max_diffs["task_a_observed_parity"], ex["parity_max_abs"])
                    max_diffs["task_a_formula_parity"] = max(max_diffs["task_a_formula_parity"], ex["direct_parity_max_abs"])
                    check(dL <= REPLAY_NUM_TOL and dU <= REPLAY_NUM_TOL, f"Task A bounds mismatch {(seed, scenario, b)}")
                    check(sign == int(prod_rec["exact_cert_sign"]), f"Task A sign mismatch {(seed, scenario, b)}")
                    check(cat == prod_rec["exact_category"], f"Task A category mismatch {(seed, scenario, b)}")
                    historical = {}
                    for method in (
                        "conservative_direct_contrast_bound",
                        "separate_individual_energy_ball_bounds",
                        "dense_joint_trust_region",
                        "lowrank_joint_trust_region",
                    ):
                        md = rec_h["methods"][method]
                        Lh, Uh = float(md["min"]), float(md["max"])
                        hsign = sign_interval(Lh, Uh)
                        lower_gap = float(ex["min"] - Lh)
                        upper_gap = float(Uh - ex["max"])
                        width_gap = float((Uh - Lh) - ex["width"])
                        contains = bool(Lh <= ex["min"] + ENUM_TOL and Uh >= ex["max"] - ENUM_TOL)
                        historical[method] = {
                            "min": Lh, "max": Uh, "width": float(Uh - Lh), "sign": hsign,
                            "lower_gap": lower_gap, "upper_gap": upper_gap,
                            "width_gap": width_gap, "contains_exact": contains,
                            "recovered": bool(sign != 0 and hsign == 0),
                        }
                        check(contains, f"historical bound fails to contain exact support {(seed, scenario, b)} {method}")
                    replay_a_records.append({
                        "seed": int(seed), "scenario": scenario, "block_size": int(b),
                        "exact_min": float(ex["min"]), "exact_max": float(ex["max"]),
                        "exact_width": float(ex["width"]), "exact_cert_sign": sign,
                        "exact_category": cat,
                        "strict_raw_opposite_sign": bool(ex["min"] < -SIGN_EPS and ex["max"] > SIGN_EPS),
                        "endpoint_tie": bool(abs(ex["min"]) <= CERT_EPS or abs(ex["max"]) <= CERT_EPS),
                        "observed_parity_max_abs": ex["parity_max_abs"],
                        "formula_parity_max_abs": ex["direct_parity_max_abs"],
                        "linear_direct_max_abs": ex["direct_parity_max_abs"],
                        "block_patterns_checked": int(ex["patterns_checked"]),
                        "block_coefficient_tie_blocks": int(ex["tie_blocks"]),
                        "historical": historical,
                    })
        check(len(replay_a_records) == 270, "replay Task A count != 270")
        replay_a_summary = _replay_task_a_aggregate(replay_a_records)
        # Compare key aggregate counters/stats against production summary.
        prod_a_sum = results["task_a_summary"]
        for group_name in ("overall", "by_block", "by_scenario", "by_scenario_block"):
            rgroups = replay_a_summary[group_name] if group_name != "overall" else {"overall": replay_a_summary["overall"]}
            pgroups = prod_a_sum[group_name] if group_name != "overall" else {"overall": prod_a_sum["overall"]}
            check(set(rgroups.keys()) == set(pgroups.keys()), f"Task A summary group key mismatch {group_name}")
            if group_name == "overall":
                for grp in ("overall",):
                    rg, pg = rgroups[grp], pgroups[grp]
                    for fld in (
                        "n_cells", "exact_certified_count", "exact_positive_certificate_count",
                        "exact_negative_certificate_count", "genuine_opposite_sign_ambiguity_count",
                        "numerical_tie_or_zero_touch_count", "strict_raw_opposite_sign_count",
                        "endpoint_tie_count", "zero_width_count", "block_coefficient_tie_blocks_total",
                    ):
                        check(rg[fld] == pg[fld], f"Task A overall {fld} mismatch replay={rg[fld]} stored={pg[fld]}")
                    for rfld, subkey in (
                        ("exact_width_mean", "mean"), ("exact_width_min", "min"), ("exact_width_max", "max")
                    ):
                        pv = float(pg["exact_width_stats"][subkey])
                        check(abs(rg[rfld] - pv) <= REPLAY_NUM_TOL * max(1.0, abs(pv)),
                              f"Task A overall {rfld} mismatch")
                    for method in (
                        "conservative_direct_contrast_bound",
                        "separate_individual_energy_ball_bounds",
                        "dense_joint_trust_region",
                        "lowrank_joint_trust_region",
                    ):
                        rm = rg[f"method::{method}"]
                        pm = prod_a_sum["overall"]["methods"][method]
                        for fld in ("historical_certified_count", "recovered_certificate_count", "containment_violations"):
                            check(rm[fld] == pm[fld], f"Task A method {method} {fld} mismatch")
                        for rfld, pfld in (
                            ("width_gap_mean", "width_gap_stats"), ("width_gap_min", "min_width_gap"),
                            ("lower_gap_mean", "lower_gap_stats"), ("upper_gap_mean", "upper_gap_stats"),
                        ):
                            if rfld == "lower_gap_mean":
                                pv = float(pm["lower_gap_stats"]["mean"])
                            elif rfld == "upper_gap_mean":
                                pv = float(pm["upper_gap_stats"]["mean"])
                            elif rfld == "width_gap_mean":
                                pv = float(pm["width_gap_stats"]["mean"])
                            else:
                                pv = float(pm["min_width_gap"])
                            check(abs(float(rm[rfld]) - pv) <= REPLAY_NUM_TOL * max(1.0, abs(pv)),
                                  f"Task A method {method} {rfld} mismatch replay={rm[rfld]} stored={pv}")
        # Replay all 16 applicable historical full-train small fixtures independently.
        prod_small = results["task_a_small_fixture_verification"]
        check(int(prod_small.get("n_applicable_small_cells", -1)) == 16 and bool(prod_small.get("all_passed")), "production small fixture summary invalid")
        small_total = 0
        small_contain_viol = 0
        for seed in SMALL_SEEDS:
            H1, H2, hidden = small_case_fixture(seed)
            for b in (2, 4):
                A, _ = measurement_matrix(2, 1, T, b, "full_train_partial_test")
                c = A @ hidden.reshape(-1)
                ex = independent_exact_support_bounds(H1, H2, c, int(b), 2, 1, T)
                comps = enumerate_small_full_train(c, int(b))
                vals = []
                for row in comps:
                    Ytr = row[: 2 * T].reshape(2, T)
                    Yte = row[2 * T :].reshape(1, T)
                    vals.append(direct_delta(H1, H2, Ytr, Yte)["delta"])
                vals_arr = np.asarray(vals)
                if vals_arr.size:
                    small_contain_viol += int(np.sum((vals_arr < ex["min"] - ENUM_TOL) | (vals_arr > ex["max"] + ENUM_TOL)))
                dmin = abs(ex["min"] - float(np.min(vals_arr))) if vals_arr.size else 0.0
                dmax = abs(ex["max"] - float(np.max(vals_arr))) if vals_arr.size else 0.0
                max_diffs["small_support_abs"] = max(max_diffs["small_support_abs"], dmin, dmax)
                check(dmin <= ENUM_TOL and dmax <= ENUM_TOL, f"replay small fixture mismatch seed={seed} b={b}")
                small_total += int(comps.shape[0])
        check(small_contain_viol == 0, f"small fixture completion containment violations {small_contain_viol}")

        # Replay Task B: independent direct-recompute search + witness verification.
        prod_b_records = {int(r["seed"]): r for r in results["task_b_records"]}
        check(len(prod_b_records) == 30, "production Task B record count != 30")
        wit_npz = np.load(WITNESS_NPZ, allow_pickle=False)
        expected_wit_keys = {
            f"seed_{s}_{kind}"
            for s in SEEDS for kind in ("Y_train_neg", "Y_test_neg", "Y_train_pos", "Y_test_pos")
        }
        check(set(wit_npz.files) == expected_wit_keys, f"witness NPZ keys mismatch: {set(wit_npz.files) ^ expected_wit_keys}")
        witness_checks = {
            "witnesses_verified": 0, "binary_violations": 0, "observed_parity_violations": 0,
            "direct_formula_parity_violations": 0, "reported_delta_mismatches": 0,
            "classification_sign_violations": 0, "max_observed_parity_abs": 0.0,
            "max_formula_parity_abs": 0.0, "max_reported_delta_abs": 0.0,
            "max_pair_measurement_parity_abs": 0.0,
        }
        replay_b_summary_rows = []
        replay_candidates_total = 0
        replay_accepted_total = 0
        replay_sweeps_total = 0
        for seed in SEEDS:
            si = list(SEEDS).index(seed)
            sci = list(SCENARIOS).index(PRIMARY_SCENARIO)
            H1 = H1_all[si, sci]
            H2 = H2_all[si, sci]
            key_hist = (int(seed), PRIMARY_SCENARIO, PRIMARY_CONDITION, 2)
            c = c_by_record_idx[hist_rec_idx[key_hist]]
            prep = prepare_problem(c)
            # Independent search from stored H/c only.
            rs = replay_search_direct(H1, H2, c, int(seed))
            replay_candidates_total += int(rs["candidates_evaluated"])
            replay_accepted_total += int(rs["accepted_swaps"])
            replay_sweeps_total += int(rs["sweeps_run"])
            prod = prod_b_records.get(int(seed))
            if prod is None:
                check(False, f"missing production Task B seed {seed}")
                continue
            dmin = abs(rs["best_min_delta"] - float(prod["best_min_delta"]))
            dmax = abs(rs["best_max_delta"] - float(prod["best_max_delta"]))
            max_diffs["task_b_best_min_abs"] = max(max_diffs["task_b_best_min_abs"], dmin)
            max_diffs["task_b_best_max_abs"] = max(max_diffs["task_b_best_max_abs"], dmax)
            check(dmin <= REPLAY_NUM_TOL and dmax <= REPLAY_NUM_TOL, f"Task B best delta mismatch seed={seed}: {dmin},{dmax}")
            check(rs["classification"] == prod["classification"], f"Task B classification mismatch seed={seed}")
            check(int(rs["candidates_evaluated"]) == int(prod["candidates_evaluated"]),
                  f"Task B candidate count mismatch seed={seed}: {rs['candidates_evaluated']} vs {prod['candidates_evaluated']}")
            # Production stored witnesses direct verification.
            Ytr_neg = np.asarray(wit_npz[f"seed_{seed}_Y_train_neg"], dtype=np.float64)
            Yte_neg = np.asarray(wit_npz[f"seed_{seed}_Y_test_neg"], dtype=np.float64)
            Ytr_pos = np.asarray(wit_npz[f"seed_{seed}_Y_train_pos"], dtype=np.float64)
            Yte_pos = np.asarray(wit_npz[f"seed_{seed}_Y_test_pos"], dtype=np.float64)
            check(Ytr_neg.shape == (N_TRAIN_OBS, T) and Yte_neg.shape == (N_TEST_OBS, T)
                  and Ytr_pos.shape == (N_TRAIN_OBS, T) and Yte_pos.shape == (N_TEST_OBS, T),
                  f"witness array shape mismatch seed={seed}")
            checks_for_seed = []
            for label, Ytr, Yte, prod_delta in (
                ("neg", Ytr_neg, Yte_neg, float(prod["best_min_delta"])),
                ("pos", Ytr_pos, Yte_pos, float(prod["best_max_delta"])),
            ):
                witness_checks["witnesses_verified"] += 1
                binary = bool(np.all((Ytr == 0.0) | (Ytr == 1.0)) and np.all((Yte == 0.0) | (Yte == 1.0)))
                if not binary:
                    witness_checks["binary_violations"] += 1
                z = np.concatenate([Ytr.reshape(-1), Yte.reshape(-1)])
                parity = float(np.max(np.abs(prep["A"] @ z - c)))
                dd = direct_delta(H1, H2, Ytr, Yte)
                if parity > CONSTRAINT_TOL:
                    witness_checks["observed_parity_violations"] += 1
                if dd["parity"] > ALG_TOL:
                    witness_checks["direct_formula_parity_violations"] += 1
                drep = abs(dd["delta"] - prod_delta)
                if drep > REPLAY_NUM_TOL:
                    witness_checks["reported_delta_mismatches"] += 1
                max_diffs["witness_direct_delta_abs"] = max(max_diffs["witness_direct_delta_abs"], drep)
                max_diffs["witness_observed_parity_abs"] = max(max_diffs["witness_observed_parity_abs"], parity)
                max_diffs["witness_formula_parity_abs"] = max(max_diffs["witness_formula_parity_abs"], dd["parity"])
                witness_checks["max_observed_parity_abs"] = max(witness_checks["max_observed_parity_abs"], parity)
                witness_checks["max_formula_parity_abs"] = max(witness_checks["max_formula_parity_abs"], dd["parity"])
                witness_checks["max_reported_delta_abs"] = max(witness_checks["max_reported_delta_abs"], drep)
                check(binary and parity <= CONSTRAINT_TOL and dd["parity"] <= ALG_TOL and drep <= REPLAY_NUM_TOL,
                      f"stored witness verification failed seed={seed} {label}")
                checks_for_seed.append(dd["delta"])
                # Stored witness hash from production record must match arrays.
                arr = np.concatenate([Ytr.reshape(-1), Yte.reshape(-1)]).astype(np.uint8)
                key_sha = "witness_neg_sha256" if label == "neg" else "witness_pos_sha256"
                check(prod.get(key_sha) == array_sha256(arr), f"witness hash mismatch seed={seed} {label}")
            zn = np.concatenate([Ytr_neg.reshape(-1), Yte_neg.reshape(-1)])
            zp = np.concatenate([Ytr_pos.reshape(-1), Yte_pos.reshape(-1)])
            pair_par = float(np.max(np.abs(prep["A"] @ zn - prep["A"] @ zp)))
            max_diffs["witness_pair_measurement_parity_abs"] = max(max_diffs["witness_pair_measurement_parity_abs"], pair_par)
            witness_checks["max_pair_measurement_parity_abs"] = max(witness_checks["max_pair_measurement_parity_abs"], pair_par)
            check(pair_par <= CONSTRAINT_TOL, f"witness pair observed parity failed seed={seed}")
            opposite = bool(checks_for_seed[0] < -CERT_EPS and checks_for_seed[1] > CERT_EPS)
            if prod["classification"] == "PROVABLY AMBIGUOUS" and not opposite:
                witness_checks["classification_sign_violations"] += 1
            if prod["classification"] != "PROVABLY AMBIGUOUS" and opposite:
                witness_checks["classification_sign_violations"] += 1
            check((prod["classification"] == "PROVABLY AMBIGUOUS") == opposite,
                  f"witness opposite sign/classification mismatch seed={seed}")
            replay_b_summary_rows.append({
                "seed": int(seed), "classification": rs["classification"],
                "best_min_delta": rs["best_min_delta"], "best_max_delta": rs["best_max_delta"],
            })
        check(witness_checks["witnesses_verified"] == 60, "replayed witness count != 60")
        check(witness_checks["binary_violations"] == 0 and witness_checks["observed_parity_violations"] == 0
              and witness_checks["direct_formula_parity_violations"] == 0
              and witness_checks["reported_delta_mismatches"] == 0
              and witness_checks["classification_sign_violations"] == 0,
              f"replay witness checks failed: {witness_checks}")
        n_amb_replay = sum(1 for r in replay_b_summary_rows if r["classification"] == "PROVABLY AMBIGUOUS")
        n_unres_replay = 30 - n_amb_replay
        criterion_replay = bool(n_amb_replay >= 25)
        prod_b_sum = results["task_b_summary"]
        check(int(prod_b_sum.get("n_provably_ambiguous", -1)) == n_amb_replay, "Task B ambiguous count mismatch")
        check(int(prod_b_sum.get("n_unresolved", -1)) == n_unres_replay, "Task B unresolved count mismatch")
        check(bool(prod_b_sum.get("criterion_25_of_30_passed")) == criterion_replay, "Task B criterion mismatch")
        check(prod_b_sum.get("provably_ambiguous_seeds") == [r["seed"] for r in replay_b_summary_rows if r["classification"] == "PROVABLY AMBIGUOUS"],
              "Task B ambiguous seed list mismatch")
        check(prod_b_sum.get("unresolved_seeds") == [r["seed"] for r in replay_b_summary_rows if r["classification"] == "UNRESOLVED"],
              "Task B unresolved seed list mismatch")
        check(int(prod_b_sum.get("raw_opposite_sign_seed_count", -1)) == sum(
            1 for r in replay_b_summary_rows if r["best_min_delta"] < -SIGN_EPS and r["best_max_delta"] > SIGN_EPS
        ), "Task B raw opposite count mismatch")
        check(int(prod_b_sum.get("max_possible_certified_cells_if_ambiguous", -1)) == 30 - n_amb_replay,
              "Task B max possible certified count mismatch")
        prod_search = prod_b_sum.get("search_totals", {})
        check(int(prod_search.get("candidates_evaluated", -1)) == replay_candidates_total,
              f"Task B candidates total mismatch {prod_search.get('candidates_evaluated')} vs {replay_candidates_total}")
        check(int(prod_search.get("accepted_swaps", -1)) == replay_accepted_total,
              f"Task B accepted swaps total mismatch {prod_search.get('accepted_swaps')} vs {replay_accepted_total}")
        check(int(prod_search.get("sweeps_run", -1)) == replay_sweeps_total,
              f"Task B sweeps total mismatch {prod_search.get('sweeps_run')} vs {replay_sweeps_total}")

        # Erratum ordering independent check.
        erratum = replay_erratum_check()
        check(erratum["passed"], "replay erratum ordering check failed")
        max_diffs["erratum_ordering_parity_abs"] = max(
            c["correct_parity_max_abs"] for c in erratum["checks"]
        )
        # Decision mapping independent recompute.
        recovered_joint = int(replay_a_summary["overall"]["method::dense_joint_trust_region"]["recovered_certificate_count"])
        recovered_direct = int(replay_a_summary["overall"]["method::conservative_direct_contrast_bound"]["recovered_certificate_count"])
        recovered_sep = int(replay_a_summary["overall"]["method::separate_individual_energy_ball_bounds"]["recovered_certificate_count"])
        relaxation_replay = bool(recovered_joint > 0)
        if criterion_replay:
            replay_decision = FINAL_DECISIONS[0]
        elif relaxation_replay:
            replay_decision = FINAL_DECISIONS[1]
        else:
            replay_decision = FINAL_DECISIONS[2]
        check(replay_decision == results.get("decision_interpretation", {}).get("final_conclusion"),
              f"decision mismatch replay={replay_decision} stored={results.get('decision_interpretation', {}).get('final_conclusion')}")
        check(replay_decision == public_summary.get("decision_interpretation", {}).get("final_conclusion"),
              "public summary decision mismatch")
        check(results.get("recovered_certificate_counts", {}).get("dense_joint_trust_region") == recovered_joint,
              "recovered dense joint count mismatch")
        check(results.get("recovered_certificate_counts", {}).get("conservative_direct_contrast_bound") == recovered_direct,
              "recovered direct count mismatch")
        check(results.get("recovered_certificate_counts", {}).get("separate_individual_energy_ball_bounds") == recovered_sep,
              "recovered separate count mismatch")

        # Resource/caps verification.
        res = results["resources"]
        check(int(res.get("gpu_hours", -1)) == 0, "GPU not zero")
        check(int(res.get("resource_caps", {}).get("new_dataset_checkpoint_downloads", -1)) == 0, "download cap mismatch")
        check(float(res.get("cpu_core_hours_estimate", 1e9)) <= CPU_CAP_CORE_HOURS, "production CPU cap exceeded")
        private_bytes_before_receipt = sum(f.stat().st_size for f in PRIVATE_ROOT.rglob("*") if f.is_file())
        check(private_bytes_before_receipt <= STORAGE_CAP_BYTES, "new private storage cap exceeded")
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        wall = float(time.perf_counter() - t0)
        cpu_user = float(ru1.ru_utime - ru0.ru_utime)
        cpu_sys = float(ru1.ru_stime - ru0.ru_stime)
        cpu_total = cpu_user + cpu_sys
        combined_cpu_hours = (float(res.get("cpu_total_seconds", 0.0)) + cpu_total) / 3600.0
        check(combined_cpu_hours <= CPU_CAP_CORE_HOURS, "combined production+replay CPU cap exceeded")
        status = "VERIFIED" if not failures else "BLOCKED"
        receipt = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "failure_count": len(failures),
            "failures": failures,
            "protocol_sha256": protocol_sha,
            "protocol_commit": protocol_commit,
            "freeze_receipt": freeze,
            "source_import_guard": guard,
            "input_artifact_sha256": {
                "protocol_freeze_md": protocol_sha,
                "production_results_json": sha256_file(RESULTS_JSON),
                "production_public_summary_json": sha256_file(PUBLIC_SUMMARY),
                "production_witnesses_npz": sha256_file(WITNESS_NPZ),
                "production_resource_receipt_json": sha256_file(RESOURCE_RECEIPT),
                "historical_private_results_json": sha256_file(HIST_RESULTS),
                "historical_private_arrays_npz": sha256_file(HIST_NPZ),
            },
            "replayed_counts": {
                "operator_combinations_verified": 90,
                "task_a_cells": int(len(replay_a_records)),
                "task_a_small_applicable_cells": 16,
                "task_a_small_completions_enumerated": int(small_total),
                "task_b_primary_seeds": 30,
                "task_b_stored_witnesses_verified": int(witness_checks["witnesses_verified"]),
                "task_b_provably_ambiguous": int(n_amb_replay),
                "task_b_unresolved": int(n_unres_replay),
                "task_b_candidates_total_replay": int(replay_candidates_total),
                "task_b_accepted_swaps_total_replay": int(replay_accepted_total),
                "task_b_sweeps_total_replay": int(replay_sweeps_total),
                "task_b_candidate_count_checked_per_seed": 30,
                "erratum_ordering_checks": len(erratum["checks"]),
            },
            "witness_verification": witness_checks,
            "max_differences": max_diffs,
            "replay_task_a_summary_overall": replay_a_summary["overall"],
            "replay_task_b_seed_classifications": replay_b_summary_rows,
            "decision": replay_decision,
            "decision_criteria": {
                "fundamental_ambiguity_25_of_30": bool(criterion_replay),
                "relaxation_failure_recovered_joint_certificates": bool(relaxation_replay),
                "recovered_joint_certificate_count": int(recovered_joint),
                "provably_ambiguous_count": int(n_amb_replay),
            },
            "resources": {
                "replay_wall_seconds": wall,
                "replay_cpu_user_seconds": cpu_user,
                "replay_cpu_system_seconds": cpu_sys,
                "replay_cpu_total_seconds": cpu_total,
                "replay_cpu_core_hours_estimate": cpu_total / 3600.0,
                "production_cpu_total_seconds": float(res.get("cpu_total_seconds", 0.0)),
                "combined_production_plus_replay_cpu_core_hours_estimate": combined_cpu_hours,
                "peak_rss_kb": int(ru1.ru_maxrss),
                "new_private_storage_bytes_before_replay_receipt": int(private_bytes_before_receipt),
                "new_private_storage_cap_bytes": STORAGE_CAP_BYTES,
                "gpu_hours": 0,
                "new_dataset_checkpoint_downloads": 0,
            },
            "verification_statement": (
                "Independent replay regenerated original H1/H2 from frozen feature formulas, independently "
                "computed exact binary-support bounds over all 270 full-train b>=2 cells and 16 applicable "
                "historical exhaustive small fixtures, re-executed the frozen 16-init/exact-conditional-test/"
                "3-sweep Task B search for all 30 primary cells without production imports, directly verified "
                "all 60 stored witness completions (binary support, observed measurement parity, direct refitted "
                "risk contrasts, opposite signs), checked erratum ordering and exact decision precedence, and "
                "confirmed resource/storage caps and immutable historical artifacts."
            ),
        }
        if write_receipt:
            REPLAY_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        return receipt
    except Exception as exc:
        if write_receipt:
            PRIVATE_ROOT.mkdir(parents=True, exist_ok=True)
            payload = {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "status": "BLOCKED",
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "failures": failures,
            }
            REPLAY_RECEIPT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    rec = run_replay(write_receipt=True)
    print(json.dumps({
        "status": rec["status"],
        "failure_count": rec["failure_count"],
        "failures": rec["failures"][:10],
        "decision": rec["decision"],
        "replayed_counts": rec["replayed_counts"],
        "witness_verification": rec["witness_verification"],
        "max_differences": rec["max_differences"],
        "resources": rec["resources"],
    }, indent=2, sort_keys=True))
    if rec["status"] != "VERIFIED":
        raise SystemExit(2)
