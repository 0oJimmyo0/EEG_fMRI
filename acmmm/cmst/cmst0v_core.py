"""CMST-0V public-safe core: exact binary-support bounds (Task A), frozen
constructive non-identifiability search (Task B), and ordering/verification helpers.

Protocol: acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md
Historical CMST-0 private artifacts are read-only inputs; Task B search never reads
or uses hidden fine labels.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# Frozen tolerances / constants (reuse historical CMST-0 numerically frozen values)
ALG_TOL = 1e-10
PARITY_TOL = 1e-7
CONSTRAINT_TOL = 1e-9
ENUM_TOL = 1e-9
CERT_EPS = 1e-9
SIGN_EPS = 1e-12
SWAP_TOL = 1e-12

CMST_BASE_SEED = 20261221
CMST_PARAM_SEED = 20261222
CMST_SEEDS = tuple(range(30000, 30030))
SMALL_SEEDS = tuple(range(31000, 31008))
SCENARIOS = ("informative_view1_better", "reversed_view2_better", "no_signal")
PRIMARY_SCENARIO = "informative_view1_better"
PRIMARY_CONDITION = "partial_train_partial_test"
PRIMARY_BLOCK_SIZE = 2
CMST0V_INIT_SEED = 20261223
CMST0V_NUM_INITIALIZATIONS = 16
CMST0V_MAX_SWEEPS = 3

T = 8
N_TRAIN_OBS = 64
N_TEST_OBS = 32
N_TRAIN_BLOCKS = 4
N_TEST_BLOCKS = 4
DENOM = float(N_TEST_OBS * T)

WORKTREE = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = WORKTREE / "acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md"
HIST_PRIVATE_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0"
)
CMST0V_PRIVATE_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0v"
)
HIST_RESULTS_PATH = HIST_PRIVATE_ROOT / "cmst0_private_results_v1.json"
HIST_NPZ_PATH = HIST_PRIVATE_ROOT / "cmst0_private_arrays_v1.npz"
HIST_PUBLIC_SUMMARY_PATH = HIST_PRIVATE_ROOT / "cmst0_public_summary_v1.json"
HIST_RESOURCE_RECEIPT_PATH = HIST_PRIVATE_ROOT / "cmst0_resource_receipt_v1.json"

EXPECTED_HIST_SHA256 = {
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def load_historical_inputs() -> dict[str, Any]:
    """Load historical private screen inputs read-only and verify artifact hashes."""
    paths = {
        "cmst0_private_results_v1.json": HIST_RESULTS_PATH,
        "cmst0_private_arrays_v1.npz": HIST_NPZ_PATH,
        "cmst0_public_summary_v1.json": HIST_PUBLIC_SUMMARY_PATH,
        "cmst0_resource_receipt_v1.json": HIST_RESOURCE_RECEIPT_PATH,
    }
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != EXPECTED_HIST_SHA256[name]:
            raise RuntimeError(f"historical artifact hash mismatch {name}: {actual}")
    results = json.loads(HIST_RESULTS_PATH.read_text(encoding="utf-8"))
    npz = np.load(HIST_NPZ_PATH, allow_pickle=False)
    required_keys = {
        "c_values", "c_offsets", "c_cell_indices", "H1_all", "H2_all", "seeds", "scenario_names",
    }
    if not set(npz.files).issubset(required_keys):
        raise RuntimeError(f"unexpected historical NPZ keys: {set(npz.files) - required_keys}")
    records = results["seed_records"]
    if len(records) != 720:
        raise RuntimeError(f"historical seed_records count {len(records)} != 720")
    if results.get("screen_decision_after_replay_required") != CMST0_FROZEN_DECISION:
        raise RuntimeError("historical CMST-0 frozen decision mismatch")
    record_by_key: dict[tuple[int, str, str, int], dict[str, Any]] = {}
    record_index_by_key: dict[tuple[int, str, str, int], int] = {}
    for idx, rec in enumerate(records):
        key = (int(rec["seed"]), str(rec["scenario"]), str(rec["condition"]), int(rec["block_size"]))
        if key in record_by_key:
            raise RuntimeError(f"duplicate historical record key {key}")
        record_by_key[key] = rec
        record_index_by_key[key] = idx
    c_values = np.asarray(npz["c_values"], dtype=np.float64)
    c_offsets = np.asarray(npz["c_offsets"], dtype=np.int64)
    c_cell_indices = np.asarray(npz["c_cell_indices"], dtype=np.int64)
    c_by_index: dict[int, np.ndarray] = {}
    for pos, cell_idx in enumerate(c_cell_indices.tolist()):
        c_by_index[int(cell_idx)] = np.asarray(
            c_values[int(c_offsets[pos]) : int(c_offsets[pos + 1])], dtype=np.float64
        )
    seeds_arr = [int(x) for x in np.asarray(npz["seeds"], dtype=np.int64)]
    scenario_names = [str(x) for x in npz["scenario_names"]]
    seed_to_idx = {seed: i for i, seed in enumerate(seeds_arr)}
    scenario_to_idx = {name: i for i, name in enumerate(scenario_names)}
    H1_all = np.asarray(npz["H1_all"], dtype=np.float64)
    H2_all = np.asarray(npz["H2_all"], dtype=np.float64)
    if H1_all.shape != (30, len(SCENARIOS), N_TEST_OBS, N_TRAIN_OBS) or H2_all.shape != H1_all.shape:
        raise RuntimeError("historical H array shape mismatch")
    return {
        "results": results,
        "records": records,
        "record_by_key": record_by_key,
        "record_index_by_key": record_index_by_key,
        "c_by_index": c_by_index,
        "seeds_list": seeds_arr,
        "scenario_names": scenario_names,
        "seed_to_idx": seed_to_idx,
        "scenario_to_idx": scenario_to_idx,
        "H1_all": H1_all,
        "H2_all": H2_all,
    }


def historical_cell_inputs(
    hist: Mapping[str, Any], seed: int, scenario: str, condition: str, block_size: int
) -> dict[str, Any]:
    key = (int(seed), str(scenario), str(condition), int(block_size))
    rec = hist["record_by_key"].get(key)
    if rec is None:
        raise KeyError(key)
    idx = int(hist["record_index_by_key"][key])
    if not bool(rec.get("observed_c_persisted", False)):
        raise RuntimeError(f"raw observed c not persisted for historical key {key}")
    if idx not in hist["c_by_index"]:
        raise RuntimeError(f"historical c missing for index {idx}")
    c = np.asarray(hist["c_by_index"][idx], dtype=np.float64).copy()
    if array_sha256(c) != rec.get("observed_c_sha256"):
        raise RuntimeError(f"observed c hash mismatch for historical key {key}")
    si = int(hist["seed_to_idx"][int(seed)])
    sci = int(hist["scenario_to_idx"][str(scenario)])
    H1 = np.asarray(hist["H1_all"][si, sci], dtype=np.float64).copy()
    H2 = np.asarray(hist["H2_all"][si, sci], dtype=np.float64).copy()
    return {
        "key": key,
        "record": rec,
        "cell_index": idx,
        "H1": H1,
        "H2": H2,
        "c": c,
        "observed_c_sha256": str(rec["observed_c_sha256"]),
    }


# ---------------------------------------------------------------------------
# Measurement matrix / block metadata (protocol ordering)
# ---------------------------------------------------------------------------

def measurement_matrix(
    n_train_obs: int, n_test_obs: int, target_len: int, block_size: int, condition: str
) -> tuple[np.ndarray, list[int], list[dict[str, Any]]]:
    """Construct normalized block rows in historical CMST-0 order with metadata."""
    if target_len % block_size != 0:
        raise ValueError("block size must divide target length")
    if condition not in ("full_train_partial_test", "partial_train_partial_test"):
        raise ValueError("unknown condition")
    n_total = n_train_obs + n_test_obs
    n_labels = n_total * target_len
    rows: list[np.ndarray] = []
    sizes: list[int] = []
    meta: list[dict[str, Any]] = []

    def add_block(obs: int, start: int, b: int, is_train: bool, local_block: int) -> None:
        row = np.zeros(n_labels, dtype=np.float64)
        idx = np.arange(obs * target_len + start, obs * target_len + start + b, dtype=np.int64)
        row[idx] = 1.0 / float(b)
        rows.append(row)
        sizes.append(int(b))
        meta.append({
            "row": len(rows) - 1,
            "obs": int(obs),
            "local_block": int(local_block),
            "start": int(start),
            "indices": idx,
            "size": int(b),
            "is_train": bool(is_train),
        })

    if condition == "full_train_partial_test":
        for obs in range(n_train_obs):
            for t in range(target_len):
                add_block(obs, t, 1, True, t)
        for obs in range(n_train_obs, n_total):
            for local, start in enumerate(range(0, target_len, block_size)):
                add_block(obs, start, block_size, False, local)
    else:
        for obs in range(n_total):
            is_train = obs < n_train_obs
            for local, start in enumerate(range(0, target_len, block_size)):
                add_block(obs, start, block_size, is_train, local)
    A = np.vstack(rows).astype(np.float64)
    return A, sizes, meta


def certificate_sign_interval(L: float, U: float, cert_eps: float = CERT_EPS) -> int:
    if U < L - 1e-7:
        raise ValueError("invalid interval")
    if L > cert_eps:
        return 1
    if U < -cert_eps:
        return -1
    return 0


def support_category(L: float, U: float) -> str:
    if L > CERT_EPS:
        return "positive_certificate"
    if U < -CERT_EPS:
        return "negative_certificate"
    if L < -CERT_EPS and U > CERT_EPS:
        return "genuine_opposite_sign_ambiguity"
    return "numerical_tie_or_zero_touch"


def direct_contrast_from_labels(
    H1: np.ndarray, H2: np.ndarray, Y_train: np.ndarray, Y_test: np.ndarray
) -> dict[str, float]:
    """Direct refitted risk contrast and linear-formula parity."""
    Ytr = np.asarray(Y_train, dtype=np.float64)
    Yte = np.asarray(Y_test, dtype=np.float64)
    if Ytr.ndim != 2 or Yte.ndim != 2 or Ytr.shape[1] != Yte.shape[1]:
        raise ValueError("label matrix shape mismatch")
    if Ytr.shape[0] != H1.shape[1] or Yte.shape[0] != H1.shape[0]:
        raise ValueError("operator/label shape mismatch")
    p1 = H1 @ Ytr
    p2 = H2 @ Ytr
    denom = float(Yte.shape[0] * Yte.shape[1])
    r1 = float(np.sum((Yte - p1) ** 2) / denom)
    r2 = float(np.sum((Yte - p2) ** 2) / denom)
    delta_direct = r1 - r2
    delta_formula = float(
        (np.sum(p1 ** 2) - np.sum(p2 ** 2) + 2.0 * np.sum((p2 - p1) * Yte)) / denom
    )
    return {
        "risk1": r1,
        "risk2": r2,
        "delta_direct": delta_direct,
        "delta_formula": delta_formula,
        "formula_parity_abs": abs(delta_direct - delta_formula),
        "p1_norm2": float(np.sum(p1 ** 2)),
        "p2_norm2": float(np.sum(p2 ** 2)),
    }


# ---------------------------------------------------------------------------
# Task A — exact binary-support extrema for fixed observed training labels
# ---------------------------------------------------------------------------

def _binary_from_observed(value: float, tol: float = CONSTRAINT_TOL) -> float:
    if abs(value) <= tol:
        return 0.0
    if abs(value - 1.0) <= tol:
        return 1.0
    raise ValueError(f"observed label {value} is not binary within tolerance")


def exact_support_bounds_test_only(
    H1: np.ndarray,
    H2: np.ndarray,
    c: np.ndarray,
    block_size: int,
    n_train_obs: int = N_TRAIN_OBS,
    n_test_obs: int = N_TEST_OBS,
    target_len: int = T,
    condition: str = "full_train_partial_test",
    verify_block_exhaustive: bool = True,
) -> dict[str, Any]:
    """Exact min/max of Delta over binary test labels for full-train-partial-test.

    Training labels are observed exactly; only test block-sum constraints vary.
    Uses per-block assigning k positives to k smallest/largest contrast coefficients.
    """
    H1 = np.asarray(H1, dtype=np.float64)
    H2 = np.asarray(H2, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    if H1.shape != (n_test_obs, n_train_obs) or H2.shape != H1.shape:
        raise ValueError("operator shapes do not match split")
    if condition != "full_train_partial_test":
        raise ValueError("exact test-only bounds require full_train_partial_test")
    A, sizes, meta = measurement_matrix(n_train_obs, n_test_obs, target_len, block_size, condition)
    if A.shape[0] != c.shape[0]:
        raise ValueError("observed c length mismatch")
    n_train_labels = n_train_obs * target_len
    Y_train = np.full((n_train_obs, target_len), np.nan, dtype=np.float64)
    train_seen = np.zeros(n_train_labels, dtype=np.int64)
    for blk in meta:
        if blk["is_train"]:
            if blk["size"] != 1:
                raise ValueError("full_train condition requires exact training entries")
            global_idx = int(blk["indices"][0])
            if global_idx >= n_train_labels:
                raise ValueError("training row index outside train label block")
            val = _binary_from_observed(float(c[blk["row"]]))
            obs = global_idx // target_len
            t = global_idx % target_len
            Y_train[obs, t] = val
            train_seen[global_idx] += 1
    if np.any(train_seen != 1) or not np.all(np.isfinite(Y_train)):
        raise ValueError("incomplete exact training observations")
    p1 = H1 @ Y_train
    p2 = H2 @ Y_train
    denom = float(n_test_obs * target_len)
    const = float(np.sum(p1 ** 2) - np.sum(p2 ** 2))
    K = 2.0 * (p2 - p1)
    K_flat = K.reshape(-1)
    Y_test_min = np.zeros((n_test_obs, target_len), dtype=np.float64)
    Y_test_max = np.zeros((n_test_obs, target_len), dtype=np.float64)
    block_records: list[dict[str, Any]] = []
    patterns_checked = 0
    mismatches = 0
    tie_blocks = 0
    for blk in meta:
        if blk["is_train"]:
            continue
        b = int(blk["size"])
        m = float(c[blk["row"]])
        s = b * m
        k = int(round(s))
        if abs(s - float(k)) > CONSTRAINT_TOL * max(1.0, float(b)) or k < 0 or k > b:
            raise ValueError(f"observed block mean {m} incompatible with binary support")
        local_idx = np.asarray(blk["indices"], dtype=np.int64) - n_train_labels
        if np.any(local_idx < 0) or np.any(local_idx >= n_test_obs * target_len):
            raise ValueError("test block index outside test label block")
        vals = K_flat[local_idx]
        order = np.argsort(vals, kind="stable")
        sel_min = order[:k]
        sel_max = order[-k:] if k > 0 else np.zeros(0, dtype=np.int64)
        if sel_min.size:
            Y_test_min.reshape(-1)[local_idx[sel_min]] = 1.0
        if sel_max.size:
            Y_test_max.reshape(-1)[local_idx[sel_max]] = 1.0
        # Independent exhaustive per-block binary patterns (b<=8 in screen).
        pattern_sums = []
        for comb in combinations(range(b), k):
            patterns_checked += 1
            pattern_sums.append(float(np.sum(vals[list(comb)])))
        if not pattern_sums:
            raise RuntimeError("no feasible binary patterns for block")
        min_enum = min(pattern_sums)
        max_enum = max(pattern_sums)
        min_sel_sum = float(np.sum(vals[sel_min])) if sel_min.size else 0.0
        max_sel_sum = float(np.sum(vals[sel_max])) if sel_max.size else 0.0
        if abs(min_sel_sum - min_enum) > ALG_TOL or abs(max_sel_sum - max_enum) > ALG_TOL:
            mismatches += 1
        sorted_vals = vals[order]
        if 0 < k < b and abs(float(sorted_vals[k - 1]) - float(sorted_vals[k])) <= 1e-12:
            tie_blocks += 1
        block_records.append({
            "obs": int(blk["obs"]),
            "local_block": int(blk["local_block"]),
            "size": b,
            "k": int(k),
            "min_selected_sum": min_sel_sum,
            "max_selected_sum": max_sel_sum,
            "min_exhaustive_sum": float(min_enum),
            "max_exhaustive_sum": float(max_enum),
            "n_patterns": int(len(pattern_sums)),
        })
    min_lin_delta = float((const + np.sum(K * Y_test_min)) / denom)
    max_lin_delta = float((const + np.sum(K * Y_test_max)) / denom)
    direct_min = direct_contrast_from_labels(H1, H2, Y_train, Y_test_min)
    direct_max = direct_contrast_from_labels(H1, H2, Y_train, Y_test_max)
    z_min = np.concatenate([Y_train.reshape(-1), Y_test_min.reshape(-1)])
    z_max = np.concatenate([Y_train.reshape(-1), Y_test_max.reshape(-1)])
    parity_min = float(np.max(np.abs(A @ z_min - c)))
    parity_max = float(np.max(np.abs(A @ z_max - c)))
    binary_ok = bool(
        set(np.unique(z_min).tolist()).issubset({0.0, 1.0})
        and set(np.unique(z_max).tolist()).issubset({0.0, 1.0})
    )
    if mismatches:
        raise RuntimeError(f"block exhaustive extrema mismatch count {mismatches}")
    if parity_min > CONSTRAINT_TOL or parity_max > CONSTRAINT_TOL or not binary_ok:
        raise RuntimeError("exact support witness failed observed parity or binary check")
    if direct_min["formula_parity_abs"] > ALG_TOL or direct_max["formula_parity_abs"] > ALG_TOL:
        raise RuntimeError("direct/formula contrast parity exceeded tolerance")
    if abs(direct_min["delta_direct"] - min_lin_delta) > ALG_TOL:
        raise RuntimeError("min linear/direct mismatch")
    if abs(direct_max["delta_direct"] - max_lin_delta) > ALG_TOL:
        raise RuntimeError("max linear/direct mismatch")
    return {
        "min": float(min_lin_delta),
        "max": float(max_lin_delta),
        "width": float(max_lin_delta - min_lin_delta),
        "Y_train": Y_train,
        "Y_test_min": Y_test_min,
        "Y_test_max": Y_test_max,
        "z_min": z_min,
        "z_max": z_max,
        "block_size": int(block_size),
        "n_blocks": len(block_records),
        "block_records": block_records,
        "block_patterns_checked": int(patterns_checked),
        "block_coefficient_tie_blocks": int(tie_blocks),
        "observed_parity_max_abs": float(max(parity_min, parity_max)),
        "direct_min": direct_min["delta_direct"],
        "direct_max": direct_max["delta_direct"],
        "formula_parity_max_abs": float(max(
            direct_min["formula_parity_abs"], direct_max["formula_parity_abs"]
        )),
        "linear_direct_max_abs": float(max(
            abs(direct_min["delta_direct"] - min_lin_delta),
            abs(direct_max["delta_direct"] - max_lin_delta),
        )),
    }


# ---------------------------------------------------------------------------
# Task B — constructive non-identifiability frozen search
# ---------------------------------------------------------------------------

def prepare_primary_problem(
    c: np.ndarray,
    n_train_obs: int = N_TRAIN_OBS,
    n_test_obs: int = N_TEST_OBS,
    target_len: int = T,
    block_size: int = 2,
) -> dict[str, Any]:
    """Reconstruct feasible block orientations/observed sums for primary cells."""
    if block_size != 2 or target_len != 8:
        raise ValueError("frozen primary search requires b=2 and T=8")
    c = np.asarray(c, dtype=np.float64)
    A, sizes, meta = measurement_matrix(
        n_train_obs, n_test_obs, target_len, block_size, PRIMARY_CONDITION
    )
    if A.shape[0] != c.shape[0]:
        raise ValueError("observed c length mismatch")
    blocks_per_obs = target_len // block_size
    k_train = np.zeros((n_train_obs, blocks_per_obs), dtype=np.int64)
    k_test = np.zeros((n_test_obs, blocks_per_obs), dtype=np.int64)
    fixed_train = np.zeros((n_train_obs, target_len), dtype=np.float64)
    mixed_train_blocks: list[dict[str, Any]] = []
    for blk in meta:
        obs = int(blk["obs"])
        local = int(blk["local_block"])
        b = int(blk["size"])
        if b != 2:
            raise ValueError("primary block size must be 2")
        s = b * float(c[blk["row"]])
        k = int(round(s))
        if abs(s - float(k)) > CONSTRAINT_TOL * 2.0 or k < 0 or k > 2:
            raise ValueError("observed block mean incompatible with b=2 binary blocks")
        is_train = bool(blk["is_train"])
        if is_train:
            k_train[obs, local] = k
            t0 = local * 2
            if k == 2:
                fixed_train[obs, t0 : t0 + 2] = 1.0
            elif k == 1:
                mixed_train_blocks.append({
                    "obs_idx": obs,
                    "local_block": local,
                    "global_block_idx": obs * blocks_per_obs + local,
                    "t0": t0,
                    "t1": t0 + 1,
                    "flat0": obs * target_len + t0,
                    "flat1": obs * target_len + t0 + 1,
                })
            elif k != 0:
                raise ValueError("invalid block positivity count")
        else:
            test_obs = obs - n_train_obs
            k_test[test_obs, local] = k
    mixed_train_blocks.sort(key=lambda x: x["global_block_idx"])
    return {
        "A": A,
        "sizes": sizes,
        "meta": meta,
        "c": c,
        "n_train_obs": int(n_train_obs),
        "n_test_obs": int(n_test_obs),
        "target_len": int(target_len),
        "block_size": int(block_size),
        "blocks_per_obs": int(blocks_per_obs),
        "k_train": k_train,
        "k_test": k_test,
        "fixed_train": fixed_train,
        "mixed_train_blocks": mixed_train_blocks,
        "n_mixed_train": len(mixed_train_blocks),
    }


def make_training_labels(problem: Mapping[str, Any], orientations: np.ndarray) -> np.ndarray:
    orient = np.asarray(orientations, dtype=np.int64)
    mixed = problem["mixed_train_blocks"]
    if orient.shape != (len(mixed),):
        raise ValueError("orientation length mismatch")
    if not np.all((orient == 0) | (orient == 1)):
        raise ValueError("orientations must be binary")
    Y = np.asarray(problem["fixed_train"], dtype=np.float64).copy()
    for j, blk in enumerate(mixed):
        o = int(orient[j])
        # o=0 -> (1,0); o=1 -> (0,1)
        Y[int(blk["obs_idx"]), int(blk["t0"])] = float(1 - o)
        Y[int(blk["obs_idx"]), int(blk["t1"])] = float(o)
    return Y


def initial_training_orientations(problem: Mapping[str, Any], seed: int) -> list[np.ndarray]:
    """Frozen 16 feasible training initializations: 4 deterministic + 12 seeded-random."""
    mixed = problem["mixed_train_blocks"]
    m = len(mixed)
    inits: list[np.ndarray] = []
    inits.append(np.zeros(m, dtype=np.int64))  # r=0 all (1,0)
    inits.append(np.ones(m, dtype=np.int64))  # r=1 all (0,1)
    inits.append(np.asarray([int(b["global_block_idx"]) % 2 for b in mixed], dtype=np.int64))  # r=2
    inits.append(np.asarray([int(b["obs_idx"]) % 2 for b in mixed], dtype=np.int64))  # r=3
    for r in range(4, CMST0V_NUM_INITIALIZATIONS):
        rng = np.random.default_rng([CMST0V_INIT_SEED, int(seed), 4000 + int(r)])
        bits = rng.integers(0, 2, size=m).astype(np.int64)
        inits.append(bits)
    if len(inits) != CMST0V_NUM_INITIALIZATIONS:
        raise RuntimeError("initialization count mismatch")
    return inits


def conditional_test_opt_from_predictions(
    problem: Mapping[str, Any],
    p1: np.ndarray,
    p2: np.ndarray,
    return_labels: bool = False,
) -> dict[str, Any]:
    """Exact conditional test-label optimization over all feasible test block patterns."""
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    n_te = int(problem["n_test_obs"])
    target_len = int(problem["target_len"])
    blocks_per_obs = int(problem["blocks_per_obs"])
    if p1.shape != (n_te, target_len) or p2.shape != p1.shape:
        raise ValueError("prediction shape mismatch")
    k_test = np.asarray(problem["k_test"], dtype=np.int64)
    denom = float(n_te * target_len)
    const = float(np.sum(p1 ** 2) - np.sum(p2 ** 2))
    K = 2.0 * (p2 - p1)
    v = K.reshape(n_te, blocks_per_obs, 2)
    v0 = v[:, :, 0]
    v1 = v[:, :, 1]
    k = k_test.astype(np.float64)
    min_contrib_pair = np.where(k_test == 0, 0.0, np.where(k_test == 2, v0 + v1, np.minimum(v0, v1)))
    max_contrib_pair = np.where(k_test == 0, 0.0, np.where(k_test == 2, v0 + v1, np.maximum(v0, v1)))
    delta_min = float((const + np.sum(min_contrib_pair)) / denom)
    delta_max = float((const + np.sum(max_contrib_pair)) / denom)
    out: dict[str, Any] = {
        "delta_min": delta_min,
        "delta_max": delta_max,
        "const": const,
        "K": K,
    }
    if return_labels:
        # Stable ascending argsort for a 2-element block: ties choose first for min, last for max.
        min_bit0 = np.where(k_test == 0, 0.0, np.where(k_test == 2, 1.0, (v0 <= v1).astype(np.float64)))
        min_bit1 = k - min_bit0
        max_bit0 = np.where(k_test == 0, 0.0, np.where(k_test == 2, 1.0, (v0 > v1).astype(np.float64)))
        max_bit1 = k - max_bit0
        Y_min = np.stack([min_bit0, min_bit1], axis=2).reshape(n_te, target_len)
        Y_max = np.stack([max_bit0, max_bit1], axis=2).reshape(n_te, target_len)
        out["Y_test_min"] = Y_min
        out["Y_test_max"] = Y_max
    return out


def conditional_test_extrema(
    problem: Mapping[str, Any],
    H1: np.ndarray,
    H2: np.ndarray,
    Y_train: np.ndarray,
    return_labels: bool = False,
) -> dict[str, Any]:
    p1 = H1 @ Y_train
    p2 = H2 @ Y_train
    return conditional_test_opt_from_predictions(problem, p1, p2, return_labels=return_labels)


def verify_binary_completion(
    problem: Mapping[str, Any],
    H1: np.ndarray,
    H2: np.ndarray,
    Y_train: np.ndarray,
    Y_test: np.ndarray,
) -> dict[str, Any]:
    """Verify binary support, observed measurement parity, and direct/formula risks."""
    Ytr = np.asarray(Y_train, dtype=np.float64)
    Yte = np.asarray(Y_test, dtype=np.float64)
    n_tr = int(problem["n_train_obs"])
    n_te = int(problem["n_test_obs"])
    target_len = int(problem["target_len"])
    if Ytr.shape != (n_tr, target_len) or Yte.shape != (n_te, target_len):
        raise ValueError("witness label shape mismatch")
    binary_ok = bool(
        np.all((Ytr == 0.0) | (Ytr == 1.0)) and np.all((Yte == 0.0) | (Yte == 1.0))
    )
    z = np.concatenate([Ytr.reshape(-1), Yte.reshape(-1)])
    parity = float(np.max(np.abs(problem["A"] @ z - problem["c"])))
    direct = direct_contrast_from_labels(H1, H2, Ytr, Yte)
    passed = bool(binary_ok and parity <= CONSTRAINT_TOL and direct["formula_parity_abs"] <= ALG_TOL)
    return {
        "passed": passed,
        "binary_ok": binary_ok,
        "observed_parity_max_abs": parity,
        "delta_direct": direct["delta_direct"],
        "delta_formula": direct["delta_formula"],
        "formula_parity_abs": direct["formula_parity_abs"],
        "risk1": direct["risk1"],
        "risk2": direct["risk2"],
        "z": z,
    }


def search_constructive_ambiguity(
    H1: np.ndarray,
    H2: np.ndarray,
    c: np.ndarray,
    seed: int,
    n_train_obs: int = N_TRAIN_OBS,
    n_test_obs: int = N_TEST_OBS,
    target_len: int = T,
    block_size: int = 2,
) -> dict[str, Any]:
    """Frozen 16-init + exact conditional test opt + up to 3 swap-sweep search.

    No hidden fine labels are accepted or referenced. Every candidate is generated
    only from observed c, H1/H2 and frozen initializations.
    """
    H1 = np.asarray(H1, dtype=np.float64)
    H2 = np.asarray(H2, dtype=np.float64)
    problem = prepare_primary_problem(c, n_train_obs, n_test_obs, target_len, block_size)
    inits = initial_training_orientations(problem, seed)
    mixed = problem["mixed_train_blocks"]
    n_mixed = len(mixed)
    best_min = math.inf
    best_max = -math.inf
    best_min_orient: np.ndarray | None = None
    best_max_orient: np.ndarray | None = None
    best_min_prov: dict[str, Any] | None = None
    best_max_prov: dict[str, Any] | None = None
    candidates_evaluated = 0
    max_incremental_direct_parity = 0.0
    init_records: list[dict[str, Any]] = []

    for r, init_orient in enumerate(inits):
        orient = np.asarray(init_orient, dtype=np.int64).copy()
        Ytrain = make_training_labels(problem, orient)
        p1 = H1 @ Ytrain
        p2 = H2 @ Ytrain
        ev = conditional_test_opt_from_predictions(problem, p1, p2, return_labels=False)
        cur_min = float(ev["delta_min"])
        cur_max = float(ev["delta_max"])
        candidates_evaluated += 1
        if cur_min < best_min:
            best_min = cur_min
            best_min_orient = orient.copy()
            best_min_prov = {"init": int(r), "sweep": 0, "block": None, "accepted": False}
        if cur_max > best_max:
            best_max = cur_max
            best_max_orient = orient.copy()
            best_max_prov = {"init": int(r), "sweep": 0, "block": None, "accepted": False}
        accepted_swaps = 0
        sweeps_run = 0
        for sweep in range(1, CMST0V_MAX_SWEEPS + 1):
            sweeps_run = sweep
            # Re-anchor predictions directly from the current training labels (no drift).
            Ycur = make_training_labels(problem, orient)
            p1 = H1 @ Ycur
            p2 = H2 @ Ycur
            improved = False
            for j, blk in enumerate(mixed):
                obs = int(blk["obs_idx"])
                t0 = int(blk["t0"])
                t1 = int(blk["t1"])
                old_o = int(orient[j])
                new_o = 1 - old_o
                orient[j] = new_o
                # delta pattern at t0 = new_bit0 - old_bit0 = old_o - (1-old_o) = 2*old_o - 1
                delta0 = 1.0 if old_o == 1 else -1.0
                col1 = H1[:, obs]
                col2 = H2[:, obs]
                p1[:, t0] += delta0 * col1
                p1[:, t1] -= delta0 * col1
                p2[:, t0] += delta0 * col2
                p2[:, t1] -= delta0 * col2
                ev_c = conditional_test_opt_from_predictions(problem, p1, p2, return_labels=False)
                cand_min = float(ev_c["delta_min"])
                cand_max = float(ev_c["delta_max"])
                candidates_evaluated += 1
                if cand_min < best_min:
                    best_min = cand_min
                    best_min_orient = orient.copy()
                    best_min_prov = {"init": int(r), "sweep": int(sweep), "block": int(j), "accepted": False}
                if cand_max > best_max:
                    best_max = cand_max
                    best_max_orient = orient.copy()
                    best_max_prov = {"init": int(r), "sweep": int(sweep), "block": int(j), "accepted": False}
                if (cand_min < cur_min - SWAP_TOL) or (cand_max > cur_max + SWAP_TOL):
                    cur_min = cand_min
                    cur_max = cand_max
                    improved = True
                    accepted_swaps += 1
                    # orient[j] remains new_o and p1/p2 remain updated
                else:
                    # revert flip
                    p1[:, t0] -= delta0 * col1
                    p1[:, t1] += delta0 * col1
                    p2[:, t0] -= delta0 * col2
                    p2[:, t1] += delta0 * col2
                    orient[j] = old_o
            if not improved:
                break
        Yend = make_training_labels(problem, orient)
        p1_end = H1 @ Yend
        p2_end = H2 @ Yend
        parity = float(max(np.max(np.abs(p1 - p1_end)), np.max(np.abs(p2 - p2_end))))
        max_incremental_direct_parity = max(max_incremental_direct_parity, parity)
        init_records.append({
            "init_index": int(r),
            "accepted_swaps": int(accepted_swaps),
            "sweeps_run": int(sweeps_run),
            "final_min": float(cur_min),
            "final_max": float(cur_max),
            "incremental_direct_parity": parity,
        })

    if best_min_orient is None or best_max_orient is None:
        raise RuntimeError("no candidates evaluated")
    # Reconstruct exact binary witnesses deterministically from best orientations.
    Ytr_min = make_training_labels(problem, best_min_orient)
    cond_min = conditional_test_extrema(problem, H1, H2, Ytr_min, return_labels=True)
    Yte_min = cond_min["Y_test_min"]
    ver_min = verify_binary_completion(problem, H1, H2, Ytr_min, Yte_min)
    Ytr_max = make_training_labels(problem, best_max_orient)
    cond_max = conditional_test_extrema(problem, H1, H2, Ytr_max, return_labels=True)
    Yte_max = cond_max["Y_test_max"]
    ver_max = verify_binary_completion(problem, H1, H2, Ytr_max, Yte_max)
    witness_min_delta = float(ver_min["delta_direct"])
    witness_max_delta = float(ver_max["delta_direct"])
    # Search-tracked best values must agree with independently reconstructed direct witnesses.
    track_min_parity = abs(witness_min_delta - best_min)
    track_max_parity = abs(witness_max_delta - best_max)
    if track_min_parity > ALG_TOL or track_max_parity > ALG_TOL:
        raise RuntimeError(
            f"tracked search extrema mismatch witness direct: {track_min_parity},{track_max_parity}"
        )
    if not ver_min["passed"] or not ver_max["passed"]:
        raise RuntimeError("witness binary/observed/parity verification failed")
    opposite_measurement_parity = float(
        np.max(np.abs(ver_min["z"] @ problem["A"].T - ver_max["z"] @ problem["A"].T))
    )
    robust_ambiguous = bool(witness_min_delta < -CERT_EPS and witness_max_delta > CERT_EPS)
    raw_opposite = bool(witness_min_delta < -SIGN_EPS and witness_max_delta > SIGN_EPS)
    numerical_tie = bool(
        abs(witness_min_delta) <= CERT_EPS or abs(witness_max_delta) <= CERT_EPS
    )
    classification = "PROVABLY AMBIGUOUS" if robust_ambiguous else "UNRESOLVED"
    return {
        "seed": int(seed),
        "classification": classification,
        "robust_opposite_sign": robust_ambiguous,
        "raw_opposite_sign": raw_opposite,
        "numerical_tie_endpoint": numerical_tie,
        "best_min_delta": witness_min_delta,
        "best_max_delta": witness_max_delta,
        "search_tracked_best_min": float(best_min),
        "search_tracked_best_max": float(best_max),
        "tracked_witness_min_parity": float(track_min_parity),
        "tracked_witness_max_parity": float(track_max_parity),
        "margin_min": float(-witness_min_delta),
        "margin_max": float(witness_max_delta),
        "opposite_witness_measurement_parity": opposite_measurement_parity,
        "n_initializations": int(len(inits)),
        "n_mixed_train_blocks": int(n_mixed),
        "candidates_evaluated": int(candidates_evaluated),
        "max_incremental_direct_parity": float(max_incremental_direct_parity),
        "witness_min_verification": {k: v for k, v in ver_min.items() if k != "z"},
        "witness_max_verification": {k: v for k, v in ver_max.items() if k != "z"},
        "witness_min_provenance": best_min_prov,
        "witness_max_provenance": best_max_prov,
        "init_records": init_records,
        "Y_train_neg": Ytr_min,
        "Y_test_neg": Yte_min,
        "Y_train_pos": Ytr_max,
        "Y_test_pos": Yte_max,
        "witness_neg_sha256": array_sha256(np.concatenate([Ytr_min.reshape(-1), Yte_min.reshape(-1)]).astype(np.uint8)),
        "witness_pos_sha256": array_sha256(np.concatenate([Ytr_max.reshape(-1), Yte_max.reshape(-1)]).astype(np.uint8)),
    }


# ---------------------------------------------------------------------------
# Erratum / ordering checks (Task C); independent pure NumPy verification
# ---------------------------------------------------------------------------

def verify_literal_kronecker_ordering(
    H1: np.ndarray, H2: np.ndarray, Y_train: np.ndarray, Y_test: np.ndarray
) -> dict[str, Any]:
    """Check observation-major stacking requires L_obs ⊗ I_T, not I_T ⊗ L_obs."""
    H1 = np.asarray(H1, dtype=np.float64)
    H2 = np.asarray(H2, dtype=np.float64)
    Ytr = np.asarray(Y_train, dtype=np.float64)
    Yte = np.asarray(Y_test, dtype=np.float64)
    n_tr, n_te, target_len = H1.shape[1], H1.shape[0], Ytr.shape[1]
    y = np.concatenate([Ytr.reshape(-1), Yte.reshape(-1)])
    eye_te = np.eye(n_te)
    eye_t = np.eye(target_len)
    L1_obs = np.hstack([-H1, eye_te])
    L2_obs = np.hstack([-H2, eye_te])
    L1_correct = np.kron(L1_obs, eye_t)
    L2_correct = np.kron(L2_obs, eye_t)
    residual1 = (Yte - H1 @ Ytr).reshape(-1)
    residual2 = (Yte - H2 @ Ytr).reshape(-1)
    correct1_parity = float(np.max(np.abs(L1_correct @ y - residual1)))
    correct2_parity = float(np.max(np.abs(L2_correct @ y - residual2)))
    L1_wrong = np.kron(eye_t, L1_obs)
    wrong_shape_ok = L1_wrong.shape == L1_correct.shape
    wrong_diff = float(np.max(np.abs(L1_wrong @ y - residual1))) if wrong_shape_ok else float("inf")
    Gap_literal = L1_correct.T @ L1_correct - L2_correct.T @ L2_correct
    Gap_obs = L1_obs.T @ L1_obs - L2_obs.T @ L2_obs
    Gap_kron = np.kron(Gap_obs, eye_t)
    gap_kron_diff = float(np.max(np.abs(Gap_literal - Gap_kron)))
    delta_direct = (
        float(np.sum((Yte - H1 @ Ytr) ** 2) - np.sum((Yte - H2 @ Ytr) ** 2))
        / float(n_te * target_len)
    )
    delta_quad = float(y @ (Gap_literal @ y) / float(n_te * target_len))
    return {
        "correct_ordering_parity_max_abs": float(max(correct1_parity, correct2_parity)),
        "wrong_ordering_shape_same": bool(wrong_shape_ok),
        "wrong_ordering_residual_diff_max_abs": float(wrong_diff),
        "gap_literal_vs_kron_diff_max_abs": float(gap_kron_diff),
        "delta_direct_vs_literal_quad_abs": abs(delta_direct - delta_quad),
        "passed": bool(
            max(correct1_parity, correct2_parity) <= ALG_TOL
            and gap_kron_diff <= ALG_TOL
            and abs(delta_direct - delta_quad) <= ALG_TOL
            and (not wrong_shape_ok or wrong_diff > 1e-6)
            and wrong_shape_ok
        ),
    }

def hidden_label_search_guard() -> dict[str, Any]:
    """AST/signature guard: Task B search path references no hidden-label helpers/args."""
    import ast

    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    restricted_functions = {
        "prepare_primary_problem",
        "make_training_labels",
        "initial_training_orientations",
        "conditional_test_opt_from_predictions",
        "conditional_test_extrema",
        "verify_binary_completion",
        "search_constructive_ambiguity",
    }
    banned_names = {
        "generate_hidden_labels",
        "generate_screen_base",
        "build_small_case_operators_and_labels",
        "Y_hidden",
        "hidden",
        "hidden_labels",
        "full_labels",
        "make_observed_block_supervision_for_split",
        "exhaustive_support_reference",
    }
    suspicious_args: dict[str, list[str]] = {}
    suspicious_names: dict[str, list[str]] = {}
    found_restricted: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in restricted_functions:
            found_restricted.append(node.name)
            bad_args = [a.arg for a in node.args.args + node.args.kwonlyargs if a.arg in banned_names]
            if bad_args:
                suspicious_args[node.name] = bad_args
            names = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    names.add(sub.id)
                elif isinstance(sub, ast.Attribute):
                    names.add(sub.attr)
            bad = sorted(names & banned_names)
            if bad:
                suspicious_names[node.name] = bad
    passed = bool(
        sorted(found_restricted) == sorted(restricted_functions)
        and not suspicious_args
        and not suspicious_names
    )
    return {
        "passed": passed,
        "restricted_functions_found": sorted(found_restricted),
        "suspicious_args": suspicious_args,
        "suspicious_references": suspicious_names,
        "banned_names_checked": sorted(banned_names),
    }
