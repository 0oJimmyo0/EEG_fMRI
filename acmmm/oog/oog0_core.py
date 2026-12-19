"""Frozen OOG-0 synthetic design, analytical baselines, metrics, and guards.

Protocol: acmmm/paper_b/oog/OOG_0_PROTOCOL_FREEZE.md
This module implements independently derived analytical linear baselines. It is not an
official reproduction of any deep inverse-problem/aggregate-observation implementation.
No neural architectures are used.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.linalg

# Frozen constants from OOG_0_PROTOCOL_FREEZE.md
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
EXPECTED_REGIME_RANK = {
    "single_rank_deficient": 8,
    "redundant_operators": 8,
    "complementary_full": 32,
    "complementary_partial": 24,
    "heldout_inside_identifiable": 24,
    "heldout_with_unidentified": 24,
}
FORBIDDEN_NON_ORACLE_KEYS = {
    "z",
    "z_train",
    "z_val",
    "z_assess",
    "z_assessment",
    "latent",
    "latent_target",
    "fine_target",
    "fine_targets",
    "eta",
    "eta_std",
}


# ---------------------------------------------------------------------------
# Operators and conditional-mean mapping
# ---------------------------------------------------------------------------

def dct_orthonormal_matrix(n: int) -> np.ndarray:
    """Return the n x n orthonormal DCT-II matrix with the frozen formula."""
    C = np.empty((n, n), dtype=np.float64)
    j = np.arange(n, dtype=np.float64)[:, None]
    k = np.arange(n, dtype=np.float64)[None, :]
    C[:] = np.sqrt(2.0 / n) * np.cos(np.pi * (j + 0.5) * k / n)
    C[:, 0] = 1.0 / np.sqrt(n)
    return C


def build_condition_matrix() -> np.ndarray:
    """Frozen 32x16 known conditional-mean mapping M: z = M x + eta."""
    C32 = dct_orthonormal_matrix(Q)
    return np.array(C32[:, :P], dtype=np.float64, copy=True)


def _block_operator(pattern: Sequence[float]) -> np.ndarray:
    pat = np.asarray(pattern, dtype=np.float64)
    if pat.shape != (BLOCK_SIZE,):
        raise ValueError(f"block pattern must have length {BLOCK_SIZE}")
    A = np.zeros((NUM_BLOCKS, Q), dtype=np.float64)
    for b in range(NUM_BLOCKS):
        A[b, b * BLOCK_SIZE : (b + 1) * BLOCK_SIZE] = pat
    return A


def build_core_operators() -> dict[str, np.ndarray]:
    """Frozen core operators, redundant family, orthogonal maps, and M."""
    ops: dict[str, np.ndarray] = {}
    ops["A_avg"] = _block_operator([0.5, 0.5, 0.5, 0.5])
    ops["A_sub"] = _block_operator([1.0, 0.0, 0.0, 0.0])
    ops["A_filt1"] = _block_operator([0.5, 0.5, -0.5, -0.5])
    ops["A_filt2"] = _block_operator([0.5, -0.5, 0.5, -0.5])
    ops["A_sub2"] = _block_operator([0.0, 1.0, 0.0, 0.0])
    ops["A_held_in"] = _block_operator([0.0, 0.0, 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)])
    ops["A_held_out"] = _block_operator([0.0, 0.0, 1.0, 0.0])

    C8 = dct_orthonormal_matrix(NUM_BLOCKS)
    P8 = np.roll(np.eye(NUM_BLOCKS, dtype=np.float64), 1, axis=0)
    S8 = np.diag([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    Qs = (np.eye(NUM_BLOCKS), C8, P8, S8 @ C8)
    for k, Qk in enumerate(Qs):
        ops[f"Q{k}"] = np.array(Qk, dtype=np.float64, copy=True)
        ops[f"A_red_{k}"] = Qk @ ops["A_avg"]
    ops["M"] = build_condition_matrix()
    return ops


_OPERATORS = build_core_operators()


def get_operators() -> dict[str, np.ndarray]:
    """Return independent copies of the frozen operator registry."""
    return {k: np.array(v, copy=True) for k, v in _OPERATORS.items()}


def _pack_slots(names_or_mats: Sequence[Any], ops: Mapping[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    out: list[np.ndarray] = []
    for item in names_or_mats:
        if isinstance(item, str):
            if item not in ops:
                raise ValueError(f"unknown operator name: {item}")
            out.append(np.array(ops[item], copy=True))
        else:
            out.append(np.array(item, dtype=np.float64, copy=True))
    return tuple(out)


def training_slots(
    regime: str,
    mode: str,
    ops: Mapping[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, ...]:
    """Return frozen TRUE operator slots for a regime/mode."""
    if ops is None:
        ops = _OPERATORS
    if regime not in REGIMES:
        raise ValueError(f"unknown regime: {regime}")
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    if mode == "repeated":
        if regime == "single_rank_deficient":
            return _pack_slots(["A_avg", "A_avg", "A_avg", "A_avg"], ops)
        if regime == "redundant_operators":
            return _pack_slots([f"A_red_{k}" for k in range(4)], ops)
        if regime == "complementary_full":
            return _pack_slots(["A_avg", "A_sub", "A_filt1", "A_filt2"], ops)
        # partial / heldout regimes share the partial training design
        return _pack_slots(["A_avg", "A_sub", "A_filt1", "A_sub2"], ops)
    # independent mode
    if regime == "single_rank_deficient":
        return _pack_slots(["A_avg"], ops)
    if regime == "redundant_operators":
        return _pack_slots([f"A_red_{k}" for k in range(4)], ops)
    if regime == "complementary_full":
        return _pack_slots(["A_avg", "A_sub", "A_filt1", "A_filt2"], ops)
    return _pack_slots(["A_avg", "A_sub", "A_filt1", "A_sub2"], ops)


def regime_slots(
    regime: str,
    mode: str,
    metadata_mode: str = "correct",
    ops: Mapping[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, ...]:
    """Return frozen fit-operator slots for correct or deliberately mismatched metadata."""
    true_slots = training_slots(regime, mode, ops)
    if metadata_mode == "correct":
        return tuple(np.array(a, copy=True) for a in true_slots)
    if metadata_mode != "mismatched":
        raise ValueError(f"unknown metadata_mode: {metadata_mode}")
    if regime == "single_rank_deficient":
        if ops is None:
            ops = _OPERATORS
        return tuple(np.array(ops["A_filt2"], copy=True) for _ in true_slots)
    K = len(true_slots)
    return tuple(np.array(true_slots[(k + 1) % K], copy=True) for k in range(K))


def unique_slot_operators(slots: Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:
    """Deduplicate exact or numerically equal (tol 1e-12) slot matrices preserving order."""
    unique: list[np.ndarray] = []
    for A in slots:
        if not any(np.max(np.abs(A - B)) <= 1e-12 for B in unique):
            unique.append(np.array(A, copy=True))
    return tuple(unique)


def validate_operator(A: np.ndarray, name: str = "operator") -> None:
    """Fail-closed operator shape/finite/rank validation (rank must be 8)."""
    if not isinstance(A, np.ndarray) or A.ndim != 2 or A.shape != (OP_ROWS, Q):
        raise ValueError(f"{name}: expected shape {(OP_ROWS, Q)}, got {getattr(A, 'shape', None)}")
    if not np.all(np.isfinite(A)):
        raise ValueError(f"{name}: non-finite operator entries")
    rank = int(np.linalg.matrix_rank(A, tol=1e-9))
    if rank != OP_ROWS:
        raise ValueError(f"{name}: rank {rank} != full row rank {OP_ROWS}")


def validate_fit_slots(
    regime: str,
    mode: str,
    metadata_mode: str,
    slots: Sequence[np.ndarray],
) -> None:
    """Fail-closed check that provided fit operator slots match frozen metadata exactly."""
    expected = regime_slots(regime, mode, metadata_mode)
    if len(slots) != len(expected):
        raise ValueError(f"incorrect operator count for {regime}/{mode}/{metadata_mode}: {len(slots)} vs {len(expected)}")
    for k, (A, E) in enumerate(zip(slots, expected)):
        validate_operator(np.asarray(A), f"slot[{k}]")
        if np.max(np.abs(np.asarray(A, dtype=np.float64) - E)) > 1e-12:
            raise ValueError(f"incorrect operator matrix/order in slot[{k}] for {regime}/{mode}/{metadata_mode}")


def validate_design_rank(regime: str, slots: Sequence[np.ndarray]) -> int:
    """Fail-closed rank classification check for a supplied operator slot design."""
    unique = unique_slot_operators(slots)
    for k, A in enumerate(unique):
        validate_operator(A, f"{regime}/unique[{k}]")
    stack = np.vstack(unique)
    rank = int(np.linalg.matrix_rank(stack, tol=1e-9))
    expected = EXPECTED_REGIME_RANK[regime]
    if rank != expected:
        raise ValueError(f"rank misclassification for {regime}: computed {rank}, expected {expected}")
    return rank


def validate_regime_design(regime: str, mode: str) -> int:
    """Validate frozen design rank and held-out probe projections; return rank."""
    slots = unique_slot_operators(training_slots(regime, mode))
    rank = validate_design_rank(regime, slots)
    # Held-out probe membership checks for partial design
    if regime in {"complementary_partial", "heldout_inside_identifiable", "heldout_with_unidentified"}:
        P_U = projector_info(regime, mode)["P_U"]
        residual_in = np.max(np.abs(P_U @ _OPERATORS["A_held_in"].T - _OPERATORS["A_held_in"].T))
        residual_out = np.max(np.abs(P_U @ _OPERATORS["A_held_out"].T - _OPERATORS["A_held_out"].T))
        if residual_in > 1e-10 or residual_out <= 1e-3:
            raise ValueError(
                f"rank/probe misclassification for {regime}: held_in residual {residual_in}, held_out residual {residual_out}"
            )
    return rank


def supervision_budget(regime: str, mode: str, n_samples: int) -> dict[str, int]:
    """Report sample count, measurement count, operator slots, scalar supervision budget."""
    slots = training_slots(regime, mode)
    K = len(slots)
    if mode == "repeated":
        rows_per_sample = int(sum(A.shape[0] for A in slots))
    else:
        # exactly one slot per sample in independent mode; all slots have 8 rows
        rows_per_sample = int(slots[0].shape[0])
    total = int(rows_per_sample * n_samples)
    return {
        "n_samples": int(n_samples),
        "slots": K,
        "unique_operators": len(unique_slot_operators(slots)),
        "rows_per_slot": OP_ROWS,
        "rows_per_sample": rows_per_sample,
        "total_scalar_supervision": total,
        "total_scalar_measurements": int(total),
    }


def validate_budget_values(budget_a: Mapping[str, Any], budget_b: Mapping[str, Any]) -> None:
    """Fail-closed scalar supervision budget equality check on budget dictionaries."""
    for key in ("rows_per_sample", "total_scalar_supervision", "total_scalar_measurements"):
        if int(budget_a[key]) != int(budget_b[key]):
            raise ValueError(
                f"unequal supervision budget field {key}: {budget_a[key]} vs {budget_b[key]}"
            )


def validate_budget_pair(regime_a: str, regime_b: str, mode: str, n_samples: int) -> None:
    """Fail-closed matched scalar supervision budget check."""
    ba = supervision_budget(regime_a, mode, n_samples)
    bb = supervision_budget(regime_b, mode, n_samples)
    try:
        validate_budget_values(ba, bb)
    except ValueError as exc:
        raise ValueError(
            f"unequal supervision budget comparing {regime_a} vs {regime_b} at mode={mode}, N={n_samples}: {exc}"
        ) from exc


def projector_info(regime: str, mode: str, ops: Mapping[str, np.ndarray] | None = None) -> dict[str, Any]:
    """Frozen true-design projector/nullspace information and spectrum."""
    slots = unique_slot_operators(training_slots(regime, mode, ops))
    stack = np.vstack(slots)
    S = stack.T @ stack
    evals, evecs = np.linalg.eigh(0.5 * (S + S.T))
    tol = 1e-9 * max(1.0, float(np.max(evals)))
    mask = evals > tol
    U_basis = np.array(evecs[:, mask], copy=True)
    N_basis = np.array(evecs[:, ~mask], copy=True)
    P_U = U_basis @ U_basis.T if U_basis.size else np.zeros((Q, Q), dtype=np.float64)
    P_N = np.eye(Q, dtype=np.float64) - P_U
    rank = int(np.sum(mask))
    null_dim = Q - rank
    svals = np.linalg.svd(stack, compute_uv=False)
    nz_svals = svals[svals > tol]
    cond = float(nz_svals[0] / nz_svals[-1]) if nz_svals.size and nz_svals[-1] > 0 else float("inf")
    return {
        "rank": rank,
        "null_dim": null_dim,
        "U_basis": U_basis,
        "N_basis": N_basis,
        "P_U": P_U,
        "P_N": P_N,
        "S": S,
        "stack_svals": svals,
        "nonzero_svals": nz_svals,
        "nonzero_cond": cond,
        "unique_slots": slots,
        "operator_singular_values": {f"slot{k}": np.linalg.svd(A, compute_uv=False) for k, A in enumerate(slots)},
    }


def analysis_design_summary() -> dict[str, Any]:
    """Serializable design spectra/rank table for reports and receipts."""
    out: dict[str, Any] = {}
    for mode in MODES:
        out[mode] = {}
        for regime in REGIMES:
            info = projector_info(regime, mode)
            out[mode][regime] = {
                "rank": info["rank"],
                "null_dim": info["null_dim"],
                "unique_operator_count": len(info["unique_slots"]),
                "stack_singular_values": [float(x) for x in info["stack_svals"]],
                "nonzero_singular_values": [float(x) for x in info["nonzero_svals"]],
                "nonzero_condition_number": info["nonzero_cond"],
                "operator_singular_values": {
                    k: [float(x) for x in v] for k, v in info["operator_singular_values"].items()
                },
                "budget_N512": supervision_budget(regime, mode, 512),
            }
    return out


# ---------------------------------------------------------------------------
# Deterministic data generation and non-oracle observations
# ---------------------------------------------------------------------------

def _stream_rng(seed: int, role: str, stream_code: int) -> np.random.Generator:
    return np.random.default_rng([BASE_SEED, int(seed), int(ROLE_CODES[role]), int(stream_code)])


def generate_base_split(seed: int, role: str, ops: Mapping[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Deterministically generate full base pool for one seed/role (max protocol sizes)."""
    if ops is None:
        ops = _OPERATORS
    n = ROLE_MAX_N[role]
    x = _stream_rng(seed, role, 1).standard_normal((n, P)).astype(np.float64)
    eta_std = _stream_rng(seed, role, 2).standard_normal((n, Q)).astype(np.float64)
    eps_std = _stream_rng(seed, role, 3).standard_normal((n, Q)).astype(np.float64)
    perturb_std = _stream_rng(seed, role, 4).standard_normal((Q, P)).astype(np.float64)
    z = x @ ops["M"].T + SIGMA_ETA * eta_std
    group_offset = ROLE_GROUP_OFFSET[role]
    group_ids = (seed * 1_000_000 + group_offset + (np.arange(n) // GROUP_SIZE)).astype(np.int64)
    return {
        "x": x,
        "z": z,
        "eta_std": eta_std,
        "eps_std": eps_std,
        "perturb_std": perturb_std,
        "group_ids": group_ids,
    }


def _sigma_obs(noise_arm: str) -> float:
    if noise_arm == "noisy":
        return SIGMA_OBS_NOISY
    if noise_arm == "noiseless":
        return SIGMA_OBS_NOISELESS
    raise ValueError(f"unknown noise_arm: {noise_arm}")


@dataclass(frozen=True)
class NonOracleObservations:
    """Coarse observations available to non-oracle methods (no fine z/eta fields)."""

    role: str
    regime: str
    mode: str
    metadata_mode: str
    noise_arm: str
    n_source_samples: int
    slots: tuple[np.ndarray, ...]
    x: np.ndarray
    slot_sample_idx: tuple[np.ndarray, ...]
    slot_y: tuple[np.ndarray, ...]


def _forbidden_keys_in(obj: Any, _seen: set[int] | None = None) -> list[str]:
    if _seen is None:
        _seen = set()
    if id(obj) in _seen:
        return []
    _seen.add(id(obj))
    bad: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in FORBIDDEN_NON_ORACLE_KEYS:
                bad.append(k)
            bad.extend(_forbidden_keys_in(v, _seen))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            bad.extend(_forbidden_keys_in(v, _seen))
    elif hasattr(obj, "__dataclass_fields__"):
        for f in fields(obj):
            if f.name.lower() in FORBIDDEN_NON_ORACLE_KEYS:
                bad.append(f.name)
            bad.extend(_forbidden_keys_in(getattr(obj, f.name), _seen))
    return bad


def guard_non_oracle_payload(obj: Any) -> None:
    """Fail-closed guard: non-oracle payloads/methods must not expose fine-target fields."""
    bad = _forbidden_keys_in(obj)
    if bad:
        raise ValueError(f"target leakage guard: forbidden fine-target fields present: {sorted(set(bad))}")


def validate_non_oracle_observations(obs: NonOracleObservations) -> None:
    """Fail-closed structural metadata/operator/y validation for observations."""
    if not isinstance(obs, NonOracleObservations):
        raise TypeError("expected NonOracleObservations")
    guard_non_oracle_payload(obs)
    if obs.regime not in REGIMES or obs.mode not in MODES:
        raise ValueError("invalid regime/mode")
    if obs.metadata_mode not in {"correct", "mismatched"}:
        raise ValueError("invalid metadata_mode")
    if obs.noise_arm not in NOISE_ARMS:
        raise ValueError("invalid noise_arm")
    if obs.x.ndim != 2 or obs.x.shape != (obs.n_source_samples, P) or not np.all(np.isfinite(obs.x)):
        raise ValueError("invalid observation x")
    validate_fit_slots(obs.regime, obs.mode, obs.metadata_mode, obs.slots)
    if len(obs.slot_sample_idx) != len(obs.slots) or len(obs.slot_y) != len(obs.slots):
        raise ValueError("slot metadata length mismatch")
    total_pairs = 0
    for k, (idx, y) in enumerate(zip(obs.slot_sample_idx, obs.slot_y)):
        idx = np.asarray(idx)
        y = np.asarray(y)
        if idx.ndim != 1 or y.ndim != 2 or y.shape != (idx.size, OP_ROWS):
            raise ValueError(f"invalid slot[{k}] index/y shape")
        if idx.size == 0:
            raise ValueError(f"empty slot[{k}]")
        if not np.issubdtype(idx.dtype, np.integer):
            raise ValueError(f"slot[{k}] indices must be integer")
        if idx.min() < 0 or idx.max() >= obs.n_source_samples:
            raise ValueError(f"slot[{k}] index out of range")
        if len(set(idx.tolist())) != idx.size:
            raise ValueError(f"slot[{k}] duplicate sample indices")
        if not np.all(np.isfinite(y)):
            raise ValueError(f"slot[{k}] non-finite coarse targets")
        total_pairs += idx.size
    expected_total = supervision_budget(obs.regime, obs.mode, obs.n_source_samples)["total_scalar_supervision"] // OP_ROWS
    if total_pairs != expected_total:
        raise ValueError(f"supervision budget mismatch: observation pairs {total_pairs} != {expected_total}")


def make_non_oracle_observations(
    base: Mapping[str, np.ndarray],
    role: str,
    regime: str,
    mode: str,
    noise_arm: str,
    metadata_mode: str = "correct",
    n_samples: int | None = None,
) -> NonOracleObservations:
    """Build coarse y/operator observations from a generated base split (z discarded from object)."""
    if role not in ROLE_CODES:
        raise ValueError(f"unknown role: {role}")
    n_avail = base["x"].shape[0]
    n = n_avail if n_samples is None else int(n_samples)
    if n <= 0 or n > n_avail:
        raise ValueError(f"invalid n_samples {n} for role {role} available {n_avail}")
    sigma_obs = _sigma_obs(noise_arm)
    true_slots = training_slots(regime, mode)
    fit_slots = regime_slots(regime, mode, metadata_mode)
    if len(true_slots) != len(fit_slots):
        raise ValueError("fit/true slot count mismatch")
    x = np.array(base["x"][:n], dtype=np.float64, copy=True)
    z = np.array(base["z"][:n], dtype=np.float64, copy=True)
    eps_std = np.array(base["eps_std"][:n], dtype=np.float64, copy=True)

    idx_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    if mode == "repeated":
        if len(true_slots) != 4:
            raise ValueError("repeated mode requires four frozen slots")
        all_idx = np.arange(n, dtype=np.int64)
        for k, A in enumerate(true_slots):
            eps = sigma_obs * eps_std[:, 8 * k : 8 * (k + 1)]
            y = z @ A.T + eps
            idx_list.append(all_idx.copy())
            y_list.append(np.asarray(y, dtype=np.float64))
    else:
        K = len(true_slots)
        for k, A in enumerate(true_slots):
            idx = np.arange(k, n, K, dtype=np.int64)
            eps = sigma_obs * eps_std[idx, 0:8]
            y = z[idx] @ A.T + eps
            idx_list.append(idx)
            y_list.append(np.asarray(y, dtype=np.float64))
    obs = NonOracleObservations(
        role=role,
        regime=regime,
        mode=mode,
        metadata_mode=metadata_mode,
        noise_arm=noise_arm,
        n_source_samples=n,
        slots=tuple(fit_slots),
        x=x,
        slot_sample_idx=tuple(idx_list),
        slot_y=tuple(y_list),
    )
    validate_non_oracle_observations(obs)
    return obs


def validate_split_groups(seed: int) -> None:
    """Fail-closed group-disjointness/role count checks for frozen roles."""
    g_tr = generate_base_split(seed, "train")["group_ids"]
    g_va = generate_base_split(seed, "validation")["group_ids"]
    g_as = generate_base_split(seed, "assessment")["group_ids"]
    sets = {"train": set(g_tr.tolist()), "validation": set(g_va.tolist()), "assessment": set(g_as.tolist())}
    if len(sets["train"] & sets["validation"]) or len(sets["train"] & sets["assessment"]) or len(sets["validation"] & sets["assessment"]):
        raise ValueError("group leakage across roles")
    if len(g_va) != N_VAL or len(g_as) != N_ASSESS:
        raise ValueError("unexpected validation/assessment sizes")
    for N in N_TRAIN_SIZES:
        g_sub = g_tr[:N]
        if len(set(g_sub.tolist())) != N // GROUP_SIZE:
            raise ValueError(f"unexpected train group count for N={N}")
        for grp in np.unique(g_sub):
            if int(np.sum(g_sub == grp)) != GROUP_SIZE:
                raise ValueError("incomplete train group")


# ---------------------------------------------------------------------------
# Analytical linear baselines and selection
# ---------------------------------------------------------------------------

def _slot_training_sums(obs: NonOracleObservations) -> dict[str, Any]:
    """Compute exact common observation-normal summaries over all observation pairs.

    For J(W;lam)=sum_r ||A_r W x_r - y_r||^2 + lam ||W||_F^2, the exact normal
    operator in column-major vec(W) is H = sum_r (x_r x_r^T kron A_r^T A_r)
    = sum_slots kron(X_k, A_k^T A_k), and rhs = vec(sum_r A_r^T y_r x_r^T).
    Note: the heterogeneous-pair product does not generally factor as S W X.
    """
    K = len(obs.slots)
    H = np.zeros((Q * P, Q * P), dtype=np.float64)
    X_total = np.zeros((P, P), dtype=np.float64)
    C = np.zeros((Q, P), dtype=np.float64)
    direct_TX = np.zeros((Q, P), dtype=np.float64)
    slot_structs: list[dict[str, Any]] = []
    total_pairs = 0
    for k, (A, idx, y) in enumerate(zip(obs.slots, obs.slot_sample_idx, obs.slot_y)):
        A = np.asarray(A, dtype=np.float64)
        idx = np.asarray(idx, dtype=np.int64)
        y = np.asarray(y, dtype=np.float64)
        X_idx = obs.x[idx]
        Xk = X_idx.T @ X_idx
        YTX = y.T @ X_idx  # 8 x 16
        A_pinv = np.linalg.pinv(A)  # 32 x 8
        T = y @ A_pinv.T  # n_k x 32 pseudo-target rows
        pseudo_TX = T.T @ X_idx  # 32 x 16
        n_k = int(idx.size)
        total_pairs += n_k
        H += np.kron(Xk, A.T @ A)
        X_total += Xk
        C += A.T @ YTX
        direct_TX += pseudo_TX
        slot_structs.append(
            {
                "A": A,
                "A_pinv": A_pinv,
                "idx": idx,
                "Xk": Xk,
                "YTX": YTX,
                "pseudo_TX": pseudo_TX,
                "n_k": n_k,
            }
        )
    return {
        "H": H,
        "rhs": C.reshape(-1, order="F").copy(),
        "X": X_total,
        "C": C,
        "direct_TX": direct_TX,
        "slots": slot_structs,
        "total_pairs": total_pairs,
        "weights": np.array([s["n_k"] / total_pairs for s in slot_structs], dtype=np.float64),
    }


def _range_eig_np(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Restrict symmetric PSD normal matrix to its numerical range (drop zero modes).

    For our objective rhs lies in range(H); nullspace modes have exact solution zero under
    the ridge penalty, but a 1/lambda amplification of floating-point nullspace leakage at
    tiny lambda (1e-8) would otherwise dominate numerical solutions. Thresholding numerical
    zero modes is an implementation-stability correction, not an objective change.
    """
    H_sym = 0.5 * (H + H.T)
    h_vals, U_h = np.linalg.eigh(H_sym)
    tol = 1e-10 * max(1.0, float(np.max(np.abs(h_vals))))
    mask = h_vals > tol
    if not np.any(mask):
        raise ValueError("normal matrix has empty numerical range")
    return np.asarray(h_vals[mask], dtype=np.float64), np.asarray(U_h[:, mask], dtype=np.float64)


def _solve_aggregate_from_eig(
    h_vals: np.ndarray,
    U_h: np.ndarray,
    rhs: np.ndarray,
    lam: float,
) -> np.ndarray:
    rhsv = np.asarray(rhs, dtype=np.float64)
    denom = np.maximum(h_vals, 0.0) + float(lam)
    if np.any(denom <= 0):
        raise ValueError("non-positive ridge denominator")
    coeff = (U_h.T @ rhsv) / denom
    w = U_h @ coeff
    return w.reshape((Q, P), order="F").astype(np.float64)


def solve_aggregate_ridge_eig(
    H: np.ndarray,
    rhs: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Analytical eigen-solver for exact aggregate normal system (H + lam I) vec(W) = rhs."""
    h_vals, U_h = _range_eig_np(H)
    return _solve_aggregate_from_eig(h_vals, U_h, np.asarray(rhs, dtype=np.float64), lam)


def _obs_consistent_range_setup(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precompute range basis/reduced system for separate obs-consistent SPD solver."""
    H_sym = 0.5 * (H + H.T)
    h_vals, U_h = scipy.linalg.eigh(H_sym)
    tol = 1e-10 * max(1.0, float(np.max(np.abs(h_vals))))
    U_r = np.asarray(U_h[:, h_vals > tol], dtype=np.float64)
    if U_r.shape[1] == 0:
        raise ValueError("normal matrix has empty numerical range")
    H_red = U_r.T @ H_sym @ U_r
    return U_r, 0.5 * (H_red + H_red.T)


def _solve_obs_consistent_from_setup(
    U_r: np.ndarray,
    H_red: np.ndarray,
    rhs: np.ndarray,
    lam: float,
) -> np.ndarray:
    coeff = scipy.linalg.solve(
        H_red + float(lam) * np.eye(H_red.shape[0], dtype=np.float64),
        U_r.T @ np.asarray(rhs, dtype=np.float64),
        assume_a="pos",
        check_finite=False,
    )
    return (U_r @ coeff).reshape((Q, P), order="F").astype(np.float64)


def solve_obs_consistent_ridge_kron(
    H: np.ndarray,
    rhs: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Separate solver route for same objective: SciPy eigen range + dense SPD solve."""
    U_r, H_red = _obs_consistent_range_setup(H)
    return _solve_obs_consistent_from_setup(U_r, H_red, rhs, lam)


def solve_aggregate_ls_pinv_reference(H: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Minimum-norm unpenalized LS reference (lambda=0) via range eigen truncation."""
    H_sym = 0.5 * (H + H.T)
    h_vals, U_h = np.linalg.eigh(H_sym)
    tol = 1e-10 * max(1.0, float(np.max(np.abs(h_vals))))
    mask = h_vals > tol
    coeff = (U_h[:, mask].T @ np.asarray(rhs, dtype=np.float64)) / h_vals[mask]
    w = U_h[:, mask] @ coeff
    return w.reshape((Q, P), order="F").astype(np.float64)


def _solve_right_ridge(TX: np.ndarray, X: np.ndarray, lam: float) -> np.ndarray:
    """Solve W (X + lam I) = TX for W of shape (out_dim, P)."""
    Mat = 0.5 * (X + X.T) + float(lam) * np.eye(X.shape[0], dtype=np.float64)
    return scipy.linalg.solve(Mat, TX.T, assume_a="pos", check_finite=False).T.astype(np.float64)


def _coarse_val_loss_shared(
    val_obs: NonOracleObservations,
    W: np.ndarray,
    slots: Sequence[np.ndarray] | None = None,
) -> float:
    """Mean squared residual over all validation scalar observations for shared W."""
    use_slots = val_obs.slots if slots is None else slots
    total_sq = 0.0
    count = 0
    xv = val_obs.x
    for A, idx, y in zip(use_slots, val_obs.slot_sample_idx, val_obs.slot_y):
        X_idx = xv[idx]
        pred = X_idx @ (A @ W).T
        res = pred - y
        total_sq += float(np.sum(res * res))
        count += int(y.size)
    return total_sq / max(count, 1)


def _coarse_val_loss_perslot(
    val_obs: NonOracleObservations,
    per_slot_fine_or_coarse: Sequence[np.ndarray],
    use_fine_map: bool,
) -> float:
    """Validation coarse loss for per-slot operator-conditioned models."""
    total_sq = 0.0
    count = 0
    xv = val_obs.x
    for k, (A, idx, y) in enumerate(zip(val_obs.slots, val_obs.slot_sample_idx, val_obs.slot_y)):
        X_idx = xv[idx]
        model = per_slot_fine_or_coarse[k]
        if use_fine_map:
            pred = X_idx @ (A @ model).T
        else:
            pred = X_idx @ model.T
        res = pred - y
        total_sq += float(np.sum(res * res))
        count += int(y.size)
    return total_sq / max(count, 1)


def fit_selected_non_oracle_methods(
    train_obs: NonOracleObservations,
    val_obs: NonOracleObservations,
    lambda_grid: Sequence[float] = LAMBDA_GRID,
) -> dict[str, Any]:
    """Fit all frozen non-oracle baselines with source-only validation lambda selection.

    Accepts ONLY NonOracleObservations (no fine-target z); validates operators/metadata and
    guards payload fields fail-closed.
    """
    validate_non_oracle_observations(train_obs)
    validate_non_oracle_observations(val_obs)
    if train_obs.regime != val_obs.regime or train_obs.mode != val_obs.mode or train_obs.metadata_mode != val_obs.metadata_mode or train_obs.noise_arm != val_obs.noise_arm:
        raise ValueError("train/validation configuration mismatch")
    lambda_grid = tuple(float(x) for x in lambda_grid)
    if lambda_grid != tuple(LAMBDA_GRID):
        raise ValueError("lambda grid must equal frozen LAMBDA_GRID")
    tr = _slot_training_sums(train_obs)
    H, rhs, X = tr["H"], tr["rhs"], tr["X"]
    weights = tr["weights"]
    slots = tr["slots"]
    val_slots = val_obs.slots
    # Validate validation slot matrices/order too
    validate_fit_slots(val_obs.regime, val_obs.mode, val_obs.metadata_mode, val_slots)
    h_vals, U_h = _range_eig_np(H)
    U_obs_r, H_obs_red = _obs_consistent_range_setup(H)

    best: dict[str, dict[str, Any]] = {
        m: {"loss": float("inf"), "lambda": None, "W": None} for m in NON_ORACLE_METHODS
    }
    all_obs_equiv_max_abs = 0.0
    all_obs_equiv_max_rel = 0.0
    per_lambda_equiv: list[dict[str, float]] = []

    for lam in lambda_grid:
        W_direct = _solve_right_ridge(tr["direct_TX"], X, lam)
        W_agg = _solve_aggregate_from_eig(h_vals, U_h, rhs, lam)
        W_obs = _solve_obs_consistent_from_setup(U_obs_r, H_obs_red, rhs, lam)
        diff = float(np.max(np.abs(W_agg - W_obs)))
        rel_frob = float(np.linalg.norm(W_agg - W_obs) / max(1.0, float(np.linalg.norm(W_agg))))
        all_obs_equiv_max_abs = max(all_obs_equiv_max_abs, diff)
        all_obs_equiv_max_rel = max(all_obs_equiv_max_rel, rel_frob)
        per_lambda_equiv.append(
            {
                "lambda": lam,
                "max_abs_W_diff_agg_vs_obs_consistent": diff,
                "relative_frobenius_W_diff": rel_frob,
            }
        )

        # Operator-conditioned fine pseudo-target ridge & per-operator coarse prediction + pinv
        W_cond_parts: list[np.ndarray] = []
        W_pinv_parts: list[np.ndarray] = []
        W_k_list: list[np.ndarray] = []
        B_k_list: list[np.ndarray] = []
        for s in slots:
            Wk = _solve_right_ridge(s["pseudo_TX"], s["Xk"], lam)
            Bk = _solve_right_ridge(s["YTX"], s["Xk"], lam)
            W_cond_parts.append(Wk)
            W_pinv_parts.append(s["A_pinv"] @ Bk)
            W_k_list.append(Wk)
            B_k_list.append(Bk)
        W_cond = sum(w * Wk for w, Wk in zip(weights, W_cond_parts))
        W_pinv = sum(w * Wk for w, Wk in zip(weights, W_pinv_parts))

        cand_losses = {
            "direct_coarse_ridge": _coarse_val_loss_shared(val_obs, W_direct, slots=val_slots),
            "operator_conditioned_ridge": _coarse_val_loss_perslot(val_obs, W_k_list, use_fine_map=True),
            "per_operator_pred_pinv": _coarse_val_loss_perslot(val_obs, B_k_list, use_fine_map=False),
            "aggregate_ridge": _coarse_val_loss_shared(val_obs, W_agg, slots=val_slots),
            "obs_consistent_ridge": _coarse_val_loss_shared(val_obs, W_obs, slots=val_slots),
        }
        cand_W = {
            "direct_coarse_ridge": W_direct,
            "operator_conditioned_ridge": W_cond,
            "per_operator_pred_pinv": W_pinv,
            "aggregate_ridge": W_agg,
            "obs_consistent_ridge": W_obs,
        }
        for m in NON_ORACLE_METHODS:
            loss = float(cand_losses[m])
            if loss < best[m]["loss"]:  # strict <; ascending grid -> tie-break smaller lambda
                best[m]["loss"] = loss
                best[m]["lambda"] = lam
                best[m]["W"] = np.array(cand_W[m], dtype=np.float64, copy=True)

    out: dict[str, Any] = {
        "methods": {},
        "equivalence": {
            "all_lambda_max_abs_W_diff": all_obs_equiv_max_abs,
            "all_lambda_max_relative_frobenius_W_diff": all_obs_equiv_max_rel,
            "per_lambda": per_lambda_equiv,
            "selected_max_abs_W_diff": float(
                np.max(np.abs(best["aggregate_ridge"]["W"] - best["obs_consistent_ridge"]["W"]))
            ),
            "selected_relative_frobenius_W_diff": float(
                np.linalg.norm(best["aggregate_ridge"]["W"] - best["obs_consistent_ridge"]["W"])
                / max(1.0, float(np.linalg.norm(best["aggregate_ridge"]["W"])))
            ),
            "selected_lambda_equal": bool(best["aggregate_ridge"]["lambda"] == best["obs_consistent_ridge"]["lambda"]),
            "selected_validation_mse_diff": float(
                best["aggregate_ridge"]["loss"] - best["obs_consistent_ridge"]["loss"]
            ),
            "formulation_statement": (
                "Both methods minimize J(W;lambda)=sum_r ||A_r W x_r - y_r||_2^2 + lambda ||W||_F^2 "
                "with identical frozen operators/penalty; mathematically the same objective."
            ),
        },
        "weights_used_for_pooled_operator_methods": [float(w) for w in weights],
    }
    for m in NON_ORACLE_METHODS:
        W = best[m]["W"]
        if W is None or W.shape != (Q, P) or not np.all(np.isfinite(W)):
            raise ValueError(f"non-finite/missing selected W for {m}")
        out["methods"][m] = {
            "lambda": float(best[m]["lambda"]),
            "validation_coarse_mse": float(best[m]["loss"]),
            "W": W,
        }
    return out


def fit_oracle_ridge_privileged(
    base_train: Mapping[str, np.ndarray],
    base_val: Mapping[str, np.ndarray],
    n_train: int,
    lambda_grid: Sequence[float] = LAMBDA_GRID,
) -> dict[str, Any]:
    """Explicitly privileged fine-target ridge oracle; uses z_train and z_val."""
    lambda_grid = tuple(float(x) for x in lambda_grid)
    if lambda_grid != tuple(LAMBDA_GRID):
        raise ValueError("lambda grid must equal frozen LAMBDA_GRID")
    Xtr = np.asarray(base_train["x"][:n_train], dtype=np.float64)
    Ztr = np.asarray(base_train["z"][:n_train], dtype=np.float64)
    Xva = np.asarray(base_val["x"], dtype=np.float64)
    Zva = np.asarray(base_val["z"], dtype=np.float64)
    Gram = Xtr.T @ Xtr
    TX = Ztr.T @ Xtr
    best = {"loss": float("inf"), "lambda": None, "W": None}
    for lam in lambda_grid:
        W = _solve_right_ridge(TX, Gram, lam)
        val_mse = float(np.mean(np.sum((Xva @ W.T - Zva) ** 2, axis=1)))
        if val_mse < best["loss"]:
            best = {"loss": val_mse, "lambda": lam, "W": W}
    if best["W"] is None:
        raise ValueError("oracle ridge failed")
    return {
        "lambda": float(best["lambda"]),
        "validation_fine_mse": float(best["loss"]),
        "W": np.asarray(best["W"], dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# Assessment metrics, analytical oracle, and controls
# ---------------------------------------------------------------------------

def _normalized_mse(err: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
    mse = float(np.mean(np.sum(err * err, axis=1)))
    energy = float(np.mean(np.sum(target * target, axis=1)))
    nmse = mse / energy if energy > 0 else float("inf")
    return mse, energy, nmse


def assessment_metrics(
    W: np.ndarray,
    base_assess: Mapping[str, np.ndarray],
    regime: str,
    mode: str,
    ops: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute all frozen assessment metrics for frozen W (32x16) on assessment base split."""
    if ops is None:
        ops = _OPERATORS
    # verify frozen metadata design even though fit metadata may be mismatched control
    validate_regime_design(regime, mode)
    info = projector_info(regime, mode)
    X = np.asarray(base_assess["x"][:N_ASSESS], dtype=np.float64)
    Z = np.asarray(base_assess["z"][:N_ASSESS], dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    if W.shape != (Q, P) or not np.all(np.isfinite(W)):
        raise ValueError("invalid W for assessment")
    pred = X @ W.T
    err = pred - Z
    mse_fine, target_energy, nmse_fine = _normalized_mse(err, Z)
    oracle_M = ops["M"]
    pred_oracle = X @ oracle_M.T
    mse_oracle_emp, _, _ = _normalized_mse(pred_oracle - Z, Z)
    excess_fine_emp = mse_fine - mse_oracle_emp
    excess_fine_pop = float(np.sum((W - oracle_M) ** 2))

    # observed-target NMSE mean over unique true training operators
    uniq = unique_slot_operators(training_slots(regime, mode, ops))
    obs_nmses: list[float] = []
    obs_mses: list[float] = []
    for A in uniq:
        pred_A = pred @ A.T
        target_A = Z @ A.T
        mse_A, _, nmse_A = _normalized_mse(pred_A - target_A, target_A)
        obs_mses.append(mse_A)
        obs_nmses.append(nmse_A)
    observed_nmse = float(np.mean(obs_nmses))
    observed_mse = float(np.mean(obs_mses))

    P_U = info["P_U"]
    P_N = info["P_N"]
    err_U = err @ P_U
    target_U = Z @ P_U
    mse_ident, energy_ident, nmse_ident = _normalized_mse(err_U, target_U)
    ident_pop_excess = float(np.sum((P_U @ (W - oracle_M)) ** 2))
    if info["null_dim"] > 0:
        err_N = err @ P_N
        target_N = Z @ P_N
        mse_null, energy_null, nmse_null = _normalized_mse(err_N, target_N)
        null_recovery_fraction = float(1.0 - mse_null / energy_null)
        oracle_err_N = (pred_oracle - Z) @ P_N
        oracle_mse_null = float(np.mean(np.sum(oracle_err_N * oracle_err_N, axis=1)))
        oracle_null_recovery_fraction = float(1.0 - oracle_mse_null / energy_null)
        null_pop_excess = float(np.sum((P_N @ (W - oracle_M)) ** 2))
    else:
        mse_null, energy_null, nmse_null = 0.0, 0.0, 0.0
        null_recovery_fraction, oracle_null_recovery_fraction = None, None
        null_pop_excess = 0.0

    heldout_metrics: dict[str, dict[str, float]] = {}
    for probe_name in ("A_held_in", "A_held_out"):
        A_h = ops[probe_name]
        pred_h = pred @ A_h.T
        target_h = Z @ A_h.T
        mse_h, energy_h, nmse_h = _normalized_mse(pred_h - target_h, target_h)
        heldout_metrics[probe_name] = {"mse": mse_h, "energy": energy_h, "nmse": nmse_h}

    # Analytical population risks/normalizations (x covariance = I_16)
    noise_trace = float(Q * SIGMA_ETA * SIGMA_ETA)
    oracle_fine_mse_pop = noise_trace
    oracle_fine_nmse_pop = noise_trace / (float(np.sum(oracle_M * oracle_M)) + noise_trace)
    fine_mse_pop = excess_fine_pop + noise_trace
    ident_energy_pop = float(np.sum((P_U @ oracle_M) ** 2) + SIGMA_ETA * SIGMA_ETA * np.trace(P_U))
    null_energy_pop = float(np.sum((P_N @ oracle_M) ** 2) + SIGMA_ETA * SIGMA_ETA * np.trace(P_N))
    ident_pop_risk = ident_pop_excess + float(SIGMA_ETA * SIGMA_ETA * np.trace(P_U))
    null_pop_risk = null_pop_excess + float(SIGMA_ETA * SIGMA_ETA * np.trace(P_N))
    return {
        "mse_fine": mse_fine,
        "nmse_fine": nmse_fine,
        "target_energy": target_energy,
        "oracle_M_mse_fine_emp": mse_oracle_emp,
        "excess_fine_emp": excess_fine_emp,
        "excess_fine_pop": excess_fine_pop,
        "fine_mse_pop": fine_mse_pop,
        "oracle_fine_mse_pop": oracle_fine_mse_pop,
        "oracle_fine_nmse_pop": oracle_fine_nmse_pop,
        "observed_target_mse": observed_mse,
        "observed_target_nmse": observed_nmse,
        "observed_operator_nmse_by_unique_slot": [float(x) for x in obs_nmses],
        "identifiable_mse": mse_ident,
        "identifiable_energy": energy_ident,
        "identifiable_nmse": nmse_ident,
        "identifiable_excess_pop": ident_pop_excess,
        "identifiable_mse_pop": ident_pop_risk,
        "identifiable_nmse_pop": ident_pop_risk / ident_energy_pop if ident_energy_pop > 0 else 0.0,
        "nullspace_mse": mse_null,
        "nullspace_energy": energy_null,
        "nullspace_nmse": nmse_null,
        "nullspace_recovery_fraction": null_recovery_fraction,
        "oracle_nullspace_recovery_fraction": oracle_null_recovery_fraction,
        "nullspace_excess_pop": null_pop_excess,
        "nullspace_mse_pop": null_pop_risk,
        "nullspace_nmse_pop": (
            null_pop_risk / null_energy_pop if info["null_dim"] > 0 and null_energy_pop > 0 else 0.0
        ),
        "heldout_inside_mse": heldout_metrics["A_held_in"]["mse"],
        "heldout_inside_nmse": heldout_metrics["A_held_in"]["nmse"],
        "heldout_outside_mse": heldout_metrics["A_held_out"]["mse"],
        "heldout_outside_nmse": heldout_metrics["A_held_out"]["nmse"],
        "design_rank": info["rank"],
        "null_dim": info["null_dim"],
    }


def nullspace_perturbation_control(
    W: np.ndarray,
    train_obs: NonOracleObservations,
    val_obs: NonOracleObservations,
    base_assess: Mapping[str, np.ndarray],
    seed: int,
    ops: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Observational-equivalence nullspace perturbation control for a fixed W (correct metadata)."""
    if ops is None:
        ops = _OPERATORS
    info = projector_info(train_obs.regime, train_obs.mode, ops)
    d_null = info["null_dim"]
    if d_null == 0:
        return {"applicable": False, "null_dim": 0}
    N_basis = info["N_basis"]
    perturb_std = generate_base_split(seed, "train", ops)["perturb_std"]
    C = np.array(perturb_std[:d_null, :], dtype=np.float64, copy=True)
    normC = float(np.linalg.norm(C))
    if normC == 0:
        raise ValueError("zero null perturbation stream")
    C = C / normC
    Delta = N_basis @ C
    W_pert = W + Delta

    # Training/validation coarse prediction invariance on TRUE training slots
    max_train_coarse_diff = 0.0
    max_val_coarse_diff = 0.0
    for obs, is_train in ((train_obs, True), (val_obs, False)):
        # use true slots, because null(S_true) under correct metadata == fit design
        true_slots = training_slots(obs.regime, obs.mode, ops)
        for k, (A, idx) in enumerate(zip(true_slots, obs.slot_sample_idx)):
            X_idx = obs.x[idx]
            A_delta = A @ Delta
            diff = X_idx @ A_delta.T
            val = float(np.max(np.abs(diff))) if diff.size else 0.0
            if is_train:
                max_train_coarse_diff = max(max_train_coarse_diff, val)
            else:
                max_val_coarse_diff = max(max_val_coarse_diff, val)
    Xa = base_assess["x"][:N_ASSESS]
    P_U = info["P_U"]
    P_N = info["P_N"]
    max_ident_pred_diff = float(np.max(np.abs((P_U @ Delta) @ Xa.T)))
    A_in = ops["A_held_in"]
    A_out = ops["A_held_out"]
    max_held_in_diff = float(np.max(np.abs(A_in @ Delta @ Xa.T)))
    max_held_out_diff = float(np.max(np.abs(A_out @ Delta @ Xa.T)))
    null_pred_change = float(np.max(np.abs((P_N @ Delta) @ Xa.T)))
    W_pred_norm_diff = float(np.max(np.abs(Delta @ Xa.T)))
    return {
        "applicable": True,
        "null_dim": int(d_null),
        "max_train_coarse_prediction_diff": max_train_coarse_diff,
        "max_val_coarse_prediction_diff": max_val_coarse_diff,
        "max_identifiable_prediction_diff": max_ident_pred_diff,
        "max_heldout_inside_prediction_diff": max_held_in_diff,
        "max_heldout_outside_prediction_diff": max_held_out_diff,
        "max_nullspace_prediction_change": null_pred_change,
        "max_fine_prediction_change": W_pred_norm_diff,
        "perturbation_frobenius_norm": float(np.linalg.norm(Delta)),
    }


def individual_latent_reconstruction_diagnostic(
    base_assess: Mapping[str, np.ndarray],
    noise_arm: str,
    ops: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Separate repeated-measurement full-design individual latent diagnostic (not a learned predictor)."""
    if ops is None:
        ops = _OPERATORS
    slots = training_slots("complementary_full", "repeated", ops)
    A_stack = np.vstack(slots)
    cond = float(np.linalg.cond(A_stack))
    X = base_assess["x"][:N_ASSESS]
    Z = base_assess["z"][:N_ASSESS]
    eps_std = base_assess["eps_std"][:N_ASSESS]
    sigma_obs = _sigma_obs(noise_arm)
    # build stacked noisy observations per sample using slices 0:32 (slots 0..3 with 8 rows each)
    Y_blocks = []
    for k, A in enumerate(slots):
        Y_blocks.append(Z @ A.T + sigma_obs * eps_std[:, 8 * k : 8 * (k + 1)])
    Y = np.concatenate(Y_blocks, axis=1)  # N x 32 rows correspond vertical stack
    # A_stack z_i = y_i^T? each row y_i = A_stack @ z_i (column); solve A_stack @ zhat = y_i
    Zhat = np.linalg.solve(A_stack, Y.T).T
    mse_emp = float(np.mean(np.sum((Zhat - Z) ** 2, axis=1)))
    inv_frob2 = float(np.sum(np.linalg.inv(A_stack) ** 2))
    expected = float((sigma_obs ** 2) * inv_frob2)  # conditional on noise (signal exact in noiseless; no eta because y contains z)
    return {
        "regime": "complementary_full",
        "mode": "repeated",
        "noise_arm": noise_arm,
        "stack_condition_number": cond,
        "individual_reconstruction_mse_emp": mse_emp,
        "individual_reconstruction_mse_expected_noise_only": expected,
        "conditional_mean_oracle_mse": float(Q * SIGMA_ETA * SIGMA_ETA),
        "note": "Individual latent reconstruction uses repeated stacked measurements and is separate from conditional-mean prediction; never used for non-oracle training/selection.",
    }


def file_sha256(path: Any) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
