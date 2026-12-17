"""TIL-0F: Deterministic synthetic qualification fixtures (Fixtures 1-5)."""

from __future__ import annotations

import numpy as np

from acmmm.til.protocols.schema import TILDatasetBundle


def _make_bundle(
    dataset_id: str,
    a: np.ndarray,
    b: np.ndarray,
    y: np.ndarray,
    env: np.ndarray,
    roles: np.ndarray,
    n_groups: int = 30,
) -> TILDatasetBundle:
    n = len(y)
    # Assign disjoint group_ids per role
    g_ids = np.empty(n, dtype=object)
    for r_idx, role in enumerate(("source_train", "source_val", "target_eval")):
        idx = np.where(roles == role)[0]
        per_g = max(1, len(idx) // (n_groups // 3))
        for k, pos in enumerate(idx):
            g_ids[pos] = f"{role}_g{k // per_g}"
    return TILDatasetBundle(
        dataset_id=dataset_id,
        sample_id=np.asarray([f"{dataset_id}_{i}" for i in range(n)]),
        group_id=np.asarray(g_ids, dtype=str),
        environment_id=env,
        modality_a=a.astype(np.float32),
        modality_b=b.astype(np.float32),
        target=y.astype(np.int64),
        split_role=roles,
        observation_provenance=f"TIL-0F deterministic fixture ({dataset_id})",
        n_classes=2,
    )


def _split_roles(n_tr: int = 400, n_va: int = 200, n_te: int = 200) -> tuple[np.ndarray, np.ndarray]:
    roles = np.asarray(["source_train"] * n_tr + ["source_val"] * n_va + ["target_eval"] * n_te)
    env = np.asarray(["env_src"] * (n_tr + n_va) + ["env_tgt"] * n_te)
    return roles, env


def fixture_1_additive(seed: int = 101) -> TILDatasetBundle:
    rng = np.random.default_rng(seed)
    roles, env = _split_roles()
    n = len(roles)
    a = rng.normal(size=(n, 4))
    b = rng.normal(size=(n, 4))
    logits = 2.0 * a[:, 0] + 2.0 * b[:, 0]
    y = (logits > 0.0).astype(np.int64)
    return _make_bundle("f1_additive", a, b, y, env, roles)


def fixture_2_pure_xor(seed: int = 102) -> TILDatasetBundle:
    rng = np.random.default_rng(seed)
    roles, env = _split_roles()
    n = len(roles)
    a = rng.normal(size=(n, 4))
    b = rng.normal(size=(n, 4))
    # Pure XOR on coord 0: unimodal A and B are at chance; only joint recovers it
    y = ((a[:, 0] * b[:, 0]) > 0.0).astype(np.int64)
    return _make_bundle("f2_xor", a, b, y, env, roles)


def fixture_3_stable_interaction(seed: int = 103) -> TILDatasetBundle:
    rng = np.random.default_rng(seed)
    roles, env = _split_roles()
    n = len(roles)
    a = rng.normal(size=(n, 4))
    b = rng.normal(size=(n, 4))
    # Shift marginal nuisance dims (1..3) on target_eval while preserving coord-0 XOR
    te = roles == "target_eval"
    a[te, 1:] += 3.0
    b[te, 1:] -= 3.0
    y = ((a[:, 0] * b[:, 0]) > 0.0).astype(np.int64)
    return _make_bundle("f3_stable_xor", a, b, y, env, roles)


def fixture_4_interaction_reversal(seed: int = 104) -> TILDatasetBundle:
    rng = np.random.default_rng(seed)
    roles, env = _split_roles()
    n = len(roles)
    a = rng.normal(size=(n, 4))
    b = rng.normal(size=(n, 4))
    te = roles == "target_eval"
    # Same marginals in source and target, but XOR flips sign on target!
    prod = a[:, 0] * b[:, 0]
    y = np.where(te, (prod < 0.0), (prod > 0.0)).astype(np.int64)
    return _make_bundle("f4_reversal", a, b, y, env, roles)


def fixture_5_nuisance_dominated(seed: int = 105) -> TILDatasetBundle:
    rng = np.random.default_rng(seed)
    roles, env = _split_roles()
    n = len(roles)
    nuis = rng.normal(size=(n, 3))
    a = np.concatenate([rng.normal(size=(n, 1)), nuis + 0.05 * rng.normal(size=(n, 3))], axis=1)
    b = np.concatenate([rng.normal(size=(n, 1)), nuis + 0.05 * rng.normal(size=(n, 3))], axis=1)
    # Target depends ONLY on A[:, 0] (unimodal), independent of shared nuisance!
    y = (a[:, 0] > 0.0).astype(np.int64)
    return _make_bundle("f5_nuisance", a, b, y, env, roles)
