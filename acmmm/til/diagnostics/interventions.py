"""TIL-0E: Controlled dependence-intervention diagnostics (evaluator-only stress tests)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from acmmm.til.protocols.schema import TILDatasetBundle


def apply_marginal_degradation(
    bundle: TILDatasetBundle,
    *,
    modality: str,
    noise_std: float,
    seed: int,
    roles: tuple[str, ...] = ("target_eval",),
) -> tuple[TILDatasetBundle, dict[str, Any]]:
    """Degrade one modality on specified roles while preserving the other & sample IDs."""
    if modality not in ("a", "b"):
        raise ValueError(f"Unknown modality: {modality}")
    rng = np.random.default_rng(seed)
    mask = np.isin(bundle.split_role, roles)
    new_a = bundle.modality_a.copy()
    new_b = bundle.modality_b.copy()
    if modality == "a":
        new_a[mask] = new_a[mask] + rng.normal(0.0, noise_std, size=new_a[mask].shape).astype(np.float32)
    else:
        new_b[mask] = new_b[mask] + rng.normal(0.0, noise_std, size=new_b[mask].shape).astype(np.float32)
    out = replace(bundle, modality_a=new_a, modality_b=new_b)
    return out, {"intervention": "marginal_degradation", "modality": modality, "noise_std": noise_std, "n_affected": int(mask.sum())}


def _permute_within_strata(
    values: np.ndarray,
    strata_keys: list[tuple[Any, ...]],
    mask: np.ndarray,
    rng: np.random.Generator,
    *,
    return_donor: bool = False,
):
    new_vals = values.copy()
    donor = np.arange(len(values), dtype=np.int64)
    idx_all = np.where(mask)[0]
    strata_map: dict[tuple[Any, ...], list[int]] = {}
    for i in idx_all:
        strata_map.setdefault(strata_keys[i], []).append(int(i))

    fixed_points = 0
    changed = 0
    singletons = 0
    for idxs in strata_map.values():
        if len(idxs) == 1:
            singletons += 1
            fixed_points += 1
            continue
        perm = rng.permutation(idxs)
        for src, dst in zip(idxs, perm):
            new_vals[src] = values[dst]
            donor[src] = int(dst)
            if src == dst:
                fixed_points += 1
            else:
                changed += 1
    eligible = int(len(idx_all) - singletons)
    receipt = {
        "n_total": int(len(idx_all)),
        "n_strata": len(strata_map),
        "n_singleton_strata": singletons,
        "n_eligible": eligible,
        "n_fixed_points": fixed_points,
        "n_changed": changed,
        "changed_rate": float(changed / max(len(idx_all), 1)),
        "effective_strata": int(sum(1 for v in strata_map.values() if len(v) > 1)),
    }
    if return_donor:
        return new_vals, receipt, donor
    return new_vals, receipt


def apply_class_conditional_repairing(
    bundle: TILDatasetBundle,
    *,
    seed: int,
    roles: tuple[str, ...] = ("target_eval",),
) -> tuple[TILDatasetBundle, dict[str, Any]]:
    """Permute modality B within (environment, class) strata without replacement."""
    rng = np.random.default_rng(seed)
    mask = np.isin(bundle.split_role, roles)
    keys = [(str(bundle.environment_id[i]), int(bundle.target[i])) for i in range(len(bundle.target))]
    new_b, receipt = _permute_within_strata(bundle.modality_b, keys, mask, rng)
    receipt["intervention"] = "class_conditional_repairing"
    return replace(bundle, modality_b=new_b), receipt


def apply_group_conditioned_repairing(
    bundle: TILDatasetBundle,
    *,
    seed: int,
    roles: tuple[str, ...] = ("target_eval",),
) -> tuple[TILDatasetBundle, dict[str, Any]]:
    """Permute modality B within (environment, group, class) strata without replacement."""
    rng = np.random.default_rng(seed)
    mask = np.isin(bundle.split_role, roles)
    keys = [(str(bundle.environment_id[i]), str(bundle.group_id[i]), int(bundle.target[i])) for i in range(len(bundle.target))]
    new_b, receipt = _permute_within_strata(bundle.modality_b, keys, mask, rng)
    receipt["intervention"] = "group_conditioned_repairing"
    return replace(bundle, modality_b=new_b), receipt


def apply_temporal_correspondence_perturbation(
    bundle: TILDatasetBundle,
    *,
    shift: int = 1,
    roles: tuple[str, ...] = ("target_eval",),
) -> tuple[TILDatasetBundle, dict[str, Any]]:
    """Shift modality B within (group_id, run_id) ordered by physical timestamp/window_start."""
    time_col = bundle.original_timestamp if bundle.original_timestamp is not None else bundle.window_start
    if time_col is None or bundle.run_id is None:
        raise ValueError("Temporal perturbation requires run_id and original_timestamp or window_start")
    mask = np.isin(bundle.split_role, roles)
    new_b = bundle.modality_b.copy()
    groups: dict[tuple[str, int], list[int]] = {}
    for i in np.where(mask)[0]:
        groups.setdefault((str(bundle.group_id[i]), int(bundle.run_id[i])), []).append(int(i))

    n_shifted = 0
    for idxs in groups.values():
        if len(idxs) <= 1:
            continue
        ordered = sorted(idxs, key=lambda idx: float(time_col[idx]))
        rolled = np.roll(ordered, shift=shift)
        for dst, src in zip(ordered, rolled):
            new_b[dst] = bundle.modality_b[src]
            n_shifted += 1
    return replace(bundle, modality_b=new_b), {
        "intervention": "temporal_correspondence_perturbation",
        "shift": shift,
        "n_runs": len(groups),
        "n_shifted": n_shifted,
    }


def apply_class_conditional_repairing_with_donors(
    bundle: TILDatasetBundle,
    *,
    seed: int,
    roles: tuple[str, ...] = ("target_eval",),
) -> tuple[TILDatasetBundle, dict[str, Any], np.ndarray]:
    """Same as apply_class_conditional_repairing plus exact global donor index array."""
    rng = np.random.default_rng(seed)
    mask = np.isin(bundle.split_role, roles)
    keys = [(str(bundle.environment_id[i]), int(bundle.target[i])) for i in range(len(bundle.target))]
    new_b, receipt, donor = _permute_within_strata(bundle.modality_b, keys, mask, rng, return_donor=True)
    receipt["intervention"] = "class_conditional_repairing"
    receipt["donor_array_length"] = int(len(donor))
    return replace(bundle, modality_b=new_b), receipt, donor


def apply_group_conditioned_repairing_with_donors(
    bundle: TILDatasetBundle,
    *,
    seed: int,
    roles: tuple[str, ...] = ("target_eval",),
) -> tuple[TILDatasetBundle, dict[str, Any], np.ndarray]:
    """Same as apply_group_conditioned_repairing plus exact global donor index array."""
    rng = np.random.default_rng(seed)
    mask = np.isin(bundle.split_role, roles)
    keys = [
        (str(bundle.environment_id[i]), str(bundle.group_id[i]), int(bundle.target[i]))
        for i in range(len(bundle.target))
    ]
    new_b, receipt, donor = _permute_within_strata(bundle.modality_b, keys, mask, rng, return_donor=True)
    receipt["intervention"] = "group_conditioned_repairing"
    receipt["donor_array_length"] = int(len(donor))
    return replace(bundle, modality_b=new_b), receipt, donor
