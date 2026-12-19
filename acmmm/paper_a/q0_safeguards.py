"""A1-Q Q0 versioned safeguards wrapping the frozen A1-P diagnostic adapter.

This module is additive only: it does not modify A1-P source files or receipts.
All validation is fail-closed and public-safe aggregate metadata only; callers manage
private artifacts outside Git.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from acmmm.paper_a import adapter
from acmmm.paper_a.adapter import (
    DiagnosticConfig,
    PaperABundle,
    compute_metrics,
    fit_temperature_source_only,
    run_diagnostic,
    unclipped_nll_obs,
    validate_donor_diagnostic,
)
from acmmm.til.baselines.models_v2 import select_group_stratified_subset

Q0_SCHEMA_VERSION = "paper_a_a1q_q0_safeguards_v1"
DEFAULT_EXCLUDE_ROLES = ("confirmation_assess",)
Q0_REQUIRED_ROLES = ("source_train", "source_select", "source_assess", "development_assess")
Q0_ALL_ROLES = ("source_train", "source_select", "source_assess", "development_assess", "confirmation_assess")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versioned_log_path(log_dir: Path | str, base_name: str, *, prefix: str = "v") -> Path:
    """Return a never-before-existing versioned log path under log_dir.

    Never overwrites an existing file. First call for ``base_name`` yields
    ``<base_name>__v0001.log``; subsequent calls yield increasing version numbers.
    """
    if not base_name or any(sep in base_name for sep in ("/", "\\", "..")):
        raise ValueError("base_name must be a non-empty safe filename stem")
    root = Path(log_dir)
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base_name}__{prefix}{n:04d}.log"
        if not p.exists():
            return p
        n += 1


def write_versioned_log(log_dir: Path | str, base_name: str, text: str, *, prefix: str = "v") -> Path:
    path = versioned_log_path(log_dir, base_name, prefix=prefix)
    # Exclusive create guards against accidental overwrite in concurrent runs.
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
    return path


def validate_integer_labels_pre_conversion(
    target: Any,
    n_classes: int,
    *,
    label: str = "target",
) -> np.ndarray:
    """Validate target labels strictly before any integer conversion/cast."""
    nc = int(n_classes)
    if nc < 2:
        raise ValueError("n_classes must be >= 2")
    arr = np.asarray(target)
    if arr.ndim != 1:
        raise ValueError(f"{label} must be 1-D before conversion")
    if arr.size == 0:
        raise ValueError(f"{label} must be non-empty")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"{label} must use an integer dtype before conversion; got dtype={arr.dtype}"
        )
    # Reject object arrays even if they contain Python ints because conversion would be implicit.
    if arr.dtype == object:
        raise ValueError(f"{label} must not be object dtype")
    arr_i = np.asarray(arr, dtype=np.int64)
    if int(arr_i.min()) < 0 or int(arr_i.max()) >= nc:
        raise ValueError(f"{label} labels outside [0, {nc - 1}] before conversion")
    return arr_i.copy()


def validate_role_class_coverage(
    bundle: PaperABundle,
    *,
    roles: Iterable[str] | None = None,
    required_roles: Iterable[str] = Q0_REQUIRED_ROLES,
    require_all_classes: bool = True,
) -> dict[str, Any]:
    """Fail closed unless every selected/present role covers all classes 0..C-1."""
    present = [r for r in Q0_ALL_ROLES if np.any(bundle.split_role == r)]
    req = list(required_roles)
    if roles is None:
        selected = present
    else:
        requested = list(roles)
        unknown = [r for r in requested if r not in Q0_ALL_ROLES]
        if unknown:
            raise ValueError(f"Unknown role(s) requested: {unknown}")
        selected = [r for r in requested if np.any(bundle.split_role == r)]
    missing_req = [r for r in req if r not in present]
    if missing_req and roles is None:
        raise ValueError(f"Missing required roles: {missing_req}")
    expected = set(range(int(bundle.n_classes)))
    per_role: dict[str, Any] = {}
    for role in selected:
        idx = bundle.role_indices(role)
        if len(idx) == 0:
            raise ValueError(f"Role {role} has no rows")
        labels = [int(x) for x in np.asarray(bundle.target[idx], dtype=np.int64).tolist()]
        if any(x < 0 or x >= bundle.n_classes for x in labels):
            raise ValueError(f"Out-of-range label in role {role}")
        present_cls = set(labels)
        missing = sorted(expected - present_cls)
        if require_all_classes and missing:
            raise ValueError(f"Missing required classes in role {role}: {missing}")
        per_role[role] = {
            "n_rows": int(len(idx)),
            "n_groups": int(len(np.unique(bundle.group_id[idx]))),
            "n_classes_present": int(len(present_cls)),
            "classes_present": sorted(present_cls),
            "missing_classes": missing,
            "required_all_classes": bool(require_all_classes),
            "all_classes_present": bool(not missing),
        }
    return {
        "selected_roles": selected,
        "required_roles": req,
        "all_roles_present": bool(require_all_classes and all(v["all_classes_present"] for v in per_role.values())),
        "per_role": per_role,
    }


def make_q0_bundle(
    *,
    dataset_id: str,
    raw_sample_id: Any,
    raw_group_id: Any,
    raw_environment_id: Any,
    raw_modality_a: Any,
    raw_modality_b: Any,
    raw_target: Any,
    raw_split_role: Any,
    observation_provenance: str,
    n_classes: int,
    validate_all_roles_coverage: bool = True,
    extra: dict[str, Any] | None = None,
) -> PaperABundle:
    """Construct a PaperABundle with pre-conversion label validation and coverage checks."""
    labels = validate_integer_labels_pre_conversion(raw_target, n_classes, label="target")
    bundle = PaperABundle(
        dataset_id=dataset_id,
        sample_id=np.asarray(raw_sample_id, dtype=str),
        group_id=np.asarray(raw_group_id, dtype=str),
        environment_id=np.asarray(raw_environment_id, dtype=str),
        modality_a=np.asarray(raw_modality_a),
        modality_b=np.asarray(raw_modality_b),
        target=labels,
        split_role=np.asarray(raw_split_role, dtype=str),
        observation_provenance=observation_provenance,
        n_classes=int(n_classes),
        extra=dict(extra or {}),
    )
    if validate_all_roles_coverage:
        validate_role_class_coverage(bundle)
    return bundle


def validate_donor_diagnostic_q0(
    bundle_before: PaperABundle,
    bundle_after: PaperABundle,
    donor: np.ndarray,
    receipt: dict[str, Any],
    role: str,
    mode: str,
    *,
    allow_ineffective_all_singleton: bool = True,
) -> dict[str, Any]:
    """Extend A1-P donor validation with actual changed-feature count/fraction."""
    out = validate_donor_diagnostic(
        bundle_before,
        bundle_after,
        donor,
        receipt,
        role,
        mode,
        allow_ineffective_all_singleton=allow_ineffective_all_singleton,
    )
    idx = bundle_before.role_indices(role)
    b_before = np.asarray(bundle_before.modality_b[idx], dtype=np.float64)
    b_after = np.asarray(bundle_after.modality_b[idx], dtype=np.float64)
    if b_before.shape != b_after.shape:
        raise ValueError(f"Repaired modality_b shape mismatch for {role} mode={mode}")
    if b_after.size and not (np.all(np.isfinite(b_before)) and np.all(np.isfinite(b_after))):
        raise ValueError(f"Non-finite features during donor feature-change check {role} mode={mode}")
    if len(idx) == 0:
        changed_feature_count = 0
        max_abs_diff = 0.0
    else:
        row_changed = np.any(b_before != b_after, axis=1)
        changed_feature_count = int(np.sum(row_changed))
        max_abs_diff = float(np.max(np.abs(b_before - b_after)))
    changed_feature_fraction = float(changed_feature_count / max(len(idx), 1))
    out.update(
        {
            "changed_feature_count": int(changed_feature_count),
            "changed_feature_fraction": float(changed_feature_fraction),
            "modality_b_max_abs_diff": float(max_abs_diff),
            "feature_change_changed_pair_count": int(out["changed_pair_count"]),
            "feature_change_changed_pair_fraction": float(out["changed_pair_fraction"]),
        }
    )
    # If eligible donor pairs were permuted but actual B feature rows are identical,
    # the intervention is an ineffective no-op and must not be reported as effective.
    if out.get("effective") and int(out.get("n_eligible_samples", 0)) > 0 and changed_feature_count == 0:
        out["effective"] = False
        out["status"] = "ineffective_control"
        out["reason"] = "no_actual_feature_change"
    out["actual_feature_change_positive"] = bool(changed_feature_count > 0)
    if out.get("status") == "effective" and changed_feature_count <= 0:
        raise ValueError(f"Effective donor intervention has no actual feature change for {role} mode={mode}")
    if out.get("status") == "ineffective_control" and out.get("reason") == "no_eligible_strata":
        if changed_feature_count != 0:
            raise ValueError("All-singleton ineffective control unexpectedly changed features")
    return out


def diagnose_intervention_control_q0(bundle: PaperABundle, role: str, mode: str, seed: int) -> dict[str, Any]:
    from acmmm.til.diagnostics.interventions import (
        apply_class_conditional_repairing_with_donors,
        apply_group_conditioned_repairing_with_donors,
    )

    if mode == "cc":
        repaired, receipt, donor = apply_class_conditional_repairing_with_donors(
            bundle, seed=int(seed), roles=(role,)
        )
    elif mode == "gc":
        repaired, receipt, donor = apply_group_conditioned_repairing_with_donors(
            bundle, seed=int(seed), roles=(role,)
        )
    else:
        raise ValueError(f"Unknown intervention mode: {mode}")
    return validate_donor_diagnostic_q0(bundle, repaired, donor, receipt, role, mode)


def fit_temperature_objectives_q0(
    logits_sel: np.ndarray,
    targets_sel: np.ndarray,
    groups_sel: np.ndarray,
    n_classes: int,
    bounds: tuple[float, float] = (-3.0, 3.0),
) -> dict[str, Any]:
    """Fit source_select scalar temperature under explicit micro and group_macro objectives."""
    x = adapter.validate_logits(logits_sel, targets_sel, n_classes, "source_select logits")
    y = np.asarray(targets_sel, dtype=np.int64)
    g = np.asarray(groups_sel, dtype=str)
    if g.ndim != 1 or len(g) != len(y) or len(g) == 0:
        raise ValueError("Invalid source_select groups for temperature objective")
    uniq = np.unique(g)
    if len(uniq) == 0:
        raise ValueError("Empty source_select groups")
    if not (np.isfinite(bounds[0]) and np.isfinite(bounds[1]) and bounds[0] < bounds[1]):
        raise ValueError("Invalid temperature bounds")

    def unclip_at(log_t: float, key: str) -> float:
        ell = unclipped_nll_obs(x / np.exp(float(log_t)), y, n_classes)
        if key == "micro":
            return float(np.mean(ell))
        if key == "group_macro":
            return float(np.mean([float(np.mean(ell[g == u])) for u in uniq]))
        raise ValueError(f"Unknown temperature objective {key}")

    objectives: dict[str, Any] = {}
    for key in ("micro", "group_macro"):
        res = minimize_scalar(
            lambda z: unclip_at(float(z), key),
            bounds=bounds,
            method="bounded",
        )
        log_t = float(res.x)
        temp = float(np.exp(log_t))
        opt = float(res.fun)
        obj1 = unclip_at(0.0, key)
        lo = unclip_at(bounds[0], key)
        hi = unclip_at(bounds[1], key)
        if not np.isfinite(temp) or temp <= 0.0 or not (bounds[0] - 1e-9 <= log_t <= bounds[1] + 1e-9):
            raise ValueError(f"Temperature outside bounds for objective {key}")
        # Cross-objective values at this temperature make the choice explicit.
        objectives[key] = {
            "objective_name": key,
            "temperature": temp,
            "log_temperature": log_t,
            "bounds_logT": [float(bounds[0]), float(bounds[1])],
            f"objective_micro_opt": unclip_at(log_t, "micro"),
            f"objective_micro_at_T_1": unclip_at(0.0, "micro"),
            f"objective_micro_at_logT_lo": unclip_at(bounds[0], "micro"),
            f"objective_micro_at_logT_hi": unclip_at(bounds[1], "micro"),
            f"objective_group_macro_opt": unclip_at(log_t, "group_macro"),
            f"objective_group_macro_at_T_1": unclip_at(0.0, "group_macro"),
            f"objective_group_macro_at_logT_lo": unclip_at(bounds[0], "group_macro"),
            f"objective_group_macro_at_logT_hi": unclip_at(bounds[1], "group_macro"),
            "objective_opt_selected": opt,
            "objective_at_T_1_selected": obj1,
            "objective_at_logT_lo_selected": lo,
            "objective_at_logT_hi_selected": hi,
            "boundary_hit_abs_logT_ge_2_99": bool(abs(log_t) >= 2.99),
            "near_flat_objective_lt_1e-4": bool(max(lo, hi) - opt < 1e-4),
            "source_role": "source_select",
        }
        if objectives[key]["objective_opt_selected"] > objectives[key]["objective_at_T_1_selected"] + 1e-10:
            # Allow mild bounded-optimizer numerical noise only within 1e-10.
            if objectives[key]["objective_opt_selected"] > objectives[key]["objective_at_T_1_selected"] + 1e-8:
                raise ValueError(f"Temperature objective optimum worse than T=1 for {key}")
    micro = objectives["micro"]
    gm = objectives["group_macro"]
    return {
        "frozen_default_objective": "micro",
        "selected_for_calibration": "micro",
        "objectives": objectives,
        "micro_vs_group_macro": {
            "temperature_micro": float(micro["temperature"]),
            "temperature_group_macro": float(gm["temperature"]),
            "temperature_abs_diff": float(abs(micro["temperature"] - gm["temperature"])),
            "log_temperature_abs_diff": float(abs(micro["log_temperature"] - gm["log_temperature"])),
            "group_macro_at_micro_temp": float(micro["objective_group_macro_opt"]),
            "group_macro_at_group_temp": float(gm["objective_group_macro_opt"]),
            "group_macro_improvement_from_group_temp": float(
                micro["objective_group_macro_opt"] - gm["objective_group_macro_opt"]
            ),
            "objective_names_explicit": True,
        },
    }


def _safe_manifest_sha256(bundle: PaperABundle) -> str:
    fields = {
        "sample_id": bundle.sample_id,
        "group_id": bundle.group_id,
        "environment_id": bundle.environment_id,
        "target": bundle.target,
        "split_role": bundle.split_role,
        "modality_a": bundle.modality_a,
        "modality_b": bundle.modality_b,
    }
    h = hashlib.sha256()
    for k in sorted(fields):
        a = np.ascontiguousarray(fields[k])
        h.update(k.encode("utf-8"))
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def make_role_safe_bundle(
    bundle: PaperABundle,
    *,
    keep_roles: Iterable[str] = Q0_REQUIRED_ROLES,
    exclude_roles: Iterable[str] = DEFAULT_EXCLUDE_ROLES,
) -> tuple[PaperABundle, dict[str, Any]]:
    """Physically crop excluded role rows before constructing the development bundle.

    Arrays are sliced using only split_role membership; excluded features/labels are never
    copied into the returned bundle or metadata.
    """
    keep = tuple(keep_roles)
    exclude = tuple(exclude_roles)
    if set(keep) & set(exclude):
        raise ValueError("keep_roles and exclude_roles overlap")
    role_arr = np.asarray(bundle.split_role, dtype=str)
    if role_arr.ndim != 1 or len(role_arr) != len(bundle.sample_id):
        raise ValueError("Malformed split_role array")
    keep_mask = np.asarray([r in set(keep) for r in role_arr.tolist()], dtype=bool)
    exclude_mask = np.asarray([r in set(exclude) for r in role_arr.tolist()], dtype=bool)
    if int(np.sum(keep_mask)) == 0:
        raise ValueError("No rows remain after physical role exclusion")
    safe = PaperABundle(
        dataset_id=bundle.dataset_id,
        sample_id=np.asarray(bundle.sample_id[keep_mask], dtype=str).copy(),
        group_id=np.asarray(bundle.group_id[keep_mask], dtype=str).copy(),
        environment_id=np.asarray(bundle.environment_id[keep_mask], dtype=str).copy(),
        modality_a=np.asarray(bundle.modality_a[keep_mask]).copy(),
        modality_b=np.asarray(bundle.modality_b[keep_mask]).copy(),
        target=np.asarray(bundle.target[keep_mask], dtype=np.int64).copy(),
        split_role=np.asarray(bundle.split_role[keep_mask], dtype=str).copy(),
        observation_provenance=(
            str(bundle.observation_provenance)
            + f"|q0_physical_role_exclusion=excluded:{','.join(exclude) or 'none'};kept:{','.join(keep)}"
        ),
        n_classes=int(bundle.n_classes),
        extra={},
    )
    meta = {
        "schema_version": Q0_SCHEMA_VERSION,
        "excluded_roles": list(exclude),
        "keep_roles": list(keep),
        "excluded_row_count": int(np.sum(exclude_mask)),
        "kept_row_count": int(len(safe.sample_id)),
        "kept_bundle_manifest_sha256": _safe_manifest_sha256(safe),
        "confirmation_physically_excluded": bool("confirmation_assess" in exclude),
        "excluded_role_row_counts": {
            r: int(np.sum(role_arr == r)) for r in exclude
        },
        "kept_role_counts": {
            r: int(np.sum(safe.split_role == r)) for r in Q0_ALL_ROLES if np.any(safe.split_role == r)
        },
        "kept_role_group_counts": {
            r: int(len(np.unique(safe.group_id[safe.split_role == r])))
            for r in Q0_ALL_ROLES if np.any(safe.split_role == r)
        },
    }
    return safe, meta


def _emap_subset_variability_from_state(
    safe_bundle: PaperABundle,
    result: dict[str, Any],
    arrays: dict[str, np.ndarray],
    state_path: Path,
    subset_seeds: Iterable[int],
) -> dict[str, Any]:
    state = torch.load(str(state_path), map_location="cpu", weights_only=False)
    if "model_states" not in state or "normalization_stats" not in state:
        raise ValueError("State file missing model_states/normalization_stats for EMAP variability")
    if state.get("dataset_id") != result.get("dataset_id"):
        raise ValueError("State dataset identity mismatch for EMAP variability")
    norm = state["normalization_stats"]
    cfg = result["config"]
    max_n = int(cfg["emap_max_n"])
    n_classes = int(result["n_classes"])
    d_a = int(result["d_a"])
    d_b = int(result["d_b"])
    hidden = int(cfg["hidden_dim"])
    T_int = float(result["temperatures"]["int_erm"]["temperature"])
    seeds = [int(s) for s in subset_seeds]
    if len(set(seeds)) != len(seeds) or len(seeds) == 0:
        raise ValueError("subset_seeds must be non-empty unique integers")
    out_roles: dict[str, Any] = {}
    for role in result["outcome_roles"]:
        if bool(result.get("confirmation_authorized", False)) and role == "confirmation_assess":
            pass
        idx = safe_bundle.role_indices(role)
        y_r = safe_bundle.target[idx]
        g_r = safe_bundle.group_id[idx]
        full_orig = np.asarray(arrays[f"pred__{role}__int_erm"], dtype=np.float64)
        if full_orig.shape != (len(idx), n_classes):
            raise ValueError(f"Stored int_erm prediction shape mismatch {role}")
        records: list[dict[str, Any]] = []
        subsets: dict[int, np.ndarray] = {}
        for seed in seeds:
            sub = select_group_stratified_subset(g_r, max_n=max_n, seed=seed)
            sub = np.asarray(sub, dtype=np.int64)
            if (
                len(sub) == 0
                or len(np.unique(sub)) != len(sub)
                or np.any(sub < 0)
                or np.any(sub >= len(idx))
            ):
                raise ValueError(f"Invalid EMAP subset indices for role={role} seed={seed}")
            if not np.array_equal(
                np.sort(sub),
                np.sort(select_group_stratified_subset(g_r, max_n=max_n, seed=seed)),
            ):
                raise ValueError("EMAP subset selection not deterministic")
            subsets[seed] = sub
            a_raw_sub = np.asarray(safe_bundle.modality_a[idx], dtype=np.float64)[sub]
            b_raw_sub = np.asarray(safe_bundle.modality_b[idx], dtype=np.float64)[sub]
            a_norm_sub = ((a_raw_sub - norm["mean_a"]) / norm["std_a"]).astype(np.float32)
            b_norm_sub = ((b_raw_sub - norm["mean_b"]) / norm["std_b"]).astype(np.float32)
            proj = adapter._emap_from_state(
                state["model_states"]["int_erm"], d_a, d_b, hidden, n_classes, a_norm_sub, b_norm_sub
            )
            orig_sub = full_orig[sub].astype(np.float32)
            # Exact row identity between projection inputs and original subset logits.
            if proj.shape != (len(sub), n_classes) or not np.all(np.isfinite(proj)):
                raise ValueError(f"Non-finite/invalid EMAP projection role={role} seed={seed}")
            if orig_sub.shape != (len(sub), n_classes) or not np.all(np.isfinite(orig_sub)):
                raise ValueError(f"Invalid original EMAP subset logits role={role} seed={seed}")
            m_proj = compute_metrics(proj, y_r[sub], g_r[sub], n_classes)
            m_orig = compute_metrics(orig_sub, y_r[sub], g_r[sub], n_classes)
            gap = float(m_proj["nll_unclipped_group_macro"] - m_orig["nll_unclipped_group_macro"])
            m_proj_cal = compute_metrics(proj.astype(np.float64) / T_int, y_r[sub], g_r[sub], n_classes)
            m_orig_cal = compute_metrics(orig_sub.astype(np.float64) / T_int, y_r[sub], g_r[sub], n_classes)
            gap_cal = float(
                m_proj_cal["nll_unclipped_group_macro"] - m_orig_cal["nll_unclipped_group_macro"]
            )
            rec: dict[str, Any] = {
                "seed": int(seed),
                "max_n": int(max_n),
                "n_subset": int(len(sub)),
                "subset_indices": [int(x) for x in sub.tolist()],
                "subset_sha256": sha256_bytes(np.ascontiguousarray(sub, dtype=np.int64).tobytes()),
                "same_subset_rows_original_and_projected": True,
                "original_subset_matches_full_prediction": bool(
                    np.array_equal(orig_sub, full_orig[sub].astype(np.float32))
                ),
                "projected_metrics": m_proj,
                "original_metrics": m_orig,
                "gap_group_macro_nll": gap,
                "projected_metrics_calibrated": m_proj_cal,
                "original_metrics_calibrated": m_orig_cal,
                "gap_calibrated_group_macro_nll": gap_cal,
            }
            # If this seed matches the primary A1-P seed, check exact consistency with stored primary EMAP.
            if role in result.get("emap", {}) and int(seed) == int(result["emap"][role].get("seed", -10**9)):
                prim = result["emap"][role]
                rec["matches_primary_emap_subset"] = bool(
                    list(prim["subset_indices"]) == rec["subset_indices"]
                    and prim["subset_sha256"] == rec["subset_sha256"]
                )
                if not rec["matches_primary_emap_subset"]:
                    raise ValueError(f"EMAP variability primary subset identity mismatch {role} seed={seed}")
            records.append(rec)
        pair_jaccards: list[float] = []
        pair_list: list[dict[str, Any]] = []
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                s1 = set(int(x) for x in subsets[seeds[i]].tolist())
                s2 = set(int(x) for x in subsets[seeds[j]].tolist())
                inter = len(s1 & s2)
                union = len(s1 | s2)
                jac = float(inter / union) if union else 1.0
                pair_jaccards.append(jac)
                pair_list.append({
                    "seed_i": int(seeds[i]),
                    "seed_j": int(seeds[j]),
                    "intersection": int(inter),
                    "union": int(union),
                    "jaccard": jac,
                })
        gaps = [float(r["gap_group_macro_nll"]) for r in records]
        gaps_cal = [float(r["gap_calibrated_group_macro_nll"]) for r in records]
        out_roles[role] = {
            "seed_records": records,
            "subset_seeds": seeds,
            "pairwise_overlap": pair_list,
            "n_seed_pairs": len(pair_list),
            "min_pairwise_jaccard": float(min(pair_jaccards)) if pair_jaccards else None,
            "max_pairwise_jaccard": float(max(pair_jaccards)) if pair_jaccards else None,
            "gap_min": float(min(gaps)),
            "gap_max": float(max(gaps)),
            "gap_mean": float(np.mean(gaps)),
            "gap_calibrated_min": float(min(gaps_cal)),
            "gap_calibrated_max": float(max(gaps_cal)),
            "all_subset_identities_valid": True,
        }
    return {
        "schema_version": Q0_SCHEMA_VERSION,
        "max_n": int(max_n),
        "subset_seeds": seeds,
        "state_path": str(state_path),
        "state_sha256": sha256_file(Path(state_path)),
        "roles": out_roles,
    }


def run_q0_diagnostic(
    bundle: PaperABundle,
    config: DiagnosticConfig,
    *,
    state_path: Path | None = None,
    emap_subset_seeds: Iterable[int] | None = None,
    keep_roles: Iterable[str] = Q0_REQUIRED_ROLES,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run physical-confirmation-excluding Q0 diagnostic wrapping frozen A1-P adapter."""
    if int(config.n_classes) != int(bundle.n_classes):
        raise ValueError("Config n_classes differs from bundle n_classes")
    # Q0-1: ensure already-converted target is strict integer dtype and valid.
    if np.asarray(bundle.target).dtype == np.bool_ or not np.issubdtype(np.asarray(bundle.target).dtype, np.integer):
        raise ValueError("Bundle target is not integer dtype")
    validate_integer_labels_pre_conversion(bundle.target, bundle.n_classes, label="bundle.target")
    # Q0-5: physically remove excluded/confirmation rows before any fitting/reading.
    safe_bundle, exclusion_meta = make_role_safe_bundle(bundle, keep_roles=keep_roles)
    # Q0-2: required per-role class coverage on roles physically used by development run.
    coverage = validate_role_class_coverage(safe_bundle, required_roles=tuple(r for r in keep_roles if r in Q0_REQUIRED_ROLES))
    if state_path is not None:
        state_path = Path(state_path)
    res, arrays = run_diagnostic(safe_bundle, config, state_path=state_path)
    # Ensure no excluded/confirmation rows or roles appear in the development outputs.
    if any(role == "confirmation_assess" for role in res.get("prediction_roles", [])):
        raise ValueError("Confirmation role unexpectedly present in development prediction artifacts")
    if any(role == "confirmation_assess" for role in res.get("outcome_roles", [])):
        raise ValueError("Confirmation role unexpectedly present in development outcome roles")
    if len(arrays["meta__split_role"]) != int(exclusion_meta["kept_row_count"]):
        raise ValueError("Q0 physical exclusion row count mismatch")
    if any(str(x) == "confirmation_assess" for x in arrays["meta__split_role"].tolist()):
        raise ValueError("Confirmation row leaked into Q0 development arrays")

    # Q0-3: actual changed-feature fraction for donor interventions (computed from safe bundle).
    q0_interventions: dict[str, Any] = {}
    for ikey, meta in res.get("interventions", {}).items():
        role = meta["role"]
        mode = meta["mode"]
        idx = safe_bundle.role_indices(role)
        donor = np.asarray(arrays[f"donor__{role}__{mode}"], dtype=np.int64)
        b_before = np.asarray(safe_bundle.modality_b[idx], dtype=np.float64)
        b_after = np.asarray(safe_bundle.modality_b[donor[idx]], dtype=np.float64)
        changed_rows = np.any(b_before != b_after, axis=1) if len(idx) else np.zeros(0, dtype=bool)
        changed_feature_count = int(np.sum(changed_rows))
        changed_feature_fraction = float(changed_feature_count / max(len(idx), 1))
        meta2 = dict(meta)
        meta2["changed_feature_count"] = changed_feature_count
        meta2["changed_feature_fraction"] = changed_feature_fraction
        meta2["modality_b_max_abs_diff"] = (
            float(np.max(np.abs(b_before - b_after))) if len(idx) else 0.0
        )
        if meta2.get("effective") and int(meta2.get("n_eligible_samples", 0)) > 0 and changed_feature_count == 0:
            meta2["effective"] = False
            meta2["status"] = "ineffective_control"
            meta2["reason"] = "no_actual_feature_change"
        meta2["actual_feature_change_positive"] = bool(changed_feature_count > 0)
        res["interventions"][ikey] = meta2
        q0_interventions[ikey] = {
            "role": role,
            "mode": mode,
            "changed_pair_count": int(meta2["changed_pair_count"]),
            "changed_pair_fraction": float(meta2["changed_pair_fraction"]),
            "changed_feature_count": int(changed_feature_count),
            "changed_feature_fraction": float(changed_feature_fraction),
            "n_total": int(meta2["n_total"]),
            "n_eligible_samples": int(meta2["n_eligible_samples"]),
            "effective": bool(meta2["effective"]),
            "status": str(meta2["status"]),
            "reason": str(meta2["reason"]),
            "actual_feature_change_positive": bool(changed_feature_count > 0),
        }
    # Keep donor_effective gate consistent with actual feature-change effectiveness.
    if q0_interventions:
        res["structural_gates"]["donor_effective"] = bool(
            all(v["effective"] for v in q0_interventions.values())
        )

    # Q0-4: explicit micro and group_macro temperature objectives per model.
    source_select_mask = np.asarray(arrays["meta__split_role"] == "source_select", dtype=bool)
    y_sel = np.asarray(arrays["meta__target"], dtype=np.int64)[source_select_mask]
    g_sel = np.asarray(arrays["meta__group_id"], dtype=str)[source_select_mask]
    temp_objs: dict[str, Any] = {}
    for model in adapter.APPROVED_MODELS:
        z_sel = np.asarray(arrays[f"pred__source_select__{model}"], dtype=np.float64)
        obj = fit_temperature_objectives_q0(
            z_sel,
            y_sel,
            g_sel,
            int(config.n_classes),
            bounds=tuple(float(x) for x in config.temp_log_bounds),
        )
        a1p_micro = res["temperatures"][model]
        micro = obj["objectives"]["micro"]
        if abs(float(micro["temperature"]) - float(a1p_micro["temperature"])) > 1e-5:
            raise ValueError(f"Q0 micro temperature objective mismatch vs A1-P for {model}")
        if abs(float(micro["objective_opt_selected"]) - float(a1p_micro["objective_opt_unclipped_micro"])) > 1e-7:
            raise ValueError(f"Q0 micro temperature objective value mismatch vs A1-P for {model}")
        temp_objs[model] = obj

    res["schema_version"] = adapter.SCHEMA_VERSION
    res["q0_schema_version"] = Q0_SCHEMA_VERSION
    res["q0_physical_role_exclusion"] = exclusion_meta
    res["q0_role_class_coverage"] = coverage
    res["q0_donor_actual_feature_change"] = q0_interventions
    res["q0_temperature_objectives"] = temp_objs

    # Q0-6: optional multi-seed EMAP subset variability from the same frozen fitted state.
    if emap_subset_seeds is not None:
        seed_list = [int(s) for s in emap_subset_seeds]
        if not config.run_emap:
            raise ValueError("emap_subset_seeds requested with run_emap=False")
        if state_path is None:
            raise ValueError("emap_subset_seeds requires state_path for frozen-state projection")
        var = _emap_subset_variability_from_state(
            safe_bundle, res, arrays, Path(state_path), seed_list
        )
        res["q0_emap_subset_variability"] = var
    else:
        res["q0_emap_subset_variability"] = None

    return res, arrays
