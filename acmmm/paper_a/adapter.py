"""Paper A A1-P benchmark-independent diagnostic adapter.

Thin orchestration around verified TIL components:
- acmmm.til.baselines.models_v3p (approved-only readouts, source-only normalization/selection)
- acmmm.til.baselines.models / models_v2 (official EMAP projection, deterministic subset selector)
- acmmm.til.diagnostics.interventions (CC/GC donor interventions)
- acmmm.til.diagnostics.til1h_hac_runner (_verify_donor_and_intervention)

No new learning architecture is introduced. All private artifacts are caller-managed;
this module returns JSON-serializable aggregate results plus array artifacts.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from acmmm.til.baselines.models import emap_project_model
from acmmm.til.baselines.models_v2 import select_group_stratified_subset
from acmmm.til.baselines.models_v3p import (
    ADD_POOL,
    APPROVED_MODELS,
    UNI_POOL,
    InteractionMLP,
    fit_and_predict_arrays_v3p,
)
from acmmm.til.diagnostics.interventions import (
    apply_class_conditional_repairing_with_donors,
    apply_group_conditioned_repairing_with_donors,
)
from acmmm.til.diagnostics.til1h_hac_runner import _verify_donor_and_intervention

SCHEMA_VERSION = "paper_a_a1p_diagnostic_v1"
STATE_SCHEMA_VERSION = "paper_a_a1p_model_state_v1"
ROLE_NAMES = (
    "source_train",
    "source_select",
    "source_assess",
    "development_assess",
    "confirmation_assess",
)
REQUIRED_FIT_ROLES = ("source_train", "source_select", "source_assess", "development_assess")
OUTCOME_ROLES = ("source_assess", "development_assess", "confirmation_assess")
INTERVENTION_MODES = ("cc", "gc")
DEFAULT_TEMP_BOUNDS = (-3.0, 3.0)
IDENTITY_TOL = 1e-12
NLL_CLIP_EPS = 1e-7
METRIC_KEYS = (
    "nll_unclipped_micro",
    "nll_unclipped_group_macro",
    "nll_unclipped_class_balanced",
    "nll_clipped_micro",
    "nll_clipped_group_macro",
    "nll_clipped_class_balanced",
    "brier_micro",
    "brier_group_macro",
    "bacc",
    "macro_f1",
)
GROUP_PAIR_SPECS = {
    "add_selected_vs_int_erm": ("selected_add", "int_erm"),
    "uni_selected_vs_int_erm": ("selected_uni", "int_erm"),
    "uni_selected_vs_add_selected": ("selected_uni", "selected_add"),
    "add_selected_vs_lowrank_bilinear": ("selected_add", "lowrank_bilinear"),
    "add_selected_vs_frozen_selected_add_plus_res": ("selected_add", "frozen_selected_add_plus_res"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _numpy_manifest_sha256(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode("utf-8"))
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def _bundle_manifest_sha256(bundle: "PaperABundle") -> str:
    fields = {
        "sample_id": bundle.sample_id,
        "group_id": bundle.group_id,
        "environment_id": bundle.environment_id,
        "target": bundle.target,
        "split_role": bundle.split_role,
        "modality_a": bundle.modality_a,
        "modality_b": bundle.modality_b,
    }
    return _numpy_manifest_sha256(fields)


@dataclass
class PaperABundle:
    """Benchmark-independent paired multimodal bundle with strict role/group isolation."""

    dataset_id: str
    sample_id: np.ndarray
    group_id: np.ndarray
    environment_id: np.ndarray
    modality_a: np.ndarray
    modality_b: np.ndarray
    target: np.ndarray
    split_role: np.ndarray
    observation_provenance: str
    n_classes: int
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sample_id = np.asarray(self.sample_id, dtype=str)
        self.group_id = np.asarray(self.group_id, dtype=str)
        self.environment_id = np.asarray(self.environment_id, dtype=str)
        self.modality_a = np.asarray(self.modality_a)
        self.modality_b = np.asarray(self.modality_b)
        self.target = np.asarray(self.target, dtype=np.int64)
        self.split_role = np.asarray(self.split_role, dtype=str)
        self.n_classes = int(self.n_classes)
        self.validate(check_required_roles=False)

    def validate(self, *, check_required_roles: bool = False) -> None:
        n = len(self.sample_id)
        if n == 0:
            raise ValueError("Empty PaperABundle")
        if not self.dataset_id or not self.observation_provenance:
            raise ValueError("dataset_id and observation_provenance must be non-empty")
        if self.n_classes < 2:
            raise ValueError("n_classes must be >= 2")
        for name, arr in (
            ("group_id", self.group_id),
            ("environment_id", self.environment_id),
            ("modality_a", self.modality_a),
            ("modality_b", self.modality_b),
            ("target", self.target),
            ("split_role", self.split_role),
        ):
            if len(arr) != n:
                raise ValueError(f"Length mismatch for {name}: {len(arr)} != {n}")
        if self.modality_a.ndim != 2 or self.modality_b.ndim != 2:
            raise ValueError("modality_a and modality_b must be 2-D")
        if self.modality_a.shape[0] != n or self.modality_b.shape[0] != n:
            raise ValueError("Feature row count does not match metadata")
        if self.modality_a.shape[1] < 1 or self.modality_b.shape[1] < 1:
            raise ValueError("Feature dimensions must be >= 1")
        if not np.issubdtype(self.modality_a.dtype, np.number) or not np.issubdtype(self.modality_b.dtype, np.number):
            raise ValueError("Features must be numeric")
        if not np.all(np.isfinite(self.modality_a)) or not np.all(np.isfinite(self.modality_b)):
            raise ValueError("Non-finite feature values")
        if len(set(self.sample_id.tolist())) != n:
            raise ValueError("Duplicate sample_id detected")
        if np.any(self.sample_id == "") or np.any(self.group_id == "") or np.any(self.environment_id == ""):
            raise ValueError("Empty sample_id/group_id/environment_id")
        if int(np.min(self.target)) < 0 or int(np.max(self.target)) >= self.n_classes:
            raise ValueError(f"Target labels outside [0, {self.n_classes - 1}]")
        roles_present = set(self.split_role.tolist())
        invalid = roles_present - set(ROLE_NAMES)
        if invalid:
            raise ValueError(f"Invalid split_role values: {sorted(invalid)}")
        if check_required_roles:
            missing = [r for r in REQUIRED_FIT_ROLES if r not in roles_present]
            if missing:
                raise ValueError(f"Missing required roles: {missing}")
        role_groups: dict[str, set[str]] = {}
        for role in ROLE_NAMES:
            mask = self.split_role == role
            if np.any(mask):
                if not np.all(self.group_id[mask] != ""):
                    raise ValueError("Empty group id within role")
                role_groups[role] = set(self.group_id[mask].tolist())
        rlist = list(role_groups.keys())
        for i in range(len(rlist)):
            for j in range(i + 1, len(rlist)):
                overlap = role_groups[rlist[i]] & role_groups[rlist[j]]
                if overlap:
                    raise ValueError(
                        f"Role/group leakage between {rlist[i]} and {rlist[j]}: "
                        f"{sorted(overlap)[:5]}"
                    )

    def role_indices(self, role: str) -> np.ndarray:
        if role not in ROLE_NAMES:
            raise ValueError(f"Unknown role: {role}")
        return np.where(self.split_role == role)[0].astype(np.int64)


@dataclass(frozen=True)
class DiagnosticConfig:
    n_classes: int
    seed: int = 0
    hidden_dim: int = 64
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-3
    capacity_tol: float = 0.05
    residual_rank: int = 16
    record_history: bool = True
    return_model_states: bool = True
    temp_log_bounds: tuple[float, float] = DEFAULT_TEMP_BOUNDS
    emap_max_n: int = 300
    run_emap: bool = True
    run_cc: bool = True
    run_gc: bool = False
    cc_seed_offset: int = 3000
    gc_seed_offset: int = 4000
    confirmation_authorized: bool = False

    def __post_init__(self) -> None:
        if self.n_classes < 2:
            raise ValueError("n_classes must be >= 2")
        if self.hidden_dim < 1 or self.epochs < 1:
            raise ValueError("hidden_dim and epochs must be positive")
        if self.capacity_tol <= 0.0 or self.lr <= 0.0:
            raise ValueError("capacity_tol and lr must be positive")
        if self.temp_log_bounds[0] >= self.temp_log_bounds[1]:
            raise ValueError("Invalid temperature bounds")
        if self.emap_max_n < 1 or self.emap_max_n > 300:
            raise ValueError("emap_max_n must be in [1, 300]")

    def fit_kwargs(self) -> dict[str, Any]:
        return {
            "hidden_dim": int(self.hidden_dim),
            "epochs": int(self.epochs),
            "lr": float(self.lr),
            "weight_decay": float(self.weight_decay),
            "capacity_tol": float(self.capacity_tol),
            "residual_rank": int(self.residual_rank),
            "record_history": bool(self.record_history),
            "return_model_states": bool(self.return_model_states),
        }


def validate_logits(logits: np.ndarray, targets: np.ndarray, n_classes: int, label: str = "logits") -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != n_classes:
        raise ValueError(f"Invalid {label} shape {x.shape}; expected [n, {n_classes}]")
    if len(x) != len(y) or len(x) == 0:
        raise ValueError(f"Invalid {label} row count {len(x)} vs targets {len(y)}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"Non-finite {label}")
    if int(np.min(y)) < 0 or int(np.max(y)) >= n_classes:
        raise ValueError("Label out of bounds")
    return x


def unclipped_nll_obs(logits: np.ndarray, targets: np.ndarray, n_classes: int | None = None) -> np.ndarray:
    y = np.asarray(targets, dtype=np.int64)
    nc = int(np.asarray(logits).shape[1]) if n_classes is None else int(n_classes)
    x = validate_logits(logits, y, nc, "logits")
    m = np.max(x, axis=1, keepdims=True)
    shifted = x - m
    log_z = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
    return log_z - x[np.arange(len(y)), y]


def compute_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
) -> dict[str, float]:
    y = np.asarray(targets, dtype=np.int64)
    g = np.asarray(groups, dtype=str)
    if g.ndim != 1 or len(g) != len(y):
        raise ValueError("Group array length mismatch")
    if len(g) == 0:
        raise ValueError("Empty group array")
    x = validate_logits(logits, y, n_classes, "logits")
    unclip = unclipped_nll_obs(x, y, n_classes)
    m = np.max(x, axis=1, keepdims=True)
    sh = x - m
    probs = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(y)), y], NLL_CLIP_EPS, 1.0 - NLL_CLIP_EPS)
    clip = -np.log(p_true)
    onehot = np.eye(n_classes, dtype=np.float64)[y]
    brier = np.sum((probs - onehot) ** 2, axis=1)
    uniq = np.unique(g)
    preds = np.argmax(x, axis=1)
    recalls, f1s = [], []
    for c in range(n_classes):
        mask = y == c
        if np.any(mask):
            tp = int(np.sum((preds == c) & mask))
            fn = int(np.sum((preds != c) & mask))
            fp = int(np.sum((preds == c) & (~mask)))
            recalls.append(tp / max(tp + fn, 1))
            denom = 2 * tp + fp + fn
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    classes_present = [c for c in range(n_classes) if np.any(y == c)]
    out = {
        "nll_unclipped_micro": float(np.mean(unclip)),
        "nll_unclipped_group_macro": float(np.mean([float(np.mean(unclip[g == u])) for u in uniq])),
        "nll_unclipped_class_balanced": float(np.mean([float(np.mean(unclip[y == c])) for c in classes_present])),
        "nll_clipped_micro": float(np.mean(clip)),
        "nll_clipped_group_macro": float(np.mean([float(np.mean(clip[g == u])) for u in uniq])),
        "nll_clipped_class_balanced": float(np.mean([float(np.mean(clip[y == c])) for c in classes_present])),
        "brier_micro": float(np.mean(brier)),
        "brier_group_macro": float(np.mean([float(np.mean(brier[g == u])) for u in uniq])),
        "bacc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
    }
    if not all(np.isfinite(float(v)) for v in out.values()):
        raise ValueError("Non-finite computed metric")
    return out


def fit_temperature_source_only(
    logits_sel: np.ndarray,
    targets_sel: np.ndarray,
    n_classes: int,
    bounds: tuple[float, float] = DEFAULT_TEMP_BOUNDS,
) -> dict[str, Any]:
    x = validate_logits(logits_sel, targets_sel, n_classes, "source_select logits")
    y = np.asarray(targets_sel, dtype=np.int64)

    def obj(log_t: float) -> float:
        return float(np.mean(unclipped_nll_obs(x / np.exp(log_t), y, n_classes)))

    res = minimize_scalar(obj, bounds=bounds, method="bounded")
    log_t = float(res.x)
    temp = float(np.exp(log_t))
    obj_opt = float(res.fun)
    obj_1 = obj(0.0)
    obj_lo = obj(bounds[0])
    obj_hi = obj(bounds[1])
    out = {
        "temperature": temp,
        "log_temperature": log_t,
        "objective_opt_unclipped_micro": obj_opt,
        "objective_at_T_1": obj_1,
        "objective_at_logT_lo": obj_lo,
        "objective_at_logT_hi": obj_hi,
        "bounds_logT": [float(bounds[0]), float(bounds[1])],
        "boundary_hit_abs_logT_ge_2_99": bool(abs(log_t) >= 2.99),
        "near_flat_objective_lt_1e-4": bool(max(obj_lo, obj_hi) - obj_opt < 1e-4),
    }
    if not np.isfinite(temp) or temp <= 0.0 or not (bounds[0] - 1e-9 <= log_t <= bounds[1] + 1e-9):
        raise ValueError("Temperature outside frozen bounds or non-finite")
    return out


def decomposition_from_metrics(
    m_uni: dict[str, float],
    m_add: dict[str, float],
    m_int: dict[str, float],
    *,
    key: str = "nll_unclipped_group_macro",
) -> dict[str, float]:
    r_uni, r_add, r_int = float(m_uni[key]), float(m_add[key]), float(m_int[key])
    u = r_uni - r_add
    i = r_add - r_int
    m = r_uni - r_int
    if abs(m - (u + i)) > IDENTITY_TOL:
        raise ValueError("Decomposition identity M=U+I violated")
    return {"R_uni": r_uni, "R_add": r_add, "R_int": r_int, "U": u, "I": i, "M": m}


def _stratum_stats(bundle: PaperABundle, role: str, mode: str) -> dict[str, int]:
    idx = bundle.role_indices(role)
    if mode == "cc":
        keys = [(str(bundle.environment_id[i]), int(bundle.target[i])) for i in idx]
    elif mode == "gc":
        keys = [
            (str(bundle.environment_id[i]), str(bundle.group_id[i]), int(bundle.target[i]))
            for i in idx
        ]
    else:
        raise ValueError(f"Unknown intervention mode: {mode}")
    counts = Counter(keys)
    sizes = list(counts.values())
    return {
        "n_total": int(len(idx)),
        "n_strata": int(len(counts)),
        "n_singleton_strata": int(sum(1 for s in sizes if s == 1)),
        "effective_strata": int(sum(1 for s in sizes if s >= 2)),
        "n_eligible_samples": int(sum(s for s in sizes if s >= 2)),
    }


def validate_donor_diagnostic(
    bundle_before: PaperABundle,
    bundle_after: PaperABundle,
    donor: np.ndarray,
    receipt: dict[str, Any],
    role: str,
    mode: str,
    *,
    allow_ineffective_all_singleton: bool = True,
) -> dict[str, Any]:
    """Validate donor permutation and classify effective vs ineffective control."""
    ver = _verify_donor_and_intervention(bundle_before, bundle_after, donor, receipt, role, mode)
    checks = {
        "donor_shape": bool(ver["donor_shape"] == [len(bundle_before.sample_id)]),
        "donor_is_global_permutation": bool(ver["donor_is_global_permutation"]),
        "donor_role_closed": bool(ver["donor_role_closed"]),
        "donor_identity_outside_role": bool(ver["donor_identity_outside_role"]),
        "class_invariance": bool(ver["class_invariance"]),
        "environment_invariance": bool(ver["environment_invariance"]),
        "group_invariance": bool(ver["group_invariance"]) if mode == "gc" else True,
        "repaired_matches_donor_assignment": bool(ver["repaired_matches_donor_assignment"]),
        "exact_empirical_marginal_multiset_preservation": bool(
            ver["exact_empirical_marginal_multiset_preservation"]
        ),
    }
    if not all(checks.values()):
        bad = [k for k, v in checks.items() if not v]
        raise ValueError(f"Invalid donor permutation/contract for {role} mode={mode}: {bad}")
    stats = _stratum_stats(bundle_before, role, mode)
    role_idx = bundle_before.role_indices(role)
    donor_role = np.asarray(donor, dtype=np.int64)[role_idx]
    changed = int(np.sum(donor_role != role_idx))
    fixed = int(len(role_idx) - changed)
    changed_fraction = float(changed / max(len(role_idx), 1))
    receipt_checks = {
        "n_total": int(receipt.get("n_total", -1)) == stats["n_total"] and int(ver["receipt"].get("n_total", -1)) == stats["n_total"],
        "n_changed": int(ver["changed_pair_count"]) == changed,
        "n_fixed_points": int(receipt.get("n_fixed_points", -1)) == fixed,
        "changed_rate": abs(float(receipt.get("changed_rate", float("nan"))) - changed_fraction) <= 1e-12,
        "n_strata": int(receipt.get("n_strata", -1)) == stats["n_strata"],
        "n_singleton_strata": int(receipt.get("n_singleton_strata", -1)) == stats["n_singleton_strata"],
        "n_eligible": int(receipt.get("n_eligible", -1)) == stats["n_eligible_samples"],
        "effective_strata": int(receipt.get("effective_strata", -1)) == stats["effective_strata"],
    }
    if not all(receipt_checks.values()):
        raise ValueError(f"Donor receipt mismatch for {role} mode={mode}: {receipt_checks}")
    if stats["n_eligible_samples"] > 0 and changed == 0:
        raise ValueError(f"Identity-only donor intervention on non-singleton strata for {role} mode={mode}")
    if stats["n_eligible_samples"] == 0:
        if not allow_ineffective_all_singleton:
            raise ValueError("Ineffective intervention control with no eligible strata not allowed here")
        if changed != 0:
            raise ValueError("Donor changed pairs despite all singleton strata")
        status = "ineffective_control"
        effective = False
        reason = "no_eligible_strata"
    else:
        status = "effective"
        effective = True
        reason = "ok"
    out = dict(ver)
    out.update(
        {
            "role": role,
            "mode": mode,
            "donor_sha256": sha256_bytes(np.ascontiguousarray(donor, dtype=np.int64).tobytes()),
            "changed_pair_count": changed,
            "fixed_pair_count": fixed,
            "changed_pair_fraction": changed_fraction,
            "n_total": stats["n_total"],
            "n_strata": stats["n_strata"],
            "n_singleton_strata": stats["n_singleton_strata"],
            "effective_strata": stats["effective_strata"],
            "n_eligible_samples": stats["n_eligible_samples"],
            "n_eligible_strata": stats["effective_strata"],
            "effective": effective,
            "status": status,
            "reason": reason,
            "receipt_checks": receipt_checks,
            "all_verified": True,
        }
    )
    return out


def diagnose_intervention_control(
    bundle: PaperABundle,
    role: str,
    mode: str,
    seed: int,
) -> dict[str, Any]:
    """Run only donor construction/validation for ineffective/effective control checks."""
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
    val = validate_donor_diagnostic(bundle, repaired, donor, receipt, role, mode)
    idx = bundle.role_indices(role)
    b_before = np.asarray(bundle.modality_b[idx], dtype=np.float64)
    b_after = np.asarray(repaired.modality_b[idx], dtype=np.float64)
    val["modality_b_max_abs_diff"] = float(np.max(np.abs(b_before - b_after))) if len(idx) else 0.0
    return val


def _emap_from_state(
    state_dict: dict[str, torch.Tensor],
    d_a: int,
    d_b: int,
    hidden_dim: int,
    n_classes: int,
    a_sub_norm: np.ndarray,
    b_sub_norm: np.ndarray,
) -> np.ndarray:
    model = InteractionMLP(d_a, d_b, hidden_dim, n_classes)
    model.load_state_dict(state_dict, strict=True)
    return emap_project_model(
        model,
        np.ascontiguousarray(a_sub_norm, dtype=np.float32),
        np.ascontiguousarray(b_sub_norm, dtype=np.float32),
    )


def _group_pair_summary(
    preds: dict[str, np.ndarray],
    y: np.ndarray,
    g: np.ndarray,
    sel_uni: str,
    sel_add: str,
    n_classes: int,
) -> dict[str, Any]:
    uniq = np.unique(g)
    res: dict[str, Any] = {}
    for pname, (base_tok, comp_tok) in GROUP_PAIR_SPECS.items():
        base = sel_uni if base_tok == "selected_uni" else (sel_add if base_tok == "selected_add" else base_tok)
        comp = sel_uni if comp_tok == "selected_uni" else (sel_add if comp_tok == "selected_add" else comp_tok)
        obs = unclipped_nll_obs(preds[base], y, n_classes) - unclipped_nll_obs(preds[comp], y, n_classes)
        vec = np.asarray([float(np.mean(obs[g == u])) for u in uniq], dtype=np.float64)
        res[pname] = {
            "base": base,
            "comp": comp,
            "per_group_mean": [float(v) for v in vec.tolist()],
            "group_mean": float(np.mean(vec)),
            "group_positive_fraction": float(np.mean(vec > 0.0)),
            "n_groups": int(len(uniq)),
        }
    return res


def run_diagnostic(
    bundle: PaperABundle,
    config: DiagnosticConfig,
    *,
    state_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run source-only fitting/selection/calibration, EMAP and donor interventions.

    Returns (json_serializable_result, npz_arrays). If state_path is provided, saves
    model_states + normalization_stats via torch.save and records path/hash in result.
    """
    t0 = time.time()
    torch.set_num_threads(int(torch.get_num_threads()))
    bundle.validate(check_required_roles=True)
    if int(config.n_classes) != int(bundle.n_classes):
        raise ValueError("Config n_classes differs from bundle n_classes")
    roles_present = {str(r) for r in np.unique(bundle.split_role).tolist()}
    eval_roles = ["source_assess", "development_assess"]
    confirmation_present = "confirmation_assess" in roles_present
    if confirmation_present and config.confirmation_authorized:
        eval_roles.append("confirmation_assess")
    if "confirmation_assess" in roles_present and not config.confirmation_authorized:
        # locked confirmation role contributes no training/eval reads; still validated for group disjointness
        pass

    ri = {role: bundle.role_indices(role) for role in ROLE_NAMES}
    arrays: dict[str, np.ndarray] = {
        "meta__sample_id": bundle.sample_id.astype(str),
        "meta__group_id": bundle.group_id.astype(str),
        "meta__environment_id": bundle.environment_id.astype(str),
        "meta__target": bundle.target.astype(np.int64),
        "meta__split_role": bundle.split_role.astype(str),
        "feature__modality_a": np.asarray(bundle.modality_a),
        "feature__modality_b": np.asarray(bundle.modality_b),
        "meta__dataset_id": np.asarray(bundle.dataset_id, dtype=str),
        "meta__n_classes": np.asarray(int(bundle.n_classes), dtype=np.int64),
    }
    manifest_sha = _bundle_manifest_sha256(bundle)

    # Prepare donor interventions on evaluation roles before fitting (labels/groups only; no model dependence).
    interventions_meta: dict[str, Any] = {}
    eval_sets: dict[str, tuple[np.ndarray, np.ndarray]] = {
        role: (bundle.modality_a[ri[role]], bundle.modality_b[ri[role]]) for role in eval_roles
    }
    modes = ([("cc")] if config.run_cc else []) + (["gc"] if config.run_gc else [])
    for role in eval_roles:
        for mode in modes:
            seed_used = (config.cc_seed_offset if mode == "cc" else config.gc_seed_offset) + int(config.seed)
            if mode == "cc":
                repaired, receipt, donor = apply_class_conditional_repairing_with_donors(
                    bundle, seed=seed_used, roles=(role,)
                )
            else:
                repaired, receipt, donor = apply_group_conditioned_repairing_with_donors(
                    bundle, seed=seed_used, roles=(role,)
                )
            val = validate_donor_diagnostic(bundle, repaired, donor, receipt, role, mode)
            ikey = f"{role}__{mode}"
            eval_sets[f"{role}_{mode}"] = (bundle.modality_a[ri[role]], repaired.modality_b[ri[role]])
            arrays[f"donor__{role}__{mode}"] = np.asarray(donor, dtype=np.int64)
            interventions_meta[ikey] = {
                "role": role,
                "mode": mode,
                "seed_used": int(seed_used),
                **val,
            }

    fit = fit_and_predict_arrays_v3p(
        a_tr=bundle.modality_a[ri["source_train"]],
        b_tr=bundle.modality_b[ri["source_train"]],
        y_tr=bundle.target[ri["source_train"]],
        a_sel=bundle.modality_a[ri["source_select"]],
        b_sel=bundle.modality_b[ri["source_select"]],
        y_sel=bundle.target[ri["source_select"]],
        g_sel=bundle.group_id[ri["source_select"]],
        eval_sets=eval_sets,
        n_classes=bundle.n_classes,
        seed=config.seed,
        **config.fit_kwargs(),
    )
    if set(fit["preds"].keys()) != set(APPROVED_MODELS):
        raise ValueError("Unexpected model family set from fitter")
    if any("mro" in k.lower() for k in fit["preds"].keys()):
        raise ValueError("Unapproved MRO model present")
    if fit["frozen_base_name"] != fit["selected_add"]:
        raise ValueError("Frozen residual base does not match selected_add")
    if fit["capacity"]["frozen_selected_add_plus_res"]["base_model"] != fit["selected_add"]:
        raise ValueError("Residual base capacity record mismatch")

    # Determine prediction roles persisted.
    prediction_roles = ["source_select", "source_assess", "development_assess"]
    if "confirmation_assess" in eval_roles:
        prediction_roles.append("confirmation_assess")
    for role in eval_roles:
        for mode in modes:
            prediction_roles.append(f"{role}_{mode}")

    # Store predictions and recompute metrics.
    metrics_raw: dict[str, dict[str, dict[str, float]]] = {}
    role_labels_groups: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for role in prediction_roles:
        base = role
        if role.endswith("_cc") or role.endswith("_gc"):
            base = role[:-3]
        idx = ri[base]
        y_r = bundle.target[idx]
        g_r = bundle.group_id[idx]
        role_labels_groups[role] = (y_r, g_r)
        metrics_raw[role] = {}
        for model in APPROVED_MODELS:
            logits = np.asarray(fit["preds"][model][role], dtype=np.float32)
            if logits.shape != (len(idx), bundle.n_classes):
                raise ValueError(f"Unexpected prediction shape {role} {model}: {logits.shape}")
            if not np.all(np.isfinite(logits)):
                raise ValueError(f"Non-finite learned logits for {role} {model}")
            arrays[f"pred__{role}__{model}"] = logits
            metrics_raw[role][model] = compute_metrics(logits, y_r, g_r, bundle.n_classes)

    # Verify source_select selection independently from metrics.
    sel_nll = {
        model: metrics_raw["source_select"][model]["nll_unclipped_group_macro"]
        for model in APPROVED_MODELS
    }
    calc_uni = min(UNI_POOL, key=lambda m: sel_nll[m])
    calc_add = min(ADD_POOL, key=lambda m: sel_nll[m])
    if calc_uni != fit["selected_uni"] or calc_add != fit["selected_add"]:
        raise ValueError("Source_select comparator selection mismatch")
    selected_uni = fit["selected_uni"]
    selected_add = fit["selected_add"]

    # Temperature calibration source_select-only for every model.
    temperatures: dict[str, Any] = {}
    metrics_calibrated: dict[str, dict[str, dict[str, float]]] = {r: {} for r in eval_roles}
    for model in APPROVED_MODELS:
        tinfo = fit_temperature_source_only(
            fit["preds"][model]["source_select"],
            bundle.target[ri["source_select"]],
            bundle.n_classes,
            bounds=config.temp_log_bounds,
        )
        temperatures[model] = tinfo
        T = float(tinfo["temperature"])
        for role in eval_roles:
            y_r, g_r = role_labels_groups[role]
            metrics_calibrated[role][model] = compute_metrics(
                np.asarray(fit["preds"][model][role], dtype=np.float64) / T,
                y_r,
                g_r,
                bundle.n_classes,
            )

    # Raw / calibrated U,I,M decompositions and alternative readouts.
    decomposition: dict[str, Any] = {}
    interaction_readouts: dict[str, Any] = {}
    group_paired: dict[str, Any] = {}
    for role in eval_roles:
        raw_m = metrics_raw[role]
        cal_m = metrics_calibrated[role]
        d_raw = decomposition_from_metrics(raw_m[selected_uni], raw_m[selected_add], raw_m["int_erm"])
        d_cal = decomposition_from_metrics(cal_m[selected_uni], cal_m[selected_add], cal_m["int_erm"])
        calibrated_block = {
            **d_cal,
            "U_temp": d_cal["U"],
            "I_temp": d_cal["I"],
            "M_temp": d_cal["M"],
            "selected_uni": selected_uni,
            "selected_add": selected_add,
        }
        raw_block = {
            **d_raw,
            "selected_uni": selected_uni,
            "selected_add": selected_add,
        }
        decomposition[role] = {"raw": raw_block, "calibrated": calibrated_block}
        interaction_readouts[role] = {
            "raw": {
                "I_lowrank": float(
                    raw_m[selected_add]["nll_unclipped_group_macro"]
                    - raw_m["lowrank_bilinear"]["nll_unclipped_group_macro"]
                ),
                "I_residual": float(
                    raw_m[selected_add]["nll_unclipped_group_macro"]
                    - raw_m["frozen_selected_add_plus_res"]["nll_unclipped_group_macro"]
                ),
            },
            "calibrated": {
                "I_lowrank_temp": float(
                    cal_m[selected_add]["nll_unclipped_group_macro"]
                    - cal_m["lowrank_bilinear"]["nll_unclipped_group_macro"]
                ),
                "I_residual_temp": float(
                    cal_m[selected_add]["nll_unclipped_group_macro"]
                    - cal_m["frozen_selected_add_plus_res"]["nll_unclipped_group_macro"]
                ),
            },
        }
        y_r, g_r = role_labels_groups[role]
        preds_role = {m: np.asarray(fit["preds"][m][role], dtype=np.float64) for m in APPROVED_MODELS}
        group_paired[role] = _group_pair_summary(preds_role, y_r, g_r, selected_uni, selected_add, bundle.n_classes)

    # EMAP diagnostic: independent subset/projection for int_erm on evaluation roles.
    emap_info: dict[str, Any] = {}
    norm = fit["normalization_stats"]
    d_a = int(bundle.modality_a.shape[1])
    d_b = int(bundle.modality_b.shape[1])
    if config.run_emap:
        if not config.return_model_states:
            raise ValueError("EMAP requires return_model_states=True for projection replay")
        for role in eval_roles:
            idx = ri[role]
            y_r, g_r = role_labels_groups[role]
            sub = select_group_stratified_subset(g_r, max_n=config.emap_max_n, seed=config.seed)
            if len(sub) == 0 or len(np.unique(sub)) != len(sub) or np.any(sub < 0) or np.any(sub >= len(idx)):
                raise ValueError(f"Invalid EMAP subset indices for {role}")
            a_raw_sub = np.asarray(bundle.modality_a[idx], dtype=np.float64)[sub]
            b_raw_sub = np.asarray(bundle.modality_b[idx], dtype=np.float64)[sub]
            a_norm_sub = ((a_raw_sub - norm["mean_a"]) / norm["std_a"]).astype(np.float32)
            b_norm_sub = ((b_raw_sub - norm["mean_b"]) / norm["std_b"]).astype(np.float32)
            proj = _emap_from_state(
                fit["model_states"]["int_erm"],
                d_a,
                d_b,
                config.hidden_dim,
                bundle.n_classes,
                a_norm_sub,
                b_norm_sub,
            )
            orig_sub = np.asarray(fit["preds"]["int_erm"][role], dtype=np.float32)[sub]
            if proj.shape != (len(sub), bundle.n_classes) or not np.all(np.isfinite(proj)):
                raise ValueError(f"Invalid EMAP projection output for {role}")
            m_proj = compute_metrics(proj, y_r[sub], g_r[sub], bundle.n_classes)
            m_orig = compute_metrics(orig_sub, y_r[sub], g_r[sub], bundle.n_classes)
            gap = float(m_proj["nll_unclipped_group_macro"] - m_orig["nll_unclipped_group_macro"])
            T_int = float(temperatures["int_erm"]["temperature"])
            m_proj_cal = compute_metrics(proj.astype(np.float64) / T_int, y_r[sub], g_r[sub], bundle.n_classes)
            m_orig_cal = compute_metrics(orig_sub.astype(np.float64) / T_int, y_r[sub], g_r[sub], bundle.n_classes)
            gap_cal = float(m_proj_cal["nll_unclipped_group_macro"] - m_orig_cal["nll_unclipped_group_macro"])
            arrays[f"emap__{role}__subset_idx"] = sub.astype(np.int64)
            arrays[f"emap__{role}__projected_int_erm"] = proj.astype(np.float32)
            arrays[f"emap__{role}__original_int_erm_subset"] = orig_sub.astype(np.float32)
            emap_info[role] = {
                "max_n": int(config.emap_max_n),
                "seed": int(config.seed),
                "subset_indices": [int(x) for x in sub.tolist()],
                "n_subset": int(len(sub)),
                "subset_sha256": sha256_bytes(np.ascontiguousarray(sub, dtype=np.int64).tobytes()),
                "projected_metrics": m_proj,
                "original_metrics": m_orig,
                "gap_group_macro_nll": gap,
                "projected_metrics_calibrated": m_proj_cal,
                "original_metrics_calibrated": m_orig_cal,
                "gap_calibrated_group_macro_nll": gap_cal,
            }

    # Donor intervention shifts from stored predictions.
    for ikey, meta in interventions_meta.items():
        role = meta["role"]
        mode = meta["mode"]
        cc_role = f"{role}_{mode}"
        base_m = metrics_raw[role]
        rep_m = metrics_raw[cc_role]
        meta["shifts_group_macro_nll"] = {
            model: float(
                rep_m[model]["nll_unclipped_group_macro"] - base_m[model]["nll_unclipped_group_macro"]
            )
            for model in APPROVED_MODELS
        }
        meta["unimodal_a_shift_group_macro_nll"] = meta["shifts_group_macro_nll"]["unimodal_a"]
        meta["unimodal_a_max_abs_logit_diff"] = float(
            np.max(
                np.abs(
                    np.asarray(fit["preds"]["unimodal_a"][role], dtype=np.float64)
                    - np.asarray(fit["preds"]["unimodal_a"][cc_role], dtype=np.float64)
                )
            )
        )

    # Normalization stats hashes and optional state persistence.
    normalization_stats_sha256 = {
        k: sha256_bytes(np.asarray(v).tobytes())
        for k, v in norm.items()
    }
    states_sha = None
    states_path_str = None
    if state_path is not None:
        state_path = Path(state_path)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_obj = {
            "schema_version": STATE_SCHEMA_VERSION,
            "config": asdict(config),
            "dataset_id": bundle.dataset_id,
            "selected_uni": selected_uni,
            "selected_add": selected_add,
            "frozen_base_name": fit["frozen_base_name"],
            "model_states": fit["model_states"],
            "normalization_stats": {k: np.asarray(v, dtype=np.float64) for k, v in norm.items()},
            "capacity": fit["capacity"],
            "param_counts": fit["param_counts"],
            "total_param_counts": fit["total_param_counts"],
        }
        torch.save(state_obj, state_path)
        states_sha = sha256_file(state_path)
        states_path_str = str(state_path)

    # Structural gates.
    max_identity_err = 0.0
    for role in eval_roles:
        for kind in ("raw", "calibrated"):
            dd = decomposition[role][kind]
            max_identity_err = max(max_identity_err, abs(float(dd["M"]) - float(dd["U"]) - float(dd["I"])))
    capacity = fit["capacity"]
    add_rel = float(capacity["add_cap"]["relative_param_difference"])
    lr_rel = float(capacity["lowrank_bilinear"]["relative_param_difference"])
    temps_ok = all(
        np.isfinite(t["temperature"]) and t["temperature"] > 0.0
        and config.temp_log_bounds[0] - 1e-9 <= t["log_temperature"] <= config.temp_log_bounds[1] + 1e-9
        for t in temperatures.values()
    )
    donor_meta_values = list(interventions_meta.values())
    structural_gates = {
        "finite_outputs": True,
        "decomposition_identity": bool(max_identity_err <= IDENTITY_TOL),
        "capacity_tolerance": bool(add_rel <= config.capacity_tol and lr_rel <= config.capacity_tol),
        "residual_selected_base_frozen": bool(
            fit["frozen_base_name"] == selected_add
            and capacity["frozen_selected_add_plus_res"]["base_model"] == selected_add
            and bool(capacity["frozen_selected_add_plus_res"]["base_params_frozen"])
        ),
        "approved_families_only": bool(set(fit["preds"].keys()) == set(APPROVED_MODELS)),
        "source_only_selection": bool(calc_uni == selected_uni and calc_add == selected_add),
        "calibration_bounds": bool(temps_ok),
        "donor_verified": bool(all(bool(m["all_verified"]) for m in donor_meta_values)) if donor_meta_values else True,
        "donor_effective": bool(all(bool(m["effective"]) for m in donor_meta_values)) if donor_meta_values else True,
        "emap_finite": bool(all(
            np.all(np.isfinite(arrays[f"emap__{role}__projected_int_erm"]))
            and np.all(np.isfinite(arrays[f"emap__{role}__original_int_erm_subset"]))
            for role in emap_info
        )) if emap_info else True,
    }
    # donor_effective may be False only for an explicitly allowed all-singleton ineffective control;
    # its status is reported separately and does not count as an implementation failure.
    implementation_errors = [
        k for k, v in structural_gates.items()
        if not v and k != "donor_effective"
    ]
    if implementation_errors:
        raise ValueError(f"Structural gate failure: {implementation_errors}")

    result = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": bundle.dataset_id,
        "observation_provenance": bundle.observation_provenance,
        "config": asdict(config),
        "n_rows": int(len(bundle.sample_id)),
        "d_a": d_a,
        "d_b": d_b,
        "n_classes": int(bundle.n_classes),
        "manifest_sha256": manifest_sha,
        "role_counts": {r: int(len(ri[r])) for r in ROLE_NAMES if len(ri[r]) > 0},
        "role_group_counts": {r: int(len(np.unique(bundle.group_id[ri[r]]))) for r in ROLE_NAMES if len(ri[r]) > 0},
        "confirmation_present": bool(confirmation_present),
        "confirmation_authorized": bool("confirmation_assess" in eval_roles),
        "selected_uni": selected_uni,
        "selected_add": selected_add,
        "frozen_base_name": fit["frozen_base_name"],
        "source_select_nll_group_macro": sel_nll,
        "capacity": capacity,
        "param_counts": fit["param_counts"],
        "total_param_counts": fit["total_param_counts"],
        "normalization_stats_sha256": normalization_stats_sha256,
        "training_summary": {
            name: {k: v for k, v in rec.items() if k != "history"}
            for name, rec in fit["training_summaries"].items()
        },
        "prediction_roles": prediction_roles,
        "outcome_roles": eval_roles,
        "metrics_raw": metrics_raw,
        "metrics_calibrated": metrics_calibrated,
        "temperatures": temperatures,
        "decomposition": decomposition,
        "interaction_readouts": interaction_readouts,
        "group_paired": group_paired,
        "emap": emap_info,
        "interventions": interventions_meta,
        "structural_gates": structural_gates,
        "implementation_errors": implementation_errors,
        "state_file": states_path_str,
        "state_sha256": states_sha,
        "fit_seconds": float(time.time() - t0),
    }
    return result, arrays


def run_capacity_sensitivity(
    bundle: PaperABundle,
    configs: list[DiagnosticConfig],
    *,
    state_paths: list[Path | None] | None = None,
) -> list[dict[str, Any]]:
    """Run identical data/roles across a predeclared model-capacity config grid.

    Only configurable hidden_dim/optimizer/epochs settings from the existing approved
    models_v3p implementation are varied; no new architecture is introduced.
    """
    if not configs:
        raise ValueError("configs must be non-empty")
    if state_paths is not None and len(state_paths) != len(configs):
        raise ValueError("state_paths length must match configs")
    out = []
    for i, cfg in enumerate(configs):
        res, arrays = run_diagnostic(
            bundle, cfg, state_path=(state_paths[i] if state_paths is not None else None)
        )
        out.append({"config": asdict(cfg), "result": res, "arrays": arrays})
    return out


def make_sample_size_subsets(
    bundle: PaperABundle,
    budget: dict[str, int],
    *,
    seed: int = 0,
) -> PaperABundle:
    """Create source-only group-stratified subsample bundle with fixed assessment support.

    budget keys are optional source_train/source_select counts. Subsampling is deterministic
    and preserves groups within roles; assessment/development/confirmation rows are untouched.
    """
    allowed = {"source_train", "source_select"}
    if not set(budget.keys()).issubset(allowed):
        raise ValueError("Only source_train/source_select may be subsampled")
    rng = np.random.default_rng(seed)
    keep_mask = np.ones(len(bundle.sample_id), dtype=bool)
    for role in allowed:
        if role not in budget:
            continue
        target_n = int(budget[role])
        idx = bundle.role_indices(role)
        if target_n < 1 or target_n > len(idx):
            raise ValueError(f"Invalid sample budget for {role}: {target_n} (available {len(idx)})")
        if target_n == len(idx):
            chosen = idx
        else:
            groups = bundle.group_id[idx]
            uniq = np.unique(groups)
            chosen_list: list[int] = []
            # Round-robin one row per group per pass for deterministic group coverage.
            per_group = {g: list(idx[groups == g]) for g in uniq}
            for g in uniq:
                rng.shuffle(per_group[g])
            while len(chosen_list) < target_n:
                progressed = False
                for g in uniq:
                    if per_group[g] and len(chosen_list) < target_n:
                        chosen_list.append(int(per_group[g].pop()))
                        progressed = True
                if not progressed:
                    break
            chosen = np.sort(np.asarray(chosen_list, dtype=np.int64))
        role_keep = np.zeros(len(bundle.sample_id), dtype=bool)
        role_keep[chosen] = True
        keep_mask[idx] = role_keep[idx]
    return PaperABundle(
        dataset_id=bundle.dataset_id,
        sample_id=bundle.sample_id[keep_mask],
        group_id=bundle.group_id[keep_mask],
        environment_id=bundle.environment_id[keep_mask],
        modality_a=bundle.modality_a[keep_mask],
        modality_b=bundle.modality_b[keep_mask],
        target=bundle.target[keep_mask],
        split_role=bundle.split_role[keep_mask],
        observation_provenance=bundle.observation_provenance + f"|sample_subset_seed={seed}",
        n_classes=bundle.n_classes,
        extra=dict(bundle.extra),
    )
