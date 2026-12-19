"""Paper A A1-P independent replay.

No production adapter/model/metric/evaluation modules are imported. Recomputes
stable unclipped group-macro NLL, metrics, source-only comparator selection,
source-only temperature calibration and calibrated decompositions, donor
permutation validity/effectiveness/shifts, independent model-state forward
provenance, and independent EMAP projection from saved states and raw features.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar

WORKTREE = Path(__file__).resolve().parents[2]
PRIVATE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1p/synthetic_v1"
)
CONTRACT_PATH = WORKTREE / "acmmm/paper_a/A1P_DIAGNOSTIC_CONTRACT.md"
OFFICIAL_EMAP_PATH = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/EMAP_EMNLP2020/emap.py"
)
OFFICIAL_EMAP_SHA256 = "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e"
ROLE_NAMES = (
    "source_train",
    "source_select",
    "source_assess",
    "development_assess",
    "confirmation_assess",
)
REQUIRED_FIT_ROLES = ("source_train", "source_select", "source_assess", "development_assess")
OUTCOME_ROLES = ("source_assess", "development_assess", "confirmation_assess")
APPROVED_MODELS = (
    "unimodal_a",
    "unimodal_b",
    "add_indep",
    "add_joint",
    "add_cap",
    "int_erm",
    "lowrank_bilinear",
    "frozen_selected_add_plus_res",
)
UNI_POOL = ("unimodal_a", "unimodal_b")
ADD_POOL = ("add_indep", "add_joint", "add_cap")
GROUP_PAIR_SPECS = {
    "add_selected_vs_int_erm": ("selected_add", "int_erm"),
    "uni_selected_vs_int_erm": ("selected_uni", "int_erm"),
    "uni_selected_vs_add_selected": ("selected_uni", "selected_add"),
    "add_selected_vs_lowrank_bilinear": ("selected_add", "lowrank_bilinear"),
    "add_selected_vs_frozen_selected_add_plus_res": ("selected_add", "frozen_selected_add_plus_res"),
}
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
CORE_TOL = 1e-6
PROVENANCE_TOL = 1e-4
TEMP_TOL = 1e-5
IDENTITY_TOL = 1e-12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def npz_manifest_sha256(npz: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(npz):
        a = np.ascontiguousarray(npz[k])
        h.update(k.encode("utf-8"))
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def _numpy_manifest_sha256(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode("utf-8"))
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def _finite(v: Any, label: str) -> float:
    f = float(v)
    if not np.isfinite(f):
        raise ValueError(f"Non-finite value at {label}")
    return f


def _close(got: float, saved: float, label: str, tol: float, diffs: list[float]) -> None:
    got_f = _finite(got, label + ".got")
    saved_f = _finite(saved, label + ".saved")
    d = abs(got_f - saved_f)
    diffs.append(d)
    if d > tol:
        raise ValueError(f"Value mismatch {label}: {got_f} vs {saved_f} (diff {d})")


def _unclip(logits: np.ndarray, targets: np.ndarray, n_classes: int | None = None) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    if x.ndim != 2 or len(x) != len(y) or len(x) == 0:
        raise ValueError("Invalid logits shape in _unclip")
    nc = x.shape[1] if n_classes is None else int(n_classes)
    if x.shape[1] != nc:
        raise ValueError("n_classes mismatch in _unclip")
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite logits")
    if int(np.min(y)) < 0 or int(np.max(y)) >= nc:
        raise ValueError("Label out of bounds")
    m = np.max(x, axis=1, keepdims=True)
    sh = x - m
    log_z = m[:, 0] + np.log(np.sum(np.exp(sh), axis=1))
    return log_z - x[np.arange(len(y)), y]


def _metrics(logits: np.ndarray, y: np.ndarray, g: np.ndarray, n_classes: int) -> dict[str, float]:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    g = np.asarray(g, dtype=str)
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite logits")
    if not np.all(np.isfinite(_unclip(x, y, n_classes))):
        raise ValueError("Non-finite NLL")
    unc = _unclip(x, y, n_classes)
    m = np.max(x, axis=1, keepdims=True)
    sh = x - m
    probs = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0 - 1e-7)
    clip = -np.log(p_true)
    onehot = np.eye(n_classes, dtype=np.float64)[y]
    brier = np.sum((probs - onehot) ** 2, axis=1)
    uniq = np.unique(g)
    if len(uniq) == 0:
        raise ValueError("Empty groups")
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
    present = [c for c in range(n_classes) if np.any(y == c)]
    out = {
        "nll_unclipped_micro": float(np.mean(unc)),
        "nll_unclipped_group_macro": float(np.mean([float(np.mean(unc[g == u])) for u in uniq])),
        "nll_unclipped_class_balanced": float(np.mean([float(np.mean(unc[y == c])) for c in present])),
        "nll_clipped_micro": float(np.mean(clip)),
        "nll_clipped_group_macro": float(np.mean([float(np.mean(clip[g == u])) for u in uniq])),
        "nll_clipped_class_balanced": float(np.mean([float(np.mean(clip[y == c])) for c in present])),
        "brier_micro": float(np.mean(brier)),
        "brier_group_macro": float(np.mean([float(np.mean(brier[g == u])) for u in uniq])),
        "bacc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
    }
    if not all(np.isfinite(v) for v in out.values()):
        raise ValueError("Non-finite computed metric")
    return out


def _fit_temperature(logits_sel: np.ndarray, y_sel: np.ndarray, n_classes: int, bounds: tuple[float, float]) -> dict[str, Any]:
    x = np.asarray(logits_sel, dtype=np.float64)
    y = np.asarray(y_sel, dtype=np.int64)

    def obj(log_t: float) -> float:
        return float(np.mean(_unclip(x / np.exp(log_t), y, n_classes)))

    res = minimize_scalar(obj, bounds=bounds, method="bounded")
    log_t = float(res.x)
    T = float(np.exp(log_t))
    opt = float(res.fun)
    o1 = obj(0.0)
    olo = obj(bounds[0])
    ohi = obj(bounds[1])
    return {
        "temperature": T,
        "log_temperature": log_t,
        "objective_opt_unclipped_micro": opt,
        "objective_at_T_1": o1,
        "objective_at_logT_lo": olo,
        "objective_at_logT_hi": ohi,
        "bounds_logT": [float(bounds[0]), float(bounds[1])],
        "boundary_hit_abs_logT_ge_2_99": bool(abs(log_t) >= 2.99),
        "near_flat_objective_lt_1e-4": bool(max(olo, ohi) - opt < 1e-4),
    }


def _subset_selector(g: np.ndarray, max_n: int, seed: int) -> np.ndarray:
    n = len(g)
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    uniq = np.unique(g)
    per_g = max(1, max_n // len(uniq))
    chosen = []
    for u in uniq:
        idxs = np.where(g == u)[0]
        k = min(len(idxs), per_g)
        chosen.extend(rng.choice(idxs, size=k, replace=False).tolist())
    if len(chosen) < max_n:
        rem = np.setdiff1d(np.arange(n), np.asarray(chosen, dtype=np.int64))
        extra = rng.choice(rem, size=min(len(rem), max_n - len(chosen)), replace=False)
        chosen.extend(extra.tolist())
    return np.sort(np.asarray(chosen[:max_n], dtype=np.int64))


def _decomp(m_uni: dict[str, float], m_add: dict[str, float], m_int: dict[str, float]) -> dict[str, float]:
    ru = float(m_uni["nll_unclipped_group_macro"])
    ra = float(m_add["nll_unclipped_group_macro"])
    ri = float(m_int["nll_unclipped_group_macro"])
    u, i, m = ru - ra, ra - ri, ru - ri
    if abs(m - (u + i)) > IDENTITY_TOL:
        raise ValueError("Decomposition identity violated")
    return {"R_uni": ru, "R_add": ra, "R_int": ri, "U": u, "I": i, "M": m}


def _linear(x: torch.Tensor, sd: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    w = sd[f"{prefix}.weight"].float()
    b = sd[f"{prefix}.bias"].float() if f"{prefix}.bias" in sd else None
    return x @ w.t() + (b if b is not None else 0.0)


def _seq_mlp(x: torch.Tensor, sd: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    x = torch.relu(_linear(x, sd, f"{prefix}.0"))
    x = torch.relu(_linear(x, sd, f"{prefix}.2"))
    return _linear(x, sd, f"{prefix}.4")


def _layer_norm(z: torch.Tensor, sd: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    mean = z.mean(dim=-1, keepdim=True)
    var = z.var(dim=-1, unbiased=False, keepdim=True)
    return (z - mean) / torch.sqrt(var + 1e-5) * sd[f"{prefix}.weight"].float() + sd[f"{prefix}.bias"].float()


def independent_forward(
    sd: dict[str, torch.Tensor],
    model_name: str,
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        if model_name == "unimodal_a":
            return _seq_mlp(a, sd, "net")
        if model_name == "unimodal_b":
            return _seq_mlp(b, sd, "net")
        if model_name == "add_indep":
            return _seq_mlp(a, sd, "a.net") + _seq_mlp(b, sd, "b.net")
        if model_name in ("add_joint", "add_cap"):
            return _seq_mlp(a, sd, "g_a") + _seq_mlp(b, sd, "g_b") + sd["bias"].float()
        if model_name == "int_erm":
            return _seq_mlp(torch.cat([a, b], dim=1), sd, "net")
        if model_name == "lowrank_bilinear":
            fa = torch.relu(_linear(a, sd, "proj_a"))
            fb = torch.relu(_linear(b, sd, "proj_b"))
            return (
                _linear(fa, sd, "add_a")
                + _linear(fb, sd, "add_b")
                + _linear(_linear(fa, sd, "u_a") * _linear(fb, sd, "u_b"), sd, "head")
            )
        if model_name == "frozen_selected_add_plus_res":
            pre = "frozen_base"
            if f"{pre}.a.net.0.weight" in sd:
                base = _seq_mlp(a, sd, "frozen_base.a.net") + _seq_mlp(b, sd, "frozen_base.b.net")
            elif f"{pre}.g_a.0.weight" in sd:
                base = (
                    _seq_mlp(a, sd, "frozen_base.g_a")
                    + _seq_mlp(b, sd, "frozen_base.g_b")
                    + sd["frozen_base.bias"].float()
                )
            else:
                raise ValueError("Unknown frozen_base architecture")
            ua = _layer_norm(_linear(a, sd, "u_a.0"), sd, "u_a.1")
            ub = _layer_norm(_linear(b, sd, "u_b.0"), sd, "u_b.1")
            return base + _linear(ua * ub, sd, "head")
    raise ValueError(f"Unknown model {model_name}")


def _load_official_emap() -> Any:
    if not OFFICIAL_EMAP_PATH.exists():
        raise FileNotFoundError(f"Missing official EMAP reference: {OFFICIAL_EMAP_PATH}")
    if sha256_file(OFFICIAL_EMAP_PATH) != OFFICIAL_EMAP_SHA256:
        raise ValueError("Official EMAP reference SHA-256 mismatch")
    spec = importlib.util.spec_from_file_location("paper_a_official_emap", str(OFFICIAL_EMAP_PATH))
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load official EMAP")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.emap


def _emap_project_independent(
    sd: dict[str, torch.Tensor],
    a_sub_norm: np.ndarray,
    b_sub_norm: np.ndarray,
    n_classes: int,
    emap_fn: Any,
) -> np.ndarray:
    a = torch.from_numpy(np.ascontiguousarray(a_sub_norm, dtype=np.float32))
    b = torch.from_numpy(np.ascontiguousarray(b_sub_norm, dtype=np.float32))
    n = len(a)
    if n == 0 or n > 300:
        raise ValueError(f"EMAP subset size {n} outside (0,300]")
    idx2logits: dict[int, dict[int, np.ndarray]] = {}
    with torch.no_grad():
        for i in range(n):
            a_rep = a[i : i + 1].repeat(n, 1)
            out = independent_forward(sd, "int_erm", a_rep, b).detach().cpu().numpy().astype(np.float32)
            if out.shape != (n, n_classes) or not np.all(np.isfinite(out)):
                raise ValueError("Non-finite/incorrect independent EMAP grid")
            idx2logits[i] = {j: out[j] for j in range(n)}
    proj = np.asarray(emap_fn(idx2logits), dtype=np.float32)
    if proj.shape != (n, n_classes) or not np.all(np.isfinite(proj)):
        raise ValueError("Invalid independent EMAP output")
    return proj


def _stratum_stats(full_role: np.ndarray, env: np.ndarray, group: np.ndarray, target: np.ndarray, role: str, mode: str) -> dict[str, int]:
    idx = np.where(full_role == role)[0]
    if mode == "cc":
        keys = [(str(env[i]), int(target[i])) for i in idx]
    elif mode == "gc":
        keys = [(str(env[i]), str(group[i]), int(target[i])) for i in idx]
    else:
        raise ValueError("Unknown intervention mode")
    from collections import Counter
    counts = Counter(keys)
    sizes = list(counts.values())
    return {
        "n_total": int(len(idx)),
        "n_strata": int(len(counts)),
        "n_singleton_strata": int(sum(1 for s in sizes if s == 1)),
        "effective_strata": int(sum(1 for s in sizes if s >= 2)),
        "n_eligible_samples": int(sum(s for s in sizes if s >= 2)),
    }


def _verify_donor(
    npz: dict[str, np.ndarray],
    key: str,
    base_role: str,
    mode: str,
    donor: np.ndarray,
    meta: dict[str, Any],
    n_rows: int,
    full_role: np.ndarray,
    group: np.ndarray,
    env: np.ndarray,
    target: np.ndarray,
    donor_meta: dict[str, Any],
    diffs_core: list[float],
) -> None:
    role_idx = np.where(full_role == base_role)[0].astype(np.int64)
    if donor.shape != (n_rows,):
        raise ValueError("Invalid donor permutation shape")
    if not np.array_equal(np.sort(donor), np.arange(n_rows, dtype=np.int64)):
        raise ValueError("Invalid donor permutation: not a global permutation")
    if not np.all(np.isin(donor[role_idx], role_idx)):
        raise ValueError("Invalid donor permutation: donor role leakage")
    outside = np.setdiff1d(np.arange(n_rows, dtype=np.int64), role_idx, assume_unique=True)
    if not np.all(donor[outside] == outside):
        raise ValueError("Invalid donor permutation: identity outside role violated")
    if not np.array_equal(target[donor], target):
        raise ValueError("Invalid donor permutation: class invariance violated")
    if not np.array_equal(env[donor], env):
        raise ValueError("Invalid donor permutation: environment invariance violated")
    if mode == "gc" and not np.array_equal(group[donor], group):
        raise ValueError("Invalid donor permutation: group invariance violated")
    # Empirical marginal multiset preservation within role using feature rows.
    b_full = np.asarray(npz[f"{key}__feature__modality_b"], dtype=np.float64)
    before = sorted(sha256_bytes(np.ascontiguousarray(b_full[i]).tobytes()) for i in role_idx)
    after = sorted(sha256_bytes(np.ascontiguousarray(b_full[donor[i]]).tobytes()) for i in role_idx)
    if before != after:
        raise ValueError("Invalid donor permutation: marginal multiset violation")
    stats = _stratum_stats(full_role, env, group, target, base_role, mode)
    changed = int(np.sum(donor[role_idx] != role_idx))
    fixed = int(len(role_idx) - changed)
    frac = float(changed / max(len(role_idx), 1))
    if int(donor_meta.get("changed_pair_count", -1)) != changed:
        raise ValueError("Donor changed count mismatch")
    if abs(float(donor_meta.get("changed_pair_fraction", -1.0)) - frac) > 1e-12:
        raise ValueError("Donor changed fraction mismatch")
    if int(donor_meta.get("n_total", -1)) != stats["n_total"]:
        raise ValueError("Donor n_total mismatch")
    if int(donor_meta.get("n_strata", -1)) != stats["n_strata"]:
        raise ValueError("Donor n_strata mismatch")
    if int(donor_meta.get("n_singleton_strata", -1)) != stats["n_singleton_strata"]:
        raise ValueError("Donor singleton strata mismatch")
    if int(donor_meta.get("effective_strata", -1)) != stats["effective_strata"]:
        raise ValueError("Donor eligible/effective strata mismatch")
    if int(donor_meta.get("n_eligible_samples", -1)) != stats["n_eligible_samples"]:
        raise ValueError("Donor eligible samples mismatch")
    if donor_meta.get("donor_sha256") != sha256_bytes(np.ascontiguousarray(donor, dtype=np.int64).tobytes()):
        raise ValueError("Donor hash mismatch")
    if stats["n_eligible_samples"] > 0 and changed == 0:
        raise ValueError("Identity-only donor intervention on non-singleton strata")
    if stats["n_eligible_samples"] == 0:
        if changed != 0:
            raise ValueError("Donor changed pairs despite singleton strata")
        if donor_meta.get("status") != "ineffective_control" or donor_meta.get("effective") is not False:
            raise ValueError("Ineffective control status mismatch")
        if donor_meta.get("reason") != "no_eligible_strata":
            raise ValueError("Ineffective control reason mismatch")
    else:
        if donor_meta.get("status") != "effective" or donor_meta.get("effective") is not True:
            raise ValueError("Effective intervention status mismatch")
    if not bool(donor_meta.get("all_verified", False)):
        raise ValueError("Donor verification flag false")
    _close(float(fixed), float(donor_meta.get("fixed_pair_count", -1)), "donor.fixed_pair_count", CORE_TOL, diffs_core)


def load_replay_context(private_root: Path) -> dict[str, Any]:
    private_root = Path(private_root)
    results_path = private_root / "results_private_v1.json"
    npz_path = private_root / "predictions_private_v1.npz"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as z:
        npz = {k: z[k] for k in z.files}
    states: dict[str, Any] = {}
    state_hashes: dict[str, str] = {}
    for key, rec in results["records"].items():
        sp = Path(rec["state_file"])
        if not sp.exists():
            alt = private_root / rec["state_file"]
            if alt.exists():
                sp = alt
        state_hashes[key] = sha256_file(sp) if sp.exists() else None
        states[key] = torch.load(str(sp), map_location="cpu", weights_only=False) if sp.exists() else None
    return {
        "private_root": private_root,
        "results_path": results_path,
        "npz_path": npz_path,
        "results": results,
        "npz": npz,
        "states": states,
        "state_hashes": state_hashes,
        "results_sha256": sha256_file(results_path),
        "npz_file_sha256": sha256_file(npz_path),
        "contract_sha256": sha256_file(CONTRACT_PATH),
        "official_emap_sha256": sha256_file(OFFICIAL_EMAP_PATH) if OFFICIAL_EMAP_PATH.exists() else None,
    }


def verify_and_replay(
    results: dict[str, Any],
    npz: dict[str, np.ndarray],
    ctx: dict[str, Any],
    *,
    expected_contract_sha256: str | None = None,
) -> dict[str, Any]:
    core_diffs: list[float] = []
    prov_diffs: list[float] = []
    gate_checks = 0
    if results.get("schema_version") != "paper_a_a1p_private_results_v1":
        raise ValueError("Unexpected private results schema_version")
    if results.get("contract_schema") != "paper_a_a1p_diagnostic_v1":
        raise ValueError("Unexpected contract schema")
    contract_sha = sha256_file(CONTRACT_PATH)
    if results.get("contract_sha256") != contract_sha:
        raise ValueError("Contract SHA mismatch/corrupted receipt")
    if expected_contract_sha256 is not None and contract_sha != expected_contract_sha256:
        raise ValueError("Frozen contract SHA mismatch")
    if results.get("npz_manifest_sha256") != npz_manifest_sha256(npz):
        raise ValueError("NPZ artifact manifest checksum mismatch")
    # Source file provenance hashes recorded in private results.
    for relpath, expected in results.get("source_files_sha256", {}).items():
        p = Path(relpath)
        if not p.is_absolute():
            p = WORKTREE / p
        if not p.exists():
            raise ValueError(f"Missing source file in receipt: {relpath}")
        if sha256_file(p) != expected:
            raise ValueError(f"Source file hash mismatch in receipt: {relpath}")
        gate_checks += 1
    if results.get("official_emap_sha256") != OFFICIAL_EMAP_SHA256:
        raise ValueError("Official EMAP hash mismatch")
    if ctx.get("official_emap_sha256") != OFFICIAL_EMAP_SHA256:
        raise ValueError("Current official EMAP hash mismatch")
    emap_fn = _load_official_emap()
    records = results.get("records")
    if not isinstance(records, dict) or len(records) == 0:
        raise ValueError("Missing records in replay results")
    for key, rec in records.items():
        _finite(rec.get("seed", 0), f"{key}.seed")
        res = rec.get("result")
        if not isinstance(res, dict) or res.get("schema_version") != "paper_a_a1p_diagnostic_v1":
            raise ValueError(f"Invalid record result schema {key}")
        cfg = res["config"]
        n_classes = int(res["n_classes"])
        if n_classes < 2:
            raise ValueError("Invalid n_classes")
        # Full arrays + metadata.
        def arr(name: str) -> np.ndarray:
            k = f"{key}__{name}"
            if k not in npz:
                raise ValueError(f"Missing required NPZ key {k}")
            return npz[k]
        sample_id = np.asarray(arr("meta__sample_id"), dtype=str)
        group_id = np.asarray(arr("meta__group_id"), dtype=str)
        env_id = np.asarray(arr("meta__environment_id"), dtype=str)
        target = np.asarray(arr("meta__target"), dtype=np.int64)
        split_role = np.asarray(arr("meta__split_role"), dtype=str)
        a_full_raw = np.asarray(arr("feature__modality_a"))
        b_full_raw = np.asarray(arr("feature__modality_b"))
        n_rows = len(sample_id)
        if n_rows == 0 or a_full_raw.shape[0] != n_rows or b_full_raw.shape[0] != n_rows:
            raise ValueError(f"Shape mismatch in record {key}")
        if a_full_raw.ndim != 2 or b_full_raw.ndim != 2 or not np.all(np.isfinite(a_full_raw)) or not np.all(np.isfinite(b_full_raw)):
            raise ValueError(f"Non-finite or invalid features in {key}")
        if len(set(sample_id.tolist())) != n_rows:
            raise ValueError(f"Duplicate sample_id in {key}")
        allowed_roles = set(ROLE_NAMES)
        if not set(split_role.tolist()).issubset(allowed_roles):
            raise ValueError(f"Invalid role in {key}")
        if any(r not in set(split_role.tolist()) for r in REQUIRED_FIT_ROLES):
            raise ValueError(f"Missing required role in {key}")
        if int(np.min(target)) < 0 or int(np.max(target)) >= n_classes:
            raise ValueError(f"Invalid labels in {key}")
        # Role/group isolation.
        role_sets = {}
        for r in ROLE_NAMES:
            mask = split_role == r
            if np.any(mask):
                role_sets[r] = set(group_id[mask].tolist())
        rlist = list(role_sets.keys())
        for i in range(len(rlist)):
            for j in range(i + 1, len(rlist)):
                overlap = role_sets[rlist[i]] & role_sets[rlist[j]]
                if overlap:
                    raise ValueError(f"Role/group leakage in {key}: {rlist[i]} vs {rlist[j]}")
        expected_role_counts = {r: int(np.sum(split_role == r)) for r in ROLE_NAMES if np.any(split_role == r)}
        if res.get("role_counts") != expected_role_counts:
            raise ValueError(f"Role counts mismatch in {key}")
        expected_group_counts = {r: int(len(np.unique(group_id[split_role == r]))) for r in expected_role_counts}
        if res.get("role_group_counts") != expected_group_counts:
            raise ValueError(f"Role group counts mismatch in {key}")
        # Manifest hash + envelope checks.
        fields = {
            "sample_id": sample_id,
            "group_id": group_id,
            "environment_id": env_id,
            "target": target,
            "split_role": split_role,
            "modality_a": a_full_raw,
            "modality_b": b_full_raw,
        }
        if res.get("manifest_sha256") != _numpy_manifest_sha256(fields):
            raise ValueError(f"Manifest identity hash mismatch in {key}")
        if res.get("compatibility_placeholder") is not None:
            raise ValueError("Unexpected placeholder")
        if res.get("dataset_id") != rec.get("case"):
            raise ValueError(f"Dataset/case identity mismatch in {key}")
        if int(res.get("n_rows", -1)) != n_rows or int(res.get("d_a", -1)) != a_full_raw.shape[1] or int(res.get("d_b", -1)) != b_full_raw.shape[1]:
            raise ValueError(f"Dimension metadata mismatch in {key}")
        # State object + normalization provenance.
        state = ctx["states"].get(key)
        if state is None:
            raise ValueError(f"Missing model state object for {key}")
        state_path = Path(rec["state_file"]) if rec.get("state_file") else None
        if state_path is None:
            state_path = Path(res["state_file"])
        if not state_path.is_absolute():
            alt = ctx["private_root"] / state_path
            if alt.exists():
                state_path = alt
        if not state_path.exists():
            raise ValueError(f"Model state file missing for {key}")
        if res.get("state_sha256") != ctx["state_hashes"].get(key):
            raise ValueError(f"Model state file hash mismatch for {key}")
        if res.get("state_sha256") != sha256_file(state_path):
            raise ValueError(f"Model state file hash mismatch on disk for {key}")
        if state.get("schema_version") != "paper_a_a1p_model_state_v1":
            raise ValueError("Unexpected state schema_version")
        if state.get("dataset_id") != res.get("dataset_id") or state.get("selected_add") != res.get("selected_add") or state.get("selected_uni") != res.get("selected_uni"):
            raise ValueError(f"State identity mismatch in {key}")
        norm = state["normalization_stats"]
        tr_idx = np.where(split_role == "source_train")[0].astype(np.int64)
        ma = np.asarray(a_full_raw[tr_idx].mean(0, keepdims=True), dtype=np.float64)
        sa = np.maximum(np.asarray(a_full_raw[tr_idx].std(0, keepdims=True), dtype=np.float64), 1e-6)
        mb = np.asarray(b_full_raw[tr_idx].mean(0, keepdims=True), dtype=np.float64)
        sb = np.maximum(np.asarray(b_full_raw[tr_idx].std(0, keepdims=True), dtype=np.float64), 1e-6)
        for nm, arr_norm in (("mean_a", ma), ("std_a", sa), ("mean_b", mb), ("std_b", sb)):
            saved = np.asarray(norm[nm], dtype=np.float64)
            d = float(np.max(np.abs(saved.reshape(-1) - arr_norm.reshape(-1))))
            prov_diffs.append(d)
            if d > PROVENANCE_TOL:
                raise ValueError(f"Normalization stat provenance mismatch {key} {nm}: {d}")
            expected_hash = sha256_bytes(np.asarray(norm[nm]).tobytes())
            if res["normalization_stats_sha256"][nm] != expected_hash:
                raise ValueError(f"Normalization stats hash mismatch {key} {nm}")
        model_states = state["model_states"]
        if set(model_states.keys()) != set(APPROVED_MODELS):
            raise ValueError(f"Approved model family set mismatch in {key}")
        # Prediction roles and metadata.
        pred_roles = res.get("prediction_roles")
        outcome_roles = res.get("outcome_roles")
        if not isinstance(pred_roles, list) or not isinstance(outcome_roles, list):
            raise ValueError("Missing prediction/outcome roles")
        eval_roles_expected = ["source_assess", "development_assess"]
        if "confirmation_assess" in expected_role_counts and bool(cfg.get("confirmation_authorized", False)):
            eval_roles_expected.append("confirmation_assess")
        if outcome_roles != eval_roles_expected:
            raise ValueError(f"Outcome role contract mismatch in {key}")
        expected_pred_roles = ["source_select", "source_assess", "development_assess"]
        if "confirmation_assess" in eval_roles_expected:
            expected_pred_roles.append("confirmation_assess")
        for role in eval_roles_expected:
            if bool(cfg.get("run_cc", True)):
                expected_pred_roles.append(f"{role}_cc")
            if bool(cfg.get("run_gc", False)):
                expected_pred_roles.append(f"{role}_gc")
        if pred_roles != expected_pred_roles:
            raise ValueError(f"Prediction role list mismatch in {key}")
        # Check presence and finiteness of all prediction arrays before metric checks.
        logits_by_role: dict[str, dict[str, np.ndarray]] = {}
        for role in pred_roles:
            base_role = role[:-3] if (role.endswith("_cc") or role.endswith("_gc")) else role
            idx = np.where(split_role == base_role)[0].astype(np.int64)
            logits_by_role[role] = {}
            for model in APPROVED_MODELS:
                pk = f"{key}__pred__{role}__{model}"
                if pk not in npz:
                    raise ValueError(f"Missing required NPZ key {pk}")
                z = np.asarray(npz[pk], dtype=np.float64)
                if z.shape != (len(idx), n_classes):
                    raise ValueError(f"Prediction shape mismatch {key} {role} {model}")
                if not np.all(np.isfinite(z)):
                    raise ValueError(f"Non-finite learned logits {key} {role} {model}")
                logits_by_role[role][model] = z
        # Raw metrics replay.
        metrics_calc: dict[str, dict[str, dict[str, float]]] = {}
        for role in pred_roles:
            base_role = role[:-3] if (role.endswith("_cc") or role.endswith("_gc")) else role
            idx = np.where(split_role == base_role)[0].astype(np.int64)
            y_r, g_r = target[idx], group_id[idx]
            metrics_calc[role] = {}
            if role not in res["metrics_raw"]:
                raise ValueError(f"Missing stored metrics_raw role {key}.{role}")
            for model in APPROVED_MODELS:
                m = _metrics(logits_by_role[role][model], y_r, g_r, n_classes)
                metrics_calc[role][model] = m
                for mk in METRIC_KEYS:
                    _close(m[mk], res["metrics_raw"][role][model][mk], f"{key}.metrics_raw.{role}.{model}.{mk}", CORE_TOL, core_diffs)
        # Source-only comparator selection replay.
        sel_nll = {m: metrics_calc["source_select"][m]["nll_unclipped_group_macro"] for m in APPROVED_MODELS}
        calc_uni = min(UNI_POOL, key=lambda m: sel_nll[m])
        calc_add = min(ADD_POOL, key=lambda m: sel_nll[m])
        if calc_uni != res.get("selected_uni") or calc_add != res.get("selected_add"):
            raise ValueError(f"Comparator selection mismatch in {key}: stored ({res.get('selected_uni')},{res.get('selected_add')}) vs ({calc_uni},{calc_add})")
        for m in APPROVED_MODELS:
            _close(sel_nll[m], res["source_select_nll_group_macro"][m], f"{key}.source_select_nll.{m}", CORE_TOL, core_diffs)
        gate_checks += 1
        # Capacity/residual gates replay (stored capacity consistency).
        cap = res["capacity"]
        if cap["frozen_selected_add_plus_res"]["base_model"] != calc_add or res.get("frozen_base_name") != calc_add:
            raise ValueError(f"Residual base mismatch in {key}")
        gate_checks += 1
        # Temperature replay + calibrated metrics.
        bounds = tuple(float(x) for x in cfg.get("temp_log_bounds", [-3.0, 3.0]))
        temps_calc: dict[str, dict[str, Any]] = {}
        cal_metrics_calc: dict[str, dict[str, dict[str, float]]] = {r: {} for r in outcome_roles}
        sel_idx = np.where(split_role == "source_select")[0].astype(np.int64)
        for model in APPROVED_MODELS:
            tinfo = _fit_temperature(logits_by_role["source_select"][model], target[sel_idx], n_classes, bounds)
            if not np.isfinite(tinfo["temperature"]) or tinfo["temperature"] <= 0.0:
                raise ValueError(f"Temperature outside frozen bounds {key} {model}")
            if not (bounds[0] - 1e-9 <= tinfo["log_temperature"] <= bounds[1] + 1e-9):
                raise ValueError(f"Temperature outside frozen bounds {key} {model}")
            temps_calc[model] = tinfo
            st = res["temperatures"][model]
            _close(tinfo["temperature"], st["temperature"], f"{key}.temp.{model}.temperature", TEMP_TOL, core_diffs)
            _close(tinfo["log_temperature"], st["log_temperature"], f"{key}.temp.{model}.logT", TEMP_TOL, core_diffs)
            _close(tinfo["objective_opt_unclipped_micro"], st["objective_opt_unclipped_micro"], f"{key}.temp.{model}.opt", TEMP_TOL, core_diffs)
            _close(tinfo["objective_at_T_1"], st["objective_at_T_1"], f"{key}.temp.{model}.obj1", TEMP_TOL, core_diffs)
            if bool(st["boundary_hit_abs_logT_ge_2_99"]) != tinfo["boundary_hit_abs_logT_ge_2_99"]:
                raise ValueError(f"Temperature boundary flag mismatch {key} {model}")
            if bool(st["near_flat_objective_lt_1e-4"]) != tinfo["near_flat_objective_lt_1e-4"]:
                raise ValueError(f"Temperature near-flat flag mismatch {key} {model}")
            T = tinfo["temperature"]
            for role in outcome_roles:
                idx = np.where(split_role == role)[0].astype(np.int64)
                cm = _metrics(logits_by_role[role][model] / T, target[idx], group_id[idx], n_classes)
                cal_metrics_calc[role][model] = cm
                for mk in METRIC_KEYS:
                    _close(cm[mk], res["metrics_calibrated"][role][model][mk], f"{key}.metrics_calibrated.{role}.{model}.{mk}", CORE_TOL, core_diffs)
        # Raw and calibrated decompositions/readouts replay.
        for role in outcome_roles:
            for kind, metrics_block in (("raw", metrics_calc[role]), ("calibrated", cal_metrics_calc[role])):
                dcalc = _decomp(metrics_block[calc_uni], metrics_block[calc_add], metrics_block["int_erm"])
                saved_d = res["decomposition"][role][kind]
                for dk in ("R_uni", "R_add", "R_int", "U", "I", "M"):
                    _close(dcalc[dk], saved_d[dk], f"{key}.decomp.{role}.{kind}.{dk}", CORE_TOL, core_diffs)
                if abs(dcalc["M"] - dcalc["U"] - dcalc["I"]) > IDENTITY_TOL:
                    raise ValueError("Decomposition identity violated")
                gate_checks += 1
                if kind == "calibrated":
                    for alias, basek in (("U_temp", "U"), ("I_temp", "I"), ("M_temp", "M")):
                        _close(dcalc[basek], saved_d[alias], f"{key}.decomp.{role}.{kind}.{alias}", CORE_TOL, core_diffs)
            rm = metrics_calc[role]
            cm = cal_metrics_calc[role]
            i_lr = rm[calc_add]["nll_unclipped_group_macro"] - rm["lowrank_bilinear"]["nll_unclipped_group_macro"]
            i_res = rm[calc_add]["nll_unclipped_group_macro"] - rm["frozen_selected_add_plus_res"]["nll_unclipped_group_macro"]
            i_lr_t = cm[calc_add]["nll_unclipped_group_macro"] - cm["lowrank_bilinear"]["nll_unclipped_group_macro"]
            i_res_t = cm[calc_add]["nll_unclipped_group_macro"] - cm["frozen_selected_add_plus_res"]["nll_unclipped_group_macro"]
            _close(i_lr, res["interaction_readouts"][role]["raw"]["I_lowrank"], f"{key}.readout.{role}.raw.I_lowrank", CORE_TOL, core_diffs)
            _close(i_res, res["interaction_readouts"][role]["raw"]["I_residual"], f"{key}.readout.{role}.raw.I_residual", CORE_TOL, core_diffs)
            _close(i_lr_t, res["interaction_readouts"][role]["calibrated"]["I_lowrank_temp"], f"{key}.readout.{role}.cal.I_lowrank_temp", CORE_TOL, core_diffs)
            _close(i_res_t, res["interaction_readouts"][role]["calibrated"]["I_residual_temp"], f"{key}.readout.{role}.cal.I_residual_temp", CORE_TOL, core_diffs)
        # Group-paired vectors replay.
        for role in outcome_roles:
            idx = np.where(split_role == role)[0].astype(np.int64)
            y_r, g_r = target[idx], group_id[idx]
            uniq = np.unique(g_r)
            for pname, (base_tok, comp_tok) in GROUP_PAIR_SPECS.items():
                bm = calc_uni if base_tok == "selected_uni" else (calc_add if base_tok == "selected_add" else base_tok)
                cm = calc_uni if comp_tok == "selected_uni" else (calc_add if comp_tok == "selected_add" else comp_tok)
                obs = _unclip(logits_by_role[role][bm], y_r, n_classes) - _unclip(logits_by_role[role][cm], y_r, n_classes)
                vec = np.asarray([float(np.mean(obs[g_r == u])) for u in uniq], dtype=np.float64)
                saved = res["group_paired"][role][pname]
                if saved["base"] != bm or saved["comp"] != cm or int(saved["n_groups"]) != len(uniq):
                    raise ValueError(f"Group paired identity mismatch {key}.{role}.{pname}")
                _close(float(np.mean(vec)), saved["group_mean"], f"{key}.group_paired.{role}.{pname}.mean", CORE_TOL, core_diffs)
                if len(saved["per_group_mean"]) != len(vec):
                    raise ValueError(f"Group paired vector length mismatch {key}.{role}.{pname}")
                for i, v in enumerate(vec):
                    _close(v, saved["per_group_mean"][i], f"{key}.group_paired.{role}.{pname}.g{i}", CORE_TOL, core_diffs)
        # Donor interventions replay + shifts.
        stored_interventions = res.get("interventions", {})
        for ikey, meta in stored_interventions.items():
            role = meta["role"]
            mode = meta["mode"]
            base_role = role[:-3] if role.endswith("_cc") or role.endswith("_gc") else role
            if role not in pred_roles or f"{base_role}_{mode}" not in pred_roles:
                raise ValueError(f"Missing intervention prediction role {ikey} in {key}")
            donor = np.asarray(arr(f"donor__{base_role}__{mode}"), dtype=np.int64)
            _verify_donor(npz, key, base_role, mode, donor, meta, n_rows, split_role, group_id, env_id, target, meta, core_diffs)
            shifts_saved = meta.get("shifts_group_macro_nll", {})
            if set(shifts_saved.keys()) != set(APPROVED_MODELS):
                raise ValueError(f"Missing intervention shift entries {key}.{ikey}")
            for model in APPROVED_MODELS:
                base_nll = metrics_calc[base_role][model]["nll_unclipped_group_macro"]
                rep_nll = metrics_calc[f"{base_role}_{mode}"][model]["nll_unclipped_group_macro"]
                _close(float(rep_nll - base_nll), shifts_saved[model], f"{key}.intervention.{role}.{mode}.{model}.shift", CORE_TOL, core_diffs)
            # unimodal_a must be exactly invariant under modality-B-only intervention.
            max_diff = float(np.max(np.abs(logits_by_role[role]["unimodal_a"] - logits_by_role[f"{base_role}_{mode}"]["unimodal_a"])))
            if max_diff != 0.0:
                raise ValueError(f"unimodal_a intervention invariance violated {key}.{ikey}: {max_diff}")
            _close(max_diff, meta["unimodal_a_max_abs_logit_diff"], f"{key}.intervention.{role}.{mode}.uni_a_diff", CORE_TOL, core_diffs)
        # EMAP replay: subset identity + independent projection + metrics/gaps.
        for role, emap_saved in res.get("emap", {}).items():
            if role not in outcome_roles:
                raise ValueError(f"Unexpected EMAP role {role} in {key}")
            idx = np.where(split_role == role)[0].astype(np.int64)
            y_r, g_r = target[idx], group_id[idx]
            max_n = int(cfg.get("emap_max_n", 300))
            emap_seed = int(emap_saved.get("seed", cfg.get("seed", 0)))
            if max_n != int(emap_saved.get("max_n", -1)) or emap_seed != int(cfg.get("seed", 0)):
                raise ValueError(f"EMAP subset contract mismatch {key}.{role}")
            sub_expected = _subset_selector(g_r, max_n, emap_seed)
            sub_npz = np.asarray(arr(f"emap__{role}__subset_idx"), dtype=np.int64)
            if not np.array_equal(sub_expected, sub_npz):
                raise ValueError(f"EMAP subset identity mismatch {key}.{role}")
            saved_sub = emap_saved["subset_indices"]
            if len(saved_sub) != len(sub_expected) or any(int(a) != int(b) for a, b in zip(saved_sub, sub_expected.tolist())):
                raise ValueError(f"EMAP subset identity mismatch in JSON {key}.{role}")
            if len(np.unique(sub_expected)) != len(sub_expected) or len(sub_expected) == 0:
                raise ValueError(f"Duplicate/empty EMAP subset {key}.{role}")
            if emap_saved.get("subset_sha256") != sha256_bytes(np.ascontiguousarray(sub_expected, dtype=np.int64).tobytes()):
                raise ValueError(f"EMAP subset hash mismatch {key}.{role}")
            proj_saved = np.asarray(arr(f"emap__{role}__projected_int_erm"), dtype=np.float64)
            orig_saved = np.asarray(arr(f"emap__{role}__original_int_erm_subset"), dtype=np.float64)
            if not np.all(np.isfinite(proj_saved)) or not np.all(np.isfinite(orig_saved)):
                raise ValueError(f"Non-finite EMAP predictions {key}.{role}")
            if proj_saved.shape != (len(sub_expected), n_classes) or orig_saved.shape != (len(sub_expected), n_classes):
                raise ValueError(f"EMAP shape mismatch {key}.{role}")
            full_int = logits_by_role[role]["int_erm"]
            if not np.array_equal(orig_saved.astype(np.float32), full_int[sub_expected].astype(np.float32)):
                raise ValueError(f"EMAP original subset identity mismatch {key}.{role}")
            # Independent projection from saved weights and raw features using source_train-only norm.
            a_sub_raw = np.asarray(a_full_raw[idx][sub_expected], dtype=np.float64)
            b_sub_raw = np.asarray(b_full_raw[idx][sub_expected], dtype=np.float64)
            a_sub_norm = ((a_sub_raw - ma) / sa).astype(np.float32)
            b_sub_norm = ((b_sub_raw - mb) / sb).astype(np.float32)
            proj_replay = _emap_project_independent(model_states["int_erm"], a_sub_norm, b_sub_norm, n_classes, emap_fn)
            pdiff = float(np.max(np.abs(proj_replay.astype(np.float64) - proj_saved)))
            prov_diffs.append(pdiff)
            if pdiff > PROVENANCE_TOL:
                raise ValueError(f"EMAP projection replay mismatch {key}.{role}: {pdiff}")
            mp = _metrics(proj_saved, y_r[sub_expected], g_r[sub_expected], n_classes)
            mo = _metrics(orig_saved, y_r[sub_expected], g_r[sub_expected], n_classes)
            for mk in METRIC_KEYS:
                _close(mp[mk], emap_saved["projected_metrics"][mk], f"{key}.emap.{role}.proj.{mk}", CORE_TOL, core_diffs)
                _close(mo[mk], emap_saved["original_metrics"][mk], f"{key}.emap.{role}.orig.{mk}", CORE_TOL, core_diffs)
            gap = mp["nll_unclipped_group_macro"] - mo["nll_unclipped_group_macro"]
            _close(gap, emap_saved["gap_group_macro_nll"], f"{key}.emap.{role}.gap", CORE_TOL, core_diffs)
            T_int = temps_calc["int_erm"]["temperature"]
            mpc = _metrics(proj_saved / T_int, y_r[sub_expected], g_r[sub_expected], n_classes)
            moc = _metrics(orig_saved / T_int, y_r[sub_expected], g_r[sub_expected], n_classes)
            for mk in METRIC_KEYS:
                _close(mpc[mk], emap_saved["projected_metrics_calibrated"][mk], f"{key}.emap.{role}.proj_cal.{mk}", CORE_TOL, core_diffs)
                _close(moc[mk], emap_saved["original_metrics_calibrated"][mk], f"{key}.emap.{role}.orig_cal.{mk}", CORE_TOL, core_diffs)
            gap_cal = mpc["nll_unclipped_group_macro"] - moc["nll_unclipped_group_macro"]
            _close(gap_cal, emap_saved["gap_calibrated_group_macro_nll"], f"{key}.emap.{role}.gap_cal", CORE_TOL, core_diffs)
        # Independent forward provenance across every role/model (including CC/GC roles).
        for role in pred_roles:
            if role.endswith("_cc") or role.endswith("_gc"):
                base_role = role[:-3]
                donor_role = np.asarray(arr(f"donor__{base_role}__{role[-2:]}"), dtype=np.int64)
                idx = np.where(split_role == base_role)[0].astype(np.int64)
                a_raw = a_full_raw[idx]
                b_raw = b_full_raw[donor_role[idx]]
            else:
                idx = np.where(split_role == role)[0].astype(np.int64)
                a_raw = a_full_raw[idx]
                b_raw = b_full_raw[idx]
            a_norm = ((np.asarray(a_raw, dtype=np.float64) - ma) / sa).astype(np.float32)
            b_norm = ((np.asarray(b_raw, dtype=np.float64) - mb) / sb).astype(np.float32)
            at = torch.from_numpy(np.ascontiguousarray(a_norm))
            bt = torch.from_numpy(np.ascontiguousarray(b_norm))
            for model in APPROVED_MODELS:
                out = independent_forward(model_states[model], model, at, bt).detach().cpu().numpy().astype(np.float32)
                stored = logits_by_role[role][model].astype(np.float32)
                if out.shape != stored.shape or not np.all(np.isfinite(out)):
                    raise ValueError(f"Forward provenance shape/finite mismatch {key}.{role}.{model}")
                d = float(np.max(np.abs(out.astype(np.float64) - stored.astype(np.float64))))
                prov_diffs.append(d)
                if d > PROVENANCE_TOL:
                    raise ValueError(f"Forward provenance mismatch {key}.{role}.{model}: {d}")
        # Structural gate replay.
        gates = res.get("structural_gates", {})
        for gname in (
            "finite_outputs", "decomposition_identity", "capacity_tolerance",
            "residual_selected_base_frozen", "approved_families_only",
            "source_only_selection", "calibration_bounds", "donor_verified",
            "donor_effective", "emap_finite",
        ):
            if gname not in gates:
                raise ValueError(f"Missing structural gate {gname} in {key}")
            if gname != "donor_effective" and not bool(gates[gname]):
                raise ValueError(f"Stored structural gate false {gname} in {key}")
            if gname == "donor_effective":
                # False is allowed only when every intervention is an ineffective all-singleton control.
                expected_effective = all(bool(m.get("effective", False)) for m in res.get("interventions", {}).values())
                if bool(gates[gname]) != expected_effective:
                    raise ValueError(f"donor_effective gate mismatch {key}")
            gate_checks += 1
        if res.get("implementation_errors"):
            raise ValueError(f"Non-empty implementation_errors in {key}")
    if not core_diffs or not prov_diffs:
        raise ValueError("Replay produced no value checks")
    max_core = float(max(core_diffs))
    max_prov = float(max(prov_diffs))
    if max_core > CORE_TOL or max_prov > PROVENANCE_TOL:
        raise ValueError(f"Replay tolerance exceeded core={max_core} prov={max_prov}")
    receipt = {
        "schema_version": "paper_a_a1p_replay_receipt_v1",
        "status": "VERIFIED",
        "n_records": int(len(records)),
        "n_value_checks_core": int(len(core_diffs)),
        "max_abs_diff_core": max_core,
        "tolerance_core": CORE_TOL,
        "n_value_checks_provenance": int(len(prov_diffs)),
        "max_abs_diff_provenance": max_prov,
        "tolerance_provenance": PROVENANCE_TOL,
        "n_gate_checks": int(gate_checks),
        "all_gates_passed": True,
        "contract_sha256": contract_sha,
        "official_emap_sha256": OFFICIAL_EMAP_SHA256,
        "results_private_sha256": ctx.get("results_sha256"),
        "predictions_private_sha256": ctx.get("npz_file_sha256"),
        "source_files_sha256": results.get("source_files_sha256", {}),
    }
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-root", type=Path, default=PRIVATE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=None)
    parser.add_argument("--expected-contract-sha256", type=str, default=None)
    args = parser.parse_args()
    ctx = load_replay_context(args.private_root)
    receipt = verify_and_replay(
        ctx["results"], ctx["npz"], ctx,
        expected_contract_sha256=args.expected_contract_sha256,
    )
    out = args.private_root / "replay_receipt_private_v1.json"
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    if args.public_receipt is not None:
        public = {
            "schema_version": receipt["schema_version"],
            "status": receipt["status"],
            "n_records": receipt["n_records"],
            "n_value_checks_core": receipt["n_value_checks_core"],
            "max_abs_diff_core": receipt["max_abs_diff_core"],
            "tolerance_core": receipt["tolerance_core"],
            "n_value_checks_provenance": receipt["n_value_checks_provenance"],
            "max_abs_diff_provenance": receipt["max_abs_diff_provenance"],
            "tolerance_provenance": receipt["tolerance_provenance"],
            "n_gate_checks": receipt["n_gate_checks"],
            "all_gates_passed": receipt["all_gates_passed"],
            "contract_sha256": receipt["contract_sha256"],
            "official_emap_sha256": receipt["official_emap_sha256"],
            "results_private_sha256": receipt["results_private_sha256"],
            "predictions_private_sha256": receipt["predictions_private_sha256"],
            "source_files_sha256": receipt["source_files_sha256"],
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
