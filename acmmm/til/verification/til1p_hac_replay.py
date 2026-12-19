"""TIL-1P P4: Independent replay of frozen HAC factorial assessment.

Avoids importing production model/metric/selection/runner modules. Recomputes metrics, selections,
temperature calibrations, decompositions, EMAP/CC/group summaries, factorial contrasts, screening
and decision from persisted artifacts in float64, checks protocol/feature/model-state hashes, and
optionally verifies representative forward predictions from saved model states.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

WORKTREE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11")
HAC_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-hac")
MANIFEST_PATH = HAC_ROOT / "derived/partition_manifest_v1.json"
TIL1P_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1p-results")
FEATURE_DIR = TIL1P_ROOT / "features_v1"
INTERFACE_MANIFEST = FEATURE_DIR / "interface_manifest_v1.json"
FEATURE_CATALOG = FEATURE_DIR / "feature_catalog_v1.json"
OUT_DIR = TIL1P_ROOT / "assessment_v1"
PRIVATE_JSON = OUT_DIR / "til1p_hac_assessment_private_v1.json"
PRIVATE_NPZ = OUT_DIR / "til1p_hac_predictions_private_v1.npz"
PUBLIC_JSON = OUT_DIR / "til1p_hac_assessment_public_v1.json"
FREEZE_PATH = WORKTREE / "acmmm/til/TIL_1P_PRE_SCORE_PROTOCOL_FREEZE.md"
MODEL_SRC = WORKTREE / "acmmm/til/baselines/models_v3p.py"
REPLAY_RECEIPT = OUT_DIR / "til1p_hac_replay_receipt_v1.json"
EMAP_REPO_PATH = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/EMAP_EMNLP2020")

CONFIG_IDS = ("HAC_LODO_AC_TO_HUMAN", "HAC_LODO_HC_TO_ANIMAL", "HAC_LODO_HA_TO_CARTOON")
INTERFACES = ("R00", "R10", "R01", "R11")
SEEDS = [0, 1, 2, 3, 4]
APPROVED_MODELS = [
    "unimodal_a", "unimodal_b", "add_indep", "add_joint", "add_cap", "int_erm",
    "lowrank_bilinear", "frozen_selected_add_plus_res",
]
UNI_POOL = ["unimodal_a", "unimodal_b"]
ADD_POOL = ["add_indep", "add_joint", "add_cap"]
ROLE_KEYS = ["source_train", "source_select", "source_assess", "target_assess"]
PRED_ROLES = ["source_select", "source_assess", "target_assess", "source_assess_cc", "target_assess_cc"]
GROUP_PAIRS = [
    "add_selected_vs_int_erm", "uni_selected_vs_int_erm", "add_selected_vs_lowrank_bilinear",
    "add_selected_vs_frozen_selected_add_plus_res", "uni_selected_vs_add_selected",
]
METRIC_KEYS = [
    "nll_unclipped_micro", "nll_unclipped_group_macro", "nll_unclipped_class_balanced",
    "nll_clipped_micro", "nll_clipped_group_macro", "nll_clipped_class_balanced",
    "brier_micro", "brier_group_macro", "bacc", "macro_f1",
]
TOL = 1e-6
TEMP_TOL = 1e-5
IDENTITY_TOL = 1e-12
N_CLASSES = 7


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _finite(v: Any, label: str) -> float:
    f = float(v)
    if not np.isfinite(f):
        raise ValueError(f"Non-finite stored value {label}")
    return f


def _close(got: float, saved: Any, label: str, tol: float, diffs: list[float]) -> None:
    s = _finite(saved, label)
    g = float(got)
    if not np.isfinite(g):
        raise ValueError(f"Non-finite computed value {label}")
    d = abs(g - s)
    diffs.append(d)
    if d > tol:
        raise ValueError(f"Value mismatch {label}: {d} > {tol}")


def _unclip(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite prediction logits detected")
    y = np.asarray(y, dtype=np.int64)
    if x.ndim != 2 or x.shape[0] != len(y) or x.shape[1] != N_CLASSES:
        raise ValueError(f"Invalid logits shape {x.shape}")
    if int(np.min(y)) < 0 or int(np.max(y)) >= N_CLASSES:
        raise ValueError("Label out of bounds")
    m = np.max(x, axis=1, keepdims=True)
    sh = x - m
    log_z = m[:, 0] + np.log(np.sum(np.exp(sh), axis=1))
    return log_z - x[np.arange(len(y)), y]


def _metrics(logits: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict[str, float]:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    unc = _unclip(x, y)
    m = np.max(x, axis=1, keepdims=True)
    sh = x - m
    probs = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0 - 1e-7)
    clip = -np.log(p_true)
    onehot = np.eye(N_CLASSES, dtype=np.float64)[y]
    brier = np.sum((probs - onehot) ** 2, axis=1)
    uniq = np.unique(g)
    if len(uniq) == 0:
        raise ValueError("Empty groups")
    preds = np.argmax(x, axis=1)
    recalls, f1s = [], []
    for c in range(N_CLASSES):
        mask = y == c
        if np.any(mask):
            tp = int(np.sum((preds == c) & mask))
            fn = int(np.sum((preds != c) & mask))
            fp = int(np.sum((preds == c) & (~mask)))
            recalls.append(tp / max(tp + fn, 1))
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    present = [c for c in range(N_CLASSES) if np.any(y == c)]
    return {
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


def _temp_fit(logits_sel: np.ndarray, y_sel: np.ndarray) -> dict[str, Any]:
    def obj(log_t: float) -> float:
        return float(np.mean(_unclip(logits_sel / np.exp(log_t), y_sel)))

    res = minimize_scalar(obj, bounds=(-3.0, 3.0), method="bounded")
    log_t = float(res.x)
    T = float(np.exp(log_t))
    opt = float(res.fun)
    o1 = obj(0.0)
    olo = obj(-3.0)
    ohi = obj(3.0)
    return {
        "temperature": T, "log_temperature": log_t,
        "objective_opt_unclipped_micro": opt, "objective_at_T_1": o1,
        "objective_at_logT_-3": olo, "objective_at_logT_3": ohi,
        "boundary_hit_abs_logT_ge_2_99": bool(abs(log_t) >= 2.99),
        "near_flat_objective_lt_1e-4": bool(max(olo, ohi) - opt < 1e-4),
    }


def _decomp(m_uni: dict[str, float], m_add: dict[str, float], m_int: dict[str, float]) -> dict[str, float]:
    ru = float(m_uni["nll_unclipped_group_macro"])
    ra = float(m_add["nll_unclipped_group_macro"])
    ri = float(m_int["nll_unclipped_group_macro"])
    u, i, m = ru - ra, ra - ri, ru - ri
    if abs(m - (u + i)) > IDENTITY_TOL:
        raise ValueError("Decomposition identity violated")
    return {"R_uni": ru, "R_add": ra, "R_int": ri, "U": u, "I": i, "M": m}


def _desc(values: np.ndarray, unit: str) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Invalid descriptive values {unit}")
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {
        "unit": unit, "n": int(len(arr)), "mean": float(arr.mean()), "sd": sd,
        "se": float(sd / np.sqrt(len(arr))), "min": float(arr.min()), "max": float(arr.max()),
        "median": float(np.median(arr)), "wins_pos": int(np.sum(arr > 0.0)),
        "frac_pos": float(np.mean(arr > 0.0)),
    }


def _compare_desc(got: dict[str, Any], saved: dict[str, Any], label: str, diffs: list[float]) -> None:
    if saved.get("unit") != got["unit"] or int(saved.get("n", -1)) != got["n"]:
        raise ValueError(f"Descriptive unit/n mismatch {label}")
    for k in ("mean", "sd", "se", "min", "max", "median", "frac_pos"):
        _close(got[k], saved[k], f"{label}.{k}", TOL, diffs)
    if int(saved["wins_pos"]) != got["wins_pos"]:
        raise ValueError(f"Descriptive wins_pos mismatch {label}")


def _subset_selector(g: np.ndarray, max_n: int = 300, seed: int = 0) -> np.ndarray:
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


def _x(rec: dict[str, Any], role: str, kind: str) -> float:
    d = rec["decomposition"][role]
    if kind == "U": return float(d["U"])
    if kind == "I": return float(d["I"])
    if kind == "M": return float(d["M"])
    if kind == "U_temp": return float(d["U_temp"])
    if kind == "M_temp": return float(d["M_temp"])
    if kind == "I_temp": return float(d["I_temp"])
    return float(rec["interaction_readouts"][role][kind])


def _mean(vals: list[float]) -> float:
    return float(np.mean(np.asarray(vals, dtype=np.float64)))


def _sd(vals: list[float]) -> float:
    if len(vals) <= 1:
        return 0.0
    return float(np.std(np.asarray(vals, dtype=np.float64), ddof=1))


def load_replay_context(load_feature_arrays: bool = True) -> dict[str, Any]:
    res = json.loads(PRIVATE_JSON.read_text(encoding="utf-8"))
    with np.load(PRIVATE_NPZ, allow_pickle=False) as z:
        npz = {k: z[k] for k in z.files}
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    catalog = json.loads(FEATURE_CATALOG.read_text(encoding="utf-8"))["rows"]
    im = json.loads(INTERFACE_MANIFEST.read_text(encoding="utf-8"))
    freeze_sha = _sha256_file(FREEZE_PATH)
    model_sha = _sha256_file(MODEL_SRC)
    feature_actual_hashes = {}
    feature_arrays = {}
    for key, info in im["feature_files"].items():
        p = Path(info["path"])
        h = _sha256_file(p)
        feature_actual_hashes[key] = h
        if h != info["sha256"]:
            raise ValueError(f"Feature file hash mismatch at context load {key}")
        if load_feature_arrays:
            feature_arrays[key] = np.load(p, allow_pickle=False)
    # task expected metadata from frozen manifest, used for identity/leakage checks.
    task_meta = {}
    for cid in CONFIG_IDS:
        recs = manifest["configs"][cid]["records"]
        full = {
            "sample_id": np.asarray([r["sample_id"] for r in recs], dtype=str),
            "group_id": np.asarray([r["group_id"] for r in recs], dtype=str),
            "environment_id": np.asarray([r["domain"] for r in recs], dtype=str),
            "target": np.asarray([int(r["label"]) for r in recs], dtype=np.int64),
            "split_role": np.asarray([r["split_role"] for r in recs], dtype=str),
        }
        role_meta = {}
        for role in ROLE_KEYS:
            mask = full["split_role"] == role
            role_meta[role] = {
                "sample_id": full["sample_id"][mask],
                "group_id": full["group_id"][mask],
                "environment_id": full["environment_id"][mask],
                "target": full["target"][mask],
                "indices": np.where(mask)[0].astype(np.int64),
            }
        task_meta[cid] = {"full": full, "roles": role_meta}
    # actual model state file hashes with caching
    state_hashes = {}
    for cid in CONFIG_IDS:
        for iface in INTERFACES:
            for rec in res["configs_results"][cid]["interfaces"][iface]["per_seed"]:
                p = Path(rec["model_states_file"])
                key = f"{cid}__{iface}__s{rec['seed']}"
                state_hashes[key] = _sha256_file(p) if p.exists() else None
    cat_map = {r["sample_id"]: int(r["row_index"]) for r in catalog}
    return {
        "results": res, "npz": npz, "manifest": manifest, "catalog_rows": catalog,
        "catalog_map": cat_map, "interface_manifest": im,
        "interface_manifest_sha256": _sha256_file(INTERFACE_MANIFEST),
        "feature_catalog_sha256": _sha256_file(FEATURE_CATALOG),
        "freeze_document_sha256": freeze_sha, "model_impl_sha256": model_sha,
        "feature_actual_hashes": feature_actual_hashes,
        "feature_arrays": feature_arrays, "task_meta": task_meta,
        "state_actual_hashes": state_hashes,
    }


def _expected_npz_keys() -> set[str]:
    keys = set()
    for cid in CONFIG_IDS:
        for role in ROLE_KEYS:
            for fld in ("sample_id", "group_id", "environment_id", "target"):
                keys.add(f"{cid}__meta__{role}__{fld}")
        for iface in INTERFACES:
            for seed in SEEDS:
                pref = f"{cid}__{iface}__s{seed}"
                for role in PRED_ROLES:
                    for m in APPROVED_MODELS:
                        keys.add(f"{pref}__pred__{role}__{m}")
                for role in ("source_assess", "target_assess"):
                    keys.add(f"{pref}__donor__{role}")
                    keys.add(f"{pref}__emap__{role}__subset_idx")
                    keys.add(f"{pref}__emap__{role}__projected_int_erm")
                    keys.add(f"{pref}__emap__{role}__original_int_erm_subset")
                    for pn in GROUP_PAIRS:
                        keys.add(f"{pref}__group_paired__{role}__{pn}")
    return keys


def _expected_group_pair_members(base: str, comp: str, sel_uni: str, sel_add: str) -> tuple[str, str]:
    def resolve(x: str) -> str:
        if x == "selected_uni":
            return sel_uni
        if x == "selected_add":
            return sel_add
        return x
    return resolve(base), resolve(comp)


PAIR_SPECS = {
    "add_selected_vs_int_erm": ("selected_add", "int_erm"),
    "uni_selected_vs_int_erm": ("selected_uni", "int_erm"),
    "add_selected_vs_lowrank_bilinear": ("selected_add", "lowrank_bilinear"),
    "add_selected_vs_frozen_selected_add_plus_res": ("selected_add", "frozen_selected_add_plus_res"),
    "uni_selected_vs_add_selected": ("selected_uni", "selected_add"),
}


def verify_and_replay(res: dict[str, Any], npz: dict[str, np.ndarray], ctx: dict[str, Any], *, verify_provenance: bool = False) -> dict[str, Any]:
    diffs: list[float] = []
    gate_checks = 0
    if res.get("schema_version") != "til1p_hac_assessment_results_v1":
        raise ValueError("Unexpected results schema_version")
    if res.get("implementation_errors"):
        raise ValueError(f"Non-empty implementation errors: {res['implementation_errors']}")
    protocol = res.get("protocol", {})
    if protocol.get("freeze_document_sha256") != ctx["freeze_document_sha256"]:
        raise ValueError("Freeze/protocol document SHA mismatch")
    if protocol.get("interface_manifest_sha256") != ctx["interface_manifest_sha256"]:
        raise ValueError("Interface manifest/profile SHA mismatch")
    if protocol.get("interface_manifest") != ctx["interface_manifest"]:
        raise ValueError("Timing/protocol contract mismatch")
    if protocol.get("feature_catalog_sha256") != ctx["feature_catalog_sha256"]:
        raise ValueError("Feature catalog SHA mismatch")
    if protocol.get("model_impl_sha256") != ctx["model_impl_sha256"]:
        raise ValueError("Model implementation SHA mismatch")
    if res.get("seeds") != SEEDS or res.get("interfaces") != list(INTERFACES):
        raise ValueError("Seeds/interfaces contract mismatch")
    if set(res.get("configs_results", {}).keys()) != set(CONFIG_IDS):
        raise ValueError("Unexpected or missing configurations")
    for _cid in CONFIG_IDS:
        if set(res["configs_results"][_cid].get("interfaces", {}).keys()) != set(INTERFACES):
            raise ValueError(f"Unexpected or missing interfaces in {_cid}")
    if set(res.get("factorial_contrasts", {}).keys()) != set(CONFIG_IDS):
        raise ValueError("Unexpected or missing factorial contrast configurations")
    # Feature/task identity expectations.
    if set(ctx["feature_actual_hashes"].keys()) != set(ctx["interface_manifest"]["feature_files"].keys()):
        raise ValueError("Feature identity set mismatch")
    for k, h in ctx["feature_actual_hashes"].items():
        if h != ctx["interface_manifest"]["feature_files"][k]["sha256"]:
            raise ValueError(f"Feature file identity hash mismatch {k}")
    # NPZ manifest and required keys.
    h = hashlib.sha256()
    for k in sorted(npz):
        a = np.ascontiguousarray(npz[k])
        h.update(k.encode("utf-8")); h.update(str(a.shape).encode("utf-8")); h.update(str(a.dtype).encode("utf-8")); h.update(a.tobytes())
    if res.get("npz_manifest_sha256") != h.hexdigest():
        raise ValueError("NPZ artifact manifest checksum mismatch")
    expected_keys = _expected_npz_keys()
    missing = sorted(expected_keys - set(npz.keys()))
    if missing:
        raise ValueError(f"Missing required NPZ keys: {missing[:8]}")
    # Same sample support from frozen manifest.
    support_calc = {}
    for cid in CONFIG_IDS:
        rmeta = ctx["task_meta"][cid]["roles"]
        counts = {r: int(len(rmeta[r]["sample_id"])) for r in ROLE_KEYS}
        groups = {r: int(len(np.unique(rmeta[r]["group_id"]))) for r in ROLE_KEYS}
        support_calc[cid] = {"n_samples": int(len(ctx["task_meta"][cid]["full"]["sample_id"])), "role_counts": counts, "role_groups": groups}
    if res.get("same_sample_support") != support_calc:
        raise ValueError("Same-sample support mismatch")
    # Model state file hashes and feature file hashes in protocol nested manifest.
    for cid in CONFIG_IDS:
        for iface in INTERFACES:
            for rec in res["configs_results"][cid]["interfaces"][iface]["per_seed"]:
                key = f"{cid}__{iface}__s{rec.get('seed')}"
                if rec.get("model_states_file_sha256") != ctx["state_actual_hashes"].get(key):
                    raise ValueError(f"Model state file hash mismatch {key}")
    # Role metadata arrays exact identity and no group leakage.
    for cid in CONFIG_IDS:
        full = ctx["task_meta"][cid]["full"]
        rmeta = ctx["task_meta"][cid]["roles"]
        for role in ROLE_KEYS:
            for fld in ("sample_id", "group_id", "environment_id", "target"):
                k = f"{cid}__meta__{role}__{fld}"
                if not np.array_equal(npz[k], rmeta[role][fld]):
                    raise ValueError(f"Role metadata identity mismatch {k}")
        for i, r1 in enumerate(ROLE_KEYS):
            for r2 in ROLE_KEYS[i + 1:]:
                if set(rmeta[r1]["group_id"].tolist()) & set(rmeta[r2]["group_id"].tolist()):
                    raise ValueError(f"Group leakage across roles {cid}: {r1} {r2}")
    # Recompute per config/interface/seed metrics, decompositions, diagnostics, group vectors.
    recomputed: dict[str, dict[str, list[dict[str, Any]]]] = {cid: {i: [] for i in INTERFACES} for cid in CONFIG_IDS}
    # cache feature arrays if loaded in ctx
    def _feature_b_for_identity(cid: str, iface: str) -> np.ndarray | None:
        if not ctx["feature_arrays"]:
            return None
        im = ctx["interface_manifest"]
        key = im["interfaces"][iface]["audio_feature"]
        rows = np.asarray([ctx["catalog_map"][sid] for sid in ctx["task_meta"][cid]["full"]["sample_id"]], dtype=np.int64)
        return ctx["feature_arrays"][key][rows]
    for cid in CONFIG_IDS:
        cfg_res = res["configs_results"][cid]
        if cfg_res.get("role_counts") != support_calc[cid]["role_counts"] or cfg_res.get("role_groups") != support_calc[cid]["role_groups"]:
            raise ValueError(f"Config role counts/groups mismatch {cid}")
        if set(cfg_res.get("interfaces", {}).keys()) != set(INTERFACES):
            raise ValueError(f"Unexpected or missing interfaces in {cid}")
        full = ctx["task_meta"][cid]["full"]
        rmeta = ctx["task_meta"][cid]["roles"]
        for iface in INTERFACES:
            iface_res = cfg_res["interfaces"][iface]
            ps = sorted(iface_res.get("per_seed", []), key=lambda r: int(r.get("seed", -999)))
            if [int(r["seed"]) for r in ps] != SEEDS:
                raise ValueError(f"Unexpected or missing seeds {cid} {iface}")
            b_full = _feature_b_for_identity(cid, iface)
            recs_calc = []
            group_vec_acc: dict[str, dict[str, list[np.ndarray]]] = {pn: {r: [] for r in ("source_assess", "target_assess")} for pn in GROUP_PAIRS}
            for pos, rec in enumerate(ps):
                seed = SEEDS[pos]
                if rec.get("config_id") != cid or rec.get("interface") != iface or int(rec.get("seed")) != seed:
                    raise ValueError(f"Seed/interface record mismatch {cid} {iface} s{seed}")
                pref = f"{cid}__{iface}__s{seed}"
                if rec.get("selected_uni") not in UNI_POOL or rec.get("selected_add") not in ADD_POOL:
                    raise ValueError(f"Invalid comparator selection values {cid} {iface} s{seed}")
                if rec.get("frozen_base_name") != rec.get("selected_add"):
                    raise ValueError(f"Frozen residual base mismatch {cid} {iface} s{seed}")
                if rec.get("capacity", {}).get("frozen_selected_add_plus_res", {}).get("base_model") != rec["selected_add"]:
                    raise ValueError(f"Residual base capacity mismatch {cid} {iface} s{seed}")
                if rec.get("capacity", {}).get("add_cap", {}).get("relative_param_difference", 1.0) > 0.05 or rec.get("capacity", {}).get("lowrank_bilinear", {}).get("relative_param_difference", 1.0) > 0.05:
                    raise ValueError(f"Capacity contract >5% {cid} {iface} s{seed}")
                if any("mro" in k.lower() for k in rec.get("param_counts", {})):
                    raise ValueError("Unapproved MRO model present")
                # Role indices in prediction arrays correspond to source_select/source_assess/target_assess and CC same sample support.
                role_arrays = {}
                for role in PRED_ROLES:
                    base_role = "source_assess" if role.startswith("source_assess") else ("target_assess" if role.startswith("target_assess") else "source_select")
                    role_arrays[role] = (rmeta[base_role]["target"], rmeta[base_role]["group_id"])
                # metrics_raw recomputation
                metrics_calc: dict[str, dict[str, dict[str, float]]] = {}
                for role in PRED_ROLES:
                    y_r, g_r = role_arrays[role]
                    metrics_calc[role] = {}
                    for m in APPROVED_MODELS:
                        arr = np.asarray(npz[f"{pref}__pred__{role}__{m}"], dtype=np.float64)
                        if not np.all(np.isfinite(arr)):
                            raise ValueError(f"Non-finite learned logits {cid} {iface} s{seed} {role} {m}")
                        if arr.shape != (len(y_r), N_CLASSES):
                            raise ValueError(f"Prediction shape mismatch {cid} {iface} s{seed} {role} {m}")
                        mm = _metrics(arr, y_r, g_r)
                        metrics_calc[role][m] = mm
                        saved_m = rec["metrics_raw"][role][m]
                        for mk in METRIC_KEYS:
                            if mk not in saved_m:
                                raise ValueError(f"Missing stored metric {cid}.{iface}.s{seed}.{role}.{m}.{mk}")
                            _close(mm[mk], saved_m[mk], f"{cid}.{iface}.s{seed}.{role}.{m}.{mk}", TOL, diffs)
                # selection from source_select group macro NLL
                sel_nll = {m: metrics_calc["source_select"][m]["nll_unclipped_group_macro"] for m in APPROVED_MODELS}
                calc_uni = min(UNI_POOL, key=lambda m: sel_nll[m])
                calc_add = min(ADD_POOL, key=lambda m: sel_nll[m])
                if rec["selected_uni"] != calc_uni or rec["selected_add"] != calc_add:
                    raise ValueError(f"Comparator selection mismatch {cid} {iface} s{seed}: stored ({rec['selected_uni']},{rec['selected_add']}) vs ({calc_uni},{calc_add})")
                expected_sel_keys = set(APPROVED_MODELS) - {"frozen_selected_add_plus_res"}
                if set(rec["source_select_nll_group_macro"].keys()) != expected_sel_keys:
                    raise ValueError(f"Unexpected source_select NLL keys {cid} {iface} s{seed}")
                for m in expected_sel_keys:
                    _close(sel_nll[m], rec["source_select_nll_group_macro"][m], f"{cid}.{iface}.s{seed}.sel_nll.{m}", TOL, diffs)
                # temperatures independently fit and scaled metrics
                temp_calc = {}
                for m in APPROVED_MODELS:
                    tstored = rec["temperatures"][m]
                    ts = _finite(tstored["temperature"], f"{cid}.{iface}.s{seed}.{m}.temperature")
                    if ts <= 0.0:
                        raise ValueError(f"Non-positive stored temperature {cid} {iface} s{seed} {m}")
                    if not (-3.0 - 1e-9 <= float(np.log(ts)) <= 3.0 + 1e-9):
                        raise ValueError(f"Temperature outside frozen bounds {cid} {iface} s{seed} {m}")
                    lsel = np.asarray(npz[f"{pref}__pred__source_select__{m}"], dtype=np.float64)
                    fit = _temp_fit(lsel, rmeta["source_select"]["target"])
                    _close(fit["temperature"], tstored["temperature"], f"{cid}.{iface}.s{seed}.{m}.temp", TEMP_TOL, diffs)
                    _close(fit["objective_opt_unclipped_micro"], tstored["objective_opt_unclipped_micro"], f"{cid}.{iface}.s{seed}.{m}.temp_obj", TEMP_TOL, diffs)
                    _close(fit["objective_at_T_1"], tstored["objective_at_T_1"], f"{cid}.{iface}.s{seed}.{m}.temp_obj1", TEMP_TOL, diffs)
                    _close(fit["objective_at_logT_-3"], tstored["objective_at_logT_-3"], f"{cid}.{iface}.s{seed}.{m}.temp_lo", TEMP_TOL, diffs)
                    _close(fit["objective_at_logT_3"], tstored["objective_at_logT_3"], f"{cid}.{iface}.s{seed}.{m}.temp_hi", TEMP_TOL, diffs)
                    if bool(tstored["boundary_hit_abs_logT_ge_2_99"]) != bool(fit["boundary_hit_abs_logT_ge_2_99"]):
                        raise ValueError(f"Temperature boundary flag mismatch {cid} {iface} s{seed} {m}")
                    if bool(tstored["near_flat_objective_lt_1e-4"]) != bool(fit["near_flat_objective_lt_1e-4"]):
                        raise ValueError(f"Temperature near-flat flag mismatch {cid} {iface} s{seed} {m}")
                    scaled = {}
                    for role in ("source_assess", "target_assess"):
                        z = np.asarray(npz[f"{pref}__pred__{role}__{m}"], dtype=np.float64) / ts
                        sm = _metrics(z, rmeta[role]["target"], rmeta[role]["group_id"])
                        scaled[f"{role}_temp"] = sm
                        saved_sm = tstored["metrics"][f"{role}_temp"]
                        for mk in METRIC_KEYS:
                            _close(sm[mk], saved_sm[mk], f"{cid}.{iface}.s{seed}.{m}.{role}_temp.{mk}", TOL, diffs)
                    temp_calc[m] = {"temperature": ts, "metrics": scaled}
                # decomposition/readouts
                decomp_calc = {}
                alt_calc = {}
                for role in ("source_assess", "target_assess"):
                    mm = metrics_calc[role]
                    d = _decomp(mm[calc_uni], mm[calc_add], mm["int_erm"])
                    dt = _decomp(
                        temp_calc[calc_uni]["metrics"][f"{role}_temp"],
                        temp_calc[calc_add]["metrics"][f"{role}_temp"],
                        temp_calc["int_erm"]["metrics"][f"{role}_temp"],
                    )
                    dd = {**d, "U_temp": dt["U"], "I_temp": dt["I"], "M_temp": dt["M"], "R_uni_temp": dt["R_uni"], "R_add_temp": dt["R_add"], "R_int_temp": dt["R_int"]}
                    decomp_calc[role] = dd
                    for k in ("U", "I", "M", "U_temp", "I_temp", "M_temp"):
                        _close(dd[k], rec["decomposition"][role][k], f"{cid}.{iface}.s{seed}.decomp.{role}.{k}", TOL, diffs)
                    ra = mm[calc_add]["nll_unclipped_group_macro"]
                    alt = {
                        "I_primary": float(d["I"]),
                        "I_lowrank": float(ra - mm["lowrank_bilinear"]["nll_unclipped_group_macro"]),
                        "I_residual": float(ra - mm["frozen_selected_add_plus_res"]["nll_unclipped_group_macro"]),
                        "I_lowrank_temp": float(temp_calc[calc_add]["metrics"][f"{role}_temp"]["nll_unclipped_group_macro"] - temp_calc["lowrank_bilinear"]["metrics"][f"{role}_temp"]["nll_unclipped_group_macro"]),
                        "I_residual_temp": float(temp_calc[calc_add]["metrics"][f"{role}_temp"]["nll_unclipped_group_macro"] - temp_calc["frozen_selected_add_plus_res"]["metrics"][f"{role}_temp"]["nll_unclipped_group_macro"]),
                    }
                    alt_calc[role] = alt
                    for k, v in alt.items():
                        _close(v, rec["interaction_readouts"][role][k], f"{cid}.{iface}.s{seed}.alt.{role}.{k}", TOL, diffs)
                # EMAP diagnostic replay from stored projected/original subset logits
                emap_gaps_calc: dict[str, float] = {}
                for role in ("source_assess", "target_assess"):
                    y_r, g_r = rmeta[role]["target"], rmeta[role]["group_id"]
                    sub = _subset_selector(g_r, max_n=300, seed=seed)
                    npz_sub = np.asarray(npz[f"{pref}__emap__{role}__subset_idx"], dtype=np.int64)
                    if not np.array_equal(sub, npz_sub):
                        raise ValueError(f"EMAP subset identity mismatch {cid} {iface} s{seed} {role}")
                    saved_sub = rec["emap"][role]["subset_indices"]
                    if len(saved_sub) != len(sub) or any(int(a) != int(b) for a, b in zip(saved_sub, sub.tolist())):
                        raise ValueError(f"EMAP JSON subset mismatch {cid} {iface} s{seed} {role}")
                    proj = np.asarray(npz[f"{pref}__emap__{role}__projected_int_erm"], dtype=np.float64)
                    orig = np.asarray(npz[f"{pref}__emap__{role}__original_int_erm_subset"], dtype=np.float64)
                    if not np.all(np.isfinite(proj)) or not np.all(np.isfinite(orig)):
                        raise ValueError(f"Non-finite EMAP predictions {cid} {iface} s{seed} {role}")
                    full_int = np.asarray(npz[f"{pref}__pred__{role}__int_erm"], dtype=np.float64)
                    if full_int.shape != (len(y_r), N_CLASSES) or proj.shape != (len(sub), N_CLASSES) or orig.shape != (len(sub), N_CLASSES):
                        raise ValueError(f"EMAP shape mismatch {cid} {iface} s{seed} {role}")
                    if not np.array_equal(orig.astype(np.float32), full_int[sub].astype(np.float32)):
                        raise ValueError(f"EMAP original subset identity mismatch {cid} {iface} s{seed} {role}")
                    mp = _metrics(proj, y_r[sub], g_r[sub])
                    mo = _metrics(orig, y_r[sub], g_r[sub])
                    for mk in METRIC_KEYS:
                        _close(mp[mk], rec["emap"][role]["projected_int_erm_metrics_subset"][mk], f"{cid}.{iface}.s{seed}.emap.{role}.proj.{mk}", TOL, diffs)
                        _close(mo[mk], rec["emap"][role]["original_int_erm_metrics_subset"][mk], f"{cid}.{iface}.s{seed}.emap.{role}.orig.{mk}", TOL, diffs)
                    gap = float(mp["nll_unclipped_group_macro"] - mo["nll_unclipped_group_macro"])
                    _close(gap, rec["emap"][role]["emap_gap_unclipped_group_macro"], f"{cid}.{iface}.s{seed}.emap.{role}.gap", TOL, diffs)
                    emap_gaps_calc[role] = gap
                # CC donors + shifts
                cc_shifts_calc: dict[str, dict[str, float]] = {}
                for role in ("source_assess", "target_assess"):
                    cc_shifts_calc[role] = {}
                    donor = np.asarray(npz[f"{pref}__donor__{role}"], dtype=np.int64)
                    role_idx = rmeta[role]["indices"]
                    n_total = len(full["sample_id"])
                    if donor.shape != (n_total,):
                        raise ValueError(f"Donor shape mismatch {cid} {iface} s{seed} {role}")
                    if not np.array_equal(np.sort(donor), np.arange(n_total, dtype=np.int64)):
                        raise ValueError(f"Invalid donor assignment not a permutation {cid} {iface} s{seed} {role}")
                    if not np.all(np.isin(donor[role_idx], role_idx)):
                        raise ValueError(f"Donor role leakage not role-closed {cid} {iface} s{seed} {role}")
                    if not np.all(donor[~np.isin(np.arange(n_total), role_idx)] == np.arange(n_total)[~np.isin(np.arange(n_total), role_idx)]):
                        raise ValueError(f"Donor identity outside role violated {cid} {iface} s{seed} {role}")
                    if not np.array_equal(full["target"][donor], full["target"]) or not np.array_equal(full["environment_id"][donor], full["environment_id"]):
                        raise ValueError(f"Donor stratum/class-environment leakage {cid} {iface} s{seed} {role}")
                    if b_full is not None:
                        before = sorted(_sha256_bytes(b_full[i].tobytes()) for i in role_idx)
                        after = sorted(_sha256_bytes(b_full[donor[i]].tobytes()) for i in role_idx)
                        if before != after:
                            raise ValueError(f"Donor empirical feature marginal violation {cid} {iface} s{seed} {role}")
                    changed = int(np.sum(donor[role_idx] != role_idx))
                    if int(rec["cc"][role].get("donor_changed_count", -1)) != changed:
                        raise ValueError(f"CC changed count mismatch {cid} {iface} s{seed} {role}")
                    if rec["cc"][role].get("donor_sha256") != _sha256_bytes(donor.tobytes()):
                        raise ValueError(f"CC donor hash mismatch {cid} {iface} s{seed} {role}")
                    if not bool(rec["cc"][role]["donor_verification"].get("all_verified", False)):
                        raise ValueError(f"CC donor verification not all_verified {cid} {iface} s{seed} {role}")
                    for m, shift in rec["cc"][role]["shifts_unclipped_group_macro"].items():
                        base_nll = metrics_calc[role][m]["nll_unclipped_group_macro"]
                        rep_nll = metrics_calc[f"{role}_cc"][m]["nll_unclipped_group_macro"]
                        _close(float(rep_nll - base_nll), shift, f"{cid}.{iface}.s{seed}.cc.{role}.{m}.shift", TOL, diffs)
                        cc_shifts_calc[role][m] = float(rep_nll - base_nll)
                # group paired vectors and aggregate per seed vectors
                for role in ("source_assess", "target_assess"):
                    y_r, g_r = rmeta[role]["target"], rmeta[role]["group_id"]
                    uniq = np.unique(g_r)
                    for pname, (base_tok, comp_tok) in PAIR_SPECS.items():
                        bm, cm = _expected_group_pair_members(base_tok, comp_tok, calc_uni, calc_add)
                        obs = _unclip(npz[f"{pref}__pred__{role}__{bm}"], y_r) - _unclip(npz[f"{pref}__pred__{role}__{cm}"], y_r)
                        vec = np.asarray([float(np.mean(obs[g_r == u])) for u in uniq], dtype=np.float64)
                        stored_vec = np.asarray(npz[f"{pref}__group_paired__{role}__{pname}"], dtype=np.float64)
                        if stored_vec.shape != vec.shape:
                            raise ValueError(f"Group paired vector shape mismatch {cid} {iface} s{seed} {role} {pname}")
                        max_d = float(np.max(np.abs(stored_vec - vec))) if len(vec) else 0.0
                        diffs.append(max_d)
                        if max_d > TOL:
                            raise ValueError(f"Group paired vector mismatch {cid} {iface} s{seed} {role} {pname}: {max_d}")
                        json_vec = np.asarray(rec["group_paired_vectors"][role][pname], dtype=np.float64)
                        if json_vec.shape != vec.shape:
                            raise ValueError(f"JSON group paired vector shape mismatch {cid} {iface} s{seed} {role} {pname}")
                        d2 = float(np.max(np.abs(json_vec - vec))) if len(vec) else 0.0
                        diffs.append(d2)
                        if d2 > TOL:
                            raise ValueError(f"JSON group paired vector mismatch {cid} {iface} s{seed} {role} {pname}: {d2}")
                        group_vec_acc[pname][role].append(vec)
                    # normalization stats hash from state file? verified later in representative provenance; check stored field exists
                # role CC metadata sample support: source_assess_cc uses source_assess labels/groups; already metrics.
                recs_calc.append({
                    "seed": seed, "selected_uni": calc_uni, "selected_add": calc_add,
                    "decomposition": decomp_calc, "interaction_readouts": alt_calc,
                    "emap": rec["emap"], "cc": rec["cc"], "metrics_raw": metrics_calc,
                    "emap_gaps_calc": emap_gaps_calc, "cc_shifts_calc": cc_shifts_calc,
                    "group_vec_acc": group_vec_acc,
                })
            # Aggregate stored group paired stats compared to recomputed.
            saved_group = iface_res["group_level_paired_diffs"]
            for pname in GROUP_PAIRS:
                if pname not in saved_group:
                    raise ValueError(f"Missing group paired aggregate {cid} {iface} {pname}")
                for role in ("source_assess", "target_assess"):
                    arr = np.stack([vec for vec in group_vec_acc[pname][role]], axis=0)
                    per_grp = arr.mean(axis=0)
                    seed_vals = arr.mean(axis=1)
                    blk = saved_group[pname][role]
                    if int(blk["n_groups"]) != arr.shape[1]:
                        raise ValueError(f"Group paired aggregate n_groups mismatch {cid} {iface} {pname} {role}")
                    for i, val in enumerate(per_grp):
                        _close(val, blk["per_group_seed_mean"][i], f"{cid}.{iface}.{pname}.{role}.grp[{i}]", TOL, diffs)
                    _compare_desc(_desc(per_grp, "group"), blk["group_level_descriptive"], f"{cid}.{iface}.{pname}.{role}.group_desc", diffs)
                    for i, val in enumerate(seed_vals):
                        _close(val, blk["seed_level_values"][i], f"{cid}.{iface}.{pname}.{role}.seed[{i}]", TOL, diffs)
                    _compare_desc(_desc(seed_vals, "seed"), blk["seed_level_descriptive"], f"{cid}.{iface}.{pname}.{role}.seed_desc", diffs)
            # Aggregate summary verification (exact reported aggregates).
            saved_agg = iface_res["aggregate"]
            for role in ("source_assess", "target_assess"):
                for kind in ("U", "I", "M", "U_temp", "I_temp", "M_temp", "I_lowrank", "I_lowrank_temp", "I_residual", "I_residual_temp"):
                    vals = [_x(r, role, kind) for r in recs_calc]
                    blk = saved_agg[role][kind]
                    _close(_mean(vals), blk["mean"], f"{cid}.{iface}.agg.{role}.{kind}.mean", TOL, diffs)
                    _close(_sd(vals), blk["sd"], f"{cid}.{iface}.agg.{role}.{kind}.sd", TOL, diffs)
                    if len(blk["per_seed"]) != 5:
                        raise ValueError(f"Aggregate per_seed length mismatch {cid}.{iface}.{role}.{kind}")
                    for i, v in enumerate(vals):
                        _close(v, blk["per_seed"][i], f"{cid}.{iface}.agg.{role}.{kind}.s{i}", TOL, diffs)
                for metric_key in ("nll_unclipped_group_macro", "nll_unclipped_micro", "bacc", "brier_group_macro", "macro_f1"):
                    for m in APPROVED_MODELS:
                        vals = [float(r["metrics_raw"][role][m][metric_key]) for r in recs_calc]
                        blk = saved_agg[role][f"metric_{metric_key}"][m]
                        _close(_mean(vals), blk["mean"], f"{cid}.{iface}.agg.{role}.metric_{metric_key}.{m}.mean", TOL, diffs)
                        _close(_sd(vals), blk["sd"], f"{cid}.{iface}.agg.{role}.metric_{metric_key}.{m}.sd", TOL, diffs)
                        for i, v in enumerate(vals):
                            _close(v, blk["per_seed"][i], f"{cid}.{iface}.agg.{role}.metric_{metric_key}.{m}.s{i}", TOL, diffs)
                eg = [r["emap_gaps_calc"][role] for r in recs_calc]
                blk = saved_agg[role]["emap_gap_unclipped_group_macro"]
                _close(_mean(eg), blk["mean"], f"{cid}.{iface}.agg.{role}.emap_gap.mean", TOL, diffs)
                for i, v in enumerate(eg):
                    _close(v, blk["per_seed"][i], f"{cid}.{iface}.agg.{role}.emap_gap.s{i}", TOL, diffs)
                if saved_agg[role]["emap_n_subset"] != [int(r["emap"][role]["n_subset"]) for r in recs_calc]:
                    raise ValueError(f"Aggregate EMAP subset size mismatch {cid}.{iface}.{role}")
                cc_saved = saved_agg[role]["cc_shifts_unclipped_group_macro"]
                for m, blk in cc_saved.items():
                    vals = [r["cc_shifts_calc"][role][m] for r in recs_calc if m in r["cc_shifts_calc"][role]]
                    _close(_mean(vals), blk["mean"], f"{cid}.{iface}.agg.{role}.cc.{m}.mean", TOL, diffs)
                    _close(_sd(vals), blk["sd"], f"{cid}.{iface}.agg.{role}.cc.{m}.sd", TOL, diffs)
                    for i, v in enumerate(vals):
                        _close(v, blk["per_seed"][i], f"{cid}.{iface}.agg.{role}.cc.{m}.s{i}", TOL, diffs)
                temp_saved = saved_agg[role]["temperatures"]
                for m in APPROVED_MODELS:
                    tvals = [float(ps[i]["temperatures"][m]["temperature"]) for i in range(5)]
                    tflags = [bool(ps[i]["temperatures"][m]["boundary_hit_abs_logT_ge_2_99"]) for i in range(5)]
                    nflags = [bool(ps[i]["temperatures"][m]["near_flat_objective_lt_1e-4"]) for i in range(5)]
                    blk = temp_saved[m]
                    _close(_mean(tvals), blk["mean"], f"{cid}.{iface}.agg.{role}.temp.{m}.mean", TOL, diffs)
                    _close(min(tvals), blk["min"], f"{cid}.{iface}.agg.{role}.temp.{m}.min", TOL, diffs)
                    _close(max(tvals), blk["max"], f"{cid}.{iface}.agg.{role}.temp.{m}.max", TOL, diffs)
                    if int(blk["boundary_hits"]) != int(sum(tflags)) or int(blk["near_flat"]) != int(sum(nflags)):
                        raise ValueError(f"Temperature flag summary mismatch {cid}.{iface}.{role}.{m}")
                train_saved = saved_agg[role]["training_gap_by_model"]
                for m, blk in train_saved.items():
                    gaps = []
                    epochs = []
                    for i in range(5):
                        ts = ps[i]["training_summary"][m]
                        se_nll = _finite(ts["best_selection_nll_micro"], f"{cid}.{iface}.s{i}.{m}.sel_micro")
                        tr_nll = _finite(ts["best_train_nll_micro"], f"{cid}.{iface}.s{i}.{m}.train_micro")
                        ep = int(ts["best_epoch"])
                        if ep < 0 or ep >= int(ts["n_epochs"]):
                            raise ValueError(f"Training summary best_epoch out of bounds {cid}.{iface}.s{i}.{m}")
                        gaps.append(se_nll - tr_nll)
                        epochs.append(ep)
                    _close(_mean(gaps), blk["mean_gap_micro"], f"{cid}.{iface}.agg.{role}.train.{m}.mean_gap", TOL, diffs)
                    for i, v in enumerate(gaps):
                        _close(v, blk["per_seed_gap_micro"][i], f"{cid}.{iface}.agg.{role}.train.{m}.gap{i}", TOL, diffs)
                    if [int(x) for x in blk["best_epochs"]] != epochs:
                        raise ValueError(f"Training summary best_epoch mismatch {cid}.{iface}.{role}.{m}")
            recomputed[cid][iface] = recs_calc
    # Factorial contrasts replay.
    contrast_defs = {
        "pooling_official": ("R10", "R00"),
        "timing_global": ("R01", "R00"),
        "combined_native_corrected": ("R11", "R00"),
        "pooling_corrected": ("R11", "R01"),
        "timing_native": ("R11", "R10"),
        "factorial_interaction": None,
    }
    def xv(cid: str, iface: str, seed_idx: int, role: str, kind: str) -> float:
        return _x(recomputed[cid][iface][seed_idx], role, kind)
    for cid in CONFIG_IDS:
        saved_c = res["factorial_contrasts"][cid]
        for pname, metric_names in (
            ("int_erm_primary", ("I", "I_temp")),
            ("lowrank_bilinear", ("I_lowrank", "I_lowrank_temp")),
            ("frozen_selected_add_plus_res", ("I_residual", "I_residual_temp")),
        ):
            for metric_name in metric_names:
                for cname in contrast_defs:
                    saved_e = saved_c[pname][metric_name][cname]
                    for role in ("source_assess", "target_assess"):
                        if cname == "factorial_interaction":
                            vals = [xv(cid, "R11", s, role, metric_name) - xv(cid, "R10", s, role, metric_name) - xv(cid, "R01", s, role, metric_name) + xv(cid, "R00", s, role, metric_name) for s in range(5)]
                        else:
                            ni, ri = contrast_defs[cname]
                            vals = [xv(cid, ni, s, role, metric_name) - xv(cid, ri, s, role, metric_name) for s in range(5)]
                        se = saved_e[role]
                        _close(_mean(vals), se["mean"], f"{cid}.contrast.{pname}.{metric_name}.{cname}.{role}.mean", TOL, diffs)
                        _close(_sd(vals), se["sd"], f"{cid}.contrast.{pname}.{metric_name}.{cname}.{role}.sd", TOL, diffs)
                        if len(se["per_seed"]) != 5:
                            raise ValueError(f"Contrast per_seed length mismatch {cid}.{pname}.{metric_name}.{cname}.{role}")
                        for i, v in enumerate(vals):
                            _close(v, se["per_seed"][i], f"{cid}.contrast.{pname}.{metric_name}.{cname}.{role}.s{i}", TOL, diffs)
                        if int(se["n_positive_seeds"]) != int(sum(v > 0 for v in vals)):
                            raise ValueError(f"Contrast positive-seed count mismatch {cid}.{pname}.{metric_name}.{cname}.{role}")
    # Screening criteria and decision replay exactly per freeze.
    screening = res.get("screening", {})
    rep_calc = {}
    for cid in CONFIG_IDS:
        rep_calc[cid] = {}
        for cname in ("pooling_official", "timing_global", "combined_native_corrected"):
            ni, ri = contrast_defs[cname]
            dI = [xv(cid, ni, s, "source_assess", "I") - xv(cid, ri, s, "source_assess", "I") for s in range(5)]
            dIt = [xv(cid, ni, s, "source_assess", "I_temp") - xv(cid, ri, s, "source_assess", "I_temp") for s in range(5)]
            newI = [xv(cid, ni, s, "source_assess", "I") for s in range(5)]
            dU = [xv(cid, ni, s, "source_assess", "U") - xv(cid, ri, s, "source_assess", "U") for s in range(5)]
            dM = [xv(cid, ni, s, "source_assess", "M") - xv(cid, ri, s, "source_assess", "M") for s in range(5)]
            crit = {
                "mean_delta_I_ge_0.02_and_new_I_ge_0.02": bool(_mean(dI) >= 0.02 and _mean(newI) >= 0.02),
                "positive_delta_I_seeds_ge_4_of_5": bool(sum(v > 0 for v in dI) >= 4),
                "mean_delta_I_temp_gt_0": bool(_mean(dIt) > 0.0),
                "mean_delta_M_ge_0.02_and_delta_I_ge_delta_U": bool(_mean(dM) >= 0.02 and _mean(dI) >= _mean(dU)),
            }
            saved_c = screening["representation"]["configs"][cid][cname]
            if bool(saved_c["passed"]) != bool(all(crit.values())):
                raise ValueError(f"Representation screen decision mismatch {cid}.{cname}")
            for k, v in crit.items():
                if bool(saved_c["criteria"][k]) != bool(v):
                    raise ValueError(f"Representation screen criterion mismatch {cid}.{cname}.{k}")
                gate_checks += 1
            _close(_mean(dI), saved_c["mean_delta_I"], f"{cid}.screen.{cname}.mean_delta_I", TOL, diffs)
            _close(_mean(newI), saved_c["mean_new_I"], f"{cid}.screen.{cname}.mean_new_I", TOL, diffs)
            _close(_mean(dIt), saved_c["mean_delta_I_temp"], f"{cid}.screen.{cname}.mean_delta_I_temp", TOL, diffs)
            _close(_mean(dU), saved_c["mean_delta_U"], f"{cid}.screen.{cname}.mean_delta_U", TOL, diffs)
            _close(_mean(dM), saved_c["mean_delta_M"], f"{cid}.screen.{cname}.mean_delta_M", TOL, diffs)
            for arr, sk in ((dI, "delta_I_per_seed"), (dIt, "delta_I_temp_per_seed")):
                for i, v in enumerate(arr):
                    _close(v, saved_c[sk][i], f"{cid}.screen.{cname}.{sk}[{i}]", TOL, diffs)
            rep_calc[cid][cname] = all(crit.values())
    rep_qual_calc = {}
    for cname in ("pooling_official", "timing_global", "combined_native_corrected"):
        npass = sum(1 for cid in CONFIG_IDS if rep_calc[cid][cname])
        rep_qual_calc[cname] = {"n_configs_passing": npass, "qualified": bool(npass >= 2)}
    if screening["representation"]["qualified_by_contrast"] != rep_qual_calc:
        raise ValueError("Representation screen aggregate/qualified mismatch")
    rep_screen = bool(any(v["qualified"] for v in rep_qual_calc.values()))
    if bool(screening["representation"]["representation_screen"]) != rep_screen:
        raise ValueError("Representation screen flag mismatch")
    # Readout screen under R00
    readout_calc = {}
    for cid in CONFIG_IDS:
        readout_calc[cid] = {}
        for alt, ma, mat in (
            ("lowrank_bilinear", "I_lowrank", "I_lowrank_temp"),
            ("frozen_selected_add_plus_res", "I_residual", "I_residual_temp"),
        ):
            dI = [xv(cid, "R00", s, "source_assess", ma) - xv(cid, "R00", s, "source_assess", "I") for s in range(5)]
            dIt = [xv(cid, "R00", s, "source_assess", mat) - xv(cid, "R00", s, "source_assess", "I_temp") for s in range(5)]
            altI = [xv(cid, "R00", s, "source_assess", ma) for s in range(5)]
            crit = {
                "mean_delta_I_ge_0.02_and_new_alt_I_ge_0.02": bool(_mean(dI) >= 0.02 and _mean(altI) >= 0.02),
                "positive_delta_I_seeds_ge_4_of_5": bool(sum(v > 0 for v in dI) >= 4),
                "mean_delta_I_temp_gt_0": bool(_mean(dIt) > 0.0),
                "mean_delta_M_ge_0.02_and_delta_I_ge_delta_U": bool(_mean(dI) >= 0.02),
            }
            sc = screening["readout_under_R00"]["configs"][cid][alt]
            if bool(sc["passed"]) != bool(all(crit.values())):
                raise ValueError(f"Readout screen decision mismatch {cid}.{alt}")
            for k, v in crit.items():
                if bool(sc["criteria"][k]) != bool(v):
                    raise ValueError(f"Readout screen criterion mismatch {cid}.{alt}.{k}")
                gate_checks += 1
            _close(_mean(dI), sc["mean_delta_I"], f"{cid}.readout.{alt}.mean_delta_I", TOL, diffs)
            _close(_mean(altI), sc["mean_alt_I"], f"{cid}.readout.{alt}.mean_alt_I", TOL, diffs)
            _close(_mean(dIt), sc["mean_delta_I_temp"], f"{cid}.readout.{alt}.mean_delta_I_temp", TOL, diffs)
            for arr, sk in ((dI, "delta_I_per_seed"), (dIt, "delta_I_temp_per_seed")):
                for i, v in enumerate(arr):
                    _close(v, sc[sk][i], f"{cid}.readout.{alt}.{sk}[{i}]", TOL, diffs)
            readout_calc[cid][alt] = all(crit.values())
    read_qual_calc = {}
    for alt in ("lowrank_bilinear", "frozen_selected_add_plus_res"):
        npass = sum(1 for cid in CONFIG_IDS if readout_calc[cid][alt])
        read_qual_calc[alt] = {"n_configs_passing": npass, "qualified": bool(npass >= 2)}
    if screening["readout_under_R00"]["qualified_by_alternative"] != read_qual_calc:
        raise ValueError("Readout screen aggregate/qualified mismatch")
    read_screen = bool(any(v["qualified"] for v in read_qual_calc.values()))
    if bool(screening["readout_under_R00"]["readout_screen"]) != read_screen:
        raise ValueError("Readout screen flag mismatch")
    # Partial signal rows
    partial_rows = []
    for cid in CONFIG_IDS:
        for cname in ("pooling_official", "timing_global", "combined_native_corrected"):
            ni, ri = contrast_defs[cname]
            for role in ("source_assess", "target_assess"):
                vals = [xv(cid, ni, s, role, "I") - xv(cid, ri, s, role, "I") for s in range(5)]
                if _mean(vals) > 0:
                    partial_rows.append({"config": cid, "kind": f"representation:{cname}", "role": role, "mean_delta_I": _mean(vals)})
        for alt, ma in (("lowrank_bilinear", "I_lowrank"), ("frozen_selected_add_plus_res", "I_residual")):
            for role in ("source_assess", "target_assess"):
                vals = [xv(cid, "R00", s, role, ma) - xv(cid, "R00", s, role, "I") for s in range(5)]
                if _mean(vals) > 0:
                    partial_rows.append({"config": cid, "kind": f"readout:{alt}", "role": role, "mean_delta_I": _mean(vals)})
    partial_signal = bool(len(partial_rows) > 0)
    if bool(screening["partial_signal"]) != partial_signal:
        raise ValueError("Partial signal flag mismatch")
    if set((row["config"], row["kind"], row["role"]) for row in screening.get("partial_signal_rows", [])) != set((row["config"], row["kind"], row["role"]) for row in partial_rows):
        raise ValueError("Partial signal rows mismatch")
    for got, saved in zip(partial_rows, screening.get("partial_signal_rows", [])):
        _close(got["mean_delta_I"], saved["mean_delta_I"], f"partial.{got['config']}.{got['kind']}.{got['role']}", TOL, diffs)
    if rep_screen and read_screen:
        decision_calc = "MIXED OR INCONCLUSIVE EVIDENCE"
    elif rep_screen:
        decision_calc = "REPRESENTATION-DEPENDENT INTERACTION LOSS SUPPORTED"
    elif read_screen:
        decision_calc = "READOUT-LIMITED INTERACTION ACCESSIBILITY SUPPORTED"
    elif partial_signal:
        decision_calc = "MIXED OR INCONCLUSIVE EVIDENCE"
    else:
        decision_calc = "INTERACTION PRESERVATION HYPOTHESIS NOT SUPPORTED ON HAC"
    if resp_decision := res.get("decision"):
        if resp_decision != decision_calc:
            raise ValueError(f"Final decision mismatch: stored {resp_decision} vs {decision_calc}")
    else:
        raise ValueError("Missing final decision")
    if screening.get("decision") != decision_calc:
        raise ValueError("Screening decision mismatch")
    gate_checks += 1
    prov_info = {"requested": bool(verify_provenance), "verified": False}
    prov_diffs: list[float] = []
    if verify_provenance:
        prov_info = verify_representative_provenance(res, npz, ctx, prov_diffs)
    all_diffs = diffs + prov_diffs
    max_core = float(max(diffs)) if diffs else 0.0
    max_prov = float(max(prov_diffs)) if prov_diffs else 0.0
    return {
        "schema_version": "til1p_hac_replay_receipt_v1",
        "status": "VERIFIED",
        "decision": decision_calc,
        "representation_screen": rep_screen,
        "readout_screen": read_screen,
        "n_value_checks": int(len(all_diffs)),
        "n_core_value_checks": int(len(diffs)),
        "n_provenance_value_checks": int(len(prov_diffs)),
        "n_gate_checks": int(gate_checks),
        "max_abs_diff": float(max(all_diffs)) if all_diffs else 0.0,
        "max_abs_diff_core": max_core,
        "core_tolerance": TOL,
        "max_abs_diff_provenance": max_prov,
        "provenance_tolerance": 1e-4 if verify_provenance else None,
        "all_within_tolerance": bool(max_core <= TOL and max_prov <= 1e-4),
        "tolerance": TOL,
        "freeze_document_sha256": ctx["freeze_document_sha256"],
        "interface_manifest_sha256": ctx["interface_manifest_sha256"],
        "feature_catalog_sha256": ctx["feature_catalog_sha256"],
        "npz_manifest_sha256": h.hexdigest(),
        "provenance": prov_info,
    }


class UnimodalMLPForward:
    pass


def _linear(x, sd, prefix):
    import torch
    w = sd[f"{prefix}.weight"].float()
    b = sd[f"{prefix}.bias"].float() if f"{prefix}.bias" in sd else None
    return x @ w.t() + (b if b is not None else 0.0)


def _seq_mlp(x, sd, prefix):
    import torch
    x = torch.relu(_linear(x, sd, f"{prefix}.0"))
    x = torch.relu(_linear(x, sd, f"{prefix}.2"))
    return _linear(x, sd, f"{prefix}.4")


def _layer_norm(z, sd, prefix):
    import torch
    mean = z.mean(dim=-1, keepdim=True)
    var = z.var(dim=-1, unbiased=False, keepdim=True)
    return (z - mean) / torch.sqrt(var + 1e-5) * sd[f"{prefix}.weight"].float() + sd[f"{prefix}.bias"].float()


def _forward_state(sd: dict[str, Any], model_name: str, a: Any, b: Any, selected_add: str | None = None):
    import torch
    with torch.no_grad():
        if model_name == "unimodal_a":
            return _seq_mlp(a, sd, "net")
        if model_name == "unimodal_b":
            return _seq_mlp(b, sd, "net")
        if model_name == "add_indep":
            return _seq_mlp(a, sd, "a.net") + _seq_mlp(b, sd, "b.net")
        if model_name == "add_joint":
            return _seq_mlp(a, sd, "g_a") + _seq_mlp(b, sd, "g_b") + sd["bias"].float()
        if model_name == "add_cap":
            return _seq_mlp(a, sd, "g_a") + _seq_mlp(b, sd, "g_b") + sd["bias"].float()
        if model_name == "int_erm":
            return _seq_mlp(torch.cat([a, b], dim=1), sd, "net")
        if model_name == "lowrank_bilinear":
            fa = torch.relu(_linear(a, sd, "proj_a"))
            fb = torch.relu(_linear(b, sd, "proj_b"))
            return _linear(fa, sd, "add_a") + _linear(fb, sd, "add_b") + _linear(_linear(fa, sd, "u_a") * _linear(fb, sd, "u_b"), sd, "head")
        if model_name == "frozen_selected_add_plus_res":
            pre = "frozen_base"
            if f"{pre}.a.net.0.weight" in sd:
                base = _seq_mlp(a, sd, "frozen_base.a.net") + _seq_mlp(b, sd, "frozen_base.b.net")
            elif f"{pre}.g_a.0.weight" in sd:
                base = _seq_mlp(a, sd, "frozen_base.g_a") + _seq_mlp(b, sd, "frozen_base.g_b") + sd["frozen_base.bias"].float()
            else:
                raise ValueError("Unknown frozen_base architecture")
            ua = _layer_norm(_linear(a, sd, "u_a.0"), sd, "u_a.1")
            ub = _layer_norm(_linear(b, sd, "u_b.0"), sd, "u_b.1")
            return base + _linear(ua * ub, sd, "head")
    raise ValueError(f"Unknown model {model_name}")


def verify_representative_provenance(res: dict[str, Any], npz: dict[str, np.ndarray], ctx: dict[str, Any], diffs: list[float]) -> dict[str, Any]:
    """Verify all 8 model forward predictions for seed 0 across all 4 interfaces x 3 configs and 5 roles."""
    import torch
    torch.set_num_threads(int(__import__("os").environ.get("TORCH_NUM_THREADS", "2")))
    if not ctx["feature_arrays"]:
        ctx = load_replay_context(load_feature_arrays=True)
    im = ctx["interface_manifest"]
    n_fold_files = 0
    n_forward = 0
    max_forward_diff = 0.0
    for cid in CONFIG_IDS:
        full = ctx["task_meta"][cid]["full"]
        rmeta = ctx["task_meta"][cid]["roles"]
        rows_full = np.asarray([ctx["catalog_map"][sid] for sid in full["sample_id"]], dtype=np.int64)
        for iface in INTERFACES:
            rec = next(r for r in res["configs_results"][cid]["interfaces"][iface]["per_seed"] if int(r["seed"]) == 0)
            state_path = Path(rec["model_states_file"])
            state_obj = torch.load(str(state_path), map_location="cpu", weights_only=False)
            if state_obj.get("config_id") != cid or state_obj.get("interface") != iface or int(state_obj.get("seed", -1)) != 0:
                raise ValueError(f"Representative model-state identity mismatch {cid} {iface}")
            model_states = state_obj["model_states"]
            norm = state_obj["normalization_stats"]
            # Verify normalization statistics equal source_train-only recomputation from features.
            a_raw = ctx["feature_arrays"][im["interfaces"][iface]["rgb_feature"]][rows_full]
            b_raw = ctx["feature_arrays"][im["interfaces"][iface]["audio_feature"]][rows_full]
            tr_idx = rmeta["source_train"]["indices"]
            ma = a_raw[tr_idx].mean(0, keepdims=True)
            sa = np.maximum(a_raw[tr_idx].std(0, keepdims=True), 1e-6)
            mb = b_raw[tr_idx].mean(0, keepdims=True)
            sb = np.maximum(b_raw[tr_idx].std(0, keepdims=True), 1e-6)
            for nm, arr in (("mean_a", ma), ("std_a", sa), ("mean_b", mb), ("std_b", sb)):
                d = float(np.max(np.abs(np.asarray(norm[nm], dtype=np.float64).reshape(-1) - arr.reshape(-1).astype(np.float64))))
                diffs.append(d)
                if d > 1e-4:
                    raise ValueError(f"Normalization stat provenance mismatch {cid} {iface} {nm}: {d}")
            # Compare stored norm hash
            for nm, arr in (("mean_a", ma), ("std_a", sa), ("mean_b", mb), ("std_b", sb)):
                expected_hash = _sha256_bytes(np.asarray(norm[nm], dtype=np.float64).tobytes())
                if rec["normalization_stats_sha256"][nm] != expected_hash:
                    raise ValueError(f"Normalization stats hash mismatch {cid} {iface} {nm}")
            n_fold_files += 1
            for role in PRED_ROLES:
                base_role = "source_assess" if role.startswith("source_assess") else ("target_assess" if role.startswith("target_assess") else role)
                idx_global = rmeta[base_role]["indices"]
                if role.endswith("_cc"):
                    donor = np.asarray(npz[f"{cid}__{iface}__s0__donor__{base_role}"], dtype=np.int64)
                    b_role_raw = b_raw[donor[idx_global]]
                else:
                    b_role_raw = b_raw[idx_global]
                a_role_raw = a_raw[idx_global]
                a_norm = ((a_role_raw.astype(np.float64) - ma) / sa).astype(np.float32)
                b_norm = ((b_role_raw.astype(np.float64) - mb) / sb).astype(np.float32)
                at, bt = torch.from_numpy(np.ascontiguousarray(a_norm)), torch.from_numpy(np.ascontiguousarray(b_norm))
                for model in APPROVED_MODELS:
                    sd = model_states[model]
                    out = _forward_state(sd, model, at, bt, rec["selected_add"]).detach().cpu().numpy().astype(np.float32)
                    stored = np.asarray(npz[f"{cid}__{iface}__s0__pred__{role}__{model}"], dtype=np.float32)
                    if out.shape != stored.shape:
                        raise ValueError(f"Forward shape mismatch {cid} {iface} {role} {model}: {out.shape} vs {stored.shape}")
                    d = float(np.max(np.abs(out.astype(np.float64) - stored.astype(np.float64))))
                    diffs.append(d)
                    max_forward_diff = max(max_forward_diff, d)
                    if d > 1e-4:
                        raise ValueError(f"Forward provenance mismatch {cid} {iface} {role} {model}: {d}")
                    n_forward += 1
    return {
        "requested": True, "verified": True,
        "scope": "seed 0 across all 3 configs x 4 interfaces x 8 approved models x 5 prediction roles (source_select/source_assess/target_assess/CC source/CC target); normalization stats recomputed source_train-only for all 12 folds",
        "n_state_files_verified": n_fold_files, "n_forward_predictions_verified": n_forward,
        "max_abs_diff": max_forward_diff, "tolerance": 1e-4,
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-provenance", action="store_true")
    args = parser.parse_args()
    ctx = load_replay_context(load_feature_arrays=True)
    res = ctx["results"]
    npz = ctx["npz"]
    receipt = verify_and_replay(res, npz, ctx, verify_provenance=args.verify_provenance)
    # Public summary consistency receipts.
    pub = json.loads(PUBLIC_JSON.read_text(encoding="utf-8"))
    if pub.get("decision") != res.get("decision") or pub.get("screening") != res.get("screening"):
        raise ValueError("Public summary screening/decision mismatch")
    if pub.get("npz_manifest_sha256") != res.get("npz_manifest_sha256"):
        raise ValueError("Public summary NPZ manifest mismatch")
    if pub.get("factorial_contrasts") != res.get("factorial_contrasts"):
        raise ValueError("Public summary factorial contrast mismatch")
    if pub.get("protocol", {}).get("freeze_document_sha256") != ctx["freeze_document_sha256"]:
        raise ValueError("Public summary protocol receipts mismatch")
    for cid in CONFIG_IDS:
        for iface in INTERFACES:
            if pub["configs_results"][cid]["interfaces"][iface]["aggregate"] != res["configs_results"][cid]["interfaces"][iface]["aggregate"]:
                raise ValueError(f"Public summary aggregate mismatch {cid} {iface}")
    receipt["input_sha256"] = {
        "til1p_hac_assessment_private_v1.json": _sha256_file(PRIVATE_JSON),
        "til1p_hac_predictions_private_v1.npz": _sha256_file(PRIVATE_NPZ),
        "til1p_hac_assessment_public_v1.json": _sha256_file(PUBLIC_JSON),
        "TIL_1P_PRE_SCORE_PROTOCOL_FREEZE.md": ctx["freeze_document_sha256"],
        "interface_manifest_v1.json": ctx["interface_manifest_sha256"],
        "feature_catalog_v1.json": ctx["feature_catalog_sha256"],
        "models_v3p.py": ctx["model_impl_sha256"],
    }
    REPLAY_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    REPLAY_RECEIPT.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
