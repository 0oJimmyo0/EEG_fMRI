"""TIL-1P P3: Frozen HAC factorial representation accessibility/transport assessment.

Implements the frozen contract in acmmm/til/TIL_1P_PRE_SCORE_PROTOCOL_FREEZE.md.
CPU-only readout fitting via versioned approved-only models_v3p with source_train-only normalization,
source_select-only comparator/temperature selection, 4 representation interfaces R00/R10/R01/R11,
3 LODO configs, seeds 0..4, EMAP/CC diagnostics, group-paired/seed variability, and exact screening.
All private artifacts stay under acmmm-data/til1p-results/assessment_v1/.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar

WORKTREE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from acmmm.til.baselines.models_v2 import select_group_stratified_subset  # noqa: E402
from acmmm.til.baselines.models_v3p import (  # noqa: E402
    ADD_POOL,
    APPROVED_MODELS,
    UNI_POOL,
    fit_and_predict_arrays_v3p,
)
from acmmm.til.diagnostics.interventions import (  # noqa: E402
    apply_class_conditional_repairing_with_donors,
)
from acmmm.til.diagnostics.til1h_hac_runner import _verify_donor_and_intervention  # noqa: E402
from acmmm.til.protocols.schema_v2 import TILDatasetBundleV2  # noqa: E402

HAC_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-hac")
MANIFEST_PATH = HAC_ROOT / "derived/partition_manifest_v1.json"
TIL1P_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1p-results")
FEATURE_DIR = TIL1P_ROOT / "features_v1"
INTERFACE_MANIFEST = FEATURE_DIR / "interface_manifest_v1.json"
FEATURE_CATALOG = FEATURE_DIR / "feature_catalog_v1.json"
OUT_ROOT_DEFAULT = TIL1P_ROOT / "assessment_v1"
FREEZE_PATH = WORKTREE / "acmmm/til/TIL_1P_PRE_SCORE_PROTOCOL_FREEZE.md"
EMAP_REPO_PATH = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/EMAP_EMNLP2020")
MODEL_SRC = WORKTREE / "acmmm/til/baselines/models_v3p.py"

CONFIG_IDS = ("HAC_LODO_AC_TO_HUMAN", "HAC_LODO_HC_TO_ANIMAL", "HAC_LODO_HA_TO_CARTOON")
INTERFACES = ("R00", "R10", "R01", "R11")
SEEDS = (0, 1, 2, 3, 4)
N_CLASSES = 7
CC_SEED_OFFSET = 3000
FIT_KWARGS = dict(
    hidden_dim=64,
    epochs=80,
    lr=1e-3,
    weight_decay=1e-3,
    capacity_tol=0.05,
    residual_rank=16,
    record_history=True,
    return_model_states=True,
)
TEMP_BOUNDS = (-3.0, 3.0)
TEMPERATURE_TOL = 1e-6
METRIC_KEYS = (
    "nll_unclipped_micro", "nll_unclipped_group_macro", "nll_unclipped_class_balanced",
    "nll_clipped_micro", "nll_clipped_group_macro", "nll_clipped_class_balanced",
    "brier_micro", "brier_group_macro", "bacc", "macro_f1",
)
GROUP_PAIRS = (
    ("add_selected_vs_int_erm", "selected_add", "int_erm"),
    ("uni_selected_vs_int_erm", "selected_uni", "int_erm"),
    ("add_selected_vs_lowrank_bilinear", "selected_add", "lowrank_bilinear"),
    ("add_selected_vs_frozen_selected_add_plus_res", "selected_add", "frozen_selected_add_plus_res"),
    ("uni_selected_vs_add_selected", "selected_uni", "selected_add"),
)
ROLE_SLICE_KEYS = ("source_train", "source_select", "source_assess", "target_assess")
PRED_ROLE_KEYS = ("source_select", "source_assess", "target_assess", "source_assess_cc", "target_assess_cc")
WORK_KEYS = ("R00", "R10", "R01", "R11")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _npz_manifest_sha256(npz: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(npz):
        a = np.ascontiguousarray(npz[k])
        h.update(k.encode("utf-8"))
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def _unclipped_nll_obs(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite logits")
    if x.ndim != 2 or x.shape[0] != len(y) or x.shape[1] != N_CLASSES:
        raise ValueError(f"Invalid logits shape {x.shape}")
    y = np.asarray(y, dtype=np.int64)
    if int(np.min(y)) < 0 or int(np.max(y)) >= N_CLASSES:
        raise ValueError("Labels out of range")
    m = np.max(x, axis=1, keepdims=True)
    sh = x - m
    log_z = m[:, 0] + np.log(np.sum(np.exp(sh), axis=1))
    return log_z - x[np.arange(len(y)), y]


def _metrics(logits: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict[str, float]:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    unclip = _unclipped_nll_obs(x, y)
    m = np.max(x, axis=1, keepdims=True)
    sh = x - m
    probs = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0 - 1e-7)
    clip = -np.log(p_true)
    onehot = np.eye(N_CLASSES, dtype=np.float64)[y]
    brier = np.sum((probs - onehot) ** 2, axis=1)
    uniq = np.unique(g)
    if len(uniq) == 0:
        raise ValueError("Empty group array")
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
    cls_present = [c for c in range(N_CLASSES) if np.any(y == c)]
    return {
        "nll_unclipped_micro": float(np.mean(unclip)),
        "nll_unclipped_group_macro": float(np.mean([float(np.mean(unclip[g == u])) for u in uniq])),
        "nll_unclipped_class_balanced": float(np.mean([float(np.mean(unclip[y == c])) for c in cls_present])),
        "nll_clipped_micro": float(np.mean(clip)),
        "nll_clipped_group_macro": float(np.mean([float(np.mean(clip[g == u])) for u in uniq])),
        "nll_clipped_class_balanced": float(np.mean([float(np.mean(clip[y == c])) for c in cls_present])),
        "brier_micro": float(np.mean(brier)),
        "brier_group_macro": float(np.mean([float(np.mean(brier[g == u])) for u in uniq])),
        "bacc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
    }


def _descriptive(values: np.ndarray, unit: str) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Invalid descriptive values {unit}")
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {
        "unit": unit,
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "sd": sd,
        "se": float(sd / np.sqrt(len(arr))),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "median": float(np.median(arr)),
        "wins_pos": int(np.sum(arr > 0.0)),
        "frac_pos": float(np.mean(arr > 0.0)),
    }


def _decomp_from_metrics(m_uni: dict[str, float], m_add: dict[str, float], m_int: dict[str, float], key: str = "nll_unclipped_group_macro") -> dict[str, float]:
    ru, ra, ri = float(m_uni[key]), float(m_add[key]), float(m_int[key])
    u, i, m = ru - ra, ra - ri, ru - ri
    if abs(m - (u + i)) > 1e-12:
        raise ValueError("Decomposition identity violated")
    return {"R_uni": ru, "R_add": ra, "R_int": ri, "U": float(u), "I": float(i), "M": float(m)}


def _fit_temperature(logits_sel: np.ndarray, y_sel: np.ndarray) -> dict[str, Any]:
    def obj(log_t: float) -> float:
        return float(np.mean(_unclipped_nll_obs(logits_sel / np.exp(log_t), y_sel)))

    res = minimize_scalar(obj, bounds=TEMP_BOUNDS, method="bounded")
    log_t = float(res.x)
    temp = float(np.exp(log_t))
    obj_opt = float(res.fun)
    obj_1 = obj(0.0)
    obj_lo = obj(TEMP_BOUNDS[0])
    obj_hi = obj(TEMP_BOUNDS[1])
    return {
        "temperature": temp,
        "log_temperature": log_t,
        "objective_opt_unclipped_micro": obj_opt,
        "objective_at_T_1": obj_1,
        "objective_at_logT_-3": obj_lo,
        "objective_at_logT_3": obj_hi,
        "boundary_hit_abs_logT_ge_2_99": bool(abs(log_t) >= 2.99),
        "near_flat_objective_lt_1e-4": bool(max(obj_lo, obj_hi) - obj_opt < 1e-4),
        "bounds_logT": list(TEMP_BOUNDS),
    }


def _load_emap_fn():
    spec = importlib.util.spec_from_file_location("til1p_official_emap", str(EMAP_REPO_PATH / "emap.py"))
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load official EMAP")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.emap


def _emap_project_state_int_erm(state_dict: dict[str, torch.Tensor], d_a: int, d_b: int, a_eval: np.ndarray, b_eval: np.ndarray, emap_fn: Any) -> np.ndarray:
    """Fast exact-equivalent official EMAP grid logits for InteractionMLP from saved state weights."""
    a = torch.from_numpy(np.ascontiguousarray(a_eval, dtype=np.float32))
    b = torch.from_numpy(np.ascontiguousarray(b_eval, dtype=np.float32))
    n = int(a.shape[0])
    if n == 0 or n > 300:
        raise ValueError(f"EMAP subset size {n} outside (0,300]")
    w0 = state_dict["net.0.weight"].float()
    b0 = state_dict["net.0.bias"].float()
    w2 = state_dict["net.2.weight"].float()
    b2 = state_dict["net.2.bias"].float()
    w4 = state_dict["net.4.weight"].float()
    b4 = state_dict["net.4.bias"].float()
    if tuple(w0.shape) != (64, d_a + d_b):
        raise ValueError(f"Unexpected InteractionMLP first layer shape {tuple(w0.shape)}")
    a_proj = a @ w0[:, :d_a].t() + b0.unsqueeze(0)  # [n,64]
    b_proj = b @ w0[:, d_a:].t()  # [n,64]
    idx2logits: dict[int, dict[int, np.ndarray]] = {}
    with torch.no_grad():
        for i in range(n):
            h = torch.relu(a_proj[i].unsqueeze(0) + b_proj)
            h = torch.relu(h @ w2.t() + b2)
            out = (h @ w4.t() + b4).detach().cpu().numpy().astype(np.float32)
            idx2logits[i] = {j: out[j] for j in range(n)}
    proj = np.asarray(emap_fn(idx2logits), dtype=np.float32)
    if proj.shape != (n, N_CLASSES) or not np.all(np.isfinite(proj)):
        raise ValueError("Invalid EMAP projection output")
    return proj


def _load_interface_data() -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Load frozen interface manifest, feature arrays, and per-config manifest row mappings."""
    im = json.loads(INTERFACE_MANIFEST.read_text(encoding="utf-8"))
    feature_arrays: dict[str, np.ndarray] = {}
    for key, info in im["feature_files"].items():
        p = Path(info["path"])
        got = _sha256_file(p)
        if got != info["sha256"]:
            raise RuntimeError(f"Feature file hash mismatch {key}: {got} != {info['sha256']}")
        arr = np.load(p, allow_pickle=False)
        if list(arr.shape) != list(info["shape"]):
            raise RuntimeError(f"Feature shape mismatch {key}: {arr.shape} vs {info['shape']}")
        feature_arrays[key] = arr
    cat = json.loads(FEATURE_CATALOG.read_text(encoding="utf-8"))["rows"]
    cat_map = {r["sample_id"]: int(r["row_index"]) for r in cat}
    if len(cat_map) != 3357 or len(set(cat_map.values())) != 3357:
        raise RuntimeError("Invalid feature catalog mapping")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cfg_maps: dict[str, dict[str, np.ndarray]] = {}
    for cid in CONFIG_IDS:
        recs = manifest["configs"][cid]["records"]
        row_idx = np.asarray([cat_map[r["sample_id"]] for r in recs], dtype=np.int64)
        cfg_maps[cid] = {
            "row_idx": row_idx,
            "sample_id": np.asarray([r["sample_id"] for r in recs], dtype=str),
            "group_id": np.asarray([r["group_id"] for r in recs], dtype=str),
            "environment_id": np.asarray([r["domain"] for r in recs], dtype=str),
            "target": np.asarray([int(r["label"]) for r in recs], dtype=np.int64),
            "split_role": np.asarray([r["split_role"] for r in recs], dtype=str),
        }
    return im, feature_arrays, cfg_maps


def _interface_arrays(iface: str, im: dict[str, Any], feature_arrays: dict[str, np.ndarray], cmap: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    spec = im["interfaces"][iface]
    a = feature_arrays[spec["rgb_feature"]][cmap["row_idx"]]
    b = feature_arrays[spec["audio_feature"]][cmap["row_idx"]]
    return a, b


def _build_bundle(cid: str, iface: str, im: dict[str, Any], cmap: dict[str, np.ndarray], a: np.ndarray, b: np.ndarray) -> TILDatasetBundleV2:
    return TILDatasetBundleV2(
        dataset_id=f"{cid}::{iface}",
        sample_id=cmap["sample_id"],
        group_id=cmap["group_id"],
        environment_id=cmap["environment_id"],
        modality_a=a,
        modality_b=b,
        target=cmap["target"],
        split_role=cmap["split_role"],
        observation_provenance=f"TIL-1P P2 representation interface {iface}: timing={im['interfaces'][iface]['timing']} pooling={im['interfaces'][iface]['pooling']}",
        n_classes=N_CLASSES,
    )


def _compute_group_paired_vectors(preds: dict[str, dict[str, np.ndarray]], role: str, y: np.ndarray, g: np.ndarray, sel_uni: str, sel_add: str) -> dict[str, np.ndarray]:
    uniq = np.unique(g)
    role_preds = {}
    for m in APPROVED_MODELS:
        role_preds[m] = preds[m][role].astype(np.float64)
    out = {}
    for pname, base_name, comp_name in GROUP_PAIRS:
        bm = sel_uni if base_name == "selected_uni" else (sel_add if base_name == "selected_add" else base_name)
        cm = sel_uni if comp_name == "selected_uni" else (sel_add if comp_name == "selected_add" else comp_name)
        obs = _unclipped_nll_obs(role_preds[bm], y) - _unclipped_nll_obs(role_preds[cm], y)
        out[pname] = np.asarray([float(np.mean(obs[g == u])) for u in uniq], dtype=np.float64)
    return out


def run_fold(
    cid: str,
    iface: str,
    seed: int,
    im: dict[str, Any],
    feature_arrays: dict[str, np.ndarray],
    cmap: dict[str, np.ndarray],
    out_dir: Path,
    save_states: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    t0 = time.time()
    a_all, b_all = _interface_arrays(iface, im, feature_arrays, cmap)
    bundle = _build_bundle(cid, iface, im, cmap, a_all, b_all)
    ri = {role: bundle.role_indices(role) for role in ROLE_SLICE_KEYS}
    y = cmap["target"]
    g = cmap["group_id"]
    # Class-conditional repairing donors (source/target separately) and evaluation tensors.
    cc_out = {}
    eval_sets: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "source_assess": (a_all[ri["source_assess"]], b_all[ri["source_assess"]]),
        "target_assess": (a_all[ri["target_assess"]], b_all[ri["target_assess"]]),
    }
    for role in ("source_assess", "target_assess"):
        rb, rrec, donor = apply_class_conditional_repairing_with_donors(bundle, seed=CC_SEED_OFFSET + seed, roles=(role,))
        ver = _verify_donor_and_intervention(bundle, rb, donor, rrec, role, "cc")
        if not bool(ver.get("all_verified", False)):
            raise RuntimeError(f"CC donor verification failed {cid} {iface} s{seed} {role}: {ver}")
        cc_out[role] = {"donor": donor, "receipt": rrec, "verification": ver}
        eval_sets[f"{role}_cc"] = (a_all[ri[role]], rb.modality_b[ri[role]])
    fit = fit_and_predict_arrays_v3p(
        a_tr=a_all[ri["source_train"]], b_tr=b_all[ri["source_train"]], y_tr=y[ri["source_train"]],
        a_sel=a_all[ri["source_select"]], b_sel=b_all[ri["source_select"]], y_sel=y[ri["source_select"]], g_sel=g[ri["source_select"]],
        eval_sets=eval_sets, n_classes=N_CLASSES, seed=seed, **FIT_KWARGS,
    )
    preds = fit["preds"]
    # raw metrics for all prediction roles/models
    metrics_raw: dict[str, dict[str, dict[str, float]]] = {}
    role_index = {
        "source_select": ri["source_select"],
        "source_assess": ri["source_assess"],
        "target_assess": ri["target_assess"],
        "source_assess_cc": ri["source_assess"],
        "target_assess_cc": ri["target_assess"],
    }
    for rk, idx in role_index.items():
        metrics_raw[rk] = {}
        for m in APPROVED_MODELS:
            z = np.asarray(preds[m][rk], dtype=np.float64)
            if not np.all(np.isfinite(z)):
                raise RuntimeError(f"Non-finite prediction {cid} {iface} s{seed} {rk} {m}")
            metrics_raw[rk][m] = _metrics(z, y[idx], g[idx])
    sel_uni, sel_add = fit["selected_uni"], fit["selected_add"]
    if sel_uni not in UNI_POOL or sel_add not in ADD_POOL:
        raise RuntimeError("Invalid selection")
    # Temperature calibration source_select-only for all models.
    temperatures: dict[str, Any] = {}
    for m in APPROVED_MODELS:
        tinfo = _fit_temperature(np.asarray(preds[m]["source_select"], dtype=np.float64), y[ri["source_select"]])
        T = float(tinfo["temperature"])
        tinfo["metrics"] = {}
        for role in ("source_assess", "target_assess"):
            idx = ri[role]
            tinfo["metrics"][f"{role}_temp"] = _metrics(np.asarray(preds[m][role], dtype=np.float64) / T, y[idx], g[idx])
        temperatures[m] = tinfo
    # Decompositions and interaction readouts.
    decomp: dict[str, Any] = {}
    alt_readouts: dict[str, Any] = {}
    for role in ("source_assess", "target_assess"):
        mm = metrics_raw[role]
        d = _decomp_from_metrics(mm[sel_uni], mm[sel_add], mm["int_erm"])
        du = _decomp_from_metrics(temperatures[sel_uni]["metrics"][f"{role}_temp"], temperatures[sel_add]["metrics"][f"{role}_temp"], temperatures["int_erm"]["metrics"][f"{role}_temp"])
        decomp[role] = {
            "selected_uni": sel_uni, "selected_add": sel_add,
            **d,
            "U_temp": du["U"], "I_temp": du["I"], "M_temp": du["M"],
            "R_uni_temp": du["R_uni"], "R_add_temp": du["R_add"], "R_int_temp": du["R_int"],
        }
        alt_readouts[role] = {
            "I_primary": float(d["I"]),
            "I_lowrank": float(mm[sel_add]["nll_unclipped_group_macro"] - mm["lowrank_bilinear"]["nll_unclipped_group_macro"]),
            "I_residual": float(mm[sel_add]["nll_unclipped_group_macro"] - mm["frozen_selected_add_plus_res"]["nll_unclipped_group_macro"]),
            "I_lowrank_temp": float(temperatures[sel_add]["metrics"][f"{role}_temp"]["nll_unclipped_group_macro"] - temperatures["lowrank_bilinear"]["metrics"][f"{role}_temp"]["nll_unclipped_group_macro"]),
            "I_residual_temp": float(temperatures[sel_add]["metrics"][f"{role}_temp"]["nll_unclipped_group_macro"] - temperatures["frozen_selected_add_plus_res"]["metrics"][f"{role}_temp"]["nll_unclipped_group_macro"]),
        }
    # EMAP diagnostic for primary int_erm on deterministic subsets.
    emap_fn = _load_emap_fn()
    norm = fit["normalization_stats"]
    d_a = int(a_all.shape[1]); d_b = int(b_all.shape[1])
    emap_info: dict[str, Any] = {}
    npz_extra: dict[str, np.ndarray] = {}
    for role in ("source_assess", "target_assess"):
        idx = ri[role]; y_r = y[idx]; g_r = g[idx]
        sub = select_group_stratified_subset(g_r, max_n=300, seed=seed)
        a_sub_raw = a_all[idx][sub]; b_sub_raw = b_all[idx][sub]
        a_sub_norm = ((a_sub_raw.astype(np.float64) - norm["mean_a"]) / norm["std_a"]).astype(np.float32)
        b_sub_norm = ((b_sub_raw.astype(np.float64) - norm["mean_b"]) / norm["std_b"]).astype(np.float32)
        proj = _emap_project_state_int_erm(fit["model_states"]["int_erm"], d_a, d_b, a_sub_norm, b_sub_norm, emap_fn)
        orig_sub = np.asarray(preds["int_erm"][role], dtype=np.float32)[sub]
        m_proj = _metrics(proj, y_r[sub], g_r[sub])
        m_orig = _metrics(orig_sub, y_r[sub], g_r[sub])
        gap = float(m_proj["nll_unclipped_group_macro"] - m_orig["nll_unclipped_group_macro"])
        emap_info[role] = {
            "subset_indices": [int(x) for x in sub.tolist()],
            "n_subset": int(len(sub)),
            "projected_int_erm_metrics_subset": m_proj,
            "original_int_erm_metrics_subset": m_orig,
            "emap_gap_unclipped_group_macro": gap,
            "exact_identical_subset": True,
        }
        pref = f"{cid}__{iface}__s{seed}"
        npz_extra[f"{pref}__emap__{role}__subset_idx"] = sub.astype(np.int64)
        npz_extra[f"{pref}__emap__{role}__projected_int_erm"] = proj.astype(np.float32)
        npz_extra[f"{pref}__emap__{role}__original_int_erm_subset"] = orig_sub.astype(np.float32)
        npz_extra[f"{cid}__meta__{role}__group_id"] = g_r
        npz_extra[f"{cid}__meta__{role}__target"] = y_r.astype(np.int64)
        npz_extra[f"{cid}__meta__{role}__sample_id"] = cmap["sample_id"][idx]
    # CC shifts for selected models.
    cc_info = {}
    for role in ("source_assess", "target_assess"):
        idx = ri[role]
        base_m = metrics_raw[role]
        rep_m = metrics_raw[f"{role}_cc"]
        shifts = {}
        for m in (sel_uni, sel_add, "int_erm", "lowrank_bilinear", "frozen_selected_add_plus_res"):
            shifts[m] = float(rep_m[m]["nll_unclipped_group_macro"] - base_m[m]["nll_unclipped_group_macro"])
        cc_info[role] = {
            "donor_sha256": _sha256_bytes(cc_out[role]["donor"].astype(np.int64).tobytes()),
            "donor_changed_count": int(cc_out[role]["verification"].get("changed_pair_count", cc_out[role]["receipt"].get("n_changed"))),
            "donor_verification": cc_out[role]["verification"],
            "shifts_unclipped_group_macro": shifts,
        }
        pref = f"{cid}__{iface}__s{seed}"
        npz_extra[f"{pref}__donor__{role}"] = cc_out[role]["donor"].astype(np.int64)
    # Group paired vectors + model state persistence/histories.
    group_vecs = {}
    for role in ("source_assess", "target_assess"):
        idx = ri[role]
        vecs = _compute_group_paired_vectors(preds, role, y[idx], g[idx], sel_uni, sel_add)
        group_vecs[role] = {k: [float(x) for x in v.tolist()] for k, v in vecs.items()}
        pref = f"{cid}__{iface}__s{seed}"
        for k, v in vecs.items():
            npz_extra[f"{pref}__group_paired__{role}__{k}"] = v.astype(np.float64)
    # Persist predictions/logits/histories in NPZ.
    pref = f"{cid}__{iface}__s{seed}"
    for role in PRED_ROLE_KEYS:
        for m in APPROVED_MODELS:
            arr = np.asarray(preds[m][role], dtype=np.float32)
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Non-finite saved logits {cid} {iface} s{seed} {role} {m}")
            npz_extra[f"{pref}__pred__{role}__{m}"] = arr
    for model, rec in fit["training_summaries"].items():
        hist = rec.get("history")
        if hist is not None:
            npz_extra[f"{pref}__history__{model}"] = np.asarray(
                [[h["train_loss_before_step"], h["selection_nll_micro_after_step"]] for h in hist],
                dtype=np.float32,
            )
    # Save states file if requested.
    states_rel = None
    states_sha = None
    if save_states:
        state_dir = out_dir / "model_states_v1" / cid / iface
        state_dir.mkdir(parents=True, exist_ok=True)
        state_path = state_dir / f"seed{seed}.pt"
        torch.save({
            "schema_version": "til1p_hac_model_state_v1",
            "config_id": cid,
            "interface": iface,
            "seed": int(seed),
            "model_states": fit["model_states"],
            "normalization_stats": {k: np.asarray(v, dtype=np.float64) for k, v in fit["normalization_stats"].items()},
            "fit_config": fit["config"],
            "selected_uni": sel_uni,
            "selected_add": sel_add,
            "frozen_base_name": fit["frozen_base_name"],
            "param_counts": fit["param_counts"],
            "total_param_counts": fit["total_param_counts"],
            "capacity": fit["capacity"],
            "state_sha256": fit["state_sha256"],
        }, state_path)
        states_sha = _sha256_file(state_path)
        states_rel = str(state_path)
    summary = {
        "config_id": cid,
        "interface": iface,
        "seed": int(seed),
        "selected_uni": sel_uni,
        "selected_add": sel_add,
        "frozen_base_name": fit["frozen_base_name"],
        "param_counts": fit["param_counts"],
        "total_param_counts": fit["total_param_counts"],
        "capacity": fit["capacity"],
        "training_summary": {
            name: {k: v for k, v in rec.items() if k != "history"}
            for name, rec in fit["training_summaries"].items()
        },
        "source_select_nll_group_macro": fit["source_select_nll_by_model"],
        "normalization_stats_sha256": {k: _sha256_bytes(np.asarray(v).tobytes()) for k, v in fit["normalization_stats"].items()},
        "model_states_file": states_rel,
        "model_states_file_sha256": states_sha,
        "metrics_raw": metrics_raw,
        "temperatures": temperatures,
        "decomposition": decomp,
        "interaction_readouts": alt_readouts,
        "emap": emap_info,
        "cc": cc_info,
        "group_paired_vectors": group_vecs,
        "fit_seconds": float(time.time() - t0),
    }
    return summary, npz_extra


def _mean(vals: list[float]) -> float:
    return float(np.mean(np.asarray(vals, dtype=np.float64)))


def _sd(vals: list[float]) -> float:
    if len(vals) <= 1:
        return 0.0
    return float(np.std(np.asarray(vals, dtype=np.float64), ddof=1))


def _x(rec: dict[str, Any], role: str, kind: str) -> float:
    # Kind naming: 'I','I_temp','I_lowrank','I_lowrank_temp','I_residual','I_residual_temp','U','M','U_temp','M_temp'
    d = rec["decomposition"][role]
    if kind == "U": return float(d["U"])
    if kind == "I": return float(d["I"])
    if kind == "M": return float(d["M"])
    if kind == "U_temp": return float(d["U_temp"])
    if kind == "M_temp": return float(d["M_temp"])
    if kind == "I_temp": return float(d["I_temp"])
    a = rec["interaction_readouts"][role]
    if kind in a: return float(a[kind])
    raise KeyError(kind)


def _contrast_vec(recs_interface: dict[str, list[dict[str, Any]]], role: str, kind: str, new_iface: str, ref_iface: str) -> list[float]:
    out = []
    for rec_new, rec_ref in zip(sorted(recs_interface[new_iface], key=lambda r: r["seed"]), sorted(recs_interface[ref_iface], key=lambda r: r["seed"])):
        out.append(_x(rec_new, role, kind) - _x(rec_ref, role, kind))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default=str(OUT_ROOT_DEFAULT))
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--only-config", default=None)
    parser.add_argument("--only-interface", default=None)
    parser.add_argument("--only-seed", type=int, default=None)
    parser.add_argument("--no-save-states", action="store_true")
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(int(args.torch_threads))
    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    im, feature_arrays, cfg_maps = _load_interface_data()
    freeze_sha = _sha256_file(FREEZE_PATH)
    protocol = {
        "freeze_path": str(FREEZE_PATH),
        "freeze_document_sha256": freeze_sha,
        "interface_manifest_path": str(INTERFACE_MANIFEST),
        "interface_manifest_sha256": _sha256_file(INTERFACE_MANIFEST),
        "interface_manifest": im,
        "feature_catalog_path": str(FEATURE_CATALOG),
        "feature_catalog_sha256": _sha256_file(FEATURE_CATALOG),
        "model_impl_path": str(MODEL_SRC),
        "model_impl_sha256": _sha256_file(MODEL_SRC),
        "fit_kwargs": FIT_KWARGS,
        "configs": list(CONFIG_IDS),
        "interfaces": list(INTERFACES),
        "seeds": list(SEEDS),
        "cc_seed_offset": CC_SEED_OFFSET,
        "group_pairs": [list(x) for x in GROUP_PAIRS],
    }
    # same sample support check
    support = {}
    for cid in CONFIG_IDS:
        cm = cfg_maps[cid]
        counts = {r: int(np.sum(cm["split_role"] == r)) for r in ROLE_SLICE_KEYS}
        support[cid] = {
            "n_samples": int(len(cm["sample_id"])),
            "role_counts": counts,
            "role_groups": {r: int(len(np.unique(cm["group_id"][cm["split_role"] == r]))) for r in ROLE_SLICE_KEYS},
        }
    configs_to_run = [args.only_config] if args.only_config else list(CONFIG_IDS)
    interfaces_to_run = [args.only_interface] if args.only_interface else list(INTERFACES)
    seeds_to_run = [args.only_seed] if args.only_seed is not None else list(SEEDS)
    if args.profile_only:
        if not (args.only_config and args.only_interface and args.only_seed is not None):
            raise SystemExit("profile-only requires --only-config --only-interface --only-seed")
        cid, iface, seed = args.only_config, args.only_interface, args.only_seed
        rec, npz_extra = run_fold(cid, iface, seed, im, feature_arrays, cfg_maps[cid], out_dir, save_states=False)
        print(json.dumps({"profile_only": True, "config": cid, "interface": iface, "seed": seed, "fit_seconds": rec["fit_seconds"], "selected": [rec["selected_uni"], rec["selected_add"]], "capacity": rec["capacity"], "npz_keys": len(npz_extra)}, indent=2), flush=True)
        return
    all_records: dict[str, dict[str, list[dict[str, Any]]]] = {cid: {i: [] for i in INTERFACES} for cid in CONFIG_IDS}
    npz_all: dict[str, np.ndarray] = {}
    implementation_errors: list[str] = []
    for cid in configs_to_run:
        cm = cfg_maps[cid]
        for iface in interfaces_to_run:
            for seed in seeds_to_run:
                try:
                    rec, npz_extra = run_fold(cid, iface, seed, im, feature_arrays, cm, out_dir, save_states=not args.no_save_states)
                    # Structural checks
                    if rec["frozen_base_name"] != rec["selected_add"]:
                        implementation_errors.append(f"frozen base mismatch {cid} {iface} s{seed}")
                    if rec["capacity"]["add_cap"]["relative_param_difference"] > 0.05 or rec["capacity"]["lowrank_bilinear"]["relative_param_difference"] > 0.05:
                        implementation_errors.append(f"capacity >5% {cid} {iface} s{seed}")
                    if any("mro" in k.lower() for k in rec["param_counts"]):
                        implementation_errors.append(f"MRO present {cid} {iface} s{seed}")
                    all_records[cid][iface].append(rec)
                    npz_all.update(npz_extra)
                except Exception as e:
                    implementation_errors.append(f"{cid} {iface} s{seed}: {type(e).__name__}: {e}")
                    (out_dir / "implementation_failures_v1.json").write_text(json.dumps(implementation_errors, indent=2), encoding="utf-8")
                    print(f"[FAIL] {cid} {iface} s{seed}: {e}", flush=True)
                    print(traceback.format_exc(), flush=True)
                    raise
                print(f"[P3] {cid} {iface} s{seed} sel=({rec['selected_uni']},{rec['selected_add']}) fit_s={rec['fit_seconds']:.2f} elapsed={time.time()-t0:.1f}s", flush=True)
    if args.only_config or args.only_interface or args.only_seed is not None:
        print("Partial run complete; no full aggregation written.", flush=True)
        return
    # Full aggregation in exact frozen contract.
    results: dict[str, Any] = {
        "schema_version": "til1p_hac_assessment_results_v1",
        "protocol": protocol,
        "same_sample_support": support,
        "configs_results": {},
        "seeds": list(SEEDS),
        "interfaces": list(INTERFACES),
    }
    # First aggregate per config/interface descriptive utilities + contrasts.
    for cid in CONFIG_IDS:
        config_out: dict[str, Any] = {
            "role_counts": support[cid]["role_counts"],
            "role_groups": support[cid]["role_groups"],
            "interfaces": {},
        }
        # Store metadata arrays once per config for replay.
        cm = cfg_maps[cid]
        for role in ROLE_SLICE_KEYS:
            idx = np.where(cm["split_role"] == role)[0]
            npz_all[f"{cid}__meta__{role}__sample_id"] = cm["sample_id"][idx]
            npz_all[f"{cid}__meta__{role}__group_id"] = cm["group_id"][idx]
            npz_all[f"{cid}__meta__{role}__environment_id"] = cm["environment_id"][idx]
            npz_all[f"{cid}__meta__{role}__target"] = cm["target"][idx]
        for iface in INTERFACES:
            recs = sorted(all_records[cid][iface], key=lambda r: r["seed"])
            if [int(r["seed"]) for r in recs] != list(SEEDS):
                raise RuntimeError(f"Missing seeds for aggregation {cid} {iface}")
            agg: dict[str, Any] = {}
            for role in ("source_assess", "target_assess"):
                agg[role] = {}
                for kind in ("U", "I", "M", "U_temp", "I_temp", "M_temp", "I_lowrank", "I_lowrank_temp", "I_residual", "I_residual_temp"):
                    vals = [_x(r, role, kind) for r in recs]
                    agg[role][kind] = {"mean": _mean(vals), "sd": _sd(vals), "per_seed": vals}
                # metrics summaries for primary entities
                for metric_key in ("nll_unclipped_group_macro", "nll_unclipped_micro", "bacc", "brier_group_macro", "macro_f1"):
                    agg[role][f"metric_{metric_key}"] = {}
                    for m in APPROVED_MODELS:
                        vals = [float(r["metrics_raw"][role][m][metric_key]) for r in recs]
                        agg[role][f"metric_{metric_key}"][m] = {"mean": _mean(vals), "sd": _sd(vals), "per_seed": vals}
                agg[role]["emap_gap_unclipped_group_macro"] = {
                    "mean": _mean([float(r["emap"][role]["emap_gap_unclipped_group_macro"]) for r in recs]),
                    "per_seed": [float(r["emap"][role]["emap_gap_unclipped_group_macro"]) for r in recs],
                }
                agg[role]["emap_n_subset"] = [int(r["emap"][role]["n_subset"]) for r in recs]
                agg[role]["cc_shifts_unclipped_group_macro"] = {}
                for m in ("unimodal_a", "unimodal_b", "add_indep", "add_joint", "add_cap", "int_erm", "lowrank_bilinear", "frozen_selected_add_plus_res"):
                    # selected models may vary; store shift by actual selected model names separately below; here use fixed keys from cc info if present
                    vals = [float(r["cc"][role]["shifts_unclipped_group_macro"][m]) for r in recs if m in r["cc"][role]["shifts_unclipped_group_macro"]]
                    if vals:
                        agg[role]["cc_shifts_unclipped_group_macro"][m] = {"mean": _mean(vals), "sd": _sd(vals), "per_seed": vals}
                agg[role]["temperatures"] = {
                    m: {
                        "mean": _mean([float(r["temperatures"][m]["temperature"]) for r in recs]),
                        "min": float(min(r["temperatures"][m]["temperature"] for r in recs)),
                        "max": float(max(r["temperatures"][m]["temperature"] for r in recs)),
                        "boundary_hits": int(sum(bool(r["temperatures"][m]["boundary_hit_abs_logT_ge_2_99"]) for r in recs)),
                        "near_flat": int(sum(bool(r["temperatures"][m]["near_flat_objective_lt_1e-4"]) for r in recs)),
                    } for m in APPROVED_MODELS
                }
                # training evidence summary
                agg[role]["training_gap_by_model"] = {}
                for m in APPROVED_MODELS:
                    if m in recs[0]["training_summary"]:
                        gaps = [float(r["training_summary"][m]["best_selection_nll_micro"] - r["training_summary"][m]["best_train_nll_micro"]) for r in recs]
                        epochs = [int(r["training_summary"][m]["best_epoch"]) for r in recs]
                        agg[role]["training_gap_by_model"][m] = {"mean_gap_micro": _mean(gaps), "per_seed_gap_micro": gaps, "best_epochs": epochs}
            # group-paired aggregation
            group_agg = {}
            for pname, _bn, _cn in GROUP_PAIRS:
                group_agg[pname] = {}
                for role in ("source_assess", "target_assess"):
                    arr = np.stack([np.asarray(r["group_paired_vectors"][role][pname], dtype=np.float64) for r in recs], axis=0)
                    per_grp = arr.mean(axis=0)
                    seed_vals = arr.mean(axis=1)
                    group_agg[pname][role] = {
                        "n_groups": int(arr.shape[1]),
                        "per_group_seed_mean": [float(x) for x in per_grp],
                        "group_level_descriptive": _descriptive(per_grp, "group"),
                        "seed_level_values": [float(x) for x in seed_vals],
                        "seed_level_descriptive": _descriptive(seed_vals, "seed"),
                    }
            config_out["interfaces"][iface] = {
                "per_seed": recs,
                "aggregate": agg,
                "group_level_paired_diffs": group_agg,
            }
        results["configs_results"][cid] = config_out
    # Factorial contrasts and screening.
    contrast_defs = {
        "pooling_official": ("R10", "R00"),
        "timing_global": ("R01", "R00"),
        "combined_native_corrected": ("R11", "R00"),
        "pooling_corrected": ("R11", "R01"),
        "timing_native": ("R11", "R10"),
        "factorial_interaction": None,
    }
    factorial_summary: dict[str, Any] = {}
    representation_screen_details: dict[str, Any] = {}
    readout_screen_details: dict[str, Any] = {}
    config_contrast_results: dict[str, Any] = {}
    for cid in CONFIG_IDS:
        c_res: dict[str, Any] = {"contrasts": {}, "screening": {}}
        iface_recs = {i: sorted(all_records[cid][i], key=lambda r: r["seed"]) for i in INTERFACES}
        for pname, metric_names in (
            ("int_erm_primary", ("I", "I_temp")),
            ("lowrank_bilinear", ("I_lowrank", "I_lowrank_temp")),
            ("frozen_selected_add_plus_res", ("I_residual", "I_residual_temp")),
        ):
            for metric_name in metric_names:
                for cname in contrast_defs:
                    entry = {}
                    for role in ("source_assess", "target_assess"):
                        if cname == "factorial_interaction":
                            f = []
                            for s in range(5):
                                def val(iface):
                                    return _x(iface_recs[iface][s], role, metric_name)
                                f.append(val("R11") - val("R10") - val("R01") + val("R00"))
                            vals = f
                        else:
                            new_i, ref_i = contrast_defs[cname]
                            vals = _contrast_vec(iface_recs, role, metric_name, new_i, ref_i)
                        entry[role] = {"mean": _mean(vals), "sd": _sd(vals), "per_seed": vals, "n_positive_seeds": int(sum(v > 0 for v in vals))}
                    c_res["contrasts"].setdefault(pname, {}).setdefault(metric_name, {})[cname] = entry
        # Representation screen per contrast on source_assess primary int_erm.
        rep_pass_by_contrast = {}
        for cname in ("pooling_official", "timing_global", "combined_native_corrected"):
            new_i, ref_i = contrast_defs[cname]
            dI = _contrast_vec(iface_recs, "source_assess", "I", new_i, ref_i)
            dIt = _contrast_vec(iface_recs, "source_assess", "I_temp", new_i, ref_i)
            newI = [_x(r, "source_assess", "I") for r in iface_recs[new_i]]
            dU = _contrast_vec(iface_recs, "source_assess", "U", new_i, ref_i)
            dM = _contrast_vec(iface_recs, "source_assess", "M", new_i, ref_i)
            crit = {
                "mean_delta_I_ge_0.02_and_new_I_ge_0.02": bool(_mean(dI) >= 0.02 and _mean(newI) >= 0.02),
                "positive_delta_I_seeds_ge_4_of_5": bool(sum(x > 0 for x in dI) >= 4),
                "mean_delta_I_temp_gt_0": bool(_mean(dIt) > 0.0),
                "mean_delta_M_ge_0.02_and_delta_I_ge_delta_U": bool(_mean(dM) >= 0.02 and _mean(dI) >= _mean(dU)),
            }
            rep_pass_by_contrast[cname] = {
                "criteria": crit, "passed": bool(all(crit.values())),
                "mean_delta_I": _mean(dI), "delta_I_per_seed": dI, "mean_new_I": _mean(newI),
                "mean_delta_I_temp": _mean(dIt), "delta_I_temp_per_seed": dIt,
                "mean_delta_U": _mean(dU), "mean_delta_M": _mean(dM),
            }
        # Readout screen under R00 source_assess.
        readout_pass_by_alt = {}
        r00_recs = iface_recs["R00"]
        for alt, metric_alt, metric_alt_temp in (
            ("lowrank_bilinear", "I_lowrank", "I_lowrank_temp"),
            ("frozen_selected_add_plus_res", "I_residual", "I_residual_temp"),
        ):
            dI = [_x(r, "source_assess", metric_alt) - _x(r, "source_assess", "I") for r in r00_recs]
            dIt = [_x(r, "source_assess", metric_alt_temp) - _x(r, "source_assess", "I_temp") for r in r00_recs]
            altI = [_x(r, "source_assess", metric_alt) for r in r00_recs]
            dU = [0.0] * 5
            dM = dI
            crit = {
                "mean_delta_I_ge_0.02_and_new_alt_I_ge_0.02": bool(_mean(dI) >= 0.02 and _mean(altI) >= 0.02),
                "positive_delta_I_seeds_ge_4_of_5": bool(sum(x > 0 for x in dI) >= 4),
                "mean_delta_I_temp_gt_0": bool(_mean(dIt) > 0.0),
                "mean_delta_M_ge_0.02_and_delta_I_ge_delta_U": bool(_mean(dM) >= 0.02 and _mean(dI) >= _mean(dU)),
            }
            readout_pass_by_alt[alt] = {
                "criteria": crit, "passed": bool(all(crit.values())),
                "mean_delta_I": _mean(dI), "delta_I_per_seed": dI, "mean_alt_I": _mean(altI),
                "mean_delta_I_temp": _mean(dIt), "delta_I_temp_per_seed": dIt,
                "mean_delta_U": _mean(dU), "mean_delta_M": _mean(dM),
            }
        config_contrast_results[cid] = c_res["contrasts"]
        representation_screen_details[cid] = rep_pass_by_contrast
        readout_screen_details[cid] = readout_pass_by_alt
    # Aggregate screening across configs: pass in >=2/3 configs.
    rep_qualified = {}
    for cname in ("pooling_official", "timing_global", "combined_native_corrected"):
        n_pass = sum(1 for cid in CONFIG_IDS if representation_screen_details[cid][cname]["passed"])
        rep_qualified[cname] = {"n_configs_passing": int(n_pass), "qualified": bool(n_pass >= 2)}
    readout_qualified = {}
    for alt in ("lowrank_bilinear", "frozen_selected_add_plus_res"):
        n_pass = sum(1 for cid in CONFIG_IDS if readout_screen_details[cid][alt]["passed"])
        readout_qualified[alt] = {"n_configs_passing": int(n_pass), "qualified": bool(n_pass >= 2)}
    representation_screen = bool(any(v["qualified"] for v in rep_qualified.values()))
    readout_screen = bool(any(v["qualified"] for v in readout_qualified.values()))
    # Partial signal definition per freeze.
    partial_rows = []
    for cid in CONFIG_IDS:
        for cname in ("pooling_official", "timing_global", "combined_native_corrected"):
            for role in ("source_assess", "target_assess"):
                mean_dI = config_contrast_results[cid]["int_erm_primary"]["I"][cname][role]["mean"]
                if mean_dI > 0:
                    partial_rows.append({"config": cid, "kind": f"representation:{cname}", "role": role, "mean_delta_I": mean_dI})
        iface_recs = {i: sorted(all_records[cid][i], key=lambda r: r["seed"]) for i in INTERFACES}
        for alt, ma in (("lowrank_bilinear", "I_lowrank"), ("frozen_selected_add_plus_res", "I_residual")):
            for role in ("source_assess", "target_assess"):
                dI = [_x(r, role, ma) - _x(r, role, "I") for r in iface_recs["R00"]]
                if _mean(dI) > 0:
                    partial_rows.append({"config": cid, "kind": f"readout:{alt}", "role": role, "mean_delta_I": _mean(dI)})
    partial_signal = bool(len(partial_rows) > 0)
    if implementation_errors:
        decision = "IMPLEMENTATION OR BENCHMARK BLOCKED"
    elif representation_screen and readout_screen:
        decision = "MIXED OR INCONCLUSIVE EVIDENCE"
    elif representation_screen:
        decision = "REPRESENTATION-DEPENDENT INTERACTION LOSS SUPPORTED"
    elif readout_screen:
        decision = "READOUT-LIMITED INTERACTION ACCESSIBILITY SUPPORTED"
    elif partial_signal:
        decision = "MIXED OR INCONCLUSIVE EVIDENCE"
    else:
        decision = "INTERACTION PRESERVATION HYPOTHESIS NOT SUPPORTED ON HAC"
    results["factorial_contrasts"] = config_contrast_results
    results["screening"] = {
        "representation": {
            "configs": representation_screen_details,
            "qualified_by_contrast": rep_qualified,
            "representation_screen": representation_screen,
        },
        "readout_under_R00": {
            "configs": readout_screen_details,
            "qualified_by_alternative": readout_qualified,
            "readout_screen": readout_screen,
        },
        "partial_signal": partial_signal,
        "partial_signal_rows": partial_rows,
        "decision": decision,
    }
    results["implementation_errors"] = implementation_errors
    results["decision"] = decision
    results["npz_manifest_sha256"] = _npz_manifest_sha256(npz_all)
    results["npz_key_count"] = len(npz_all)
    results["elapsed_seconds"] = float(time.time() - t0)
    npz_path = out_dir / "til1p_hac_predictions_private_v1.npz"
    np.savez_compressed(npz_path, **npz_all)
    results["npz_path"] = str(npz_path)
    results["npz_file_sha256"] = _sha256_file(npz_path)
    private_json = out_dir / "til1p_hac_assessment_private_v1.json"
    private_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    # Public-safe summary: remove group IDs/private paths and per-seed raw state paths; keep aggregate/per-seed numeric summaries.
    public_configs = {}
    for cid in CONFIG_IDS:
        cfgp = results["configs_results"][cid]
        iface_public = {}
        for iface in INTERFACES:
            ip = cfgp["interfaces"][iface]
            per_seed_public = []
            for r in ip["per_seed"]:
                per_seed_public.append({
                    "seed": r["seed"], "selected_uni": r["selected_uni"], "selected_add": r["selected_add"],
                    "frozen_base_name": r["frozen_base_name"], "param_counts": r["param_counts"],
                    "total_param_counts": r["total_param_counts"], "capacity": r["capacity"],
                    "training_summary": r["training_summary"], "source_select_nll_group_macro": r["source_select_nll_group_macro"],
                    "decomposition": r["decomposition"], "interaction_readouts": r["interaction_readouts"],
                    "temperatures": {m: {k: v for k, v in t.items() if k != "metrics"} for m, t in r["temperatures"].items()},
                    "metrics_raw": r["metrics_raw"], "emap": {role: {k: v for k, v in e.items() if k != "subset_indices"} for role, e in r["emap"].items()},
                    "cc": r["cc"], "fit_seconds": r["fit_seconds"],
                })
            group_pub = {}
            for pname, roles in ip["group_level_paired_diffs"].items():
                group_pub[pname] = {role: {
                    "n_groups": blk["n_groups"],
                    "group_level_descriptive": blk["group_level_descriptive"],
                    "seed_level_descriptive": blk["seed_level_descriptive"],
                    "seed_level_values": blk["seed_level_values"],
                } for role, blk in roles.items()}
            iface_public[iface] = {
                "per_seed": per_seed_public,
                "aggregate": ip["aggregate"],
                "group_level_paired_diffs_descriptive": group_pub,
            }
        public_configs[cid] = {
            "role_counts": cfgp["role_counts"], "role_groups": cfgp["role_groups"],
            "interfaces": iface_public,
        }
    public = {
        "schema_version": "til1p_hac_assessment_public_v1",
        "protocol": {
            "freeze_document_sha256": freeze_sha,
            "interface_manifest_sha256": protocol["interface_manifest_sha256"],
            "feature_catalog_sha256": protocol["feature_catalog_sha256"],
            "model_impl_sha256": protocol["model_impl_sha256"],
            "fit_kwargs": FIT_KWARGS, "configs": list(CONFIG_IDS), "interfaces": list(INTERFACES), "seeds": list(SEEDS),
        },
        "same_sample_support": support,
        "configs_results": public_configs,
        "factorial_contrasts": config_contrast_results,
        "screening": results["screening"],
        "implementation_errors": implementation_errors,
        "decision": decision,
        "npz_manifest_sha256": results["npz_manifest_sha256"],
        "elapsed_seconds": results["elapsed_seconds"],
    }
    public_json = out_dir / "til1p_hac_assessment_public_v1.json"
    public_json.write_text(json.dumps(public, indent=2), encoding="utf-8")
    print(json.dumps({"decision": decision, "screening": results["screening"], "implementation_errors": implementation_errors,
                      "elapsed_seconds": results["elapsed_seconds"], "npz_keys": len(npz_all)}, indent=2), flush=True)
    if decision == "IMPLEMENTATION OR BENCHMARK BLOCKED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
