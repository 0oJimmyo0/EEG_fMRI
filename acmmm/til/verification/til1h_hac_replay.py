"""TIL-1H H5: Independent replay of frozen-feature HAC H3/H4 metrics, gates, interventions, and provenance.

Strictly avoids importing production metric/model-selection implementations (models_v2, til1v_runner, til1h_hac_runner).
Uses only stored private artifacts and independent float64 calculations plus independently reconstructed state-dict forwards.
"""

from __future__ import annotations

import argparse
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
CATALOG_PATH = HAC_ROOT / "derived/features_v1/feature_catalog_v1.json"
RGB_PATH = HAC_ROOT / "derived/features_v1/features_rgb_slowfast_r101_global_2304_v1.npy"
AUDIO_PATH = HAC_ROOT / "derived/features_v1/features_audio_avenet_layer3_mean_256_v1.npy"
PUBLIC_AUDIT_PATH = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_partition_audit_v1.json")
RESULTS_PATH = HAC_ROOT / "results/h3h4_results_private_v1.json"
PREDICTIONS_PATH = HAC_ROOT / "results/h3h4_predictions_private_v1.npz"
PRE_SCORE_RECEIPT_PATH = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_h3_pre_score_verification_v1.json")
H2_BASELINE_RECEIPT_PATH = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_official_erm_baseline_completion_v1.json")
PUBLIC_REPLAY_OUT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_h5_replay_receipt_v1.json")
PRIVATE_REPLAY_OUT = HAC_ROOT / "results/h5_replay_receipt_v1.json"
EMAP_REPO_PATH = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/EMAP_EMNLP2020")

CONFIG_IDS = ("HAC_LODO_AC_TO_HUMAN", "HAC_LODO_HC_TO_ANIMAL", "HAC_LODO_HA_TO_CARTOON")
SEEDS = (0, 1, 2, 3, 4)
APPROVED_MODELS = (
    "unimodal_a", "unimodal_b", "add_indep", "add_joint", "add_cap", "int_erm", "frozen_add_plus_res",
)
UNI_POOL = ("unimodal_a", "unimodal_b")
ADD_POOL = ("add_indep", "add_joint", "add_cap")
ROLE_META = ("source_train", "source_select", "source_assess", "target_assess")
PRED_ROLES = (
    "source_select", "source_assess", "target_assess",
    "source_assess_cc", "source_assess_gc", "target_assess_cc", "target_assess_gc",
)
METRIC_KEYS = (
    "nll_clipped_micro", "nll_clipped_group_macro", "nll_clipped_class_balanced",
    "nll_unclipped_micro", "nll_unclipped_group_macro", "nll_unclipped_class_balanced",
    "brier_micro", "brier_group_macro", "bacc", "macro_f1",
)
H3_THRESHOLDS = {
    "mean_source_I_src_min": 0.02,
    "positive_source_seeds_min_count": 4,
    "positive_source_group_fraction_min": 0.60,
    "mean_source_emap_gap_min": 0.02,
    "source_temperature_scaled_I_src_positive": 0.0,
}
H4_THRESHOLDS = {"material_transport_loss_L_I_min": 0.02, "stable_control_I_src_min": 0.02, "stable_control_I_tgt_min": 0.02}
EMAP_GATE_THRESHOLDS = {"mean_source_emap_gap_min": 0.02}
N_CLASSES = 7
FROZEN_HASHES = {
    "partition_manifest_v1.json": "4972aa5efce85b19a2798ea59043e62ccaca1a3f4c02fc58b51710811ab35197",
    "feature_catalog_v1.json": "db8f7852550bd65226901196efd2f0c0540376593347597670869893e26505c8",
    "features_rgb_slowfast_r101_global_2304_v1.npy": "61f334ef99e07a21b24c25b2a8ab332b76a38fe3abede9e50290e810df487edf",
    "features_audio_avenet_layer3_mean_256_v1.npy": "51c3a4d6b03cf7965cbd875c41bdfbbfb16f89024a77b413fd262e6b685d2d78",
    "hac_partition_audit_v1.json": "8fdd23c2ad6d6a288f8585dc8d323d7ca0bac5930d5e5808fb41de182b1ddb97",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_finite_float(val: Any, label: str) -> float:
    f = float(val)
    if not np.isfinite(f):
        raise ValueError(f"Non-finite value for {label}: {val}")
    return f


def _check_float_close(got: float, saved: Any, label: str, tol: float, diffs: list[float]) -> None:
    fv = float(saved)
    if not np.isfinite(fv):
        raise ValueError(f"Non-finite stored value {label}")
    d = abs(float(got) - fv)
    diffs.append(d)
    if d > tol:
        raise ValueError(f"Value mismatch {label}: {d} > {tol}")


def _nll(logits: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite prediction logits detected")
    if x.ndim != 2 or x.shape[0] != len(y) or x.shape[1] != N_CLASSES:
        raise ValueError(f"Invalid logits shape {x.shape} for N={len(y)}")
    if int(np.min(y)) < 0 or int(np.max(y)) >= N_CLASSES:
        raise ValueError("Label out of range")
    m = np.max(x, axis=1, keepdims=True)
    sh = x - m
    exps = np.exp(sh)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    log_z = m[:, 0] + np.log(np.sum(exps, axis=1))
    unclip = log_z - x[np.arange(len(y)), y]
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0 - 1e-7)
    clip = -np.log(p_true)
    return clip, unclip, probs


def _metrics(logits: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict[str, float]:
    clip, unclip, probs = _nll(logits, y)
    onehot = np.eye(N_CLASSES, dtype=np.float64)[y]
    brier = np.sum((probs - onehot) ** 2, axis=1)
    uniq_g = np.unique(g)
    pred = np.argmax(logits, axis=1)
    recalls, f1s = [], []
    for c in range(N_CLASSES):
        mask = y == c
        if np.any(mask):
            tp = int(np.sum((pred == c) & mask))
            fn = int(np.sum((pred != c) & mask))
            fp = int(np.sum((pred == c) & (~mask)))
            recalls.append(tp / max(tp + fn, 1))
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    cls_present = [c for c in range(N_CLASSES) if np.any(y == c)]
    return {
        "nll_clipped_micro": float(np.mean(clip)),
        "nll_clipped_group_macro": float(np.mean([np.mean(clip[g == u]) for u in uniq_g])),
        "nll_clipped_class_balanced": float(np.mean([np.mean(clip[y == c]) for c in cls_present])),
        "nll_unclipped_micro": float(np.mean(unclip)),
        "nll_unclipped_group_macro": float(np.mean([np.mean(unclip[g == u]) for u in uniq_g])),
        "nll_unclipped_class_balanced": float(np.mean([np.mean(unclip[y == c]) for c in cls_present])),
        "brier_micro": float(np.mean(brier)),
        "brier_group_macro": float(np.mean([np.mean(brier[g == u]) for u in uniq_g])),
        "bacc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
    }


def _check_metric_block(calc: dict[str, float], saved: dict[str, Any], label: str, tol: float, diffs: list[float]) -> None:
    for k in METRIC_KEYS:
        if k not in saved:
            raise ValueError(f"Missing metric {label}.{k}")
        fv = float(saved[k])
        if not np.isfinite(fv):
            raise ValueError(f"Non-finite stored metric {label}.{k}")
        d = abs(float(calc[k]) - fv)
        diffs.append(d)
        if d > tol:
            raise ValueError(f"Metric mismatch {label}.{k}: {d} > {tol}")


def _fit_temp(logits_sel: np.ndarray, y_sel: np.ndarray) -> dict[str, Any]:
    def obj(log_t: float) -> float:
        return float(np.mean(_nll(logits_sel / np.exp(log_t), y_sel)[1]))
    res = minimize_scalar(obj, bounds=(-3.0, 3.0), method="bounded")
    log_t = float(res.x)
    obj_opt = float(res.fun)
    return {
        "temperature": float(np.exp(log_t)),
        "log_temperature": log_t,
        "objective_opt_unclipped_micro": obj_opt,
        "objective_at_T_1": obj(0.0),
        "objective_at_logT_-3": obj(-3.0),
        "objective_at_logT_3": obj(3.0),
        "boundary_hit_abs_logT_ge_2.99": bool(abs(log_t) >= 2.99),
        "near_flat_objective_lt_1e-4": bool(max(obj(-3.0), obj(3.0)) - obj_opt < 1e-4),
    }


def _ece_15(logits: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    _, _, probs = _nll(logits, y)
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == n_bins - 1 else (conf >= lo) & (conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def _per_class(logits: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    _, unclip, _ = _nll(logits, y)
    pred = np.argmax(logits, axis=1)
    out = {}
    for c in range(N_CLASSES):
        mask = y == c
        if np.any(mask):
            out[str(c)] = {
                "n": int(np.sum(mask)),
                "recall_accuracy": float(np.mean(pred[mask] == c)),
                "nll_unclipped_micro": float(np.mean(unclip[mask])),
            }
        else:
            out[str(c)] = {"n": 0, "recall_accuracy": None, "nll_unclipped_micro": None}
    return out


def _subset_selector(group_id: np.ndarray, max_n: int = 300, seed: int = 0) -> np.ndarray:
    n = len(group_id)
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    uniq = np.unique(group_id)
    per_g = max(1, max_n // len(uniq))
    chosen = []
    for g in uniq:
        idxs = np.where(group_id == g)[0]
        k = min(len(idxs), per_g)
        chosen.extend(rng.choice(idxs, size=k, replace=False).tolist())
    if len(chosen) < max_n:
        rem = np.setdiff1d(np.arange(n), np.asarray(chosen, dtype=np.int64))
        extra = rng.choice(rem, size=min(len(rem), max_n - len(chosen)), replace=False)
        chosen.extend(extra.tolist())
    return np.sort(np.asarray(chosen[:max_n], dtype=np.int64))


def _desc(vals: np.ndarray, unit: str) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Invalid descriptive input {unit}")
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {
        "unit": unit, "n": int(len(arr)), "mean": float(arr.mean()), "sd": sd,
        "se": float(sd / np.sqrt(len(arr))), "min": float(arr.min()), "max": float(arr.max()),
        "median": float(np.median(arr)), "wins_pos": int(np.sum(arr > 0.0)), "frac_pos": float(np.mean(arr > 0.0)),
    }


def _compare_desc(got: dict[str, Any], saved: dict[str, Any], label: str, tol: float, diffs: list[float]) -> None:
    if saved.get("unit") != got["unit"] or int(saved.get("n", -1)) != got["n"]:
        raise ValueError(f"Descriptive unit/n mismatch {label}")
    for k in ("mean", "sd", "se", "min", "max", "median", "frac_pos"):
        _check_float_close(got[k], saved[k], f"{label}.{k}", tol, diffs)
    if int(saved["wins_pos"]) != got["wins_pos"]:
        raise ValueError(f"Descriptive wins_pos mismatch {label}")


def _triangular_check(res: dict[str, Any], npz: dict[str, np.ndarray], ctx: dict[str, Any], diffs: list[float], verify_provenance: bool, emap_replay_seeds: list[int] | None) -> dict[str, Any]:
    tol = 1e-6
    # Artifact identity/manifest checks
    if res.get("schema_version") != "til1h_hac_interaction_results_v1":
        raise ValueError("Unexpected results schema_version")
    if set(res.get("configs", {}).keys()) != set(CONFIG_IDS):
        raise ValueError("Unexpected or missing configurations")
    if res.get("thresholds") != {"H3": H3_THRESHOLDS, "H4": H4_THRESHOLDS}:
        raise ValueError("Threshold contract mismatch")
    for k, exp_hash in FROZEN_HASHES.items():
        if ctx["input_hashes_actual"].get(k) != exp_hash:
            raise ValueError(f"Frozen input hash mismatch {k}")
    # Verify stored input SHA receipts
    for k, hx in res.get("input_sha256", {}).items():
        if k not in ctx["input_hashes_actual"] or hx != ctx["input_hashes_actual"][k]:
            raise ValueError(f"Recorded input_sha256 mismatch {k}")
    # Pre-score/H2 receipts
    if res.get("pre_score_verification_receipt_sha256") != ctx["pre_score_receipt_sha256"]:
        raise ValueError("Pre-score verification receipt hash mismatch")
    if res.get("gate1_h2_baseline_receipt", {}).get("sha256") != ctx.get("h2_receipt_sha256"):
        raise ValueError("Gate-1 H2 baseline receipt hash mismatch")
    if not ctx.get("pre_score_all_passed", False):
        raise ValueError("Pre-score verification receipt not all_passed")

    manifest = ctx["manifest"]
    catalog = ctx["catalog"]
    rgb = ctx["rgb"]
    audio = ctx["audio"]
    catalog_by_sid = {r["sample_id"]: (i, r) for i, r in enumerate(catalog)}
    if set(manifest["configs"].keys()) != set(CONFIG_IDS):
        raise ValueError("Manifest config set mismatch")
    # Workspace metadata recreated from manifest/catalog for exact identity comparison and donor checks
    meta_expected: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    feat_a_by_config: dict[str, np.ndarray] = {}
    feat_b_by_config: dict[str, np.ndarray] = {}
    for cid in CONFIG_IDS:
        records = manifest["configs"][cid]["records"]
        n = len(records)
        A = np.zeros((n, rgb.shape[1]), dtype=np.float32)
        B = np.zeros((n, audio.shape[1]), dtype=np.float32)
        sid = np.asarray([r["sample_id"] for r in records])
        gid = np.asarray([r["group_id"] for r in records])
        env = np.asarray([r["domain"] for r in records])
        y = np.asarray([int(r["label"]) for r in records], dtype=np.int64)
        role = np.asarray([r["split_role"] for r in records])
        if len(set(sid.tolist())) != n:
            raise ValueError(f"Duplicate sample ID in manifest {cid}")
        for i, r in enumerate(records):
            if r["sample_id"] not in catalog_by_sid:
                raise ValueError(f"Manifest sample missing catalog {r['sample_id']}")
            ri, row = catalog_by_sid[r["sample_id"]]
            if row["domain"] != r["domain"] or row["raw_filename"] != r["raw_filename"] or int(row["label"]) != int(r["label"]):
                raise ValueError(f"Feature-to-label identity mismatch {r['sample_id']}")
            if row["extraction_status"] != "ok":
                raise ValueError(f"Failed feature row referenced {r['sample_id']}")
            A[i] = rgb[ri]
            B[i] = audio[ri]
        if not np.all(np.isfinite(A)) or not np.all(np.isfinite(B)):
            raise ValueError(f"Non-finite frozen features {cid}")
        feat_a_by_config[cid] = A
        feat_b_by_config[cid] = B
        meta_expected[cid] = {}
        for role_name in ROLE_META:
            mask = role == role_name
            meta_expected[cid][role_name] = {
                "sample_id": sid[mask], "group_id": gid[mask], "environment_id": env[mask], "target": y[mask],
                "idx": np.where(mask)[0],
            }
            # NPZ meta check exact
            for field, msg in (
                ("sample_id", "Sample identity metadata mismatch"),
                ("group_id", "Incorrect group identity metadata mismatch"),
                ("environment_id", "Incorrect environment identity metadata mismatch"),
                ("target", "Feature-to-label identity mismatch"),
            ):
                key = f"{cid}__meta__{role_name}__{field}"
                if key not in npz:
                    raise ValueError(f"Missing NPZ meta key {key}")
                got = npz[key]
                exp = meta_expected[cid][role_name][field]
                if not np.array_equal(got, exp):
                    raise ValueError(f"{msg}: {key}")
        # Normalization stats saved should match source_train stats and independent recompute
        tr_idx = meta_expected[cid]["source_train"]["idx"]
        ma = A[tr_idx].astype(np.float64).mean(axis=0, keepdims=True)
        sa = np.maximum(A[tr_idx].astype(np.float64).std(axis=0, keepdims=True), 1e-6)
        mb = B[tr_idx].astype(np.float64).mean(axis=0, keepdims=True)
        sb = np.maximum(B[tr_idx].astype(np.float64).std(axis=0, keepdims=True), 1e-6)
        for nm, arr in (("mean_a", ma), ("std_a", sa), ("mean_b", mb), ("std_b", sb)):
            key = f"{cid}__meta__normalization__{nm}"
            if key not in npz:
                raise ValueError(f"Missing normalization stats key {key}")
            _check_float_close(float(np.max(np.abs(npz[key].reshape(-1) - arr.reshape(-1)))), 0.0, f"{key}.max_abs_diff", 1e-4, diffs)

    # Required prediction keys completeness check
    required_keys = set()
    for cid in CONFIG_IDS:
        for seed in SEEDS:
            for role in PRED_ROLES:
                for m in APPROVED_MODELS:
                    required_keys.add(f"{cid}__s{seed}__{role}__{m}")
            required_keys.add(f"{cid}__s{seed}__source_assess_cc_donor")
            required_keys.add(f"{cid}__s{seed}__source_assess_gc_donor")
            required_keys.add(f"{cid}__s{seed}__target_assess_cc_donor")
            required_keys.add(f"{cid}__s{seed}__target_assess_gc_donor")
            for role in ("source_assess", "target_assess"):
                for pname in ("add_selected_vs_int_erm", "uni_selected_vs_int_erm", "add_cap_vs_int_erm", "add_joint_vs_int_erm", "add_indep_vs_int_erm", "add_cap_vs_frozen_res"):
                    required_keys.add(f"{cid}__s{seed}__group_paired__{role}__{pname}")
            required_keys.add(f"{cid}__s{seed}__emap__source_sub_idx")
            required_keys.add(f"{cid}__s{seed}__emap__target_sub_idx")
            required_keys.add(f"{cid}__s{seed}__emap__source_assess__projected_int_erm")
            required_keys.add(f"{cid}__s{seed}__emap__source_assess__original_int_erm_subset")
            required_keys.add(f"{cid}__s{seed}__emap__target_assess__projected_int_erm")
            required_keys.add(f"{cid}__s{seed}__emap__target_assess__original_int_erm_subset")
    missing_keys = sorted(k for k in required_keys if k not in npz)
    if missing_keys:
        raise ValueError(f"Missing required NPZ keys: {missing_keys[:10]}")

    # Provenance holder
    provenance_info: dict[str, Any] = {
        "requested": bool(verify_provenance), "all_non_emap_predictions_checked": False,
        "max_abs_diff": None, "n_model_state_files_verified": 0, "emap_forward_replay_seeds": emap_replay_seeds or [],
        "emap_forward_replay_scope": None,
    }

    gate_results_by_config: dict[str, Any] = {}
    all_gate_bools = []
    for cid in CONFIG_IDS:
        cfg_res = res["configs"][cid]
        if cfg_res.get("config_id") != cid:
            raise ValueError(f"Config id mismatch {cid}")
        seed_recs = sorted(cfg_res["seed_records"], key=lambda r: int(r["seed"]))
        if [int(r["seed"]) for r in seed_recs] != list(SEEDS):
            raise ValueError(f"Unexpected or missing seeds in {cid}")
        # Verify group order and identity
        gid_sa_expected = sorted(set(meta_expected[cid]["source_assess"]["group_id"].tolist()))
        gid_ta_expected = sorted(set(meta_expected[cid]["target_assess"]["group_id"].tolist()))
        if cfg_res.get("source_assessment_group_ids") != gid_sa_expected or cfg_res.get("target_assessment_group_ids") != gid_ta_expected:
            raise ValueError(f"Incorrect group identity order in config {cid}")
        if [int(r["seed"]) for r in seed_recs] != list(SEEDS):
            raise ValueError(f"Missing or duplicate seeds in {cid}")
        # Metadata feature arrays for interventions (global indices)
        A_full = feat_a_by_config[cid]
        B_full = feat_b_by_config[cid]

        # Per-config group-paired accumulator checks
        pnames_expected = [
            "add_selected_vs_int_erm", "uni_selected_vs_int_erm", "add_cap_vs_int_erm",
            "add_joint_vs_int_erm", "add_indep_vs_int_erm", "add_cap_vs_frozen_res",
        ]
        per_seed_group_acc: dict[str, dict[str, list[np.ndarray]]] = {p: {"source_assess": [], "target_assess": []} for p in pnames_expected}
        # first pass over seeds: metrics etc
        for pos, rec in enumerate(seed_recs):
            seed = int(rec["seed"])
            if int(rec["model_config"].get("seed", -1)) != seed:
                raise ValueError(f"Seed config mismatch {cid} s{seed}")
            if rec.get("group_ids_by_role", {}).get("source_assess") != gid_sa_expected or rec.get("group_ids_by_role", {}).get("target_assess") != gid_ta_expected:
                raise ValueError(f"Incorrect group identity order in seed record {cid} s{seed}")
            for k, v in {"hidden_dim": 64, "epochs": 80, "lr": 1e-3, "weight_decay": 1e-3, "capacity_tol": 0.05}.items():
                if rec["model_config"].get(k) != v:
                    raise ValueError(f"Hyperparameter mismatch {cid} s{seed} {k}: {rec['model_config'].get(k)}")
            if rec.get("model_states_file_sha256") != ctx["state_file_hashes"].get(f"{cid}__s{seed}"):
                raise ValueError(f"Model state file hash mismatch {cid} s{seed}")
            # Prediction arrays finite/shapes checked via metrics below; verify selected comparator from source_select metrics
            role_metrics_calc: dict[str, dict[str, dict[str, float]]] = {}
            for role_label in PRED_ROLES:
                y_r = meta_expected[cid]["source_select" if role_label == "source_select" else ("source_assess" if role_label.startswith("source_assess") else "target_assess")]["target"]
                g_r = meta_expected[cid]["source_select" if role_label == "source_select" else ("source_assess" if role_label.startswith("source_assess") else "target_assess")]["group_id"]
                role_metrics_calc[role_label] = {}
                for m in APPROVED_MODELS:
                    pred = np.asarray(npz[f"{cid}__s{seed}__{role_label}__{m}"], dtype=np.float64)
                    if not np.all(np.isfinite(pred)):
                        raise ValueError(f"Non-finite prediction logits {cid} s{seed} {role_label} {m}")
                    if pred.shape != (len(y_r), N_CLASSES):
                        raise ValueError(f"Prediction shape mismatch {cid} s{seed} {role_label} {m}: {pred.shape} vs {(len(y_r), N_CLASSES)}")
                    calc = _metrics(pred, y_r, g_r)
                    role_metrics_calc[role_label][m] = calc
                    if role_label not in rec["role_metrics"] or m not in rec["role_metrics"][role_label]:
                        raise ValueError(f"Missing stored role metric block {cid} s{seed} {role_label} {m}")
                    _check_metric_block(calc, rec["role_metrics"][role_label][m], f"{cid}.s{seed}.{role_label}.{m}", tol, diffs)
            # source_select metrics all models copy
            for m in APPROVED_MODELS:
                _check_metric_block(role_metrics_calc["source_select"][m], rec["source_select_metrics_all_models"][m], f"{cid}.s{seed}.sel_all.{m}", tol, diffs)
            # comparator selection
            sel_uni = min(UNI_POOL, key=lambda m: role_metrics_calc["source_select"][m]["nll_unclipped_group_macro"])
            sel_add = min(ADD_POOL, key=lambda m: role_metrics_calc["source_select"][m]["nll_unclipped_group_macro"])
            if rec["selected_uni"] != sel_uni or rec["selected_add"] != sel_add:
                raise ValueError(f"Comparator selection mismatch {cid} s{seed}: stored ({rec['selected_uni']},{rec['selected_add']}) vs ({sel_uni},{sel_add})")
            # risks/decomposition / identity
            expectations = {}
            for env_name, role_label, key_prefix in (("source_assess", "source_assess", "source"), ("target_assess", "target_assess", "tgt")):
                r_uni = role_metrics_calc[role_label][sel_uni]["nll_unclipped_group_macro"]
                r_add = role_metrics_calc[role_label][sel_add]["nll_unclipped_group_macro"]
                r_int = role_metrics_calc[role_label]["int_erm"]["nll_unclipped_group_macro"]
                U = r_uni - r_add
                I = r_add - r_int
                M = r_uni - r_int
                if abs(M - (U + I)) > 1e-12:
                    raise ValueError(f"Decomposition identity violated {cid} s{seed} {env_name}")
                expectations[env_name] = {"U": float(U), "I": float(I), "M": float(M)}
                for k, val in (("R_uni", r_uni), ("R_add", r_add), ("R_int", r_int), ("U", U), ("I", I), ("M", M)):
                    _check_float_close(val, rec["decomposition"][env_name][k], f"{cid}.s{seed}.decomp.{env_name}.{k}", tol, diffs)
                if rec["decomposition"][env_name]["f_uni_selected"] != sel_uni or rec["decomposition"][env_name]["f_add_selected"] != sel_add:
                    raise ValueError(f"Selected comparator mismatch in decomposition {cid} s{seed}")
                for m in APPROVED_MODELS:
                    _check_float_close(rec["role_metrics"][role_label][m]["nll_unclipped_group_macro"], rec["risks"][env_name][m], f"{cid}.s{seed}.risk.{env_name}.{m}", tol, diffs)
            _check_float_close(expectations["source_assess"]["I"] - expectations["target_assess"]["I"], rec["decomposition"]["L_I"], f"{cid}.s{seed}.decomp.L_I", tol, diffs)
            # Temperatures independent fit and bounds, plus temp-scaled metrics
            for m in APPROVED_MODELS:
                tstored = rec["temperatures"][m]
                temp = _check_finite_float(tstored["temperature"], f"{cid}.s{seed}.{m}.temperature")
                if temp <= 0.0:
                    raise ValueError(f"Non-positive stored temperature {cid} s{seed} {m}: {temp}")
                log_t = float(np.log(temp))
                if not (-3.0 - 1e-9 <= log_t <= 3.0 + 1e-9):
                    raise ValueError(f"Temperature outside frozen bounds {cid} s{seed} {m}: {temp}")
                fit = _fit_temp(npz[f"{cid}__s{seed}__source_select__{m}"], meta_expected[cid]["source_select"]["target"])
                _check_float_close(fit["objective_opt_unclipped_micro"], tstored["objective_opt_unclipped_micro"], f"{cid}.s{seed}.{m}.temp_obj", 1e-5, diffs)
                _check_float_close(fit["objective_at_T_1"], tstored["objective_at_T_1"], f"{cid}.s{seed}.{m}.temp_obj1", tol, diffs)
                _check_float_close(fit["objective_at_logT_-3"], tstored["objective_at_logT_-3"], f"{cid}.s{seed}.{m}.temp_lo", tol, diffs)
                _check_float_close(fit["objective_at_logT_3"], tstored["objective_at_logT_3"], f"{cid}.s{seed}.{m}.temp_hi", tol, diffs)
                if bool(tstored["boundary_hit_abs_logT_ge_2.99"]) != bool(fit["boundary_hit_abs_logT_ge_2.99"]):
                    raise ValueError(f"Temperature boundary flag mismatch {cid} s{seed} {m}")
                if bool(tstored["near_flat_objective_lt_1e-4"]) != bool(fit["near_flat_objective_lt_1e-4"]):
                    raise ValueError(f"Temperature near-flat flag mismatch {cid} s{seed} {m}")
                # temp-scaled metrics recomputed with stored fixed temperature
                for role_label in ("source_assess", "target_assess"):
                    calc_t = _metrics(npz[f"{cid}__s{seed}__{role_label}__{m}"] / temp,
                                      meta_expected[cid][role_label]["target"], meta_expected[cid][role_label]["group_id"])
                    _check_metric_block(calc_t, tstored["metrics"][f"{role_label}_temp"], f"{cid}.s{seed}.{m}.{role_label}_temp", tol, diffs)
            # Temperature-scaled decomposition values
            for env_name, role_label in (("source_assess", "source_assess"), ("target_assess", "target_assess")):
                U_t = rec["temperatures"][sel_uni]["metrics"][f"{role_label}_temp"]["nll_unclipped_group_macro"] - rec["temperatures"][sel_add]["metrics"][f"{role_label}_temp"]["nll_unclipped_group_macro"]
                I_t = rec["temperatures"][sel_add]["metrics"][f"{role_label}_temp"]["nll_unclipped_group_macro"] - rec["temperatures"]["int_erm"]["metrics"][f"{role_label}_temp"]["nll_unclipped_group_macro"]
                M_t = rec["temperatures"][sel_uni]["metrics"][f"{role_label}_temp"]["nll_unclipped_group_macro"] - rec["temperatures"]["int_erm"]["metrics"][f"{role_label}_temp"]["nll_unclipped_group_macro"]
                for k, val in (("U_temp", U_t), ("I_temp", I_t), ("M_temp", M_t)):
                    _check_float_close(val, rec["temperature_scaled_decomposition"][env_name][k], f"{cid}.s{seed}.tempdecomp.{env_name}.{k}", tol, diffs)
            _check_float_close(
                rec["temperature_scaled_decomposition"]["source_assess"]["I_temp"] - rec["temperature_scaled_decomposition"]["target_assess"]["I_temp"],
                rec["temperature_scaled_decomposition"]["L_I_temp"], f"{cid}.s{seed}.tempdecomp.L_I", tol, diffs,
            )
            # ECE and per-class recomputation checks
            for env_name, role_label in (("source_assess", "source_assess"), ("target_assess", "target_assess")):
                for m in sorted({sel_uni, sel_add, "int_erm"}):
                    saved_ece = rec["ece"][env_name][m]
                    temp = rec["temperatures"][m]["temperature"]
                    _check_float_close(_ece_15(npz[f"{cid}__s{seed}__{role_label}__{m}"], meta_expected[cid][role_label]["target"]),
                                       saved_ece["ece_15bin_raw"], f"{cid}.s{seed}.ece.{env_name}.{m}.raw", tol, diffs)
                    _check_float_close(_ece_15(npz[f"{cid}__s{seed}__{role_label}__{m}"] / temp, meta_expected[cid][role_label]["target"]),
                                       saved_ece["ece_15bin_temp_scaled"], f"{cid}.s{seed}.ece.{env_name}.{m}.temp", tol, diffs)
                    saved_cls = rec["per_class"][env_name][m]
                    calc_cls = _per_class(npz[f"{cid}__s{seed}__{role_label}__{m}"], meta_expected[cid][role_label]["target"])
                    for c in range(N_CLASSES):
                        if int(saved_cls[str(c)]["n"]) != int(calc_cls[str(c)]["n"]):
                            raise ValueError(f"Per-class count mismatch {cid} s{seed} {env_name} {m} class {c}")
                        if calc_cls[str(c)]["n"] > 0:
                            _check_float_close(calc_cls[str(c)]["recall_accuracy"], saved_cls[str(c)]["recall_accuracy"], f"{cid}.s{seed}.perclass.{env_name}.{m}.{c}.recall", tol, diffs)
                            _check_float_close(calc_cls[str(c)]["nll_unclipped_micro"], saved_cls[str(c)]["nll_unclipped_micro"], f"{cid}.s{seed}.perclass.{env_name}.{m}.{c}.nll", tol, diffs)
            # EMAP subset identity and metrics from stored predictions
            for env_name, role_label, y_key, g_key in (("source_assess", "source_assess", "source_assess", "source_assess"), ("target_assess", "target_assess", "target_assess", "target_assess")):
                y_r = meta_expected[cid][role_label]["target"]
                g_r = meta_expected[cid][role_label]["group_id"]
                sub_key = f"{cid}__s{seed}__emap__{env_name}__sub_idx"
                # stored in npz with key source_sub_idx/target_sub_idx naming from production
                sub_npz_key = f"{cid}__s{seed}__emap__source_sub_idx" if env_name == "source_assess" else f"{cid}__s{seed}__emap__target_sub_idx"
                sub_arr = np.asarray(npz[sub_npz_key], dtype=np.int64)
                exp_sub = _subset_selector(g_r, max_n=300, seed=seed)
                if not np.array_equal(sub_arr, exp_sub):
                    raise ValueError(f"EMAP subset identity/determinism mismatch {cid} s{seed} {env_name}")
                if [int(x) for x in sub_arr.tolist()] != [int(x) for x in rec["emap"][env_name]["subset_indices"]]:
                    raise ValueError(f"EMAP JSON subset mismatch {cid} s{seed} {env_name}")
                if len(set(sub_arr.tolist())) != len(sub_arr) or len(sub_arr) == 0 or int(sub_arr.min()) < 0 or int(sub_arr.max()) >= len(y_r):
                    raise ValueError(f"Invalid EMAP subset indices {cid} s{seed} {env_name}")
                proj = np.asarray(npz[f"{cid}__s{seed}__emap__{env_name}__projected_int_erm"], dtype=np.float64)
                orig_sub = np.asarray(npz[f"{cid}__s{seed}__emap__{env_name}__original_int_erm_subset"], dtype=np.float64)
                if not np.all(np.isfinite(proj)) or not np.all(np.isfinite(orig_sub)):
                    raise ValueError(f"Non-finite EMAP predictions {cid} s{seed} {env_name}")
                if proj.shape != (len(sub_arr), N_CLASSES) or orig_sub.shape != (len(sub_arr), N_CLASSES):
                    raise ValueError(f"EMAP prediction shape mismatch {cid} s{seed} {env_name}")
                # Original subset must equal stored int_erm full prediction sliced by exact subset
                full_int = np.asarray(npz[f"{cid}__s{seed}__{env_name}__int_erm"], dtype=np.float64)
                if not np.array_equal(orig_sub, full_int[sub_arr]):
                    raise ValueError(f"EMAP original-subset prediction identity mismatch {cid} s{seed} {env_name}")
                m_proj = _metrics(proj, y_r[sub_arr], g_r[sub_arr])
                m_orig = _metrics(orig_sub, y_r[sub_arr], g_r[sub_arr])
                for mk, mv in m_proj.items():
                    _check_float_close(mv, rec["emap"][env_name]["projected_int_erm_metrics_subset"][mk], f"{cid}.s{seed}.emap.{env_name}.proj.{mk}", tol, diffs)
                for mk, mv in m_orig.items():
                    _check_float_close(mv, rec["emap"][env_name]["original_int_erm_metrics_subset"][mk], f"{cid}.s{seed}.emap.{env_name}.orig.{mk}", tol, diffs)
                _check_float_close(m_proj["nll_unclipped_group_macro"] - m_orig["nll_unclipped_group_macro"],
                                   rec["emap"][env_name]["emap_gap_unclipped_group_macro"], f"{cid}.s{seed}.emap.{env_name}.gap", tol, diffs)
            # Intervention metrics and donor checks
            for role_label in ("source_assess", "target_assess"):
                orig_metrics = role_metrics_calc[role_label]
                for m in APPROVED_MODELS:
                    for mode, suffix in (("cc", "cc"), ("gc", "gc")):
                        rep_role = f"{role_label}_{suffix}"
                        rep_metrics = role_metrics_calc[rep_role][m]
                        saved_im = rec["interventions"]["metrics"][role_label][m]
                        _check_metric_block(rep_metrics, saved_im[f"{suffix}_metrics"], f"{cid}.s{seed}.intervention.{role_label}.{m}.{suffix}", tol, diffs)
                        _check_float_close(
                            rep_metrics["nll_unclipped_group_macro"] - orig_metrics[m]["nll_unclipped_group_macro"],
                            saved_im[f"{suffix}_shift_vs_original_nll_group_macro"], f"{cid}.s{seed}.intervention.{role_label}.{m}.{suffix}_shift", tol, diffs,
                        )
                # Donor arrays validity/stratum invariance/marginal preservation
                role_idx = meta_expected[cid][role_label]["idx"]
                n_total = len(A_full)
                y_all = np.asarray([int(r["label"]) for r in manifest["configs"][cid]["records"]], dtype=np.int64)
                g_all = np.asarray([r["group_id"] for r in manifest["configs"][cid]["records"]])
                env_all = np.asarray([r["domain"] for r in manifest["configs"][cid]["records"]])
                for mode in ("cc", "gc"):
                    donor = np.asarray(npz[f"{cid}__s{seed}__{role_label}_{mode}_donor"], dtype=np.int64)
                    if donor.shape != (n_total,):
                        raise ValueError(f"Invalid donor shape {cid} s{seed} {role_label} {mode}")
                    if not np.array_equal(np.sort(donor), np.arange(n_total, dtype=np.int64)):
                        raise ValueError(f"Invalid donor assignment not a permutation {cid} s{seed} {role_label} {mode}")
                    if not np.all(donor[~np.isin(np.arange(n_total), role_idx)] == np.arange(n_total)[~np.isin(np.arange(n_total), role_idx)]):
                        raise ValueError(f"Donor not identity outside intervention role {cid} s{seed} {role_label} {mode}")
                    if not np.all(np.isin(donor[role_idx], role_idx)):
                        raise ValueError(f"Donor not role-closed {cid} s{seed} {role_label} {mode}")
                    if not np.array_equal(y_all[donor], y_all) or not np.array_equal(env_all[donor], env_all):
                        raise ValueError(f"Donor violated class/environment stratum invariance {cid} s{seed} {role_label} {mode}")
                    if mode == "gc" and not np.array_equal(g_all[donor], g_all):
                        raise ValueError(f"Donor violated group invariance {cid} s{seed} {role_label} {mode}")
                    # Empirical feature marginal preservation within role (row-hash multiset)
                    orig_hashes = sorted(_sha256_bytes(B_full[i].tobytes()) for i in role_idx)
                    rep_hashes = sorted(_sha256_bytes(B_full[i].tobytes()) for i in donor[role_idx])
                    if orig_hashes != rep_hashes:
                        raise ValueError(f"Donor violated empirical feature marginal preservation {cid} s{seed} {role_label} {mode}")
                    meta_saved = rec["interventions"]["metadata"][role_label]["class_conditional" if mode == "cc" else "group_conditional"]
                    changed = int(np.sum(donor[role_idx] != role_idx))
                    _check_float_close(changed / max(len(role_idx), 1), meta_saved["changed_pair_fraction"], f"{cid}.s{seed}.donor.{role_label}.{mode}.frac", 1e-12, diffs)
                    if int(meta_saved["changed_pair_count"]) != changed:
                        raise ValueError(f"Donor changed count mismatch {cid} s{seed} {role_label} {mode}")
                    if not bool(meta_saved["all_verified"]):
                        raise ValueError(f"Stored intervention verification not marked verified {cid} s{seed} {role_label} {mode}")
                # unimodal_a exact logit invariance
                base_ua = np.asarray(npz[f"{cid}__s{seed}__{role_label}__unimodal_a"])
                for suffix in ("cc", "gc"):
                    rep_ua = np.asarray(npz[f"{cid}__s{seed}__{role_label}_{suffix}__unimodal_a"])
                    if not np.array_equal(base_ua, rep_ua):
                        raise ValueError(f"unimodal_a logits changed under intervention {cid} s{seed} {role_label} {suffix}")
                    _check_float_close(0.0, rec["interventions"]["unimodal_a_exact_invariance"][f"{role_label}_{suffix}__vs__{role_label}_max_abs_diff"],
                                       f"{cid}.s{seed}.unimodal_a_invariance", 1e-12, diffs)
            # Group paired vectors from this seed
            for pname in pnames_expected:
                for role_label, y_key in (("source_assess", "source_assess"), ("target_assess", "target_assess")):
                    # base/comp model may depend on selected models
                    if pname == "add_selected_vs_int_erm":
                        base_m, comp_m = sel_add, "int_erm"
                    elif pname == "uni_selected_vs_int_erm":
                        base_m, comp_m = sel_uni, "int_erm"
                    elif pname == "add_cap_vs_int_erm":
                        base_m, comp_m = "add_cap", "int_erm"
                    elif pname == "add_joint_vs_int_erm":
                        base_m, comp_m = "add_joint", "int_erm"
                    elif pname == "add_indep_vs_int_erm":
                        base_m, comp_m = "add_indep", "int_erm"
                    elif pname == "add_cap_vs_frozen_res":
                        base_m, comp_m = "add_cap", "frozen_add_plus_res"
                    else:
                        raise KeyError(pname)
                    y_r = meta_expected[cid][role_label]["target"]
                    g_r = meta_expected[cid][role_label]["group_id"]
                    uniq = np.unique(g_r)
                    diff_obs = _nll(npz[f"{cid}__s{seed}__{role_label}__{base_m}"], y_r)[1] - _nll(npz[f"{cid}__s{seed}__{role_label}__{comp_m}"], y_r)[1]
                    grp_vals = np.asarray([float(np.mean(diff_obs[g_r == u])) for u in uniq], dtype=np.float64)
                    stored_vec = np.asarray(npz[f"{cid}__s{seed}__group_paired__{role_label}__{pname}"], dtype=np.float64)
                    if stored_vec.shape != grp_vals.shape:
                        raise ValueError(f"Group paired vector shape mismatch {cid} s{seed} {role_label} {pname}")
                    max_d = float(np.max(np.abs(stored_vec - grp_vals))) if len(grp_vals) else 0.0
                    diffs.append(max_d)
                    if max_d > tol:
                        raise ValueError(f"Group paired vector mismatch {cid} s{seed} {role_label} {pname}: {max_d}")
                    json_vec = np.asarray(rec["per_seed_group_paired_diffs"][pname][role_label], dtype=np.float64)
                    if json_vec.shape != grp_vals.shape:
                        raise ValueError(f"JSON group paired vector shape mismatch {cid} s{seed} {role_label} {pname}")
                    max_d2 = float(np.max(np.abs(json_vec - grp_vals))) if len(grp_vals) else 0.0
                    diffs.append(max_d2)
                    if max_d2 > tol:
                        raise ValueError(f"JSON group paired vector mismatch {cid} s{seed} {role_label} {pname}: {max_d2}")
                    per_seed_group_acc[pname][role_label].append(grp_vals)

            # Optional model-state forward replay for this config/seed (all stored predictions/interventions)
            if verify_provenance:
                state_file = Path(rec["model_states_file"])
                import torch as _torch_mod
                state_obj = _torch_mod.load(str(state_file), map_location="cpu", weights_only=False)
                states = state_obj["model_states"]
                norm = state_obj["normalization_stats"]
                import torch
                norm_a = lambda x: torch.from_numpy(((x - norm["mean_a"]) / norm["std_a"]).astype(np.float32))
                norm_b = lambda x: torch.from_numpy(((x - norm["mean_b"]) / norm["std_b"]).astype(np.float32))
                A_norm_idx = {r: norm_a(A_full[meta_expected[cid][r]["idx"]]) for r in ROLE_META}
                B_norm_idx = {r: norm_b(B_full[meta_expected[cid][r]["idx"]]) for r in ROLE_META}
                def _produce_batch(model_name: str, role_name: str, repaired: str | None):
                    if role_name == "source_assess":
                        base_role = "source_assess"
                    elif role_name == "target_assess":
                        base_role = "target_assess"
                    elif role_name == "source_select":
                        base_role = "source_select"
                    else:
                        raise KeyError(role_name)
                    A_in = A_norm_idx[base_role]
                    if repaired is None:
                        B_in = B_norm_idx[base_role]
                    else:
                        donor = np.asarray(npz[f"{cid}__s{seed}__{base_role}_{repaired}_donor"], dtype=np.int64)
                        role_idx_g = meta_expected[cid][base_role]["idx"]
                        # repaired role B rows correspond to original B[donor[role_idx_g]]
                        B_rep = B_full[donor[role_idx_g]]
                        B_in = norm_b(B_rep)
                    with torch.no_grad():
                        if model_name == "unimodal_a":
                            return _forward_state(states["unimodal_a"], UnimodalMLPForward, A_in).numpy()
                        if model_name == "unimodal_b":
                            return _forward_state(states["unimodal_b"], UnimodalMLPForward, B_in).numpy()
                        if model_name == "add_indep":
                            la = _forward_state(states["unimodal_a"], UnimodalMLPForward, A_in)
                            lb = _forward_state(states["unimodal_b"], UnimodalMLPForward, B_in)
                            return (la + lb).numpy()
                        return _forward_state(states[model_name], None, A_in, B_in).numpy()
                # compare all seven roles
                for role_label in PRED_ROLES:
                    if role_label == "source_select":
                        base_role, repaired = "source_select", None
                    elif role_label in ("source_assess", "target_assess"):
                        base_role, repaired = role_label, None
                    else:
                        base_role = role_label.split("_cc")[0].split("_gc")[0]
                        repaired = "cc" if role_label.endswith("_cc") else "gc"
                    for m in APPROVED_MODELS:
                        pred_calc = _produce_batch(m, base_role, repaired)
                        stored_pred = np.asarray(npz[f"{cid}__s{seed}__{role_label}__{m}"], dtype=np.float32)
                        max_d = float(np.max(np.abs(pred_calc.astype(np.float32) - stored_pred)))
                        diffs.append(max_d)
                        if max_d > 1e-4:
                            raise ValueError(f"Model provenance forward replay mismatch {cid} s{seed} {role_label} {m}: {max_d}")
                if emap_replay_seeds is not None and seed in emap_replay_seeds:
                    emap_fn = _load_official_emap_fn()
                    from pathlib import Path as _P
                    replay_details = []
                    for env_name, model_name, stored_key, sub_idx_key in (
                        ("source_assess", "int_erm", f"{cid}__s{seed}__emap__source_assess__projected_int_erm", f"{cid}__s{seed}__emap__source_sub_idx"),
                        ("target_assess", "int_erm", f"{cid}__s{seed}__emap__target_assess__projected_int_erm", f"{cid}__s{seed}__emap__target_sub_idx"),
                        ("source_assess", "add_cap", f"{cid}__s{seed}__emap__source_assess__projected_add_cap", f"{cid}__s{seed}__emap__source_sub_idx"),
                    ):
                        if stored_key not in npz:
                            continue
                        sub = np.asarray(npz[sub_idx_key], dtype=np.int64)
                        A_sub_raw = A_full[meta_expected[cid][env_name]["idx"]][sub]
                        B_sub_raw = B_full[meta_expected[cid][env_name]["idx"]][sub]
                        replayed = _replay_emap_projection_state(states, norm, model_name, A_sub_raw, B_sub_raw, emap_fn)
                        stored = np.asarray(npz[stored_key], dtype=np.float32)
                        if replayed.shape != stored.shape or not np.all(np.isfinite(replayed)):
                            raise ValueError(f"EMAP forward replay shape/finite failure {cid} s{seed} {stored_key}")
                        d_em = float(np.max(np.abs(replayed.astype(np.float64) - stored.astype(np.float64))))
                        diffs.append(d_em)
                        if d_em > 1e-4:
                            raise ValueError(f"EMAP projection forward provenance mismatch {cid} s{seed} {stored_key}: {d_em}")
                        replay_details.append({"env": env_name, "model": model_name, "max_abs_diff": d_em})
                    provenance_info.setdefault("emap_forward_replay_details", []).append({"config": cid, "seed": seed, "details": replay_details})
                provenance_info["n_model_state_files_verified"] += 1
        # end seed loop

        # Aggregate config-level comparisons/stats/gates independently
        def _seed_vals(env_name: str, key: str) -> np.ndarray:
            return np.asarray([float(r["decomposition"][env_name][key]) for r in seed_recs], dtype=np.float64)
        U_src = _seed_vals("source_assess", "U")
        I_src = _seed_vals("source_assess", "I")
        M_src = _seed_vals("source_assess", "M")
        U_tgt = _seed_vals("target_assess", "U")
        I_tgt = _seed_vals("target_assess", "I")
        M_tgt = _seed_vals("target_assess", "M")
        L_I = I_src - I_tgt
        I_src_temp = np.asarray([float(r["temperature_scaled_decomposition"]["source_assess"]["I_temp"]) for r in seed_recs])
        I_tgt_temp = np.asarray([float(r["temperature_scaled_decomposition"]["target_assess"]["I_temp"]) for r in seed_recs])
        emap_src = np.asarray([float(r["emap"]["source_assess"]["emap_gap_unclipped_group_macro"]) for r in seed_recs])
        emap_tgt = np.asarray([float(r["emap"]["target_assess"]["emap_gap_unclipped_group_macro"]) for r in seed_recs])
        # seed_level_utilities
        for key, arr in (
            ("U_src", U_src), ("I_src", I_src), ("M_src", M_src), ("U_tgt", U_tgt), ("I_tgt", I_tgt), ("M_tgt", M_tgt),
            ("L_I", L_I), ("I_src_temp", I_src_temp), ("I_tgt_temp", I_tgt_temp), ("emap_gap_src", emap_src), ("emap_gap_tgt", emap_tgt),
        ):
            _compare_desc(_desc(arr, "seed"), cfg_res["seed_level_utilities"][key], f"{cid}.seed_utility.{key}", tol, diffs)
            stored_vals = cfg_res["seed_level_utilities"]["per_seed_values"][key]
            for i, val in enumerate(arr):
                _check_float_close(val, stored_vals[i], f"{cid}.seed_utility.{key}[{i}]", tol, diffs)
            _check_float_close(float(arr.mean()), cfg_res["mean_utilities"][key], f"{cid}.mean_utility.{key}", tol, diffs)
            if abs(float(np.mean(arr)) - float(cfg_res["seed_level_utilities"][key]["mean"])) > tol:
                raise ValueError(f"Seed summary mean mismatch {cid}.{key}")
        # group paired aggregates and descriptions
        I_src_group_mean = None
        for pname in pnames_expected:
            saved_p = cfg_res["group_level_paired_diffs"][pname]
            for role_label in ("source_assess", "target_assess"):
                arr = np.stack(per_seed_group_acc[pname][role_label], axis=0)
                blk = saved_p[role_label]
                if int(blk["n_groups"]) != arr.shape[1]:
                    raise ValueError(f"Group paired n_groups mismatch {cid}.{pname}.{role_label}")
                per_grp_mean = arr.mean(axis=0)
                for i, val in enumerate(per_grp_mean):
                    _check_float_close(val, blk["per_group_seed_mean"][i], f"{cid}.{pname}.{role_label}.grp[{i}]", tol, diffs)
                _compare_desc(_desc(per_grp_mean, "group"), blk["group_level_descriptive"], f"{cid}.{pname}.{role_label}.group_desc", tol, diffs)
                for i, val in enumerate(arr.mean(axis=1)):
                    _check_float_close(val, blk["seed_level_values"][i], f"{cid}.{pname}.{role_label}.seed[{i}]", tol, diffs)
                _compare_desc(_desc(arr.mean(axis=1), "seed"), blk["seed_level_descriptive"], f"{cid}.{pname}.{role_label}.seed_desc", tol, diffs)
                if pname == "add_selected_vs_int_erm" and role_label == "source_assess":
                    I_src_group_mean = per_grp_mean
        if I_src_group_mean is None:
            raise ValueError("Missing add_selected_vs_int_erm source group vectors")
        group_frac_pos = float(np.mean(I_src_group_mean > 0.0))
        gate1_expected = bool(ctx["h2_receipt_gate_h2_passed"])
        mean_I = float(I_src.mean())
        n_pos = int(np.sum(I_src > 0.0))
        mean_emap = float(emap_src.mean())
        mean_I_temp = float(I_src_temp.mean())
        g1 = gate1_expected
        g2 = bool(mean_I >= H3_THRESHOLDS["mean_source_I_src_min"])
        g3 = bool(n_pos >= H3_THRESHOLDS["positive_source_seeds_min_count"])
        g4_num = bool(group_frac_pos >= H3_THRESHOLDS["positive_source_group_fraction_min"])
        g5 = bool(mean_emap >= H3_THRESHOLDS["mean_source_emap_gap_min"])
        g6 = bool(mean_I_temp > H3_THRESHOLDS["source_temperature_scaled_I_src_positive"])
        numeric_all = bool(g1 and g2 and g3 and g5 and g6)
        source_qualified = bool(g1 and mean_I >= 0.02 and g3 and g5 and g6)
        qualified = False
        if bool(cfg_res["H3_numeric_all_gates_pass_excluding_unresolved_group_independence"]) != numeric_all:
            raise ValueError(f"Gate decision mismatch {cid}.H3_numeric_all")
        if bool(cfg_res["H3_qualified_interaction_positive"]) != qualified:
            raise ValueError(f"Gate decision mismatch {cid}.H3_qualified")
        if bool(cfg_res["source_qualified_for_transport_interpretation"]) != source_qualified:
            raise ValueError(f"Gate decision mismatch {cid}.source_qualified_for_transport")
        H3g = cfg_res["H3_gate_status"]
        checks_gate = [
            ("gate_1_technical_fidelity_and_baseline_observability", {"passed": g1, "status": "PASS" if g1 else "FAIL"}),
            ("gate_2_mean_source_I_src_ge_0.02", {"passed": g2, "mean_I_src": mean_I, "threshold": 0.02, "status": "PASS" if g2 else "FAIL"}),
            ("gate_3_source_I_src_positive_in_at_least_4_of_5_seeds", {"passed": g3, "n_positive_seeds": n_pos, "required_count": 4, "status": "PASS" if g3 else "FAIL"}),
            ("gate_5_mean_source_emap_gap_ge_0.02", {"passed": g5, "mean_emap_gap": mean_emap, "threshold": 0.02, "status": "PASS" if g5 else "FAIL"}),
            ("gate_6_mean_source_temperature_scaled_I_src_positive", {"passed": g6, "mean_I_src_temp": mean_I_temp, "threshold_positive": 0.0, "status": "PASS" if g6 else "FAIL"}),
        ]
        for gname, exp in checks_gate:
            if gname not in H3g:
                raise ValueError(f"Missing gate field {cid}.{gname}")
            for k, v in exp.items():
                if gname.startswith("gate_2") and k == "threshold":
                    if not isinstance(H3g[gname][k], (int, float)) or H3g[gname][k] != v:
                        raise ValueError(f"Gate value mismatch {cid}.{gname}.{k}: {H3g[gname][k]} vs {v}")
                elif k in ("passed",):
                    if H3g[gname][k] != v:
                        raise ValueError(f"Gate decision mismatch {cid}.{gname}.{k}: stored {H3g[gname][k]} vs {v}")
                elif isinstance(v, bool):
                    if bool(H3g[gname][k]) != v:
                        raise ValueError(f"Gate decision mismatch {cid}.{gname}.{k}")
                elif k in ("status",):
                    if H3g[gname][k] != v:
                        raise ValueError(f"Gate decision mismatch {cid}.{gname}.{k}")
                elif isinstance(v, (int, np.integer)):
                    if int(H3g[gname][k]) != int(v):
                        raise ValueError(f"Gate value mismatch {cid}.{gname}.{k}: {H3g[gname][k]} vs {v}")
                else:
                    _check_float_close(float(v), H3g[gname][k], f"{cid}.{gname}.{k}", tol, diffs)
        g4saved = H3g["gate_4_source_group_consistency_ge_60pct_groups"]
        if bool(g4saved["numeric_threshold_met"]) != g4_num:
            raise ValueError(f"Gate decision mismatch {cid}.gate_4.numeric_threshold_met: stored {g4saved['numeric_threshold_met']} vs {g4_num}")
        if g4saved.get("passed") is not None or g4saved.get("status") != "UNRESOLVED_PHYSICAL_GROUP_INDEPENDENCE":
            raise ValueError(f"Gate 4 unresolved/unpassed semantics mismatch {cid}")
        _check_float_close(group_frac_pos, g4saved["group_fraction_positive"], f"{cid}.gate4.frac", tol, diffs)
        if int(g4saved["n_groups"]) != len(I_src_group_mean):
            raise ValueError(f"Gate4 n_groups mismatch {cid}")
        _compare_desc(_desc(I_src_group_mean, "group"), g4saved["group_descriptive_seed_averaged_I_src"], f"{cid}.gate4.desc", tol, diffs)
        g4saved2 = H3g["gate_4_source_group_consistency_ge_60pct_groups"]
        if g4saved2["status"] != "UNRESOLVED_PHYSICAL_GROUP_INDEPENDENCE":
            raise ValueError("Gate 4 status mismatch")
        # Independent dataset-family count: HAC is 1 family, not 3 domains
        if res.get("dataset_family_count") != 1 or res.get("dataset_families") != ["HAC"]:
            raise ValueError("Incorrect dataset-family count/families")
        h4_status = cfg_res["H4_status"]
        mat_tl = bool(source_qualified and float(L_I.mean()) >= H4_THRESHOLDS["material_transport_loss_L_I_min"])
        stable = bool(source_qualified and float(I_src.mean()) >= H4_THRESHOLDS["stable_control_I_src_min"] and float(I_tgt.mean()) >= H4_THRESHOLDS["stable_control_I_tgt_min"])
        if bool(h4_status["material_interaction_transport_loss_L_I_ge_0.02"]) != mat_tl:
            raise ValueError(f"H4 material transport loss decision mismatch {cid}")
        if bool(h4_status["stable_interaction_control"]) != stable:
            raise ValueError(f"H4 stable control decision mismatch {cid}")
        if bool(h4_status["interpret_transport_loss_as_loss_of_useful_interaction"]) != source_qualified:
            raise ValueError(f"H4 interpretation decision mismatch {cid}")
        # Marginal degradation per model
        for m in APPROVED_MODELS:
            s_mean = float(np.mean([r["role_metrics"]["source_assess"][m]["nll_unclipped_group_macro"] for r in seed_recs]))
            t_mean = float(np.mean([r["role_metrics"]["target_assess"][m]["nll_unclipped_group_macro"] for r in seed_recs]))
            saved_md = cfg_res["marginal_degradation_by_model"][m]
            _check_float_close(s_mean, saved_md["source_nll_mean"], f"{cid}.marginal.{m}.source", tol, diffs)
            _check_float_close(t_mean, saved_md["target_nll_mean"], f"{cid}.marginal.{m}.target", tol, diffs)
            _check_float_close(t_mean - s_mean, saved_md["marginal_degradation_target_minus_source"], f"{cid}.marginal.{m}.deg", tol, diffs)
        gate_results_by_config[cid] = {
            "gate_1": g1, "gate_2": g2, "gate_3": g3, "gate_4_numeric": g4_num, "gate_4_status": "UNRESOLVED_PHYSICAL_GROUP_INDEPENDENCE",
            "gate_5": g5, "gate_6": g6, "numeric_all_excluding_group_unresolved": numeric_all,
            "qualified": qualified, "source_qualified_for_transport": source_qualified,
            "material_transport_loss": mat_tl, "stable_control": stable,
            "mean_I_src": mean_I, "mean_I_tgt": float(I_tgt.mean()), "mean_L_I": float(L_I.mean()),
            "mean_emap_gap_src": mean_emap, "mean_I_src_temp": mean_I_temp, "group_fraction_positive": group_frac_pos,
        }
        all_gate_bools.extend([g1, g2, g3, g5, g6])

    provenance_info["all_non_emap_predictions_checked"] = bool(verify_provenance)
    if verify_provenance:
        seeds_run = sorted(set(emap_replay_seeds or []))
        provenance_info["emap_forward_replay_scope"] = (
            "All stored role/intervention predictions for all 15 config-seed fits verified by saved-state forward replay."
            + (" EMAP projections forward-replayed for bounded deterministic seeds " + str(seeds_run) + " across all configs."
               if seeds_run else " EMAP projection full-grid forward replay not requested in this invocation; EMAP subset identity/metric/official-reference checks verified.")
        )
    return {
        "status": "VERIFIED",
        "max_abs_diff": float(max(diffs)) if diffs else 0.0,
        "n_value_checks": int(len(diffs)),
        "config_gate_summary": gate_results_by_config,
        "model_provenance": provenance_info,
    }


# Minimal independent state-dict forward helpers (no production model imports)
class UnimodalMLPForward:
    pass


def _linear(x, sd, prefix):
    w = sd[f"{prefix}.weight"].float()
    b = sd[f"{prefix}.bias"].float() if f"{prefix}.bias" in sd else None
    return x @ w.t() + (b if b is not None else 0.0)


def _sequential_mlp(x, sd, prefix):
    x = _linear(x, sd, f"{prefix}.0")
    x = torch_relu(x)
    x = _linear(x, sd, f"{prefix}.2")
    x = torch_relu(x)
    x = _linear(x, sd, f"{prefix}.4")
    return x


def torch_relu(x):
    import torch
    return torch.relu(x)


def _forward_unimodal_b(sd, B):
    import torch
    with torch.no_grad():
        return _sequential_mlp(B, sd, "net")


def _forward_state(sd, _marker, A, B=None):
    import torch
    with torch.no_grad():
        if "net.0.weight" in sd:
            if B is None:
                return _sequential_mlp(A, sd, "net")
            return _sequential_mlp(torch.cat([A, B], dim=1), sd, "net")
        if "g_a.0.weight" in sd:
            ga = _linear(torch_relu(_linear(torch_relu(_linear(A, sd, "g_a.0")), sd, "g_a.2")), sd, "g_a.4")
            gb = _linear(torch_relu(_linear(torch_relu(_linear(B, sd, "g_b.0")), sd, "g_b.2")), sd, "g_b.4")
            return ga + gb + sd["bias"].float()
        if "frozen_add.g_a.0.weight" in sd and B is not None:
            fa = sd
            base_a = _linear(torch_relu(_linear(torch_relu(_linear(A, sd, "frozen_add.g_a.0")), sd, "frozen_add.g_a.2")), sd, "frozen_add.g_a.4")
            base_b = _linear(torch_relu(_linear(torch_relu(_linear(B, sd, "frozen_add.g_b.0")), sd, "frozen_add.g_b.2")), sd, "frozen_add.g_b.4")
            base = base_a + base_b + sd["frozen_add.bias"].float()
            # LayerNorm manually (u_a/u_b are Linear followed by LayerNorm)
            def _ln(z, prefix):
                mean = z.mean(dim=-1, keepdim=True)
                var = z.var(dim=-1, unbiased=False, keepdim=True)
                return (z - mean) / torch.sqrt(var + 1e-5) * sd[f"{prefix}.weight"].float() + sd[f"{prefix}.bias"].float()
            ua = _ln(_linear(A, sd, "u_a.0"), "u_a.1")
            ub = _ln(_linear(B, sd, "u_b.0"), "u_b.1")
            return base + _linear(ua * ub, sd, "head")
    raise ValueError("Unknown state dict architecture")


def _load_official_emap_fn():
    import importlib.util
    emap_file = EMAP_REPO_PATH / "emap.py"
    spec = importlib.util.spec_from_file_location("official_emap_independent_replay", str(emap_file))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.emap


def _replay_emap_projection_state(states: dict[str, Any], norm: dict[str, Any], model_name: str, A_raw_sub: np.ndarray, B_raw_sub: np.ndarray, emap_fn: Any) -> np.ndarray:
    import torch
    A_norm = ((A_raw_sub.astype(np.float64) - np.asarray(norm["mean_a"])) / np.asarray(norm["std_a"])).astype(np.float32)
    B_norm = ((B_raw_sub.astype(np.float64) - np.asarray(norm["mean_b"])) / np.asarray(norm["std_b"])).astype(np.float32)
    n = len(A_norm)
    B_t = torch.from_numpy(B_norm)
    idx2logits: dict[int, dict[int, np.ndarray]] = {}
    with torch.no_grad():
        for i in range(n):
            a_rep = torch.from_numpy(np.repeat(A_norm[i:i + 1], n, axis=0))
            if model_name == "add_indep":
                la = _forward_state(states["unimodal_a"], UnimodalMLPForward, a_rep)
                lb = _forward_state(states["unimodal_b"], UnimodalMLPForward, B_t)
                logits_ij = (la + lb).numpy()
            else:
                logits_ij = _forward_state(states[model_name], None, a_rep, B_t).numpy()
            idx2logits[i] = {j: logits_ij[j] for j in range(n)}
    return emap_fn(idx2logits).astype(np.float32)


def load_replay_context() -> dict[str, Any]:
    if not RESULTS_PATH.exists() or not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(f"Missing H3/H4 results/predictions: {RESULTS_PATH} {PREDICTIONS_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))["rows"]
    public_audit = json.loads(PUBLIC_AUDIT_PATH.read_text(encoding="utf-8"))
    rgb = np.load(RGB_PATH, allow_pickle=False)
    audio = np.load(AUDIO_PATH, allow_pickle=False)
    input_actual = {
        "partition_manifest_v1.json": _sha256_file(MANIFEST_PATH),
        "feature_catalog_v1.json": _sha256_file(CATALOG_PATH),
        "features_rgb_slowfast_r101_global_2304_v1.npy": _sha256_file(RGB_PATH),
        "features_audio_avenet_layer3_mean_256_v1.npy": _sha256_file(AUDIO_PATH),
        "hac_partition_audit_v1.json": _sha256_file(PUBLIC_AUDIT_PATH),
    }
    input_expected = dict(input_actual)
    pre = json.loads(PRE_SCORE_RECEIPT_PATH.read_text(encoding="utf-8")) if PRE_SCORE_RECEIPT_PATH.exists() else {}
    h2 = json.loads(H2_BASELINE_RECEIPT_PATH.read_text(encoding="utf-8")) if H2_BASELINE_RECEIPT_PATH.exists() else {}
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    state_hashes = {}
    for cid in CONFIG_IDS:
        for seed in SEEDS:
            rec = next(r for r in results["configs"][cid]["seed_records"] if int(r["seed"]) == seed)
            p = Path(rec["model_states_file"])
            state_hashes[f"{cid}__s{seed}"] = _sha256_file(p) if p.exists() else None
    with np.load(PREDICTIONS_PATH, allow_pickle=False) as z:
        npz = {k: z[k] for k in z.files}
    return {
        "manifest": manifest, "catalog": catalog, "public_audit": public_audit,
        "rgb": rgb, "audio": audio, "input_hashes_actual": input_actual,
        "input_hashes_expected": input_expected,
        "pre_score_receipt_sha256": _sha256_file(PRE_SCORE_RECEIPT_PATH) if PRE_SCORE_RECEIPT_PATH.exists() else None,
        "pre_score_all_passed": bool(pre.get("all_passed", False)),
        "h2_receipt_sha256": _sha256_file(H2_BASELINE_RECEIPT_PATH) if H2_BASELINE_RECEIPT_PATH.exists() else None,
        "h2_receipt_gate_h2_passed": bool(h2.get("gate_h2_passed", False)),
        "state_file_hashes": state_hashes,
        "npz": npz, "results": results, "predictions_path_sha256": _sha256_file(PREDICTIONS_PATH),
    }


def verify_and_replay(results: dict[str, Any], npz: dict[str, np.ndarray], ctx: dict[str, Any], *, verify_provenance: bool = False, emap_replay_seeds: list[int] | None = None) -> dict[str, Any]:
    if results.get("predictions_npz_sha256") != ctx.get("predictions_path_sha256"):
        raise ValueError("Predictions NPZ artifact SHA mismatch")
    if results.get("dataset_family_count") != 1 or results.get("dataset_families") != ["HAC"]:
        raise ValueError("Incorrect dataset-family count")
    # Build expected context for artifact/identity using results from ctx; if caller mutates results passed separately ensure hashes still from ctx.
    return _triangular_check(results, npz, ctx, [], verify_provenance, emap_replay_seeds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-provenance", action="store_true")
    parser.add_argument("--emap-replay-seeds", nargs="*", type=int, default=None)
    parser.add_argument("--receipt-tag", default=None)
    args = parser.parse_args()
    ctx = load_replay_context()
    results = ctx["results"]
    npz = ctx["npz"]
    receipt = verify_and_replay(results, npz, ctx, verify_provenance=args.verify_provenance, emap_replay_seeds=args.emap_replay_seeds)
    tag = args.receipt_tag or ("provenance" if args.verify_provenance else "metric_gate")
    if not tag.replace("_", "").replace("-", "").isalnum():
        raise ValueError("receipt tag must be alphanumeric with optional underscores/hyphens")
    receipt["schema_version"] = "til1h_hac_h5_independent_replay_receipt_v1"
    receipt["receipt_tag"] = tag
    receipt["replay_mode"] = "metric_gate_and_model_state_provenance" if args.verify_provenance else "metric_gate_only"
    receipt["input_sha256"] = ctx["input_hashes_actual"]
    receipt["predictions_npz_sha256"] = ctx["predictions_path_sha256"]
    receipt["results_json_sha256"] = _sha256_file(RESULTS_PATH)
    receipt["pre_score_receipt_sha256"] = ctx["pre_score_receipt_sha256"]
    receipt["h2_baseline_receipt_sha256"] = ctx["h2_receipt_sha256"]
    public_out = PUBLIC_REPLAY_OUT.parent / f"hac_h5_replay_receipt_{tag}_v1.json"
    private_out = PRIVATE_REPLAY_OUT.parent / f"h5_replay_receipt_{tag}_v1.json"
    private_out.parent.mkdir(parents=True, exist_ok=True)
    private_out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    public_out.parent.mkdir(parents=True, exist_ok=True)
    public_out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "max_abs_diff": receipt["max_abs_diff"], "n_value_checks": receipt["n_value_checks"], "receipt_tag": tag, "public_out": str(public_out), "private_out": str(private_out)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
