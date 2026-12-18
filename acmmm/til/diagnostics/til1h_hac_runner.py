"""TIL-1H H3/H4: HAC interaction observability qualification and transport assessment (frozen 5-seed protocol)."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar

WORKTREE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from acmmm.til.baselines.models import (
    EMAP_REPO_PATH,
    InteractionMLP,
    JointAdditiveFusion,
    UnimodalMLP,
    count_params,
    match_additive_hidden_dim,
)
from acmmm.til.baselines.models_v2 import FrozenAdditivePlusResidual, fit_and_predict_til_v2, select_group_stratified_subset
from acmmm.til.diagnostics.interventions import (
    apply_class_conditional_repairing,
    apply_class_conditional_repairing_with_donors,
    apply_group_conditioned_repairing,
    apply_group_conditioned_repairing_with_donors,
)
from acmmm.til.diagnostics.til1v_runner import _eval_full, _nll_arrays
from acmmm.til.protocols.schema_v2 import TILDatasetBundleV2

HAC_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-hac")
SPLITS_DIR = HAC_ROOT / "HAC_Splits"
MANIFEST_PATH = HAC_ROOT / "derived/partition_manifest_v1.json"
FEATURE_DIR = HAC_ROOT / "derived/features_v1"
RGB_FEATURES_PATH = FEATURE_DIR / "features_rgb_slowfast_r101_global_2304_v1.npy"
AUDIO_FEATURES_PATH = FEATURE_DIR / "features_audio_avenet_layer3_mean_256_v1.npy"
CATALOG_PATH = FEATURE_DIR / "feature_catalog_v1.json"
PUBLIC_PARTITION_AUDIT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_partition_audit_v1.json")
PRIVATE_RESULTS_DIR = HAC_ROOT / "results"
PRIVATE_PREDICTIONS_PATH = PRIVATE_RESULTS_DIR / "h3h4_predictions_private_v1.npz"
PRIVATE_RECEIPT_PATH = PRIVATE_RESULTS_DIR / "h3h4_results_private_v1.json"
PUBLIC_RESULTS_PATH = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_interaction_results_v1.json")
PRE_SCORE_RECEIPT_PATH = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_h3_pre_score_verification_v1.json")
MODEL_STATES_DIR = PRIVATE_RESULTS_DIR / "model_states_v1"

CONFIG_IDS = (
    "HAC_LODO_AC_TO_HUMAN",
    "HAC_LODO_HC_TO_ANIMAL",
    "HAC_LODO_HA_TO_CARTOON",
)
SEEDS = (0, 1, 2, 3, 4)
APPROVED_MODELS = (
    "unimodal_a",
    "unimodal_b",
    "add_indep",
    "add_joint",
    "add_cap",
    "int_erm",
    "frozen_add_plus_res",
)
UNI_POOL = ("unimodal_a", "unimodal_b")
ADD_POOL = ("add_indep", "add_joint", "add_cap")
ROLE_RECORD_KEYS = ("source_train", "source_select", "source_assess", "target_assess")
INTERVENTION_ROLES = ("source_assess", "target_assess")
CC_SEED_OFFSET = 3000
GC_SEED_OFFSET = 4000
FROZEN_SHA256 = {
    "partition_manifest_v1.json": "4972aa5efce85b19a2798ea59043e62ccaca1a3f4c02fc58b51710811ab35197",
    "hac_partition_audit_v1.json": "8fdd23c2ad6d6a288f8585dc8d323d7ca0bac5930d5e5808fb41de182b1ddb97",
    "feature_catalog_v1.json": "db8f7852550bd65226901196efd2f0c0540376593347597670869893e26505c8",
    "features_rgb_slowfast_r101_global_2304_v1.npy": "61f334ef99e07a21b24c25b2a8ab332b76a38fe3abede9e50290e810df487edf",
    "features_audio_avenet_layer3_mean_256_v1.npy": "51c3a4d6b03cf7965cbd875c41bdfbbfb16f89024a77b413fd262e6b685d2d78",
}
HYPERPARAMS = {"hidden_dim": 64, "epochs": 80, "lr": 1e-3, "weight_decay": 1e-3, "capacity_tol": 0.05}
N_CLASSES = 7
H3_GATE_THRESHOLDS = {
    "mean_source_I_src_min": 0.02,
    "positive_source_seeds_min_count": 4,
    "positive_source_group_fraction_min": 0.60,
    "mean_source_emap_gap_min": 0.02,
    "source_temperature_scaled_I_src_positive": 0.0,
}
H4_THRESHOLDS = {"material_transport_loss_L_I_min": 0.02, "stable_control_I_src_min": 0.02, "stable_control_I_tgt_min": 0.02}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strip_arrays(metrics: dict[str, Any]) -> dict[str, float]:
    return {
        k: float(v) for k, v in metrics.items()
        if not isinstance(v, (np.ndarray, list, tuple, dict)) and k not in ("clip_obs", "unclip_obs", "brier_obs")
    }


def _metrics(logits: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict[str, float]:
    return _strip_arrays(_eval_full(logits, y, g, N_CLASSES))


def _nll_obs(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    _, unclip = _nll_arrays(logits, y)
    return unclip


def _fit_temperature_full(logits_sel: np.ndarray, y_sel: np.ndarray) -> dict[str, Any]:
    def obj(log_t: float) -> float:
        _, unclip = _nll_arrays(logits_sel / np.exp(log_t), y_sel)
        return float(np.mean(unclip))

    res = minimize_scalar(obj, bounds=(-3.0, 3.0), method="bounded")
    log_t = float(res.x)
    T = float(np.exp(log_t))
    obj_opt = float(res.fun)
    obj_1 = obj(0.0)
    obj_lo = obj(-3.0)
    obj_hi = obj(3.0)
    return {
        "temperature": T,
        "log_temperature": log_t,
        "objective_opt_unclipped_micro": obj_opt,
        "objective_at_T_1": obj_1,
        "objective_at_logT_-3": obj_lo,
        "objective_at_logT_3": obj_hi,
        "boundary_hit_abs_logT_ge_2.99": bool(abs(log_t) >= 2.99),
        "near_flat_objective_lt_1e-4": bool(max(obj_lo, obj_hi) - obj_opt < 1e-4),
        "bounds_logT": [-3.0, 3.0],
    }


def _ece_15(logits: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - np.max(x, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def _per_class_metrics(logits: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    obs = _nll_obs(logits, y)
    pred = np.argmax(logits, axis=1)
    out = {}
    for c in range(N_CLASSES):
        mask = y == c
        n_c = int(np.sum(mask))
        if n_c:
            out[str(c)] = {
                "n": n_c,
                "recall_accuracy": float(np.mean(pred[mask] == c)),
                "nll_unclipped_micro": float(np.mean(obs[mask])),
            }
        else:
            out[str(c)] = {"n": 0, "recall_accuracy": None, "nll_unclipped_micro": None}
    return out


def _descriptive_stats(values: np.ndarray, unit: str) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(len(arr))
    if n == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Invalid values for descriptive stats")
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    return {
        "unit": unit,
        "n": n,
        "mean": float(arr.mean()),
        "sd": sd,
        "se": float(sd / np.sqrt(n)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "median": float(np.median(arr)),
        "wins_pos": int(np.sum(arr > 0.0)),
        "frac_pos": float(np.mean(arr > 0.0)),
    }


def _group_pair_record(
    nll_a: np.ndarray,
    nll_b: np.ndarray,
    g: np.ndarray,
    per_seed_vectors: list[np.ndarray],
    group_ids: list[str],
) -> dict[str, Any]:
    arr = np.stack(per_seed_vectors, axis=0)  # [n_seeds, n_groups]
    per_grp_seed_mean = arr.mean(axis=0)
    seed_vals = arr.mean(axis=1)
    return {
        "n_groups": len(group_ids),
        "group_ids": group_ids,
        "per_seed_per_group_mean": [[float(x) for x in row] for row in arr],
        "per_group_seed_mean": [float(x) for x in per_grp_seed_mean],
        "group_level_descriptive": _descriptive_stats(per_grp_seed_mean, "group"),
        "seed_level_values": [float(x) for x in seed_vals],
        "seed_level_descriptive": _descriptive_stats(seed_vals, "seed"),
    }


def _verify_donor_and_intervention(
    bundle_before: TILDatasetBundleV2,
    bundle_after: TILDatasetBundleV2,
    donor: np.ndarray,
    receipt: dict[str, Any],
    role: str,
    mode: str,
) -> dict[str, Any]:
    role_mask_before = bundle_before.split_role == role
    role_mask_after = bundle_after.split_role == role
    role_idx = np.where(role_mask_before)[0]
    n_total = len(bundle_before.sample_id)
    donor_ok_shape = donor.shape == (n_total,)
    donor_global_perm = bool(np.array_equal(np.sort(donor), np.arange(n_total, dtype=np.int64)))
    donor_role_closed = bool(np.all(np.isin(donor[role_idx], role_idx)))
    donor_identity_outside_role = bool(np.all(donor[~role_mask_before] == np.arange(n_total)[~role_mask_before]))
    # Stratum invariance
    y = bundle_before.target
    env = bundle_before.environment_id
    grp = bundle_before.group_id
    class_ok = bool(np.array_equal(y[donor], y))
    env_ok = bool(np.array_equal(env[donor], env))
    group_ok = bool(np.array_equal(grp[donor], grp)) if mode == "gc" else None
    # Repaired predictions equal original indexed by donor for role rows
    exact_repaired_matches_donor = bool(
        np.array_equal(bundle_after.modality_b[role_idx], bundle_before.modality_b[donor[role_idx]])
    )
    # Empirical multiset/row-hash marginal preservation within role
    hashes_before = sorted(_sha256_bytes(bundle_before.modality_b[i].tobytes()) for i in role_idx)
    hashes_after = sorted(_sha256_bytes(bundle_after.modality_b[i].tobytes()) for i in role_idx)
    exact_marginal_preservation = bool(hashes_before == hashes_after)
    changed = int(np.sum(donor[role_idx] != role_idx))
    return {
        "role": role,
        "mode": mode,
        "donor_shape": list(donor.shape),
        "donor_is_global_permutation": donor_global_perm,
        "donor_role_closed": donor_role_closed,
        "donor_identity_outside_role": donor_identity_outside_role,
        "class_invariance": class_ok,
        "environment_invariance": env_ok,
        "group_invariance": group_ok,
        "repaired_matches_donor_assignment": exact_repaired_matches_donor,
        "exact_empirical_marginal_multiset_preservation": exact_marginal_preservation,
        "changed_pair_count": changed,
        "changed_pair_fraction": float(changed / max(len(role_idx), 1)),
        "receipt": receipt,
        "all_verified": bool(
            donor_ok_shape and donor_global_perm and donor_role_closed and donor_identity_outside_role
            and class_ok and env_ok and (group_ok is not False) and exact_repaired_matches_donor
            and exact_marginal_preservation
        ),
    }


def load_all_bundles() -> tuple[dict[str, TILDatasetBundleV2], dict[str, dict[str, np.ndarray]]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))["rows"]
    rgb = np.load(RGB_FEATURES_PATH, allow_pickle=False)
    audio = np.load(AUDIO_FEATURES_PATH, allow_pickle=False)
    if rgb.shape != (3357, 2304) or audio.shape != (3357, 256) or rgb.dtype != np.float32 or audio.dtype != np.float32:
        raise ValueError(f"Unexpected feature arrays {rgb.shape} {rgb.dtype} {audio.shape} {audio.dtype}")
    cat_by_sid = {r["sample_id"]: (i, r) for i, r in enumerate(catalog)}
    bundles: dict[str, TILDatasetBundleV2] = {}
    role_indices: dict[str, dict[str, np.ndarray]] = {}
    for cid in CONFIG_IDS:
        cfg = manifest["configs"][cid]
        records = cfg["records"]
        n = len(records)
        a = np.zeros((n, rgb.shape[1]), dtype=np.float32)
        b = np.zeros((n, audio.shape[1]), dtype=np.float32)
        sids, gids, envs, y, roles= [], [], [], [], []
        for i, rec in enumerate(records):
            sid = rec["sample_id"]
            if sid not in cat_by_sid:
                raise KeyError(f"Manifest sample missing catalog: {sid}")
            row_idx, row = cat_by_sid[sid]
            if row["domain"] != rec["domain"] or row["raw_filename"] != rec["raw_filename"] or int(row["label"]) != int(rec["label"]):
                raise ValueError(f"Feature-to-label identity mismatch {sid}")
            if row["extraction_status"] != "ok":
                raise ValueError(f"Failed feature status for {sid}")
            a[i] = rgb[row_idx]
            b[i] = audio[row_idx]
            sids.append(sid); gids.append(rec["group_id"]); envs.append(rec["domain"])
            y.append(int(rec["label"])); roles.append(rec["split_role"])
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            raise ValueError(f"Non-finite features for {cid}")
        bundle = TILDatasetBundleV2(
            dataset_id=cid,
            sample_id=np.asarray(sids, dtype=str),
            group_id=np.asarray(gids, dtype=str),
            environment_id=np.asarray(envs, dtype=str),
            modality_a=a,
            modality_b=b,
            target=np.asarray(y, dtype=np.int64),
            split_role=np.asarray(roles, dtype=str),
            observation_provenance="TIL-1H HAC frozen primary features v1 (RGB SlowFast 2304-D + Audio AVENet 256-D)",
            n_classes=N_CLASSES,
        )
        bundles[cid] = bundle
        role_indices[cid] = {r: bundle.role_indices(r) for r in ROLE_RECORD_KEYS}
    return bundles, role_indices


def run_pre_score_verification() -> dict[str, Any]:
    t0 = time.time()
    checks: dict[str, bool] = {}
    receipt: dict[str, Any] = {"schema_version": "til1h_hac_h3_pre_score_verification_v1"}
    # 1. Frozen hashes
    file_hashes = {}
    for name, exp in FROZEN_SHA256.items():
        if name == "partition_manifest_v1.json":
            p = MANIFEST_PATH
        elif name == "hac_partition_audit_v1.json":
            p = PUBLIC_PARTITION_AUDIT
        elif name == "feature_catalog_v1.json":
            p = CATALOG_PATH
        elif name.startswith("features_rgb"):
            p = RGB_FEATURES_PATH
        else:
            p = AUDIO_FEATURES_PATH
        got = _sha256_file(p)
        file_hashes[name] = {"path": str(p), "sha256": got, "expected_sha256": exp, "matches": got == exp}
        checks[f"hash_{name}"] = bool(got == exp)
    receipt["frozen_file_hashes"] = file_hashes

    bundles, role_indices = load_all_bundles()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    public_audit = json.loads(PUBLIC_PARTITION_AUDIT.read_text(encoding="utf-8"))
    catalog_rows = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))["rows"]
    checks["catalog_count_3357_unique"] = bool(len(catalog_rows) == 3357 and len({r["sample_id"] for r in catalog_rows}) == 3357 and all(r["extraction_status"] == "ok" for r in catalog_rows))
    checks["manifest_config_set_exact"] = bool(set(manifest["configs"].keys()) == set(CONFIG_IDS))

    per_config = {}
    for cid in CONFIG_IDS:
        b = bundles[cid]
        ri = role_indices[cid]
        audit_cfg = public_audit["configs"][cid]
        cfg_checks: dict[str, bool] = {}
        # Unique global sample IDs and proper features
        cfg_checks["unique_sample_ids"] = bool(len(set(b.sample_id.tolist())) == len(b.sample_id))
        cfg_checks["finite_features"] = bool(np.all(np.isfinite(b.modality_a)) and np.all(np.isfinite(b.modality_b)))
        cfg_checks["shapes"] = bool(b.modality_a.shape[1] == 2304 and b.modality_b.shape[1] == 256)
        cfg_checks["class_indices_0_6"] = bool(int(b.target.min()) == 0 and int(b.target.max()) == 6 and len(set(b.target.tolist())) == 7)
        # Role counts/group counts/labels vs public audit and freeze
        role_sets = {}
        role_counts = {}
        role_group_counts = {}
        role_label_counts = {}
        for role in ROLE_RECORD_KEYS:
            idx = ri[role]
            role_sets[role] = set(b.group_id[idx].tolist())
            role_counts[role] = int(len(idx))
            role_group_counts[role] = int(len(role_sets[role]))
            role_label_counts[role] = {str(c): int(np.sum(b.target[idx] == c)) for c in range(N_CLASSES)}
            cfg_checks[f"role_{role}_count_matches_audit"] = bool(role_counts[role] == int(audit_cfg["role_sample_counts"][role]))
            cfg_checks[f"role_{role}_groups_match_audit"] = bool(role_group_counts[role] == int(audit_cfg["role_group_counts"][role]))
            cfg_checks[f"role_{role}_labels_match_audit"] = bool(role_label_counts[role] == {str(k): int(v) for k, v in audit_cfg["role_label_counts"][role].items()})
            cfg_checks[f"role_{role}_all7_classes"] = bool(len(set(b.target[idx].tolist())) == 7)
        # Role group disjointness (all pairs)
        roles = list(ROLE_RECORD_KEYS)
        for i in range(len(roles)):
            for j in range(i + 1, len(roles)):
                cfg_checks[f"group_disjoint_{roles[i]}_{roles[j]}"] = bool(len(role_sets[roles[i]] & role_sets[roles[j]]) == 0)
        # No role sample_id duplicate across roles
        all_role_sids = [sid for role in roles for sid in b.sample_id[ri[role]].tolist()]
        cfg_checks["no_sample_id_role_overlap"] = bool(len(all_role_sids) == len(set(all_role_sids)))
        # Target train never used: target domain rows only official_split test (manifest records have no role for target train)
        target_dom = manifest["configs"][cid]["target_domain"]
        # Manifest records store no official_split field; verify in private manifest all target-domain records belong to test by rechecking csv + exclusion semantics
        target_sids = b.sample_id[ri["target_assess"]].tolist()
        target_csv_test = {f"HAC::{target_dom}::{r[0]}" for r in __import__("csv").reader(open(SPLITS_DIR / f"HAC_test_only_{target_dom}.csv"))}
        cfg_checks["target_assess_is_official_test_only"] = bool(set(target_sids) <= target_csv_test and len(target_sids) == len(target_csv_test))
        cfg_checks["source_only_normalization_implementation_present"] = bool("ma, sa = a_tr.mean" in (WORKTREE / "acmmm/til/baselines/models_v2.py").read_text())
        per_config[cid] = {
            "role_sample_counts": role_counts,
            "role_group_counts": role_group_counts,
            "role_label_counts": role_label_counts,
            "target_domain": target_dom,
            "checks": cfg_checks,
        }
        checks.update({f"{cid}__{k}": bool(v) for k, v in cfg_checks.items()})

    # 2. Real architecture/capacity feasibility and frozen optimizer/hyperparam settings
    d_a, d_b = 2304, 256
    counts = {
        "unimodal_a": count_params(UnimodalMLP(d_a, HYPERPARAMS["hidden_dim"], N_CLASSES)),
        "unimodal_b": count_params(UnimodalMLP(d_b, HYPERPARAMS["hidden_dim"], N_CLASSES)),
        "int_erm": count_params(InteractionMLP(d_a, d_b, HYPERPARAMS["hidden_dim"], N_CLASSES)),
        "add_joint": count_params(JointAdditiveFusion(d_a, d_b, HYPERPARAMS["hidden_dim"], N_CLASSES)),
    }
    cap_h = match_additive_hidden_dim(d_a, d_b, N_CLASSES, counts["int_erm"])
    add_cap_params = count_params(JointAdditiveFusion(d_a, d_b, cap_h, N_CLASSES))
    rel = abs(add_cap_params - counts["int_erm"]) / counts["int_erm"]
    counts["add_cap"] = add_cap_params
    counts["add_cap_hidden_dim"] = cap_h
    counts["add_cap_relative_param_diff"] = rel
    counts["add_indep"] = counts["unimodal_a"] + counts["unimodal_b"]
    # frozen_add_plus_res param count includes frozen add_cap + residual
    counts["frozen_add_plus_res"] = add_cap_params + count_params(FrozenAdditivePlusResidual(JointAdditiveFusion(d_a, d_b, cap_h, N_CLASSES), d_a, d_b, N_CLASSES, rank=16)) - add_cap_params
    checks["capacity_tol_le_0.05"] = bool(rel <= HYPERPARAMS["capacity_tol"])
    receipt["real_model_param_counts"] = counts
    receipt["hyperparameters"] = HYPERPARAMS
    models_src = (WORKTREE / "acmmm/til/baselines/models_v2.py").read_text()
    checks["seed_manual_seeding_present"] = bool(models_src.count("torch.manual_seed(seed)") >= 6)
    checks["source_train_only_normalization_code"] = bool("a_tr.mean" in models_src and "b_tr.mean" in models_src and "a_tgt_ass.mean" not in models_src and "b_tgt_ass.mean" not in models_src)
    receipt["model_source_sha256"] = {
        "models_v2.py": _sha256_file(WORKTREE / "acmmm/til/baselines/models_v2.py"),
        "models.py": _sha256_file(WORKTREE / "acmmm/til/baselines/models.py"),
        "interventions.py": _sha256_file(WORKTREE / "acmmm/til/diagnostics/interventions.py"),
    }

    # 3. Tiny synthetic source-only normalization / no-target-leakage functional check
    n_tr, n_sel, n_sa_j, n_ta_j = 80, 30, 30, 30
    def _tiny_bundle(tgt_a_shift: float):
        rng = np.random.default_rng(12345)
        roles = np.asarray(["source_train"] * n_tr + ["source_select"] * n_sel + ["source_assess"] * n_sa_j + ["target_assess"] * n_ta_j)
        gids = np.asarray([f"tr{i//10}" for i in range(n_tr)] + [f"se{i//10}" for i in range(n_sel)] + [f"sa{i//10}" for i in range(n_sa_j)] + [f"ta{i//10}" for i in range(n_ta_j)])
        envs = np.asarray(["src"] * (n_tr + n_sel + n_sa_j) + ["tgt"] * n_ta_j)
        a = rng.normal(size=(len(roles), 4)).astype(np.float32)
        b = rng.normal(size=(len(roles), 4)).astype(np.float32)
        a[-n_ta_j:] += tgt_a_shift
        y = rng.integers(0, 2, size=len(roles)).astype(np.int64)
        sids = np.asarray([f"tiny::{i}" for i in range(len(roles))])
        return TILDatasetBundleV2("tiny", sids, gids, envs, a, b, y, roles, "pre-score source-only normalization check", 2)
    r1 = fit_and_predict_til_v2(_tiny_bundle(0.0), hidden_dim=8, seed=0, epochs=2, lr=1e-3, weight_decay=1e-3, run_emap=False, return_model_states=True)
    r2 = fit_and_predict_til_v2(_tiny_bundle(100.0), hidden_dim=8, seed=0, epochs=2, lr=1e-3, weight_decay=1e-3, run_emap=False, return_model_states=True)
    norm_keys = ("mean_a", "std_a", "mean_b", "std_b")
    norm_identical = all(np.array_equal(r1["normalization_stats"][k], r2["normalization_stats"][k]) for k in norm_keys)
    states_identical = all(
        all(torch.equal(r1["model_states"][m][k], r2["model_states"][m][k]) for k in r1["model_states"][m])
        for m in r1["model_states"]
    )
    checks["source_select_predictions_independent_of_target_features"] = bool(np.array_equal(r1["preds"]["int_erm"]["source_select"], r2["preds"]["int_erm"]["source_select"]))
    checks["normalization_stats_independent_of_target_features"] = bool(norm_identical)
    checks["trained_model_states_independent_of_target_features"] = bool(states_identical)
    receipt["source_only_tiny_check"] = {
        "normalization_identical": bool(norm_identical), "states_identical": bool(states_identical),
        "source_select_preds_identical": bool(np.array_equal(r1["preds"]["int_erm"]["source_select"], r2["preds"]["int_erm"]["source_select"])),
        "loss_only_diagnostic_changed_with_target_shift": bool(not np.array_equal(r1["preds"]["int_erm"]["target_assess"], r2["preds"]["int_erm"]["target_assess"])),
    }

    # 4. Intervention wrapper equivalence and donor properties on tiny bundle
    tb = _tiny_bundle(0.0)
    rolc = apply_class_conditional_repairing(tb, seed=CC_SEED_OFFSET + 0, roles=("source_assess",))
    rolc_d = apply_class_conditional_repairing_with_donors(tb, seed=CC_SEED_OFFSET + 0, roles=("source_assess",))
    rolg = apply_group_conditioned_repairing(tb, seed=GC_SEED_OFFSET + 0, roles=("source_assess",))
    rolg_d = apply_group_conditioned_repairing_with_donors(tb, seed=GC_SEED_OFFSET + 0, roles=("source_assess",))
    checks["cc_donor_wrapper_matches_original_function"] = bool(np.array_equal(rolc[0].modality_b, rolc_d[0].modality_b))
    checks["gc_donor_wrapper_matches_original_function"] = bool(np.array_equal(rolg[0].modality_b, rolg_d[0].modality_b))
    ver_cc = _verify_donor_and_intervention(tb, rolc_d[0], rolc_d[2], rolc_d[1], "source_assess", "cc")
    ver_gc = _verify_donor_and_intervention(tb, rolg_d[0], rolg_d[2], rolg_d[1], "source_assess", "gc")
    checks["cc_donor_properties"] = ver_cc["all_verified"]
    checks["gc_donor_properties"] = ver_gc["all_verified"]

    # 5. EMAP official reference presence/hash
    emap_file = EMAP_REPO_PATH / "emap.py"
    receipt["emap_reference"] = {
        "path": str(emap_file), "exists": emap_file.exists(),
        "sha256": _sha256_file(emap_file) if emap_file.exists() else None,
    }
    checks["emap_reference_exists"] = bool(emap_file.exists())

    checks_all = bool(all(bool(v) for v in checks.values()))
    receipt["checks"] = {k: bool(v) for k, v in checks.items()}
    receipt["n_checks"] = len(checks)
    receipt["all_passed"] = checks_all
    receipt["per_config"] = per_config
    receipt["elapsed_seconds"] = float(time.time() - t0)
    PRE_SCORE_RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    PRE_SCORE_RECEIPT_PATH.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    if not checks_all:
        failed = [k for k, v in checks.items() if not v]
        raise RuntimeError(f"Pre-score verification failed checks: {failed[:20]}")
    return receipt


def _process_config_seed(
    cid: str,
    seed: int,
    bundle: TILDatasetBundleV2,
    ri: dict[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fit frozen 7-family suite on one config/seed; compute all metrics/diagnostics; return JSON rec + arrays."""
    y_all = bundle.target
    g_all = bundle.group_id
    sa_idx, ta_idx, sel_idx = ri["source_assess"], ri["target_assess"], ri["source_select"]
    y_sa, g_sa = y_all[sa_idx], g_all[sa_idx]
    y_ta, g_ta = y_all[ta_idx], g_all[ta_idx]
    y_sel, g_sel = y_all[sel_idx], g_all[sel_idx]

    # Dependence interventions for both roles (fixed seeds) + exact donor arrays
    extra_eval: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    intervention_meta: dict[str, Any] = {}
    npz: dict[str, np.ndarray] = {}
    repaired_bundles: dict[str, TILDatasetBundleV2] = {}
    for role, r_idx in (("source_assess", sa_idx), ("target_assess", ta_idx)):
        cc_b, cc_rec, cc_donor = apply_class_conditional_repairing_with_donors(
            bundle, seed=CC_SEED_OFFSET + seed, roles=(role,)
        )
        gc_b, gc_rec, gc_donor = apply_group_conditioned_repairing_with_donors(
            bundle, seed=GC_SEED_OFFSET + seed, roles=(role,)
        )
        v_cc = _verify_donor_and_intervention(bundle, cc_b, cc_donor, cc_rec, role, "cc")
        v_gc = _verify_donor_and_intervention(bundle, gc_b, gc_donor, gc_rec, role, "gc")
        if not (v_cc["all_verified"] and v_gc["all_verified"]):
            raise RuntimeError(f"Intervention donor verification failed in {cid} s{seed} {role}: {v_cc}, {v_gc}")
        intervention_meta[role] = {
            "class_conditional": v_cc,
            "group_conditional": v_gc,
            "cc_seed": CC_SEED_OFFSET + seed,
            "gc_seed": GC_SEED_OFFSET + seed,
        }
        extra_eval[f"{role}_cc"] = (bundle.modality_a[r_idx], cc_b.modality_b[r_idx])
        extra_eval[f"{role}_gc"] = (bundle.modality_a[r_idx], gc_b.modality_b[r_idx])
        npz[f"{cid}__s{seed}__{role}_cc_donor"] = np.asarray(cc_donor, dtype=np.int64)
        npz[f"{cid}__s{seed}__{role}_gc_donor"] = np.asarray(gc_donor, dtype=np.int64)
        repaired_bundles[role] = cc_b

    t0 = time.time()
    res = fit_and_predict_til_v2(
        bundle,
        hidden_dim=HYPERPARAMS["hidden_dim"],
        seed=seed,
        epochs=HYPERPARAMS["epochs"],
        lr=HYPERPARAMS["lr"],
        weight_decay=HYPERPARAMS["weight_decay"],
        capacity_tol=HYPERPARAMS["capacity_tol"],
        run_emap=True,
        extra_eval=extra_eval,
        return_model_states=True,
    )
    fit_seconds = time.time() - t0
    preds_all = res["preds"]
    if not all(m in preds_all for m in APPROVED_MODELS):
        raise RuntimeError(f"Missing approved model predictions in {cid} s{seed}")

    # Persist per-seed predictions in NPZ and verify finite/shape correctness
    obs_keys = {
        "source_select": ("source_select", y_sel, g_sel),
        "source_assess": ("source_assess", y_sa, g_sa),
        "target_assess": ("target_assess", y_ta, g_ta),
        "source_assess_cc": ("source_assess_cc", y_sa, g_sa),
        "source_assess_gc": ("source_assess_gc", y_sa, g_sa),
        "target_assess_cc": ("target_assess_cc", y_ta, g_ta),
        "target_assess_gc": ("target_assess_gc", y_ta, g_ta),
    }
    role_metrics: dict[str, dict[str, Any]] = {}
    for role_label, (pred_key, y_r, g_r) in obs_keys.items():
        role_metrics[role_label] = {}
        for m in APPROVED_MODELS:
            logits = np.asarray(preds_all[m][pred_key], dtype=np.float32)
            if logits.ndim != 2 or logits.shape != (len(y_r), N_CLASSES):
                raise RuntimeError(f"Bad prediction shape {cid} s{seed} {role_label} {m}: {logits.shape}")
            if not np.all(np.isfinite(logits)):
                raise RuntimeError(f"Non-finite predictions {cid} s{seed} {role_label} {m}")
            npz[f"{cid}__s{seed}__{role_label}__{m}"] = logits
            role_metrics[role_label][m] = _metrics(logits, y_r, g_r)

    # Unimodal-A exact invariance under B interventions
    uni_invariance = {}
    for role_key, cc_key, gc_key in (
        ("source_assess", "source_assess_cc", "source_assess_gc"),
        ("target_assess", "target_assess_cc", "target_assess_gc"),
    ):
        base = npz[f"{cid}__s{seed}__{role_key}__unimodal_a"]
        for rep_key in (cc_key, gc_key):
            rep = npz[f"{cid}__s{seed}__{rep_key}__unimodal_a"]
            if not np.array_equal(base, rep):
                raise RuntimeError(f"unimodal_a logits changed under intervention {cid} s{seed} {rep_key}")
            uni_invariance[f"{rep_key}__vs__{role_key}_max_abs_diff"] = 0.0

    # Comparator selection source_select only
    sel_nll = {m: role_metrics["source_select"][m]["nll_unclipped_group_macro"] for m in APPROVED_MODELS}
    selected_uni = min(UNI_POOL, key=lambda m: sel_nll[m])
    selected_add = min(ADD_POOL, key=lambda m: sel_nll[m])

    # Temperature fit per approved model source_select only
    temperatures: dict[str, Any] = {}
    for m in APPROVED_MODELS:
        tinfo = _fit_temperature_full(preds_all[m]["source_select"], y_sel)
        temps = tinfo["temperature"]
        m_sa_t = _metrics(preds_all[m]["source_assess"] / temps, y_sa, g_sa)
        m_ta_t = _metrics(preds_all[m]["target_assess"] / temps, y_ta, g_ta)
        tinfo["metrics"] = {"source_assess_temp": m_sa_t, "target_assess_temp": m_ta_t}
        temperatures[m] = tinfo

    # Risks/decompositions
    def risks_from_metrics(metrics_role: dict[str, dict[str, float]], key: str = "nll_unclipped_group_macro") -> dict[str, float]:
        return {m: float(metrics_role[m][key]) for m in APPROVED_MODELS}

    sa_risks = risks_from_metrics(role_metrics["source_assess"])
    ta_risks = risks_from_metrics(role_metrics["target_assess"])
    decomp = {
        "source_assess": {
            "f_uni_selected": selected_uni,
            "f_add_selected": selected_add,
            "f_int": "int_erm",
            "R_uni": sa_risks[selected_uni],
            "R_add": sa_risks[selected_add],
            "R_int": sa_risks["int_erm"],
            "U": float(sa_risks[selected_uni] - sa_risks[selected_add]),
            "I": float(sa_risks[selected_add] - sa_risks["int_erm"]),
            "M": float(sa_risks[selected_uni] - sa_risks["int_erm"]),
        },
        "target_assess": {
            "f_uni_selected": selected_uni,
            "f_add_selected": selected_add,
            "f_int": "int_erm",
            "R_uni": ta_risks[selected_uni],
            "R_add": ta_risks[selected_add],
            "R_int": ta_risks["int_erm"],
            "U": float(ta_risks[selected_uni] - ta_risks[selected_add]),
            "I": float(ta_risks[selected_add] - ta_risks["int_erm"]),
            "M": float(ta_risks[selected_uni] - ta_risks["int_erm"]),
        },
    }
    for env_key in ("source_assess", "target_assess"):
        dd = decomp[env_key]
        if abs(dd["M"] - (dd["U"] + dd["I"])) > 1e-12:
            raise RuntimeError(f"Identity M=U+I violated {cid} s{seed} {env_key}")
    decomp["L_I"] = float(decomp["source_assess"]["I"] - decomp["target_assess"]["I"])

    # Temperature-scaled decomposition
    sa_temp_metrics = {m: temperatures[m]["metrics"]["source_assess_temp"] for m in APPROVED_MODELS}
    ta_temp_metrics = {m: temperatures[m]["metrics"]["target_assess_temp"] for m in APPROVED_MODELS}
    temp_decomp = {
        "source_assess": {
            "U_temp": float(sa_temp_metrics[selected_uni]["nll_unclipped_group_macro"] - sa_temp_metrics[selected_add]["nll_unclipped_group_macro"]),
            "I_temp": float(sa_temp_metrics[selected_add]["nll_unclipped_group_macro"] - sa_temp_metrics["int_erm"]["nll_unclipped_group_macro"]),
            "M_temp": float(sa_temp_metrics[selected_uni]["nll_unclipped_group_macro"] - sa_temp_metrics["int_erm"]["nll_unclipped_group_macro"]),
        },
        "target_assess": {
            "U_temp": float(ta_temp_metrics[selected_uni]["nll_unclipped_group_macro"] - ta_temp_metrics[selected_add]["nll_unclipped_group_macro"]),
            "I_temp": float(ta_temp_metrics[selected_add]["nll_unclipped_group_macro"] - ta_temp_metrics["int_erm"]["nll_unclipped_group_macro"]),
            "M_temp": float(ta_temp_metrics[selected_uni]["nll_unclipped_group_macro"] - ta_temp_metrics["int_erm"]["nll_unclipped_group_macro"]),
        },
    }
    temp_decomp["L_I_temp"] = float(temp_decomp["source_assess"]["I_temp"] - temp_decomp["target_assess"]["I_temp"])

    # EMAP diagnostic on identical deterministic subsets
    emap = res["emap"]
    src_sub = np.asarray(emap["source_sub_idx"], dtype=np.int64)
    tgt_sub = np.asarray(emap["target_sub_idx"], dtype=np.int64)
    exp_src_sub = select_group_stratified_subset(g_sa, max_n=300, seed=seed)
    exp_tgt_sub = select_group_stratified_subset(g_ta, max_n=300, seed=seed)
    if not np.array_equal(src_sub, exp_src_sub) or not np.array_equal(tgt_sub, exp_tgt_sub):
        raise RuntimeError(f"EMAP subset deterministic mismatch {cid} s{seed}")
    if len(set(src_sub.tolist())) != len(src_sub) or len(set(tgt_sub.tolist())) != len(tgt_sub):
        raise RuntimeError(f"EMAP subset duplicate indices {cid} s{seed}")
    if int(src_sub.min()) < 0 or int(src_sub.max()) >= len(y_sa) or int(tgt_sub.min()) < 0 or int(tgt_sub.max()) >= len(y_ta):
        raise RuntimeError(f"EMAP subset out of range {cid} s{seed}")
    emap_out = {}
    for env_key, sub_idx, y_r, g_r, orig_key, emap_key in (
        ("source_assess", src_sub, y_sa, g_sa, "source_assess", "source_emap_int_erm"),
        ("target_assess", tgt_sub, y_ta, g_ta, "target_assess", "target_emap_int_erm"),
    ):
        proj = np.asarray(emap[emap_key], dtype=np.float32)
        orig_sub = np.asarray(preds_all["int_erm"][orig_key][sub_idx], dtype=np.float32)
        if proj.shape != (len(sub_idx), N_CLASSES) or not np.all(np.isfinite(proj)):
            raise RuntimeError(f"Invalid EMAP proj shape/finite {cid} s{seed} {env_key}")
        if not np.all(np.isfinite(orig_sub)):
            raise RuntimeError(f"Non-finite EMAP original subset {cid} s{seed} {env_key}")
        m_proj = _metrics(proj, y_r[sub_idx], g_r[sub_idx])
        m_orig = _metrics(orig_sub, y_r[sub_idx], g_r[sub_idx])
        npz[f"{cid}__s{seed}__emap__{env_key}__projected_int_erm"] = proj
        npz[f"{cid}__s{seed}__emap__{env_key}__original_int_erm_subset"] = orig_sub
        emap_out[env_key] = {
            "subset_indices": [int(x) for x in sub_idx.tolist()],
            "n_subset": int(len(sub_idx)),
            "original_int_erm_metrics_subset": m_orig,
            "projected_int_erm_metrics_subset": m_proj,
            "emap_gap_unclipped_group_macro": float(m_proj["nll_unclipped_group_macro"] - m_orig["nll_unclipped_group_macro"]),
            "exact_identical_subset": True,
        }
    if "source_emap_add_cap" in emap:
        src_proj_add = np.asarray(emap["source_emap_add_cap"], dtype=np.float32)
        npz[f"{cid}__s{seed}__emap__source_assess__projected_add_cap"] = src_proj_add
        orig_sub_add = np.asarray(preds_all["add_cap"]["source_assess"][src_sub], dtype=np.float32)
        npz[f"{cid}__s{seed}__emap__source_assess__original_add_cap_subset"] = orig_sub_add
        m_proj_add = _metrics(src_proj_add, y_sa[src_sub], g_sa[src_sub])
        m_orig_add = _metrics(orig_sub_add, y_sa[src_sub], g_sa[src_sub])
        emap_out["source_assess"]["add_cap_emap_gap_unclipped_group_macro"] = float(m_proj_add["nll_unclipped_group_macro"] - m_orig_add["nll_unclipped_group_macro"])
    npz[f"{cid}__s{seed}__emap__source_sub_idx"] = src_sub
    npz[f"{cid}__s{seed}__emap__target_sub_idx"] = tgt_sub

    # ECE calibration diagnostics for selected predictors
    ece = {}
    for env_key, y_r, role_key in (("source_assess", y_sa, "source_assess"), ("target_assess", y_ta, "target_assess")):
        ece[env_key] = {}
        for m in sorted({selected_uni, selected_add, "int_erm"}):
            l = preds_all[m][role_key]
            t = temperatures[m]["temperature"]
            ece[env_key][m] = {
                "ece_15bin_raw": _ece_15(l, y_r),
                "ece_15bin_temp_scaled": _ece_15(l / t, y_r),
                "nll_to_temp_nll_gap_group_macro": float(role_metrics[role_key][m]["nll_unclipped_group_macro"] - temperatures[m]["metrics"][f"{role_key}_temp"]["nll_unclipped_group_macro"]),
            }

    # Per-class metrics for selected predictors
    per_class = {}
    for env_key, y_r, role_key in (("source_assess", y_sa, "source_assess"), ("target_assess", y_ta, "target_assess")):
        per_class[env_key] = {m: _per_class_metrics(preds_all[m][role_key], y_r) for m in sorted({selected_uni, selected_add, "int_erm"})}

    # Group-level paired differences (and seed-level separately) per role
    pairs = [
        ("add_selected_vs_int_erm", selected_add, "int_erm"),
        ("uni_selected_vs_int_erm", selected_uni, "int_erm"),
        ("add_cap_vs_int_erm", "add_cap", "int_erm"),
        ("add_joint_vs_int_erm", "add_joint", "int_erm"),
        ("add_indep_vs_int_erm", "add_indep", "int_erm"),
        ("add_cap_vs_frozen_res", "add_cap", "frozen_add_plus_res"),
    ]
    # We'll store per-seed group vectors separately in NPZ to aggregate across seeds later; compute group order now
    group_orders = {role: [str(x) for x in np.unique(g_all[ri[role]])] for role in ("source_assess", "target_assess")}
    pair_group_seed_arrays: dict[str, dict[str, np.ndarray]] = {}
    paired_summary = {}
    for pname, base_m, comp_m in pairs:
        rec_pair = {}
        for role_label, y_r, g_r, idx_role in (
            ("source_assess", y_sa, g_sa, sa_idx),
            ("target_assess", y_ta, g_ta, ta_idx),
        ):
            # compute per-seed? current seed fits one model set; we cannot average across seeds until later.
            # Here compute this seed vector across groups; aggregate at end across seeds using persisted per-group arrays? For simplicity
            # accumulate via closure outside; but function returns per-seed group vector. We'll use helper to compute and store.
            obs_base = _nll_obs(npz[f"{cid}__s{seed}__{role_label}__{base_m}"], y_r)
            obs_comp = _nll_obs(npz[f"{cid}__s{seed}__{role_label}__{comp_m}"], y_r)
            obs_diff = obs_base - obs_comp
            uniq_g = group_orders[role_label]
            grp_vals = np.asarray([float(np.mean(obs_diff[g_r == u])) for u in uniq_g], dtype=np.float64)
            rec_pair[role_label] = grp_vals
            npz[f"{cid}__s{seed}__group_paired__{role_label}__{pname}"] = grp_vals
        pair_group_seed_arrays[pname] = rec_pair

    # Intervention sensitivity summary metrics for all approved models
    intervention_metrics = {}
    for role_label in ("source_assess", "target_assess"):
        intervention_metrics[role_label] = {}
        for m in APPROVED_MODELS:
            orig_nll = role_metrics[role_label][m]["nll_unclipped_group_macro"]
            cc_key, gc_key = f"{role_label}_cc", f"{role_label}_gc"
            intervention_metrics[role_label][m] = {
                "cc_metrics": role_metrics[cc_key][m],
                "gc_metrics": role_metrics[gc_key][m],
                "cc_shift_vs_original_nll_group_macro": float(role_metrics[cc_key][m]["nll_unclipped_group_macro"] - orig_nll),
                "gc_shift_vs_original_nll_group_macro": float(role_metrics[gc_key][m]["nll_unclipped_group_macro"] - orig_nll),
            }

    # Per-seed group-paired numerator values and intervention summaries saved; seed average computed by outer aggregator using NPZ? We'll additionally return per-seed group vectors in metadata? We can aggregate in main across seeds by storing group vector arrays in npz and reading after loop.
    rec = {
        "seed": seed,
        "config_hash": res["config_hash"],
        "model_config": res["config"],
        "int_erm_state_sha256": res["int_erm_state_sha256"],
        "param_counts": res["param_counts"],
        "fit_seconds": float(fit_seconds),
        "selected_uni": selected_uni,
        "selected_add": selected_add,
        "source_select_metrics_all_models": role_metrics["source_select"],
        "role_metrics": role_metrics,
        "risks": {"source_assess": sa_risks, "target_assess": ta_risks},
        "decomposition": decomp,
        "temperature_scaled_decomposition": temp_decomp,
        "temperatures": temperatures,
        "ece": ece,
        "per_class": per_class,
        "emap": emap_out,
        "interventions": {
            "metadata": intervention_meta,
            "unimodal_a_exact_invariance": uni_invariance,
            "metrics": intervention_metrics,
        },
        "group_ids_by_role": group_orders,
        "per_seed_group_paired_diffs": {
            pname: {"source_assess": [float(x) for x in vals["source_assess"]], "target_assess": [float(x) for x in vals["target_assess"]]}
            for pname, vals in pair_group_seed_arrays.items()
        },
        "model_states_sha256": {
            m: _sha256_bytes(b"".join(v.detach().cpu().numpy().tobytes() for k, v in sorted(res["model_states"][m].items())))
            for m in res["model_states"]
        },
        "normalization_stats_sha256": {
            k: _sha256_bytes(v.tobytes()) for k, v in res["normalization_stats"].items()
        },
    }
    return rec, npz, res["model_states"], res["normalization_stats"]


def _aggregate_config(
    cid: str,
    seed_recs: list[dict[str, Any]],
    gate1_pass: bool,
) -> dict[str, Any]:
    seed_recs = sorted(seed_recs, key=lambda r: int(r["seed"]))
    if [int(r["seed"]) for r in seed_recs] != list(SEEDS):
        raise RuntimeError(f"Missing seed records for {cid}")
    group_ids_sa = seed_recs[0]["group_ids_by_role"]["source_assess"]
    group_ids_ta = seed_recs[0]["group_ids_by_role"]["target_assess"]
    for r in seed_recs:
        if r["group_ids_by_role"]["source_assess"] != group_ids_sa or r["group_ids_by_role"]["target_assess"] != group_ids_ta:
            raise RuntimeError(f"Group identity mismatch across seeds in {cid}")

    # Seed-level metrics/decompositions
    def _seed_values(env: str, key: str) -> list[float]:
        return [float(r["decomposition"][env][key]) for r in seed_recs]

    U_src = np.asarray(_seed_values("source_assess", "U"))
    I_src = np.asarray(_seed_values("source_assess", "I"))
    M_src = np.asarray(_seed_values("source_assess", "M"))
    U_tgt = np.asarray(_seed_values("target_assess", "U"))
    I_tgt = np.asarray(_seed_values("target_assess", "I"))
    M_tgt = np.asarray(_seed_values("target_assess", "M"))
    L_I = I_src - I_tgt
    I_src_temp = np.asarray([float(r["temperature_scaled_decomposition"]["source_assess"]["I_temp"]) for r in seed_recs])
    I_tgt_temp = np.asarray([float(r["temperature_scaled_decomposition"]["target_assess"]["I_temp"]) for r in seed_recs])
    emap_src = np.asarray([float(r["emap"]["source_assess"]["emap_gap_unclipped_group_macro"]) for r in seed_recs])
    emap_tgt = np.asarray([float(r["emap"]["target_assess"]["emap_gap_unclipped_group_macro"]) for r in seed_recs])

    # Group-level paired diff stats (seed-averaged per group)
    group_stats = {}
    pnames_group = sorted(seed_recs[0]["per_seed_group_paired_diffs"].keys())
    for pname in pnames_group:
        group_stats[pname] = {}
        for role_key, group_ids in (("source_assess", group_ids_sa), ("target_assess", group_ids_ta)):
            arr = np.stack(
                [np.asarray(r["per_seed_group_paired_diffs"][pname][role_key], dtype=np.float64) for r in seed_recs],
                axis=0,
            )  # [n_seeds, n_groups]
            if arr.shape[1] != len(group_ids):
                raise RuntimeError(f"Group vector length mismatch {cid} {pname} {role_key}")
            group_stats[pname][role_key] = {
                "n_groups": len(group_ids),
                "per_group_seed_mean": [float(x) for x in arr.mean(axis=0)],
                "group_level_descriptive": _descriptive_stats(arr.mean(axis=0), "group"),
                "seed_level_values": [float(x) for x in arr.mean(axis=1)],
                "seed_level_descriptive": _descriptive_stats(arr.mean(axis=1), "seed"),
            }
    # Gate 4 source group consistency: fraction groups with seed-averaged I_src(group)>0
    I_src_group = np.stack(
        [np.asarray(r["per_seed_group_paired_diffs"]["add_selected_vs_int_erm"]["source_assess"], dtype=np.float64) for r in seed_recs],
        axis=0,
    )
    I_src_group_mean = I_src_group.mean(axis=0)
    group_frac_positive = float(np.mean(I_src_group_mean > 0.0))
    group_desc_I_src = _descriptive_stats(I_src_group_mean, "group")

    mean_I_src = float(I_src.mean())
    n_pos_seeds = int(np.sum(I_src > 0.0))
    mean_emap_src = float(emap_src.mean())
    mean_I_src_temp = float(I_src_temp.mean())

    # Gates 2-6
    gate_status: dict[str, Any] = {}
    gate_status["gate_1_technical_fidelity_and_baseline_observability"] = {
        "passed": bool(gate1_pass),
        "status": "PASS" if gate1_pass else "FAIL",
    }
    g2 = bool(mean_I_src >= H3_GATE_THRESHOLDS["mean_source_I_src_min"])
    gate_status["gate_2_mean_source_I_src_ge_0.02"] = {
        "passed": g2, "mean_I_src": mean_I_src,
        "threshold": H3_GATE_THRESHOLDS["mean_source_I_src_min"], "status": "PASS" if g2 else "FAIL",
    }
    g3 = bool(n_pos_seeds >= H3_GATE_THRESHOLDS["positive_source_seeds_min_count"])
    gate_status["gate_3_source_I_src_positive_in_at_least_4_of_5_seeds"] = {
        "passed": g3, "n_positive_seeds": n_pos_seeds, "seed_values": [float(x) for x in I_src],
        "required_count": H3_GATE_THRESHOLDS["positive_source_seeds_min_count"], "status": "PASS" if g3 else "FAIL",
    }
    g4_numeric = bool(group_frac_positive >= H3_GATE_THRESHOLDS["positive_source_group_fraction_min"])
    gate_status["gate_4_source_group_consistency_ge_60pct_groups"] = {
        "numeric_threshold_met": g4_numeric,
        "group_fraction_positive": group_frac_positive,
        "n_groups": len(group_ids_sa),
        "group_descriptive_seed_averaged_I_src": group_desc_I_src,
        "threshold_fraction": H3_GATE_THRESHOLDS["positive_source_group_fraction_min"],
        "physical_group_independence": "UNRESOLVED_APPROXIMATE_SOURCE_VIDEO_AND_EXACT_DUPLICATE_CLUSTERS",
        "status": "UNRESOLVED_PHYSICAL_GROUP_INDEPENDENCE",
        "passed": None,
    }
    g5 = bool(mean_emap_src >= H3_GATE_THRESHOLDS["mean_source_emap_gap_min"])
    gate_status["gate_5_mean_source_emap_gap_ge_0.02"] = {
        "passed": g5, "mean_emap_gap": mean_emap_src,
        "per_seed_values": [float(x) for x in emap_src],
        "threshold": H3_GATE_THRESHOLDS["mean_source_emap_gap_min"], "status": "PASS" if g5 else "FAIL",
    }
    g6 = bool(mean_I_src_temp > H3_GATE_THRESHOLDS["source_temperature_scaled_I_src_positive"])
    gate_status["gate_6_mean_source_temperature_scaled_I_src_positive"] = {
        "passed": g6, "mean_I_src_temp": mean_I_src_temp,
        "per_seed_values": [float(x) for x in I_src_temp],
        "threshold_positive": 0.0, "status": "PASS" if g6 else "FAIL",
    }
    numeric_all = bool(g2 and g3 and g5 and g6 and gate1_pass)
    qualified_with_unresolved_group = bool(numeric_all and g4_numeric)
    qualified = bool(numeric_all and g4_numeric and False)  # physical independence unresolved -> cannot claim full qualification
    gate_status["gate_4_source_group_consistency_ge_60pct_groups"]["passed"] = None

    # H4 source qualification requires gate2 established source interaction I_src>=0.02; per task H4 source-qualified configs.
    source_qualified_for_transport = bool(mean_I_src >= 0.02 and g3 and g5 and g6 and gate1_pass)
    material_transport_loss = bool(source_qualified_for_transport and float(L_I.mean()) >= H4_THRESHOLDS["material_transport_loss_L_I_min"])
    stable_control = bool(source_qualified_for_transport and float(I_src.mean()) >= H4_THRESHOLDS["stable_control_I_src_min"] and float(I_tgt.mean()) >= H4_THRESHOLDS["stable_control_I_tgt_min"])
    # H4 L_I interpretation only for source-qualified configs
    marginal_deg = {}
    for m in APPROVED_MODELS:
        r_sa_m = [r["role_metrics"]["source_assess"][m]["nll_unclipped_group_macro"] for r in seed_recs]
        r_ta_m = [r["role_metrics"]["target_assess"][m]["nll_unclipped_group_macro"] for r in seed_recs]
        marginal_deg[m] = {
            "source_nll_mean": float(np.mean(r_sa_m)),
            "target_nll_mean": float(np.mean(r_ta_m)),
            "marginal_degradation_target_minus_source": float(np.mean(np.asarray(r_ta_m) - np.asarray(r_sa_m))),
        }
    # Seed-level statistics summaries
    def _summary(arr: np.ndarray, unit: str) -> dict[str, Any]:
        return _descriptive_stats(arr, unit)

    result = {
        "config_id": cid,
        "n_seeds": len(seed_recs),
        "selected_uni_per_seed": [r["selected_uni"] for r in seed_recs],
        "selected_add_per_seed": [r["selected_add"] for r in seed_recs],
        "seed_level_utilities": {
            "U_src": _summary(U_src, "seed"), "I_src": _summary(I_src, "seed"), "M_src": _summary(M_src, "seed"),
            "U_tgt": _summary(U_tgt, "seed"), "I_tgt": _summary(I_tgt, "seed"), "M_tgt": _summary(M_tgt, "seed"),
            "L_I": _summary(L_I, "seed"),
            "I_src_temp": _summary(I_src_temp, "seed"), "I_tgt_temp": _summary(I_tgt_temp, "seed"),
            "emap_gap_src": _summary(emap_src, "seed"), "emap_gap_tgt": _summary(emap_tgt, "seed"),
            "per_seed_values": {
                "U_src": [float(x) for x in U_src], "I_src": [float(x) for x in I_src], "M_src": [float(x) for x in M_src],
                "U_tgt": [float(x) for x in U_tgt], "I_tgt": [float(x) for x in I_tgt], "M_tgt": [float(x) for x in M_tgt],
                "L_I": [float(x) for x in L_I], "I_src_temp": [float(x) for x in I_src_temp], "I_tgt_temp": [float(x) for x in I_tgt_temp],
                "emap_gap_src": [float(x) for x in emap_src], "emap_gap_tgt": [float(x) for x in emap_tgt],
            },
        },
        "mean_utilities": {
            "U_src": float(U_src.mean()), "I_src": float(I_src.mean()), "M_src": float(M_src.mean()),
            "U_tgt": float(U_tgt.mean()), "I_tgt": float(I_tgt.mean()), "M_tgt": float(M_tgt.mean()),
            "L_I": float(L_I.mean()), "I_src_temp": float(I_src_temp.mean()), "I_tgt_temp": float(I_tgt_temp.mean()),
            "emap_gap_src": float(emap_src.mean()), "emap_gap_tgt": float(emap_tgt.mean()),
        },
        "group_level_paired_diffs": group_stats,
        "source_assessment_group_ids": group_ids_sa,
        "target_assessment_group_ids": group_ids_ta,
        "marginal_degradation_by_model": marginal_deg,
        "source_qualified_for_transport_interpretation": source_qualified_for_transport,
        "H3_gate_status": gate_status,
        "H3_numeric_all_gates_pass_excluding_unresolved_group_independence": numeric_all,
        "H3_qualified_interaction_positive": qualified,
        "H4_status": {
            "material_interaction_transport_loss_L_I_ge_0.02": material_transport_loss,
            "stable_interaction_control": stable_control,
            "interpret_transport_loss_as_loss_of_useful_interaction": bool(source_qualified_for_transport),
            "note": "If source_qualified_for_transport_interpretation is false, L_I is reported descriptively only and not interpreted as loss of previously useful interaction.",
        },
        "seed_records": seed_recs,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    pre = run_pre_score_verification()
    print(f"Pre-score verification PASS ({pre['n_checks']} checks, {pre['elapsed_seconds']:.2f}s)", flush=True)
    if args.verify_only:
        return

    h2_receipt_path = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_official_erm_baseline_completion_v1.json")
    gate1_pass = False
    h2_receipt_info = {"path": str(h2_receipt_path), "exists": h2_receipt_path.exists()}
    if h2_receipt_path.exists():
        h2 = json.loads(h2_receipt_path.read_text(encoding="utf-8"))
        gate1_pass = bool(h2.get("gate_h2_passed", False))
        h2_receipt_info["sha256"] = _sha256_file(h2_receipt_path)

    bundles, role_indices = load_all_bundles()
    seed_recs_by_config: dict[str, list[dict[str, Any]]] = {cid: [] for cid in CONFIG_IDS}
    npz_all: dict[str, np.ndarray] = {}
    MODEL_STATES_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    total_fits = len(CONFIG_IDS) * len(SEEDS)
    fit_count = 0
    results: dict[str, Any] = {
        "schema_version": "til1h_hac_interaction_results_v1",
        "transitional": False,
        "dataset_family_count": 1,
        "dataset_families": ["HAC"],
        "dataset_family_note": "HAC human/animal/cartoon are three domains of one dataset family, not three independent dataset families.",
        "configs": {},
        "thresholds": {"H3": H3_GATE_THRESHOLDS, "H4": H4_THRESHOLDS},
        "pre_score_verification_receipt_sha256": _sha256_file(PRE_SCORE_RECEIPT_PATH),
        "gate1_h2_baseline_receipt": h2_receipt_info,
    }
    for cid in CONFIG_IDS:
        bundle = bundles[cid]
        ri = role_indices[cid]
        # Persist role labels/groups/sample IDs once for replay provenance
        for role in ROLE_RECORD_KEYS:
            idx = ri[role]
            npz_all[f"{cid}__meta__{role}__sample_id"] = bundle.sample_id[idx]
            npz_all[f"{cid}__meta__{role}__group_id"] = bundle.group_id[idx]
            npz_all[f"{cid}__meta__{role}__environment_id"] = bundle.environment_id[idx]
            npz_all[f"{cid}__meta__{role}__target"] = bundle.target[idx].astype(np.int64)
        for seed in SEEDS:
            rec, npz_s, model_states, norm_stats = _process_config_seed(cid, seed, bundle, ri)
            npz_all.update(npz_s)
            state_dir = MODEL_STATES_DIR / cid
            state_dir.mkdir(parents=True, exist_ok=True)
            state_path = state_dir / f"seed{seed}.pt"
            torch.save(
                {
                    "config_id": cid,
                    "seed": int(seed),
                    "model_states": model_states,
                    "normalization_stats": norm_stats,
                },
                state_path,
            )
            rec["model_states_file"] = str(state_path)
            rec["model_states_file_sha256"] = _sha256_file(state_path)
            for k, v in norm_stats.items():
                key = f"{cid}__meta__normalization__{k}"
                arr = np.asarray(v, dtype=np.float64)
                if key in npz_all:
                    if not np.array_equal(npz_all[key], arr):
                        raise RuntimeError(f"Normalization stats changed across seeds in {cid}: {k}")
                else:
                    npz_all[key] = arr
            seed_recs_by_config[cid].append(rec)
            fit_count += 1
            print(
                f"[fit {fit_count}/{total_fits}] {cid} seed={seed} selected_uni={rec['selected_uni']} "
                f"selected_add={rec['selected_add']} fit_s={rec['fit_seconds']:.2f} "
                f"I_src={rec['decomposition']['source_assess']['I']:+.4f} "
                f"I_tgt={rec['decomposition']['target_assess']['I']:+.4f} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
        cfg_result = _aggregate_config(cid, seed_recs_by_config[cid], gate1_pass)
        results["configs"][cid] = cfg_result
        print(
            f"[config done] {cid} mean_I_src={cfg_result['mean_utilities']['I_src']:+.4f} "
            f"mean_I_tgt={cfg_result['mean_utilities']['I_tgt']:+.4f} "
            f"mean_L_I={cfg_result['mean_utilities']['L_I']:+.4f} "
            f"qualified={cfg_result['H3_qualified_interaction_positive']}",
            flush=True,
        )

    results["input_sha256"] = {
        "partition_manifest_v1.json": _sha256_file(MANIFEST_PATH),
        "feature_catalog_v1.json": _sha256_file(CATALOG_PATH),
        "features_rgb_slowfast_r101_global_2304_v1.npy": _sha256_file(RGB_FEATURES_PATH),
        "features_audio_avenet_layer3_mean_256_v1.npy": _sha256_file(AUDIO_FEATURES_PATH),
        "hac_partition_audit_v1.json": _sha256_file(PUBLIC_PARTITION_AUDIT),
    }
    np.savez_compressed(PRIVATE_PREDICTIONS_PATH, **npz_all)
    results["predictions_npz_path"] = str(PRIVATE_PREDICTIONS_PATH)
    results["predictions_npz_sha256"] = _sha256_file(PRIVATE_PREDICTIONS_PATH)
    results["predictions_npz_n_keys"] = len(npz_all)
    results["elapsed_seconds"] = float(time.time() - t0)
    PRIVATE_RECEIPT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Public-safe aggregate summary (no private sample/group identities or prediction arrays)
    public_configs = {}
    for cid, cfg_res in results["configs"].items():
        gd = {}
        for pname, roles in cfg_res["group_level_paired_diffs"].items():
            gd[pname] = {}
            for role_key, block in roles.items():
                gd[pname][role_key] = {
                    "n_groups": block["n_groups"],
                    "group_level_descriptive": block["group_level_descriptive"],
                    "seed_level_descriptive": block["seed_level_descriptive"],
                }
        public_configs[cid] = {
            "config_id": cfg_res["config_id"],
            "n_seeds": cfg_res["n_seeds"],
            "selected_uni_per_seed": cfg_res["selected_uni_per_seed"],
            "selected_add_per_seed": cfg_res["selected_add_per_seed"],
            "seed_level_utilities": cfg_res["seed_level_utilities"],
            "mean_utilities": cfg_res["mean_utilities"],
            "group_level_paired_diffs_descriptive": gd,
            "marginal_degradation_by_model": cfg_res["marginal_degradation_by_model"],
            "source_qualified_for_transport_interpretation": cfg_res["source_qualified_for_transport_interpretation"],
            "H3_gate_status": cfg_res["H3_gate_status"],
            "H3_numeric_all_gates_pass_excluding_unresolved_group_independence": cfg_res["H3_numeric_all_gates_pass_excluding_unresolved_group_independence"],
            "H3_qualified_interaction_positive": cfg_res["H3_qualified_interaction_positive"],
            "H4_status": cfg_res["H4_status"],
        }
    public_summary = {
        "schema_version": "til1h_hac_interaction_results_public_v1",
        "dataset_family_count": 1,
        "dataset_families": ["HAC"],
        "dataset_family_note": "HAC human/animal/cartoon are three domains of one dataset family, not three independent dataset families.",
        "configs": public_configs,
        "thresholds": results["thresholds"],
        "pre_score_verification_receipt_sha256": results["pre_score_verification_receipt_sha256"],
        "gate1_h2_baseline_receipt": results["gate1_h2_baseline_receipt"],
        "input_sha256": results["input_sha256"],
        "predictions_npz_sha256": results["predictions_npz_sha256"],
        "elapsed_seconds": results["elapsed_seconds"],
    }
    PUBLIC_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_RESULTS_PATH.write_text(json.dumps(public_summary, indent=2), encoding="utf-8")
    print(f"DONE elapsed={results['elapsed_seconds']:.1f}s predictions_sha={results['predictions_npz_sha256']}", flush=True)


if __name__ == "__main__":
    main()
