"""A1-E1B B0 pre-score freeze and fail-closed provenance/safeguard verification.

Runs before any real-data readout fitting or assessment scoring. Verifies frozen
Protocol R roles, A1-E1A checkpoint/feature provenance, row identities,
disjointness, class coverage, donor closure, confirmation exclusion, frozen
software/EMAP/SynIB references, capacity feasibility, and fail-closed safeguards.
Writes a fresh private scope receipt and a frozen pre-score contract/receipt.
Does not fit/scor decisions, score assessment roles, or execute PID/LSMI.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1b"
)
A1E1A_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1a"
)
E0R2_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
SYNIB_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
EXPECTED_BASE_HEAD = "7982804a77b0a4535bce958d05f5cb30767ab716"
EXPECTED_HOST_SCOPED_HASHES = {
    "acmmm/paper_a/adapter.py": "125dcfd521b78ad55911dbb465aaa34b1c4a2b8c75d26ba4e1412882584c3b35",
    "acmmm/paper_a/q0_safeguards.py": "557c6a2a28f1266df85d2156a5ea3641c5f18496445b657dc4ab79d9ea57571f",
    "acmmm/paper_a/benchmark_adapters.py": "cffa5459d960feb0b37e6cae817fa8d956002cb9e57ffd14e4456f66217f9251",
    "acmmm/til/baselines/models_v3p.py": "54a01e47f2f184785db0fc80ebe557f2f5238ceb9d395100dac7e5e34e0df1aa",
    "acmmm/til/baselines/models_v2.py": "976d1f852ac203dff5f59b8ec5be129709e97695adb04782f3c4f2452f52a346",
    "acmmm/til/baselines/models.py": "00cb74021c9d02844553f35ad201204d174c4fd1741a5113d14a7fe810a78494",
    "acmmm/til/diagnostics/interventions.py": "e436e84104c22e59150e91316c1f57786309deec33d8028c231d87c37ac8a786",
    "acmmm/til/diagnostics/til1h_hac_runner.py": "c46e7742e7951b39714fde2ce479761ddea464d0efa515c07764c5aa629bd5a3",
}
EXPECTED_EXTERNAL_HASHES = {
    "acmmm-data/til-refs/EMAP_EMNLP2020/emap.py": "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e",
    "acmmm-data/paper_a-a1q/refs/SynIB/src/synib/models/vlm/synib_mask_model.py": "5d40c11f8440ba0426440a77c7792b24cb2d70440f8c82e426f40821a6efee49",
    "acmmm-data/paper_a-a1q/refs/SynIB/run/configs/cremad/synib.json": "ea78252e22cc3023f9f8b7c4dba8a043adf8ccb94970174beb8313de138d7ca2",
}
FROZEN_CODE_FILES = [
    "acmmm/paper_a/a1e1b_core.py",
    "acmmm/paper_a/a1e1b_pre_score_freeze.py",
    "acmmm/paper_a/a1e1b_predictive_diagnostics.py",
    "acmmm/paper_a/a1e1b_independent_replay.py",
    "acmmm/paper_a/a1e1b_resource_accounting.py",
]
FROZEN_COMMANDS = {
    "B0_pre_score_freeze": "NATIVE_PY -m acmmm.paper_a.a1e1b_pre_score_freeze --stage-root STAGE",
    "B1_predictive_diagnostics": "OMP/MKL/OPENBLAS/TORCH_NUM_THREADS=1 NATIVE_PY -m acmmm.paper_a.a1e1b_predictive_diagnostics --stage-root STAGE",
    "B2_independent_replay": "OMP/MKL/OPENBLAS/TORCH_NUM_THREADS=1 NATIVE_PY -m acmmm.paper_a.a1e1b_independent_replay --stage-root STAGE",
    "resource_accounting": "NATIVE_PY -m acmmm.paper_a.a1e1b_resource_accounting --stage-root STAGE",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    root = Path(log_dir)
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            with open(p, "x", encoding="utf-8") as f:
                f.write(text)
            return p
        n += 1


def _fail_closed_negative_checks(PaperABundle, bundle) -> dict[str, bool]:
    """Exercise key fail-closed guards on tiny bundles extracted from real metadata."""
    # Duplicate sample_id.
    idx = bundle.role_indices("source_train")[:4]
    base_args = dict(
        dataset_id="freeze_negative_check",
        group_id=np.asarray(bundle.group_id[idx], dtype=str).copy(),
        environment_id=np.asarray(bundle.environment_id[idx], dtype=str).copy(),
        modality_a=np.asarray(bundle.modality_a[idx], dtype=np.float32).copy(),
        modality_b=np.asarray(bundle.modality_b[idx], dtype=np.float32).copy(),
        target=np.asarray(bundle.target[idx], dtype=np.int64).copy(),
        split_role=np.asarray(bundle.split_role[idx], dtype=str).copy(),
        observation_provenance="freeze synthetic negative check",
        n_classes=int(bundle.n_classes),
    )
    checks: dict[str, bool] = {}
    dup_ids = np.asarray(bundle.sample_id[idx], dtype=str).copy()
    dup_ids[1] = dup_ids[0]
    try:
        PaperABundle(sample_id=dup_ids, **base_args)
        checks["duplicate_sample_id_rejected"] = False
    except ValueError as exc:
        checks["duplicate_sample_id_rejected"] = "Duplicate sample_id" in str(exc)
    # Role/group leakage: same group in two roles.
    leak_args = copy.deepcopy(base_args)
    leak_args["split_role"] = np.asarray(["source_train", "source_select", "source_select", "source_select"], dtype=str)
    leak_args["group_id"] = np.asarray(["G_same", "G_same", "G_b", "G_c"], dtype=str)
    try:
        PaperABundle(sample_id=np.asarray([f"n{i}" for i in range(4)], dtype=str), **leak_args)
        checks["role_group_leakage_rejected"] = False
    except ValueError as exc:
        checks["role_group_leakage_rejected"] = "Role/group leakage" in str(exc)
    # Non-finite feature rejection.
    nan_args = copy.deepcopy(base_args)
    nan_args["modality_a"][0, 0] = np.nan
    try:
        PaperABundle(sample_id=np.asarray([f"n{i}" for i in range(4)], dtype=str), **nan_args)
        checks["nonfinite_feature_rejected"] = False
    except ValueError as exc:
        checks["nonfinite_feature_rejected"] = "Non-finite" in str(exc)
    # Invalid role rejection.
    bad_role_args = copy.deepcopy(base_args)
    bad_role_args["split_role"] = np.asarray(["source_train", "confirmation_typo", "source_select", "source_assess"], dtype=str)
    bad_role_args["group_id"] = np.asarray(["Ga", "Gb", "Gc", "Gd"], dtype=str)
    try:
        PaperABundle(sample_id=np.asarray([f"n{i}" for i in range(4)], dtype=str), **bad_role_args)
        checks["invalid_role_rejected"] = False
    except ValueError as exc:
        checks["invalid_role_rejected"] = "Invalid split_role" in str(exc)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--a1e1a-root", type=Path, default=A1E1A_ROOT_DEFAULT)
    parser.add_argument("--e0r2-root", type=Path, default=E0R2_ROOT_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1B_PRE_SCORE_FREEZE_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = stage / "logs_v1"
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        sys.path.insert(0, str(WORKTREE))
        from acmmm.paper_a import a1e1b_core as core
        from acmmm.paper_a.adapter import PaperABundle
        from acmmm.til.baselines.models_v3p import (
            InteractionMLP,
            JointAdditiveFusion,
            count_params,
            match_additive_hidden_dim,
            match_lowrank_bilinear_config,
        )

        # Fresh private scope/resource preflight before dependent verification reads.
        head = subprocess.check_output(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], text=True).strip()
        if head != EXPECTED_BASE_HEAD:
            raise ValueError(f"Worktree HEAD {head} != expected frozen base {EXPECTED_BASE_HEAD}")
        status = subprocess.check_output(["git", "-C", str(WORKTREE), "status", "--short"], text=True).strip()
        quota = os.statvfs(str(stage.parent))
        free_bytes = int(quota.f_bavail * quota.f_frsize)
        stage.mkdir(parents=True, exist_ok=True)
        existing_bytes = 0
        for root, _dirs, files in os.walk(stage):
            for fn in files:
                try:
                    existing_bytes += (Path(root) / fn).stat().st_size
                except FileNotFoundError:
                    pass
        scope = {
            "schema_version": "paper_a_a1e1b_scope_preflight_v1",
            "stage": "A1-E1B Real-Data Predictive Interaction Diagnostics",
            "authorization": "Researcher A1-E1B prompt dated 2026-12-19/2026-12-20: B0 pre-score freeze, B1 predictive diagnostics, B2 independent verification, closeout; stop after A1-E1B.",
            "base_head": head,
            "branch": subprocess.check_output(["git", "-C", str(WORKTREE), "branch", "--show-current"], text=True).strip(),
            "worktree": str(WORKTREE),
            "budgets": {"cpu_core_hours": 16.0, "gpu_a6000_hours": 2.0, "additional_storage_bytes": 5 * 1024 ** 3},
            "prohibitions": [
                "zero additional downloads",
                "zero additional backbone training",
                "zero real-data PID/LSMI execution",
                "zero confirmation access",
                "zero calibration/fitting/selection on assessment roles",
                "zero privileged metadata in ordinary predictive features",
                "stop after A1-E1B; do not initiate E1C/TIL-2",
            ],
            "persistent_output_namespace": "acmmm-data/paper_a-a1e1b",
            "free_bytes_at_preflight": free_bytes,
            "existing_stage_apparent_bytes_before_freeze": int(existing_bytes),
            "required_existing_inputs": {
                "protocol_manifest_sha256": core.EXPECTED_PROTOCOL_SHA,
                "feature_receipt_sha256": core.EXPECTED_FEATURE_RECEIPT_SHA,
                "metadata_csv_sha256": core.EXPECTED_METADATA_CSV_SHA,
                "a1e1a_root": str(args.a1e1a_root),
                "e0r2_root": str(args.e0r2_root),
                "synib_root": str(args.synib_root),
            },
            "environment": {
                "python": sys.executable,
                "torch": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "cpu_only_planned": True,
            },
            "created_at_epoch": float(time.time()),
        }
        (stage / "receipts").mkdir(parents=True, exist_ok=True)
        scope_path = stage / "receipts/e1b_scope_preflight_v1.json"
        if scope_path.exists():
            raise ValueError("Refusing to overwrite existing private scope preflight receipt")
        scope_path.write_text(json.dumps(scope, indent=2), encoding="utf-8")

        # Verify frozen code/external reference hashes before reading dataset inputs.
        host_hashes = {}
        for rel, exp in EXPECTED_HOST_SCOPED_HASHES.items():
            p = WORKTREE / rel
            got = sha256_file(p)
            if got != exp:
                raise ValueError(f"Frozen reuse file hash mismatch {rel}: {got} != {exp}")
            host_hashes[rel] = got
        ext_hashes = {}
        for rel, exp in EXPECTED_EXTERNAL_HASHES.items():
            p = WORKTREE.parents[1] / rel if not Path(rel).is_absolute() else Path(rel)
            # Resolve relative to eeg-fmri repo parent (acmmm-data is sibling of eeg-fmri).
            if not p.exists():
                p = WORKTREE.parents[2] / rel
            if not p.exists():
                # explicit resolution for workspace layout
                p = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore") / rel
            got = sha256_file(p)
            if got != exp:
                raise ValueError(f"Pinned external reference hash mismatch {rel}: {got} != {exp}")
            ext_hashes[rel] = got
        code_hashes = {}
        missing_code = []
        for rel in FROZEN_CODE_FILES:
            p = WORKTREE / rel
            if not p.is_file():
                missing_code.append(rel)
            else:
                code_hashes[rel] = sha256_file(p)
        if missing_code:
            raise ValueError(f"Frozen A1-E1B code files missing at freeze: {missing_code}")

        # Full frozen dataset/provenance verification (no model fitting/scoring yet).
        bundle, metadata, manifest_summary, provenance = core.load_and_verify_dataset(
            a1e1a_root=args.a1e1a_root,
            e0r2_root=args.e0r2_root,
        )
        if tuple(sorted(set(bundle.split_role.tolist()))) != tuple(sorted(core.ROLES)):
            raise ValueError("Real bundle roles not exactly the four frozen roles")
        if "confirmation_assess" in set(bundle.split_role.tolist()):
            raise ValueError("Confirmation role present")
        if bundle.modality_a.shape != (4920, 512) or bundle.modality_b.shape != (4920, 512):
            raise ValueError("Unexpected ordinary feature dimensions")
        if not np.all(np.isfinite(bundle.modality_a)) or not np.all(np.isfinite(bundle.modality_b)):
            raise ValueError("Nonfinite ordinary feature values")
        # Privileged separation: metadata nuisance columns do not intersect forbidden list; only 9 columns.
        if set(core.NUISANCE_COLUMNS) & set(core.FORBIDDEN_ORDINARY_FEATURES):
            raise ValueError("Privileged metadata leaked into observable nuisance columns")
        if any(name in core.NUISANCE_COLUMNS for name in ("label", "is_ironic", "original_emotion", "donor_original_emotion", "video_speaker_id", "audio_speaker_id")):
            raise ValueError("Forbidden privileged column in nuisance columns")
        # Capacity feasibility before scoring for frozen dimensions/classes/width.
        d_a, d_b, hidden, n_classes = 512, 512, int(core.HYPERPARAMS["hidden_dim"]), core.N_CLASSES
        int_params = count_params(InteractionMLP(d_a, d_b, hidden, n_classes))
        cap_h = match_additive_hidden_dim(d_a, d_b, n_classes, int_params)
        cap_params = count_params(JointAdditiveFusion(d_a, d_b, cap_h, n_classes))
        cap_rel = abs(cap_params - int_params) / max(int_params, 1)
        lr_cfg = match_lowrank_bilinear_config(d_a, d_b, n_classes, int_params, hidden, float(core.HYPERPARAMS["capacity_tol"]))
        capacity_precheck = {
            "d_a": d_a,
            "d_b": d_b,
            "n_classes": n_classes,
            "hidden_dim": hidden,
            "int_erm_param_count": int(int_params),
            "add_cap_hidden_dim": int(cap_h),
            "add_cap_param_count": int(cap_params),
            "add_cap_relative_param_difference": float(cap_rel),
            "add_cap_within_5pct": bool(cap_rel <= float(core.HYPERPARAMS["capacity_tol"])),
            "lowrank_bilinear": lr_cfg,
            "all_within_5pct": bool(cap_rel <= 0.05 and float(lr_cfg["relative_param_difference"]) <= 0.05),
        }
        if not capacity_precheck["all_within_5pct"]:
            raise ValueError("Frozen capacity tolerance infeasible before scoring")
        neg_checks = _fail_closed_negative_checks(PaperABundle, bundle)
        if not all(neg_checks.values()):
            raise ValueError(f"Fail-closed negative safeguard checks failed: {neg_checks}")

        frozen_contract = {
            "schema_version": "paper_a_a1e1b_pre_score_frozen_contract_v1",
            "stage": "A1-E1B",
            "status": "FROZEN_BEFORE_ASSESSMENT_SCORING",
            "base_head": head,
            "authorization_scope_receipt_namespace": "acmmm-data/paper_a-a1e1b/receipts/e1b_scope_preflight_v1.json",
            "protocol": {
                "protocol_manifest_sha256": core.EXPECTED_PROTOCOL_SHA,
                "roles": list(core.ROLES),
                "primary_assessment_role": core.PRIMARY_ROLE,
                "secondary_development_role": core.SECONDARY_ROLE,
                "confirmation_role_excluded_and_unacquired": True,
                "n_classes": core.N_CLASSES,
                "class_names": list(core.CLASS_NAMES),
                "irony_class_index": core.IRONY_CLASS,
                "modality_a": provenance["modality_a_meaning"],
                "modality_b": provenance["modality_b_meaning"],
                "environment_id_rule": "verified CremaDIronyAdapter convention: 'src' for source_train/source_select/source_assess, 'tgt' for development_assess",
                "group_id_rule": "video_speaker_id (verified adapter); role-local donor-connected speaker graph has one component per role",
                "row_identity_and_order": "Protocol R manifest row_index_in_role order per role; source_train, source_select, source_assess, development_assess concatenated",
            },
            "seeds": list(core.SEEDS),
            "approved_families": list(core.APPROVED_MODELS),
            "comparator_pools": {"UNI_POOL": list(core.UNI_POOL), "ADD_POOL": list(core.ADD_POOL)},
            "selection_rule": "selected_uni = argmin UNI_POOL and selected_add = argmin ADD_POOL on source_select group-macro unclipped NLL only; interaction models never selected by outcome",
            "hyperparameters": core.HYPERPARAMS,
            "fitting_protocol": {
                "optimizer": "torch.optim.Adam(trainable, lr=1e-3, weight_decay=1e-3) from models_v3p.train_model_v3",
                "loss": "full-batch cross-entropy on source_train",
                "epochs": 80,
                "checkpoint_rule": "minimum source_select micro unclipped NLL (strict <)",
                "normalization": "source_train-only per-feature mean/std floor 1e-6",
                "capacity_tolerance": 0.05,
                "residual_base_frozen_invariant": True,
                "torch_deterministic_seeding": "torch.manual_seed(seed) and CPU single-thread execution",
                "seeds": list(core.SEEDS),
            },
            "synib_vanilla_reference": {
                "name": core.SYNIB_REFERENCE_KEY,
                "official_source_sha256": core.EXPECTED_SYNIB_MASK_MODEL_SHA,
                "official_config_sha256": core.EXPECTED_SYNIB_CONFIG_SHA,
                "config_adaptation": "official synib.json model args with l=0.0 (penalty off), num_classes=7, cls_type=mlp, dropout=0.1, synergy_type=gaussian, official multi_loss weights combined=c=g=1",
                "architecture": "pinned official FusionIBModel_Mask + official FusionTrunkLinear + LinearHead + MLPHead; frozen-feature identity adapters with trainable official MLPHead unimodal heads; frozen A1-E1A 512-D features, no backbone training",
                "training": {"epochs": core.SYNIB_REFERENCE_EPOCHS, "lr": core.SYNIB_REFERENCE_LR, "weight_decay": core.SYNIB_REFERENCE_WD, "optimizer": "Adam", "selection": "source_select micro unclipped NLL", "standardization": "source_train-only z-score a/b"},
                "explicitly_not_official_end_to_end_training": True,
                "reported_separately_not_selected": True,
            },
            "metrics": {
                "primary_metric": "float64 stable group-macro unclipped NLL",
                "reported": "raw and calibrated micro/group-macro NLL, class-balanced NLL, clipped NLL, Brier micro/group, balanced accuracy, macro-F1, accuracy, per-class precision/recall/F1/support, irony(SAR)-class precision/recall/F1/support",
                "decompositions": {"U": "R(selected_uni)-R(selected_add)", "I": "R(selected_add)-R(int_erm)", "M": "U+I", "identity_tolerance": 1e-12},
                "raw_and_calibrated": True,
            },
            "calibration": {
                "source_role": "source_select only",
                "model": "scalar temperature T=exp(logT), logT in [-3,3]",
                "objectives": ["micro unclipped NLL", "group_macro unclipped NLL"],
                "default_decomposition_objective": "micro",
                "sensitivity_objective": "group_macro",
                "flags_recorded": ["temperature", "log_temperature", "objective at T=1", "boundary |logT|>=2.99", "near_flat <1e-4"],
                "never_calibrated_on_assessment": True,
            },
            "emap": {
                "official_emap_sha256": core.EXPECTED_EMAP_SHA,
                "detector": "int_erm",
                "subset_selector": "deterministic group-stratified subset, max_n=300, seed=0..4",
                "matched_support_only": True,
                "gaps": "raw and calibrated (both micro and group_macro int_erm temperatures) NLL_group_macro(projected)-NLL_group_macro(original) on identical subset rows",
                "persist_private": ["subset indices", "projected logits", "original subset logits"],
                "public_report": "subset size/hash/gaps, pairwise Jaccard across seeds",
            },
            "interventions": {
                "modes": ["CC class-conditional (environment x class)", "GC group-conditioned (environment x group x class)"],
                "target_roles": list(core.OUTCOME_ROLES),
                "permuted_modality": "modality_b (audio)",
                "seeds": {"cc": "3000+seed", "gc": "4000+seed"},
                "reuse": "verified interventions.py + til1h_hac_runner _verify_donor_and_intervention + Q0 changed-feature fraction",
                "reporting": "changed pair count/fraction, actual changed-feature count/fraction, effectiveness/status/reason, per-model repaired-original NLL shifts, unimodal_a invariance",
            },
            "nuisance_and_oracle_controls": {
                "observable_nuisance_columns": list(core.NUISANCE_COLUMNS),
                "control_feature_sets": core.NUISANCE_FEATURE_SETS,
                "control_readout": "approved UnimodalMLP, same hidden64/epochs80/lr1e-3/wd1e-3/Adam/source_train-only standardization/source_select micro-NLL selection, seeds0..4",
                "speaker_donor_frequency_definition": "within-role fraction of rows sharing the row video speaker and within-role fraction sharing the row audio_source_clip_id (unsupervised metadata frequencies, computed per role; no speaker IDs as features)",
                "duration_frame_stratified": "source_train quartile bins of wav_duration_seconds and frame_count; per-bin support/group-macro/micro I; suppress comparative claims for bins <20 rows or <5 groups",
                "leave_one": "leave-one-video-speaker and leave-one-donor-audio-source groups recompute group-macro selected_add/int_erm I on evaluation roles, descriptive ranges only",
                "residualization": "OLS with intercept on 9 observable nuisance predictors fit source_train only per feature dimension; all approved readouts refit on residualized features with identical protocol; residualized raw I is Gate I shortcut check",
                "privileged_oracle_controls_only": list(core.ORACLE_KEYS),
                "oracle_definitions": "source_train Laplace-smoothed empirical conditional-label log-probability lookup for original_emotion, donor_original_emotion, is_ironic, and their joint category; oracle_true_label_identity = true-label one-hot logit-30 upper bound; never ordinary predictive features",
                "forbidden_ordinary_features": list(core.FORBIDDEN_ORDINARY_FEATURES),
            },
            "fixed_unimodal_error_subsets": {
                "primary": "evaluation rows misclassified by all source-trained unimodal_a and unimodal_b predictors across all seeds0..4 (10 predictors)",
                "sensitivity": ["unimodal_a majority-of-5-seeds wrong", "unimodal_b majority-of-5-seeds wrong", "both modalities majority wrong"],
                "assignment": "uses only frozen predictions/true labels after feature freeze; never model fitting/selection/calibration",
                "reporting": "support, per-group count min/max, all-model per-seed/mean accuracy/macro-F1/Brier/group-macro NLL; suppress comparative claims if support<20 or groups<5; never replaces whole-role group-macro NLL",
            },
            "dependence_uncertainty": {
                "rule": "Each role has one donor-connected speaker component; no independent-speaker bootstrap significance or naive p-values",
                "primary_report": "paired descriptive group effects (video speaker groups) and readout-seed variability separately",
                "single_component_verified": True,
            },
            "gate_i_frozen_screening": {
                "primary_role": core.PRIMARY_ROLE,
                "secondary_role_reported_not_gate": core.SECONDARY_ROLE,
                "C1": "mean source_assess raw I >= 0.02 nats",
                "C2": "raw I > 0 in at least 4/5 readout seeds",
                "C3": "mean calibrated I > 0 under both micro and group_macro source_select temperature objectives",
                "C4": "all comparator, provenance, leakage, and capacity checks pass",
                "C5": "no unresolved material shortcut confounding: (a) best nuisance/metadata-only shortcut model mean source_assess group-macro NLL does not beat mean selected_add NLL by >=0.02 nats (selected_add_mean - best_shortcut_mean < 0.02), and (b) nuisance-residualized sensitivity mean source_assess raw I >= 0.02 with positive I in >=4/5 seeds",
                "interpretation": "descriptive screening criteria, not statistical confirmation; development cannot establish positive control; confirmation remains sealed/unacquired; Gate D pending E1C; no PID synergy inference from predictive I or EMAP",
            },
            "independent_verification_requirements": [
                "zero production acmmm imports (AST test)",
                "independent model forwards from saved states/features/normalization",
                "independent comparator selection",
                "independent all metrics and per-class/irony metrics",
                "independent calibration objectives micro/group_macro and calibrated decompositions",
                "independent matched-support EMAP subset and projection using official hash-pinned emap.py",
                "independent donor intervention validity/counts/changed-feature fractions/shifts",
                "independent nuisance/oracle/control/residualized/fixed-subset/uncertainty/Gate-I checks",
                "provenance hash checks and fail-closed negative tests",
            ],
            "resource_caps": {"cpu_core_hours": 16.0, "gpu_a6000_hours": 2.0, "additional_storage_bytes": 5 * 1024 ** 3, "zero_downloads": True, "zero_backbone_training": True, "zero_real_pid_lsmi": True, "zero_confirmation_access": True},
            "commands": FROZEN_COMMANDS,
            "code_hashes_at_freeze": code_hashes,
            "reuse_file_hashes_verified": host_hashes,
            "pinned_external_reference_hashes_verified": ext_hashes,
            "capacity_precheck": capacity_precheck,
            "stop_after": "A1-E1B; do not initiate E1C, TIL-2, additional training, or confirmation unsealing",
        }
        private = {
            "schema_version": "paper_a_a1e1b_pre_score_freeze_private_v1",
            "status": "PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
            "date": "2026-12-20",
            "base_head": head,
            "scope_preflight_receipt_sha256": sha256_file(scope_path),
            "frozen_contract": frozen_contract,
            "manifest_summary": manifest_summary,
            "provenance": provenance,
            "fail_closed_negative_checks": neg_checks,
            "metadata_provenance_verified": True,
            "all_pre_score_checks_passed": True,
            "no_assessment_scoring_or_fitting_executed": True,
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "cpu_seconds_children": float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime),
            "wall_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        priv_path = stage / "reference_v1/pre_score_freeze_private_v1.json"
        priv_path.parent.mkdir(parents=True, exist_ok=True)
        if priv_path.exists():
            raise ValueError("Refusing to overwrite existing pre-score freeze private receipt")
        priv_path.write_text(json.dumps(private, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1b_pre_score_freeze_receipt_v1",
            "status": "PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
            "base_head": head,
            "scope_preflight_receipt_sha256": private["scope_preflight_receipt_sha256"],
            "frozen_contract_sha256": hashlib.sha256(json.dumps(frozen_contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "frozen_contract": frozen_contract,
            "input_provenance_summary": {
                "protocol_manifest_sha256": manifest_summary["protocol_manifest_sha256"],
                "protocol_rows_total": manifest_summary["protocol_rows_total"],
                "role_rows": manifest_summary["role_rows"],
                "role_label_counts": manifest_summary["role_label_counts"],
                "role_component_counts": manifest_summary["role_component_counts"],
                "role_family_disjointness": manifest_summary["role_family_disjointness"],
                "confirmation_roles_present": 0,
                "confirmation_rows_accessed": 0,
                "all_roles_full_class_coverage": True,
                "all_donor_role_closed": True,
                "contradiction_map_verified": True,
                "metadata_csv_sha256": manifest_summary["metadata_csv_sha256"],
                "nuisance_columns": manifest_summary["nuisance_columns"],
                "forbidden_ordinary_features": manifest_summary["forbidden_ordinary_features"],
                "feature_receipt_sha256": provenance["feature_receipt_sha256"],
                "training_verification_receipt_sha256": provenance["training_verification_receipt_sha256"],
                "feature_hashes": provenance["feature_hashes"],
                "role_row_order_hashes": provenance["role_row_order_hashes"],
                "checkpoint_provenance": provenance["checkpoint_provenance"],
                "modality_a_meaning": provenance["modality_a_meaning"],
                "modality_b_meaning": provenance["modality_b_meaning"],
            },
            "fail_closed_negative_checks": neg_checks,
            "all_pre_score_checks_passed": True,
            "no_assessment_scoring_or_fitting_executed": True,
            "private_results_sha256": sha256_file(priv_path),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1b/reference_v1",
            "cpu_seconds_self": private["cpu_seconds_self"],
            "cpu_seconds_children": private["cpu_seconds_children"],
            "wall_seconds": private["wall_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e1b_pre_score_freeze_formal_run",
            json.dumps(
                {
                    "status": public["status"],
                    "base_head": head,
                    "private_results_sha256": public["private_results_sha256"],
                    "public_receipt_sha256": sha256_file(args.public_receipt),
                    "all_pre_score_checks_passed": True,
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": public["status"], "public_receipt_sha256": sha256_file(args.public_receipt), "private_results_sha256": public["private_results_sha256"], "log": str(log_path)}, indent=2))
    except Exception:
        path = write_versioned_log(log_root, "e1b_pre_score_freeze_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
