"""A2-L post-selection exploratory evaluation on previously exposed assessment roles.

Runs only after the public training/selection receipt exists and matches its
private frozen selection manifest. Computes for all completed selected trajectory
checkpoints on all four roles: discriminator CE/accuracy, no-information
baselines with identical sampling/class priors, generalization gaps/baseline-
relative CE, official LSMI R/U1/U2/S nats/bits and identities, negative
component counts, validity flags, per-cell sensitivity, and E1C comparator
epoch-30 all-role parity. Writes public-safe aggregate receipt + private
pointwise artifacts for independent replay.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2l_common as common  # noqa: E402
from acmmm.paper_a import a2l_lsmi_adapters as adapters  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


def _verify_frozen_code_matches_freeze(freeze: dict[str, Any]) -> bool:
    frozen = freeze["frozen_contract"]["code_hashes_at_freeze"]
    mismatches = [rel for rel, exp in frozen.items() if common.sha256_file(WORKTREE / rel) != exp]
    if mismatches:
        raise ValueError(f"Frozen A2-L code hashes changed after freeze: {mismatches}")
    return True


def _load_raw_a1e1a_features(feat_receipt: dict[str, Any]) -> dict[str, dict[str, tuple[np.ndarray, str]]]:
    raw: dict[str, dict[str, tuple[np.ndarray, str]]] = {}
    for modality in ("video", "audio"):
        raw[modality] = {}
        for role in common.ROLES:
            info = feat_receipt["results"][modality]["roles"][role]
            p = common.PROJECT_DATA_ROOT / info["feature_file_path_namespace"]
            if not p.is_file() or common.sha256_file(p) != info["feature_array_sha256"]:
                raise ValueError(f"A1-E1A raw feature missing/hash mismatch {modality}/{role}")
            arr = np.asarray(np.load(p, allow_pickle=False), dtype=np.float64)
            if arr.shape != (common.ROLE_COUNTS[role], 512) or not np.all(np.isfinite(arr)):
                raise ValueError(f"Invalid A1-E1A raw feature {modality}/{role}")
            raw[modality][role] = (arr, info["feature_array_sha256"])
    return raw


def _transform_all_roles(raw: dict[str, dict[str, tuple[np.ndarray, str]]], stats: Any) -> dict[str, Any]:
    arrays: dict[int, dict[str, dict[str, np.ndarray]]] = {D: {} for D in common.DIMS}
    parity: dict[str, Any] = {}
    for modality in ("video", "audio"):
        mean = np.asarray(stats[f"mean__{modality}"], dtype=np.float64)
        std = np.asarray(stats[f"std__{modality}"], dtype=np.float64)
        center = np.asarray(stats[f"pca_center__{modality}"], dtype=np.float64)
        vt = np.asarray(stats[f"pca_Vt__{modality}"], dtype=np.float64)
        for role in common.ROLES:
            arr64 = raw[modality][role][0]
            z32 = ((arr64 - mean) / std).astype(np.float32)
            if not np.all(np.isfinite(z32)):
                raise ValueError(f"Nonfinite transformed standardized features {modality}/{role}")
            for D in common.DIMS:
                if D == 512:
                    out = z32
                else:
                    out = ((z32.astype(np.float64) - center) @ vt[:D].T).astype(np.float32)
                if not np.all(np.isfinite(out)):
                    raise ValueError(f"Nonfinite projected features D={D} {modality}/{role}")
                arrays[D].setdefault(role, {})[modality] = np.ascontiguousarray(out, dtype=np.float32)
            if modality == "video" and role in common.ROLES:
                pass
    # Compare source roles bitwise to saved training feature npz.
    train_npz = np.load(common.STAGE_ROOT_DEFAULT / "features_v1/train_select_private_v1.npz", allow_pickle=False)
    saved_checks = {}
    for D in common.DIMS:
        for modality in ("video", "audio"):
            for role in common.SELECTION_ROLES:
                got = arrays[D][role][modality]
                saved = np.asarray(train_npz[f"D{D}__{modality}__{role}"], dtype=np.float32)
                if not np.array_equal(got, saved):
                    raise ValueError(f"Replayed source feature differs from saved D={D} {modality}/{role}")
                saved_checks[f"D{D}/{modality}/{role}"] = True
    # E1C standardized parity for all four roles at D=512 (existing qualified features).
    e1c_std_path = common.E1C_ROOT_DEFAULT / "lsmi_v1/standardized_features_private_v1.npz"
    if common.sha256_file(e1c_std_path) != common.EXPECTED_E1C_STANDARDIZED_NPZ_SHA:
        raise ValueError("E1C standardized feature npz hash mismatch")
    e1c = np.load(e1c_std_path, allow_pickle=False)
    e1c_checks = {}
    for modality in ("video", "audio"):
        for role in common.ROLES:
            got = arrays[512][role][modality]
            saved = np.asarray(e1c[f"{modality}__{role}"], dtype=np.float32)
            equal = bool(np.array_equal(got, saved))
            e1c_checks[f"{modality}/{role}"] = {"bitwise_equal": equal, "max_abs_diff": float(np.max(np.abs(got.astype(np.float64) - saved.astype(np.float64))))}
            if not equal:
                raise ValueError(f"D512 replay standard features differ from E1C {modality}/{role}")
    # Build roles dict with labels and create loaders + loader-order verification.
    labels = common.load_protocol_role_labels(common.ROLES)
    return {
        "arrays": arrays,
        "labels": labels,
        "source_role_saved_checks_ok": True,
        "e1c_d512_standardized_parity": e1c_checks,
        "raw_feature_hashes": {f"{m}/{r}": raw[m][r][1] for m in ("video", "audio") for r in common.ROLES},
        "roles_loaded": list(common.ROLES),
        "assessment_roles_loaded_after_selection_freeze": list(common.ASSESSMENT_ROLES),
    }


def _make_role_data(transformed: dict[str, Any]) -> dict[int, dict[str, dict[str, np.ndarray]]]:
    out: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for D in common.DIMS:
        out[D] = {}
        for role in common.ROLES:
            out[D][role] = {
                "a": transformed["arrays"][D][role]["video"],
                "b": transformed["arrays"][D][role]["audio"],
                "y": transformed["labels"][role].astype(np.int64),
            }
    return out


def _evaluate_models_on_roles(
    mods: dict[str, Any],
    cfg: Any,
    D: int,
    role_data: dict[str, dict[str, np.ndarray]],
    loaders: dict[str, Any],
    disc_state_dicts: list[Any],
    ent_state_dicts: list[Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray], bool]:
    d_models, e_models = adapters.build_models_from_state_dicts(mods, cfg, disc_state_dicts, ent_state_dicts)
    pre_d = adapters.state_hash_models(d_models)
    pre_e = adapters.state_hash_models(e_models)
    role_results: dict[str, Any] = {}
    pointwise_saved: dict[str, np.ndarray] = {}
    all_identity_ok = True
    for role in common.ROLES:
        ce = adapters.ce_and_acc(d_models, loaders[role])
        dec = adapters.split_estimate(mods["main_lsmi"], loaders[role], d_models, e_models, cfg)
        role_results[role] = {
            "ce_acc": ce,
            "estimates_nats": dec["estimates"],
            "estimates_bits": dec["estimates_bits"],
            "identity_check": dec["identity_check"],
            "negative_component_counts": dec["negative_component_counts"],
        }
        all_identity_ok = all_identity_ok and bool(dec["identity_check"]["ok"])
        for k, arr in dec["pointwise"].items():
            pointwise_saved[f"{role}__{k}"] = np.asarray(arr, dtype=np.float64)
    obj = adapters.objective_fidelity(mods["main_lsmi"], loaders["source_select"], d_models, cfg)
    post_d = adapters.state_hash_models(d_models)
    post_e = adapters.state_hash_models(e_models)
    state_unchanged = bool(pre_d == post_d and pre_e == post_e)
    return {
        "roles": role_results,
        "objective_fidelity_source_select": obj,
        "identity_all_roles_ok": bool(all_identity_ok),
        "state_unchanged": state_unchanged,
    }, pointwise_saved, state_unchanged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--lsmi-root", type=Path, default=common.LSMI_REF_DEFAULT)
    parser.add_argument("--selection-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2L_L2_TRAINING_SELECTION_RECEIPT.json")
    parser.add_argument("--eval-root", type=Path, default=STAGE_ROOT_DEFAULT / "real_v1/eval_v1")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2L_L2_REAL_DATA_QUALIFICATION_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        freeze = common.require_freeze(stage)
        if not _verify_frozen_code_matches_freeze(freeze):
            raise ValueError("Frozen code hash check failed")
        sel_path = Path(args.selection_receipt)
        if not sel_path.is_file():
            raise FileNotFoundError(f"Selection public receipt missing: {sel_path}")
        sel_sha = common.sha256_file(sel_path)
        selection = json.loads(sel_path.read_text(encoding="utf-8"))
        if selection.get("status") != "A2L_L2_TRAINING_SELECTION_FROZEN_NO_ASSESSMENT_ACCESSED":
            raise ValueError("Selection receipt not frozen/valid")
        if selection.get("assessment_roles_accessed") is not False or selection.get("assessment_feature_files_opened") != 0:
            raise ValueError("Selection receipt indicates assessment access before freeze")
        sel_priv_path = stage / "real_v1/selection_frozen_private_v1.json"
        if common.sha256_file(sel_priv_path) != selection["private_results_sha256"]:
            raise ValueError("Selection frozen private manifest hash mismatch")
        auth_path = PUBLIC_RECEIPT_DIR / "A2L_L0_OFFICIAL_CODE_USE_AUTHORIZATION_RECEIPT.json"
        if common.sha256_file(auth_path) != selection["authorization_receipt_sha256"]:
            raise ValueError("Authorization receipt hash mismatch")
        pre_path = PUBLIC_RECEIPT_DIR / "A2L_PREPROCESSING_RECEIPT.json"
        if common.sha256_file(pre_path) != selection["preprocessing_receipt_sha256"]:
            raise ValueError("Preprocessing receipt hash mismatch")
        pre = json.loads(pre_path.read_text(encoding="utf-8"))
        # Selection receipt is verified and frozen before any assessment raw feature is opened.
        eval_root = Path(args.eval_root)
        if eval_root.exists() and any(eval_root.iterdir()):
            raise FileExistsError(f"Refusing to overwrite existing eval_v1 namespace: {eval_root}")
        eval_root.mkdir(parents=True, exist_ok=True)
        (eval_root / "pointwise").mkdir(parents=True, exist_ok=True)
        (eval_root / "e1c_comparator").mkdir(parents=True, exist_ok=True)
        stats_path = stage / "features_v1/preprocessing_stats_projections_private_v1.npz"
        if common.sha256_file(stats_path) != pre["stats_npz_sha256"]:
            raise ValueError("Preprocessing stats/projections npz hash mismatch")
        stats = np.load(stats_path, allow_pickle=False)
        feat_receipt_path = PUBLIC_RECEIPT_DIR / "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json"
        if common.sha256_file(feat_receipt_path) != common.EXPECTED_E1A_FEATURE_RECEIPT_SHA:
            raise ValueError("A1E1A feature receipt hash mismatch")
        feat_receipt = json.loads(feat_receipt_path.read_text(encoding="utf-8"))
        raw = _load_raw_a1e1a_features(feat_receipt)
        transformed = _transform_all_roles(raw, stats)
        role_data_by_D = _make_role_data(transformed)
        mods = adapters.load_official_modules(Path(args.lsmi_root))
        torch.set_num_threads(1)
        utils = mods["utils"]
        loaders_by_D: dict[int, dict[str, Any]] = {}
        loader_checks_by_D: dict[int, dict[str, Any]] = {}
        for D in common.DIMS:
            loaders_by_D[D] = {role: adapters.make_loader(utils, role_data_by_D[D][role], common.BATCH_SIZE) for role in common.ROLES}
            checks = {role: adapters.verify_loader_order(loaders_by_D[D][role], role_data_by_D[D][role]) for role in common.ROLES}
            if not all(v["order_labels_exact"] for v in checks.values()):
                raise ValueError(f"Role loader order/labels check failed D={D}")
            loader_checks_by_D[D] = checks
        # Source_train class prior baseline (same labels all D).
        train_counts = np.zeros(common.N_CLASSES, dtype=np.float64)
        ytr = transformed["labels"]["source_train"]
        for c in range(common.N_CLASSES):
            train_counts[c] = float(np.sum(ytr == c))
        p_train = train_counts / float(common.ROLE_COUNTS["source_train"])
        if not np.all(p_train > 0.0) or abs(float(p_train.sum()) - 1.0) > 1e-12:
            raise ValueError("Invalid source_train class prior")
        noinfo_by_D_role: dict[str, Any] = {}
        for D in common.DIMS:
            for role in common.ROLES:
                loader = loaders_by_D[D][role]
                uni = adapters.noinfo_uniform_baseline_from_loader(loader, common.N_CLASSES)
                pri = adapters.constant_baseline_from_loader(loader, p_train, common.N_CLASSES)
                # Independent class-count formula check for prior baseline CE.
                counts = {k: int(v) for k, v in loader_checks_by_D[D][role]["class_counts"].items()}
                nrow = common.ROLE_COUNTS[role]
                ce_formula = float(sum(counts.get(str(c), 0) / nrow * (-np.log(p_train[c])) for c in range(common.N_CLASSES)))
                if abs(ce_formula - pri["ce_nats"]) > 1e-5:
                    raise ValueError(f"Prior baseline CE formula mismatch D={D} {role}")
                if abs(uni["ce_nats"] - float(np.log(common.N_CLASSES))) > 1e-12 or abs(uni["official_mi_proxy_mean_nats"]) > 1e-12:
                    raise ValueError("Uniform no-info baseline formula violated")
                noinfo_by_D_role[f"D{D}/{role}"] = {
                    "uniform": uni,
                    "prior": pri,
                    "prior_ce_class_count_formula_diff": float(abs(ce_formula - pri["ce_nats"])),
                    "loader_order_labels_exact": bool(loader_checks_by_D[D][role]["order_labels_exact"]),
                }
        specs = common.all_trajectory_specs()
        spec_by_tid = {s["trajectory_id"]: s for s in specs}
        trajectory_results: dict[str, Any] = {}
        pointwise_meta: dict[str, Any] = {}
        failed_eval: list[dict[str, Any]] = []
        for tid, rec in selection["trajectory_records"].items():
            spec = spec_by_tid[tid]
            D = int(spec["D"]); H = int(spec["H"]); wd = float(spec["weight_decay"]); seed = int(spec["seed"])
            if rec.get("status") != "REAL_TRAJECTORY_COMPLETED" or rec.get("valid_for_selection") is not True:
                failed_eval.append({"trajectory_id": tid, "status": rec.get("status"), "reason": "no valid completed selected checkpoint"})
                continue
            sel_epoch = int(rec["selected_epoch"])
            state_dir = stage / "real_v1/checkpoints" / tid
            disc_obj = adapters.load_state_bundle(state_dir / f"epoch_{sel_epoch:02d}_discriminators.pt")
            ent_obj = adapters.load_state_bundle(state_dir / f"epoch_{sel_epoch:02d}_entropies.pt")
            expected_files = rec["checkpoint_state_files"][str(sel_epoch)]
            if disc_obj["state_hash"] != expected_files["discriminators"]["state_hash"] or ent_obj["state_hash"] != expected_files["entropies"]["state_hash"]:
                raise ValueError(f"Selected checkpoint state hash mismatch vs selection manifest {tid}")
            cfg = adapters._Cfg(seed, common.DISC_EPOCHS, common.ENT_EPOCHS, D, D, common.N_CLASSES, common.BATCH_SIZE, H)
            ev, pw, state_unchanged = _evaluate_models_on_roles(
                mods, cfg, D, role_data_by_D[D], loaders_by_D[D], disc_obj["state_dicts"], ent_obj["state_dicts"]
            )
            pw_path = eval_root / "pointwise" / f"{tid}__all_roles_pointwise_private_v1.npz"
            if pw_path.exists():
                raise FileExistsError(f"Refusing to overwrite pointwise output {pw_path}")
            np.savez(pw_path, **pw)
            pointwise_meta[tid] = {"file_relative": str(pw_path.relative_to(stage)), "sha256": common.sha256_file(pw_path), "keys_count": int(len(pw)), "bytes": int(pw_path.stat().st_size)}
            # CE parity check vs selection source_select metrics.
            sel_rec_ce = rec["checkpoint_source_select_ce"][str(sel_epoch)]
            eval_sel_ce = ev["roles"]["source_select"]["ce_acc"]["ce"]
            sel_ce_diff = float(max(abs(float(sel_rec_ce[k]) - float(eval_sel_ce[k])) for k in ("uni1", "uni2", "joint")))
            if sel_ce_diff > 1e-5:
                raise ValueError(f"Selected source_select CE differs from selection diagnostics {tid}: {sel_ce_diff}")
            # Validity and gaps.
            ce_train = ev["roles"]["source_train"]["ce_acc"]["ce"]
            ce_select = ev["roles"]["source_select"]["ce_acc"]["ce"]
            ce_assess = ev["roles"]["source_assess"]["ce_acc"]["ce"]
            ce_dev = ev["roles"]["development_assess"]["ce_acc"]["ce"]
            all_finite_roles = bool(
                all(
                    np.isfinite(float(v))
                    for role in common.ROLES
                    for v in list(ev["roles"][role]["ce_acc"]["ce"].values()) + list(ev["roles"][role]["estimates_nats"].values())
                )
                and all(np.all(np.isfinite(v)) for v in pw.values())
            )
            numerical_ok = bool(
                all_finite_roles
                and ev["identity_all_roles_ok"]
                and state_unchanged
                and ev["objective_fidelity_source_select"]["all_ok"]
            )
            heldout_ce_ok = bool(
                float(ce_select["joint"]) <= common.HELDOUT_CE_CEILING
                and float(ce_assess["joint"]) <= common.HELDOUT_CE_CEILING
                and float(ce_dev["joint"]) <= common.HELDOUT_CE_CEILING
            )
            gap_select_train = float(float(ce_select["joint"]) - float(ce_train["joint"]))
            gap_ok = bool(gap_select_train <= common.SELECT_TRAIN_GAP_MAX)
            qualified_traj = bool(numerical_ok and heldout_ce_ok and gap_ok)
            pri_role = {role: noinfo_by_D_role[f"D{D}/{role}"]["prior"] for role in common.ROLES}
            uniform_role = {role: noinfo_by_D_role[f"D{D}/{role}"]["uniform"] for role in common.ROLES}
            generalization_gaps = {}
            baseline_relative = {}
            for comp in ("uni1", "uni2", "joint"):
                generalization_gaps[comp] = {
                    "source_select_minus_source_train": float(ce_select[comp] - ce_train[comp]),
                    "source_assess_minus_source_train": float(ce_assess[comp] - ce_train[comp]),
                    "source_assess_minus_source_select": float(ce_assess[comp] - ce_select[comp]),
                    "development_assess_minus_source_train": float(ce_dev[comp] - ce_train[comp]),
                    "development_assess_minus_source_select": float(ce_dev[comp] - ce_select[comp]),
                }
                baseline_relative[comp] = {
                    "minus_prior_constant_baseline": {
                        role: float((ce_train if role == "source_train" else ce_select if role == "source_select" else ce_assess if role == "source_assess" else ce_dev)[comp] - pri_role[role]["ce_nats"])
                        for role in common.ROLES
                    },
                    "minus_uniform_constant_baseline": {
                        role: float((ce_train if role == "source_train" else ce_select if role == "source_select" else ce_assess if role == "source_assess" else ce_dev)[comp] - uniform_role[role]["ce_nats"])
                        for role in common.ROLES
                    },
                }
            trajectory_results[tid] = {
                "trajectory": spec,
                "selected_epoch": sel_epoch,
                "selected_selection_score_sum_ce_nats": float(rec["selected_selection_score_sum_ce_nats"]),
                "roles": ev["roles"],
                "all_roles_finite": all_finite_roles,
                "identity_all_roles_ok": bool(ev["identity_all_roles_ok"]),
                "state_unchanged_all_roles": bool(state_unchanged),
                "objective_fidelity_source_select": ev["objective_fidelity_source_select"],
                "selected_source_select_ce_parity_vs_selection_manifest_max_diff": sel_ce_diff,
                "generalization_gaps": generalization_gaps,
                "baseline_relative_ce": baseline_relative,
                "validity": {
                    "numerical_ok": numerical_ok,
                    "heldout_joint_ce_ok": heldout_ce_ok,
                    "source_select_minus_train_gap_nats": gap_select_train,
                    "source_select_minus_train_gap_ok": gap_ok,
                    "qualified_trajectory": qualified_traj,
                },
                "pointwise_file": pointwise_meta[tid],
            }

        # E1C comparator epoch-30 all-role parity (D512 H64 wd0 seeds0-2).
        e1c_pub_path = PUBLIC_RECEIPT_DIR / "A1E1C_LSMI_INFORMATION_RECEIPT.json"
        if common.sha256_file(e1c_pub_path) != common.EXPECTED_A1E1C_LSMI_PUBLIC_SHA:
            raise ValueError("E1C LSMI public receipt hash mismatch")
        e1c_pub = json.loads(e1c_pub_path.read_text(encoding="utf-8"))
        e1c_comp: dict[str, Any] = {
            "per_seed": {},
            "max_abs_diff_ce_nats": 0.0,
            "max_abs_diff_lsmi_estimate_nats": 0.0,
            "ce_tolerance_nats": common.E1C_COMPARATOR_TOL,
            "all_ce_within_tol": True,
            "lsmi_estimate_exact_parity_required": False,
            "lsmi_estimate_comparison_note": "A2-L entropy initialization uses source_train-only pre-entropy CE eval call order (2 selection roles) to preserve source_assess/development_assess isolation before selection; E1C real used 4-role pre-entropy evaluation. Discriminator states/CE match E1C; LSMI decomposition differences are reported descriptively, not forced equal and never used for reselection.",
        }
        e1c_max_ce_diff = 0.0
        e1c_max_est_diff = 0.0
        for seed in (0, 1, 2):
            tid = f"D512_H64_wd0p00_s{seed}"
            cfg = adapters._Cfg(seed, common.DISC_EPOCHS, common.ENT_EPOCHS, 512, 512, common.N_CLASSES, common.BATCH_SIZE, 64)
            state_dir = stage / "real_v1/checkpoints" / tid
            disc_obj = adapters.load_state_bundle(state_dir / "epoch_30_discriminators.pt")
            ent_obj = adapters.load_state_bundle(state_dir / "epoch_30_entropies.pt")
            ev, pw, state_unchanged = _evaluate_models_on_roles(
                mods, cfg, 512, role_data_by_D[512], loaders_by_D[512], disc_obj["state_dicts"], ent_obj["state_dicts"]
            )
            pw_path = eval_root / "e1c_comparator" / f"{tid}__epoch30_all_roles_pointwise_private_v1.npz"
            if pw_path.exists():
                raise FileExistsError(f"Refusing to overwrite E1C comparator pointwise output {pw_path}")
            np.savez(pw_path, **pw)
            seed_rec = {"roles": ev["roles"], "state_unchanged": bool(state_unchanged), "pointwise_file": {"relative": str(pw_path.relative_to(stage)), "sha256": common.sha256_file(pw_path), "keys_count": len(pw)}} 
            diffs = {}
            ce_diffs = {}
            for role in common.ROLES:
                ref_est = e1c_pub["real_data_per_seed"][str(seed)]["estimates_by_role_nats"][role]
                got_est = ev["roles"][role]["estimates_nats"]
                for comp in ("R", "U1", "U2", "S"):
                    dd = abs(float(got_est[comp]) - float(ref_est[comp]))
                    diffs[f"{role}/{comp}"] = dd
                    e1c_max_est_diff = max(e1c_max_est_diff, dd)
                ref_ce = e1c_pub["real_data_per_seed"][str(seed)]["final_metrics"][role]["ce"]
                got_ce = ev["roles"][role]["ce_acc"]["ce"]
                for comp in ("uni1", "uni2", "joint"):
                    dd = abs(float(got_ce[comp]) - float(ref_ce[comp]))
                    ce_diffs[f"{role}/ce_{comp}"] = dd
                    e1c_max_ce_diff = max(e1c_max_ce_diff, dd)
            if not state_unchanged or not ev["identity_all_roles_ok"]:
                raise ValueError(f"E1C comparator state/identity check failed seed {seed}")
            seed_rec["abs_diffs_lsmi_estimates_vs_preserved_e1c"] = diffs
            seed_rec["abs_diffs_ce_vs_preserved_e1c"] = ce_diffs
            e1c_comp["per_seed"][str(seed)] = seed_rec
        e1c_comp["max_abs_diff_ce_nats"] = float(e1c_max_ce_diff)
        e1c_comp["max_abs_diff_lsmi_estimate_nats"] = float(e1c_max_est_diff)
        e1c_comp["all_ce_within_tol"] = bool(e1c_max_ce_diff <= common.E1C_COMPARATOR_TOL)
        if not e1c_comp["all_ce_within_tol"]:
            raise RuntimeError(f"E1C comparator all-role discriminator CE parity exceeded tolerance: {e1c_max_ce_diff}")
        # Preserved E1C aggregate summary (seeds0-4, unchanged) for comparison context.
        e1c_preserved_summary = {
            role: {
                comp: {
                    "mean_nats": float(e1c_pub["real_data_aggregate_by_role"][role][comp]["mean_nats"]),
                    "std_readout_seed_nats": float(e1c_pub["real_data_aggregate_by_role"][role][comp]["std_readout_seed_nats"]),
                    "n_positive_seeds": int(e1c_pub["real_data_aggregate_by_role"][role][comp]["n_positive_seeds"]),
                    "n_negative_seeds": int(e1c_pub["real_data_aggregate_by_role"][role][comp]["n_negative_seeds"]),
                }
                for comp in ("R", "U1", "U2", "S")
            }
            for role in common.ROLES
        }

        # Sensitivity aggregation across all evaluated selected trajectories.
        def aggregate(records: dict[str, Any]) -> dict[str, Any]:
            if not records:
                return {"n_trajectories": 0}
            out = {"n_trajectories": len(records)}
            for role in common.ROLES:
                out[role] = {}
                for comp in ("uni1", "uni2", "joint"):
                    vals = [float(r["roles"][role]["ce_acc"]["ce"][comp]) for r in records.values()]
                    out[role][f"ce_{comp}"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "per_traj": vals}
                for comp in ("R", "U1", "U2", "S"):
                    vals = [float(r["roles"][role]["estimates_nats"][comp]) for r in records.values()]
                    out[role][f"{comp}_nats"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "n_negative": int(sum(1 for v in vals if v < 0.0)), "n_positive": int(sum(1 for v in vals if v > 0.0))}
            out["qualified_trajectory_count"] = int(sum(1 for r in records.values() if r["validity"]["qualified_trajectory"]))
            out["numerical_ok_count"] = int(sum(1 for r in records.values() if r["validity"]["numerical_ok"]))
            out["heldout_ce_ok_count"] = int(sum(1 for r in records.values() if r["validity"]["heldout_joint_ce_ok"]))
            out["gap_ok_count"] = int(sum(1 for r in records.values() if r["validity"]["source_select_minus_train_gap_ok"]))
            return out

        cell_aggregates: dict[str, Any] = {}
        for D in common.DIMS:
            for H in common.HIDDEN_DIMS:
                for wd in common.WEIGHT_DECAYS:
                    cell = {tid: r for tid, r in trajectory_results.items() if int(r["trajectory"]["D"]) == D and int(r["trajectory"]["H"]) == H and float(r["trajectory"]["weight_decay"]) == wd}
                    cell_aggregates[f"D{D}_H{H}_wd{wd:.2f}"] = aggregate(cell)
        marginal_D = {f"D{D}": aggregate({tid: r for tid, r in trajectory_results.items() if int(r["trajectory"]["D"]) == D}) for D in common.DIMS}
        marginal_H = {f"H{H}": aggregate({tid: r for tid, r in trajectory_results.items() if int(r["trajectory"]["H"]) == H}) for H in common.HIDDEN_DIMS}
        marginal_wd = {f"wd{wd:.2f}": aggregate({tid: r for tid, r in trajectory_results.items() if float(r["trajectory"]["weight_decay"]) == wd}) for wd in common.WEIGHT_DECAYS}
        primary_tid = selection["primary_selected_trajectory_id"]
        primary_result = trajectory_results.get(primary_tid)
        l1_pub_path = PUBLIC_RECEIPT_DIR / "A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT.json"
        if not l1_pub_path.is_file():
            raise FileNotFoundError("L1 synthetic receipt missing")
        l1_pub = json.loads(l1_pub_path.read_text(encoding="utf-8"))
        l1_ok = l1_pub.get("status") == "A2L_L1_SYNTHETIC_QUALIFICATION_PASSED" and l1_pub.get("all_gates_passed") is True
        any_qualified = any(r["validity"]["qualified_trajectory"] for r in trajectory_results.values())
        if not l1_ok:
            provisional = "NOT_QUALIFIED"
        elif primary_result is not None and primary_result["validity"]["qualified_trajectory"]:
            provisional = "QUALIFIED"
        elif any_qualified:
            provisional = "PARTIALLY_QUALIFIED"
        else:
            provisional = "NOT_QUALIFIED"
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a2l_l2_evaluation_private_v1",
            "status": "A2L_L2_POST_SELECTION_EXPLORATORY_EVALUATION_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "selection_public_receipt_sha256": sel_sha,
            "selection_private_manifest_sha256": common.sha256_file(sel_priv_path),
            "selection_verified_before_assessment_raw_feature_open": True,
            "assessment_raw_feature_files_opened": 4,
            "assessment_roles_evaluated_exploratory_after_selection_freeze": list(common.ASSESSMENT_ROLES),
            "preprocessing_replay": {
                "source_role_saved_checks_ok": transformed["source_role_saved_checks_ok"],
                "e1c_d512_standardized_parity": transformed["e1c_d512_standardized_parity"],
                "raw_feature_hashes": transformed["raw_feature_hashes"],
                "roles_loaded": transformed["roles_loaded"],
            },
            "loader_checks_by_D": {str(D): loader_checks_by_D[D] for D in common.DIMS},
            "source_train_class_prior": p_train.tolist(),
            "noinfo_baselines_by_D_role": noinfo_by_D_role,
            "trajectory_results": trajectory_results,
            "failed_eval_or_failed_fits": failed_eval,
            "e1c_comparator_epoch30_all_roles": e1c_comp,
            "preserved_e1c_aggregate_summary": e1c_preserved_summary,
            "sensitivity_aggregates": {"cells": cell_aggregates, "D": marginal_D, "H": marginal_H, "weight_decay": marginal_wd},
            "primary_selected_trajectory_id": primary_tid,
            "primary_selected_trajectory_result": primary_result,
            "l1_all_gates_passed": bool(l1_ok),
            "provisional_classification_before_L3_replay_verification": provisional,
            "classification_requires_L3_replay_confirmation": True,
            "classification_criteria_frozen": {
                "QUALIFIED": "L1 hard gates pass AND primary selected trajectory qualified",
                "PARTIALLY_QUALIFIED": "L1 hard gates pass AND primary fails but >=1 trajectory passes",
                "NOT_QUALIFIED": "L1 fails OR no trajectory passes",
                "final_includes_L3_replay_verification": True,
            },
            "no_selection_using_I_EMAP_synergy": True,
            "no_generalization_beyond_tested_settings": True,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        priv_path = eval_root / "evaluation_private_v1.json"
        if priv_path.exists():
            raise FileExistsError("Refusing to overwrite existing evaluation private result")
        priv_path.write_text(json.dumps(common.json_safe(private), indent=2), encoding="utf-8")
        public = dict(private)
        public["schema_version"] = "paper_a_a2l_l2_real_data_qualification_receipt_v1"
        public["status"] = "A2L_L2_REAL_DATA_QUALIFICATION_COMPLETED_PROVISIONAL_CLASSIFICATION_PENDING_L3_REPLAY"
        public["private_results_sha256"] = common.sha256_file(priv_path)
        public["private_artifact_namespace"] = "acmmm-data/paper_a-a2l/real_v1/eval_v1"
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing L2 public receipt")
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log = common.write_versioned_log(log_root, "a2l_evaluate_selected_formal_run", json.dumps({
            "status": public["status"],
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "n_evaluated_trajectories": len(trajectory_results),
            "primary_selected_trajectory_id": primary_tid,
            "provisional_classification": provisional,
            "e1c_comparator_max_all_role_ce_diff_nats": e1c_max_ce_diff,
            "e1c_comparator_max_lsmi_estimate_diff_descriptive_nats": e1c_max_est_diff,
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
        }, indent=2))
        print(json.dumps({
            "status": public["status"],
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "n_evaluated_trajectories": len(trajectory_results),
            "primary_selected_trajectory_id": primary_tid,
            "provisional_classification": provisional,
            "e1c_comparator_max_all_role_ce_diff_nats": e1c_max_ce_diff,
            "e1c_comparator_max_lsmi_estimate_diff_descriptive_nats": e1c_max_est_diff,
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
            "log": str(log),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "a2l_evaluate_selected_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
