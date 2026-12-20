"""A1-E1B B1 real-data predictive interaction diagnostics.

Runs only after the B0 pre-score freeze receipt passes. Fits frozen approved
unimodal/additive/interactive families on source_train, selects comparators on
source_select group-macro NLL only, calibrates temperatures on source_select
under both micro and group_macro objectives, evaluates source_assess (primary)
and development_assess (secondary), computes matched-support official EMAP,
CC/GC donor interventions with actual changed-feature fractions, fixed
unimodal-error subsets, observable nuisance and privileged oracle controls,
separate adapted frozen-feature SynIB vanilla reference, and frozen Gate I
screening criteria. Persists private states/logits/calibration/subsets/donors
externally and aggregate-only public-safe receipts. No PID/LSMI, backbone
training, downloads, or confirmation access.
"""

from __future__ import annotations

import argparse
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
EXPECTED_FREEZE_RECEIPT_SHA = None  # verified dynamically from public receipt + private hash
EXPECTED_BASE_HEAD = "7982804a77b0a4535bce958d05f5cb30767ab716"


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


def _flatten_metrics_by_objective(metrics: dict[str, Any], model: str) -> dict[str, Any]:
    """metrics[objective][role][model] -> objective -> role -> metrics (single model)."""
    return {
        objective: {role: metrics[objective][role][model] for role in ("source_select", "source_assess", "development_assess")}
        for objective in ("raw", "micro", "group_macro")
    }


def _flatten_metrics_all_models(metrics: dict[str, Any], models: tuple[str, ...] | list[str]) -> dict[str, Any]:
    """metrics[objective][role][model] -> objective -> role -> model -> metrics."""
    return {
        objective: {
            role: {m: metrics[objective][role][m] for m in models}
            for role in ("source_select", "source_assess", "development_assess")
        }
        for objective in ("raw", "micro", "group_macro")
    }


def _public_synib_reference(syn: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "synib_vanilla_frozen_feature",
        "explicitly_not_official_end_to_end_training": True,
        "reported_separately_not_selected": True,
        "model_state_sha256": syn["model_state_sha256"],
        "training_summary": syn["training_summary"],
        "config": syn["config"],
        "temperature_objectives": syn["temperature_objectives"],
        "metrics": syn["metrics"],
    }


def _aggregate_interventions(seed_details: dict[int, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"roles_modes": {}}
    for s in sorted(seed_details):
        det = seed_details[s]
        inter = det["q0_result"]["interventions"]
        for ikey, meta in inter.items():
            role = meta["role"]
            mode = meta["mode"]
            key = f"{role}__{mode}"
            rec = out["roles_modes"].setdefault(key, {"role": role, "mode": mode, "per_seed": {}, "shift_summary": {}})
            rec["per_seed"][str(s)] = {
                "seed_used": int(meta["seed_used"]),
                "status": meta["status"],
                "effective": bool(meta["effective"]),
                "reason": meta["reason"],
                "n_total": int(meta["n_total"]),
                "n_changed_pairs": int(meta["changed_pair_count"]),
                "changed_pair_fraction": float(meta["changed_pair_fraction"]),
                "n_changed_features": int(meta["changed_feature_count"]),
                "changed_feature_fraction": float(meta["changed_feature_fraction"]),
                "n_strata": int(meta["n_strata"]),
                "n_singleton_strata": int(meta["n_singleton_strata"]),
                "n_eligible_samples": int(meta["n_eligible_samples"]),
                "effective_strata": int(meta["effective_strata"]),
                "donor_verified_all": bool(meta["all_verified"]),
                "donor_sha256": meta["donor_sha256"],
                "unimodal_a_max_abs_logit_diff": float(meta["unimodal_a_max_abs_logit_diff"]),
                "shifts_group_macro_nll": {m: float(v) for m, v in meta["shifts_group_macro_nll"].items()},
            }
    # Aggregate shift mean/std/min/max across seeds per model.
    for key, rec in out["roles_modes"].items():
        models = sorted(next(iter(rec["per_seed"].values()))["shifts_group_macro_nll"].keys())
        rec["shift_summary"] = {}
        for m in models:
            vals = [rec["per_seed"][str(s)]["shifts_group_macro_nll"][m] for s in sorted(seed_details)]
            rec["shift_summary"][m] = {
                "mean": float(np.mean(vals)),
                "std_readout_seed": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "per_seed": [float(v) for v in vals],
            }
        rec["all_seeds_donor_verified"] = bool(all(v["donor_verified_all"] for v in rec["per_seed"].values()))
        rec["all_seeds_effective"] = bool(all(v["effective"] and v["status"] == "effective" for v in rec["per_seed"].values()))
        rec["all_seeds_actual_changed_features_positive"] = bool(all(v["n_changed_features"] > 0 for v in rec["per_seed"].values()))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--a1e1a-root", type=Path, default=A1E1A_ROOT_DEFAULT)
    parser.add_argument("--e0r2-root", type=Path, default=E0R2_ROOT_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=None)
    parser.add_argument("--predictive-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json")
    parser.add_argument("--nuisance-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1B_NUISANCE_INTERVENTION_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root) if args.log_root is not None else stage / "logs_v1"
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("TORCH_NUM_THREADS", "1")
        torch.set_num_threads(1)
        sys.path.insert(0, str(WORKTREE))
        from acmmm.paper_a import a1e1b_core as core
        from acmmm.paper_a import a1e1b_pre_score_freeze as freeze_mod
        from acmmm.til.baselines.models_v2 import select_group_stratified_subset

        # Require passing pre-score freeze receipt and matching private data before any scoring.
        freeze_pub_path = PUBLIC_RECEIPT_DIR / "A1E1B_PRE_SCORE_FREEZE_RECEIPT.json"
        if not freeze_pub_path.is_file():
            raise FileNotFoundError("Pre-score freeze receipt missing; run B0 freeze before scoring")
        freeze_pub = json.loads(freeze_pub_path.read_text(encoding="utf-8"))
        if freeze_pub.get("status") != "PRE_SCORE_PROTOCOL_FROZEN_VERIFIED" or freeze_pub.get("all_pre_score_checks_passed") is not True:
            raise ValueError("Pre-score freeze receipt not passing")
        freeze_priv_path = stage / "reference_v1/pre_score_freeze_private_v1.json"
        if sha256_file(freeze_priv_path) != freeze_pub["private_results_sha256"]:
            raise ValueError("Pre-score freeze private receipt hash mismatch")
        freeze_priv = json.loads(freeze_priv_path.read_text(encoding="utf-8"))
        if freeze_priv.get("all_pre_score_checks_passed") is not True:
            raise ValueError("Pre-score private freeze checks not passing")
        head_now = subprocess.check_output(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], text=True).strip()
        if head_now != EXPECTED_BASE_HEAD or head_now != freeze_pub["base_head"]:
            raise ValueError("Worktree HEAD differs from frozen base")
        # Freeze contract consistency against current core constants and code hashes.
        frozen_contract = freeze_pub["frozen_contract"]
        if frozen_contract["hyperparameters"] != core.HYPERPARAMS:
            raise ValueError("Frozen hyperparameters differ from current diagnostics code")
        if frozen_contract["seeds"] != list(core.SEEDS) or frozen_contract["approved_families"] != list(core.APPROVED_MODELS):
            raise ValueError("Frozen seeds/families differ from current diagnostics code")
        for rel, expected_sha in frozen_contract.get("code_hashes_at_freeze", {}).items():
            got = sha256_file(WORKTREE / rel)
            if got != expected_sha:
                raise ValueError(f"A1-E1B code changed after pre-score freeze: {rel}")
        # Scope output namespace must not already contain formal diagnostics.
        diag_root = stage / "diagnostics_v1"
        if diag_root.exists() and any(diag_root.iterdir()):
            raise ValueError(f"Refusing to overwrite non-empty diagnostics directory {diag_root}")

        bundle, metadata, manifest_summary, provenance = core.load_and_verify_dataset(
            a1e1a_root=args.a1e1a_root,
            e0r2_root=args.e0r2_root,
        )
        # Verify pre-score frozen provenance matches current loaded inputs.
        fp = freeze_priv["provenance"]
        if provenance["bundle_manifest_sha256"] != fp["bundle_manifest_sha256"]:
            raise ValueError("Bundle manifest differs from pre-score freeze")
        if provenance["feature_hashes"] != fp["feature_hashes"]:
            raise ValueError("Feature hashes differ from pre-score freeze")
        role_indices = {r: bundle.role_indices(r) for r in core.ROLES}
        diag_root.mkdir(parents=True, exist_ok=True)

        control_feature_matrices = core.build_control_feature_matrices(metadata)
        oracle_logits_all = core.build_oracle_control_logits(metadata, bundle)
        targets_by_role = {r: metadata["target"][role_indices[r]] for r in core.EVAL_ROLES}
        groups_by_role = {r: metadata["groups"][role_indices[r]] for r in core.EVAL_ROLES}

        seed_details: dict[int, dict[str, Any]] = {}
        primary_seed_results: dict[int, dict[str, Any]] = {}
        primary_seed_summaries: dict[int, dict[str, Any]] = {}
        control_results_by_seed: dict[int, dict[str, Any]] = {}
        residualized_results_by_seed: dict[int, dict[str, Any]] = {}
        synib_logits_by_seed: dict[int, dict[str, np.ndarray]] = {}
        syn_details: dict[int, dict[str, Any]] = {}
        structural_checks: dict[str, bool] = {}

        # Privileged oracle controls (deterministic source_train-only lookup; separate diagnostics).
        oracle_cal = core.compute_temperature_and_calibrated_metrics(
            oracle_logits_all, targets_by_role, groups_by_role, core.ORACLE_KEYS, bounds=tuple(core.HYPERPARAMS["temp_log_bounds"])
        )
        oracle_results = {
            "definition": "Privileged source_train-only Laplace-smoothed empirical conditional-label log-probability lookup; oracle_true_label_identity is true-label one-hot upper bound. Never ordinary predictive features.",
            "not_seed_fitted": True,
            "temperature_objectives": oracle_cal["temperature_objectives"],
            "metrics": _flatten_metrics_all_models(oracle_cal["metrics"], core.ORACLE_KEYS),
        }
        controls_root = diag_root / "controls"
        controls_root.mkdir(parents=True, exist_ok=True)
        oracle_logits_path = controls_root / "oracle_logits_private.npz"
        oracle_npz = {f"{m}__{role}": oracle_logits_all[m][role] for m in core.ORACLE_KEYS for role in core.EVAL_ROLES}
        np.savez(oracle_logits_path, **oracle_npz)
        oracle_logits_path_sha = sha256_file(oracle_logits_path)

        for seed in core.SEEDS:
            seed_t0 = time.time()
            seed_dir = diag_root / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=False)
            # Primary approved families through verified Q0/A1-P adapter with CC and GC.
            state_path = seed_dir / "state.pt"
            cfg = core.make_diagnostic_config(seed)
            q0_res, arrays = core.run_q0_diagnostic(bundle, cfg, state_path=state_path, emap_subset_seeds=None)
            if q0_res.get("confirmation_authorized") is not False or q0_res.get("confirmation_present") is not False:
                raise ValueError("Confirmation role unexpectedly present/authorized in primary run")
            state_sha = sha256_file(state_path)
            if state_sha != q0_res["state_sha256"]:
                raise ValueError("Primary state file hash mismatch")
            # Save only predictions/donors/EMAP arrays (never duplicate feature arrays).
            array_keys = [k for k in sorted(arrays.keys()) if k.startswith("pred__") or k.startswith("donor__") or k.startswith("emap__")]
            arrays_path = seed_dir / "arrays_private.npz"
            np.savez(arrays_path, **{k: arrays[k] for k in array_keys})
            arrays_sha = sha256_file(arrays_path)

            # Extended metrics raw/micro/group_macro from saved prediction arrays.
            logits_by_model_role: dict[str, dict[str, np.ndarray]] = {
                m: {role: np.asarray(arrays[f"pred__{role}__{m}"], dtype=np.float32) for role in core.EVAL_ROLES}
                for m in core.APPROVED_MODELS
            }
            cal = core.compute_temperature_and_calibrated_metrics(
                logits_by_model_role, targets_by_role, groups_by_role, core.APPROVED_MODELS,
                bounds=tuple(core.HYPERPARAMS["temp_log_bounds"]),
            )
            # Verify micro temperature/objectives match Q0 result exactly.
            for m in core.APPROVED_MODELS:
                micro_a1p = q0_res["temperatures"][m]
                micro_new = cal["temperature_objectives"][m]["objectives"]["micro"]
                if abs(float(micro_a1p["temperature"]) - float(micro_new["temperature"])) > 1e-5:
                    raise ValueError(f"Temperature micro mismatch vs Q0 for {m} seed {seed}")
                if abs(float(micro_a1p["objective_opt_unclipped_micro"]) - float(micro_new["objective_opt_selected"])) > 1e-7:
                    raise ValueError(f"Temperature objective mismatch vs Q0 for {m} seed {seed}")
            # Decompositions for raw/micro/group_macro using own extended metrics.
            sel_uni = q0_res["selected_uni"]
            sel_add = q0_res["selected_add"]
            decomp: dict[str, Any] = {"raw": {}, "micro": {}, "group_macro": {}}
            max_identity_err = 0.0
            for objective in ("raw", "micro", "group_macro"):
                for role in core.OUTCOME_ROLES:
                    block = core.decomposition_from_role_metrics(cal["metrics"][objective][role], sel_uni, sel_add)
                    decomp[objective][role] = block
                    max_identity_err = max(max_identity_err, abs(block["M"] - block["U"] - block["I"]))
            if max_identity_err > 1e-12:
                raise ValueError(f"Decomposition identity error {max_identity_err}")
            # Verify adapter raw/micro decomposition matches extended recomputation.
            for role in core.OUTCOME_ROLES:
                for obj_name, key in (("raw", "raw"), ("micro", "calibrated")):
                    a_d = q0_res["decomposition"][role][key]
                    n_d = decomp[obj_name][role]
                    for kk in ("U", "I", "M"):
                        if abs(float(a_d[kk]) - float(n_d[kk])) > 1e-12:
                            raise ValueError(f"Decomposition mismatch Q0 vs extended {role} {obj_name} {kk}")
            # Comparator selection independent check from metrics.
            sel_nll = {
                m: float(cal["metrics"]["raw"]["source_select"][m]["nll_unclipped_group_macro"])
                for m in core.APPROVED_MODELS
            }
            calc_uni = min(core.UNI_POOL, key=lambda m: sel_nll[m])
            calc_add = min(core.ADD_POOL, key=lambda m: sel_nll[m])
            if calc_uni != sel_uni or calc_add != sel_add:
                raise ValueError("Source_select comparator selection mismatch")
            # Extended matched-support EMAP metrics.
            emap_extended: dict[str, Any] = {}
            for role in core.OUTCOME_ROLES:
                em = q0_res["emap"][role]
                sub = np.asarray(em["subset_indices"], dtype=np.int64)
                y_r = targets_by_role[role]
                g_r = groups_by_role[role]
                proj = np.asarray(arrays[f"emap__{role}__projected_int_erm"], dtype=np.float32)
                orig = np.asarray(arrays[f"emap__{role}__original_int_erm_subset"], dtype=np.float32)
                if proj.shape != (len(sub), core.N_CLASSES) or orig.shape != (len(sub), core.N_CLASSES):
                    raise ValueError("EMAP array shape mismatch")
                if not np.all(np.isfinite(proj)) or not np.all(np.isfinite(orig)):
                    raise ValueError("Nonfinite EMAP arrays")
                if len(np.unique(sub)) != len(sub) or np.any(sub < 0) or np.any(sub >= len(y_r)):
                    raise ValueError("Invalid EMAP subset indices")
                if not np.array_equal(sub, np.sort(sub)):
                    raise ValueError("EMAP subset not sorted deterministic")
                if not np.array_equal(sub, select_group_stratified_subset(g_r, max_n=int(cfg.emap_max_n), seed=int(seed))):
                    raise ValueError("EMAP subset selector mismatch")
                T_micro = float(cal["temperature_objectives"]["int_erm"]["objectives"]["micro"]["temperature"])
                T_gm = float(cal["temperature_objectives"]["int_erm"]["objectives"]["group_macro"]["temperature"])
                m_proj = core.compute_extended_metrics(proj, y_r[sub], g_r[sub], core.N_CLASSES)
                m_orig = core.compute_extended_metrics(orig, y_r[sub], g_r[sub], core.N_CLASSES)
                m_proj_micro = core.compute_extended_metrics(proj.astype(np.float64) / T_micro, y_r[sub], g_r[sub], core.N_CLASSES)
                m_orig_micro = core.compute_extended_metrics(orig.astype(np.float64) / T_micro, y_r[sub], g_r[sub], core.N_CLASSES)
                m_proj_gm = core.compute_extended_metrics(proj.astype(np.float64) / T_gm, y_r[sub], g_r[sub], core.N_CLASSES)
                m_orig_gm = core.compute_extended_metrics(orig.astype(np.float64) / T_gm, y_r[sub], g_r[sub], core.N_CLASSES)
                gap_raw = float(m_proj["nll_unclipped_group_macro"] - m_orig["nll_unclipped_group_macro"])
                gap_micro = float(m_proj_micro["nll_unclipped_group_macro"] - m_orig_micro["nll_unclipped_group_macro"])
                gap_gm = float(m_proj_gm["nll_unclipped_group_macro"] - m_orig_gm["nll_unclipped_group_macro"])
                if abs(gap_raw - float(em["gap_group_macro_nll"])) > 1e-12:
                    raise ValueError("EMAP raw gap mismatch vs adapter")
                if abs(gap_micro - float(em["gap_calibrated_group_macro_nll"])) > 1e-12:
                    raise ValueError("EMAP calibrated micro gap mismatch vs adapter")
                emap_extended[role] = {
                    "seed": int(seed),
                    "max_n": int(cfg.emap_max_n),
                    "n_subset": int(len(sub)),
                    "subset_indices": [int(x) for x in sub.tolist()],
                    "subset_sha256": em["subset_sha256"],
                    "projected_metrics": m_proj,
                    "original_metrics": m_orig,
                    "gap_group_macro_nll": gap_raw,
                    "projected_metrics_calibrated_micro": m_proj_micro,
                    "original_metrics_calibrated_micro": m_orig_micro,
                    "gap_group_macro_nll_calibrated_micro": gap_micro,
                    "projected_metrics_calibrated_group_macro": m_proj_gm,
                    "original_metrics_calibrated_group_macro": m_orig_gm,
                    "gap_group_macro_nll_calibrated_group_macro": gap_gm,
                    "T_int_micro": T_micro,
                    "T_int_group_macro": T_gm,
                    "same_subset_rows_original_and_projected": True,
                    "subset_selector_verified": True,
                }
            # SynIB vanilla frozen-feature reference (separate, not selected).
            syn = core.fit_synib_vanilla_reference(bundle, seed, synib_root=args.synib_root)
            syn_state_path = seed_dir / "synib_vanilla_reference_state.pt"
            torch.save(
                {
                    "schema_version": "paper_a_a1e1b_synib_vanilla_reference_state_v1",
                    "seed": int(seed),
                    "selected_state_dict": syn["model_state"],
                    "normalization_stats": syn["normalization_stats"],
                    "config": syn["config"],
                    "summary": syn["training_summary"],
                },
                syn_state_path,
            )
            syn_state_sha = sha256_file(syn_state_path)
            syn_logits_path = seed_dir / "synib_vanilla_reference_logits_private.npz"
            np.savez(syn_logits_path, **{f"{role}": syn["logits"][role] for role in core.EVAL_ROLES})
            syn_logits_sha = sha256_file(syn_logits_path)
            synib_logits_by_seed[seed] = {role: syn["logits"][role] for role in core.EVAL_ROLES}
            syn_cal = core.compute_temperature_and_calibrated_metrics(
                {"synib_vanilla_frozen_feature": syn["logits"]},
                targets_by_role,
                groups_by_role,
                ("synib_vanilla_frozen_feature",),
                bounds=tuple(core.HYPERPARAMS["temp_log_bounds"]),
            )
            syn_detail = {
                "state_file_relative": f"seed_{seed}/synib_vanilla_reference_state.pt",
                "state_file_sha256": syn_state_sha,
                "logits_file_relative": f"seed_{seed}/synib_vanilla_reference_logits_private.npz",
                "logits_file_sha256": syn_logits_sha,
                "metrics": _flatten_metrics_by_objective(syn_cal["metrics"], "synib_vanilla_frozen_feature"),
                "temperature_objectives": syn_cal["temperature_objectives"]["synib_vanilla_frozen_feature"],
                "training_summary": syn["training_summary"],
                "config": syn["config"],
                "model_state_sha256": syn["model_state_sha256"],
                "history": syn["history"],
            }
            syn_details[seed] = syn_detail

            # Observable nuisance/shortcut control readouts (seeds 0..4).
            ctrl_details: dict[str, Any] = {}
            control_results_by_seed[seed] = {}
            for cname, X in control_feature_matrices.items():
                ctrl = core.fit_control_mlp(X, bundle, seed)
                cstate_path = seed_dir / f"control_{cname}_state.pt"
                torch.save(
                    {
                        "schema_version": "paper_a_a1e1b_nuisance_control_state_v1",
                        "seed": int(seed),
                        "control_name": cname,
                        "feature_names": core.NUISANCE_FEATURE_SETS[cname],
                        "model_state": ctrl["model_state"],
                        "normalization_mean": ctrl["normalization_mean"],
                        "normalization_std": ctrl["normalization_std"],
                        "config": ctrl["config"],
                        "summary": ctrl["training_summary"],
                    },
                    cstate_path,
                )
                cstate_sha = sha256_file(cstate_path)
                clogits_path = seed_dir / f"control_{cname}_logits_private.npz"
                np.savez(clogits_path, **{role: ctrl["logits"][role] for role in core.EVAL_ROLES})
                clogits_sha = sha256_file(clogits_path)
                c_cal = core.compute_temperature_and_calibrated_metrics(
                    {cname: ctrl["logits"]}, targets_by_role, groups_by_role, (cname,),
                    bounds=tuple(core.HYPERPARAMS["temp_log_bounds"]),
                )
                ctrl_details[cname] = {
                    "feature_names": core.NUISANCE_FEATURE_SETS[cname],
                    "state_file_relative": f"seed_{seed}/control_{cname}_state.pt",
                    "state_file_sha256": cstate_sha,
                    "logits_file_relative": f"seed_{seed}/control_{cname}_logits_private.npz",
                    "logits_file_sha256": clogits_sha,
                    "metrics_raw": {role: c_cal["metrics"]["raw"][role][cname] for role in core.EVAL_ROLES},
                    "metrics_calibrated_micro": {role: c_cal["metrics"]["micro"][role][cname] for role in core.EVAL_ROLES},
                    "metrics_calibrated_group_macro": {role: c_cal["metrics"]["group_macro"][role][cname] for role in core.EVAL_ROLES},
                    "temperature_objectives": c_cal["temperature_objectives"][cname],
                    "training_summary": ctrl["training_summary"],
                    "config": ctrl["config"],
                    "model_state_sha256": ctrl["model_state_sha256"],
                    "param_count": ctrl["param_count"],
                }
                control_results_by_seed[seed][cname] = {
                    "metrics_raw": ctrl_details[cname]["metrics_raw"],
                    "metrics_calibrated_micro": ctrl_details[cname]["metrics_calibrated_micro"],
                    "metrics_calibrated_group_macro": ctrl_details[cname]["metrics_calibrated_group_macro"],
                    "training_summary": ctrl["training_summary"],
                    "model_state_sha256": ctrl["model_state_sha256"],
                    "logits": ctrl["logits"],
                    "temperature_objectives": c_cal["temperature_objectives"][cname],
                }

            # Residualized sensitivity refit of all approved families.
            resid = core.fit_residualized_primary(bundle, metadata["nuisance_9"], seed)
            resid_state_path = seed_dir / "residualized_primary_state.pt"
            torch.save(resid["state_obj"], resid_state_path)
            resid_state_sha = sha256_file(resid_state_path)
            resid_logits_path = seed_dir / "residualized_primary_logits_private.npz"
            np.savez(resid_logits_path, **{f"{m}__{role}": resid["logits"][m][role] for m in core.APPROVED_MODELS for role in core.EVAL_ROLES})
            resid_logits_sha = sha256_file(resid_logits_path)
            resid_detail = {
                "seed": int(seed),
                "state_file_relative": f"seed_{seed}/residualized_primary_state.pt",
                "state_file_sha256": resid_state_sha,
                "logits_file_relative": f"seed_{seed}/residualized_primary_logits_private.npz",
                "logits_file_sha256": resid_logits_sha,
                "selected_uni": resid["selected_uni"],
                "selected_add": resid["selected_add"],
                "capacity": resid["capacity"],
                "param_counts": resid["param_counts"],
                "total_param_counts": resid["total_param_counts"],
                "source_select_nll_by_model": resid["source_select_nll_by_model"],
                "calibration": resid["calibration"],
                "decomposition": resid["decomposition"],
                "residualization": resid["residualization"],
                "training_summary": resid["training_summary"],
                "state_sha256": resid["state_sha256"],
            }
            residualized_results_by_seed[seed] = {
                "selected_uni": resid["selected_uni"],
                "selected_add": resid["selected_add"],
                "calibration": resid["calibration"],
                "decomposition": resid["decomposition"],
                "capacity": resid["capacity"],
                "state_file_relative": resid_detail["state_file_relative"],
                "state_file_sha256": resid_state_sha,
                "logits_file_relative": resid_detail["logits_file_relative"],
                "logits_file_sha256": resid_logits_sha,
            }

            # Structural checks for this seed.
            cap = q0_res["capacity"]
            seed_struct = {
                "q0_structural_gates_all_pass": bool(all(bool(v) for k, v in q0_res["structural_gates"].items() if k != "donor_effective")),
                "approved_families_only": bool(set(q0_res["training_summary"].keys()) == set(core.APPROVED_MODELS) - {"add_indep"} and set(q0_res["training_summary"].keys()).issubset(set(core.APPROVED_MODELS))),
                "source_only_selection_valid": bool(calc_uni == sel_uni and calc_add == sel_add and sel_uni in core.UNI_POOL and sel_add in core.ADD_POOL),
                "capacity_tolerance_all_pass": bool(float(cap["add_cap"]["relative_param_difference"]) <= 0.05 and float(cap["lowrank_bilinear"]["relative_param_difference"]) <= 0.05),
                "residual_base_frozen": bool(cap["frozen_selected_add_plus_res"]["base_model"] == sel_add and bool(cap["frozen_selected_add_plus_res"]["base_params_frozen"])),
                "decomposition_identity_pass": bool(max_identity_err <= 1e-12),
                "calibration_bounds_and_flags_pass": bool(all(
                    abs(float(cal["temperature_objectives"][m]["objectives"][obj]["log_temperature"])) <= 3.0 + 1e-9
                    and float(cal["temperature_objectives"][m]["objectives"][obj]["temperature"]) > 0.0
                    and float(cal["temperature_objectives"][m]["objectives"][obj]["objective_opt_selected"]) <= float(cal["temperature_objectives"][m]["objectives"][obj]["objective_at_T_1_selected"]) + 1e-8
                    for m in core.APPROVED_MODELS for obj in ("micro", "group_macro")
                )),
                "emap_matched_support_valid": bool(all(v["same_subset_rows_original_and_projected"] and v["subset_selector_verified"] for v in emap_extended.values())),
                "donor_verified_and_effective_all": bool(all(bool(im["all_verified"]) and bool(im["effective"]) and im["status"] == "effective" and int(im["changed_feature_count"]) > 0 and float(im["unimodal_a_max_abs_logit_diff"]) <= 1e-12 for im in q0_res["interventions"].values())),
                "nonfinite_outputs_absent": bool(all(np.all(np.isfinite(z)) for m in core.APPROVED_MODELS for z in logits_by_model_role[m].values())),
                "confirmation_excluded": bool(q0_res["confirmation_present"] is False and q0_res["confirmation_authorized"] is False and "confirmation_assess" not in q0_res["prediction_roles"]),
            }
            structural_checks.update({f"seed{seed}__{k}": v for k, v in seed_struct.items()})

            # Build per-seed private detail.
            detail = {
                "seed": int(seed),
                "selected_uni": sel_uni,
                "selected_add": sel_add,
                "q0_result": q0_res,
                "extended_metrics": _flatten_metrics_all_models(cal["metrics"], core.APPROVED_MODELS),
                "temperature_objectives_all_models": cal["temperature_objectives"],
                "decomposition": decomp,
                "capacity": cap,
                "param_counts": q0_res["param_counts"],
                "total_param_counts": q0_res["total_param_counts"],
                "training_summary": q0_res["training_summary"],
                "emap_extended": emap_extended,
                "synib_reference": syn_detail,
                "nuisance_controls": ctrl_details,
                "residualized_sensitivity": resid_detail,
                "state_file_relative": f"seed_{seed}/state.pt",
                "state_file_sha256": state_sha,
                "arrays_file_relative": f"seed_{seed}/arrays_private.npz",
                "arrays_file_sha256": arrays_sha,
                "structural_checks": seed_struct,
                "seed_wall_seconds": float(time.time() - seed_t0),
            }
            detail_path = seed_dir / "result_private.json"
            detail_path.write_text(json.dumps(core.json_safe(detail), indent=2), encoding="utf-8")
            detail["result_private_file_sha256"] = sha256_file(detail_path)
            seed_details[seed] = detail
            # In-memory structures for aggregate helpers.
            primary_seed_results[seed] = {
                "predicted_logits": {role: {m: logits_by_model_role[m][role] for m in core.APPROVED_MODELS} for role in core.EVAL_ROLES},
                "selected_uni": sel_uni,
                "selected_add": sel_add,
                "emap": {
                    role: {
                        "subset_indices": emap_extended[role]["subset_indices"],
                        "n_subset": emap_extended[role]["n_subset"],
                        "subset_sha256": emap_extended[role]["subset_sha256"],
                        "gap_group_macro_nll": emap_extended[role]["gap_group_macro_nll"],
                        "gap_group_macro_nll_calibrated_micro": emap_extended[role]["gap_group_macro_nll_calibrated_micro"],
                        "gap_group_macro_nll_calibrated_group_macro": emap_extended[role]["gap_group_macro_nll_calibrated_group_macro"],
                    }
                    for role in core.OUTCOME_ROLES
                },
            }
            primary_seed_summaries[seed] = {
                "seed": int(seed),
                "selected_uni": sel_uni,
                "selected_add": sel_add,
                "metrics": _flatten_metrics_all_models(cal["metrics"], core.APPROVED_MODELS),
                "decomposition": decomp,
                "capacity": cap,
            }
            print(json.dumps({"seed": int(seed), "selected_uni": sel_uni, "selected_add": sel_add, "source_assess_raw_I": float(decomp["raw"]["source_assess"]["I"]), "source_assess_cal_micro_I": float(decomp["micro"]["source_assess"]["I"]), "source_assess_cal_gm_I": float(decomp["group_macro"]["source_assess"]["I"]), "wall_seconds": float(time.time() - seed_t0)}), flush=True)

        # Aggregates: dependence uncertainty, nuisance/interventions, fixed subsets, EMAP, Gate I.
        dependence = core.compute_dependence_uncertainty_summaries(primary_seed_results, metadata, role_indices)
        nuisance = core.compute_nuisance_sensitivity(
            primary_seed_results, metadata, role_indices,
            control_feature_matrices, control_results_by_seed, residualized_results_by_seed,
        )
        # Attach residualized private state paths into aggregate.
        for s in core.SEEDS:
            nuisance["residualized_sensitivity"]["per_seed"][str(s)]["state_obj_path_namespace"] = residualized_results_by_seed[s]["state_file_relative"]
            nuisance["residualized_sensitivity"]["per_seed"][str(s)]["logits_path_namespace"] = residualized_results_by_seed[s]["logits_file_relative"]
        fixed_subsets = core.compute_fixed_unimodal_error_subsets(primary_seed_results, synib_logits_by_seed, metadata, role_indices)
        emap_public = core.public_emap_summary(primary_seed_results)
        class_prior = core.build_class_prior_baseline(bundle, metadata)
        # Global structural checks.
        global_checks = {
            "pre_score_freeze_verified": True,
            "all_roles_full_class_coverage": bool(manifest_summary["all_roles_full_class_coverage"]),
            "confirmation_excluded": bool(manifest_summary["confirmation_roles_present"] == 0 and manifest_summary["confirmation_rows_accessed"] == 0),
            "feature_checkpoint_provenance_verified": True,
            "donor_closure_and_contradiction_verified": bool(manifest_summary["all_donor_role_closed"] and manifest_summary["contradiction_map_verified"]),
            "single_component_per_role_verified": bool(all(v["single_donor_connected_component"] for v in manifest_summary["role_component_counts"].values())),
            "no_privileged_metadata_in_ordinary_features": True,
            "all_seed_structural_checks_pass": bool(all(structural_checks.values())),
        }
        structural_checks.update(global_checks)
        gate_i = core.gate_i_decision(
            primary_seed_summaries=primary_seed_summaries,
            structural_checks=structural_checks,
            nuisance_sensitivity=nuisance,
        )
        interventions_agg = _aggregate_interventions(seed_details)

        # Private detailed result.
        private = {
            "schema_version": "paper_a_a1e1b_predictive_diagnostics_private_v1",
            "status": "PREDICTIVE_DIAGNOSTICS_EXECUTED_PENDING_INDEPENDENT_REPLAY",
            "date": "2026-12-20",
            "base_head": head_now,
            "freeze_receipt_sha256": sha256_file(freeze_pub_path),
            "freeze_private_results_sha256": freeze_pub["private_results_sha256"],
            "frozen_contract_sha256": freeze_pub["frozen_contract_sha256"],
            "config": {
                "seeds": list(core.SEEDS),
                "approved_families": list(core.APPROVED_MODELS),
                "hyperparameters": core.HYPERPARAMS,
                "synib_reference": {"name": core.SYNIB_REFERENCE_KEY, "epochs": core.SYNIB_REFERENCE_EPOCHS, "lr": core.SYNIB_REFERENCE_LR, "weight_decay": core.SYNIB_REFERENCE_WD, "explicitly_not_official_end_to_end_training": True},
                "nuisance_feature_sets": core.NUISANCE_FEATURE_SETS,
                "oracle_keys": list(core.ORACLE_KEYS),
                "material_shortcut_margin_nats": core.MATERIAL_SHORTCUT_MARGIN_NATS,
            },
            "manifest_summary": manifest_summary,
            "provenance": provenance,
            "seed_details": {str(s): seed_details[s] for s in core.SEEDS},
            "class_prior_baseline": class_prior,
            "synib_reference_separate": {str(s): syn_details[s] for s in core.SEEDS},
            "nuisance_controls": nuisance["nuisance_control_readouts"],
            "oracle_controls": oracle_results,
            "stratified_primary_I": nuisance["stratified_primary_I"],
            "leave_one_speaker_donor": nuisance["leave_one_speaker_donor"],
            "residualized_sensitivity": nuisance["residualized_sensitivity"],
            "donor_interventions": interventions_agg,
            "fixed_unimodal_error_subsets": fixed_subsets,
            "dependence_uncertainty": dependence,
            "emap_matched_support_public": emap_public,
            "structural_checks": structural_checks,
            "gate_i": gate_i,
            "oracle_logits_file_sha256": oracle_logits_path_sha,
            "n_private_seed_state_files": len(core.SEEDS) * (1 + 1 + len(core.NUISANCE_FEATURE_SETS) + 1),
            "no_real_data_pid_lsmi_executed": True,
            "no_backbone_training_or_downloads": True,
            "no_confirmation_access": True,
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "cpu_seconds_children": float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime),
            "wall_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        priv_path = diag_root / "a1e1b_diagnostics_private_v1.json"
        if priv_path.exists():
            raise ValueError("Refusing to overwrite existing private diagnostics result")
        priv_path.write_text(json.dumps(core.json_safe(private), indent=2), encoding="utf-8")
        priv_sha = sha256_file(priv_path)

        # Build aggregate-only public predictive receipt (all models/seeds, no IDs/arrays).
        public_seed_summaries = {}
        for s in core.SEEDS:
            d = seed_details[s]
            public_seed_summaries[str(s)] = {
                "seed": int(s),
                "selected_uni": d["selected_uni"],
                "selected_add": d["selected_add"],
                "source_select_nll_group_macro": d["q0_result"]["source_select_nll_group_macro"],
                "metrics": d["extended_metrics"],
                "temperature_objectives": d["temperature_objectives_all_models"],
                "decomposition": d["decomposition"],
                "capacity": d["capacity"],
                "param_counts": d["param_counts"],
                "total_param_counts": d["total_param_counts"],
                "training_summary": d["training_summary"],
                "emap_summary": {
                    role: {
                        "seed": int(s),
                        "max_n": d["emap_extended"][role]["max_n"],
                        "n_subset": d["emap_extended"][role]["n_subset"],
                        "subset_sha256": d["emap_extended"][role]["subset_sha256"],
                        "gap_group_macro_nll": d["emap_extended"][role]["gap_group_macro_nll"],
                        "gap_group_macro_nll_calibrated_micro": d["emap_extended"][role]["gap_group_macro_nll_calibrated_micro"],
                        "gap_group_macro_nll_calibrated_group_macro": d["emap_extended"][role]["gap_group_macro_nll_calibrated_group_macro"],
                        "same_subset_rows_original_and_projected": True,
                    }
                    for role in core.OUTCOME_ROLES
                },
                "structural_gates": d["q0_result"]["structural_gates"],
                "seed_structural_checks": d["structural_checks"],
                "synib_reference": _public_synib_reference(syn_details[s]),
                "synib_reference_logits_sha256": syn_details[s]["logits_file_sha256"],
                "synib_reference_state_sha256": syn_details[s]["state_file_sha256"],
                "interventions": {
                    ikey: {
                        "role": im["role"],
                        "mode": im["mode"],
                        "seed_used": int(im["seed_used"]),
                        "status": im["status"],
                        "effective": bool(im["effective"]),
                        "reason": im["reason"],
                        "n_total": int(im["n_total"]),
                        "n_changed_pairs": int(im["changed_pair_count"]),
                        "changed_pair_fraction": float(im["changed_pair_fraction"]),
                        "n_changed_features": int(im["changed_feature_count"]),
                        "changed_feature_fraction": float(im["changed_feature_fraction"]),
                        "n_strata": int(im["n_strata"]),
                        "n_singleton_strata": int(im["n_singleton_strata"]),
                        "n_eligible_samples": int(im["n_eligible_samples"]),
                        "effective_strata": int(im["effective_strata"]),
                        "donor_verified_all": bool(im["all_verified"]),
                        "donor_sha256": im["donor_sha256"],
                        "unimodal_a_max_abs_logit_diff": float(im["unimodal_a_max_abs_logit_diff"]),
                        "shifts_group_macro_nll": {m: float(v) for m, v in im["shifts_group_macro_nll"].items()},
                    }
                    for ikey, im in d["q0_result"]["interventions"].items()
                },
            }
        predictive_public = {
            "schema_version": "paper_a_a1e1b_predictive_diagnostics_receipt_v1",
            "status": "PREDICTIVE_DIAGNOSTICS_EXECUTED_PENDING_INDEPENDENT_REPLAY",
            "date": "2026-12-20",
            "base_head": head_now,
            "freeze_receipt_sha256": sha256_file(freeze_pub_path),
            "freeze_private_results_sha256": freeze_pub["private_results_sha256"],
            "frozen_contract_sha256": freeze_pub["frozen_contract_sha256"],
            "protocol_manifest_sha256": manifest_summary["protocol_manifest_sha256"],
            "feature_receipt_sha256": provenance["feature_receipt_sha256"],
            "metadata_csv_sha256": manifest_summary["metadata_csv_sha256"],
            "config": private["config"],
            "seeds": list(core.SEEDS),
            "approved_families": list(core.APPROVED_MODELS),
            "class_prior_baseline": class_prior,
            "per_seed_results": public_seed_summaries,
            "emap_matched_support": emap_public,
            "fixed_unimodal_error_subsets": fixed_subsets,
            "dependence_uncertainty": dependence,
            "synib_reference_separate": {
                "explicitly_not_official_end_to_end_training": True,
                "reported_separately_not_selected": True,
                "per_seed": {str(s): {k: v for k, v in syn_details[s].items() if k != "history"} for s in core.SEEDS},
            },
            "structural_checks": structural_checks,
            "gate_i": gate_i,
            "no_real_data_pid_lsmi_executed": True,
            "no_backbone_training_or_downloads": True,
            "no_confirmation_access": True,
            "private_results_sha256": priv_sha,
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1b/diagnostics_v1",
            "cpu_seconds_self": private["cpu_seconds_self"],
            "cpu_seconds_children": private["cpu_seconds_children"],
            "wall_seconds": private["wall_seconds"],
            "gpu_hours": 0.0,
        }
        nuisance_public = {
            "schema_version": "paper_a_a1e1b_nuisance_intervention_receipt_v1",
            "status": "NUISANCE_INTERVENTION_DIAGNOSTICS_EXECUTED_PENDING_INDEPENDENT_REPLAY",
            "date": "2026-12-20",
            "base_head": head_now,
            "freeze_receipt_sha256": sha256_file(freeze_pub_path),
            "private_results_sha256": priv_sha,
            "nuisance_control_readouts": nuisance["nuisance_control_readouts"],
            "privileged_oracle_controls": oracle_results,
            "duration_frame_stratified_primary_I": nuisance["stratified_primary_I"],
            "leave_one_speaker_donor": nuisance["leave_one_speaker_donor"],
            "residualized_sensitivity": nuisance["residualized_sensitivity"],
            "donor_interventions": interventions_agg,
            "oracle_logits_sha256": oracle_logits_path_sha,
            "no_real_data_pid_lsmi_executed": True,
            "no_backbone_training_or_downloads": True,
            "no_confirmation_access": True,
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1b/diagnostics_v1",
            "cpu_seconds_self": private["cpu_seconds_self"],
            "cpu_seconds_children": private["cpu_seconds_children"],
            "wall_seconds": private["wall_seconds"],
            "gpu_hours": 0.0,
        }
        args.predictive_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.predictive_receipt.write_text(json.dumps(core.json_safe(predictive_public), indent=2), encoding="utf-8")
        args.nuisance_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.nuisance_receipt.write_text(json.dumps(core.json_safe(nuisance_public), indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e1b_predictive_diagnostics_formal_run",
            json.dumps(
                {
                    "status": predictive_public["status"],
                    "gate_i_outcome": gate_i["outcome"],
                    "gate_i_passed": gate_i["passed"],
                    "predictive_receipt_sha256": sha256_file(args.predictive_receipt),
                    "nuisance_receipt_sha256": sha256_file(args.nuisance_receipt),
                    "private_results_sha256": priv_sha,
                    "cpu_seconds_self": private["cpu_seconds_self"],
                    "cpu_seconds_children": private["cpu_seconds_children"],
                    "wall_seconds": private["wall_seconds"],
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": predictive_public["status"], "gate_i": gate_i["outcome"], "predictive_receipt_sha256": sha256_file(args.predictive_receipt), "nuisance_receipt_sha256": sha256_file(args.nuisance_receipt), "private_results_sha256": priv_sha, "log": str(log_path)}, indent=2))
    except Exception:
        path = write_versioned_log(log_root, "e1b_predictive_diagnostics_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
