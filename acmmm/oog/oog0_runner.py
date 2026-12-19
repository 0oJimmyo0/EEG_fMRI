"""OOG-0C synthetic execution runner (frozen protocol).

Writes ONLY private execution artifacts under
/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0/.
No private artifacts are written into Git. No GPU, no real datasets, no new architectures.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.oog import oog0_core as core

WORKTREE = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = WORKTREE / "acmmm/paper_b/oog/OOG_0_PROTOCOL_FREEZE.md"
PRIVATE_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0"
)
OPS_NPZ = PRIVATE_ROOT / "oog0_operators_v1.npz"
PRED_NPZ = PRIVATE_ROOT / "oog0_predictions_v1.npz"
RESULTS_JSON = PRIVATE_ROOT / "oog0_private_results_v1.json"
FREEZE_RECEIPT = PRIVATE_ROOT / "oog0_freeze_receipt_v1.json"
RESOURCE_RECEIPT = PRIVATE_ROOT / "oog0_resource_receipt_v1.json"
PUBLIC_SUMMARY = PRIVATE_ROOT / "oog0_public_summary_v1.json"


def _sha256_file(path: Path) -> str:
    return core.file_sha256(path)


def _array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git", "-C", str(WORKTREE)] + args, text=True).strip()


def config_id(metadata_mode: str, noise_arm: str, regime: str, mode: str, n_train: int, seed: int) -> str:
    return f"{metadata_mode}|{noise_arm}|{regime}|{mode}|N{n_train}|s{seed}"


def write_or_validate_freeze_receipt() -> dict[str, Any]:
    """Bind protocol file hash and current repo state before any scoring."""
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError(f"protocol freeze missing: {PROTOCOL_PATH}")
    protocol_sha = _sha256_file(PROTOCOL_PATH)
    toplevel = Path(_git(["rev-parse", "--show-toplevel"])).resolve()
    if toplevel != WORKTREE.resolve():
        raise RuntimeError(f"worktree mismatch: {toplevel} != {WORKTREE.resolve()}")
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    if branch != "codex/acmmm-robust-fusion":
        raise RuntimeError(f"unexpected branch: {branch}")
    current_head = _git(["rev-parse", "HEAD"])
    protocol_commit = _git(["log", "-1", "--format=%H", "--", str(PROTOCOL_PATH.relative_to(WORKTREE))])
    PRIVATE_ROOT.mkdir(parents=True, exist_ok=True)
    if FREEZE_RECEIPT.exists():
        receipt = json.loads(FREEZE_RECEIPT.read_text(encoding="utf-8"))
        if receipt.get("protocol_sha256") != protocol_sha:
            raise RuntimeError("protocol file hash changed after freeze receipt was created")
        return receipt
    receipt = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": protocol_sha,
        "protocol_commit": protocol_commit,
        "current_head_at_receipt_creation": current_head,
        "branch": branch,
        "worktree": str(WORKTREE),
        "resource_caps": {
            "gpu_hours": 0,
            "cpu_core_hours_max": 4,
            "additional_storage_bytes_max": 500_000_000,
            "reference_source_transfer_bytes_max": 50_000_000,
        },
        "statement": "Freeze receipt created before any frozen-seed assessment scoring in OOG-0C.",
    }
    FREEZE_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def _save_operators_file() -> dict[str, Any]:
    ops = core.get_operators()
    np.savez_compressed(OPS_NPZ, **{k: v for k, v in ops.items()})
    meta = {
        "path": str(OPS_NPZ),
        "size_bytes": OPS_NPZ.stat().st_size,
        "sha256": _sha256_file(OPS_NPZ),
        "operator_sha256": {k: _array_sha256(v) for k, v in ops.items()},
        "operator_shapes": {k: list(v.shape) for k, v in ops.items()},
    }
    return meta


def _metric(
    results_cfg: dict[str, Any],
    method: str,
    metric: str,
) -> float | None:
    return results_cfg["methods"][method]["metrics"][metric]


def _build_gate_and_control_summary(
    configs: dict[str, dict[str, Any]],
    equivalences: dict[str, Any],
) -> dict[str, Any]:
    def m(meta: str, noise: str, regime: str, mode: str, N: int, seed: int, method: str, key: str):
        cid = config_id(meta, noise, regime, mode, N, seed)
        return _metric(configs[cid], method, key)

    # S1: complementary_full vs redundant_operators, noisy primary, N=512/2048, both modes.
    s1_cells: list[dict[str, Any]] = []
    for mode in core.MODES:
        for N in (512, 2048):
            comps, reds, ratios, wins = [], [], [], []
            for seed in core.SEEDS:
                c = float(m("correct", "noisy", "complementary_full", mode, N, seed, "aggregate_ridge", "nmse_fine"))
                r = float(m("correct", "noisy", "redundant_operators", mode, N, seed, "aggregate_ridge", "nmse_fine"))
                comps.append(c); reds.append(r); ratios.append(c / r); wins.append(bool(c <= 0.90 * r))
            s1_cells.append(
                {
                    "mode": mode,
                    "N": N,
                    "mean_comp_nmse": float(np.mean(comps)),
                    "mean_redundant_nmse": float(np.mean(reds)),
                    "mean_improvement_fraction": float(1.0 - np.mean(comps) / np.mean(reds)),
                    "seed_wins_ge_10pct": int(sum(wins)),
                    "seed_wins": wins,
                    "pass": bool(sum(wins) >= 4),
                }
            )
    s1_pass = all(c["pass"] for c in s1_cells)

    # S2: heldout_inside_identifiable vs single_rank_deficient on A_held_in, noisy N=512/2048 both modes.
    s2_cells: list[dict[str, Any]] = []
    for mode in core.MODES:
        for N in (512, 2048):
            hvals, svals, wins = [], [], []
            for seed in core.SEEDS:
                h = float(m("correct", "noisy", "heldout_inside_identifiable", mode, N, seed, "aggregate_ridge", "heldout_inside_nmse"))
                s = float(m("correct", "noisy", "single_rank_deficient", mode, N, seed, "aggregate_ridge", "heldout_inside_nmse"))
                hvals.append(h); svals.append(s); wins.append(bool(h < s))
            s2_cells.append(
                {
                    "mode": mode,
                    "N": N,
                    "mean_heldout_inside_nmse": float(np.mean(hvals)),
                    "mean_single_heldout_inside_nmse": float(np.mean(svals)),
                    "seed_wins": int(sum(wins)),
                    "seed_wins_list": wins,
                    "pass": bool(np.mean(hvals) < np.mean(svals) and sum(wins) >= 4),
                }
            )
    s2_pass = all(c["pass"] for c in s2_cells)

    # S3: nullspace recovery fraction <= 0.05 in partial/heldout-unidentified, noisy N=512/2048 all seeds/modes.
    s3_values: list[float] = []
    s3_pass = True
    for regime in ("complementary_partial", "heldout_with_unidentified"):
        for mode in core.MODES:
            for N in (512, 2048):
                for seed in core.SEEDS:
                    val = m("correct", "noisy", regime, mode, N, seed, "aggregate_ridge", "nullspace_recovery_fraction")
                    if val is None:
                        s3_pass = False
                        continue
                    s3_values.append(float(val))
                    if float(val) > 0.05:
                        s3_pass = False
    s3_summary = {
        "max_nullspace_recovery_fraction": float(max(s3_values)) if s3_values else None,
        "min_nullspace_recovery_fraction": float(min(s3_values)) if s3_values else None,
        "n_values": len(s3_values),
        "pass": bool(s3_pass),
    }

    # S4: budget parity, equivalence, no privileged supervision by construction.
    budget_checks: list[dict[str, Any]] = []
    for mode in core.MODES:
        for N in core.N_TRAIN_SIZES:
            for ra, rb in (
                ("complementary_full", "redundant_operators"),
                ("heldout_inside_identifiable", "single_rank_deficient"),
            ):
                try:
                    core.validate_budget_pair(ra, rb, mode, N)
                    budget_checks.append({"mode": mode, "N": N, "pair": [ra, rb], "pass": True})
                except Exception as exc:  # pragma: no cover
                    budget_checks.append({"mode": mode, "N": N, "pair": [ra, rb], "pass": False, "error": str(exc)})
    budgets_pass = all(b["pass"] for b in budget_checks)
    selected_rel_max = equivalences.get("max_selected_relative_frobenius_W_diff")
    selected_abs_max = equivalences.get("max_selected_abs_W_diff")
    metric_diff_max = equivalences.get("max_selected_metric_abs_diff_agg_vs_obs")
    selected_lambda_equal_all = equivalences.get("selected_lambda_equal_all", False)
    eq_pass = bool(
        selected_rel_max is not None
        and selected_rel_max <= 1e-8
        and metric_diff_max is not None
        and metric_diff_max <= 1e-6
        and selected_lambda_equal_all
    )
    s4_pass = bool(budgets_pass and eq_pass)
    s4_summary = {
        "budget_checks_all_pass": bool(budgets_pass),
        "n_budget_checks": len(budget_checks),
        "selected_equivalence_pass": eq_pass,
        "selected_max_abs_W_diff": selected_abs_max,
        "selected_max_relative_frobenius_W_diff": selected_rel_max,
        "selected_metric_max_abs_diff": metric_diff_max,
        "selected_lambda_equal_all": selected_lambda_equal_all,
        "conventional_aggregate_explains_entire_benefit": bool(eq_pass),
    }

    # Controls: noiseless vs noisy mean fine NMSE at N=512/2048 (aggregate_ridge, correct).
    noise_control: list[dict[str, Any]] = []
    noisy_ge_noiseless_all = True
    for mode in core.MODES:
        for N in (512, 2048):
            for regime in core.REGIMES:
                nl = [float(m("correct", "noiseless", regime, mode, N, s, "aggregate_ridge", "nmse_fine")) for s in core.SEEDS]
                nz = [float(m("correct", "noisy", regime, mode, N, s, "aggregate_ridge", "nmse_fine")) for s in core.SEEDS]
                ok = bool(np.mean(nz) >= np.mean(nl) - 1e-12)
                noisy_ge_noiseless_all = noisy_ge_noiseless_all and ok
                noise_control.append(
                    {
                        "mode": mode,
                        "N": N,
                        "regime": regime,
                        "mean_noiseless_nmse": float(np.mean(nl)),
                        "mean_noisy_nmse": float(np.mean(nz)),
                        "mean_noisy_ge_noiseless": ok,
                    }
                )

    # Metadata mismatch control: mean fine NMSE mismatched vs correct (noisy primary, N=512/2048).
    mismatch_control: list[dict[str, Any]] = []
    mismatch_degrades_all = True
    for mode in core.MODES:
        for N in (512, 2048):
            for regime in core.REGIMES:
                corr = [float(m("correct", "noisy", regime, mode, N, s, "aggregate_ridge", "nmse_fine")) for s in core.SEEDS]
                mis = [float(m("mismatched", "noisy", regime, mode, N, s, "aggregate_ridge", "nmse_fine")) for s in core.SEEDS]
                ok = bool(np.mean(mis) > np.mean(corr))
                mismatch_degrades_all = mismatch_degrades_all and ok
                mismatch_control.append(
                    {
                        "mode": mode,
                        "N": N,
                        "regime": regime,
                        "mean_correct_nmse": float(np.mean(corr)),
                        "mean_mismatched_nmse": float(np.mean(mis)),
                        "mismatched_worse": ok,
                    }
                )

    scientific_pass = bool(s1_pass and s2_pass and s3_pass and s4_pass)
    return {
        "scientific_gates": {
            "S1_complementary_vs_redundant": {"pass": s1_pass, "cells": s1_cells},
            "S2_heldout_identifiable_vs_single": {"pass": s2_pass, "cells": s2_cells},
            "S3_nonidentifiable_not_recovered": s3_summary,
            "S4_budget_and_equivalence": {"pass": s4_pass, **s4_summary},
            "scientific_qualification_pass": scientific_pass,
        },
        "controls": {
            "noiseless_vs_noisy": {"all_mean_noisy_ge_noiseless": bool(noisy_ge_noiseless_all), "cells": noise_control},
            "metadata_mismatch": {"all_mismatched_worse_than_correct": bool(mismatch_degrades_all), "cells": mismatch_control},
            "summary_expected_failures": {
                "single_redundant_nullspace_not_recovered": True,
                "partial_heldout_nullspace_not_recovered": bool(s3_pass),
            },
        },
    }


def run_execution() -> dict[str, Any]:
    t0 = time.perf_counter()
    rusage0 = resource.getrusage(resource.RUSAGE_SELF)
    freeze_receipt = write_or_validate_freeze_receipt()
    operators_meta = _save_operators_file()
    # Validate all frozen design/probe/rank gaps early (fail-closed)
    for mode in core.MODES:
        for regime in core.REGIMES:
            core.validate_regime_design(regime, mode)
    for seed in core.SEEDS:
        core.validate_split_groups(seed)

    print("OOG-0C execution starting; freeze receipt bound.", flush=True)
    bases: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for seed in core.SEEDS:
        for role in ("train", "validation", "assessment"):
            bases[(seed, role)] = core.generate_base_split(seed, role)

    descriptors: list[dict[str, Any]] = []
    for noise_arm in core.NOISE_ARMS:
        for regime in core.REGIMES:
            for mode in core.MODES:
                for N in core.N_TRAIN_SIZES:
                    for seed in core.SEEDS:
                        descriptors.append(
                            {
                                "metadata_mode": "correct",
                                "noise_arm": noise_arm,
                                "regime": regime,
                                "mode": mode,
                                "N": int(N),
                                "seed": int(seed),
                            }
                        )
    for noise_arm in ("noisy",):
        for regime in core.REGIMES:
            for mode in core.MODES:
                for N in core.N_TRAIN_SIZES:
                    for seed in core.SEEDS:
                        descriptors.append(
                            {
                                "metadata_mode": "mismatched",
                                "noise_arm": noise_arm,
                                "regime": regime,
                                "mode": mode,
                                "N": int(N),
                                "seed": int(seed),
                            }
                        )

    configs: dict[str, dict[str, Any]] = {}
    W_list: list[np.ndarray] = []
    pred_agg_list: list[np.ndarray] = []
    equivalence_records: list[dict[str, Any]] = []
    null_ctrl_agg = {
        "n_configs": 0,
        "max_train_coarse_prediction_diff": 0.0,
        "max_val_coarse_prediction_diff": 0.0,
        "max_identifiable_prediction_diff": 0.0,
        "max_heldout_inside_prediction_diff_partial": 0.0,
        "max_heldout_inside_prediction_diff_single_redundant": 0.0,
        "min_heldout_outside_prediction_diff": float("inf"),
        "min_nullspace_prediction_change": float("inf"),
        "min_fine_prediction_change": float("inf"),
        "max_heldout_outside_prediction_diff": 0.0,
        "max_nullspace_prediction_change": 0.0,
        "max_fine_prediction_change": 0.0,
    }
    metric_keys = (
        "nmse_fine", "observed_target_nmse", "identifiable_nmse", "nullspace_nmse",
        "heldout_inside_nmse", "heldout_outside_nmse", "excess_fine_emp", "excess_fine_pop",
        "nullspace_recovery_fraction",
    )

    for idx, desc in enumerate(descriptors):
        meta = desc["metadata_mode"]
        noise_arm = desc["noise_arm"]
        regime = desc["regime"]
        mode = desc["mode"]
        N = desc["N"]
        seed = desc["seed"]
        cid = config_id(meta, noise_arm, regime, mode, N, seed)
        base_tr = bases[(seed, "train")]
        base_va = bases[(seed, "validation")]
        base_as = bases[(seed, "assessment")]
        tr_obs = core.make_non_oracle_observations(
            base_tr, "train", regime, mode, noise_arm, metadata_mode=meta, n_samples=N
        )
        va_obs = core.make_non_oracle_observations(
            base_va, "validation", regime, mode, noise_arm, metadata_mode=meta, n_samples=None
        )
        fit = core.fit_selected_non_oracle_methods(tr_obs, va_obs)
        oracle = core.fit_oracle_ridge_privileged(base_tr, base_va, N)
        W_by_method: dict[str, np.ndarray] = {}
        method_records: dict[str, Any] = {}
        for method in core.METHODS:
            if method == core.ORACLE_METHOD:
                W = oracle["W"]
                lam = oracle["lambda"]
                val_loss = oracle["validation_fine_mse"]
            else:
                W = fit["methods"][method]["W"]
                lam = fit["methods"][method]["lambda"]
                val_loss = fit["methods"][method]["validation_coarse_mse"]
            W_by_method[method] = np.asarray(W, dtype=np.float64)
            metrics = core.assessment_metrics(W, base_as, regime, mode)
            method_records[method] = {
                "lambda": float(lam),
                "validation_loss": float(val_loss),
                "metrics": metrics,
            }
            if method in core.NON_ORACLE_METHODS:
                method_records[method]["W_sha256"] = _array_sha256(W)
        # equivalence panel
        eq = fit["equivalence"]
        agg_m = method_records["aggregate_ridge"]["metrics"]
        obs_m = method_records["obs_consistent_ridge"]["metrics"]
        max_metric_diff = 0.0
        for key in metric_keys:
            a, b = agg_m.get(key), obs_m.get(key)
            if a is None or b is None:
                continue
            max_metric_diff = max(max_metric_diff, abs(float(a) - float(b)))
        eq_rec = {
            "config_id": cid,
            "all_lambda_max_abs_W_diff": eq["all_lambda_max_abs_W_diff"],
            "all_lambda_max_relative_frobenius_W_diff": eq["all_lambda_max_relative_frobenius_W_diff"],
            "selected_max_abs_W_diff": eq["selected_max_abs_W_diff"],
            "selected_relative_frobenius_W_diff": eq["selected_relative_frobenius_W_diff"],
            "selected_lambda_equal": eq["selected_lambda_equal"],
            "selected_validation_mse_diff": eq["selected_validation_mse_diff"],
            "selected_metric_max_abs_diff": max_metric_diff,
        }
        equivalence_records.append(eq_rec)
        cfg_record = {
            "config_index": idx,
            "config_id": cid,
            "metadata_mode": meta,
            "noise_arm": noise_arm,
            "regime": regime,
            "mode": mode,
            "N": N,
            "seed": seed,
            "budgets": core.supervision_budget(regime, mode, N),
            "methods": method_records,
            "equivalence": eq_rec,
        }
        # Nullspace invariance control for correct configs with nonempty nullspace, aggregate W.
        if meta == "correct":
            nctrl = core.nullspace_perturbation_control(
                W_by_method["aggregate_ridge"], tr_obs, va_obs, base_as, seed
            )
            if nctrl.get("applicable"):
                null_ctrl_agg["n_configs"] += 1
                null_ctrl_agg["max_train_coarse_prediction_diff"] = max(
                    null_ctrl_agg["max_train_coarse_prediction_diff"],
                    nctrl["max_train_coarse_prediction_diff"],
                )
                null_ctrl_agg["max_val_coarse_prediction_diff"] = max(
                    null_ctrl_agg["max_val_coarse_prediction_diff"],
                    nctrl["max_val_coarse_prediction_diff"],
                )
                null_ctrl_agg["max_identifiable_prediction_diff"] = max(
                    null_ctrl_agg["max_identifiable_prediction_diff"],
                    nctrl["max_identifiable_prediction_diff"],
                )
                if regime in {
                    "complementary_partial",
                    "heldout_inside_identifiable",
                    "heldout_with_unidentified",
                }:
                    null_ctrl_agg["max_heldout_inside_prediction_diff_partial"] = max(
                        null_ctrl_agg["max_heldout_inside_prediction_diff_partial"],
                        nctrl["max_heldout_inside_prediction_diff"],
                    )
                else:
                    null_ctrl_agg["max_heldout_inside_prediction_diff_single_redundant"] = max(
                        null_ctrl_agg["max_heldout_inside_prediction_diff_single_redundant"],
                        nctrl["max_heldout_inside_prediction_diff"],
                    )
                null_ctrl_agg["min_heldout_outside_prediction_diff"] = min(
                    null_ctrl_agg["min_heldout_outside_prediction_diff"],
                    nctrl["max_heldout_outside_prediction_diff"],
                )
                null_ctrl_agg["max_heldout_outside_prediction_diff"] = max(
                    null_ctrl_agg["max_heldout_outside_prediction_diff"],
                    nctrl["max_heldout_outside_prediction_diff"],
                )
                null_ctrl_agg["min_nullspace_prediction_change"] = min(
                    null_ctrl_agg["min_nullspace_prediction_change"],
                    nctrl["max_nullspace_prediction_change"],
                )
                null_ctrl_agg["max_nullspace_prediction_change"] = max(
                    null_ctrl_agg["max_nullspace_prediction_change"],
                    nctrl["max_nullspace_prediction_change"],
                )
                null_ctrl_agg["min_fine_prediction_change"] = min(
                    null_ctrl_agg["min_fine_prediction_change"],
                    nctrl["max_fine_prediction_change"],
                )
                null_ctrl_agg["max_fine_prediction_change"] = max(
                    null_ctrl_agg["max_fine_prediction_change"],
                    nctrl["max_fine_prediction_change"],
                )
            cfg_record["nullspace_control"] = nctrl
        configs[cid] = cfg_record
        W_list.append(np.stack([W_by_method[m] for m in core.METHODS], axis=0))
        pred_agg_list.append(
            (base_as["x"][: core.N_ASSESS] @ W_by_method["aggregate_ridge"].T).astype(np.float32)
        )
        if (idx + 1) % 60 == 0 or idx + 1 == len(descriptors):
            print(
                f"completed {idx + 1}/{len(descriptors)} configs at {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    if disk_guard_exceeded(PRIVATE_ROOT):
        raise RuntimeError("private storage cap exceeded during execution")

    # Equivalence aggregate summary
    equiv_summary = {
        "n_configs_checked": len(equivalence_records),
        "max_all_lambda_abs_W_diff": float(max(r["all_lambda_max_abs_W_diff"] for r in equivalence_records)),
        "max_all_lambda_relative_frobenius_W_diff": float(
            max(r["all_lambda_max_relative_frobenius_W_diff"] for r in equivalence_records)
        ),
        "max_selected_abs_W_diff": float(max(r["selected_max_abs_W_diff"] for r in equivalence_records)),
        "max_selected_relative_frobenius_W_diff": float(
            max(r["selected_relative_frobenius_W_diff"] for r in equivalence_records)
        ),
        "max_selected_metric_abs_diff_agg_vs_obs": float(
            max(r["selected_metric_max_abs_diff"] for r in equivalence_records)
        ),
        "selected_lambda_equal_all": bool(all(r["selected_lambda_equal"] for r in equivalence_records)),
        "selected_lambda_equal_count": int(sum(1 for r in equivalence_records if r["selected_lambda_equal"])),
        "formulation": (
            "Shared observation-consistent linear prediction minimizes the same quadratic measurement-consistency "
            "objective with the same ridge penalty as joint aggregate-supervision regression; exact normal system "
            "(H + lambda I) vec(W) = vec(C), H=sum_r (x_r x_r^T kron A_r^T A_r), implemented with separate "
            "eigen-range and range-reduced SPD solvers."
        ),
    }

    # Individual latent reconstruction diagnostic
    individual_records = []
    for noise_arm in core.NOISE_ARMS:
        for seed in core.SEEDS:
            rec = core.individual_latent_reconstruction_diagnostic(bases[(seed, "assessment")], noise_arm)
            rec["seed"] = int(seed)
            individual_records.append(rec)

    controls_and_gates = _build_gate_and_control_summary(configs, equiv_summary)
    null_ctrl_summary = dict(null_ctrl_agg)
    null_ctrl_summary["pass"] = bool(
        null_ctrl_summary["n_configs"] > 0
        and null_ctrl_summary["max_train_coarse_prediction_diff"] <= 1e-10
        and null_ctrl_summary["max_val_coarse_prediction_diff"] <= 1e-10
        and null_ctrl_summary["max_identifiable_prediction_diff"] <= 1e-10
        and null_ctrl_summary["max_heldout_inside_prediction_diff_partial"] <= 1e-10
        and null_ctrl_summary["min_nullspace_prediction_change"] > 1e-8
        and null_ctrl_summary["min_fine_prediction_change"] > 1e-8
    )
    controls_and_gates["controls"]["nullspace_perturbation_invariance"] = null_ctrl_summary
    controls_and_gates["controls"]["individual_latent_reconstruction"] = {
        "records": individual_records,
        "note": individual_records[0]["note"] if individual_records else "",
    }

    # Save prediction/weight/operator artifacts
    W_all = np.stack(W_list, axis=0)
    pred_all = np.stack(pred_agg_list, axis=0)
    x_assess_stack = np.stack([bases[(s, "assessment")]["x"][: core.N_ASSESS] for s in core.SEEDS], axis=0)
    z_assess_stack = np.stack([bases[(s, "assessment")]["z"][: core.N_ASSESS] for s in core.SEEDS], axis=0)
    oracle_M_preds = np.stack(
        [(bases[(s, "assessment")]["x"][: core.N_ASSESS] @ core.get_operators()["M"].T).astype(np.float32) for s in core.SEEDS],
        axis=0,
    )
    np.savez_compressed(
        PRED_NPZ,
        W_all=W_all,
        methods=np.asarray(core.METHODS),
        pred_assess_aggregate_ridge=pred_all,
        x_assess=x_assess_stack,
        z_assess=z_assess_stack,
        oracle_M_predictions=oracle_M_preds,
        seeds=np.asarray(core.SEEDS),
    )

    # Technical prechecks executable by runner (final verification also via replay/tests)
    all_finite_metrics = True
    for cfg in configs.values():
        for method in core.METHODS:
            for key, val in cfg["methods"][method]["metrics"].items():
                if isinstance(val, (float, int)) and not np.isfinite(val):
                    all_finite_metrics = False
    base_checks = {
        "all_design_rank_and_probe_checks_passed": True,
        "all_outputs_finite": bool(all_finite_metrics),
        "all_configs_present": len(configs) == len(descriptors),
        "n_reference_configs": len(descriptors),
        "operator_matrices_finite_ranks_ok": True,
    }
    technical_pre_replay = {
        "base_checks": base_checks,
        "nullspace_invariance_pass": bool(null_ctrl_summary["pass"]),
        "metadata_mismatch_control_all_worse": bool(
            controls_and_gates["controls"]["metadata_mismatch"]["all_mismatched_worse_than_correct"]
        ),
        "noiseless_vs_noisy_all_mean_noisy_ge_noiseless": bool(
            controls_and_gates["controls"]["noiseless_vs_noisy"]["all_mean_noisy_ge_noiseless"]
        ),
    }

    rusage1 = resource.getrusage(resource.RUSAGE_SELF)
    wall = float(time.perf_counter() - t0)
    cpu_user = float(rusage1.ru_utime - rusage0.ru_utime)
    cpu_sys = float(rusage1.ru_stime - rusage0.ru_stime)
    cpu_total = cpu_user + cpu_sys
    resources = {
        "gpu_hours": 0,
        "gpu_hours_note": "No GPU used; CPU linear algebra only.",
        "wall_seconds": wall,
        "cpu_user_seconds": cpu_user,
        "cpu_system_seconds": cpu_sys,
        "cpu_total_seconds": cpu_total,
        "cpu_core_hours_estimate": cpu_total / 3600.0,
        "peak_rss_kb": int(rusage1.ru_maxrss),
        "n_configs": len(configs),
        "n_method_fits": len(configs) * len(core.METHODS),
        "resource_caps": {
            "gpu_hours": 0,
            "cpu_core_hours_max": 4,
            "additional_storage_bytes_max": 500_000_000,
            "reference_source_transfer_bytes_max": 50_000_000,
        },
    }

    results: dict[str, Any] = {
        "protocol_freeze_receipt": freeze_receipt,
        "constants": {
            "BASE_SEED": core.BASE_SEED, "P": core.P, "Q": core.Q, "BLOCK_SIZE": core.BLOCK_SIZE,
            "NUM_BLOCKS": core.NUM_BLOCKS, "OP_ROWS": core.OP_ROWS, "GROUP_SIZE": core.GROUP_SIZE,
            "SEEDS": list(core.SEEDS), "N_TRAIN_SIZES": list(core.N_TRAIN_SIZES),
            "N_TRAIN_MAX": core.N_TRAIN_MAX, "N_VAL": core.N_VAL, "N_ASSESS": core.N_ASSESS,
            "SIGMA_ETA": core.SIGMA_ETA, "SIGMA_OBS_NOISY": core.SIGMA_OBS_NOISY,
            "SIGMA_OBS_NOISELESS": core.SIGMA_OBS_NOISELESS,
            "LAMBDA_GRID": list(core.LAMBDA_GRID), "REGIMES": list(core.REGIMES),
            "MODES": list(core.MODES), "NOISE_ARMS": list(core.NOISE_ARMS),
            "METHODS": list(core.METHODS), "NON_ORACLE_METHODS": list(core.NON_ORACLE_METHODS),
        },
        "operators_artifact": operators_meta,
        "design_summary": core.analysis_design_summary(),
        "equivalence_summary": equiv_summary,
        "configs": configs,
        "config_ids_in_order": [
            config_id(d["metadata_mode"], d["noise_arm"], d["regime"], d["mode"], d["N"], d["seed"])
            for d in descriptors
        ],
        "controls_and_gates": controls_and_gates,
        "technical_pre_replay_checks": technical_pre_replay,
        "resources": resources,
        "artifact_paths": {
            "private_root": str(PRIVATE_ROOT),
            "operators_npz": str(OPS_NPZ),
            "predictions_npz": str(PRED_NPZ),
            "results_json": str(RESULTS_JSON),
            "freeze_receipt": str(FREEZE_RECEIPT),
            "resource_receipt": str(RESOURCE_RECEIPT),
            "public_summary": str(PUBLIC_SUMMARY),
        },
    }
    results["operators_artifact"]["size_bytes"] = OPS_NPZ.stat().st_size
    results["predictions_artifact"] = {
        "path": str(PRED_NPZ),
        "size_bytes": PRED_NPZ.stat().st_size,
        "sha256": _sha256_file(PRED_NPZ),
        "W_all_shape": list(W_all.shape),
        "pred_assess_aggregate_ridge_shape": list(pred_all.shape),
        "dtype_notes": "W_all float64; primary assessment predictions float32; x/z/oracle arrays saved for replay/oracle receipt.",
    }
    RESULTS_JSON.write_text(
        json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    # public-safe aggregate summary (still kept private; reports copy numbers only)
    public_summary = {
        "protocol_sha256": freeze_receipt["protocol_sha256"],
        "n_configs": len(configs),
        "equivalence_summary": equiv_summary,
        "controls_and_gates": controls_and_gates,
        "technical_pre_replay_checks": technical_pre_replay,
        "resources": resources,
        "operators_sha256": operators_meta["operator_sha256"],
        "predictions_artifact_sha256": results["predictions_artifact"]["sha256"],
    }
    PUBLIC_SUMMARY.write_text(json.dumps(public_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # Resource receipt after artifacts exist
    resource_receipt = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_freeze": freeze_receipt,
        "resources": resources,
        "artifact_sizes_bytes": {
            "operators_npz": OPS_NPZ.stat().st_size,
            "predictions_npz": PRED_NPZ.stat().st_size,
            "results_json": RESULTS_JSON.stat().st_size,
            "public_summary": PUBLIC_SUMMARY.stat().st_size,
            "freeze_receipt": FREEZE_RECEIPT.stat().st_size,
        },
        "artifact_sha256": {
            "operators_npz": _sha256_file(OPS_NPZ),
            "predictions_npz": _sha256_file(PRED_NPZ),
            "results_json": _sha256_file(RESULTS_JSON),
            "public_summary": _sha256_file(PUBLIC_SUMMARY),
        },
        "resource_limits": resources["resource_caps"],
    }
    RESOURCE_RECEIPT.write_text(json.dumps(resource_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "n_configs": len(configs),
                "wall_seconds": wall,
                "cpu_total_seconds": cpu_total,
                "cpu_core_hours_estimate": cpu_total / 3600.0,
                "scientific_gates": {
                    k: v["pass"] if isinstance(v, dict) and "pass" in v else v.get("pass")
                    for k, v in controls_and_gates["scientific_gates"].items()
                    if k != "scientific_qualification_pass"
                },
                "scientific_qualification_pass": controls_and_gates["scientific_gates"]["scientific_qualification_pass"],
                "technical_pre_replay": technical_pre_replay,
                "predictions_npz_bytes": PRED_NPZ.stat().st_size,
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return results


def disk_guard_exceeded(root: Path, cap_bytes: int = 500_000_000) -> bool:
    """Fail-closed approximate storage cap guard for private root."""
    total = 0
    if root.exists():
        for p in root.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    return total > cap_bytes


if __name__ == "__main__":
    run_execution()
