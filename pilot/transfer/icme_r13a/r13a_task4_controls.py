#!/usr/bin/env python3
"""ICME-R13A Task 4: Synthetic-tested future control & readout interfaces.

NO real fMRI target files are opened or fitted here.
Provides tested, frozen-ready interfaces for:
  - Adaptive Ridge Arm A (13-pt extended grid, 3-fold participant-grouped CV)
  - Historical Arm H (11-pt grid, reusing Arm A inner curves)
  - Matched effective df rho=0.01 (Arm C, 300-step bisection)
  - Fixed normalized Ridge alpha=100.0
  - Zero and training-mean null predictors
  - Prediction energy / alignment decomposition (exact closure)
  - Cyclic within-support temporal-shift & participant-mismatch controls
  - ds002725 shared-stimulus controls (locked vs shifted, cross-participant
    alignment, leave-one-segment/trial sensitivity, 55-col/rank-53 nuisance spec)
  - Documented abstract plug-in interface for the independently verified R12G
    diagnostic (raises NotImplementedError; does NOT invent or approximate R12G).
"""
from __future__ import annotations

import json
import pathlib
import sys
from abc import ABC, abstractmethod
from typing import Any, Mapping, Sequence

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
for _d in (str(HERE), str(WT / "pilot/transfer/p6/p6a1"), str(WT / "pilot/transfer/p6/p6b1")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import p6b1_fitting as fit  # noqa: E402
from r13a_common import load_cfg, utc, write_json  # noqa: E402

FIXED_ALPHA_100 = 100.0


def fit_all_readout_arms(
    segments: Mapping[int, Mapping[str, Any]],
    inner_folds: Sequence[Mapping[str, Any]],
    budget: int,
    alpha_grid_ext: Sequence[float],
    rho_c: float = 0.01,
    fixed_alpha: float = FIXED_ALPHA_100,
) -> dict[str, Any]:
    """Fit Arms A, H, C, fixed normalized Ridge=100, zero, and train-mean nulls."""
    inner = fit.inner_selection(segments, inner_folds, alpha_grid=alpha_grid_ext, pca_rank=None, budget=budget)
    hres = fit.arm_h_selection_from_arm_a(inner)
    outer_a = fit.fit_outer(segments, alpha_normalized=inner["selected_alpha_normalized"])
    state = outer_a["state"]
    n_train = int(state["n_train"])
    params_h = fit.ridge_params(state, float(hres["selected_alpha_normalized"]) * n_train)
    map_c = fit.fixed_df_mapping(state, rho_c)
    params_c = fit.ridge_params(state, float(map_c["alpha_actual"]))
    params_f100 = fit.ridge_params(state, float(fixed_alpha) * n_train)
    train_mean = np.asarray(state["target_mean"], dtype=np.float64)
    return {
        "state": state,
        "arms": {
            "A": {"params": outer_a["params"], "alpha_norm": float(inner["selected_alpha_normalized"]), "df": float(outer_a["achieved_df"])},
            "H": {"params": params_h, "alpha_norm": float(hres["selected_alpha_normalized"]), "df": float(fit.effective_df(state, float(hres["selected_alpha_normalized"]) * n_train))},
            "C": {"params": params_c, "alpha_norm": float(map_c["alpha_normalized"]), "df": float(map_c["achieved_df"]), "target_df": float(map_c["target_df"])},
            "R100": {"params": params_f100, "alpha_norm": float(fixed_alpha), "df": float(fit.effective_df(state, float(fixed_alpha) * n_train))},
        },
        "nulls": {
            "zero": np.zeros_like(train_mean),
            "train_mean": train_mean,
        },
    }


def predict_arm_or_null(bundle: Mapping[str, Any], name: str, X_eval: np.ndarray) -> np.ndarray:
    if name in bundle["nulls"]:
        return np.broadcast_to(bundle["nulls"][name][None, :], (len(X_eval), len(bundle["nulls"][name]))).copy()
    return fit.predict_params(bundle["state"], bundle["arms"][name]["params"], X_eval)


def prediction_energy_decomposition(pred: np.ndarray, target: np.ndarray, ref_var: np.ndarray) -> dict[str, float]:
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    V = np.asarray(ref_var, dtype=np.float64)
    mu_y, mu_p = Y.mean(axis=0), P.mean(axis=0)
    vy, vp = Y.var(axis=0, ddof=0), P.var(axis=0, ddof=0)
    sd_y, sd_p = np.sqrt(vy), np.sqrt(vp)
    cov = np.mean((Y - mu_y) * (P - mu_p), axis=0)
    mse = np.mean((Y - P) ** 2, axis=0)
    bias2 = (mu_y - mu_p) ** 2
    scale = (sd_y - sd_p) ** 2
    corr = 2.0 * (sd_y * sd_p - cov)
    closure_abs = float(np.max(np.abs(bias2 + scale + corr - mse)))
    constant = vp <= 1e-24
    r = np.where(constant, 0.0, cov / np.where(constant, 1.0, sd_y * sd_p))
    slope = cov / vy
    return {
        "common_reference_nmse": float(np.mean(mse / V)),
        "bias_sq_nmse": float(np.mean(bias2 / V)),
        "scale_nmse": float(np.mean(scale / V)),
        "corr_nmse": float(np.mean(corr / V)),
        "pred_energy_over_ref": float(np.mean(vp / V)),
        "target_energy_over_ref": float(np.mean(vy / V)),
        "pearson_r": float(np.mean(r)),
        "calibration_slope": float(np.mean(slope)),
        "closure_abs": closure_abs,
    }


def cyclic_temporal_shift(arr: np.ndarray, shift_frames: int) -> np.ndarray:
    """Exact bijection cyclic shift within a participant's frozen support."""
    n = arr.shape[0]
    k = int(shift_frames) % n
    if k == 0:
        raise ValueError("shift_frames must be non-zero mod support length")
    return np.roll(arr, k, axis=0)


def participant_mismatch_map(eval_pids: Sequence[str]) -> dict[str, str]:
    """Deterministic derangement (no participant maps to self)."""
    pids = sorted(str(p) for p in eval_pids)
    if len(pids) < 2:
        raise ValueError("derangement requires >=2 participants")
    return {pids[i]: pids[(i + 1) % len(pids)] for i in range(len(pids))}


def ds002725_shared_stimulus_control_spec() -> dict[str, Any]:
    """Frozen specification for future R13B ds002725 shared-stimulus controls."""
    return {
        "dataset": "ds002725",
        "nuisance_contract": {
            "columns": 55,
            "observed_rank": 53,
            "groups": ["trial_hrf_td_24", "behavior4_FEELTRACE", "motion24", "trend3"],
            "note": "Inherited verbatim from R11B/R11G spatial stage; no target refit in R13A.",
        },
        "stimulus_locked_vs_shifted": {
            "locked": "offset 0 aligned to classicalMusic timeline",
            "shifted_offsets_frames": [30, 60],
            "operation": "cyclic within-support shift applied to features; targets/allocations unchanged",
        },
        "cross_participant_alignment_control": "derangement matching participant i EEG features to participant (i+1 mod N) shared-stimulus target timeline",
        "leave_one_segment_trial_sensitivity": "split 120-frame support into 4x30-frame segments; leave-one-segment-out diagnostic on future authorized evaluation",
        "status": "INTERFACE_PREPARED_NOT_EXECUTED_ON_REAL_TARGETS",
    }


class R12GDiagnosticInterface(ABC):
    """Documented placeholder interface for the independently verified R12G diagnostic.

    Deliberately does NOT invent, implement, or approximate R12G's final method.
    To be bound only after R12G is independently finalized, verified, and merged
    under separate researcher authorization.
    """
    status: str = "UNBOUND_PENDING_INDEPENDENT_R12G_FINALIZATION"

    @abstractmethod
    def compute_diagnostic(self, readout_outputs: Mapping[str, Any], metadata: Mapping[str, Any]) -> dict[str, Any]:
        raise NotImplementedError("R12G diagnostic is independently active; no approximation permitted in R13A.")


def run_synthetic_suite() -> dict[str, Any]:
    cfg = load_cfg()
    rng = np.random.default_rng(20261223)
    checks = []
    def rec(name: str, ok: bool, detail=None):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})
        if not ok:
            print("FAIL:", name, detail)

    grid = cfg["readout_interfaces"]["alpha_grid_extended"]
    # Test across all 3 reduced budgets (B360, B270, B180) and N=3,6,9
    for bname, B, ns in [("B360", 360, [3, 6]), ("B270", 270, [3, 6, 9]), ("B180", 180, [3, 6, 9])]:
        for N in ns:
            L = B // N
            segs = {i: {"alias": f"s{i}", "x": rng.normal(size=(L, 800)), "y": rng.normal(size=(L, 64)), "length": L} for i in range(N)}
            chunk = N // 3
            folds = [{"inner_fold": k, "fit_slots": [j for j in range(N) if j not in range(k*chunk, (k+1)*chunk)], "validation_slots": list(range(k*chunk, (k+1)*chunk))} for k in range(3)]
            bundle = fit_all_readout_arms(segs, folds, B, grid, rho_c=0.01, fixed_alpha=100.0)
            X_ev = rng.normal(size=(L, 800))
            Y_ev = rng.normal(size=(L, 64))
            ref_var = np.concatenate([segs[i]["y"] for i in range(N)], axis=0).var(axis=0, ddof=0)
            ok_all = True
            for nm in ("A", "H", "C", "R100", "zero", "train_mean"):
                P = predict_arm_or_null(bundle, nm, X_ev)
                dec = prediction_energy_decomposition(P, Y_ev, ref_var)
                ok_all &= (P.shape == (L, 64) and np.isfinite(P).all() and dec["closure_abs"] <= 1e-10)
            ok_all &= abs(bundle["arms"]["C"]["df"] - 0.01 * B) / (0.01 * B) <= 1e-6
            rec(f"controls_{bname}_N{N}", ok_all, {"df_C": bundle["arms"]["C"]["df"], "df_R100": bundle["arms"]["R100"]["df"]})

    # Test temporal shift bijection & single-wrap
    arr = np.arange(120 * 4, dtype=np.float32).reshape(120, 4)
    sh = cyclic_temporal_shift(arr, 30)
    sh_back = cyclic_temporal_shift(sh, -30)
    rec("cyclic_shift_bijection_120_30", bool(np.array_equal(arr, sh_back) and not np.array_equal(arr, sh)))

    # Test participant mismatch derangement
    dm5 = participant_mismatch_map([f"p{i}" for i in range(5)])
    rec("derangement_n5_no_fixed_points", all(k != v for k, v in dm5.items()) and set(dm5.values()) == set(dm5.keys()))
    dm12 = participant_mismatch_map([f"p{i}" for i in range(12)])
    rec("derangement_n12_no_fixed_points", all(k != v for k, v in dm12.items()) and set(dm12.values()) == set(dm12.keys()))

    # Test shared-stimulus control spec presence & R12G stub fails closed
    spec = ds002725_shared_stimulus_control_spec()
    rec("ds002725_shared_stimulus_spec_present", spec["nuisance_contract"]["columns"] == 55 and spec["nuisance_contract"]["observed_rank"] == 53)
    rec("r12g_interface_is_abstract_unbound", R12GDiagnosticInterface.status == "UNBOUND_PENDING_INDEPENDENT_R12G_FINALIZATION")

    n_pass = sum(1 for c in checks if c["pass"])
    out = {
        "schema": "icme-r13a-task4-controls-synthetic-v1",
        "created_utc": utc(),
        "total_checks": len(checks), "passed": n_pass, "failed": len(checks) - n_pass,
        "all_pass": n_pass == len(checks),
        "ds002725_shared_stimulus_contract": spec,
        "r12g_interface_status": R12GDiagnosticInterface.status,
        "real_targets_accessed": False,
        "checks": checks,
    }
    write_json(HERE / "R13A_TASK4_CONTROLS_SYNTHETIC.json", out)
    print(f"TASK4_CONTROLS_SYNTHETIC: {n_pass}/{len(checks)} PASS")
    if n_pass != len(checks):
        raise SystemExit(1)
    return out


if __name__ == "__main__":
    run_synthetic_suite()
