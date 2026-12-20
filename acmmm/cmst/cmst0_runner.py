"""CMST-0C frozen practical-informativeness screen runner.

Writes private artifacts only under designated
/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/.
Certificate calculations receive only observed supervision (ObservedBlockSupervision) and
frozen operators; hidden full labels are used only in isolated reference checks and are never
persisted or passed to certificate functions. No GPU, no new datasets/checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.cmst import cmst0_core as core

WORKTREE = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = WORKTREE / "acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md"
PRIVATE_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0"
)
FREEZE_RECEIPT = PRIVATE_ROOT / "cmst0_freeze_receipt_v1.json"
RESULTS_JSON = PRIVATE_ROOT / "cmst0_private_results_v1.json"
PUBLIC_SUMMARY = PRIVATE_ROOT / "cmst0_public_summary_v1.json"
RESOURCE_RECEIPT = PRIVATE_ROOT / "cmst0_resource_receipt_v1.json"
OBSERVED_NPZ = PRIVATE_ROOT / "cmst0_private_arrays_v1.npz"

METHODS = (
    "minimum_norm_completion_ranking",
    "conservative_direct_contrast_bound",
    "separate_individual_energy_ball_bounds",
    "dense_joint_trust_region",
    "lowrank_joint_trust_region",
)


def _sha256_file(path: Path) -> str:
    return core.file_sha256(path)


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git", "-C", str(WORKTREE)] + args, text=True).strip()


def write_or_validate_freeze_receipt() -> dict[str, Any]:
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError(PROTOCOL_PATH)
    protocol_sha = _sha256_file(PROTOCOL_PATH)
    toplevel = Path(_git(["rev-parse", "--show-toplevel"])).resolve()
    if toplevel != WORKTREE.resolve():
        raise RuntimeError(f"worktree mismatch {toplevel}")
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    if branch != "codex/acmmm-robust-fusion":
        raise RuntimeError(f"unexpected branch {branch}")
    head = _git(["rev-parse", "HEAD"])
    protocol_commit = _git(["log", "-1", "--format=%H", "--", str(PROTOCOL_PATH.relative_to(WORKTREE))])
    PRIVATE_ROOT.mkdir(parents=True, exist_ok=True)
    if FREEZE_RECEIPT.exists():
        receipt = json.loads(FREEZE_RECEIPT.read_text(encoding="utf-8"))
        if receipt.get("protocol_sha256") != protocol_sha:
            raise RuntimeError("protocol hash changed after freeze receipt creation")
        return receipt
    receipt = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": protocol_sha,
        "protocol_commit": protocol_commit,
        "current_head_at_receipt_creation": head,
        "branch": branch,
        "worktree": str(WORKTREE),
        "resource_caps": {
            "gpu_hours": 0,
            "cpu_core_hours_max": 2,
            "additional_private_storage_bytes_max": 500_000_000,
            "new_dataset_checkpoint_downloads": 0,
        },
        "statement": "Freeze receipt created before any frozen-seed CMST-0C screen scoring.",
    }
    FREEZE_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def _interval_of_solution(sol: dict[str, Any], method: str, r: float, par: dict[str, Any]) -> tuple[float, float]:
    if method == "minimum_norm_completion_ranking":
        return None, None  # point ranking not interval
    if method == "conservative_direct_contrast_bound":
        res = core.conservative_direct_contrast_bound(sol["c0"], sol["b"], sol["M"], r)
        return float(res["min"]), float(res["max"])
    raise ValueError(method)


def _extrema_kkt_summary(ext: dict[str, Any], M: np.ndarray, b: np.ndarray, r: float) -> dict[str, Any]:
    """Compact KKT/primal/witness objective summary for trust-region extrema."""
    M = np.asarray(M, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    scale = max(1.0, float(np.linalg.norm(M, ord="fro")), float(np.linalg.norm(b, 2)))
    out: dict[str, Any] = {"all_pass": True}
    for label in ("min", "max"):
        res = ext[f"{label}_solver"]
        norm = float(res["norm"])
        primal_ok = bool(res["primal_feasible"] and norm <= r + 1e-7 * max(1.0, r))
        stat_ok = bool(r == 0.0 or float(res["stationarity_residual"]) <= core.KKT_TOL * scale)
        dual_ok = bool(res["dual_feasible"])
        comp_ok = bool(float(res["complementarity"]) <= core.KKT_TOL * max(1.0, r))
        witness_obj = float(ext[f"{label}_witness_objective"])
        target = float(ext[label])
        obj_ok = bool(abs(witness_obj - target) <= core.PARITY_TOL * max(1.0, abs(target), abs(witness_obj)))
        passed = primal_ok and stat_ok and dual_ok and comp_ok and obj_ok
        out[label] = {
            "norm": norm,
            "mu": float(res["mu"]),
            "interior": bool(res["interior"]),
            "hard_case": bool(res["hard_case"]),
            "primal_feasible": bool(res["primal_feasible"]),
            "stationarity_residual": float(res["stationarity_residual"]),
            "dual_feasible": bool(res["dual_feasible"]),
            "complementarity": float(res["complementarity"]),
            "witness_objective": witness_obj,
            "endpoint_objective": target,
            "primal_ok": primal_ok,
            "stationarity_ok": stat_ok,
            "dual_ok": dual_ok,
            "complementarity_ok": comp_ok,
            "witness_objective_ok": obj_ok,
            "passed": passed,
        }
        out["all_pass"] = bool(out["all_pass"] and passed)
    return out


def _evaluate_screen_cell(
    H1: np.ndarray,
    H2: np.ndarray,
    obs: core.ObservedBlockSupervision,
    Y_hidden: np.ndarray,
    n_train_obs: int,
    measure_memory: bool = False,
) -> dict[str, Any]:
    """Evaluate one screen cell with certificate-visible methods and isolated reference checks."""
    r = float(obs.radius)
    system = obs.measurement_system
    if system is None:
        system = core.prepare_measurement_system(obs.A)
    t_setup0 = time.perf_counter()
    t_setup_cpu0 = time.process_time()
    par = system.parameterize(obs.c)
    setup_time = time.perf_counter() - t_setup0
    setup_cpu = time.process_time() - t_setup_cpu0

    # Hidden full-label reference (isolated from all certificate/solver calls below)
    hidden_contrast = core.full_label_contrast(
        H1, H2, Y_hidden[:n_train_obs], Y_hidden[n_train_obs:]
    )

    result: dict[str, Any] = {
        "radius": r,
        "setup_time_seconds": float(setup_time),
        "setup_cpu_seconds": float(setup_cpu),
        "reference_only_hidden_contrast": float(hidden_contrast),
        "methods": {},
    }

    # 1. Minimum-norm completion rank (point ranking, not deterministic certificate)
    t0 = time.perf_counter(); c0cpu = time.process_time()
    a = par["a"]
    delta_a = float(core.contrast_from_labels(H1, H2, n_train_obs, obs.T, a))
    minnorm_time = time.perf_counter() - t0
    minnorm_cpu = time.process_time() - c0cpu
    minnorm_sign = 1 if delta_a > core.SIGN_EPS else (-1 if delta_a < -core.SIGN_EPS else 0)
    minnorm_incorrect = bool((minnorm_sign > 0 and hidden_contrast <= 0) or (minnorm_sign < 0 and hidden_contrast >= 0))
    result["methods"]["minimum_norm_completion_ranking"] = {
        "point_estimate": float(delta_a),
        "certificate_sign": 0,  # not a deterministic certificate
        "point_ranking_sign": int(minnorm_sign),
        "point_ranking_incorrect": minnorm_incorrect,
        "width": 0.0,
        "time_seconds": float(minnorm_time),
        "cpu_seconds": float(minnorm_cpu),
        "peak_traced_bytes": None,
    }

    # 2. Direct conservative outer bound
    t0 = time.perf_counter(); c0cpu = time.process_time()
    if measure_memory:
        tracemalloc.start()
    lco = core.lowrank_contrast_coefficients(H1, H2, obs.A, obs.c, obs.T, precomputed=par)
    dres = core.conservative_direct_contrast_bound(lco["c0"], lco["b"], lco["M"], r)
    if measure_memory:
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    else:
        peak = None
    direct_time = time.perf_counter() - t0; direct_cpu = time.process_time() - c0cpu
    Ld, Ud = float(dres["min"]), float(dres["max"])
    certd = core.certificate_from_interval(Ld, Ud)
    result["methods"]["conservative_direct_contrast_bound"] = {
        "min": Ld, "max": Ud, "width": float(Ud - Ld),
        "certificate_sign": int(certd),
        "incorrect_certificate": bool((certd > 0 and hidden_contrast <= 0) or (certd < 0 and hidden_contrast >= 0)),
        "contains_hidden": bool(Ld - 1e-7 <= hidden_contrast <= Ud + 1e-7),
        "time_seconds": float(direct_time), "cpu_seconds": float(direct_cpu),
        "peak_traced_bytes": int(peak) if peak is not None else None,
    }

    # 3. Separately sharp individual energy-ball risk bounds
    t0 = time.perf_counter(); c0cpu = time.process_time()
    if measure_memory:
        tracemalloc.start()
    sres = core.separate_individual_energy_ball_bounds(H1, H2, obs.A, obs.c, obs.T, r, precomputed=par)
    if measure_memory:
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    else:
        peak = None
    sep_time = time.perf_counter() - t0; sep_cpu = time.process_time() - c0cpu
    Ls, Us = float(sres["min"]), float(sres["max"])
    certs = core.certificate_from_interval(Ls, Us)
    sep_kkt1 = _extrema_kkt_summary(sres["extrema1"], sres["risk1_coeffs"]["M"], sres["risk1_coeffs"]["b"], r)
    sep_kkt2 = _extrema_kkt_summary(sres["extrema2"], sres["risk2_coeffs"]["M"], sres["risk2_coeffs"]["b"], r)
    result["methods"]["separate_individual_energy_ball_bounds"] = {
        "min": Ls, "max": Us, "width": float(Us - Ls),
        "certificate_sign": int(certs),
        "incorrect_certificate": bool((certs > 0 and hidden_contrast <= 0) or (certs < 0 and hidden_contrast >= 0)),
        "contains_hidden": bool(Ls - 1e-7 <= hidden_contrast <= Us + 1e-7),
        "kkt": {"risk1": sep_kkt1, "risk2": sep_kkt2, "all_pass": bool(sep_kkt1["all_pass"] and sep_kkt2["all_pass"])},
        "time_seconds": float(sep_time), "cpu_seconds": float(sep_cpu),
        "peak_traced_bytes": int(peak) if peak is not None else None,
    }

    # 4. Conventional exact dense joint trust region
    t0 = time.perf_counter(); c0cpu = time.process_time()
    if measure_memory:
        tracemalloc.start()
    dj = core.dense_joint_trust_region(H1, H2, obs.A, obs.c, obs.T, r, precomputed=par)
    if measure_memory:
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    else:
        peak = None
    dtime = time.perf_counter() - t0; dcpu = time.process_time() - c0cpu
    Ldj, Udj = float(dj["min"]), float(dj["max"])
    certdj = core.certificate_from_interval(Ldj, Udj)
    result["methods"]["dense_joint_trust_region"] = {
        "min": Ldj, "max": Udj, "width": float(Udj - Ldj),
        "certificate_sign": int(certdj),
        "incorrect_certificate": bool((certdj > 0 and hidden_contrast <= 0) or (certdj < 0 and hidden_contrast >= 0)),
        "contains_hidden": bool(Ldj - 1e-7 <= hidden_contrast <= Udj + 1e-7),
        "min_witness_objective": float(dj["extrema"]["min_witness_objective"]),
        "max_witness_objective": float(dj["extrema"]["max_witness_objective"]),
        "kkt": _extrema_kkt_summary(dj["extrema"], dj["coeffs"]["M"], dj["coeffs"]["b"], r),
        "coeff_norms": {"c0_abs": abs(float(dj["coeffs"]["c0"])),
                        "b_norm": float(np.linalg.norm(dj["coeffs"]["b"])),
                        "M_fro_norm": float(np.linalg.norm(dj["coeffs"]["M"], ord="fro"))},
        "time_seconds": float(dtime), "cpu_seconds": float(dcpu),
        "peak_traced_bytes": int(peak) if peak is not None else None,
    }

    # 5. Exact low-rank joint trust region
    t0 = time.perf_counter(); c0cpu = time.process_time()
    if measure_memory:
        tracemalloc.start()
    lj = core.lowrank_joint_trust_region(H1, H2, obs.A, obs.c, obs.T, r, precomputed=par)
    if measure_memory:
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    else:
        peak = None
    ltime = time.perf_counter() - t0; lcpu = time.process_time() - c0cpu
    Llj, Ulj = float(lj["min"]), float(lj["max"])
    certlj = core.certificate_from_interval(Llj, Ulj)
    result["methods"]["lowrank_joint_trust_region"] = {
        "min": Llj, "max": Ulj, "width": float(Ulj - Llj),
        "certificate_sign": int(certlj),
        "incorrect_certificate": bool((certlj > 0 and hidden_contrast <= 0) or (certlj < 0 and hidden_contrast >= 0)),
        "contains_hidden": bool(Llj - 1e-7 <= hidden_contrast <= Ulj + 1e-7),
        "min_witness_objective": float(lj["extrema"]["min_witness_objective"]),
        "max_witness_objective": float(lj["extrema"]["max_witness_objective"]),
        "kkt": _extrema_kkt_summary(lj["extrema"], lj["coeffs"]["M"], lj["coeffs"]["b"], r),
        "coeff_norms": {"c0_abs": abs(float(lj["coeffs"]["c0"])),
                        "b_norm": float(np.linalg.norm(lj["coeffs"]["b"])),
                        "M_fro_norm": float(np.linalg.norm(lj["coeffs"]["M"], ord="fro"))},
        "time_seconds": float(ltime), "cpu_seconds": float(lcpu),
        "peak_traced_bytes": int(peak) if peak is not None else None,
    }
    result["dense_lowrank_abs_diff_min"] = float(abs(Ldj - Llj))
    result["dense_lowrank_abs_diff_max"] = float(abs(Udj - Ulj))
    result["dense_lowrank_abs_diff_witness_min"] = float(abs(
        float(dj["extrema"]["min_witness_objective"]) - float(lj["extrema"]["min_witness_objective"])
    ))
    result["dense_lowrank_abs_diff_witness_max"] = float(abs(
        float(dj["extrema"]["max_witness_objective"]) - float(lj["extrema"]["max_witness_objective"])
    ))
    result["dense_lowrank_cert_match"] = bool(certdj == certlj)
    return result


def _evaluate_small_exhaustive_cases() -> dict[str, Any]:
    systems: dict[tuple[str, int], core.MeasurementSystem] = {}
    for condition in core.CONDITIONS:
        for b in (2, 4):
            A, _, _ = core.block_average_measurement_matrix(2, 1, core.T_TARGET, b, condition)
            systems[(condition, b)] = core.prepare_measurement_system(A)
    records = []
    containment_violations = 0
    incorrect_certs = 0
    min_width_gap = float("inf")
    method_gap_acc: dict[str, list[float]] = {
        "dense_joint_trust_region": [], "lowrank_joint_trust_region": [],
        "conservative_direct_contrast_bound": [], "separate_individual_energy_ball_bounds": [],
    }
    for seed in core.SMALL_SEEDS:
        case = core.build_small_case_operators_and_labels(seed)
        H1, H2, hidden = case["H1"], case["H2"], case["Y_hidden"]
        for condition in core.CONDITIONS:
            for b in (2, 4):
                obs = core.make_observed_block_supervision_for_split(
                    hidden, 2, b, condition, measurement_system=systems[(condition, b)]
                )
                par = systems[(condition, b)].parameterize(obs.c)
                sol_d = core.dense_joint_trust_region(H1, H2, obs.A, obs.c, obs.T, obs.radius, precomputed=par)
                sol_l = core.lowrank_joint_trust_region(H1, H2, obs.A, obs.c, obs.T, obs.radius, precomputed=par)
                co = sol_d["coeffs"]
                sol_direct = core.conservative_direct_contrast_bound(co["c0"], co["b"], co["M"], obs.radius)
                sol_sep = core.separate_individual_energy_ball_bounds(H1, H2, obs.A, obs.c, obs.T, obs.radius, precomputed=par)
                ref = core.exhaustive_support_reference(
                    H1, H2, obs.A, obs.c, obs.T, 2, max_completions=200000
                )
                h_delta = core.full_label_contrast(H1, H2, hidden[:2], hidden[2:])
                intervals = {
                    "dense_joint_trust_region": (float(sol_d["min"]), float(sol_d["max"])),
                    "lowrank_joint_trust_region": (float(sol_l["min"]), float(sol_l["max"])),
                    "conservative_direct_contrast_bound": (float(sol_direct["min"]), float(sol_direct["max"])),
                    "separate_individual_energy_ball_bounds": (float(sol_sep["min"]), float(sol_sep["max"])),
                }
                cell_gaps: dict[str, float] = {}
                for method, (L, U) in intervals.items():
                    if float(np.min(ref["values"])) < L - core.ENUM_TOL or float(np.max(ref["values"])) > U + core.ENUM_TOL:
                        containment_violations += 1
                    if not (L - 1e-7 <= h_delta <= U + 1e-7):
                        containment_violations += 1
                    sign = core.certificate_from_interval(L, U)
                    if (sign > 0 and h_delta <= 0) or (sign < 0 and h_delta >= 0):
                        incorrect_certs += 1
                    wgap = float((U - L) - (ref["max"] - ref["min"]))
                    if wgap < -core.ENUM_TOL:
                        containment_violations += 1
                    method_gap_acc[method].append(wgap)
                    cell_gaps[method] = wgap
                records.append(
                    {
                        "small_seed": int(seed), "condition": condition, "block_size": int(b),
                        "n_completions": int(ref["n_completions"]),
                        "support_min": float(ref["min"]), "support_max": float(ref["max"]),
                        "support_width": float(ref["max"] - ref["min"]),
                        "reference_only_hidden_contrast": float(h_delta),
                        "dense_lowrank_abs_diff_min": float(abs(sol_d["min"] - sol_l["min"])),
                        "dense_lowrank_abs_diff_max": float(abs(sol_d["max"] - sol_l["max"])),
                        "support_relaxation_width_gap": cell_gaps,
                    }
                )
    summary = {
        "n_records": len(records),
        "containment_violations": int(containment_violations),
        "incorrect_certificates": int(incorrect_certs),
        "support_relaxation_width_gap_summary": {
            m: {
                "mean": float(np.mean(vals)),
                "max": float(np.max(vals)),
                "min": float(np.min(vals)),
            }
            for m, vals in method_gap_acc.items()
        },
    }
    return {"records": records, "summary": summary}


def _swap_within_mixed_observed_block(hidden: np.ndarray, A: np.ndarray) -> np.ndarray | None:
    """Swap a 0/1 pair inside one mixed normalized block row, preserving A z exactly."""
    z = hidden.reshape(-1)
    for row in A:
        idx = np.flatnonzero(np.abs(row) > 1e-12)
        if idx.size <= 1:
            continue
        vals = z[idx]
        zeros = idx[vals == 0.0]
        ones = idx[vals == 1.0]
        if zeros.size and ones.size:
            z2 = z.copy()
            z2[zeros[0]] = 1.0
            z2[ones[0]] = 0.0
            return z2.reshape(hidden.shape)
    return None


def _hidden_isolation_check(screen_systems: dict[tuple[str, int], core.MeasurementSystem]) -> dict[str, Any]:
    """Mutate hidden labels within mixed observed blocks preserving c; intervals/certs must be unchanged."""
    params = core.build_frozen_parameters()
    base = core.generate_screen_base(core.CMST_SEEDS[0])
    hidden = core.generate_hidden_labels(base, "informative_view1_better", params)
    X1, X2 = core.generate_screen_views(base, "informative_view1_better", params)
    H1, H2, _, _ = core.compute_screen_ridge_operators(X1, X2)
    details: list[dict[str, Any]] = []
    global_max_c = 0.0
    global_max_l = 0.0
    global_max_u = 0.0
    all_certs_same = True
    all_passed = True
    n_performed = 0
    for condition in core.CONDITIONS:
        for b in core.BLOCK_SIZES:
            system = screen_systems[(condition, b)]
            obs1 = core.make_observed_block_supervision_for_split(
                hidden, core.N_TRAIN_OBS, b, condition, measurement_system=system
            )
            sol1 = core.solution_from_observed(H1, H2, obs1)
            hidden2 = _swap_within_mixed_observed_block(hidden, obs1.A)
            if hidden2 is None:
                details.append({
                    "condition": condition, "block_size": int(b), "performed": False,
                    "passed": True, "note": "no mixed block larger than 1; observed constraints identify this pattern",
                })
                continue
            n_performed += 1
            obs2 = core.make_observed_block_supervision_for_split(
                hidden2, core.N_TRAIN_OBS, b, condition, measurement_system=system
            )
            sol2 = core.solution_from_observed(H1, H2, obs2)
            c_diff = float(np.max(np.abs(obs1.c - obs2.c)))
            keys = ("dense", "lowrank", "direct", "separate")
            l_diff = max(abs(sol1[k]["min"] - sol2[k]["min"]) for k in keys)
            u_diff = max(abs(sol1[k]["max"] - sol2[k]["max"]) for k in keys)
            certs_same = all(
                core.certificate_from_interval(sol1[k]["min"], sol1[k]["max"])
                == core.certificate_from_interval(sol2[k]["min"], sol2[k]["max"])
                for k in keys
            )
            passed = bool(c_diff <= core.ALG_TOL and l_diff <= core.ALG_TOL and u_diff <= core.ALG_TOL and certs_same)
            global_max_c = max(global_max_c, c_diff)
            global_max_l = max(global_max_l, l_diff)
            global_max_u = max(global_max_u, u_diff)
            all_certs_same = bool(all_certs_same and certs_same)
            all_passed = bool(all_passed and passed)
            details.append({
                "condition": condition, "block_size": int(b), "performed": True, "passed": passed,
                "max_c_diff": c_diff, "max_L_diff": l_diff, "max_U_diff": u_diff,
                "certificates_identical": bool(certs_same),
            })
    return {
        "performed": n_performed > 0,
        "n_configurations_checked": len(details),
        "n_mutated_configurations": int(n_performed),
        "n_unique_no_alternative_configurations": len(details) - n_performed,
        "passed": bool(all_passed and all_certs_same),
        "max_c_diff": float(global_max_c),
        "max_L_diff": float(global_max_l),
        "max_U_diff": float(global_max_u),
        "certificates_identical_all": bool(all_certs_same),
        "tolerance": float(core.ALG_TOL),
        "details": details,
        "note": "Representative seed-0 informative scenario across all conditions/block sizes; full all-cell mutation check is performed in independent replay.",
    }

def _aggregate_screen(seed_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-cell seed records into scenario/condition/block/method metrics."""
    cells: dict[str, dict[str, Any]] = {}
    # Key configuration cells
    keys = sorted({(r["scenario"], r["condition"], r["block_size"]) for r in seed_records})
    for scenario, condition, b in keys:
        cell_key = f"{scenario}|{condition}|b{b}"
        subset = [r for r in seed_records if r["scenario"] == scenario and r["condition"] == condition and r["block_size"] == b]
        n = len(subset)
        methods_out: dict[str, Any] = {}
        for method in METHODS:
            intervals = [r["methods"][method] for r in subset]
            if method == "minimum_norm_completion_ranking":
                signs = [x["point_ranking_sign"] for x in intervals]
                nonzero = sum(1 for s in signs if s != 0)
                incorrect = sum(1 for x in intervals if x["point_ranking_incorrect"])
                methods_out[method] = {
                    "type": "point_ranking_not_certificate",
                    "nonzero_sign_rate": nonzero / n,
                    "point_ranking_incorrect_count": incorrect,
                    "point_ranking_accuracy_excl_ties": (
                        float(np.mean([
                            (1.0 if not x["point_ranking_incorrect"] else 0.0)
                            for x in intervals if x["point_ranking_sign"] != 0
                        ])) if nonzero else None
                    ),
                    "abstention_rate": 1.0 - nonzero / n,
                    "width_mean_all": 0.0,
                    "certificate_rate": None,
                    "incorrect_deterministic_certificates": None,
                    "contains_hidden_violations": 0,
                    "time_seconds_total": float(sum(x["time_seconds"] for x in intervals)),
                    "cpu_seconds_total": float(sum(x["cpu_seconds"] for x in intervals)),
                }
            else:
                certs = [x["certificate_sign"] for x in intervals]
                nonzero = sum(1 for s in certs if s != 0)
                incorrect = sum(1 for x in intervals if x["incorrect_certificate"])
                contains_viol = sum(1 for x in intervals if not x["contains_hidden"])
                widths = [float(x["width"]) for x in intervals]
                methods_out[method] = {
                    "type": "deterministic_outer_bound",
                    "certificate_rate": nonzero / n,
                    "abstention_rate": 1.0 - nonzero / n,
                    "incorrect_deterministic_certificates": int(incorrect),
                    "contains_hidden_violations": int(contains_viol),
                    "width_mean_all": float(np.mean(widths)),
                    "width_median_all": float(np.median(widths)),
                    "min_mean": float(np.mean([x["min"] for x in intervals])),
                    "max_mean": float(np.mean([x["max"] for x in intervals])),
                    "certificate_sign_counts": {
                        "-1": sum(1 for s in certs if s == -1),
                        "0": sum(1 for s in certs if s == 0),
                        "+1": sum(1 for s in certs if s == 1),
                    },
                    "time_seconds_total": float(sum(x["time_seconds"] for x in intervals)),
                    "cpu_seconds_total": float(sum(x["cpu_seconds"] for x in intervals)),
                    "peak_traced_bytes_max": max(
                        [x["peak_traced_bytes"] for x in intervals if x.get("peak_traced_bytes") is not None],
                        default=None,
                    ),
                    "peak_traced_bytes_mean_nonnull": (
                        float(np.mean([x["peak_traced_bytes"] for x in intervals if x.get("peak_traced_bytes") is not None]))
                        if any(x.get("peak_traced_bytes") is not None for x in intervals) else None
                    ),
                }
        # Parity between dense and lowrank
        max_par_min = max(r["dense_lowrank_abs_diff_min"] for r in subset)
        max_par_max = max(r["dense_lowrank_abs_diff_max"] for r in subset)
        max_par_wmin = max(r["dense_lowrank_abs_diff_witness_min"] for r in subset)
        max_par_wmax = max(r["dense_lowrank_abs_diff_witness_max"] for r in subset)
        cert_matches = all(r["dense_lowrank_cert_match"] for r in subset)
        # Cert-rate improvement over separate
        rate_joint = methods_out["lowrank_joint_trust_region"]["certificate_rate"]
        rate_sep = methods_out["separate_individual_energy_ball_bounds"]["certificate_rate"]
        width_sep = methods_out["separate_individual_energy_ball_bounds"]["width_mean_all"]
        width_joint = methods_out["lowrank_joint_trust_region"]["width_mean_all"]
        cells[cell_key] = {
            "scenario": scenario, "condition": condition, "block_size": int(b), "n_seeds": n,
            "methods": methods_out,
            "dense_lowrank_max_abs_diff_min": float(max_par_min),
            "dense_lowrank_max_abs_diff_max": float(max_par_max),
            "dense_lowrank_max_abs_diff_witness_min": float(max_par_wmin),
            "dense_lowrank_max_abs_diff_witness_max": float(max_par_wmax),
            "dense_lowrank_cert_match_all": bool(cert_matches),
            "joint_minus_separate_certification_rate_pp": float(100.0 * (rate_joint - rate_sep)),
            "joint_minus_separate_width_mean": float(width_sep - width_joint),
            "joint_over_separate_width_ratio": float(width_joint / width_sep) if width_sep > 0 else None,
        }
    return cells


def run_screen() -> dict[str, Any]:
    t0 = time.perf_counter()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    freeze_receipt = write_or_validate_freeze_receipt()
    params = core.build_frozen_parameters()
    expected_hashes = {
        "L1": "1de214ff97a6c3f3e173a94699bae051845e3ecccb45428a7ec75fdd52f8c67e",
        "L2": "3253889666dfd3d2e9e42889373e008fa08688c45d0272e2fe751cdb955a34df",
        "B": "82edff2c3eaaa3644087d0fa712b14f1db67f11b06a2005093b42df7f0d5ee47",
        "bias": "9fdda94498e9b49c6bbeec11acce5d56a497f6303b172cc676122c87f054af7a",
    }
    if params["sha256"] != expected_hashes:
        raise RuntimeError("frozen parameter hash mismatch")

    print("CMST-0C screen starting; freeze receipt bound.", flush=True)
    # Precompute measurement systems for fixed A by (condition, block size).
    screen_systems: dict[tuple[str, int], core.MeasurementSystem] = {}
    setup_start = time.perf_counter()
    for condition in core.CONDITIONS:
        for b in core.BLOCK_SIZES:
            A, _, _ = core.block_average_measurement_matrix(core.N_TRAIN_OBS, core.N_TEST_OBS, core.T_TARGET, b, condition)
            screen_systems[(condition, b)] = core.prepare_measurement_system(A)
    system_setup_seconds = time.perf_counter() - setup_start

    seed_records: list[dict[str, Any]] = []
    observed_store_cell_indices: list[int] = []
    observed_store_c: list[np.ndarray] = []
    scenario_names = tuple(core.SCENARIO_SIGMAS.keys())
    H1_all = np.zeros(
        (len(core.CMST_SEEDS), len(scenario_names), core.N_TEST_OBS, core.N_TRAIN_OBS), dtype=np.float64
    )
    H2_all = np.zeros_like(H1_all)
    total_cells = len(core.CMST_SEEDS) * len(core.SCENARIO_SIGMAS) * len(core.CONDITIONS) * len(core.BLOCK_SIZES)
    completed = 0
    t_screen0 = time.perf_counter()
    for si, seed in enumerate(core.CMST_SEEDS):
        base = core.generate_screen_base(seed)
        for sci, scenario in enumerate(core.SCENARIO_SIGMAS):
            X1, X2 = core.generate_screen_views(base, scenario, params)
            H1, H2, _, _ = core.compute_screen_ridge_operators(X1, X2)
            H1_all[si, sci, :, :] = H1
            H2_all[si, sci, :, :] = H2
            hidden = core.generate_hidden_labels(base, scenario, params)
            for condition in core.CONDITIONS:
                for b in core.BLOCK_SIZES:
                    system = screen_systems[(condition, b)]
                    obs = core.make_observed_block_supervision_for_split(
                        hidden, core.N_TRAIN_OBS, b, condition, measurement_system=system
                    )
                    measure_mem = (seed == core.CMST_SEEDS[0] and scenario == "informative_view1_better")
                    ev = _evaluate_screen_cell(H1, H2, obs, hidden, core.N_TRAIN_OBS, measure_memory=measure_mem)
                    cell_idx = len(seed_records)
                    obs_hash = hashlib.sha256(np.ascontiguousarray(obs.c, dtype=np.float64).tobytes()).hexdigest()
                    persist_c = bool(int(b) >= 2)
                    if persist_c:
                        observed_store_cell_indices.append(int(cell_idx))
                        observed_store_c.append(np.asarray(obs.c, dtype=np.float64).copy())
                    seed_records.append(
                        {
                            "seed": int(seed), "scenario": scenario, "condition": condition, "block_size": int(b),
                            "observed_c_sha256": obs_hash,
                            "observed_c_persisted": persist_c,
                            **ev,
                        }
                    )
                    completed += 1
                    if completed % 120 == 0 or completed == total_cells:
                        print(f"completed {completed}/{total_cells} cells at {time.perf_counter() - t_screen0:.1f}s", flush=True)
    screen_seconds = time.perf_counter() - t_screen0

    if observed_store_c:
        c_values = np.concatenate(observed_store_c).astype(np.float64, copy=False)
        c_offsets = [0]
        for arr in observed_store_c:
            c_offsets.append(c_offsets[-1] + int(arr.size))
        np.savez(
            OBSERVED_NPZ,
            c_values=c_values,
            c_offsets=np.asarray(c_offsets, dtype=np.int64),
            c_cell_indices=np.asarray(observed_store_cell_indices, dtype=np.int64),
            H1_all=H1_all,
            H2_all=H2_all,
            seeds=np.asarray(core.CMST_SEEDS, dtype=np.int64),
            scenario_names=np.asarray(scenario_names, dtype="U64"),
        )
    else:
        raise RuntimeError("no observed measurements collected for persistence")

    small = _evaluate_small_exhaustive_cases()
    hidden_isolation = _hidden_isolation_check(screen_systems)
    cells = _aggregate_screen(seed_records)

    # Practical gates / technical screen checks
    primary_key = "informative_view1_better|partial_train_partial_test|b2"
    primary = cells[primary_key]
    rate_joint = float(primary["methods"]["lowrank_joint_trust_region"]["certificate_rate"])
    rate_dense = float(primary["methods"]["dense_joint_trust_region"]["certificate_rate"])
    rate_sep = float(primary["methods"]["separate_individual_energy_ball_bounds"]["certificate_rate"])
    improvement_pp = float(100.0 * (rate_joint - rate_sep))

    all_incorrect_cert = 0
    all_containment_viol = 0
    max_parity_endpoint = 0.0
    max_parity_witness = 0.0
    parity_cert_mismatch = 0
    finite_ok = True
    kkt_all_pass = True
    max_kkt_stationarity = 0.0
    max_kkt_complementarity = 0.0
    for rec in seed_records:
        for m, md in rec["methods"].items():
            if m != "minimum_norm_completion_ranking":
                all_incorrect_cert += int(md["incorrect_certificate"])
                all_containment_viol += int(not md["contains_hidden"])
                for k in ("min", "max", "width"):
                    if not np.isfinite(md[k]):
                        finite_ok = False
                if m in (
                    "separate_individual_energy_ball_bounds",
                    "dense_joint_trust_region",
                    "lowrank_joint_trust_region",
                ):
                    kkt = md["kkt"]
                    if not bool(kkt["all_pass"]):
                        kkt_all_pass = False
                    if m == "separate_individual_energy_ball_bounds":
                        for sub in ("risk1", "risk2"):
                            for endpoint in ("min", "max"):
                                max_kkt_stationarity = max(max_kkt_stationarity, float(kkt[sub][endpoint]["stationarity_residual"]))
                                max_kkt_complementarity = max(max_kkt_complementarity, float(kkt[sub][endpoint]["complementarity"]))
                    else:
                        for endpoint in ("min", "max"):
                            max_kkt_stationarity = max(max_kkt_stationarity, float(kkt[endpoint]["stationarity_residual"]))
                            max_kkt_complementarity = max(max_kkt_complementarity, float(kkt[endpoint]["complementarity"]))
        max_parity_endpoint = max(max_parity_endpoint, rec["dense_lowrank_abs_diff_min"], rec["dense_lowrank_abs_diff_max"])
        max_parity_witness = max(
            max_parity_witness,
            rec["dense_lowrank_abs_diff_witness_min"],
            rec["dense_lowrank_abs_diff_witness_max"],
        )
        if not rec["dense_lowrank_cert_match"]:
            parity_cert_mismatch += 1
    all_incorrect_cert += int(small["summary"]["incorrect_certificates"])
    all_containment_viol += int(small["summary"]["containment_violations"])

    g1_pass = bool(rate_joint >= 0.20)
    g2_pass = bool(improvement_pp >= 10.0)
    g3_pass = bool(all_incorrect_cert == 0 and all_containment_viol == 0)
    parity_pass = bool(
        max_parity_endpoint <= core.PARITY_TOL
        and max_parity_witness <= core.PARITY_TOL
        and parity_cert_mismatch == 0
    )
    small_pass = bool(
        small["summary"]["containment_violations"] == 0
        and small["summary"]["incorrect_certificates"] == 0
        and small["summary"]["n_records"] == len(core.SMALL_SEEDS) * len(core.CONDITIONS) * 2
    )
    technical_pass = bool(
        finite_ok and parity_pass and small_pass and hidden_isolation["passed"]
        and kkt_all_pass and all_incorrect_cert == 0 and all_containment_viol == 0
    )
    if not technical_pass:
        decision = "IMPLEMENTATION OR VERIFICATION BLOCKED"
    elif g1_pass and g2_pass and g3_pass:
        decision = "TECHNICALLY VERIFIED AND PRACTICALLY INFORMATIVE"
    else:
        decision = "TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE"

    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    wall = float(time.perf_counter() - t0)
    cpu_user = float(ru1.ru_utime - ru0.ru_utime)
    cpu_sys = float(ru1.ru_stime - ru0.ru_stime)
    resources = {
        "gpu_hours": 0,
        "wall_seconds": wall,
        "screen_wall_seconds": float(screen_seconds),
        "measurement_system_setup_seconds": float(system_setup_seconds),
        "cpu_user_seconds": cpu_user,
        "cpu_system_seconds": cpu_sys,
        "cpu_total_seconds": cpu_user + cpu_sys,
        "cpu_core_hours_estimate": (cpu_user + cpu_sys) / 3600.0,
        "peak_rss_kb": int(ru1.ru_maxrss),
        "n_seeds": len(core.CMST_SEEDS),
        "n_seed_cells": len(seed_records),
        "n_small_records": int(small["summary"]["n_records"]),
        "resource_caps": {
            "gpu_hours": 0,
            "cpu_core_hours_max": 2,
            "additional_private_storage_bytes_max": 500_000_000,
            "new_dataset_checkpoint_downloads": 0,
        },
    }
    results = {
        "protocol_freeze_receipt": freeze_receipt,
        "frozen_parameters_sha256": params["sha256"],
        "frozen_constants": {
            "CMST_SEEDS": list(core.CMST_SEEDS), "SMALL_SEEDS": list(core.SMALL_SEEDS),
            "T_TARGET": core.T_TARGET, "R_LATENT": core.R_LATENT, "D_VIEW": core.D_VIEW,
            "N_GROUPS": core.N_GROUPS, "GROUP_SIZE": core.GROUP_SIZE, "N_TRAIN_OBS": core.N_TRAIN_OBS,
            "N_TEST_OBS": core.N_TEST_OBS, "RIDGE_LAMBDA": core.RIDGE_LAMBDA,
            "SCENARIO_SIGMAS": core.SCENARIO_SIGMAS, "BLOCK_SIZES": list(core.BLOCK_SIZES),
            "CONDITIONS": list(core.CONDITIONS), "TASK_ALPHA": core.TASK_ALPHA,
            "GROUP_WEIGHT": core.GROUP_WEIGHT, "OBS_WEIGHT": core.OBS_WEIGHT,
            "TOLERANCES": {
                "ALG_TOL": core.ALG_TOL, "PARITY_TOL": core.PARITY_TOL,
                "CONSTRAINT_TOL": core.CONSTRAINT_TOL, "KKT_TOL": core.KKT_TOL,
                "ENUM_TOL": core.ENUM_TOL, "CERT_EPS": core.CERT_EPS, "SIGN_EPS": core.SIGN_EPS,
            },
        },
        "cells": cells,
        "seed_records": seed_records,
        "small_exhaustive_cases": small,
        "hidden_isolation_check": hidden_isolation,
        "technical_screen_checks": {
            "finite_outputs": bool(finite_ok),
            "dense_lowrank_parity_max_abs_endpoint_diff": float(max_parity_endpoint),
            "dense_lowrank_parity_max_abs_witness_objective_diff": float(max_parity_witness),
            "dense_lowrank_parity_tolerance": core.PARITY_TOL,
            "dense_lowrank_parity_pass": bool(parity_pass),
            "dense_lowrank_certificate_mismatch_count": int(parity_cert_mismatch),
            "all_deterministic_incorrect_certificates": int(all_incorrect_cert),
            "all_containment_violations": int(all_containment_viol),
            "small_exhaustive_pass": bool(small_pass),
            "hidden_isolation_pass": bool(hidden_isolation["passed"]),
            "kkt_primal_witness_pass": bool(kkt_all_pass),
            "kkt_max_stationarity_residual": float(max_kkt_stationarity),
            "kkt_max_complementarity": float(max_kkt_complementarity),
            "kkt_tolerance": float(core.KKT_TOL),
            "technical_pass": bool(technical_pass),
        },
        "practical_gates": {
            "primary_cell": primary_key,
            "R_joint_lowrank": float(rate_joint),
            "R_joint_dense": float(rate_dense),
            "R_separate": float(rate_sep),
            "improvement_pp": float(improvement_pp),
            "G1_R_joint_ge_20pct": bool(g1_pass),
            "G2_improvement_ge_10pp": bool(g2_pass),
            "G3_zero_incorrect": bool(g3_pass),
            "provisional": False,
            "thresholds_frozen": {"G1": 0.20, "G2_pp": 10.0, "G3_incorrect": 0},
        },
        "screen_decision_after_replay_required": decision,
        "resources": resources,
        "private_artifact_paths": {
            "private_root": str(PRIVATE_ROOT),
            "freeze_receipt": str(FREEZE_RECEIPT),
            "results_json": str(RESULTS_JSON),
            "public_summary": str(PUBLIC_SUMMARY),
            "resource_receipt": str(RESOURCE_RECEIPT),
            "private_arrays_npz": str(OBSERVED_NPZ),
        },
        "operator_store_note": "Private NPZ stores H1_all/H2_all indexed by (seed_index, scenario_index) for independent replay numeric comparison (operators depend only on features).",
        "observed_measurements_persistence_note": (
            "Raw observed c vectors are persisted only for block sizes b in {2,4,8}; "
            "for b=1 exact block means would reveal full hidden labels, so only SHA-256 hashes are stored. "
            "No full hidden label tensors are persisted or committed."
        ),
        "storage_note": "No full hidden label tensors persisted; only reference-only scalar hidden contrasts appear in private seed records.",
    }
    # strip redundant reference-only scalar from public summary only; keep private results
    RESULTS_JSON.write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    # Public-safe aggregate summary (still private for reports; no seed-level hidden reference)
    public_summary = {
        "protocol_freeze_receipt": freeze_receipt,
        "frozen_parameters_sha256": params["sha256"],
        "cells": cells,
        "small_exhaustive_summary": small["summary"],
        "hidden_isolation_check": hidden_isolation,
        "operator_store_note": results["operator_store_note"],
        "observed_measurements_persistence_note": results["observed_measurements_persistence_note"],
        "technical_screen_checks": results["technical_screen_checks"],
        "practical_gates": results["practical_gates"],
        "screen_decision_after_replay_required": decision,
        "resources": resources,
    }
    PUBLIC_SUMMARY.write_text(json.dumps(public_summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    resource_receipt = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_freeze": freeze_receipt,
        "resources": resources,
        "artifact_sizes_bytes": {
            "results_json": RESULTS_JSON.stat().st_size,
            "public_summary": PUBLIC_SUMMARY.stat().st_size,
            "freeze_receipt": FREEZE_RECEIPT.stat().st_size,
            "private_arrays_npz": OBSERVED_NPZ.stat().st_size,
        },
        "artifact_sha256": {
            "results_json": _sha256_file(RESULTS_JSON),
            "public_summary": _sha256_file(PUBLIC_SUMMARY),
            "private_arrays_npz": _sha256_file(OBSERVED_NPZ),
        },
    }
    RESOURCE_RECEIPT.write_text(json.dumps(resource_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "decision": decision,
                "technical_checks": results["technical_screen_checks"],
                "practical_gates": results["practical_gates"],
                "small_summary": small["summary"],
                "resources": resources,
            },
            indent=2, sort_keys=True,
        ),
        flush=True,
    )
    return results


def disk_guard_exceeded(root: Path, cap_bytes: int = 500_000_000) -> bool:
    total = sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) if root.exists() else 0
    return total > cap_bytes


if __name__ == "__main__":
    ru = run_screen()
    if disk_guard_exceeded(PRIVATE_ROOT):
        raise RuntimeError("private storage cap exceeded")
