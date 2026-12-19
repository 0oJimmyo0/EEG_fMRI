"""P4-B0 bridge readiness gates and independent post-verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from collections import Counter
from pathlib import Path
import py_compile
import resource
import subprocess
import sys
import time
from typing import Any

import numpy as np

P4_DIR = Path(__file__).resolve().parent
if str(P4_DIR) not in sys.path:
    sys.path.insert(0, str(P4_DIR))

from p4b_common import (
    ALPHAS_NORMALIZED,
    BRIDGE_ARMS,
    BRIDGE_BUDGET,
    BRIDGE_DF_TARGET_REL_TOL,
    BRIDGE_EXPECTED_LABELS,
    BRIDGE_FAMILIES,
    BRIDGE_FIXED_RHO,
    BRIDGE_METRIC_TOL,
    BRIDGE_POSTVERIFY_SCHEMA,
    BRIDGE_PREDICTION_ABS_TOL,
    BRIDGE_PREDICTION_REL_TOL,
    BRIDGE_PRIVATE,
    BRIDGE_READINESS_SCHEMA,
    BRIDGE_RESULTS_SCHEMA,
    BRIDGE_SUPPORT,
    BRIDGE_SUPPORT_FRAMES,
    DATASET_REVISION,
    P0_ROLE_MANIFEST_SHA256,
    P4_DIR as P4_COMMON_DIR,
    dependency_versions,
    json_read,
    write_json,
    sha256_file,
    manifest_records_sha256,
    t1_modules,
    load_training_scans,
    ordered_folds,
    scans_by_id,
)
from p4b_bridge_sampling import (
    build_unit_table,
    canonical_allocation_key,
    verify_design,
)

CODE_FILES = [
    "p4b_common.py",
    "p4b_bridge_sampling.py",
    "p4b_bridge_fitting.py",
    "p4b_bridge_runner.py",
    "p4b_bridge_verify.py",
    "p4b_bridge_aggregate.py",
    "test_p4b_bridge.py",
]
CONFIG_FILES = [
    "P4B_CONFIG.json",
    "P4B_PROTOCOL_AMENDMENT_V1.md",
    "P4B_SOURCE_AUDIT.md",
    "P4B_STATISTICAL_AMENDMENT.md",
]
REUSED_FILES = [
    "pilot/transfer/p3/p3_config.py",
    "pilot/transfer/p3/p3_common.py",
    "pilot/transfer/p3/p3_sampling.py",
    "pilot/transfer/p3/p3_fitting.py",
    "pilot/transfer/t1/core.py",
    "pilot/transfer/t1/data.py",
    "pilot/protocol.py",
]
READINESS_PATH = P4_DIR / "P4B_BRIDGE_READINESS_RECEIPT.json"
EXECUTION_PATH = P4_DIR / "P4B_BRIDGE_EXECUTION_RECEIPT.json"
POSTVERIFY_PATH = P4_DIR / "P4B_BRIDGE_POSTVERIFY.json"


def _run_unittest() -> dict[str, Any]:
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(P4_DIR),
           "-p", "test_p4b_bridge.py", "-v"]
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    output = (proc.stdout + "\n" + proc.stderr).strip()
    passed = proc.returncode == 0 and "OK" in output
    count = None
    for line in output.splitlines():
        if line.startswith("Ran ") and " test" in line:
            count = int(line.split()[1])
    if not passed or not count:
        raise RuntimeError("P4-B bridge unit tests failed:\n" + output[-5000:])
    return {"passed": True, "test_count": count, "returncode": proc.returncode}


def _compile_all() -> dict[str, Any]:
    for name in CODE_FILES:
        py_compile.compile(str(P4_DIR / name), doraise=True)
    return {"passed": True, "files": CODE_FILES, "count": len(CODE_FILES)}


def _verify_config_json() -> dict[str, Any]:
    cfg = json_read(P4_DIR / "P4B_CONFIG.json")
    checks = {
        "schema": (cfg["schema"], "p4b-external-validation-v1"),
        "status": (cfg["status"], "B0_FROZEN_BEFORE_BRIDGE_AND_EXTERNAL_OUTCOME_ACCESS"),
        "base_commit": (cfg["base_commit"], "a0a75f5324d248969b4035fc61114f4e27d34047"),
        "bridge_budget": (cfg["bridge"]["budget"], 360),
        "bridge_n": (cfg["bridge"]["n_participants"], [3, 9]),
        "bridge_frames": (cfg["bridge"]["frames_per_participant"], {"3": 120, "9": 40}),
        "support": (cfg["bridge"]["centered_support_frames_inclusive"], [223, 342]),
        "offset": (cfg["bridge"]["centered_support_offset_in_historical_501"], 190),
        "expected_units": (cfg["bridge"]["expected_fit_units_before_dedup"], 192),
        "primary_arm": (cfg["bridge"]["arms"]["primary"], "A_selected_alpha"),
        "robustness_arm": (cfg["bridge"]["arms"]["robustness"], "C_fixed_complexity"),
        "fixed_rho": (cfg["bridge"]["arms"]["fixed_complexity_rho"], 0.01),
        "families": (cfg["bridge"]["feature_families"], list(BRIDGE_FAMILIES)),
        "cpu_cap": (cfg["authorization"]["total_cpu_core_hours_cap_including_bridge"], 24.0),
        "gpu_cap": (cfg["authorization"]["total_a6000_gpu_hours_cap"], 0.5),
        "transfer_cap": (cfg["authorization"]["transfer_cap_bytes_decimal"], 6500000000),
        "storage_cap": (cfg["authorization"]["peak_storage_cap_bytes_decimal"], 25000000000),
    }
    bad = {k: a for k, (a, b) in checks.items() if a != b}
    if bad:
        raise RuntimeError(f"P4B_CONFIG.json mismatch: {bad}")
    return {"passed": True, "checked_fields": len(checks)}


def _design_checks(scans, folds) -> dict[str, Any]:
    design = verify_design(folds, scans)
    table = build_unit_table(folds, scans)
    if design["labeled_config_count"] != BRIDGE_EXPECTED_LABELS:
        raise RuntimeError("bridge labels not 192")
    if design["unique_unit_count"] != 192:
        raise RuntimeError(f"bridge unique units {design['unique_unit_count']} != 192")
    return {"passed": True, **design}


def _complexity_ridge_parity() -> dict[str, Any]:
    from p3_fitting import prepare_svd, effective_df, solve_alpha_actual_for_df, svd_predict
    rng = np.random.default_rng(20261220)
    max_df_diff = 0.0
    max_target_rel = 0.0
    max_ridge = 0.0
    for n, d in ((360, 36), (240, 24)):
        x = rng.normal(size=(n, d))
        y = rng.normal(size=(n, 6))
        state = prepare_svd(x, y)
        for t in (10.0, 100.0, 10000.0):
            s2 = np.asarray(state["singular"]) ** 2
            independent = float(np.sum(s2 / (s2 + t)))
            max_df_diff = max(max_df_diff, abs(effective_df(state, t) - independent))
        target = BRIDGE_FIXED_RHO * n
        t = solve_alpha_actual_for_df(state, target)
        achieved = effective_df(state, t)
        max_target_rel = max(max_target_rel, abs(achieved - target) / target)
        if max_target_rel > 1e-8:
            raise AssertionError("complexity inversion tolerance failed")
        xeval = rng.normal(size=(20, d))
        ours = svd_predict(state, xeval, 10.0 * n)
        ref = t1_modules()[0].fit_single_ridge(x, y, xeval, 10.0)
        max_ridge = max(max_ridge, float(np.max(np.abs(ours - ref))))
    if max_df_diff > 1e-12 or max_ridge > 1e-10:
        raise AssertionError("bridge parity tolerance failed")
    return {"passed": True, "df_formula_max_abs_diff": float(max_df_diff),
            "target_rel_error_max": float(max_target_rel),
            "ridge_parity_max_abs_diff": float(max_ridge)}


def _representative_profile() -> dict[str, Any]:
    from test_p4b_bridge import synthetic_scans
    from p4b_bridge_fitting import fit_unit
    from p4b_bridge_sampling import build_allocation
    t1_core, _ = t1_modules()
    scans = synthetic_scans()
    by_id = scans_by_id(scans)
    folds = ordered_folds(scans)
    alloc = build_allocation(0, 0, 9, folds, scans)
    fit_ids, held_ids = folds[0]
    mean, var = t1_core.training_scale([by_id[s].target for s in fit_ids], BRIDGE_SUPPORT)
    start_wall = time.monotonic()
    start_cpu = time.process_time()
    fitted = fit_unit(by_id, alloc, "band_power", held_ids, mean, var, t1_core)
    wall = time.monotonic() - start_wall
    cpu = time.process_time() - start_cpu
    if fitted["fit_frames"] != 360:
        raise AssertionError("profile frame count mismatch")
    for f in fitted["inner_folds"]:
        if f["fit_frames"] != 240 or f["val_frames"] != 120:
            raise AssertionError("profile inner budget mismatch")
    for arm in BRIDGE_ARMS:
        if not np.isfinite(fitted["arms"][arm]["participant_macro"]["normalized_mse"]):
            raise AssertionError("profile non-finite metric")
    return {"passed": True, "config": "synthetic-B360-N9-bibd-fullsup-band_power",
            "wall_seconds": float(wall), "cpu_seconds": float(cpu),
            "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "fit_frames": 360, "inner_fit_frames": 240, "inner_val_frames": 120}


def run_verify() -> dict[str, Any]:
    tests = _run_unittest()
    compile_res = _compile_all()
    cfg_check = _verify_config_json()
    scans, manifest = load_training_scans()
    if len(scans) != 15 or len({s.participant for s in scans}) != 12:
        raise RuntimeError("unexpected training cohort")
    folds = ordered_folds(scans)
    design = _design_checks(scans, folds)
    parity = _complexity_ridge_parity()
    profile = _representative_profile()
    base_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(P4_DIR.parents[2]), text=True
    ).strip()
    branch = subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(P4_DIR.parents[2]), text=True
    ).strip()
    receipt = {
        "schema": BRIDGE_READINESS_SCHEMA,
        "created_utc_epoch": time.time(),
        "base_commit": base_commit,
        "branch": branch,
        "worktree": str(P4_DIR.parents[2].relative_to(P4_DIR.parents[4])),
        "dataset_revision": DATASET_REVISION,
        "p0_role_manifest_sha256": P0_ROLE_MANIFEST_SHA256,
        "dependencies": dependency_versions(),
        "data_manifests": {
            "access_flags": {"train_only": True, "development_read": False, "locked_test_read": False},
            "dataset_revision": DATASET_REVISION,
            "feature_records_sha256": manifest_records_sha256(manifest),
            "training_participant_count": 12,
            "training_scan_count": 15,
            "labeled_config_count": 192,
            "unique_unit_count": 192,
            "bridge_support_frames_inclusive": [int(BRIDGE_SUPPORT[0]), int(BRIDGE_SUPPORT[-1])],
            "bridge_support_frame_count": int(BRIDGE_SUPPORT_FRAMES),
        },
        "checks": {
            "unit_regression_tests": tests,
            "compile_all": compile_res,
            "config_json_consistency": cfg_check,
            "allocations_design": design,
            "complexity_ridge_parity": parity,
            "representative_profile": profile,
            "all_passed": True,
        },
        "code_sha256": {name: sha256_file(P4_DIR / name) for name in CODE_FILES},
        "config_sha256": {name: sha256_file(P4_DIR / name) for name in CONFIG_FILES},
        "reused_sha256": {rel: sha256_file(P4_DIR.parents[2] / rel) for rel in REUSED_FILES},
        "implementation_fidelity": "verified",
        "scientific_outcomes_examined_for_gate": False,
        "readiness_verdict": "PASS",
    }
    write_json(READINESS_PATH, receipt, mode=0o644)
    return receipt


# ------------------------- independent post-verification -------------------


def _ind_prepare_svd(x_train: np.ndarray, y_train: np.ndarray) -> dict[str, Any]:
    x = np.asarray(x_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    xs = (x - mean) / scale
    ym = y.mean(axis=0)
    u, s, vt = np.linalg.svd(xs, full_matrices=False)
    proj = u.T @ (y - ym)
    return {"mean": mean, "scale": scale, "s": s, "vt": vt, "proj": proj,
            "ym": ym, "n": int(len(x)),
            "rank": int(np.sum(s > max(1e-12, 1e-12 * float(s[0]))))}


def _ind_predict(state: dict[str, Any], x: np.ndarray, alpha_actual: float) -> np.ndarray:
    xv = (np.asarray(x, dtype=np.float64) - state["mean"]) / state["scale"]
    s = state["s"]
    factors = s / (s * s + float(alpha_actual))
    coef = state["vt"].T @ (factors[:, None] * state["proj"])
    return xv @ coef + state["ym"]


def _ind_df(s: np.ndarray, t: float) -> float:
    s2 = np.asarray(s, dtype=np.float64) ** 2
    return float(np.sum(s2 / (s2 + float(t))))


def _ind_solve(s: np.ndarray, target_df: float) -> float:
    s = np.asarray(s, dtype=np.float64)
    s2 = s * s
    if not (0.0 < target_df < float(np.sum(s > max(1e-12, 1e-12 * float(s[0])))) * (1 - 1e-9)):
        raise ValueError("infeasible complexity target")
    lo, hi = 0.0, 1.0
    while float(np.sum(s2 / (s2 + hi))) > target_df:
        hi *= 4.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if float(np.sum(s2 / (s2 + mid))) > target_df:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _ind_inner_partitions(people) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    ordered = sorted(str(p) for p in people)
    payload = "|".join(["p3-inner3", "20261219"] + ordered).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    order = [str(x) for x in np.random.default_rng(seed).permutation(ordered).tolist()]
    size = len(order) // 3
    out = []
    for k in range(3):
        val = tuple(sorted(order[k * size:(k + 1) * size]))
        fit = tuple(sorted(p for p in order if p not in set(val)))
        out.append((fit, val))
    return out


def _ind_metrics(pred: np.ndarray, target: np.ndarray, mean: np.ndarray,
                 var: np.ndarray) -> dict[str, float]:
    residual = target - pred
    mse_roi = np.mean(residual * residual, axis=0)
    y = target
    y_mean = y.mean(axis=0)
    denom_eval = np.sum((y - y_mean) ** 2, axis=0)
    central_p = pred - pred.mean(axis=0)
    central_y = y - y_mean
    denom_corr = np.sqrt(np.sum(central_p ** 2, axis=0) * denom_eval)
    corr = np.divide(np.sum(central_p * central_y, axis=0), denom_corr,
                     out=np.zeros_like(denom_corr), where=denom_corr > 1e-12)
    return {
        "mse": float(mse_roi.mean()),
        "normalized_mse": float(np.mean(mse_roi / var)),
        "pearson_r": float(corr.mean()),
        "prediction_variance": float(np.var(pred, axis=0).mean()),
        "bias": float(np.mean(pred - y)),
        "r2_evaluation_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_eval)),
    }


def _ind_scaled_nmse(pred: np.ndarray, target: np.ndarray, mean_in: np.ndarray,
                     var_in: np.ndarray) -> float:
    residual = target - pred
    mse_roi = np.mean(residual * residual, axis=0)
    return float(np.mean(mse_roi / var_in))


_POST: dict[str, Any] = {}


def _post_worker(unit_id: str) -> dict[str, Any]:
    unit = _POST["units"][unit_id]
    scans = _POST["scans"]
    folds = _POST["folds"]
    result_path = BRIDGE_PRIVATE / "results_private" / f"{unit_id}.json"
    archive_path = BRIDGE_PRIVATE / "predictions" / f"{unit_id}.npz"
    out: dict[str, Any] = {
        "unit_id": unit_id, "family": unit["family"], "ok": False,
        "alpha_match": True, "max_abs_pred_diff": 0.0,
        "max_rel_pred_diff": 0.0, "max_metric_diff": 0.0,
        "max_curve_diff": 0.0, "max_df_diff": 0.0,
        "max_alpha_norm_rel_diff": 0.0, "max_df_target_rel_error": 0.0,
    }
    if not result_path.is_file() or not archive_path.is_file():
        out["error"] = "missing private result/archive"
        return out
    result = json_read(result_path)
    if result.get("schema") != "p4b-bridge-private-unit-result-v1":
        out["error"] = "unexpected private result schema"
        return out
    if sha256_file(archive_path) != result.get("predictions_sha256"):
        out["error"] = "archive hash mismatch"
        return out
    allocation = result["allocation"]
    if canonical_allocation_key(allocation, unit["family"]) != unit["allocation_key"]:
        out["error"] = "stored allocation key differs from design"
        return out
    if allocation["entries"] != unit["allocation"]["entries"]:
        out["error"] = "stored allocation entries differ from design"
        return out
    if {s["label_id"] for s in result["labels"]} != {s["label_id"] for s in unit["label_specs"]}:
        out["error"] = "label set mismatch"
        return out
    fi = int(result["fold"])
    if (result["family"], int(result["fold"]), int(result["budget"]), int(result["n_participants"])) != (
            unit["family"], int(unit["fold"]), int(unit["budget"]), int(unit["n_participants"])):
        out["error"] = "metadata mismatch"
        return out
    fit_ids, held_ids = folds[fi]
    held_ids = tuple(held_ids)
    expected_mean, expected_var = _POST["common"][fi]
    if np.max(np.abs(np.asarray(result["common_mean"]) - expected_mean)) > 1e-10:
        out["error"] = "common mean mismatch"
        return out
    if np.max(np.abs(np.asarray(result["common_variance"]) - expected_var)) > 1e-10:
        out["error"] = "common variance mismatch"
        return out
    segments = {}
    for entry in allocation["entries"]:
        scan = scans[entry["scan_id"]]
        idx = BRIDGE_SUPPORT[int(entry["segment_start"]):int(entry["segment_end"])]
        if int(entry["absolute_start_index"]) != int(idx[0]) or int(entry["absolute_end_index_exclusive"]) != int(idx[-1]) + 1:
            out["error"] = "absolute support index mismatch"
            return out
        segments[entry["participant"]] = {
            "scan_id": scan.scan_id,
            "x": np.asarray(scan.features[unit["family"]][idx], dtype=np.float64),
            "y": np.asarray(scan.target[idx], dtype=np.float64),
            "length": int(entry["length"]),
        }
    entries = allocation["entries"]
    x_fit = np.concatenate([segments[e["participant"]]["x"] for e in entries], axis=0)
    y_fit = np.concatenate([segments[e["participant"]]["y"] for e in entries], axis=0)
    if len(x_fit) != 360:
        out["error"] = "reconstructed fit frames != 360"
        return out
    outer = _ind_prepare_svd(x_fit, y_fit)
    with np.load(archive_path, allow_pickle=False) as z:
        archived_scans = [str(x) for x in z["scan_ids"].tolist()]
        if set(archived_scans) != set(held_ids):
            out["error"] = "archive scan coverage mismatch"
            return out
        archive = {}
        for arm in BRIDGE_ARMS:
            for sid in held_ids:
                key = f"{arm}|{sid}"
                if key not in z.files:
                    out["error"] = f"archive missing {key}"
                    return out
                archive[(arm, sid)] = np.asarray(z[key], dtype=np.float64)
    if set(result["arms"]) != set(BRIDGE_ARMS):
        out["error"] = "result arm set mismatch"
        return out
    for arm in BRIDGE_ARMS:
        row = result["arms"][arm]
        alpha_norm = float(row["alpha_normalized"])
        t = float(row["alpha_actual"])
        if abs(t - alpha_norm * 360) > 1e-9 * max(1.0, abs(t)):
            out["error"] = f"alpha convention mismatch {arm}"
            return out
        ind_df = _ind_df(outer["s"], t)
        out["max_df_diff"] = max(out["max_df_diff"], abs(ind_df - float(row["effective_df"])))
        if arm == "C_fixed_complexity":
            target = float(row["target_df"])
            rel = abs(ind_df - target) / target
            out["max_df_target_rel_error"] = max(out["max_df_target_rel_error"], rel)
            if rel > 1e-6:
                out["error"] = "complexity target not achieved"
                return out
        for sid in held_ids:
            scan = scans[sid]
            pred = np.asarray(_ind_predict(
                outer, np.asarray(scan.features[unit["family"]][BRIDGE_SUPPORT], dtype=np.float64), t
            ), dtype=np.float64)
            stored = archive[(arm, sid)]
            diff = float(np.max(np.abs(pred - stored)))
            rel = diff / max(1.0, float(np.max(np.abs(stored))))
            out["max_abs_pred_diff"] = max(out["max_abs_pred_diff"], diff)
            out["max_rel_pred_diff"] = max(out["max_rel_pred_diff"], rel)
            target = np.asarray(scan.target[BRIDGE_SUPPORT], dtype=np.float64)
            metric = _ind_metrics(pred, target, expected_mean, expected_var)
            stored_common = row["per_scan"][sid]["common"]
            for key in ("mse", "normalized_mse", "pearson_r", "prediction_variance", "bias", "r2_evaluation_mean"):
                out["max_metric_diff"] = max(out["max_metric_diff"],
                                             abs(float(metric[key]) - float(stored_common[key])))
    # Independent inner selection replay for arm A.
    alpha_grid = [float(a) for a in ALPHAS_NORMALIZED]
    partitions = _ind_inner_partitions(sorted(e["participant"] for e in entries))
    per_alpha = {a: [] for a in alpha_grid}
    for fit_people, val_people in partitions:
        xf = np.concatenate([segments[p]["x"] for p in fit_people], axis=0)
        yf = np.concatenate([segments[p]["y"] for p in fit_people], axis=0)
        vf = sum(len(segments[p]["x"]) for p in val_people)
        if len(xf) != 240 or vf != 120:
            out["error"] = "inner frame budget mismatch"
            return out
        state = _ind_prepare_svd(xf, yf)
        mean_in = yf.mean(axis=0)
        var_in = yf.var(axis=0)
        for a in alpha_grid:
            t = a * state["n"]
            vals = [_ind_scaled_nmse(_ind_predict(state, segments[p]["x"], t),
                                     segments[p]["y"], mean_in, var_in)
                    for p in val_people]
            per_alpha[a].append(float(np.mean(vals)))
    ind_curve = {a: float(np.mean(per_alpha[a])) for a in alpha_grid}
    stored_curve = {float(k): float(v) for k, v in result["arms"]["A_selected_alpha"]["selection"]["alpha_curve_by_string"].items()}
    out["max_curve_diff"] = max(abs(ind_curve[a] - stored_curve[a]) for a in alpha_grid)
    ind_alpha = min(alpha_grid, key=lambda a: (ind_curve[a], a))
    stored_alpha = float(result["arms"]["A_selected_alpha"]["selection"]["selected_alpha_normalized"])
    if abs(ind_alpha - stored_alpha) > 1e-12:
        out["alpha_match"] = False
    cf = result["arms"]["C_fixed_complexity"]
    t_ind = _ind_solve(outer["s"], BRIDGE_FIXED_RHO * 360)
    alpha_ind = t_ind / 360
    rel = abs(alpha_ind - float(cf["alpha_normalized"])) / max(1e-300, abs(alpha_ind))
    out["max_alpha_norm_rel_diff"] = rel
    if rel > 1e-8:
        out["error"] = "fixed complexity alpha mapping mismatch"
        return out
    out["ok"] = bool(
        out["max_abs_pred_diff"] <= BRIDGE_PREDICTION_ABS_TOL
        and out["max_rel_pred_diff"] <= BRIDGE_PREDICTION_REL_TOL
        and out["max_metric_diff"] <= BRIDGE_METRIC_TOL
        and out["max_curve_diff"] <= 1e-6
        and out["alpha_match"]
        and out["max_alpha_norm_rel_diff"] <= 1e-8
    )
    if not out["ok"] and "error" not in out:
        out["error"] = "verification tolerance exceeded"
    return out


def run_postverify(workers: int = 8) -> dict[str, Any]:
    t1_core, _ = t1_modules()
    scans_list, _ = load_training_scans()
    scans = scans_by_id(scans_list)
    folds = ordered_folds(scans_list)
    table = build_unit_table(folds, scans_list)
    units = table["units"]
    if len(units) != 192 or table["labeled_config_count"] != 192:
        raise RuntimeError("postverify design count unexpected")
    common = {}
    for fi, (fit_ids, _) in enumerate(folds):
        common[fi] = tuple(t1_core.training_scale(
            [scans[sid].target for sid in fit_ids], BRIDGE_SUPPORT
        ))
    _POST.clear()
    _POST.update({"units": units, "scans": scans, "folds": folds, "common": common})
    unit_ids = list(units.keys())
    start = time.monotonic()
    rows = []
    if workers <= 1:
        for uid in unit_ids:
            rows.append(_post_worker(uid))
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(processes=min(workers, len(unit_ids))) as pool:
            for i, row in enumerate(pool.imap_unordered(_post_worker, unit_ids, chunksize=1), 1):
                rows.append(row)
                if i % 25 == 0 or i == len(unit_ids):
                    print(f"bridge postverify {i}/{len(unit_ids)} wall={time.monotonic()-start:.1f}s", flush=True)
    wall = time.monotonic() - start
    failures = [r for r in rows if not r.get("ok")]
    execution_check = None
    if EXECUTION_PATH.is_file():
        ex = json_read(EXECUTION_PATH)
        execution_check = {
            "schema": ex.get("schema"),
            "readiness_receipt_sha256": ex.get("readiness_receipt_sha256"),
            "matches_current_readiness": ex.get("readiness_receipt_sha256") == sha256_file(READINESS_PATH),
            "unique_unit_count": ex.get("unique_unit_count"),
            "prediction_archive_count": ex.get("prediction_archive_count"),
        }
    report = {
        "schema": BRIDGE_POSTVERIFY_SCHEMA,
        "created_utc_epoch": time.time(),
        "unique_unit_count": len(rows),
        "labeled_config_count": table["labeled_config_count"],
        "pass_count": len(rows) - len(failures),
        "failure_count": len(failures),
        "failures": [{"unit_id": r["unit_id"], "family": r["family"],
                      "error": r.get("error", "mismatch")} for r in failures],
        "alpha_match_count": sum(1 for r in rows if r.get("alpha_match")),
        "max_abs_prediction_diff": max((r["max_abs_pred_diff"] for r in rows), default=1.0),
        "max_rel_prediction_diff": max((r["max_rel_pred_diff"] for r in rows), default=1.0),
        "max_metric_abs_diff": max((r["max_metric_diff"] for r in rows), default=1.0),
        "max_curve_abs_diff": max((r["max_curve_diff"] for r in rows), default=1.0),
        "max_df_abs_diff": max((r["max_df_diff"] for r in rows), default=1.0),
        "max_df_target_rel_error": max((r["max_df_target_rel_error"] for r in rows), default=1.0),
        "max_alpha_norm_rel_diff": max((r["max_alpha_norm_rel_diff"] for r in rows), default=1.0),
        "execution_receipt_check": execution_check,
        "wall_seconds": float(wall),
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "verdict": "PASS" if not failures else "FAIL",
    }
    write_json(POSTVERIFY_PATH, report, mode=0o644)
    write_json(BRIDGE_PRIVATE / "postverify_private.json",
               {"schema": "p4b-bridge-postverify-private-v1", "unit_rows": rows}, mode=0o600)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postverify", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.postverify:
        post = run_postverify(workers=args.workers)
        print(json.dumps({k: v for k, v in post.items() if k != "failures"}, indent=2))
        if post["failures"]:
            print(json.dumps(post["failures"][:10], indent=2))
    else:
        receipt = run_verify()
        print(json.dumps({k: receipt["checks"][k] for k in (
            "unit_regression_tests", "compile_all", "config_json_consistency",
            "complexity_ridge_parity", "representative_profile")}, indent=2)[:3000])
        print("P4-B bridge readiness receipt written")
