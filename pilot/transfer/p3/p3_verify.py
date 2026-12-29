"""P3 pre-execution gates/readiness receipt and independent post-verification."""
from __future__ import annotations

import hashlib
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from collections import Counter, defaultdict
from pathlib import Path
import py_compile
import resource
import subprocess
import sys
import time
from typing import Any

import numpy as np

P3_DIR = Path(__file__).resolve().parent
if str(P3_DIR) not in sys.path:
    sys.path.insert(0, str(P3_DIR))

from p3_common import (
    DATASET_REVISION,
    P0_ROLE_MANIFEST_SHA256,
    P1_DIR,
    P2_DIR,
    P3_DIR as P3_COMMON_DIR,
    PRIVATE,
    ROOT,
    WORKTREE,
    dependency_versions,
    json_read,
    load_training_scans,
    manifest_records_sha256,
    ordered_folds,
    scans_by_id,
    sha256_file,
    t1_modules,
    write_json,
)
from p3_config import (
    ALLOCATIONS,
    ALPHAS_NORMALIZED,
    ARM_A,
    ARM_B,
    ARM_C,
    ARM_CF,
    ARMS,
    BUDGETS,
    COMPLEXITY_FRACTIONS,
    FAMILIES,
    FAMILY_DIMS,
    FIXED_ALPHA_NORMALIZED,
    FIXED_COMPLEXITY_FRACTION,
    FRAMES_BY_BUDGET_N,
    N_PARTICIPANTS,
    P3_DRAWS,
    P3_READINESS_SCHEMA,
    PLACEMENTS,
    SEED,
    SUPPORT,
)
from p3_fitting import (
    complexity_mapping,
    effective_df,
    fit_unit,
    inner_fold_partitions,
    prepare_segments,
    prepare_svd,
    solve_alpha_actual_for_df,
    svd_predict,
)
from p3_sampling import (
    build_allocation,
    build_unit_table,
    canonical_allocation_key,
    verify_p3_design,
)

CODE_FILES = [
    "p3_config.py",
    "p3_common.py",
    "p3_sampling.py",
    "p3_fitting.py",
    "p3_runner.py",
    "p3_audit.py",
    "p3_aggregate.py",
    "p3_verify.py",
    "test_p3.py",
]
CONFIG_FILES = [
    "P3_CONFIG.json",
    "P3_FROZEN_PROTOCOL.md",
    "P3_SOURCE_MAP.md",
]
AUDIT_FILES = ["P3_AUDIT.json"]
REUSED_FILES = [
    "pilot/transfer/t1/core.py",
    "pilot/transfer/t1/data.py",
    "pilot/transfer/p1/P1_RESULTS.json",
    "pilot/transfer/p2/p2_common.py",
    "pilot/transfer/p2/p2_config.py",
    "pilot/transfer/p2/p2_sampling.py",
    "pilot/transfer/p2/P2_RESULTS.json",
]


def _run_unittest() -> dict[str, Any]:
    command = [
        sys.executable, "-m", "unittest", "discover", "-s", str(P3_DIR),
        "-p", "test_p3.py", "-v",
    ]
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(command, capture_output=True, text=True, env=env)
    output = (proc.stdout + "\n" + proc.stderr).strip()
    passed = proc.returncode == 0 and "OK" in output
    count = None
    for line in output.splitlines():
        if line.startswith("Ran ") and " test" in line:
            try:
                count = int(line.split()[1])
            except Exception:
                pass
    if not passed or not count:
        raise RuntimeError("P3 unit tests failed:\n" + output[-5000:])
    return {"passed": True, "test_count": count, "returncode": proc.returncode}


def _compile_all() -> dict[str, Any]:
    checked = []
    for name in CODE_FILES:
        py_compile.compile(str(P3_DIR / name), doraise=True)
        checked.append(name)
    return {"passed": True, "files": checked, "count": len(checked)}


def _verify_config_json() -> dict[str, Any]:
    data = json_read(P3_DIR / "P3_CONFIG.json")
    checks = {
        "seed": (data["seed"], SEED),
        "p2_seed": (data["p2_seed"], 20261218),
        "support_frame_count": (data["support_frame_count"], 501),
        "budgets": (data["budgets"], list(BUDGETS)),
        "n_participants": (data["n_participants"], list(N_PARTICIPANTS)),
        "placements": (data["placements"], list(PLACEMENTS)),
        "allocation_policies": (data["allocation_policies"], list(ALLOCATIONS)),
        "draws": (data["draws"], P3_DRAWS),
        "alpha_grid": (data["alpha_grid_normalized"], list(ALPHAS_NORMALIZED)),
        "fixed_alpha": (data["fixed_alpha_normalized"], FIXED_ALPHA_NORMALIZED),
        "complexity_fractions": (data["complexity_fractions"], list(COMPLEXITY_FRACTIONS)),
        "fixed_complexity_fraction": (data["fixed_complexity_fraction"], FIXED_COMPLEXITY_FRACTION),
        "families": (data["families"], list(FAMILIES)),
        "family_dimensions": (data["family_dimensions"], {k: int(v) for k, v in FAMILY_DIMS.items()}),
        "arms": (data["arms"], list(ARMS)),
        "labeled_config_count": (data["matrix"]["labeled_config_count"], 1536),
        "unique_unit_count": (data["matrix"]["unique_unit_count"], 960),
        "frames_per_participant": (
            data["frames_per_participant"],
            {str(b): {str(n): v for n, v in row.items()} for b, row in FRAMES_BY_BUDGET_N.items()},
        ),
    }
    mismatches = {k: {"config_json": a, "module": b} for k, (a, b) in checks.items() if a != b}
    if mismatches:
        raise RuntimeError(f"P3_CONFIG.json disagrees with p3_config.py: {mismatches}")
    return {"passed": True, "checked_fields": len(checks)}


def _design_checks(scans, folds) -> dict[str, Any]:
    design = verify_p3_design(folds, scans)
    table = build_unit_table(folds, scans)
    multiplicity = Counter(len(unit["labels"]) for unit in table["units"].values())
    cfg = json_read(P3_DIR / "P3_CONFIG.json")
    if design["labeled_config_count"] != cfg["matrix"]["labeled_config_count"]:
        raise RuntimeError("labeled config count differs from frozen config")
    if design["unique_unit_count"] != cfg["matrix"]["unique_unit_count"]:
        raise RuntimeError("unique unit count differs from frozen config")
    if dict(multiplicity) != {int(k): int(v) for k, v in cfg["matrix"]["expected_label_multiplicities"].items()}:
        raise RuntimeError(f"label multiplicity differs from frozen config: {dict(multiplicity)}")
    by_group = Counter()
    for unit in table["units"].values():
        by_group[
            f"B{int(unit['budget'])}_N{int(unit['n_participants'])}_{unit['family']}"
        ] += 1
    expected_groups = cfg["matrix"]["unique_units_by_budget_n_family"]
    if dict(by_group) != {k: int(v) for k, v in expected_groups.items()}:
        raise RuntimeError("unique unit group counts differ from frozen config")
    return {
        "passed": True,
        "labeled_config_count": design["labeled_config_count"],
        "unique_unit_count": design["unique_unit_count"],
        "label_multiplicity_histogram": {str(k): int(v) for k, v in sorted(multiplicity.items())},
        "n9_allocation_policy_shared_labels": design["n9_allocation_policy_shared_labels"],
        "anchor_fullsup_identical_at_L480_participant_draw_checks": design["anchor_fullsup_identical_at_L480"],
        "temporal_nesting_checks": design["temporal_nesting_checks"],
        "common_quantile_participant_draw_checks": design["common_quantile_participant_draw_checks"],
        "matched_inner_budget_checks": design["matched_inner_budget_checks"],
        "bibd": design["bibd"],
        "random_triples": design["random_triples"],
    }


def _independent_df(singular: np.ndarray, alpha_actual: float) -> float:
    s2 = np.asarray(singular, dtype=np.float64) ** 2
    return float(np.sum(s2 / (s2 + float(alpha_actual))))


def _independent_solve(singular: np.ndarray, target_df: float,
                       rank_tol: float = 1e-12) -> float:
    s = np.asarray(singular, dtype=np.float64)
    s2 = s * s
    rank = int(np.sum(s > max(rank_tol, rank_tol * float(s[0]))))
    if not (0.0 < target_df < rank * (1.0 - 1e-9)):
        raise ValueError("infeasible independent complexity target")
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


def _complexity_parity() -> dict[str, Any]:
    rng = np.random.default_rng(20261219)
    max_df_formula_diff = 0.0
    max_target_rel_error = 0.0
    max_mapping_alpha_rel_diff = 0.0
    max_ridge_parity = 0.0
    target_df_identical_checks = 0
    for n, d1, d2 in ((300, 24, 80), (240, 16, 40)):
        x1 = rng.normal(size=(n, d1))
        x2 = rng.normal(size=(n, d2))
        beta1 = rng.normal(size=(d1, 6))
        beta2 = rng.normal(size=(d2, 6))
        y = rng.normal(size=(n, 6))
        y1 = x1 @ beta1 + 0.1 * y
        y2 = x2 @ beta2 + 0.1 * y
        st1 = prepare_svd(x1, y1)
        st2 = prepare_svd(x2, y2)
        for t in (10.0, 1000.0, 100000.0):
            max_df_formula_diff = max(
                max_df_formula_diff,
                abs(effective_df(st1, t) - _independent_df(st1["singular"], t)),
            )
        for rho in COMPLEXITY_FRACTIONS:
            m1 = complexity_mapping(st1, rho)
            m2 = complexity_mapping(st2, rho)
            if abs(m1["target_df"] - m2["target_df"]) > 1e-12:
                raise AssertionError("complexity target differs across feature spectra")
            target_df_identical_checks += 1
            max_target_rel_error = max(
                max_target_rel_error, m1["target_rel_error"], m2["target_rel_error"]
            )
            t_ind = _independent_solve(st1["singular"], m1["target_df"])
            alpha_ind = t_ind / n
            max_mapping_alpha_rel_diff = max(
                max_mapping_alpha_rel_diff,
                abs(alpha_ind - m1["alpha_normalized"]) / max(1e-300, alpha_ind),
            )
            if abs(_independent_df(st1["singular"], t_ind) - m1["target_df"]) > max(1e-9, 1e-7 * m1["target_df"]):
                raise AssertionError("independent complexity inversion missed target")
        # Ridge prediction parity vs verified T1 core at normalized alpha.
        t1_core, _ = t1_modules()
        x_eval = rng.normal(size=(40, d1))
        for alpha_norm in (1.0, 10.0):
            ours = svd_predict(st1, x_eval, alpha_norm * n)
            ref = t1_core.fit_single_ridge(x1, y1, x_eval, alpha_norm)
            max_ridge_parity = max(max_ridge_parity, float(np.max(np.abs(ours - ref))))
    if max_df_formula_diff > 1e-12:
        raise AssertionError("effective-DF formula parity failed")
    if max_target_rel_error > 1e-7:
        raise AssertionError("complexity mapping target tolerance failed")
    if max_mapping_alpha_rel_diff > 1e-8:
        raise AssertionError("independent complexity mapping parity failed")
    if max_ridge_parity > 1e-10:
        raise AssertionError("Ridge parity failed")
    # Boundary identity: df monotone decreasing with penalty.
    st = prepare_svd(rng.normal(size=(200, 12)), rng.normal(size=(200, 4)))
    df_low = effective_df(st, 1.0)
    df_high = effective_df(st, 1000.0)
    if not df_low > df_high:
        raise AssertionError("effective df is not monotone decreasing")
    return {
        "passed": True,
        "df_formula_max_abs_diff": float(max_df_formula_diff),
        "complexity_target_rel_error_max": float(max_target_rel_error),
        "independent_mapping_alpha_rel_diff_max": float(max_mapping_alpha_rel_diff),
        "ridge_parity_max_abs_diff": float(max_ridge_parity),
        "identical_target_checks": int(target_df_identical_checks),
    }


def _complexity_feasibility(scans, folds) -> dict[str, Any]:
    """Check real spectral rank feasibility at representative outer fits."""
    by_id = scans_by_id(scans)
    rows = {}
    for budget in BUDGETS:
        for n in N_PARTICIPANTS:
            for family in FAMILIES:
                alloc = build_allocation(
                    0, 0, budget, n, "anchor", "random", folds, scans
                )
                segments = prepare_segments(by_id, alloc, family)
                x = np.concatenate([segments[e["participant"]]["x"] for e in alloc["entries"]], axis=0)
                y = np.concatenate([segments[e["participant"]]["y"] for e in alloc["entries"]], axis=0)
                state = prepare_svd(x, y)
                max_target = float(max(COMPLEXITY_FRACTIONS)) * state["n_train"]
                if not max_target < state["rank"] * (1.0 - 1e-9):
                    raise AssertionError("complexity grid infeasible for real partition")
                rows[f"B{budget}_N{n}_{family}"] = {
                    "n_fit": int(state["n_train"]),
                    "rank": int(state["rank"]),
                    "max_target_df": float(max_target),
                    "feasible": True,
                }
    return {"passed": True, "representative_outer_partitions": rows}


def _synthetic_scans():
    from test_p3 import synthetic_scans
    return synthetic_scans()


def _representative_profile() -> dict[str, Any]:
    t1_core, _ = t1_modules()
    scans = _synthetic_scans()
    by_id = scans_by_id(scans)
    folds = ordered_folds(scans)
    alloc = build_allocation(0, 0, 1440, 9, "anchor", "random", folds, scans)
    fit_ids, held_ids = folds[0]
    mean, var = t1_core.training_scale(
        [by_id[sid].target for sid in fit_ids], SUPPORT
    )
    start_cpu = time.process_time()
    start_wall = time.monotonic()
    fitted = fit_unit(
        by_id, alloc, "band_power", held_ids, mean, var, t1_core
    )
    wall = time.monotonic() - start_wall
    cpu = time.process_time() - start_cpu
    if fitted["fit_frames"] != 1440:
        raise AssertionError("profile outer frame count unexpected")
    for row in fitted["inner_folds"]:
        if row["fit_frames"] != 960 or row["val_frames"] != 480:
            raise AssertionError("profile inner frame sizes unexpected")
    for arm in ARMS:
        armrow = fitted["arms"][arm]
        if not np.isfinite(armrow["participant_macro"]["normalized_mse"]):
            raise AssertionError("profile non-finite metric")
        if arm in (ARM_C, ARM_CF):
            target = float(armrow["target_df"])
            achieved = float(armrow["effective_df"])
            if abs(achieved - target) > max(1e-9, 1e-7 * target):
                raise AssertionError("profile complexity target not achieved")
    return {
        "passed": True,
        "config": "synthetic-unit-B1440-N9-anchor-random-band_power",
        "wall_seconds": float(wall),
        "cpu_seconds": float(cpu),
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "fit_frames": int(fitted["fit_frames"]),
        "inner_fit_frames": int(fitted["inner_folds"][0]["fit_frames"]),
        "inner_val_frames": int(fitted["inner_folds"][0]["val_frames"]),
        "four_arms_present": True,
    }


def run_verify() -> dict[str, Any]:
    tests = _run_unittest()
    compile_result = _compile_all()
    config_check = _verify_config_json()
    scans, manifest = load_training_scans()
    if len(scans) != 15 or manifest_records_sha256(manifest) == "":
        raise RuntimeError("training manifest summary failed")
    folds = ordered_folds(scans)
    design = _design_checks(scans, folds)
    parity = _complexity_parity()
    feasibility = _complexity_feasibility(scans, folds)
    profile = _representative_profile()
    audit = json_read(P3_DIR / "P3_AUDIT.json")
    if audit.get("p2c_config_count") != 864 or not audit.get("p2c_allocation_replay", {}).get("passed"):
        raise RuntimeError("P3 pre-fit audit evidence invalid")
    data_manifests = {
        "access_flags": {
            "train_only": True,
            "development_read": False,
            "locked_test_read": False,
        },
        "dataset_revision": DATASET_REVISION,
        "feature_dimensions": {k: int(v) for k, v in FAMILY_DIMS.items()},
        "feature_records_sha256": manifest_records_sha256(manifest),
        "p0_role_manifest_sha256": P0_ROLE_MANIFEST_SHA256,
        "training_participant_count": 12,
        "training_scan_count": 15,
        "labeled_config_count": 1536,
        "unique_unit_count": 960,
        "p2c_audited_config_count": 864,
    }
    base_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(WORKTREE), text=True
    ).strip()
    branch = subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(WORKTREE), text=True
    ).strip()
    checks = {
        "unit_regression_tests": tests,
        "compile_all": compile_result,
        "config_json_consistency": config_check,
        "allocations_design_dedup": design,
        "complexity_ridge_parity": parity,
        "complexity_real_partition_feasibility": feasibility,
        "representative_profile": profile,
        "all_passed": True,
    }
    receipt = {
        "schema": P3_READINESS_SCHEMA,
        "created_utc_epoch": time.time(),
        "base_commit": base_commit,
        "branch": branch,
        "worktree": str(WORKTREE.relative_to(ROOT)),
        "dataset_revision": DATASET_REVISION,
        "p0_role_manifest_sha256": P0_ROLE_MANIFEST_SHA256,
        "dependencies": dependency_versions(),
        "data_manifests": data_manifests,
        "checks": checks,
        "code_sha256": {name: sha256_file(P3_DIR / name) for name in CODE_FILES},
        "config_sha256": {name: sha256_file(P3_DIR / name) for name in CONFIG_FILES},
        "audit_sha256": {name: sha256_file(P3_DIR / name) for name in AUDIT_FILES},
        "reused_sha256": {rel: sha256_file(WORKTREE / rel) for rel in REUSED_FILES},
        "implementation_fidelity": "verified",
        "scientific_outcomes_examined_for_gate": False,
        "readiness_verdict": "PASS",
    }
    write_json(P3_DIR / "P3_READINESS_RECEIPT.json", receipt, mode=0o644)
    return receipt


# ---------------------------------------------------------------------------
# Independent post-verification
# ---------------------------------------------------------------------------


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
    return {
        "mean": mean, "scale": scale, "s": s, "vt": vt,
        "proj": proj, "ym": ym, "n": int(len(x)),
        "rank": int(np.sum(s > max(1e-12, 1e-12 * float(s[0])))),
    }


def _ind_predict(state: dict[str, Any], x: np.ndarray, alpha_actual: float) -> np.ndarray:
    xv = (np.asarray(x, dtype=np.float64) - state["mean"]) / state["scale"]
    s = state["s"]
    factors = s / (s * s + float(alpha_actual))
    coef = state["vt"].T @ (factors[:, None] * state["proj"])
    return xv @ coef + state["ym"]


def _ind_metrics(pred: np.ndarray, target: np.ndarray, mean: np.ndarray,
                 variance: np.ndarray) -> dict[str, float]:
    residual = target - pred
    mse_roi = np.mean(residual * residual, axis=0)
    y = target
    y_mean = y.mean(axis=0)
    denom_eval = np.sum((y - y_mean) ** 2, axis=0)
    pc = pred - pred.mean(axis=0)
    yc = y - y_mean
    denom_corr = np.sqrt(np.sum(pc ** 2, axis=0) * denom_eval)
    corr = np.divide(
        np.sum(pc * yc, axis=0), denom_corr,
        out=np.zeros_like(denom_corr), where=denom_corr > 1e-12,
    )
    return {
        "mse": float(mse_roi.mean()),
        "normalized_mse": float(np.mean(mse_roi / variance)),
        "pearson_r": float(corr.mean()),
        "prediction_variance": float(np.var(pred, axis=0).mean()),
        "bias": float(np.mean(pred - y)),
        "r2_evaluation_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_eval)),
    }


def _ind_inner_partitions(people) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    ordered = sorted(str(p) for p in people)
    payload = "|".join(["p3-inner3", str(SEED)] + ordered).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    order = [str(x) for x in np.random.default_rng(seed).permutation(ordered).tolist()]
    size = len(order) // 3
    out = []
    for k in range(3):
        val = tuple(sorted(order[k * size:(k + 1) * size]))
        fit = tuple(sorted(p for p in order if p not in set(val)))
        out.append((fit, val))
    return out


def _ind_scaled_nmse(pred: np.ndarray, target: np.ndarray,
                     mean_in: np.ndarray, var_in: np.ndarray) -> float:
    residual = target - pred
    mse_roi = np.mean(residual * residual, axis=0)
    return float(np.mean(mse_roi / var_in))


_POST_GLOBALS: dict[str, Any] = {}


def _post_worker(unit_id: str) -> dict[str, Any]:
    unit = _POST_GLOBALS["units"][unit_id]
    scans = _POST_GLOBALS["scans_by_id"]
    folds = _POST_GLOBALS["folds"]
    common = _POST_GLOBALS["common"]
    result_path = PRIVATE / "results_private" / f"{unit_id}.json"
    archive_path = PRIVATE / "predictions" / f"{unit_id}.npz"
    out: dict[str, Any] = {
        "unit_id": unit_id, "family": unit["family"], "ok": False,
        "selection_checked": False, "alpha_match": True,
        "max_abs_pred_diff": 0.0, "max_rel_pred_diff": 0.0,
        "max_metric_diff": 0.0, "max_curve_diff": 0.0,
        "max_df_diff": 0.0, "max_alpha_norm_rel_diff": 0.0,
        "max_df_target_rel_error": 0.0,
    }
    if not result_path.is_file() or not archive_path.is_file():
        out["error"] = "missing private result or archive"
        return out
    result = json_read(result_path)
    if result.get("schema") != "p3-private-unit-result-v1":
        out["error"] = "unexpected private result schema"
        return out
    if sha256_file(archive_path) != result.get("predictions_sha256"):
        out["error"] = "archive hash mismatch"
        return out
    # Reconstruct the canonical data configuration from metadata only.
    fi = int(result["fold"])
    budget = int(result["budget"])
    n = int(result["n_participants"])
    family = result["family"]
    allocation = result["allocation"]
    if canonical_allocation_key(allocation) != unit["allocation_key"]:
        out["error"] = "stored allocation key differs from design unit"
        return out
    if allocation["entries"] != unit["allocation"]["entries"]:
        out["error"] = "stored allocation entries differ from design unit"
        return out
    if (result["family"], int(result["fold"]), int(result["budget"]), int(result["n_participants"])) != (
        unit["family"], int(unit["fold"]), int(unit["budget"]), int(unit["n_participants"])
    ):
        out["error"] = "result metadata differs from design unit"
        return out
    if {spec["label_id"] for spec in result["labels"]} != {
        spec["label_id"] for spec in unit["label_specs"]
    }:
        out["error"] = "label reuse set differs from design unit"
        return out
    fit_ids, held_ids = folds[fi]
    held_ids = tuple(held_ids)
    expected_mean, expected_var = common[fi]
    if np.max(np.abs(np.asarray(result["common_mean"]) - expected_mean)) > 1e-10:
        out["error"] = "stored common mean differs from fold training scale"
        return out
    if np.max(np.abs(np.asarray(result["common_variance"]) - expected_var)) > 1e-10:
        out["error"] = "stored common variance differs from fold training scale"
        return out
    # Reconstruct allocated segments directly from metadata and scans.
    segments = {}
    for entry in allocation["entries"]:
        scan = scans[entry["scan_id"]]
        idx = SUPPORT[int(entry["segment_start"]):int(entry["segment_end"])]
        segments[entry["participant"]] = {
            "scan_id": scan.scan_id,
            "x": np.asarray(scan.features[family][idx], dtype=np.float64),
            "y": np.asarray(scan.target[idx], dtype=np.float64),
            "length": int(entry["length"]),
        }
    entries = allocation["entries"]
    x_fit = np.concatenate([segments[e["participant"]]["x"] for e in entries], axis=0)
    y_fit = np.concatenate([segments[e["participant"]]["y"] for e in entries], axis=0)
    if len(x_fit) != budget:
        out["error"] = "reconstructed fit frames differ from budget"
        return out
    outer_state = _ind_prepare_svd(x_fit, y_fit)
    if outer_state["n"] != budget:
        out["error"] = "outer SVD frame count mismatch"
        return out
    # Archive coverage and stored arm metadata.
    with np.load(archive_path, allow_pickle=False) as z:
        archive_scan_ids = [str(x) for x in z["scan_ids"].tolist()]
        if set(archive_scan_ids) != set(held_ids):
            out["error"] = "archive scan coverage mismatch"
            return out
        archive = {}
        for arm in ARMS:
            for sid in held_ids:
                key = f"{arm}|{sid}"
                if key not in z.files:
                    out["error"] = f"archive missing {key}"
                    return out
                archive[(arm, sid)] = np.asarray(z[key], dtype=np.float64)
    if set(result["arms"]) != set(ARMS):
        out["error"] = "result arm set mismatch"
        return out
    for arm in ARMS:
        armrow = result["arms"][arm]
        alpha_norm = float(armrow["alpha_normalized"])
        t = float(armrow["alpha_actual"])
        if abs(t - alpha_norm * budget) > 1e-9 * max(1.0, abs(t)):
            out["error"] = f"actual/normalized alpha convention mismatch for {arm}"
            return out
        ind_df = _ind_df = _independent_df(outer_state["s"], t)
        df_diff = abs(ind_df - float(armrow["effective_df"]))
        out["max_df_diff"] = max(out["max_df_diff"], df_diff)
        if df_diff > max(1e-9, 1e-7 * max(1.0, ind_df)):
            out["error"] = f"effective df mismatch for {arm}"
            return out
        if arm in (ARM_C, ARM_CF):
            target = float(armrow["target_df"])
            rel_err = abs(ind_df - target) / target
            out["max_df_target_rel_error"] = max(out["max_df_target_rel_error"], rel_err)
            if rel_err > 1e-6:
                out["error"] = f"complexity target not achieved for {arm}"
                return out
        for sid in held_ids:
            scan = scans[sid]
            pred_full = _ind_predict(outer_state, np.asarray(scan.features[family], dtype=np.float64), t)
            pred = np.asarray(pred_full[SUPPORT], dtype=np.float64)
            stored = archive[(arm, sid)]
            diff = float(np.max(np.abs(pred - stored)))
            rel = diff / max(1.0, float(np.max(np.abs(stored))))
            out["max_abs_pred_diff"] = max(out["max_abs_pred_diff"], diff)
            out["max_rel_pred_diff"] = max(out["max_rel_pred_diff"], rel)
            target = np.asarray(scan.target[SUPPORT], dtype=np.float64)
            metric = _ind_metrics(pred, target, expected_mean, expected_var)
            row = result["arms"][arm]["per_scan"][sid]["common"]
            for key in ("mse", "normalized_mse", "pearson_r", "prediction_variance", "bias", "r2_evaluation_mean"):
                out["max_metric_diff"] = max(
                    out["max_metric_diff"], abs(float(metric[key]) - float(row[key]))
                )
    # Independent selection replay for arms A and C.
    out["selection_checked"] = True
    alpha_grid = [float(a) for a in ALPHAS_NORMALIZED]
    rho_grid = [float(r) for r in COMPLEXITY_FRACTIONS]
    people = sorted(e["participant"] for e in entries)
    partitions = _ind_inner_partitions(people)
    per_alpha = {a: [] for a in alpha_grid}
    per_rho = {r: [] for r in rho_grid}
    for fit_people, val_people in partitions:
        xf = np.concatenate([segments[p]["x"] for p in fit_people], axis=0)
        yf = np.concatenate([segments[p]["y"] for p in fit_people], axis=0)
        vf = sum(len(segments[p]["x"]) for p in val_people)
        if len(xf) != 2 * budget // 3 or vf != budget // 3:
            out["error"] = "inner partition frame budget mismatch"
            return out
        state = _ind_prepare_svd(xf, yf)
        mean_in = yf.mean(axis=0)
        var_in = yf.var(axis=0)
        for a in alpha_grid:
            t = a * state["n"]
            vals = [
                _ind_scaled_nmse(
                    _ind_predict(state, segments[p]["x"], t),
                    segments[p]["y"], mean_in, var_in,
                )
                for p in val_people
            ]
            per_alpha[a].append(float(np.mean(vals)))
        for r in rho_grid:
            target = r * state["n"]
            t = _independent_solve(state["s"], target)
            vals = [
                _ind_scaled_nmse(
                    _ind_predict(state, segments[p]["x"], t),
                    segments[p]["y"], mean_in, var_in,
                )
                for p in val_people
            ]
            per_rho[r].append(float(np.mean(vals)))
    ind_alpha_curve = {a: float(np.mean(per_alpha[a])) for a in alpha_grid}
    ind_rho_curve = {r: float(np.mean(per_rho[r])) for r in rho_grid}
    sel_a = result["arms"][ARM_A]["selection"]
    stored_alpha_curve = {float(k): float(v) for k, v in sel_a["alpha_curve_by_string"].items()}
    curve_diff_a = max(abs(ind_alpha_curve[a] - stored_alpha_curve[a]) for a in alpha_grid)
    ind_alpha = min(alpha_grid, key=lambda a: (ind_alpha_curve[a], a))
    stored_alpha = float(sel_a["selected_alpha_normalized"])
    if abs(ind_alpha - stored_alpha) > 1e-12:
        out["alpha_match"] = False
    sel_c = result["arms"][ARM_C]["selection"]
    stored_rho_curve = {float(k): float(v) for k, v in sel_c["complexity_curve_by_string"].items()}
    curve_diff_c = max(abs(ind_rho_curve[r] - stored_rho_curve[r]) for r in rho_grid)
    ind_rho = min(rho_grid, key=lambda r: (ind_rho_curve[r], r))
    stored_rho = float(sel_c["selected_complexity_fraction"])
    if abs(ind_rho - stored_rho) > 1e-12:
        out["alpha_match"] = False
    out["max_curve_diff"] = max(curve_diff_a, curve_diff_c)
    # Recompute applied alpha / complexity mappings on the outer fit partition.
    for arm, rho in ((ARM_C, stored_rho), (ARM_CF, float(FIXED_COMPLEXITY_FRACTION))):
        target = rho * budget
        t = _independent_solve(outer_state["s"], target)
        ind_alpha_norm = t / budget
        stored_alpha_norm = float(result["arms"][arm]["alpha_normalized"])
        rel = abs(ind_alpha_norm - stored_alpha_norm) / max(1e-300, abs(ind_alpha_norm))
        out["max_alpha_norm_rel_diff"] = max(out["max_alpha_norm_rel_diff"], rel)
        if rel > 1e-8:
            out["error"] = f"complexity-mapped alpha parity failed for {arm}"
            return out
    if float(result["arms"][ARM_B]["alpha_normalized"]) != float(FIXED_ALPHA_NORMALIZED):
        out["error"] = "fixed alpha arm is not the prespecified alpha"
        return out
    out["ok"] = bool(
        out["max_abs_pred_diff"] <= 1e-5
        and out["max_rel_pred_diff"] <= 1e-5
        and out["max_metric_diff"] <= 1e-6
        and out["max_curve_diff"] <= 1e-6
        and out["alpha_match"]
        and out["max_alpha_norm_rel_diff"] <= 1e-8
    )
    if not out["ok"] and "error" not in out:
        out["error"] = "verification tolerance exceeded"
    return out


def run_postverify(workers: int = 12) -> dict[str, Any]:
    """Independent refit/selection/metric replay for all P3 unique units."""
    t1_core, _ = t1_modules()
    scans, _manifest = load_training_scans()
    folds = ordered_folds(scans)
    by_id = scans_by_id(scans)
    table = build_unit_table(folds, scans)
    units = table["units"]
    if len(units) != 960 or table["label_count"] != 1536:
        raise RuntimeError("postverify design counts unexpected")
    common = {}
    for fi, (fit_ids, _) in enumerate(folds):
        common[fi] = tuple(t1_core.training_scale(
            [by_id[sid].target for sid in fit_ids], SUPPORT
        ))
    _POST_GLOBALS.clear()
    _POST_GLOBALS.update({
        "units": units, "scans_by_id": by_id, "folds": folds, "common": common,
    })
    unit_ids = list(units.keys())
    start = time.monotonic()
    rows: list[dict[str, Any]] = []
    if workers <= 1:
        for unit_id in unit_ids:
            rows.append(_post_worker(unit_id))
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(processes=min(workers, len(unit_ids))) as pool:
            for index, row in enumerate(
                pool.imap_unordered(_post_worker, unit_ids, chunksize=1), start=1
            ):
                rows.append(row)
                if index % 25 == 0 or index == len(unit_ids):
                    print(
                        f"postverify {index}/{len(unit_ids)} "
                        f"wall={time.monotonic() - start:.1f}s", flush=True,
                    )
    wall = time.monotonic() - start
    failures = [r for r in rows if not r.get("ok")]
    checked = [r for r in rows if r.get("selection_checked")]
    report = {
        "schema": "p3-postverify-v1",
        "created_utc_epoch": time.time(),
        "unique_unit_count": len(rows),
        "labeled_config_count": table["label_count"],
        "pass_count": len(rows) - len(failures),
        "failure_count": len(failures),
        "failures": [
            {"unit_id": r["unit_id"], "family": r["family"],
             "error": r.get("error", "verification mismatch")}
            for r in failures
        ],
        "selection_replayed_units": len(checked),
        "selection_alpha_match_count": sum(1 for r in checked if r.get("alpha_match")),
        "max_abs_prediction_diff": max((r["max_abs_pred_diff"] for r in rows), default=1.0),
        "max_rel_prediction_diff": max((r["max_rel_pred_diff"] for r in rows), default=1.0),
        "max_metric_abs_diff": max((r["max_metric_diff"] for r in rows), default=1.0),
        "max_curve_abs_diff": max((r["max_curve_diff"] for r in rows), default=1.0),
        "max_df_abs_diff": max((r["max_df_diff"] for r in rows), default=1.0),
        "max_df_target_rel_error": max((r["max_df_target_rel_error"] for r in rows), default=1.0),
        "max_alpha_norm_rel_diff": max((r["max_alpha_norm_rel_diff"] for r in rows), default=1.0),
        "wall_seconds": float(wall),
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "tolerances": {
            "prediction_abs": 1e-5, "prediction_rel": 1e-5,
            "metric_abs": 1e-6, "curve_abs": 1e-6,
            "df_abs": 1e-7, "df_target_rel": 1e-6, "alpha_norm_rel": 1e-8,
        },
        "verdict": "PASS" if not failures else "FAIL",
    }
    write_json(P3_DIR / "P3_POSTVERIFY.json", report, mode=0o644)
    write_json(
        PRIVATE / "analysis/p3_postverify_private.json",
        {"schema": "p3-postverify-private-v1", "unit_rows": rows},
        mode=0o600,
    )
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postverify", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    cli = parser.parse_args()
    if cli.postverify:
        post = run_postverify(workers=cli.workers)
        print(json.dumps(
            {k: v for k, v in post.items() if k != "failures"}, indent=2
        ))
        if post["failures"]:
            print(json.dumps(post["failures"][:10], indent=2))
    else:
        receipt = run_verify()
        print(json.dumps(receipt["checks"], indent=2)[:3000])
        print("P3 readiness receipt written")
