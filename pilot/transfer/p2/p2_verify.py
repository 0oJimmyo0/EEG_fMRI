"""Run P2 pre-execution gates and write the P2 readiness receipt."""
from __future__ import annotations

import hashlib
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
import py_compile
import resource
import subprocess
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np

P2_DIR = Path(__file__).resolve().parent
if str(P2_DIR) not in sys.path:
    sys.path.insert(0, str(P2_DIR))

from p2_common import (
    DATASET_REVISION,
    P0_ROLE_MANIFEST_SHA256,
    P1_DIR,
    P2_DIR as P2_COMMON_DIR,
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
from p2_config import (
    ALPHAS_NORMALIZED,
    BUDGETS,
    FAMILY_DIMS,
    FAMILIES,
    FIXED_ALPHAS,
    N_PARTICIPANTS,
    P1_DRAWS,
    P2C_DRAWS,
    P2B_CONFIG_COUNT,
    P2B_FIXED_ALPHA_CONFIG_COUNT,
    P2C_CONFIG_COUNT,
    PRIMARY_FAMILIES,
    SEED,
    SUPPORT,
)
from p2_fitting import evaluate_predictions, fit_predict_outer, select_alpha_3fold
from p2_sampling import (
    build_p2c_allocation,
    p1_build_allocation,
    p2b_config_id,
    p2b_fixed_config_id,
    p2c_config_id,
    verify_p2c_balance,
)

CODE_FILES = [
    "p2_config.py",
    "p2_common.py",
    "p2_sampling.py",
    "p2_fitting.py",
    "p2_runner.py",
    "p2_audit.py",
    "p2_aggregate.py",
    "p2_verify.py",
    "test_p2.py",
]
CONFIG_FILES = [
    "P2_CONFIG.json",
    "P2_FROZEN_PROTOCOL.md",
    "P2_SOURCE_MAP.md",
]
P1_BOUND_FILES = [
    "p1_config.py",
    "p1_common.py",
    "sampling.py",
    "fitting.py",
    "P1_READINESS_RECEIPT.json",
    "P1_RESULTS.json",
    "P1_CONFIG.json",
    "P1_FROZEN_PROTOCOL.md",
]


def _run_unittest() -> dict[str, Any]:
    command = [
        sys.executable, "-m", "unittest", "discover", "-s", str(P2_DIR),
        "-p", "test_p2.py", "-v",
    ]
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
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
        raise RuntimeError("P2 unit tests failed:\n" + output[-4000:])
    return {"passed": True, "test_count": count, "returncode": proc.returncode}


def _compile_all() -> dict[str, Any]:
    checked = []
    for name in CODE_FILES:
        path = P2_DIR / name
        py_compile.compile(str(path), doraise=True)
        checked.append(name)
    return {"passed": True, "files": checked, "count": len(checked)}


def _allocation_checks(scans, folds) -> dict[str, Any]:
    p1_count = 0
    for fi in range(len(folds)):
        for di in range(P1_DRAWS):
            for budget in BUDGETS:
                for n in N_PARTICIPANTS:
                    alloc = p1_build_allocation(fi, di, budget, n, folds, scans)
                    if alloc["total_fitted_frames"] != budget:
                        raise ValueError("P2-B allocation budget mismatch")
                    if len(alloc["entries"]) != n:
                        raise ValueError("P2-B allocation participant mismatch")
                    p1_count += 1
    balance = verify_p2c_balance(folds, scans)
    balance_summary = {
        "per_fold": {
            fold: {
                "outer_fit_participants": row["outer_fit_participants"],
                "n3_min": min(row["n3_counts"].values()),
                "n3_max": max(row["n3_counts"].values()),
                "n6_min": min(row["n6_counts"].values()),
                "n6_max": max(row["n6_counts"].values()),
            }
            for fold, row in balance["per_fold"].items()
        },
        "n3_expected_per_fold": balance["n3_expected_per_fold"],
        "n6_expected_per_fold": balance["n6_expected_per_fold"],
        "nested_draw_checks": balance["nested_draw_checks"],
        "temporal_nesting_checks": balance["temporal_nesting_checks"],
    }
    p2c_count = 0
    for fi in range(len(folds)):
        for di in range(P2C_DRAWS):
            for budget in BUDGETS:
                for n in N_PARTICIPANTS:
                    alloc = build_p2c_allocation(fi, di, budget, n, folds, scans)
                    if alloc["total_fitted_frames"] != budget:
                        raise ValueError("P2-C allocation budget mismatch")
                    if len(alloc["entries"]) != n:
                        raise ValueError("P2-C allocation participant mismatch")
                    p2c_count += 1
    return {
        "passed": True,
        "p2b_allocation_configs": p1_count,
        "p2c_allocation_configs": p2c_count,
        "p2c_balance_summary": balance_summary,
    }


def _replay_selftest() -> dict[str, Any]:
    from p2_audit import _independent_scan_metrics, _independent_svd_predictions
    t1_core, _ = t1_modules()
    rng = np.random.default_rng(20261218)
    x = rng.normal(size=(300, 24))
    beta = rng.normal(size=(24, 6))
    y = x @ beta + 0.01 * rng.normal(size=(300, 6))
    x_eval = rng.normal(size=(80, 24))
    alpha = 10.0
    independent = _independent_svd_predictions(x, y, x_eval, alpha)
    verified = t1_core.fit_single_ridge(x, y, x_eval, alpha)
    parity = float(np.max(np.abs(independent - verified)))
    if parity > 1e-10:
        raise AssertionError("independent Ridge parity self-test failed")
    # Known linear recovery self-test.
    x_known = rng.normal(size=(200, 12))
    beta_known = rng.normal(size=(12, 4))
    y_known = x_known @ beta_known
    x_known_eval = rng.normal(size=(64, 12))
    y_eval = x_known_eval @ beta_known
    pred = _independent_svd_predictions(x_known, y_known, x_known_eval, 1e-7)
    mean = y_known.mean(axis=0)
    variance = y_known.var(axis=0)
    metrics = _independent_scan_metrics(pred, y_eval, mean, variance)
    if not np.isfinite(metrics["normalized_mse"]) or metrics["normalized_mse"] > 1e-5:
        raise AssertionError("known mapping replay self-test failed")
    return {
        "passed": True,
        "ridge_parity_max_abs_diff": parity,
        "known_mapping_normalized_mse": float(metrics["normalized_mse"]),
        "selection_alpha": float(ALPHAS_NORMALIZED[7]),
    }


def _synthetic_scans():
    t1_core, _ = t1_modules()
    rng = np.random.default_rng(SEED)
    people = [f"sub{i:02d}" for i in range(1, 13)]
    ids = [f"{p}-scan01" for p in people]
    ids += ["sub01-scan02", "sub02-scan02", "sub03-scan02"]
    scans = []
    for scan_id in ids:
        person = scan_id.split("-", 1)[0]
        features = {
            family: rng.normal(size=(567, dim)).astype(np.float32)
            for family, dim in FAMILY_DIMS.items()
        }
        target = rng.normal(size=(567, 64)).astype(np.float32)
        scans.append(t1_core.Scan(scan_id, person, "train", features, target))
    return scans


def _representative_profile() -> dict[str, Any]:
    t1_core, _ = t1_modules()
    scans = _synthetic_scans()
    by_id = scans_by_id(scans)
    folds = ordered_folds(scans)
    alloc = build_p2c_allocation(0, 0, 1440, 9, folds, scans)
    _, held_ids = folds[0]
    fit_ids = [sid for sid in folds[0][0]]
    mean, var = t1_core.training_scale([by_id[sid].target for sid in fit_ids], SUPPORT)
    start_cpu = time.process_time()
    start_wall = time.monotonic()
    selection = select_alpha_3fold(by_id, alloc, "band_power", t1_core)
    outer = fit_predict_outer(
        by_id, alloc, "band_power", held_ids,
        selection["selected_alpha_normalized"], t1_core,
    )
    evaluation = evaluate_predictions(
        by_id, outer["predictions"], held_ids, mean, var,
        outer["local_mean"], outer["local_variance"], t1_core,
    )
    wall = time.monotonic() - start_wall
    cpu = time.process_time() - start_cpu
    if selection["inner_fit_frames_per_fold"] != 960 or selection["inner_val_frames_per_fold"] != 480:
        raise AssertionError("representative profile inner frame sizes unexpected")
    if outer["fit_frames"] != 1440:
        raise AssertionError("representative profile outer frame size unexpected")
    return {
        "passed": True,
        "config": "synthetic-p2c-f0-d0-b1440-n9-band_power",
        "wall_seconds": float(wall),
        "cpu_seconds": float(cpu),
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "selected_alpha_normalized": float(selection["selected_alpha_normalized"]),
        "train_nmse": float(evaluation["participant_macro"]["normalized_mse"]),
        "inner_fit_frames": int(selection["inner_fit_frames_per_fold"]),
        "inner_val_frames": int(selection["inner_val_frames_per_fold"]),
    }


def run_verify() -> dict[str, Any]:
    tests = _run_unittest()
    compile_result = _compile_all()
    scans, manifest = load_training_scans()
    if manifest_records_sha256(manifest) == "" or len(scans) != 15:
        raise RuntimeError("training manifest summary failed")
    folds = ordered_folds(scans)
    allocations = _allocation_checks(scans, folds)
    replay = _replay_selftest()
    profile = _representative_profile()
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
        "allocations_and_role_access": allocations,
        "replay_selftest": replay,
        "representative_profile": profile,
        "all_passed": True,
    }
    receipt = {
        "schema": "p2-readiness-receipt-v1",
        "created_utc_epoch": time.time(),
        "base_commit": base_commit,
        "branch": branch,
        "worktree": str(WORKTREE.relative_to(ROOT)),
        "dataset_revision": DATASET_REVISION,
        "p0_role_manifest_sha256": P0_ROLE_MANIFEST_SHA256,
        "dependencies": dependency_versions(),
        "data_manifests": data_manifests,
        "checks": checks,
        "code_sha256": {name: sha256_file(P2_DIR / name) for name in CODE_FILES},
        "config_sha256": {name: sha256_file(P2_DIR / name) for name in CONFIG_FILES},
        "p1_bound_sha256": {name: sha256_file(P1_DIR / name) for name in P1_BOUND_FILES},
        "implementation_fidelity": "verified",
        "scientific_outcomes_examined_for_gate": False,
        "readiness_verdict": "PASS",
    }
    write_json(P2_DIR / "P2_READINESS_RECEIPT.json", receipt, mode=0o644)
    return receipt


def _p2c_expected_configs():
    """Enumerate expected P2 config IDs and their outer fold indexes."""
    expect = []
    for fi in range(4):
        for di in range(P1_DRAWS):
            for budget in BUDGETS:
                for n in N_PARTICIPANTS:
                    for family in FAMILIES:
                        expect.append((
                            "p2b", p2b_config_id(fi, di, budget, n, family),
                            fi, di, budget, n, family,
                        ))
                for n in (3, 9):
                    for family in PRIMARY_FAMILIES:
                        for alpha in FIXED_ALPHAS:
                            expect.append((
                                "p2b_fixed",
                                p2b_fixed_config_id(fi, di, budget, n, family, alpha),
                                fi, di, budget, n, family,
                            ))
        for di in range(P2C_DRAWS):
            for budget in BUDGETS:
                for n in N_PARTICIPANTS:
                    for family in FAMILIES:
                        expect.append((
                            "p2c", p2c_config_id(fi, di, budget, n, family),
                            fi, di, budget, n, family,
                        ))
    return expect


def _independent_inner_folds(allocation: dict[str, Any]) -> list[tuple[list[str], list[str]]]:
    people = sorted({e["participant"] for e in allocation["entries"]})
    payload = (
        f"p2b-inner3|{SEED}|{int(allocation['fold'])}|{int(allocation['draw'])}|"
        f"{int(allocation['budget'])}|{int(allocation['n_participants'])}"
    ).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    order = [str(x) for x in np.random.default_rng(seed).permutation(people).tolist()]
    k = len(order) // 3
    if k * 3 != len(order) or k < 1:
        raise ValueError("inner fold participants not divisible by three")
    folds = []
    for part in range(3):
        val = order[part * k:(part + 1) * k]
        fit = [p for p in order if p not in set(val)]
        folds.append((sorted(fit), sorted(val)))
    return folds


def _independent_grid(x_train: np.ndarray, y_train: np.ndarray,
                      x_eval_by_key: dict[str, np.ndarray],
                      alphas: list[float]) -> dict[float, dict[str, np.ndarray]]:
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("invalid feature scale in independent grid")
    xs = (x_train - mean) / scale
    ym = y_train.mean(axis=0)
    yc = y_train - ym
    u, s, vt = np.linalg.svd(xs, full_matrices=False)
    proj = u.T @ yc
    n = len(y_train)
    evals = {k: (v - mean) / scale for k, v in x_eval_by_key.items()}
    out: dict[float, dict[str, np.ndarray]] = {}
    for alpha in alphas:
        factors = s / (s * s + float(alpha) * n)
        coef = vt.T @ (factors[:, None] * proj)
        out[float(alpha)] = {k: v @ coef + ym for k, v in evals.items()}
    return out


def _independent_scale_metrics(pred: np.ndarray, target: np.ndarray,
                               mean: np.ndarray, variance: np.ndarray) -> float:
    residual = target - pred
    mse_roi = np.mean(residual * residual, axis=0)
    return float(np.mean(mse_roi / variance))


_POST_GLOBALS: dict[str, Any] = {}


def _post_worker(item: tuple[str, str]) -> dict[str, Any]:
    from p2_audit import _independent_scan_metrics, _independent_svd_predictions
    t1_core = _POST_GLOBALS["t1"]
    scans_by_id = _POST_GLOBALS["scans_by_id"]
    folds = _POST_GLOBALS["folds"]
    scans = _POST_GLOBALS["scans"]
    private = _POST_GLOBALS["private"]
    from p2_common import json_read
    from p2_config import ALPHAS_NORMALIZED
    suite, cid = item
    result_path = private / "results_private" / f"{cid}.json"
    archive_path = private / "predictions" / f"{cid}.npz"
    out: dict[str, Any] = {"suite": suite, "config_id": cid, "ok": False}
    if not result_path.is_file() or not archive_path.is_file():
        out["error"] = "missing result or archive"
        return out
    result = json_read(result_path)
    stored_sha = result.get("predictions_sha256")
    if _POST_GLOBALS["sha256_file"](archive_path) != stored_sha:
        out["error"] = "archive hash mismatch"
        return out
    fi = int(result["fold"])
    fit_ids, held_ids = folds[fi]
    allocated = result["allocation"]
    # Independently reconstruct allocation metadata:
    from p2_sampling import p1_build_allocation, build_p2c_allocation
    if suite == "p2c":
        expected = build_p2c_allocation(
            fi, int(result["draw"]), int(result["budget"]),
            int(result["n_participants"]), folds, scans,
        )
    else:
        expected = p1_build_allocation(
            fi, int(result["draw"]), int(result["budget"]),
            int(result["n_participants"]), folds, scans,
        )
    if expected != allocated:
        out["error"] = "allocation replay mismatch"
        return out
    entries = allocated["entries"]
    segments = {}
    for entry in entries:
        scan = scans_by_id[entry["scan_id"]]
        idx = SUPPORT[entry["segment_start"]:entry["segment_end"]]
        segments[entry["participant"]] = (
            np.asarray(scan.features[result["family"]][idx], dtype=np.float64),
            np.asarray(scan.target[idx], dtype=np.float64),
            int(entry["length"]),
        )
    # Outer archived predictions vs independent refit at stored alpha.
    with np.load(archive_path, allow_pickle=False) as z:
        archive = {sid: np.asarray(z[sid]) for sid in z["scan_ids"].tolist()}
    if set(archive) != set(held_ids):
        out["error"] = "archive scan coverage mismatch"
        return out
    x_fit = np.concatenate([segments[e["participant"]][0] for e in entries], axis=0)
    y_fit = np.concatenate([segments[e["participant"]][1] for e in entries], axis=0)
    alpha = float(result["selected_alpha_normalized"])
    max_abs = 0.0
    max_rel = 0.0
    max_metric = 0.0
    common_mean = np.asarray(result["common_mean"], dtype=np.float64)
    common_var = np.asarray(result["common_variance"], dtype=np.float64)
    for sid in held_ids:
        scan = scans_by_id[sid]
        x_eval = np.asarray(scan.features[result["family"]][SUPPORT], dtype=np.float64)
        pred = _independent_svd_predictions(x_fit, y_fit, x_eval, alpha)
        stored = np.asarray(archive[sid], dtype=np.float64)
        diff = float(np.max(np.abs(pred - stored)))
        max_abs = max(max_abs, diff)
        max_rel = max(max_rel, diff / max(1.0, float(np.max(np.abs(stored)))))
        target = np.asarray(scan.target[SUPPORT], dtype=np.float64)
        metric = _independent_scan_metrics(pred, target, common_mean, common_var)
        row = result["per_scan"][sid]["common"]
        for key in ("mse", "normalized_mse", "pearson_r", "prediction_variance"):
            max_metric = max(max_metric, abs(float(metric[key]) - float(row[key])))
    out["max_abs_pred_diff"] = max_abs
    out["max_rel_pred_diff"] = max_rel
    out["max_metric_diff"] = max_metric
    # Selection replay for non-fixed configs.
    selection_checked = False
    max_curve_diff = 0.0
    alpha_match = True
    if result["selection"].get("selection_mode") != "fixed-normalized-alpha":
        selection_checked = True
        curves = {float(a): [] for a in ALPHAS_NORMALIZED}
        for fit_people, val_people in _independent_inner_folds(allocated):
            xf = np.concatenate([segments[p][0] for p in fit_people], axis=0)
            yf = np.concatenate([segments[p][1] for p in fit_people], axis=0)
            if len(xf) != 2 * int(result["budget"]) // 3:
                out["error"] = "inner fit frame count mismatch"
                return out
            x_val = {p: segments[p][0] for p in val_people}
            y_val = {p: segments[p][1] for p in val_people}
            if sum(len(x_val[p]) for p in val_people) != int(result["budget"]) // 3:
                out["error"] = "inner val frame count mismatch"
                return out
            grid = _independent_grid(xf, yf, x_val, [float(a) for a in ALPHAS_NORMALIZED])
            mean_in = yf.mean(axis=0)
            var_in = yf.var(axis=0)
            for a in curves:
                person_vals = []
                for p in val_people:
                    person_vals.append(_independent_scale_metrics(
                        grid[a][p], y_val[p], mean_in, var_in
                    ))
                curves[a].append(float(np.mean(person_vals)))
        replay_curve = {a: float(np.mean(v)) for a, v in curves.items()}
        stored_curve = {float(k): float(v) for k, v in result["selection"]["alpha_curve_by_string"].items()}
        max_curve_diff = max(abs(replay_curve[a] - stored_curve[a]) for a in replay_curve)
        replay_alpha = min(replay_curve, key=lambda a: (replay_curve[a], a))
        alpha_match = abs(replay_alpha - alpha) <= 1e-12
    out["selection_checked"] = selection_checked
    out["max_curve_diff"] = max_curve_diff
    out["alpha_match"] = alpha_match
    out["ok"] = bool(
        max_abs <= 1e-5 and max_rel <= 1e-5 and max_metric <= 1e-6
        and (not selection_checked or (max_curve_diff <= 1e-6 and alpha_match))
    )
    return out


def run_postverify(workers: int = 12) -> dict[str, Any]:
    """Independent replay of P2 archives, metrics, allocations and selection."""
    original_dir = P2_DIR
    code, _ = t1_modules()
    scans, _manifest = load_training_scans()
    folds = ordered_folds(scans)
    by_id = scans_by_id(scans)
    private = ROOT / ".work/runs/p2-allocation-robustness"
    items = [(row[0], row[1]) for row in _p2c_expected_configs()]
    _POST_GLOBALS.update({
        "t1": code, "scans_by_id": by_id, "folds": folds, "scans": scans,
        "private": private, "sha256_file": sha256_file,
    })
    start_wall = time.monotonic()
    rows: list[dict[str, Any]] = []
    if workers <= 1:
        for item in items:
            rows.append(_post_worker(item))
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(processes=workers) as pool:
            rows = list(pool.imap_unordered(_post_worker, items, chunksize=1))
    wall = time.monotonic() - start_wall
    failures = [r for r in rows if not r.get("ok")]
    replay_checks = [r for r in rows if r.get("selection_checked")]
    report = {
        "schema": "p2-postverify-v1",
        "created_utc_epoch": time.time(),
        "config_count": len(rows),
        "suites": {
            suite: sum(1 for r in rows if r["suite"] == suite)
            for suite in ("p2b", "p2b_fixed", "p2c")
        },
        "pass_count": len(rows) - len(failures),
        "failure_count": len(failures),
        "failures": [
            {"suite": r["suite"], "config_id": r["config_id"],
             "error": r.get("error", "verification mismatch")}
            for r in failures
        ],
        "max_abs_prediction_diff": max((r.get("max_abs_pred_diff", 1) for r in rows), default=1),
        "max_rel_prediction_diff": max((r.get("max_rel_pred_diff", 1) for r in rows), default=1),
        "max_metric_abs_diff": max((r.get("max_metric_diff", 1) for r in rows), default=1),
        "selection_replayed_configs": len(replay_checks),
        "selection_alpha_match_count": sum(1 for r in replay_checks if r.get("alpha_match")),
        "max_curve_abs_diff": max((r.get("max_curve_diff", 1) for r in replay_checks), default=1),
        "wall_seconds": float(wall),
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "tolerances": {
            "prediction_abs": 1e-5, "prediction_rel": 1e-5,
            "metric_abs": 1e-6, "curve_abs": 1e-6,
        },
        "verdict": "PASS" if not failures else "FAIL",
    }
    write_json(private / "analysis/p2_postverify_private.json", report, mode=0o600)
    write_json(original_dir / "P2_POSTVERIFY.json", report, mode=0o644)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postverify", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    cli = parser.parse_args()
    if cli.postverify:
        post = run_postverify(workers=cli.workers)
        print(json.dumps({k: v for k, v in post.items() if k != "failures"}, indent=2))
    else:
        receipt = run_verify()
        print(json.dumps(receipt["checks"], indent=2)[:1500])
        print("P2 readiness receipt written")
