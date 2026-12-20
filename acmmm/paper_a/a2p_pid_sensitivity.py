"""A2-P P2: bounded synthetic PID sensitivity qualification.

Runs in isolated pid_cvxpy environment and reuses the qualified E1C official PID
ECOS/CLARABEL implementation without modifying it. Studies (i) exact-population
discretization/map-induced estimand changes, (ii) finite-sample empirical errors
across predeclared sample sizes/seeds, (iii) solver error via ECOS/CLARABEL
crosschecks and constraint/objective residuals, and (iv) clustering variability
under a frozen synthetic Gaussian mixture/KMeans protocol. Historical E1C
estimates are not modified; no real-data features/labels are read or tuned.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2p_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


def build_populations() -> dict[str, np.ndarray]:
    eps = float(common.P2_EPSILON)
    n = int(common.P2_FINE_CARDINALITY)
    p_fine = np.zeros((n, n, 2), dtype=np.float64)
    for A in range(2):
        for B in range(2):
            y = A ^ B
            for Ap in range(2):
                e1 = A ^ Ap
                p1 = eps if e1 else 1.0 - eps
                for Bp in range(2):
                    e2 = B ^ Bp
                    p2 = eps if e2 else 1.0 - eps
                    z1 = 2 * A + Ap
                    z2 = 2 * B + Bp
                    p_fine[z1, z2, y] = 0.25 * p1 * p2
    if abs(float(p_fine.sum()) - 1.0) > 1e-15:
        raise ValueError(f"Fine population does not sum to 1: {p_fine.sum()}")
    p_map_a = np.zeros((2, 2, 2), dtype=np.float64)
    p_map_ap = np.zeros((2, 2, 2), dtype=np.float64)
    for z1 in range(n):
        for z2 in range(n):
            for y in range(2):
                p = p_fine[z1, z2, y]
                p_map_a[z1 // 2, z2 // 2, y] += p
                p_map_ap[z1 % 2, z2 % 2, y] += p
    return {
        "fine_4x4": p_fine,
        "coarse_mapA_2x2": p_map_a,
        "coarse_mapAprime_2x2": p_map_ap,
    }


def _decode_fine_indices(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.asarray(idx, dtype=np.int64)
    y = idx % 2
    t = idx // 2
    z2 = t % 4
    z1 = t // 4
    return z1, z2, y


def _counts_from_triples(z1: np.ndarray, z2: np.ndarray, y: np.ndarray, mode: str) -> np.ndarray:
    if mode == "fine_4x4":
        c = np.zeros((4, 4, 2), dtype=np.int64)
        np.add.at(c, (z1, z2, y), 1)
        return c
    if mode == "coarse_mapA_2x2":
        c = np.zeros((2, 2, 2), dtype=np.int64)
        np.add.at(c, (z1 // 2, z2 // 2, y), 1)
        return c
    if mode == "coarse_mapAprime_2x2":
        c = np.zeros((2, 2, 2), dtype=np.int64)
        np.add.at(c, (z1 % 2, z2 % 2, y), 1)
        return c
    raise ValueError(f"Unknown mode {mode}")


def kmeans2_reference(X: np.ndarray, init_seed: int, modality_index: int) -> dict[str, Any]:
    """Frozen pure-numpy kmeans++/Lloyd K=2 with deterministic empty-cluster rule."""
    X = np.asarray(X, dtype=np.float64)
    N, D = X.shape
    K = int(common.P2_CLUSTER_K)
    rng = np.random.default_rng(int(common.P2_KMEANS_INIT_SEED_BASE) + 2 * int(init_seed) + int(modality_index))
    first = int(rng.integers(0, N))
    centers = [X[first].copy()]
    for _ in range(1, K):
        d2 = np.min(np.stack([np.sum((X - c) ** 2, axis=1) for c in centers], axis=0), axis=0)
        total = float(np.sum(d2))
        if total <= 0.0:
            chosen = int(rng.integers(0, N))
        else:
            chosen = int(rng.choice(N, p=d2 / total))
        centers.append(X[chosen].copy())
    centers_arr = np.stack(centers, axis=0)
    labels = np.zeros(N, dtype=np.int64)
    prev_centers = None
    converged = False
    n_iter = 0
    for it in range(1, int(common.P2_CLUSTER_MAX_ITER) + 1):
        n_iter = it
        dists = np.sum((X[:, None, :] - centers_arr[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1).astype(np.int64)
        # deterministic empty-cluster repair: move farthest-assigned point(s) to empty cluster(s).
        for k in range(K):
            if not np.any(labels == k):
                own = dists[np.arange(N), labels]
                pt = int(np.argmax(own))
                labels[pt] = k
        new_centers = np.stack([X[labels == k].mean(axis=0) for k in range(K)], axis=0)
        if prev_centers is not None and np.max(np.abs(new_centers - centers_arr)) <= float(common.P2_CLUSTER_TOL):
            centers_arr = new_centers
            converged = True
            break
        centers_arr = new_centers
        prev_centers = centers_arr.copy()
    # canonicalize labels by lexicographic ordering of centers (coordinate 0 then 1).
    order = np.lexsort((centers_arr[:, 1], centers_arr[:, 0]))
    remap = np.empty(K, dtype=np.int64)
    for new_idx, old_idx in enumerate(order.tolist()):
        remap[old_idx] = new_idx
    canonical_labels = remap[labels]
    canonical_centers = centers_arr[order]
    inertia = float(np.sum((X - canonical_centers[canonical_labels]) ** 2))
    return {
        "labels": canonical_labels,
        "centers": canonical_centers,
        "inertia": inertia,
        "n_iter": int(n_iter),
        "converged": bool(converged),
    }


def _compact_pid(res: dict[str, Any]) -> dict[str, Any]:
    comp = res["components"]
    out = {
        "context": res["context"],
        "status": res["status"],
        "accepted_solver": res["accepted_solver"],
        "original_shape": res["original_shape"],
        "active_x1_categories_count": res["active_x1_categories_count"],
        "active_x2_categories_count": res["active_x2_categories_count"],
        "omitted_x1_categories": res["omitted_x1_categories"],
        "omitted_x2_categories": res["omitted_x2_categories"],
        "objective_nats": res["objective_nats"],
        "components": {
            "R_nats": comp["R_nats"],
            "U_cond_id_0_nats": comp["U_cond_id_0_nats"],
            "U_cond_id_1_nats": comp["U_cond_id_1_nats"],
            "U_X1_given_X2_nats": comp["U_X1_given_X2_nats"],
            "U_X2_given_X1_nats": comp["U_X2_given_X1_nats"],
            "S_nats": comp["S_nats"],
            "I_P_X1X2_Y_nats": comp["I_P_X1X2_Y_nats"],
            "I_Q_X1X2_Y_nats": comp["I_Q_X1X2_Y_nats"],
            "identity_error_nats": comp["identity_error_nats"],
            "bits": comp["bits"],
            "component_q_projection_info": comp["component_q_projection_info"],
        },
        "solver_ecos": {k: v for k, v in res["solver_ecos"].items() if k != "Q_internal"},
        "solver_clarabel": {k: v for k, v in res["solver_clarabel"].items() if k != "Q_internal"},
        "solver_crosscheck": res["solver_crosscheck"],
        "scs_invoked": res["scs_invoked"],
        "units": res["units"],
    }
    return out


def _component_stats(results: list[dict[str, Any]], exact_components: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for comp in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats"):
        vals = [float(r["components"][comp]) for r in results]
        ref = float(exact_components[comp])
        errs = [v - ref for v in vals]
        out[comp] = {
            "per_seed": vals,
            "exact_population": ref,
            "errors": errs,
            "mean_estimate": float(np.mean(vals)),
            "mean_bias": float(np.mean(errs)),
            "mae": float(np.mean(np.abs(errs))),
            "rmse": float(np.sqrt(np.mean(np.square(errs)))),
            "seed_sd": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "n_negative": int(sum(1 for v in vals if v < 0.0)),
            "n_positive": int(sum(1 for v in vals if v > 0.0)),
        }
    return out


def _kmeans_accuracy(labels: np.ndarray, bit: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    bit = np.asarray(bit, dtype=np.int64)
    acc_direct = float(np.mean(labels == bit))
    acc_flip = float(np.mean(labels == (1 - bit)))
    return float(max(acc_direct, acc_flip))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--pid-root", type=Path, default=common.PID_REF_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "pid_sensitivity_v1/pid_sensitivity_private_v1.json")
    parser.add_argument("--private-npz", type=Path, default=STAGE_ROOT_DEFAULT / "pid_sensitivity_v1/pid_sensitivity_solutions_private_v1.npz")
    parser.add_argument("--private-clustering-npz", type=Path, default=STAGE_ROOT_DEFAULT / "pid_sensitivity_v1/pid_sensitivity_clustering_private_v1.npz")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2P_PID_SENSITIVITY_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        freeze = common.require_a2p_freeze(stage)
        historical_before = common.verify_historical_baseline_preserved()
        e1c_pid_rel = "acmmm/paper_a/a1e1c_pid_information.py"
        if common.sha256_file(WORKTREE / e1c_pid_rel) != common.EXPECTED_E1C_CODE_HASHES[e1c_pid_rel]:
            raise ValueError("E1C PID implementation hash changed before reuse")
        from acmmm.paper_a import a1e1c_pid_information as e1c_pid
        if Path(e1c_pid.__file__).resolve() != (WORKTREE / e1c_pid_rel).resolve():
            raise RuntimeError(f"Imported wrong E1C PID module: {e1c_pid.__file__}")
        rus = e1c_pid._load_official_rus(Path(args.pid_root))

        run_results: dict[str, dict[str, Any]] = {}
        arrays_store: dict[str, np.ndarray] = {}

        def run_pid(P: np.ndarray, context: str) -> dict[str, Any]:
            res, arr = e1c_pid.measure_official_pid(np.asarray(P, dtype=np.float64), context, rus)
            run_results[context] = _compact_pid(res)
            arrays_store.update(arr)
            return res

        # 1) Existing A1Q synthetic controls (positive/negative fixtures) via reused official solver.
        controls: dict[str, Any] = {}
        for name, p1 in common.P1_FIXTURES_P1.items():
            P = e1c_pid._distribution_from_p(p1)
            controls[name] = run_pid(P, f"p2_control__{name}")
        a1q = json.loads((PUBLIC_RECEIPT_DIR / "A1Q_ORACLE_RECEIPT.json").read_text(encoding="utf-8"))
        e0r = json.loads((PUBLIC_RECEIPT_DIR / "A1E0R_PID_RESOLUTION_RECEIPT.json").read_text(encoding="utf-8"))
        control_comparison = e1c_pid._compare_controls(controls, e0r, a1q)
        if not control_comparison["all_control_reference_checks_ok"]:
            raise RuntimeError(f"PID control reference checks failed: {control_comparison['reference_errors']}")

        # 2) Exact synthetic populations.
        populations = build_populations()
        exact_results = {}
        for pop_name in common.P2_POPULATIONS:
            exact_results[pop_name] = run_pid(populations[pop_name], f"p2_exact__{pop_name}")
        exact_comp = {p: exact_results[p]["components"] for p in common.P2_POPULATIONS}
        discretization_changes = {}
        for a, b in (
            ("coarse_mapA_2x2", "fine_4x4"),
            ("coarse_mapAprime_2x2", "fine_4x4"),
            ("coarse_mapAprime_2x2", "coarse_mapA_2x2"),
        ):
            key = f"{a}__minus__{b}"
            discretization_changes[key] = {}
            for comp in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats"):
                diff = float(exact_comp[a][comp] - exact_comp[b][comp])
                discretization_changes[key][comp] = diff
                discretization_changes[key][f"{comp.replace('_nats','')}_bits"] = diff / math.log(2.0)

        # 3) Finite-sample empirical study on the same fine latent draw mapped to all three resolutions.
        finite_results: dict[str, Any] = {}
        finite_arrays_for_stats: dict[str, dict[int, list[dict[str, Any]]]] = {p: {n: [] for n in common.P2_SAMPLE_SIZES} for p in common.P2_POPULATIONS}
        finite_counts_private: dict[str, np.ndarray] = {}
        for N in common.P2_SAMPLE_SIZES:
            for seed in common.P2_SEEDS:
                rng = np.random.default_rng(int(seed))
                p_flat = populations["fine_4x4"].reshape(-1)
                idx = rng.choice(32, size=int(N), p=p_flat)
                z1, z2, y = _decode_fine_indices(idx)
                for pop_name in common.P2_POPULATIONS:
                    counts = _counts_from_triples(z1, z2, y, pop_name)
                    finite_counts_private[f"samples__N{N}__s{seed}__{pop_name}__counts"] = counts.astype(np.int64)
                    ctx = f"p2_empirical__{pop_name}__N{N}__s{seed}"
                    res = run_pid(counts.astype(np.float64) / float(N), ctx)
                    finite_results.setdefault(pop_name, {}).setdefault(f"N{N}", {})[str(seed)] = {
                        "context": ctx,
                        "counts_shape": list(counts.shape),
                        "occupied_triples": int(np.sum(counts > 0)),
                        "active_x1": int(np.sum(counts.sum(axis=(1, 2)) > 0)),
                        "active_x2": int(np.sum(counts.sum(axis=(0, 2)) > 0)),
                        "components": res["components"]["S_nats"],
                        "result_key": ctx,
                    }
                    finite_arrays_for_stats[pop_name][N].append(res)
        finite_stats: dict[str, Any] = {}
        for pop_name in common.P2_POPULATIONS:
            finite_stats[pop_name] = {}
            for N in common.P2_SAMPLE_SIZES:
                finite_stats[pop_name][str(N)] = {
                    "N": int(N),
                    "seeds": list(common.P2_SEEDS),
                    "component_stats": _component_stats(finite_arrays_for_stats[pop_name][N], exact_comp[pop_name]),
                }

        # 4) Clustering variability study on synthetic square-corner Gaussian features.
        clustering_results: dict[str, Any] = {}
        clustering_private: dict[str, np.ndarray] = {}
        cluster_component_results: dict[int, list[dict[str, Any]]] = {n: [] for n in common.P2_CLUSTER_SIZES}
        for N in common.P2_CLUSTER_SIZES:
            per_sample = []
            for sample_seed in common.P2_CLUSTER_SAMPLE_SEEDS:
                rng = np.random.default_rng(int(common.P2_CLUSTER_SAMPLE_SEED_BASE) + int(sample_seed))
                idx = rng.choice(32, size=int(N), p=populations["fine_4x4"].reshape(-1))
                z1, z2, y = _decode_fine_indices(idx)
                x1 = common.P2_CLUSTER_CENTERS[z1] + float(common.P2_CLUSTER_SIGMA) * rng.normal(size=(int(N), 2))
                x2 = common.P2_CLUSTER_CENTERS[z2] + float(common.P2_CLUSTER_SIGMA) * rng.normal(size=(int(N), 2))
                clustering_private[f"sample__N{N}__samp{sample_seed}__z1"] = z1.astype(np.int64)
                clustering_private[f"sample__N{N}__samp{sample_seed}__z2"] = z2.astype(np.int64)
                clustering_private[f"sample__N{N}__samp{sample_seed}__y"] = y.astype(np.int64)
                clustering_private[f"sample__N{N}__samp{sample_seed}__x1"] = x1.astype(np.float64)
                clustering_private[f"sample__N{N}__samp{sample_seed}__x2"] = x2.astype(np.float64)
                # Known-state coarse-map baselines for same sample.
                known = {}
                for pop_name in ("coarse_mapA_2x2", "coarse_mapAprime_2x2"):
                    counts = _counts_from_triples(z1, z2, y, pop_name)
                    ctx = f"p2_cluster_known_state__{pop_name}__N{N}__samp{sample_seed}"
                    res = run_pid(counts.astype(np.float64) / float(N), ctx)
                    known[pop_name] = {"context": ctx, "components": res["components"]["S_nats"], "result_key": ctx}
                init_records = []
                for init_seed in common.P2_CLUSTER_INIT_SEEDS:
                    km1 = kmeans2_reference(x1, int(init_seed), 0)
                    km2 = kmeans2_reference(x2, int(init_seed), 1)
                    labels1, labels2 = km1["labels"], km2["labels"]
                    counts = np.zeros((2, 2, 2), dtype=np.int64)
                    np.add.at(counts, (labels1, labels2, y), 1)
                    ctx = f"p2_cluster__N{N}__samp{sample_seed}__init{init_seed}"
                    res = run_pid(counts.astype(np.float64) / float(N), ctx)
                    cluster_component_results[N].append(float(res["components"]["S_nats"]))
                    labels_key_prefix = f"cluster__N{N}__samp{sample_seed}__init{init_seed}"
                    clustering_private[f"{labels_key_prefix}__labels1"] = labels1.astype(np.int64)
                    clustering_private[f"{labels_key_prefix}__labels2"] = labels2.astype(np.int64)
                    clustering_private[f"{labels_key_prefix}__centers1"] = km1["centers"].astype(np.float64)
                    clustering_private[f"{labels_key_prefix}__centers2"] = km2["centers"].astype(np.float64)
                    rec = {
                        "init_seed": int(init_seed),
                        "context": ctx,
                        "result_key": ctx,
                        "S_nats": float(res["components"]["S_nats"]),
                        "components": res["components"],
                        "kmeans_modality1": {
                            "converged": km1["converged"], "n_iter": km1["n_iter"], "inertia": km1["inertia"],
                            "centers": km1["centers"].tolist(),
                            "cluster_counts": [int(np.sum(labels1 == 0)), int(np.sum(labels1 == 1))],
                            "accuracy_vs_latent_A": _kmeans_accuracy(labels1, z1 // 2),
                            "accuracy_vs_latent_Aprime": _kmeans_accuracy(labels1, z1 % 2),
                        },
                        "kmeans_modality2": {
                            "converged": km2["converged"], "n_iter": km2["n_iter"], "inertia": km2["inertia"],
                            "centers": km2["centers"].tolist(),
                            "cluster_counts": [int(np.sum(labels2 == 0)), int(np.sum(labels2 == 1))],
                            "accuracy_vs_latent_B": _kmeans_accuracy(labels2, z2 // 2),
                            "accuracy_vs_latent_Bprime": _kmeans_accuracy(labels2, z2 % 2),
                        },
                    }
                    init_records.append(rec)
                per_sample.append({
                    "sample_seed": int(sample_seed),
                    "known_state_baselines": known,
                    "init_seed_results": init_records,
                })
            clustering_results[str(N)] = {"N": int(N), "per_sample_seed": per_sample}
            # Quantify clustering variability / sampling / solver summaries at N.
            s_all = list(cluster_component_results[N])
            sample_means = [float(np.mean([r["S_nats"] for r in rec["init_seed_results"]])) for rec in per_sample]
            within_sds = [float(np.std([r["S_nats"] for r in rec["init_seed_results"]])) for rec in per_sample]
            init_means = [
                float(np.mean([rec["init_seed_results"][j]["S_nats"] for rec in per_sample]))
                for j in range(len(common.P2_CLUSTER_INIT_SEEDS))
            ]
            cluster_stats = {
                "N": int(N),
                "n_sample_seeds": len(per_sample),
                "n_init_seeds": len(common.P2_CLUSTER_INIT_SEEDS),
                "S_nats_all": s_all,
                "S_mean_all": float(np.mean(s_all)),
                "S_std_all": float(np.std(s_all)),
                "S_min_all": float(np.min(s_all)),
                "S_max_all": float(np.max(s_all)),
                "sample_seed_means_S": sample_means,
                "sample_seed_mean_S_std_between_samples": float(np.std(sample_means)),
                "within_sample_seed_S_sd_across_init_seeds": within_sds,
                "mean_within_sample_seed_S_sd_across_init_seeds": float(np.mean(within_sds)),
                "max_within_sample_seed_S_range_across_init_seeds": float(max(
                    max(r["S_nats"] for r in rec["init_seed_results"]) - min(r["S_nats"] for r in rec["init_seed_results"])
                    for rec in per_sample
                )),
                "init_seed_mean_S": init_means,
                "init_seed_mean_S_std": float(np.std(init_means)),
                "all_cluster_converged": bool(all(
                    r["kmeans_modality1"]["converged"] and r["kmeans_modality2"]["converged"]
                    for rec in per_sample for r in rec["init_seed_results"]
                )),
                "accuracy_modality1_A_mean_min_max": [
                    float(np.mean([r["kmeans_modality1"]["accuracy_vs_latent_A"] for rec in per_sample for r in rec["init_seed_results"]])),
                    float(np.min([r["kmeans_modality1"]["accuracy_vs_latent_A"] for rec in per_sample for r in rec["init_seed_results"]])),
                    float(np.max([r["kmeans_modality1"]["accuracy_vs_latent_A"] for rec in per_sample for r in rec["init_seed_results"]])),
                ],
                "accuracy_modality1_Aprime_mean_min_max": [
                    float(np.mean([r["kmeans_modality1"]["accuracy_vs_latent_Aprime"] for rec in per_sample for r in rec["init_seed_results"]])),
                    float(np.min([r["kmeans_modality1"]["accuracy_vs_latent_Aprime"] for rec in per_sample for r in rec["init_seed_results"]])),
                    float(np.max([r["kmeans_modality1"]["accuracy_vs_latent_Aprime"] for rec in per_sample for r in rec["init_seed_results"]])),
                ],
                "known_state_S_means": {
                    p: float(np.mean([rec["known_state_baselines"][p]["components"] for rec in per_sample])) for p in ("coarse_mapA_2x2", "coarse_mapAprime_2x2")
                },
            }
            clustering_results[str(N)]["stats"] = cluster_stats

        # 5) Solver-error and negative-component summary across all runs.
        all_runs = list(run_results.values())
        ecos_statuses: dict[str, int] = {}
        clar_statuses: dict[str, int] = {}
        accepted_counts: dict[str, int] = {}
        both_opt_diffs = []
        constraints_max = 0.0
        identity_max = 0.0
        negative_entries = []
        for ctx, run in run_results.items():
            ecos_statuses[str(run["solver_ecos"].get("status"))] = ecos_statuses.get(str(run["solver_ecos"].get("status")), 0) + 1
            clar_statuses[str(run["solver_clarabel"].get("status"))] = clar_statuses.get(str(run["solver_clarabel"].get("status")), 0) + 1
            accepted_counts[str(run["accepted_solver"])] = accepted_counts.get(str(run["accepted_solver"]), 0) + 1
            if run["solver_crosscheck"].get("both_optimal_and_constraints_ok"):
                both_opt_diffs.append(float(run["solver_crosscheck"]["max_abs_diff"]))
            for sname in ("solver_ecos", "solver_clarabel"):
                cons = run[sname].get("constraints") or {}
                for key in ("sum_error", "x1_y_marginal_max_abs_error", "x2_y_marginal_max_abs_error"):
                    if key in cons:
                        constraints_max = max(constraints_max, float(cons[key]))
            identity_max = max(identity_max, float(run["components"]["identity_error_nats"]))
            for c in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats"):
                if float(run["components"][c]) < 0.0:
                    negative_entries.append({"context": ctx, "component": c, "value_nats": float(run["components"][c])})
        solver_summary = {
            "n_runs": len(all_runs),
            "ecos_status_counts": ecos_statuses,
            "clarabel_status_counts": clar_statuses,
            "accepted_solver_counts": accepted_counts,
            "n_both_optimal_crosschecked": len(both_opt_diffs),
            "max_abs_ecos_minus_clarabel_component_or_objective_diff_nats": float(max(both_opt_diffs) if both_opt_diffs else 0.0),
            "solver_agreement_tolerance_nats": common.P2_PID_SOLVER_AGREEMENT_TOL,
            "max_constraint_residual": float(constraints_max),
            "max_component_identity_error_nats": float(identity_max),
            "negative_component_entries": negative_entries,
            "negative_component_count": len(negative_entries),
            "negative_components_preserved": True,
            "scs_invoked": False,
        }
        if solver_summary["max_abs_ecos_minus_clarabel_component_or_objective_diff_nats"] > common.P2_PID_SOLVER_AGREEMENT_TOL:
            raise RuntimeError("Solver crosscheck exceeded tolerance")
        if both_opt_diffs and max(both_opt_diffs) > common.P2_PID_SOLVER_AGREEMENT_TOL:
            raise RuntimeError("Solver component/objective disagreement exceeded tolerance")

        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        if args.private_out.exists() or args.private_npz.exists() or args.private_clustering_npz.exists():
            raise FileExistsError("Refusing to overwrite existing PID sensitivity private outputs")
        args.private_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.private_npz, **arrays_store)
        np.savez(args.private_clustering_npz, **clustering_private)
        npz_sha = common.sha256_file(args.private_npz)
        cluster_npz_sha = common.sha256_file(args.private_clustering_npz)
        historical_after = common.verify_historical_baseline_preserved()
        if historical_after != historical_before:
            raise RuntimeError("Historical baseline hashes changed during P2")
        private = {
            "schema_version": "paper_a_a2p_pid_sensitivity_private_v1",
            "status": "A2P_SYNTHETIC_PID_SENSITIVITY_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A2P_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "historical_e1c_pid_implementation_sha256": common.EXPECTED_E1C_CODE_HASHES[e1c_pid_rel],
            "historical_e1c_estimates_preserved": True,
            "historical_e1c_e1b_receipt_and_code_hashes": historical_before,
            "no_real_data_used": True,
            "no_discretization_tuning_on_predictive_outcomes": True,
            "protocol": {
                "epsilon": common.P2_EPSILON,
                "sample_sizes": list(common.P2_SAMPLE_SIZES),
                "seeds": list(common.P2_SEEDS),
                "populations": list(common.P2_POPULATIONS),
                "cluster_sizes": list(common.P2_CLUSTER_SIZES),
                "cluster_sample_seeds": list(common.P2_CLUSTER_SAMPLE_SEEDS),
                "cluster_init_seeds": list(common.P2_CLUSTER_INIT_SEEDS),
                "cluster_k": common.P2_CLUSTER_K,
                "cluster_sigma": common.P2_CLUSTER_SIGMA,
                "cluster_max_iter": common.P2_CLUSTER_MAX_ITER,
                "cluster_tol": common.P2_CLUSTER_TOL,
                "cluster_centers": common.P2_CLUSTER_CENTERS.tolist(),
                "kmeans_init_seed_base": common.P2_KMEANS_INIT_SEED_BASE,
                "cluster_sample_seed_base": common.P2_CLUSTER_SAMPLE_SEED_BASE,
                "finite_sample_latent_draw": "one iid fine P_fine draw per (N,seed) using np.random.default_rng(seed).choice(32,size=N,p=P_fine.flatten()); mapped counts to fine/mapA/mapAprime",
                "solver_policy": "reuse E1C official PID explicit ECOS primary max_iters=10000 and CLARABEL crosscheck/fallback; never SCS; at least one optimal accepted; both optimal crosscheck <=1e-4; constraints/identity tolerances as frozen",
            },
            "populations_exact_definition": {
                "fine_4x4": populations["fine_4x4"].tolist(),
                "coarse_mapA_2x2": populations["coarse_mapA_2x2"].tolist(),
                "coarse_mapAprime_2x2": populations["coarse_mapAprime_2x2"].tolist(),
                "latent_semantics": "A,B iid uniform; E1,E2 iid Bernoulli(epsilon); A'=A xor E1; B'=B xor E2; Y=A xor B; fine states z1=2*A+A', z2=2*B+B'; mapA=floor(z/2), mapAprime=z mod 2",
            },
            "controls": {name: _compact_pid(res) for name, res in controls.items()},
            "control_reference_comparison": control_comparison,
            "exact_population_results": {p: _compact_pid(exact_results[p]) for p in common.P2_POPULATIONS},
            "discretization_induced_changes": discretization_changes,
            "finite_sample_results": finite_results,
            "finite_sample_stats": finite_stats,
            "clustering_results": clustering_results,
            "solver_error_summary": solver_summary,
            "all_run_results": run_results,
            "pid_solutions_private_npz_sha256": npz_sha,
            "clustering_private_npz_sha256": cluster_npz_sha,
            "finite_sample_private_npz_sha256": npz_sha,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(common.json_safe(private), indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a2p_pid_sensitivity_receipt_v1",
            "status": "A2P_SYNTHETIC_PID_SENSITIVITY_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": private["freeze_receipt_sha256"],
            "freeze_contract_sha256": private["freeze_contract_sha256"],
            "historical_e1c_pid_implementation_sha256": private["historical_e1c_pid_implementation_sha256"],
            "historical_e1c_estimates_preserved": True,
            "no_real_data_used": True,
            "no_discretization_tuning_on_predictive_outcomes": True,
            "protocol": private["protocol"],
            "populations_exact_definition": private["populations_exact_definition"],
            "controls": private["controls"],
            "control_reference_comparison": control_comparison,
            "exact_population_results": private["exact_population_results"],
            "discretization_induced_changes": discretization_changes,
            "finite_sample_results": finite_results,
            "finite_sample_stats": finite_stats,
            "clustering_results": clustering_results,
            "solver_error_summary": solver_summary,
            "all_run_results": run_results,
            "private_results_sha256": common.sha256_file(args.private_out),
            "private_solutions_npz_sha256": npz_sha,
            "private_clustering_npz_sha256": cluster_npz_sha,
            "private_artifact_namespace": "acmmm-data/paper_a-a2p/pid_sensitivity_v1",
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing PID sensitivity public receipt")
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log_path = common.write_versioned_log(
            log_root,
            "a2p_pid_sensitivity_formal_run",
            json.dumps({
                "status": public["status"],
                "n_runs": solver_summary["n_runs"],
                "control_reference_ok": control_comparison["all_control_reference_checks_ok"],
                "exact_S_nats": {p: exact_comp[p]["S_nats"] for p in common.P2_POPULATIONS},
                "discretization_S_changes": {k: v["S_nats"] for k, v in discretization_changes.items()},
                "solver_max_crosscheck_diff": solver_summary["max_abs_ecos_minus_clarabel_component_or_objective_diff_nats"],
                "negative_component_count": solver_summary["negative_component_count"],
                "public_receipt_sha256": common.sha256_file(args.public_receipt),
                "private_results_sha256": public["private_results_sha256"],
                "cpu_seconds_self": cpu_self,
                "wall_seconds": wall,
            }, indent=2),
        )
        print(json.dumps({
            "status": public["status"],
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "n_runs": solver_summary["n_runs"],
            "control_reference_ok": control_comparison["all_control_reference_checks_ok"],
            "exact_S_nats": {p: exact_comp[p]["S_nats"] for p in common.P2_POPULATIONS},
            "solver_max_crosscheck_diff": solver_summary["max_abs_ecos_minus_clarabel_component_or_objective_diff_nats"],
            "log": str(log_path),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "a2p_pid_sensitivity_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
