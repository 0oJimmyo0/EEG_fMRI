#!/usr/bin/env python3
"""ICME-R13B Tasks 2 & 3: ds003768 prospective primary (B270) & B180 sensitivity.

STRICT PRE-OUTCOME GATE: Requires R13B_FREEZE_COMMIT_RECEIPT.json with verified
remote_matches_local=true before opening any real target array.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r13b_common as c  # noqa: E402

METRIC_KEYS = (
    "nmse", "raw_mse", "bias_mean", "bias_sq_nmse", "scale_nmse", "corr_nmse",
    "pred_var_over_ref", "target_var_over_ref", "var_ratio_pred_over_target",
    "pearson_r", "r2_eval", "cal_slope_y_on_p", "cal_intercept_y_on_p",
    "shrinkage_slope_p_on_y", "closure_abs",
)
ARMS_ALL = ("A", "H", "C", "R100", "zero", "train_mean")
FIT_ARMS = ("N3", "N6", "N9")
M_IDX = {k: i for i, k in enumerate(METRIC_KEYS)}

# Shared read-only worker globals (populated by initializer for fork/spawn safety)
_WORKER_STATE: dict[str, Any] = {}


def _init_worker(state_bundle: dict[str, Any]) -> None:
    global _WORKER_STATE
    _WORKER_STATE = state_bundle


def _run_one_rep_condition(task: dict[str, Any]) -> dict[str, Any]:
    """Run one (budget, condition, rep) across all 10 universes x 12 draws x 3 N-arms."""
    t0 = time.time()
    budget = task["budget"]
    cond = task["condition"]
    rep = task["rep"]
    shift_mode = task["shift_mode"]  # none | eval_only | full_refit | mismatch
    shift_k = int(task["shift_k"])
    B_int = 270 if budget == "B270" else 180

    st = _WORKER_STATE
    rdict = st["rdict"]
    universes = st["universes"]
    eval_pids = st["eval_pids"]
    targets = st["targets"]
    ref_vars = st["ref_vars"]
    grid_ext = st["grid_ext"]
    rho_c = st["rho_c"]
    fixed_alpha = st["fixed_alpha"]
    mismatch_map = st["mismatch_map"] if shift_mode == "mismatch" else None

    feats_raw = c.load_features_for_rep("ds003768", rdict, rep, budget)
    if shift_mode == "eval_only":
        train_X = feats_raw
        eval_X = {pid: c.cyclic_temporal_shift(feats_raw[pid], shift_k) for pid in eval_pids}
    elif shift_mode == "full_refit":
        train_X = {pid: c.cyclic_temporal_shift(x, shift_k) for pid, x in feats_raw.items()}
        eval_X = {pid: train_X[pid] for pid in eval_pids}
    else:
        train_X = feats_raw
        eval_X = {pid: feats_raw[pid] for pid in eval_pids}

    eval_Y = {pid: targets[pid] for pid in eval_pids}
    n_u = len(universes)
    n_e = len(eval_pids)
    # Accumulate per (universe, n_arm, readout, eval_idx, metric)
    # Shape: (n_u, 3, 6, n_e, n_metrics)
    metrics_arr = np.zeros((n_u, 3, len(ARMS_ALL), n_e, len(METRIC_KEYS)), dtype=np.float64)
    # Track selected alpha_norm and achieved df per (n_arm, readout) across all u*d
    alpha_vals = np.zeros((3, len(ARMS_ALL), n_u * 12), dtype=np.float64)
    df_vals = np.zeros((3, len(ARMS_ALL), n_u * 12), dtype=np.float64)
    max_closure = 0.0

    for ui, univ in enumerate(universes):
        rv = ref_vars[ui]
        n_draws = len(univ["draws"])
        u_acc = np.zeros((3, len(ARMS_ALL), n_e, len(METRIC_KEYS)), dtype=np.float64)
        for di, draw in enumerate(univ["draws"]):
            ud_idx = ui * n_draws + di
            for ni, n_arm in enumerate(FIT_ARMS):
                spec = draw["arms"][n_arm]
                segs: dict[int, dict[str, Any]] = {}
                for slot, (pid, sinfo) in enumerate(sorted(spec["segments"].items())):
                    off = int(sinfo["offset_in_support"])
                    ln = int(sinfo["length"])
                    segs[slot] = {
                        "alias": rdict["alias_by_pid"][pid],
                        "x": train_X[pid][off : off + ln],
                        "y": targets[pid][off : off + ln],
                        "length": ln,
                    }
                res, meta = c.fit_and_eval_alloc_core(
                    segs, spec["inner_folds"], B_int, eval_X, eval_Y, eval_pids, rv,
                    grid_ext, rho_c=rho_c, fixed_alpha=fixed_alpha, arms=ARMS_ALL,
                    mismatch_map=mismatch_map,
                )
                for ai, arm in enumerate(ARMS_ALL):
                    alpha_vals[ni, ai, ud_idx] = meta[arm]["alpha_norm"]
                    df_vals[ni, ai, ud_idx] = meta[arm]["achieved_df"]
                    for ei, pid in enumerate(eval_pids):
                        md = res[arm][pid]
                        if md["closure_abs"] > max_closure:
                            max_closure = md["closure_abs"]
                        for mi, mk in enumerate(METRIC_KEYS):
                            u_acc[ni, ai, ei, mi] += md[mk]
        metrics_arr[ui] = u_acc / float(n_draws)

    # Participant-level average across universes (n_u=10)
    # Shape: (3, 6, n_e, n_metrics)
    part_metrics = metrics_arr.mean(axis=0)
    # Save checkpoint atomically
    ckpt = pathlib.Path(task["ckpt_path"])
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        part_metrics=part_metrics,
        alpha_vals=alpha_vals,
        df_vals=df_vals,
        max_closure=np.array([max_closure], dtype=np.float64),
    )
    os.chmod(tmp, 0o600)
    os.replace(tmp, ckpt)
    return {
        "budget": budget,
        "condition": cond,
        "rep": rep,
        "max_closure": float(max_closure),
        "wall_s": round(time.time() - t0, 2),
        "reused": False,
    }


def _summarize_budget(
    budget: str,
    cond_data: dict[str, dict[str, dict[str, np.ndarray]]],
    eval_pids: list[str],
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute primary D, Holm secondaries, J_F1/J_F2, nulls, mechanism tables."""
    nmse_i = M_IDX["nmse"]
    n3_i, n6_i, n9_i = 0, 1, 2
    arm_idx = {a: i for i, a in enumerate(ARMS_ALL)}
    b_replicates = int(cfg["inference"]["bootstrap_replicates"])
    b_seed = int(cfg["inference"]["bootstrap_seed"])
    alpha = float(cfg["inference"]["alpha"])

    def G_vec(cond: str, rep: str, arm: str) -> np.ndarray:
        pm = cond_data[cond][rep]["part_metrics"]
        ai = arm_idx[arm]
        return pm[n3_i, ai, :, nmse_i] - pm[n9_i, ai, :, nmse_i]

    def G_n3_n6_vec(cond: str, rep: str, arm: str) -> np.ndarray:
        pm = cond_data[cond][rep]["part_metrics"]
        ai = arm_idx[arm]
        return pm[n3_i, ai, :, nmse_i] - pm[n6_i, ai, :, nmse_i]

    # Seed-averaged random encoders within participant first
    def R_mean_G(cond: str, arch: str, arm: str) -> np.ndarray:
        mats = [G_vec(cond, f"{arch}_seed{s}", arm) for s in cfg["representations"]["random_seeds"]]
        return np.mean(mats, axis=0)

    def summarize(vec: np.ndarray) -> dict[str, Any]:
        return c.summarize_participant_contrast(vec, bootstrap_replicates=b_replicates, bootstrap_seed=b_seed, alpha=alpha)

    orig = "orig"
    # Primary contrast D = I_A(F1-C1) - I_C(F1-C1)
    I_A_F1_C1 = G_vec(orig, "F1", "A") - G_vec(orig, "C1", "A")
    I_C_F1_C1 = G_vec(orig, "F1", "C") - G_vec(orig, "C1", "C")
    D_F1_C1 = I_A_F1_C1 - I_C_F1_C1

    # Six Holm-adjusted secondary contrasts
    sec_vecs = {
        "I_A_F1_vs_C1": I_A_F1_C1,
        "I_C_F1_vs_C1": I_C_F1_C1,
        "I_A_F2_vs_C1": G_vec(orig, "F2", "A") - G_vec(orig, "C1", "A"),
        "I_A_F1_vs_C2": G_vec(orig, "F1", "A") - G_vec(orig, "C2", "A"),
        "J_A_F1_vs_R1_mean": G_vec(orig, "F1", "A") - R_mean_G(orig, "R1", "A"),
        "J_A_F2_vs_R2_mean": G_vec(orig, "F2", "A") - R_mean_G(orig, "R2", "A"),
    }
    sec_stats = {k: summarize(v) for k, v in sec_vecs.items()}
    holm_p = c.holm_adjust({k: sec_stats[k]["t_p_two_sided"] for k in sec_stats})
    for k in sec_stats:
        sec_stats[k]["holm_p_two_sided"] = holm_p[k]

    # Seed-level LOO stability for J_A_F1 and J_A_F2
    j_seed_details = {}
    for arch, target_rep in [("R1", "F1"), ("R2", "F2")]:
        seeds = cfg["representations"]["random_seeds"]
        per_seed = {str(s): float(np.mean(G_vec(orig, target_rep, "A") - G_vec(orig, f"{arch}_seed{s}", "A"))) for s in seeds}
        per_seed_C = {str(s): float(np.mean(G_vec(orig, target_rep, "C") - G_vec(orig, f"{arch}_seed{s}", "C"))) for s in seeds}
        j_seed_details[f"{target_rep}_vs_{arch}"] = {"arm_A_mean_by_seed": per_seed, "arm_C_mean_by_seed": per_seed_C}

    # Additional descriptive comparisons (all arms: A, H, C, R100)
    desc_contrasts = {}
    for arm in ("A", "H", "C", "R100"):
        desc_contrasts[f"I_{arm}_F1_vs_C1"] = summarize(G_vec(orig, "F1", arm) - G_vec(orig, "C1", arm))
        desc_contrasts[f"I_{arm}_F2_vs_C1"] = summarize(G_vec(orig, "F2", arm) - G_vec(orig, "C1", arm))
        desc_contrasts[f"I_{arm}_F1_vs_C2"] = summarize(G_vec(orig, "F1", arm) - G_vec(orig, "C2", arm))
        desc_contrasts[f"I_{arm}_F2_vs_C2"] = summarize(G_vec(orig, "F2", arm) - G_vec(orig, "C2", arm))
        desc_contrasts[f"I_{arm}_C2_vs_C1"] = summarize(G_vec(orig, "C2", arm) - G_vec(orig, "C1", arm))
        desc_contrasts[f"J_{arm}_F1_vs_R1_mean"] = summarize(G_vec(orig, "F1", arm) - R_mean_G(orig, "R1", arm))
        desc_contrasts[f"J_{arm}_F2_vs_R2_mean"] = summarize(G_vec(orig, "F2", arm) - R_mean_G(orig, "R2", arm))
        desc_contrasts[f"D_A_minus_{arm}_F1_vs_C1"] = summarize(I_A_F1_C1 - (G_vec(orig, "F1", arm) - G_vec(orig, "C1", arm)))
    # N3 - N6 descriptive gains
    desc_contrasts["I_A_F1_vs_C1_N3_minus_N6"] = summarize(G_n3_n6_vec(orig, "F1", "A") - G_n3_n6_vec(orig, "C1", "A"))
    desc_contrasts["I_C_F1_vs_C1_N3_minus_N6"] = summarize(G_n3_n6_vec(orig, "F1", "C") - G_n3_n6_vec(orig, "C1", "C"))
    # D for F2 vs C1, F1 vs C2, F2 vs C2, C2 vs C1, and pretrained J
    desc_contrasts["D_A_minus_C_F2_vs_C1"] = summarize((G_vec(orig, "F2", "A") - G_vec(orig, "C1", "A")) - (G_vec(orig, "F2", "C") - G_vec(orig, "C1", "C")))
    desc_contrasts["D_A_minus_C_F1_vs_C2"] = summarize((G_vec(orig, "F1", "A") - G_vec(orig, "C2", "A")) - (G_vec(orig, "F1", "C") - G_vec(orig, "C2", "C")))
    desc_contrasts["D_A_minus_C_F2_vs_C2"] = summarize((G_vec(orig, "F2", "A") - G_vec(orig, "C2", "A")) - (G_vec(orig, "F2", "C") - G_vec(orig, "C2", "C")))
    desc_contrasts["D_A_minus_C_C2_vs_C1"] = summarize((G_vec(orig, "C2", "A") - G_vec(orig, "C1", "A")) - (G_vec(orig, "C2", "C") - G_vec(orig, "C1", "C")))
    desc_contrasts["D_A_minus_C_J_F1_vs_R1"] = summarize((G_vec(orig, "F1", "A") - R_mean_G(orig, "R1", "A")) - (G_vec(orig, "F1", "C") - R_mean_G(orig, "R1", "C")))
    desc_contrasts["D_A_minus_C_J_F2_vs_R2"] = summarize((G_vec(orig, "F2", "A") - R_mean_G(orig, "R2", "A")) - (G_vec(orig, "F2", "C") - R_mean_G(orig, "R2", "C")))

    # Controls summary (eval-only shifts, full refits, participant mismatch)
    controls_summary = {}
    for cond in sorted(cond_data.keys()):
        if cond == orig:
            continue
        i_a = G_vec(cond, "F1", "A") - G_vec(cond, "C1", "A")
        i_c = G_vec(cond, "F1", "C") - G_vec(cond, "C1", "C")
        d_c = i_a - i_c
        controls_summary[cond] = {
            "D_A_minus_C_F1_vs_C1": summarize(d_c),
            "I_A_F1_vs_C1": summarize(i_a),
            "I_C_F1_vs_C1": summarize(i_c),
            "I_A_F2_vs_C1": summarize(G_vec(cond, "F2", "A") - G_vec(cond, "C1", "A")),
            "I_C_F2_vs_C1": summarize(G_vec(cond, "F2", "C") - G_vec(cond, "C1", "C")),
            "pred_var_over_ref_F1_A_N3": float(np.mean(cond_data[cond]["F1"]["part_metrics"][n3_i, arm_idx["A"], :, M_IDX["pred_var_over_ref"]])),
            "pred_var_over_ref_F1_C_N3": float(np.mean(cond_data[cond]["F1"]["part_metrics"][n3_i, arm_idx["C"], :, M_IDX["pred_var_over_ref"]])),
            "pearson_r_F1_A_N3": float(np.mean(cond_data[cond]["F1"]["part_metrics"][n3_i, arm_idx["A"], :, M_IDX["pearson_r"]])),
            "pearson_r_F1_C_N3": float(np.mean(cond_data[cond]["F1"]["part_metrics"][n3_i, arm_idx["C"], :, M_IDX["pearson_r"]])),
            "nmse_F1_A_N3": float(np.mean(cond_data[cond]["F1"]["part_metrics"][n3_i, arm_idx["A"], :, nmse_i])),
            "nmse_F1_C_N3": float(np.mean(cond_data[cond]["F1"]["part_metrics"][n3_i, arm_idx["C"], :, nmse_i])),
            "nmse_C1_A_N3": float(np.mean(cond_data[cond]["C1"]["part_metrics"][n3_i, arm_idx["A"], :, nmse_i])),
            "nmse_C1_C_N3": float(np.mean(cond_data[cond]["C1"]["part_metrics"][n3_i, arm_idx["C"], :, nmse_i])),
        }

    # Build flat aggregate CSV rows across all (condition, rep, n_arm, readout)
    csv_rows: list[dict[str, Any]] = []
    for cond in sorted(cond_data.keys()):
        for rep in sorted(cond_data[cond].keys()):
            d = cond_data[cond][rep]
            pm = d["part_metrics"]
            av = d["alpha_vals"]
            dv = d["df_vals"]
            for ni, n_arm in enumerate(FIT_ARMS):
                for ai, arm in enumerate(ARMS_ALL):
                    row: dict[str, Any] = {
                        "dataset": "ds003768",
                        "budget": budget,
                        "condition": cond,
                        "rep": rep,
                        "n_arm": n_arm,
                        "readout": arm,
                        "n_eval": len(eval_pids),
                    }
                    for mi, mk in enumerate(METRIC_KEYS):
                        vals = pm[ni, ai, :, mi]
                        row[f"{mk}_mean"] = float(np.mean(vals))
                        row[f"{mk}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    # Paired diffs vs zero and train_mean nulls (NMSE)
                    if arm not in ("zero", "train_mean"):
                        diff_z = pm[ni, ai, :, nmse_i] - pm[ni, arm_idx["zero"], :, nmse_i]
                        diff_m = pm[ni, ai, :, nmse_i] - pm[ni, arm_idx["train_mean"], :, nmse_i]
                        row["nmse_minus_zero_mean"] = float(np.mean(diff_z))
                        row["nmse_minus_train_mean_mean"] = float(np.mean(diff_m))
                        a_arr = av[ni, ai]
                        d_arr = dv[ni, ai]
                        row["alpha_norm_median"] = float(np.median(a_arr))
                        row["alpha_norm_min"] = float(np.min(a_arr))
                        row["alpha_norm_max"] = float(np.max(a_arr))
                        row["achieved_df_mean"] = float(np.mean(d_arr))
                        row["achieved_df_sd"] = float(np.std(d_arr, ddof=0))
                    else:
                        row["nmse_minus_zero_mean"] = 0.0 if arm == "zero" else float(np.mean(pm[ni, ai, :, nmse_i] - pm[ni, arm_idx["zero"], :, nmse_i]))
                        row["nmse_minus_train_mean_mean"] = 0.0 if arm == "train_mean" else float(np.mean(pm[ni, ai, :, nmse_i] - pm[ni, arm_idx["train_mean"], :, nmse_i]))
                        row["alpha_norm_median"] = ""
                        row["alpha_norm_min"] = ""
                        row["alpha_norm_max"] = ""
                        row["achieved_df_mean"] = 0.0
                        row["achieved_df_sd"] = 0.0
                    csv_rows.append(row)

    # Energy/alignment decomposition of I_A and I_C for F1 vs C1 (N3 - N9)
    decomp_I = {}
    for arm in ("A", "H", "C", "R100"):
        ai = arm_idx[arm]
        d_item = {}
        for comp in ("nmse", "bias_sq_nmse", "scale_nmse", "corr_nmse", "pred_var_over_ref", "pearson_r"):
            ci = M_IDX[comp]
            g_f1 = cond_data[orig]["F1"]["part_metrics"][n3_i, ai, :, ci] - cond_data[orig]["F1"]["part_metrics"][n9_i, ai, :, ci]
            g_c1 = cond_data[orig]["C1"]["part_metrics"][n3_i, ai, :, ci] - cond_data[orig]["C1"]["part_metrics"][n9_i, ai, :, ci]
            d_item[f"G_F1_{comp}_mean"] = float(np.mean(g_f1))
            d_item[f"G_C1_{comp}_mean"] = float(np.mean(g_c1))
            d_item[f"I_F1_vs_C1_{comp}_mean"] = float(np.mean(g_f1 - g_c1))
        decomp_I[arm] = d_item

    summary = {
        "schema": "icme-r13b-ds003768-summary-v1",
        "created_utc": c.utc(),
        "dataset": "ds003768",
        "budget": budget,
        "role": "prospective_primary" if budget == "B270" else "sensitivity_partially_overlapping_allocations",
        "n_train": 10,
        "n_eval": len(eval_pids),
        "primary_contrast_D_A_minus_C_F1_vs_C1": summarize(D_F1_C1),
        "holm_secondary_family": sec_stats,
        "random_seed_details": j_seed_details,
        "descriptive_contrasts": desc_contrasts,
        "interaction_decomposition_F1_vs_C1": decomp_I,
        "controls_summary": controls_summary,
        "readout_sign_reversal_F1_vs_C1_A_vs_C": bool(
            (np.mean(I_A_F1_C1) < 0 < np.mean(I_C_F1_C1)) or (np.mean(I_C_F1_C1) < 0 < np.mean(I_A_F1_C1))
        ),
        "r12g_interface_status": c.R12GDiagnosticInterface.status,
    }
    return summary, csv_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budgets", nargs="+", default=["B270", "B180"])
    args = ap.parse_args()

    t_start = time.time()
    freeze_commit = c.require_freeze_commit_receipt()
    cfg = c.load_cfg()
    roles, alloc = c.load_roles_and_allocations()
    rdict = roles["ds003768"]
    eval_pids = sorted(rdict["untouched_eval_ids"])
    mismatch_map = c.participant_mismatch_map(eval_pids)

    # First real target access (logged per participant with freeze commit hash)
    targets = c.load_targets_support("ds003768", rdict, "B270", pathlib.Path(__file__).name)
    out_dir = HERE / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    priv_dir = c.PRIV_R13B / "ds003768"
    priv_dir.mkdir(parents=True, exist_ok=True)

    run_meta = {
        "freeze_commit": freeze_commit,
        "workers": args.workers,
        "budgets": {},
    }
    for budget in args.budgets:
        if budget not in ("B270", "B180"):
            raise ValueError(f"Unauthorized ds003768 budget: {budget} (no B360 expansion!)")
        # Strictly slice B180 targets from B270 targets using locked support indices
        if budget == "B180":
            b_targets = {}
            for pid in sorted(rdict["train_core_ids"] + eval_pids):
                p_idx = list(rdict["support_indices_B270"][pid])
                s_idx = list(rdict["support_indices_B180"][pid])
                pos = [p_idx.index(x) for x in s_idx]
                b_targets[pid] = targets[pid][pos].copy()
        else:
            b_targets = targets

        universes = alloc["ds003768"][budget]["universes"]
        ref_vars = []
        for u in universes:
            core_pids = sorted(u["point_to_participant"].values())
            joined = np.concatenate([b_targets[pid] for pid in core_pids], axis=0)
            rv = joined.var(axis=0, ddof=0)
            if not np.isfinite(rv).all() or np.any(rv <= 1e-12):
                raise RuntimeError(f"INVALID_REF_VAR: ds003768 {budget}")
            ref_vars.append(rv)

        shifts = cfg["datasets"]["ds003768"]["cyclic_shifts_frames"][budget]
        conds = [("orig", "none", 0, cfg["representations"]["all_14"])]
        for k in shifts:
            conds.append((f"eval_shift_k{k}", "eval_only", k, cfg["representations"]["core"]))
            conds.append((f"full_shift_k{k}", "full_refit", k, cfg["representations"]["core"]))
        conds.append(("mismatch_derange", "mismatch", 0, cfg["representations"]["core"]))

        tasks = []
        reused = 0
        for cond, smode, sk, reps in conds:
            for rep in reps:
                ckpt = priv_dir / "checkpoints" / budget / cond / f"{rep}.npz"
                if ckpt.exists():
                    reused += 1
                else:
                    tasks.append({
                        "budget": budget,
                        "condition": cond,
                        "rep": rep,
                        "shift_mode": smode,
                        "shift_k": sk,
                        "ckpt_path": str(ckpt),
                    })
        print(f"[ds003768 {budget}] total_tasks={len(tasks)+reused}, pending={len(tasks)}, reused={reused}, workers={args.workers}", flush=True)

        state_bundle = {
            "rdict": rdict,
            "universes": universes,
            "eval_pids": eval_pids,
            "targets": b_targets,
            "ref_vars": ref_vars,
            "grid_ext": cfg["readouts"]["alpha_grid_extended"],
            "rho_c": float(cfg["readouts"]["arm_c_rho"]),
            "fixed_alpha": float(cfg["readouts"]["fixed_normalized_ridge_alpha"]),
            "mismatch_map": mismatch_map,
        }
        max_closure_global = 0.0
        task_logs = []
        if tasks:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(state_bundle,)) as ex:
                futs = [ex.submit(_run_one_rep_condition, t) for t in tasks]
                for done_i, fut in enumerate(as_completed(futs), 1):
                    r = fut.result()
                    task_logs.append(r)
                    max_closure_global = max(max_closure_global, r["max_closure"])
                    if done_i % 5 == 0 or done_i == len(tasks):
                        print(f"  [ds003768 {budget}] {done_i}/{len(tasks)} done (last={r['condition']}/{r['rep']} {r['wall_s']}s, max_cl={max_closure_global:.2e})", flush=True)

        # Load all checkpoints and aggregate
        cond_data: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        for cond, _, _, reps in conds:
            cond_data[cond] = {}
            for rep in reps:
                ckpt = priv_dir / "checkpoints" / budget / cond / f"{rep}.npz"
                with np.load(ckpt) as z:
                    cl = float(z["max_closure"][0])
                    max_closure_global = max(max_closure_global, cl)
                    cond_data[cond][rep] = {
                        "part_metrics": np.asarray(z["part_metrics"], dtype=np.float64),
                        "alpha_vals": np.asarray(z["alpha_vals"], dtype=np.float64),
                        "df_vals": np.asarray(z["df_vals"], dtype=np.float64),
                    }

        summary, csv_rows = _summarize_budget(budget, cond_data, eval_pids, cfg)
        summary["max_closure_abs_global"] = max_closure_global
        summary["freeze_commit"] = freeze_commit
        c.write_json(out_dir / f"ds003768_{budget}_summary.json", summary)

        csv_path = out_dir / f"ds003768_{budget}_metrics.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

        p_d = summary["primary_contrast_D_A_minus_C_F1_vs_C1"]
        print(f"DONE ds003768 {budget}: D={p_d['mean']:.6f} (95% t-CI [{p_d['t_ci95_low']:.6f}, {p_d['t_ci95_high']:.6f}], t={p_d['t_stat']:.3f}, p={p_d['t_p_two_sided']:.4g}, sf_p={p_d['signflip_p_two_sided']:.4g}), max_cl={max_closure_global:.2e}", flush=True)
        run_meta["budgets"][budget] = {
            "total_rep_conditions": len(tasks) + reused,
            "max_closure_abs": max_closure_global,
            "tasks_run": len(tasks),
            "tasks_reused": reused,
        }

    run_meta["wall_s"] = round(time.time() - t_start, 2)
    run_meta["completed_utc"] = c.utc()
    c.write_json(priv_dir / "run_meta_private.json", run_meta, private=True)
    print(f"DS003768_ALL_DONE wall_s={run_meta['wall_s']}", flush=True)


if __name__ == "__main__":
    main()
