#!/usr/bin/env python3
"""ICME-R13B Task 4: ds002725 exploratory extension (B360 & B180).

Strictly exploratory (n_eval=5, min exact two-sided sign-flip p = 0.0625).
Never pooled with ds003768. Canonical N6 deduplication enforced (2 unique N6 fits
averaged 0.5 each vs 20 unique N3 subsets averaged 1/20 each).
Includes leave-one-segment sensitivity (4x30 in B360, 2x30 in B180).
NO cross-participant stimulus-aligned or leave-one-complete-trial claims.
"""
from __future__ import annotations

import argparse
import csv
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
FIT_ARMS = ("N3", "N6")
M_IDX = {k: i for i, k in enumerate(METRIC_KEYS)}

_WORKER_STATE: dict[str, Any] = {}


def _init_worker(state_bundle: dict[str, Any]) -> None:
    global _WORKER_STATE
    _WORKER_STATE = state_bundle


def _run_one_rep_condition(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    budget = task["budget"]
    cond = task["condition"]
    rep = task["rep"]
    shift_mode = task["shift_mode"]  # none | eval_only | full_refit | mismatch | loso
    shift_k = int(task["shift_k"])
    loso_seg = int(task.get("loso_seg", -1))
    B_int = 360 if budget == "B360" else 180
    S_len = 120 if budget == "B360" else 60

    st = _WORKER_STATE
    rdict = st["rdict"]
    balloc = st["balloc"]
    eval_pids = st["eval_pids"]
    train_pids = st["train_pids"]
    targets = st["targets"]
    ref_var = st["ref_var"]
    grid_ext = st["grid_ext"]
    rho_c = st["rho_c"]
    fixed_alpha = st["fixed_alpha"]
    mismatch_map = st["mismatch_map"] if shift_mode == "mismatch" else None

    feats_raw = c.load_features_for_rep("ds002725", rdict, rep, budget)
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
    if shift_mode == "loso":
        # Leave-one-segment-out (drop 30-frame segment `loso_seg` from eval scoring only)
        keep_mask = np.ones(S_len, dtype=bool)
        keep_mask[loso_seg * 30 : (loso_seg + 1) * 30] = False
        eval_X = {pid: eval_X[pid][keep_mask] for pid in eval_pids}
        eval_Y = {pid: eval_Y[pid][keep_mask] for pid in eval_pids}

    n_e = len(eval_pids)
    draws = balloc["draws"]
    canon_n6 = balloc["canonical_n6_fits"]
    canon_keys = sorted(canon_n6.keys())
    assert len(draws) == 20 and len(canon_keys) == 2

    # 1. Fit & evaluate all 20 unique N3 subsets
    n3_acc = np.zeros((len(ARMS_ALL), n_e, len(METRIC_KEYS)), dtype=np.float64)
    n3_alpha = np.zeros((len(ARMS_ALL), len(draws)), dtype=np.float64)
    n3_df = np.zeros((len(ARMS_ALL), len(draws)), dtype=np.float64)
    max_closure = 0.0

    for di, draw in enumerate(draws):
        spec = draw["n3"]
        segs = {}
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
            segs, spec["inner_folds"], B_int, eval_X, eval_Y, eval_pids, ref_var,
            grid_ext, rho_c=rho_c, fixed_alpha=fixed_alpha, arms=ARMS_ALL,
            mismatch_map=mismatch_map,
        )
        for ai, arm in enumerate(ARMS_ALL):
            n3_alpha[ai, di] = meta[arm]["alpha_norm"]
            n3_df[ai, di] = meta[arm]["achieved_df"]
            for ei, pid in enumerate(eval_pids):
                md = res[arm][pid]
                if md["closure_abs"] > max_closure:
                    max_closure = md["closure_abs"]
                for mi, mk in enumerate(METRIC_KEYS):
                    n3_acc[ai, ei, mi] += md[mk]
    n3_mean = n3_acc / float(len(draws))

    # 2. Fit & evaluate each canonical N6 temporal block EXACTLY ONCE (deduplicated)
    n6_acc = np.zeros((len(ARMS_ALL), n_e, len(METRIC_KEYS)), dtype=np.float64)
    n6_alpha = np.zeros((len(ARMS_ALL), len(canon_keys)), dtype=np.float64)
    n6_df = np.zeros((len(ARMS_ALL), len(canon_keys)), dtype=np.float64)
    n6_blocks = np.zeros((len(canon_keys), len(ARMS_ALL), n_e, len(METRIC_KEYS)), dtype=np.float64)

    for bi, ck in enumerate(canon_keys):
        spec = canon_n6[ck]
        segs = {}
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
            segs, spec["inner_folds"], B_int, eval_X, eval_Y, eval_pids, ref_var,
            grid_ext, rho_c=rho_c, fixed_alpha=fixed_alpha, arms=ARMS_ALL,
            mismatch_map=mismatch_map,
        )
        for ai, arm in enumerate(ARMS_ALL):
            n6_alpha[ai, bi] = meta[arm]["alpha_norm"]
            n6_df[ai, bi] = meta[arm]["achieved_df"]
            for ei, pid in enumerate(eval_pids):
                md = res[arm][pid]
                if md["closure_abs"] > max_closure:
                    max_closure = md["closure_abs"]
                for mi, mk in enumerate(METRIC_KEYS):
                    v = md[mk]
                    n6_blocks[bi, ai, ei, mi] = v
                    n6_acc[ai, ei, mi] += v
    n6_mean = n6_acc / float(len(canon_keys))

    part_metrics = np.stack([n3_mean, n6_mean], axis=0)  # (2, 6, n_e, n_metrics)
    ckpt = pathlib.Path(task["ckpt_path"])
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        part_metrics=part_metrics,
        n6_blocks=n6_blocks,
        n3_alpha=n3_alpha,
        n3_df=n3_df,
        n6_alpha=n6_alpha,
        n6_df=n6_df,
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
    }


def _summarize_budget(
    budget: str,
    cond_data: dict[str, dict[str, dict[str, np.ndarray]]],
    eval_pids: list[str],
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    nmse_i = M_IDX["nmse"]
    n3_i, n6_i = 0, 1
    arm_idx = {a: i for i, a in enumerate(ARMS_ALL)}
    b_replicates = int(cfg["inference"]["bootstrap_replicates"])
    b_seed = int(cfg["inference"]["bootstrap_seed"])
    alpha = float(cfg["inference"]["alpha"])

    def G_vec(cond: str, rep: str, arm: str) -> np.ndarray:
        pm = cond_data[cond][rep]["part_metrics"]
        ai = arm_idx[arm]
        return pm[n3_i, ai, :, nmse_i] - pm[n6_i, ai, :, nmse_i]

    def R_mean_G(cond: str, arch: str, arm: str) -> np.ndarray:
        return np.mean([G_vec(cond, f"{arch}_seed{s}", arm) for s in cfg["representations"]["random_seeds"]], axis=0)

    def summarize(vec: np.ndarray) -> dict[str, Any]:
        return c.summarize_participant_contrast(vec, bootstrap_replicates=b_replicates, bootstrap_seed=b_seed, alpha=alpha)

    orig = "orig"
    contrasts = {}
    for arm in ("A", "H", "C", "R100"):
        contrasts[f"I_{arm}_F1_vs_C1"] = summarize(G_vec(orig, "F1", arm) - G_vec(orig, "C1", arm))
        contrasts[f"I_{arm}_F2_vs_C1"] = summarize(G_vec(orig, "F2", arm) - G_vec(orig, "C1", arm))
        contrasts[f"I_{arm}_F1_vs_C2"] = summarize(G_vec(orig, "F1", arm) - G_vec(orig, "C2", arm))
        contrasts[f"I_{arm}_F2_vs_C2"] = summarize(G_vec(orig, "F2", arm) - G_vec(orig, "C2", arm))
        contrasts[f"I_{arm}_C2_vs_C1"] = summarize(G_vec(orig, "C2", arm) - G_vec(orig, "C1", arm))
        contrasts[f"J_{arm}_F1_vs_R1_mean"] = summarize(G_vec(orig, "F1", arm) - R_mean_G(orig, "R1", arm))
        contrasts[f"J_{arm}_F2_vs_R2_mean"] = summarize(G_vec(orig, "F2", arm) - R_mean_G(orig, "R2", arm))
    contrasts["D_A_minus_C_F1_vs_C1"] = summarize(
        (G_vec(orig, "F1", "A") - G_vec(orig, "C1", "A")) - (G_vec(orig, "F1", "C") - G_vec(orig, "C1", "C"))
    )
    contrasts["D_A_minus_C_F2_vs_C1"] = summarize(
        (G_vec(orig, "F2", "A") - G_vec(orig, "C1", "A")) - (G_vec(orig, "F2", "C") - G_vec(orig, "C1", "C"))
    )

    controls_summary = {}
    for cond in sorted(cond_data.keys()):
        if cond == orig:
            continue
        ia = G_vec(cond, "F1", "A") - G_vec(cond, "C1", "A")
        ic = G_vec(cond, "F1", "C") - G_vec(cond, "C1", "C")
        controls_summary[cond] = {
            "D_A_minus_C_F1_vs_C1": summarize(ia - ic),
            "I_A_F1_vs_C1": summarize(ia),
            "I_C_F1_vs_C1": summarize(ic),
            "pred_var_over_ref_F1_A_N3": float(np.mean(cond_data[cond]["F1"]["part_metrics"][n3_i, arm_idx["A"], :, M_IDX["pred_var_over_ref"]])),
            "pred_var_over_ref_F1_C_N3": float(np.mean(cond_data[cond]["F1"]["part_metrics"][n3_i, arm_idx["C"], :, M_IDX["pred_var_over_ref"]])),
            "pearson_r_F1_A_N3": float(np.mean(cond_data[cond]["F1"]["part_metrics"][n3_i, arm_idx["A"], :, M_IDX["pearson_r"]])),
            "pearson_r_F1_C_N3": float(np.mean(cond_data[cond]["F1"]["part_metrics"][n3_i, arm_idx["C"], :, M_IDX["pearson_r"]])),
        }

    # Block-level descriptive N6 check (block0 vs block1)
    blk_diff = {}
    for rep in ("C1", "C2", "F1", "F2"):
        nb = cond_data[orig][rep]["n6_blocks"]
        blk_diff[rep] = {
            arm: {
                "block0_nmse": float(np.mean(nb[0, arm_idx[arm], :, nmse_i])),
                "block1_nmse": float(np.mean(nb[1, arm_idx[arm], :, nmse_i])),
            } for arm in ("A", "C", "R100", "zero", "train_mean")
        }

    csv_rows: list[dict[str, Any]] = []
    for cond in sorted(cond_data.keys()):
        for rep in sorted(cond_data[cond].keys()):
            d = cond_data[cond][rep]
            pm = d["part_metrics"]
            for ni, n_arm in enumerate(FIT_ARMS):
                a_mat = d["n3_alpha"] if n_arm == "N3" else d["n6_alpha"]
                d_mat = d["n3_df"] if n_arm == "N3" else d["n6_df"]
                for ai, arm in enumerate(ARMS_ALL):
                    row: dict[str, Any] = {
                        "dataset": "ds002725",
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
                    row["nmse_minus_zero_mean"] = float(np.mean(pm[ni, ai, :, nmse_i] - pm[ni, arm_idx["zero"], :, nmse_i]))
                    row["nmse_minus_train_mean_mean"] = float(np.mean(pm[ni, ai, :, nmse_i] - pm[ni, arm_idx["train_mean"], :, nmse_i]))
                    if arm not in ("zero", "train_mean"):
                        row["alpha_norm_median"] = float(np.median(a_mat[ai]))
                        row["alpha_norm_min"] = float(np.min(a_mat[ai]))
                        row["alpha_norm_max"] = float(np.max(a_mat[ai]))
                        row["achieved_df_mean"] = float(np.mean(d_mat[ai]))
                    else:
                        row["alpha_norm_median"] = ""
                        row["alpha_norm_min"] = ""
                        row["alpha_norm_max"] = ""
                        row["achieved_df_mean"] = 0.0
                    csv_rows.append(row)

    summary = {
        "schema": "icme-r13b-ds002725-summary-v1",
        "created_utc": c.utc(),
        "dataset": "ds002725",
        "budget": budget,
        "role": "exploratory_only_n5_cannot_reach_alpha_005_exact_signflip",
        "min_attainable_exact_signflip_p": 0.0625,
        "n_train": 6,
        "n_eval": len(eval_pids),
        "n_n3_subsets": 20,
        "n_unique_canonical_n6_blocks": 2,
        "n9_feasible": False,
        "gain_definition": "mean20_NMSE_N3 - mean2_NMSE_N6",
        "cross_participant_stimulus_aligned_feasible": False,
        "leave_one_complete_trial_feasible": False,
        "task_nuisance_preserved": "55_col_rank_53",
        "contrasts": contrasts,
        "n6_canonical_block_check": blk_diff,
        "controls_summary": controls_summary,
        "r12g_interface_status": c.R12GDiagnosticInterface.status,
    }
    return summary, csv_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budgets", nargs="+", default=["B360", "B180"])
    args = ap.parse_args()

    t_start = time.time()
    freeze_commit = c.require_freeze_commit_receipt()
    cfg = c.load_cfg()
    roles, alloc = c.load_roles_and_allocations()
    rdict = roles["ds002725"]
    train_pids = sorted(rdict["train_core_ids"])
    eval_pids = sorted(rdict["untouched_eval_ids"])
    mismatch_map = c.participant_mismatch_map(eval_pids)

    targets = c.load_targets_support("ds002725", rdict, "B360", pathlib.Path(__file__).name)
    out_dir = HERE / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    priv_dir = c.PRIV_R13B / "ds002725"
    priv_dir.mkdir(parents=True, exist_ok=True)

    run_meta = {"freeze_commit": freeze_commit, "workers": args.workers, "budgets": {}}
    for budget in args.budgets:
        if budget not in ("B360", "B180"):
            raise ValueError(f"Invalid ds002725 budget: {budget}")
        if budget == "B180":
            b_targets = {}
            for pid in sorted(train_pids + eval_pids):
                p_idx = list(rdict["support_indices_B360"][pid])
                s_idx = list(rdict["support_indices_B180"][pid])
                pos = [p_idx.index(x) for x in s_idx]
                b_targets[pid] = targets[pid][pos].copy()
        else:
            b_targets = targets

        balloc = alloc["ds002725"][budget]
        joined = np.concatenate([b_targets[pid] for pid in train_pids], axis=0)
        ref_var = joined.var(axis=0, ddof=0)
        if not np.isfinite(ref_var).all() or np.any(ref_var <= 1e-12):
            raise RuntimeError(f"INVALID_REF_VAR: ds002725 {budget}")

        shifts = cfg["datasets"]["ds002725"]["cyclic_shifts_frames"][budget]
        n_seg = int(cfg["datasets"]["ds002725"]["leave_one_segment_count"][budget])
        conds = [("orig", "none", 0, -1, cfg["representations"]["all_14"])]
        for k in shifts:
            conds.append((f"eval_shift_k{k}", "eval_only", k, -1, cfg["representations"]["core"]))
            conds.append((f"full_shift_k{k}", "full_refit", k, -1, cfg["representations"]["core"]))
        conds.append(("mismatch_derange", "mismatch", 0, -1, cfg["representations"]["core"]))
        for seg_i in range(n_seg):
            conds.append((f"loso_seg{seg_i}", "loso", 0, seg_i, cfg["representations"]["core"]))

        tasks = []
        reused = 0
        for cond, smode, sk, lseg, reps in conds:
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
                        "loso_seg": lseg,
                        "ckpt_path": str(ckpt),
                    })
        print(f"[ds002725 {budget}] total_tasks={len(tasks)+reused}, pending={len(tasks)}, reused={reused}, workers={args.workers}", flush=True)

        state_bundle = {
            "rdict": rdict,
            "balloc": balloc,
            "eval_pids": eval_pids,
            "train_pids": train_pids,
            "targets": b_targets,
            "ref_var": ref_var,
            "grid_ext": cfg["readouts"]["alpha_grid_extended"],
            "rho_c": float(cfg["readouts"]["arm_c_rho"]),
            "fixed_alpha": float(cfg["readouts"]["fixed_normalized_ridge_alpha"]),
            "mismatch_map": mismatch_map,
        }
        max_closure_global = 0.0
        if tasks:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(state_bundle,)) as ex:
                futs = [ex.submit(_run_one_rep_condition, t) for t in tasks]
                for done_i, fut in enumerate(as_completed(futs), 1):
                    r = fut.result()
                    max_closure_global = max(max_closure_global, r["max_closure"])
                    if done_i % 10 == 0 or done_i == len(tasks):
                        print(f"  [ds002725 {budget}] {done_i}/{len(tasks)} done (last={r['condition']}/{r['rep']} {r['wall_s']}s, max_cl={max_closure_global:.2e})", flush=True)

        cond_data: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        for cond, _, _, _, reps in conds:
            cond_data[cond] = {}
            for rep in reps:
                ckpt = priv_dir / "checkpoints" / budget / cond / f"{rep}.npz"
                with np.load(ckpt) as z:
                    max_closure_global = max(max_closure_global, float(z["max_closure"][0]))
                    cond_data[cond][rep] = {
                        "part_metrics": np.asarray(z["part_metrics"], dtype=np.float64),
                        "n6_blocks": np.asarray(z["n6_blocks"], dtype=np.float64),
                        "n3_alpha": np.asarray(z["n3_alpha"], dtype=np.float64),
                        "n3_df": np.asarray(z["n3_df"], dtype=np.float64),
                        "n6_alpha": np.asarray(z["n6_alpha"], dtype=np.float64),
                        "n6_df": np.asarray(z["n6_df"], dtype=np.float64),
                    }

        summary, csv_rows = _summarize_budget(budget, cond_data, eval_pids, cfg)
        summary["max_closure_abs_global"] = max_closure_global
        summary["freeze_commit"] = freeze_commit
        c.write_json(out_dir / f"ds002725_{budget}_summary.json", summary)

        csv_path = out_dir / f"ds002725_{budget}_metrics.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

        dc = summary["contrasts"]["D_A_minus_C_F1_vs_C1"]
        ia = summary["contrasts"]["I_A_F1_vs_C1"]
        ic = summary["contrasts"]["I_C_F1_vs_C1"]
        print(f"DONE ds002725 {budget}: D={dc['mean']:.6f} (sf_p={dc['signflip_p_two_sided']:.4g}), I_A={ia['mean']:.6f}, I_C={ic['mean']:.6f}, max_cl={max_closure_global:.2e}", flush=True)
        run_meta["budgets"][budget] = {
            "total_rep_conditions": len(tasks) + reused,
            "max_closure_abs": max_closure_global,
            "tasks_run": len(tasks),
            "tasks_reused": reused,
        }

    run_meta["wall_s"] = round(time.time() - t_start, 2)
    run_meta["completed_utc"] = c.utc()
    c.write_json(priv_dir / "run_meta_private.json", run_meta, private=True)
    print(f"DS002725_ALL_DONE wall_s={run_meta['wall_s']}", flush=True)


if __name__ == "__main__":
    main()
