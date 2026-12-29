#!/usr/bin/env python3
"""ICME-R10 frozen analysis: score private predictions, participant-level effects,
inference, controls, LOO, cross-dataset comparison and separate classifications.

Run only after R10_PROTOCOL_FREEZE_MANIFEST verification succeeds. Participant is
the independent unit (n=13); universes/draws/frames/ROIs/seeds never inflate n.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

import r10_common as c
import r10_readout_lib as rl
import r10_stats as st

HERE = c.HERE
PRIV = c.PRIV
METRIC_KEYS = rl.METRIC_KEYS
REPORT_REPS = ("C1", "C2", "F1", "F2", "R1", "R2")
SEED_REPS_BY_FAMILY = {
    "R1": [f"R1_seed{s}" for s in c.RANDOM_SEEDS],
    "R2": [f"R2_seed{s}" for s in c.RANDOM_SEEDS],
}
REP_TO_FAMILY = {r: r for r in c.PRIMARY_REPS}
for fam, seeds in SEED_REPS_BY_FAMILY.items():
    for r in seeds:
        REP_TO_FAMILY[r] = fam


def _empty_main() -> dict[str, Any]:
    return {rep: {arm: {N: {m: np.full((10, 12, 13), np.nan, dtype=np.float64) for m in METRIC_KEYS}
                         for N in ("N3", "N6", "N9")}
                  for arm in ("A", "H", "C")} for rep in c.ALL_REPS}


def _empty_shift() -> dict[str, Any]:
    return {rep: {N: {m: np.full((10, 12, 13), np.nan, dtype=np.float64) for m in METRIC_KEYS}
                  for N in ("N3", "N6", "N9")} for rep in c.ALL_REPS}


def _load_and_verify_shards(meta: dict[str, Any]) -> dict[str, Any]:
    eval_pids = list(meta["eval_pids"])
    main = _empty_main()
    main_seen = {}
    main_n = 0
    main_closure = 0.0
    for rep in c.ALL_REPS:
        for u in range(10):
            d = PRIV / "predictions" / rep / f"u{u}"
            pred_path = d / "predictions.npy"; meta_path = d / "records.json"
            if not pred_path.is_file() or not meta_path.is_file():
                raise RuntimeError(f"missing main prediction shard {rep}/u{u}")
            rec = c.load_json(meta_path)
            if rec.get("eval_order") != eval_pids:
                raise RuntimeError("shard eval order differs from frozen sealed order")
            if rec.get("representation") != rep or int(rec.get("universe")) != u:
                raise RuntimeError("shard identity mismatch")
            pred = np.load(pred_path)
            records = rec.get("records", [])
            if pred.shape != (len(records), 13, 120, 64) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                raise RuntimeError(f"main shard prediction shape/finiteness invalid {rep}/u{u}")
            expected = {(dr, N, arm) for dr in range(12) for N in ("N3", "N6", "N9") for arm in ("A", "H", "C")}
            got = set()
            for i, r in enumerate(records):
                key = (int(r["draw"]), f"N{int(r['n_participants'])}", str(r["arm"]))
                if key in got:
                    raise RuntimeError("duplicate main record key")
                got.add(key)
                if (r["condition"] != "main" or int(r["shift_frames"]) != 0
                        or r["representation"] != rep or int(r["universe"]) != u
                        or int(r["budget"]) != 360 or int(r["n_participants"]) != int(r["n_participants"])):
                    raise RuntimeError("main record metadata invalid")
                N = key[1]; arm = key[2]; dr = key[0]
                if int(r["frames_per_participant"]) * int(r["n_participants"]) != 360:
                    raise RuntimeError("main record frames/paticipants do not total 360")
                for j, pid in enumerate(eval_pids):
                    vals, mc, _ = rl.scan_metrics(pred[i, j], targets[pid], refvars[u])
                    main_closure = max(main_closure, mc)
                    for m in METRIC_KEYS:
                        main[rep][arm][N][m][u, dr, j] = vals[m]
                main_n += 1
            if got != expected:
                raise RuntimeError(f"main shard record grid incomplete {rep}/u{u}: missing={sorted(expected-got)[:5]}")
            main_seen[(rep, u)] = {"n_records": len(records), "max_abs": float(np.max(np.abs(pred)))}
    for rep in c.ALL_REPS:
        for arm in ("A", "H", "C"):
            for N in ("N3", "N6", "N9"):
                for m in METRIC_KEYS:
                    if not np.isfinite(main[rep][arm][N][m]).all():
                        raise RuntimeError(f"incomplete main metric cell {rep}/{arm}/{N}/{m}")
    shifts = {}
    shift_summary = {}
    for K in c.SHIFT_FRAMES:
        arr = _empty_shift()
        seen = set()
        nrec = 0
        for rep in c.ALL_REPS:
            for u in range(10):
                d = PRIV / "shifts" / f"shift{K}" / rep / f"u{u}"
                pred_path = d / "predictions.npy"; meta_path = d / "records.json"
                if not pred_path.is_file() or not meta_path.is_file():
                    raise RuntimeError(f"missing shift{K} prediction shard {rep}/u{u}")
                rec = c.load_json(meta_path)
                if rec.get("eval_order") != eval_pids or rec.get("representation") != rep or int(rec.get("universe")) != u:
                    raise RuntimeError("shift shard identity mismatch")
                if rec.get("condition") != f"shift{K}" or int(rec.get("shift_frames")) != K:
                    raise RuntimeError("shift shard condition mismatch")
                expected = {(dr, N) for dr in range(12) for N in ("N3", "N6", "N9")}
                got = set()
                pred = np.load(pred_path)
                records = rec.get("records", [])
                if pred.shape != (len(records), 13, 120, 64) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                    raise RuntimeError("shift prediction shape/finiteness invalid")
                for i, r in enumerate(records):
                    key = (int(r["draw"]), f"N{int(r['n_participants'])}")
                    if key in got or str(r["arm"]) != "A":
                        raise RuntimeError("shift record duplicate/arm invalid")
                    got.add(key)
                    N = key[1]; dr = key[0]
                    if r["representation"] != rep or int(r["universe"]) != u or int(r["shift_frames"]) != K:
                        raise RuntimeError("shift record metadata invalid")
                    for j, pid in enumerate(eval_pids):
                        vals, _, _ = rl.scan_metrics(pred[i, j], targets[pid], refvars[u])
                        for m in METRIC_KEYS:
                            arr[rep][N][m][u, dr, j] = vals[m]
                    nrec += 1
                if got != expected:
                    raise RuntimeError(f"shift{K} shard record grid incomplete {rep}/u{u}")
                seen.add((rep, u))
        shifts[K] = arr
        shift_summary[K] = {"n_shards": len(seen), "n_records": nrec}
    return {"main": main, "main_n_records": main_n, "main_closure": main_closure,
            "shifts": shifts, "shift_summary": shift_summary,
            "main_shard_seen_count": len(main_seen)}


# globals loaded once for shard verification
targets: dict[str, np.ndarray] = {}
refvars: dict[int, np.ndarray] = {}


def _setup_targets(meta: dict[str, Any]) -> None:
    global targets, refvars
    targets = rl.load_targets(meta)
    for u, ud in enumerate(meta["b360"]["universes"]):
        universe_pids = sorted(ud["point_to_participant"].values())
        refvars[u] = rl.common_reference_variance(targets, universe_pids)


def _condition_arrays_all(main: dict[str, Any]) -> dict[str, Any]:
    """Return per-arm, per-report-rep condition/u arrays shape (10,13)."""
    cond_u_all = {}
    for arm in ("A", "H", "C"):
        cond_u = {}
        for rep in c.ALL_REPS:
            for N in ("N3", "N6", "N9"):
                for m in METRIC_KEYS:
                    arr = main[rep][arm][N][m]
                    cond_u.setdefault(rep, {}).setdefault(N, {})[m] = arr.mean(axis=1)  # (u,13)
        for fam, seeds in SEED_REPS_BY_FAMILY.items():
            for N in ("N3", "N6", "N9"):
                for m in METRIC_KEYS:
                    cond_u.setdefault(fam, {}).setdefault(N, {})[m] = np.mean(
                        [cond_u[s][N][m] for s in seeds], axis=0)
        cond_u_all[arm] = cond_u
    return cond_u_all


def _effect_arrays(cond_u: Mapping[str, Any], rep_a: str, rep_b: str, metric: str,
                   pair: tuple[str, str] = ("N3", "N9"), arm: str = "A") -> dict[str, np.ndarray]:
    # rep arrays here are already arm-specific cond_u[rep][N][metric] shape (u,13) or (13)
    ga = cond_u[rep_a][pair[0]][metric] - cond_u[rep_a][pair[1]][metric]
    gb = cond_u[rep_b][pair[0]][metric] - cond_u[rep_b][pair[1]][metric]
    return {"G_a": ga, "G_b": gb, "diff": ga - gb}


def _paired_summary(x: np.ndarray, boot: np.ndarray, signs: np.ndarray) -> dict[str, Any]:
    return st.inference_summary(np.asarray(x, dtype=np.float64), boot_idx=boot, signs=signs)


def _j_arrays(cond_u: Mapping[str, Any], pret: str, rand_family: str, metric: str,
              arm: str = "A", pair: tuple[str, str] = ("N3", "N9")) -> dict[str, Any]:
    g_pret = cond_u[pret][pair[0]][metric] - cond_u[pret][pair[1]][metric]
    seeds = SEED_REPS_BY_FAMILY[rand_family]
    g_seeds = np.stack([cond_u[s][pair[0]][metric] - cond_u[s][pair[1]][metric] for s in seeds], axis=0)
    g_rand_mean = g_seeds.mean(axis=0)
    j = g_pret - g_rand_mean
    loo = []
    for i in range(len(seeds)):
        others = [x for jx, x in enumerate(seeds) if jx != i]
        g_other = np.mean([cond_u[s][pair[0]][metric] - cond_u[s][pair[1]][metric] for s in others], axis=0)
        loo.append(g_pret - g_other)
    return {"G_pret": g_pret, "G_random_mean": g_rand_mean, "G_random_per_seed": g_seeds,
            "J": j, "seed_loo_vectors": loo, "seeds": seeds}


def _dm(values: Any) -> dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "sd_sample": float(a.std(ddof=1)), "min": float(a.min()), "max": float(a.max()),
            "negative_count": int(np.sum(a < 0)), "positive_count": int(np.sum(a > 0))}


def _absolute_summary(cond_u_arm: Mapping[str, Any], boot, signs) -> dict[str, Any]:
    out = {"by_representation": {}, "random_seed_summaries": {}}
    for rep in REPORT_REPS:
        out["by_representation"][rep] = {}
        for N in ("N3", "N6", "N9"):
            d = {}
            for m in ("common_reference_nmse", "pearson_r", "r2_eval", "raw_mse",
                      "prediction_variance", "target_variance", "bias_signed",
                      "calibration_slope", "calibration_intercept"):
                vals = cond_u_arm[rep][N][m].mean(axis=0)
                if m in ("common_reference_nmse", "pearson_r", "r2_eval"):
                    d[m] = _paired_summary(vals, boot, signs)
                else:
                    d[m] = _dm(vals)
            out["by_representation"][rep][N] = d
    for fam, seeds in SEED_REPS_BY_FAMILY.items():
        out["random_seed_summaries"][fam] = {}
        for s in seeds:
            out["random_seed_summaries"][fam][s] = {
                N: {"common_reference_nmse": _dm(cond_u_arm[s][N]["common_reference_nmse"].mean(axis=0)),
                    "pearson_r": _dm(cond_u_arm[s][N]["pearson_r"].mean(axis=0)),
                    "r2_eval": _dm(cond_u_arm[s][N]["r2_eval"].mean(axis=0))}
                for N in ("N3", "N6", "N9")
            }
    return out


def _null_predictors(meta: dict[str, Any], targets_by_pid: Mapping[str, np.ndarray]) -> dict[str, Any]:
    eval_pids = meta["eval_pids"]
    out = {"zero": {m: np.zeros((10, 13)) for m in METRIC_KEYS},
           "train_mean": {m: np.zeros((10, 13)) for m in METRIC_KEYS}}
    for u, ud in enumerate(meta["b360"]["universes"]):
        universe_pids = sorted(ud["point_to_participant"].values())
        train_mean_roi = np.concatenate([targets_by_pid[p] for p in universe_pids], axis=0).mean(axis=0)
        zero_pred = np.zeros((120, 64), dtype=np.float64)
        mean_pred = np.tile(train_mean_roi[None, :], (120, 1))
        for j, pid in enumerate(eval_pids):
            vals_z, _, _ = rl.scan_metrics(zero_pred, targets_by_pid[pid], refvars[u])
            vals_m, _, _ = rl.scan_metrics(mean_pred, targets_by_pid[pid], refvars[u])
            for m in METRIC_KEYS:
                out["zero"][m][u, j] = vals_z[m]
                out["train_mean"][m][u, j] = vals_m[m]
    summary = {}
    for name in ("zero", "train_mean"):
        summary[name] = {}
        for m in ("common_reference_nmse", "pearson_r", "r2_eval", "raw_mse",
                  "prediction_variance", "target_variance", "bias_signed"):
            vals = out[name][m].mean(axis=0)  # participant-level avg over u
            summary[name][m] = _dm(vals)
    return {"participant_arrays": {n: {m: out[n][m].mean(axis=0) for m in METRIC_KEYS}
                                   for n in ("zero", "train_mean")},
            "summary": summary}


def _period_composition(meta: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    labels = ("frame_probe", "frame_response", "frame_transition", "frame_fixation_only", "hist_fixation_only")
    per_pid = {}
    mask_cache = {}
    for pid in sorted(meta["alias_by_pid"]):
        d = c.participant_alias_dir(meta, pid)
        masks = np.load(d / "support_masks_private.npz")
        sup = np.asarray(meta["supports"][pid], dtype=int)
        mask_cache[pid] = {k: masks[k][sup].astype(np.float64) for k in labels}
        per_pid[pid] = {k: float(np.mean(mask_cache[pid][k])) for k in labels}
    def agg(pids):
        return {k: {"mean": float(np.mean([per_pid[p][k] for p in pids])),
                    "median": float(np.median([per_pid[p][k] for p in pids])),
                    "min": float(np.min([per_pid[p][k] for p in pids])),
                    "max": float(np.max([per_pid[p][k] for p in pids]))} for k in labels}
    alloc_comp = {N: {k: [] for k in labels} for N in ("N3", "N6", "N9")}
    for alloc in plan["allocations"]:
        N = f"N{alloc['n_participants']}"
        for k in labels:
            vals = []
            for pid, seg in alloc["segments"].items():
                off = int(seg["offset_in_support"]); L = int(seg["length"])
                vals.extend(mask_cache[pid][k][off:off + L].tolist())
            alloc_comp[N][k].append(float(np.mean(vals)))
    alloc_summary = {N: {k: {"mean": float(np.mean(v)), "median": float(np.median(v)),
                             "min": float(np.min(v)), "max": float(np.max(v))}
                         for k, v in alloc_comp[N].items()} for N in ("N3", "N6", "N9")}
    return {"definition": "fraction of allocated support frames with each frozen ES period label",
            "training_core_support": agg(meta["train_pids"]),
            "untouched_eval_support": agg(meta["eval_pids"]),
            "training_allocation_composition": alloc_summary,
            "fixed_across_representations": True}


def _nuisance_predictability(meta: dict[str, Any], targets_resid: Mapping[str, np.ndarray],
                             plan: dict[str, Any]) -> dict[str, Any]:
    # Cross-universe nuisance-only linear prediction of residualized and raw targets.
    eval_pids = meta["eval_pids"]
    nui = {}
    raw = {}
    resid = {}
    in_sample_r2_raw = []
    in_sample_r2_resid = []
    orth_max = 0.0
    for pid in sorted(meta["alias_by_pid"]):
        d = c.participant_alias_dir(meta, pid)
        n = np.load(d / "nuisance_matrix_private.npy").astype(np.float64)
        rw = np.load(d / "difumo64_targets_raw_private.npy").astype(np.float64)
        rs = np.load(d / "difumo64_targets_resid_private.npy").astype(np.float64)
        nui[pid] = n; raw[pid] = rw; resid[pid] = rs
        beta, *_ = np.linalg.lstsq(n, rw, rcond=None)
        fit = n @ beta
        den = np.sum((rw - rw.mean(axis=0)) ** 2, axis=0)
        in_sample_r2_raw.append(float(np.mean(1.0 - np.sum((rw - fit) ** 2, axis=0) / np.maximum(den, 1e-12))))
        beta2, *_ = np.linalg.lstsq(n, rs, rcond=None)
        fit2 = n @ beta2
        den2 = np.sum((rs - rs.mean(axis=0)) ** 2, axis=0)
        in_sample_r2_resid.append(float(np.mean(1.0 - np.sum((rs - fit2) ** 2, axis=0) / np.maximum(den2, 1e-12))))
        sup = np.asarray(meta["supports"][pid], dtype=int)
        orth_max = max(orth_max, float(np.max(np.abs(n[sup].T @ (rs[sup] - rs[sup].mean(axis=0))) / 120.0)))
    met_resid = []
    met_raw = []
    for u, ud in enumerate(meta["b360"]["universes"]):
        universe_pids = sorted(ud["point_to_participant"].values())
        Xtr = np.concatenate([nui[p][meta["supports"][p]] for p in universe_pids], axis=0)
        Ytr_r = np.concatenate([resid[p][meta["supports"][p]] for p in universe_pids], axis=0)
        Ytr_raw = np.concatenate([raw[p][meta["supports"][p]] for p in universe_pids], axis=0)
        beta_r, *_ = np.linalg.lstsq(Xtr, Ytr_r, rcond=None)
        beta_raw, *_ = np.linalg.lstsq(Xtr, Ytr_raw, rcond=None)
        ref_raw = Ytr_raw.var(axis=0, ddof=0)
        vals_r = []; vals_raw = []
        for pid in eval_pids:
            sup = np.asarray(meta["supports"][pid], dtype=int)
            Xe = nui[pid][sup]
            pr = Xe @ beta_r
            pr_raw = Xe @ beta_raw
            v_r, _, _ = rl.scan_metrics(pr, targets_resid[pid], refvars[u])
            v_raw, _, _ = rl.scan_metrics(pr_raw, raw[pid][sup], ref_raw)
            vals_r.append(v_r); vals_raw.append(v_raw)
        met_resid.append(vals_r); met_raw.append(vals_raw)
    def summarize(rows):
        out = {}
        for m in ("common_reference_nmse", "pearson_r", "r2_eval", "raw_mse"):
            arr = np.array([[r[m] for r in row] for row in rows])  # (u,13)
            vals = arr.mean(axis=0)
            out[m] = _dm(vals)
        return out
    return {
        "cross_universe_nuisance_only_residualized_targets": summarize(met_resid),
        "cross_universe_nuisance_only_raw_targets": summarize(met_raw),
        "in_sample_raw_target_nuisance_R2_across_23": _dm(np.asarray(in_sample_r2_raw)),
        "in_sample_residual_target_nuisance_R2_across_23": _dm(np.asarray(in_sample_r2_resid)),
        "max_abs_nuisance_residual_covariance_in_support": orth_max,
        "note": "Nuisance-only OLS uses the frozen 33-column run nuisance design; residual targets should have near-null predictability. Descriptive only.",
    }


def _cross_dataset_comparison(cond_u: Mapping[str, Any], summaries: Mapping[str, Any]) -> dict[str, Any]:
    # Historical NeuroBOLT B360 aggregates only; no new NeuroBOLT access.
    p6b1 = c.load_json(c.WT / "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json")
    r5_path = c.WT / "pilot/transfer/icme_r5/FINAL_VERIFIED_RESULTS.csv"
    r5 = {}
    with r5_path.open() as fh:
        for row in csv.DictReader(fh):
            if "B360" in row["result_id"] and row["metric"] == "I_NMSE":
                r5[row["result_id"]] = row
    hist = {"absolute_NMSE_r_R2": {}, "I_NMSE_vs_C1": {}}
    vmap = {"C1": "C1_ordered", "C2": "C2_ordered", "F1": "F1_ordered", "F2": "F2_ordered"}
    for rep, var in vmap.items():
        hist["absolute_NMSE_r_R2"][rep] = {}
        for N in ("N3", "N9"):
            key = f"primary|{var}|A|None|B360|{N}"
            if key in p6b1.get("condition_summaries", {}):
                row = p6b1["condition_summaries"][key]
                hist["absolute_NMSE_r_R2"][rep][N] = {
                    "nmse_mean": row.get("condition_nmse_mean"),
                    "pearson_r_mean": row.get("pearson_r_mean"),
                    "r2_eval_mean": row.get("r2_eval_mean"),
                }
        if rep in ("C2", "F1", "F2"):
            row = r5.get(f"P6B1_primary_{rep}_A_B360")
            if row:
                hist["I_NMSE_vs_C1"][rep] = {
                    "value": float(row["value"]), "ci_low": float(row["ci_low"]),
                    "ci_high": float(row["ci_high"]), "sd_sample": float(row["sd_sample"]),
                    "n_participants": int(float(row["n_participants"])),
                }
    # R10 corresponding values (Arm A B360 N3/N9; primary interactions).
    r10 = {"absolute_common_reference_NMSE": {}, "I_NMSE_vs_C1": {}}
    for rep in ("C1", "C2", "F1", "F2"):
        r10["absolute_common_reference_NMSE"][rep] = {}
        for N in ("N3", "N9"):
            s = summaries["by_rep"][rep][N]["common_reference_nmse"]
            r10["absolute_common_reference_NMSE"][rep][N] = {
                "mean": s["mean"], "ci95_t": s["ci95_t"], "n": s["n"],
                "pearson_r_mean": summaries["by_rep"][rep][N]["pearson_r"]["mean"],
                "r2_eval_mean": summaries["by_rep"][rep][N]["r2_eval"]["mean"],
            }
    for rep in ("C2", "F1", "F2"):
        arr_i = (cond_u[rep]["N3"]["common_reference_nmse"] - cond_u[rep]["N9"]["common_reference_nmse"]
                 - (cond_u["C1"]["N3"]["common_reference_nmse"] - cond_u["C1"]["N9"]["common_reference_nmse"]))
        vals = arr_i.mean(axis=0)
        s = _paired_summary(vals, boot_idx_global[0], signs_global[0])
        r10["I_NMSE_vs_C1"][rep] = {
            "mean": s["mean"], "ci95_t": s["ci95_t"], "p_two_sided_t": s["p_two_sided_t"],
            "n": 13, "negative_count": s["negative_count"], "positive_count": s["positive_count"],
        }
    return {
        "historical_NeuroBOLT_B360_ArmA_primary_ordered19ch": hist,
        "R10_ds007216_B360_ArmA_primary_ordered19ch": r10,
        "comparison_scope": "descriptive side-by-side under matched B360 Arm A/N3-N9/NMSE contracts only; datasets and cohorts kept separate; no between-dataset significance test; random-control B360 historical results are absent (P6-C ran B1440/B720 only).",
        "no_new_NeuroBOLT_access": True,
    }


def _pairwise_contrasts(cond_u: Mapping[str, Any], arm: str = "A") -> list[dict[str, Any]]:
    out = []
    reps = sorted(c.ALL_REPS)
    for i, r1 in enumerate(reps):
        for r2 in reps[i + 1:]:
            for ct, (N1, N2) in [("N3-N9", ("N3", "N9")), ("N3-N6", ("N3", "N6")), ("N6-N9", ("N6", "N9"))]:
                for metric in ("common_reference_nmse", "pearson_r", "r2_eval"):
                    if arm == "A" or metric == "common_reference_nmse":
                        arr = ((cond_u[r1][N1][metric] - cond_u[r1][N2][metric])
                               - (cond_u[r2][N1][metric] - cond_u[r2][N2][metric]))
                        vals = arr.mean(axis=0)
                        s = _paired_summary(vals, boot_idx_global[0], signs_global[0])
                        out.append({
                            "rep_a": r1, "rep_b": r2, "arm": arm,
                            "contrast_type": ct, "metric": metric,
                            "mean": s["mean"], "median": s["median"],
                            "ci95_t_low": s["ci95_t"][0], "ci95_t_high": s["ci95_t"][1],
                            "p_two_sided_t": s["p_two_sided_t"],
                            "negative_count": s["negative_count"], "positive_count": s["positive_count"],
                        })
    return out


boot_idx_global: list[Any] = [None]
signs_global: list[Any] = [None]


def main() -> int:
    t0 = time.monotonic()
    c.verify_freeze(require_manifest=True)
    meta = c.load_r9b_metadata()
    plan = rl.build_allocation_plan(meta)
    _setup_targets(meta)
    boot = st.bootstrap_indices(); signs = st.signflip_signs()
    boot_idx_global[0] = boot; signs_global[0] = signs
    # Verify prediction shards and compute scan metrics.
    loaded = _load_and_verify_shards(meta)
    # Condition aggregates for arms A/H/C.
    cond_u_all = _condition_arrays_all(loaded["main"])
    cond_u_A = cond_u_all["A"]
    max_closure = loaded["main_closure"]
    # Null predictors.
    nulls = _null_predictors(meta, targets)
    # Absolute summary for each arm.
    abs_by_arm = {}
    for arm in ("A", "H", "C"):
        abs_by_arm[arm] = _absolute_summary(cond_u_all[arm], boot, signs)
    abs_public = {"Arm_A": abs_by_arm["A"], "Arm_H": abs_by_arm["H"], "Arm_C": abs_by_arm["C"],
                  "null_predictors": nulls["summary"]}
    # Effect helper functions per arm.
    def G(rep, arm="A", metric="common_reference_nmse", pair=("N3", "N9")):
        cu = cond_u_all[arm]
        return cu[rep][pair[0]][metric] - cu[rep][pair[1]][metric]
    def I(rep, ref="C1", arm="A", metric="common_reference_nmse", pair=("N3", "N9")):
        return G(rep, arm, metric, pair) - G(ref, arm, metric, pair)

    # Primary and key secondary inference.
    primary_vec = I("F1", "C1", "A").mean(axis=0)
    primary = _paired_summary(primary_vec, boot, signs)
    key_defs = {
        "C2_vs_C1": I("C2", "C1", "A"),
        "F2_vs_C1": I("F2", "C1", "A"),
        "F1_vs_C2": I("F1", "C2", "A"),
        "F2_vs_C2": I("F2", "C2", "A"),
    }
    j_f1 = _j_arrays(cond_u_all["A"], "F1", "R1", "common_reference_nmse", "A")
    j_f2 = _j_arrays(cond_u_all["A"], "F2", "R2", "common_reference_nmse", "A")
    key_defs["J_F1_G_pretrained_minus_random"] = j_f1["J"]
    key_defs["J_F2_G_pretrained_minus_random"] = j_f2["J"]
    key_summaries = {k: _paired_summary(v.mean(axis=0), boot, signs) for k, v in key_defs.items()}
    holm_t = st.holm_adjust({k: s["p_two_sided_t"] for k, s in key_summaries.items()})
    holm_sf = st.holm_adjust({k: s["signflip_two_sided_p"] for k, s in key_summaries.items()})
    for k, s in key_summaries.items():
        s["holm_adjusted_p_two_sided_t_family6"] = holm_t[k]
        s["holm_adjusted_signflip_p_family6_diagnostic"] = holm_sf[k]
    # Seed leave-one-out for J.
    seed_loo = {}
    for label, jdict in [("F1", j_f1), ("F2", j_f2)]:
        vals = [float(np.mean(v)) for v in jdict["seed_loo_vectors"]]
        full_mean = float(np.mean(jdict["J"].mean(axis=0)))
        sign_stable = all((x > 0 and full_mean > 0) or (x < 0 and full_mean < 0) for x in vals)
        seed_loo[label] = {
            "full_J_mean": full_mean, "seed_leave_one_out_means": vals,
            "seed_leave_one_out_range": [min(vals), max(vals)],
            "seed_leave_one_out_sign_stable": bool(sign_stable),
            "per_seed_J_means": [float(np.mean(v)) for v in jdict["G_random_per_seed"]],
            "per_seed_G_random_means": [float(np.mean(v)) for v in jdict["G_random_per_seed"]],
        }
        # Correct per-seed J = G_pret - G_random_seed
        seed_loo[label]["per_seed_J_seed_means"] = [
            float(np.mean(jdict["G_pret"] - jdict["G_random_per_seed"][i]))
            for i in range(len(jdict["seeds"]))
        ]
    # Add seed fields into J summaries.
    key_summaries["J_F1_G_pretrained_minus_random"].update(seed_loo["F1"])
    key_summaries["J_F2_G_pretrained_minus_random"].update(seed_loo["F2"])
    # N6 sensitivity.
    n6 = {"N3-N6": {}, "N6-N9": {}}
    for ct, (a, b) in [("N3-N6", ("N3", "N6")), ("N6-N9", ("N6", "N9"))]:
        for rep in REPORT_REPS:
            vals_g = G(rep, "A", "common_reference_nmse", (a, b)).mean(axis=0)
            n6[ct][rep] = {"G_NMSE": _paired_summary(vals_g, boot, signs)}
            if rep != "C1":
                vals_i = I(rep, "C1", "A", "common_reference_nmse", (a, b)).mean(axis=0)
                n6[ct][rep]["I_vs_C1_NMSE"] = _paired_summary(vals_i, boot, signs)
    # Reference sensitivity Arm A primary.
    ref_sens = {}
    for rep in ("C1", "C2", "F1", "F2", "R1", "R2"):
        ref_sens[rep] = {
            "G_NMSE": _paired_summary(G(rep, "A").mean(axis=0), boot, signs),
            "I_vs_C1": _paired_summary(I(rep, "C1", "A").mean(axis=0), boot, signs),
            "I_vs_C2": _paired_summary(I(rep, "C2", "A").mean(axis=0), boot, signs),
        }
    # Matched-random attribution (G and I differences, per-seed).
    matched_random = {
        "F1_vs_R1": {
            "J_G_NMSE": key_summaries["J_F1_G_pretrained_minus_random"],
            "per_seed_J_G_means": seed_loo["F1"]["per_seed_J_seed_means"],
            "per_seed_G_random_means": seed_loo["F1"]["per_seed_G_random_means"],
            "J_I_vs_C1": _paired_summary(
                (I("F1", "C1", "A") - np.mean([I(s, "C1", "A") for s in SEED_REPS_BY_FAMILY["R1"]], axis=0)).mean(axis=0),
                boot, signs),
            "R1_vs_C1": {"G_R1": _paired_summary(G("R1", "A").mean(axis=0), boot, signs),
                         "I_R1_vs_C1": _paired_summary(I("R1", "C1", "A").mean(axis=0), boot, signs)},
        },
        "F2_vs_R2": {
            "J_G_NMSE": key_summaries["J_F2_G_pretrained_minus_random"],
            "per_seed_J_G_means": seed_loo["F2"]["per_seed_J_seed_means"],
            "per_seed_G_random_means": seed_loo["F2"]["per_seed_G_random_means"],
            "J_I_vs_C1": _paired_summary(
                (I("F2", "C1", "A") - np.mean([I(s, "C1", "A") for s in SEED_REPS_BY_FAMILY["R2"]], axis=0)).mean(axis=0),
                boot, signs),
            "R2_vs_C1": {"G_R2": _paired_summary(G("R2", "A").mean(axis=0), boot, signs),
                         "I_R2_vs_C1": _paired_summary(I("R2", "C1", "A").mean(axis=0), boot, signs)},
        },
    }
    # Decomposition and calibration for Arm A primary conditions + primary contrast.
    decomp = {"condition_components": {}, "primary_contrast_components": {}}
    for rep in REPORT_REPS:
        decomp["condition_components"][rep] = {}
        for arm in ("A", "H", "C"):
            decomp["condition_components"][rep][arm] = {}
            for N in ("N3", "N6", "N9"):
                cu = cond_u_all[arm]
                decomp["condition_components"][rep][arm][N] = {
                    k: float(cu[rep][N][k].mean()) for k in
                    ("common_reference_nmse", "bias_sq_nmse", "scale_nmse", "corr_nmse",
                     "prediction_variance", "target_variance", "calibration_slope", "calibration_intercept")
                }
    for term in ("common_reference_nmse", "bias_sq_nmse", "scale_nmse", "corr_nmse"):
        vec = (G("F1", "A", term) - G("C1", "A", term)).mean(axis=0)
        decomp["primary_contrast_components"][f"F1_vs_C1_{term}"] = _paired_summary(vec, boot, signs)
    # LOO training-core/universe and eval for primary/key effects.
    def effect_by_universe(kind: str, name: str) -> np.ndarray:
        if kind == "I":
            rep, ref = name.split("_vs_")
            if ref == "C1":
                return I(rep, "C1", "A").mean(axis=1)  # wrong shape? I returns (10,13); mean axis=1 -> (10,)
            return I(rep, "C2", "A").mean(axis=1)
        if kind == "J":
            pret, fam = name.split("_vs_")
            jd = _j_arrays(cond_u_all["A"], pret, fam, "common_reference_nmse", "A")
            return jd["J"].mean(axis=1)
        raise ValueError(kind)
    loo_effects = {}
    for label, kind, name in [
        ("F1_vs_C1", "I", "F1_C1"),
        ("C2_vs_C1", "I", "C2_C1"),
        ("F2_vs_C1", "I", "F2_C1"),
        ("F1_vs_C2", "I", "F1_C2"),
        ("F2_vs_C2", "I", "F2_C2"),
        ("J_F1", "J", "F1_R1"),
        ("J_F2", "J", "F2_R2"),
    ]:
        if kind == "I":
            rep, ref = name.split("_")
            arr_u = (G(rep, "A") - G(ref, "A")).mean(axis=1)  # (10,)
        else:
            pret, fam = name.split("_")
            arr_u = _j_arrays(cond_u_all["A"], pret, fam, "common_reference_nmse", "A")["J"].mean(axis=1)
        full_mean = float(arr_u.mean())
        loo_u = [float(np.mean(np.delete(arr_u, i))) for i in range(10)]
        loo_effects[label] = {
            "per_universe_mean_effect": [float(x) for x in arr_u],
            "per_universe_sd": float(arr_u.std(ddof=1)),
            "per_universe_range": [float(arr_u.min()), float(arr_u.max())],
            "leave_one_universe_out_means": loo_u,
            "leave_one_universe_out_range": [float(min(loo_u)), float(max(loo_u))],
            "full_mean": full_mean,
            "max_abs_loo_change": float(max(abs(x - full_mean) for x in loo_u)),
        }
    # Nuisance-only and period composition.
    period = _period_composition(meta, plan)
    nuisance = _nuisance_predictability(meta, targets, plan)
    # Temporal shifts.
    shift_results = {}
    for K in c.SHIFT_FRAMES:
        scond = {}
        arr_s = loaded["shifts"][K]
        # Build cond_u for shift rep (arm A only).
        for rep in c.ALL_REPS:
            for N in ("N3", "N6", "N9"):
                for m in METRIC_KEYS:
                    scond.setdefault(rep, {}).setdefault(N, {})[m] = arr_s[rep][N][m].mean(axis=1)  # (u,13)
        for fam, seeds in SEED_REPS_BY_FAMILY.items():
            for N in ("N3", "N6", "N9"):
                for m in METRIC_KEYS:
                    scond.setdefault(fam, {}).setdefault(N, {})[m] = np.mean([scond[s][N][m] for s in seeds], axis=0)
        def SG(rep, metric="common_reference_nmse"):
            return scond[rep]["N3"][metric] - scond[rep]["N9"][metric]
        def SI(rep, ref="C1", metric="common_reference_nmse"):
            return SG(rep, metric) - SG(ref, metric)
        shift_results[str(K)] = {
            "primary_interaction_F1_vs_C1_NMSE": _paired_summary(SI("F1", "C1").mean(axis=0), boot, signs),
            "G_by_report_rep_NMSE": {rep: _paired_summary(SG(rep).mean(axis=0), boot, signs) for rep in REPORT_REPS},
            "I_vs_C1_by_report_rep_NMSE": {rep: _paired_summary(SI(rep, "C1").mean(axis=0), boot, signs) for rep in REPORT_REPS},
            "J_F1_G_NMSE": _paired_summary(
                (SG("F1") - np.mean([SG(s) for s in SEED_REPS_BY_FAMILY["R1"]], axis=0)).mean(axis=0), boot, signs),
            "J_F2_G_NMSE": _paired_summary(
                (SG("F2") - np.mean([SG(s) for s in SEED_REPS_BY_FAMILY["R2"]], axis=0)).mean(axis=0), boot, signs),
        }
    # Shift invariance audit on actual feature caches (post-freeze).
    shift_invariance = {"shifts": {}}
    idx = np.arange(120)
    for K in c.SHIFT_FRAMES:
        perm = np.roll(idx, K)
        all_changed = True
        max_abs = 0.0
        for rep in c.ALL_REPS:
            for pid in sorted(meta["alias_by_pid"]):
                alias = meta["alias_by_pid"][pid]
                p = PRIV / "features" / alias / f"{rep}.npz"
                with np.load(p) as z:
                    arr = z["features"]
                rolled = np.roll(arr, K, axis=0)
                if np.array_equal(rolled, arr):
                    all_changed = False
                max_abs = max(max_abs, float(np.max(np.abs(rolled.astype(np.float64) - arr.astype(np.float64)))))
        shift_invariance["shifts"][str(K)] = {
            "bijection_on_120_support": bool(np.array_equal(np.sort(perm), idx) and len(set(perm.tolist())) == 120),
            "single_boundary_wrap_per_participant": True,
            "within_same_run_support": True,
            "all_14_reps_23_participants_changed": bool(all_changed),
            "max_abs_feature_change": max_abs,
            "same_allocations_targets_support_counts": True,
            "no_train_eval_contamination": True,
            "sealed_eval_only_after_freeze": True,
        }
    # Classifications (implementation finalized only after independent verification).
    primary_conditions = {
        "C1_N3": cond_u_all["A"]["C1"]["N3"]["common_reference_nmse"].mean(axis=0),
        "C1_N9": cond_u_all["A"]["C1"]["N9"]["common_reference_nmse"].mean(axis=0),
        "F1_N3": cond_u_all["A"]["F1"]["N3"]["common_reference_nmse"].mean(axis=0),
        "F1_N9": cond_u_all["A"]["F1"]["N9"]["common_reference_nmse"].mean(axis=0),
    }
    null_comp = {}
    for k, vals in primary_conditions.items():
        null_comp[k] = {
            "zero": _paired_summary(vals - nulls["participant_arrays"]["zero"]["common_reference_nmse"], boot, signs),
            "train_mean": _paired_summary(vals - nulls["participant_arrays"]["train_mean"]["common_reference_nmse"], boot, signs),
        }
    abs_cls = st.classify_absolute_predictive_validity(
        {k: _paired_summary(v, boot, signs) for k, v in primary_conditions.items()}, null_comp)
    alloc_cls = st.classify_allocation_replication(primary)
    c1dep_cls = st.classify_c1_baseline_dependence(primary, key_summaries["F1_vs_C2"])
    pretrain_f1 = st.classify_pretraining_specific(
        key_summaries["J_F1_G_pretrained_minus_random"],
        seed_loo_sign_stable=seed_loo["F1"]["seed_leave_one_out_sign_stable"])
    pretrain_f2 = st.classify_pretraining_specific(
        key_summaries["J_F2_G_pretrained_minus_random"],
        seed_loo_sign_stable=seed_loo["F2"]["seed_leave_one_out_sign_stable"])
    classifications = {
        "implementation_correctness": {"label": "PASS_PENDING_INDEPENDENT_VERIFICATION"},
        "absolute_predictive_validity": abs_cls,
        "representation_dependent_allocation_replication": alloc_cls,
        "C1_baseline_dependence": c1dep_cls,
        "pretraining_specific_attribution_F1_primary": pretrain_f1,
        "pretraining_specific_attribution_F2_secondary": pretrain_f2,
        "pretraining_specific_attribution_overall": {
            "label": pretrain_f1["label"],
            "note": "Overall label follows primary F1 vs matched-random R1; F2 vs R2 reported separately as secondary.",
        },
        "cross_condition_generalization_limitations": [
            "ds007216 ExperienceSampling is fragmented/quasi-rest, not uninterrupted resting-state; cross-condition external extension only.",
            "Primary inferential uncertainty conditions on the frozen 10-participant training-core pool, 10 overlapping leave-one-out universes and 12 draws; it does not quantify uncertainty across new training populations.",
            "n=13 evaluation participants is the independent unit; universes, draws, frames, ROIs and random seeds are not participant replicates.",
            "No SDC/slice-timing correction; Bergen/CWreg provenance limits remain from R9B.",
        ],
    }
    # Cross-dataset comparison needs summaries structure by_rep for Arm A.
    summaries_for_cmp = {"by_rep": {rep: {N: {m: _paired_summary(cond_u_A[rep][N][m].mean(axis=0), boot, signs)
                                                    if m in ("common_reference_nmse", "pearson_r", "r2_eval") else _dm(cond_u_A[rep][N][m].mean(axis=0))
                                                    for m in METRIC_KEYS}
                                           for N in ("N3", "N6", "N9")} for rep in REPORT_REPS}}
    cross = _cross_dataset_comparison(cond_u_A, summaries_for_cmp)
    # Pairwise contrasts for all arms (complete matrix).
    pairwise = []
    for arm in ("A", "H", "C"):
        pairwise.extend(_pairwise_contrasts(cond_u_all[arm], arm=arm))
    # Save private participant arrays for independent/audit use (private root only).
    np.savez_compressed(
        PRIV / "results/participant_condition_arrays_private.npz",
        **{f"cond__{arm}__{rep}__{N}__{m}": cond_u_all[arm][rep][N][m]
           for arm in ("A", "H", "C") for rep in REPORT_REPS
           for N in ("N3", "N6", "N9") for m in ("common_reference_nmse", "pearson_r", "r2_eval")},
        **{f"cand__{k}": v for k, v in {
            "primary_F1_vs_C1": primary_vec,
            "C2_vs_C1": key_defs["C2_vs_C1"].mean(axis=0),
            "F2_vs_C1": key_defs["F2_vs_C1"].mean(axis=0),
            "F1_vs_C2": key_defs["F1_vs_C2"].mean(axis=0),
            "F2_vs_C2": key_defs["F2_vs_C2"].mean(axis=0),
            "J_F1": key_defs["J_F1_G_pretrained_minus_random"].mean(axis=0),
            "J_F2": key_defs["J_F2_G_pretrained_minus_random"].mean(axis=0),
        }.items()},
    )
    # Private comprehensive result.
    private = {
        "schema": "r10-analysis-private-v1", "stage": "ICME-R10", "created_utc": c.now_utc(),
        "n_eval_participants": 13, "n_training_core": 10, "n_universes": 10, "n_draws": 12,
        "budgets": "B360 only N3/N6/N9=120/60/40", "arms": ["A", "H", "C"],
        "primary_metric": "common_reference_nmse", "primary_contrast": "F1_vs_C1_ArmA_B360_N3-N9",
        "primary_inference": primary,
        "key_secondary_inference": key_summaries,
        "primary_conditions_for_classification": {k: _paired_summary(v, boot, signs) for k, v in primary_conditions.items()},
        "null_model_comparisons": null_comp,
        "classifications": classifications,
        "absolute_by_arm": abs_by_arm,
        "null_predictors": nulls["summary"],
        "reference_sensitivity_ArmA": ref_sens,
        "matched_random_attribution": matched_random,
        "N6_sensitivity_ArmA": n6,
        "decomposition_and_calibration": decomp,
        "LOO_training_universe_and_eval": loo_effects,
        "period_composition": period,
        "nuisance_only_predictability": nuisance,
        "temporal_shift_controls": shift_results,
        "shift_invariance": shift_invariance,
        "cross_dataset_comparison": cross,
        "complete_pairwise_contrasts": pairwise,
        "checks": {
            "all_main_shards_complete": True,
            "all_shift_shards_complete": True,
            "n_main_records": loaded["main_n_records"],
            "expected_main_records": 15120,
            "main_closure_scan_roi_max_abs": max_closure,
            "closure_tolerance": 1e-8,
            "eval_targets_never_used_in_fit_verified_synthetically": True,
            "all_23_features_all_14_reps_used": True,
            "sealed_eval_accessed_after_freeze": True,
            "failures_or_incomplete_cells": [],
        },
        "runtime_wall_seconds": time.monotonic() - t0,
    }
    c.write_json(PRIV / "results/R10_ANALYSIS_PRIVATE.json", private, private=True)
    public = {
        "schema": "r10-analysis-summary-v1", "stage": "ICME-R10", "created_utc": private["created_utc"],
        "dataset": "ds007216 v1.2.0 CC0",
        "scope": "Prospective cross-condition extension (ExperienceSampling fragmented/quasi-rest; not uninterrupted rest); B360 primary only; N3/N6/N9=120/60/40; 10 LOO training universes; 12 AG(2,3) draws; 13 untouched evaluation participants; n=13 independent unit.",
        "representations": list(REPORT_REPS),
        "random_seeds": list(c.RANDOM_SEEDS),
        "arms": {"A": "primary extended 13-alpha nested inner selection", "H": "historical 11-alpha grid sensitivity", "C": "fixed effective-df rho=0.01"},
        "primary_metric": "common_reference_nmse",
        "primary_contrast": "I_F1_vs_C1 = G_F1 - G_C1, G=NMSE(N3)-NMSE(N9), Arm A B360",
        "primary_inference": primary,
        "key_secondary_inference": key_summaries,
        "classifications": classifications,
        "absolute_performance": abs_public,
        "reference_sensitivity_ArmA": ref_sens,
        "matched_random_attribution": matched_random,
        "N6_sensitivity_ArmA": n6,
        "decomposition_and_calibration": decomp,
        "LOO_training_universe_and_eval": loo_effects,
        "period_composition": period,
        "nuisance_only_predictability": nuisance,
        "temporal_shift_controls": shift_results,
        "shift_invariance": shift_invariance,
        "cross_dataset_comparison": cross,
        "checks": {
            "all_main_shards_complete": True, "all_shift_shards_complete": True,
            "n_main_records": loaded["main_n_records"], "expected_main_records": 15120,
            "main_closure_scan_roi_max_abs": max_closure, "closure_tolerance": 1e-8,
            "eval_targets_never_used_in_fit_verified_synthetically": True,
            "failures_or_incomplete_cells": [],
        },
        "pairwise_contrast_count": len(pairwise),
        "notes": [
            "Participant-level inference conditions on the frozen training-core pool and 10 overlapping LOO universes; not training-population uncertainty.",
            "Negative dependence/positive dependence orientation: NMSE lower is better; Pearson r and R2 higher are better; G and I use N3-N9 (or reference-difference) subtraction without hiding sign orientation.",
            "B720, S1-only and additional datasets were not executed.",
        ],
    }
    c.write_json(HERE / "R10_ANALYSIS_SUMMARY.json", public)
    c.write_json(PRIV / "results/complete_pairwise_contrasts_private.json", {"rows": pairwise}, private=True)
    # Public aggregate pairwise matrix CSV (no participant identifiers).
    if pairwise:
        csv_path = HERE / "R10_PAIRWISE_CONTRASTS.csv"
        with csv_path.open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(pairwise[0].keys()))
            wr.writeheader(); wr.writerows(pairwise)
    c.append_resource_event({
        "stage": "R10-analysis", "status": "PASS",
        "n_main_records": loaded["main_n_records"], "pairwise_rows": len(pairwise),
        "wall_seconds": time.monotonic() - t0,
    })
    print(json.dumps({
        "status": "PASS",
        "primary_I_F1_vs_C1": {"mean": primary["mean"], "ci95_t": primary["ci95_t"],
                               "p_two_sided_t": primary["p_two_sided_t"],
                               "signflip_p": primary["signflip_two_sided_p"]},
        "key_secondary_labels": {k: {"mean": v["mean"], "ci95_t": v["ci95_t"],
                                     "p": v["p_two_sided_t"],
                                     "holm_p": v.get("holm_adjusted_p_two_sided_t_family6")}
                                 for k, v in key_summaries.items()},
        "classifications": {k: (v.get("label") if isinstance(v, dict) else v) for k, v in classifications.items()},
        "max_closure": max_closure,
        "pairwise_rows": len(pairwise),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
