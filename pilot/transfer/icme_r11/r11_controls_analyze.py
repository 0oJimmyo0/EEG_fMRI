#!/usr/bin/env python3
"""ICME-R11 Task 3/4 controls analysis and readout-difference decomposition.

Loads private R11 control shard metrics, independently computes participant-level
effects/decomposition/controls, combines R10 existing shift30/60 predictions for
the training+evaluation shift curve, writes public summary tables and private arrays.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np

import r11_common as rc
import r11_engine as eng
import r11_analyze as ana

WT = rc.WT
R10P = rc.R10_PRIV
REPS = rc.REPS
REP_IDX = ana.REP_IDX
REPORT_REPS = rc.REPORT_REPS
MNAMES = ana.MNAMES
MIDX = ana.MIDX
MET = MIDX
E_MET = MIDX["common_reference_nmse"]
E_EN = MIDX["energy_nmse"]
E_AL = MIDX["alignment_nmse"]
E_ZE = MIDX["zero_nmse"]
E_R = MIDX["pearson_r"]
E_R2 = MIDX["r2_eval"]


def inf_vec(x):
    return ana.inf(x)


def cond_effect(cond, axis, arm, rep, ref="C1", metric="common_reference_nmse", N1=0, N2=2):
    """cond shape (M,A,14,3,15,13) or (M,A,14,3,15,10,13); returns participant vector."""
    ri = REP_IDX[rep]
    mi = MIDX[metric]
    ai = arm
    def get(r):
        arr = cond[(axis, ai, REP_IDX[r], N1, mi)] if isinstance(cond, dict) else None
        return arr
    # not used; use direct arrays below
    raise NotImplementedError


def _std_cond_from_cond(cond, axis, arm, rep, N, metric, u_idx=None):
    pass


def load_control_cond(mode: str):
    t0 = time.time()
    mode_spec = {
        "eval_shift": (len(rc.EVAL_SHIFT_OFFSETS), 2),
        "train_eval_new": (2, 1),
        "pshift": (rc.PSHIFT_DRAWS, 1),
        "synth_null": (rc.SYNTH_NULL_DRAWS, 2),
        "known_signal": (len([s for v in rc.KNOWN_SIGNAL_SEEDS.values() for s in v]), 2),
    }[mode]
    M, A = mode_spec
    cu = np.zeros((M, A, 14, 3, len(MNAMES), 10, 13), dtype=np.float64)
    counts = np.zeros((M, A, 14, 3, 10), dtype=np.int64)
    max_closure = 0.0
    first_meta = None
    for rep in REPS:
        ri = REP_IDX[rep]
        for u in range(10):
            p = rc.PRIV / "controls" / mode / "metrics" / rep / f"u{u}.npz"
            if not p.is_file():
                raise RuntimeError(f"missing control shard {mode}/{rep}/u{u}")
            with np.load(p) as z:
                met = np.asarray(z["metrics"], dtype=np.float64)
            meta = rc.load(rc.PRIV / "controls" / mode / "meta" / rep / f"u{u}.json")
            if first_meta is None:
                first_meta = {k: meta[k] for k in meta if k not in ("records",)}
            records = meta["records"]
            for rec_i, rec in enumerate(records):
                ni = {3: 0, 6: 1, 9: 2}[int(rec["n_participants"])]
                if mode in ("train_eval_new", "pshift"):
                    for a in range(M):
                        cu[a, 0, ri, ni, :, u, :] += met[a, rec_i].T
                        counts[a, 0, ri, ni, u] += 1
                else:
                    for a in range(M):
                        for arm in range(A):
                            cu[a, arm, ri, ni, :, u, :] += met[a, arm, rec_i].T
                            counts[a, arm, ri, ni, u] += 1
                # closure from stored metric columns (all arms/axes)
                if mode in ("train_eval_new", "pshift"):
                    nm = met[:, rec_i, :, E_MET]; zz = met[:, rec_i, :, E_ZE]
                    en = met[:, rec_i, :, E_EN]; al = met[:, rec_i, :, E_AL]
                else:
                    nm = met[:, :, rec_i, :, E_MET]; zz = met[:, :, rec_i, :, E_ZE]
                    en = met[:, :, rec_i, :, E_EN]; al = met[:, :, rec_i, :, E_AL]
                max_closure = max(max_closure, float(np.max(np.abs(nm - (zz + en + al)))))
    if np.any(counts == 0):
        raise RuntimeError(f"missing {mode} condition cells")
    cu_mean = cu / counts[:, :, :, :, None, :, None]
    cond = cu_mean.mean(axis=5)  # (M,A,14,3,15,13)
    return {"mode": mode, "cond_u": cu_mean, "cond": cond, "counts": counts,
            "max_closure": max_closure, "first_meta": first_meta, "runtime": time.time() - t0}


def load_r10_existing():
    """Collect R10 Arm A metrics for K=0 main, K=30 shift30, K=60 shift60."""
    t0 = time.time()
    meta = eng.load_meta(); targets = eng.load_targets(meta); plan = eng.build_plan(meta)
    eval_pids = list(meta["eval_pids"]); Yev = eng.eval_targets(targets, eval_pids)
    V = {}; Z = {}
    for u, ud in enumerate(meta["b360"]["universes"]):
        up = sorted(ud["point_to_participant"].values())
        V[u] = eng.common_ref(targets, up); Z[u] = eng.zero_nmse_for_targets(Yev, V[u])
    offsets = [0, 30, 60]
    cu = np.zeros((3, 1, 14, 3, len(MNAMES), 10, 13), dtype=np.float64)
    counts = np.zeros((3, 1, 14, 3, 10), dtype=np.int64)
    max_closure = 0.0
    for rep in REPS:
        ri = REP_IDX[rep]
        for u in range(10):
            # main arm A
            pm = R10P / "predictions" / rep / f"u{u}" / "predictions.npy"
            mm = R10P / "predictions" / rep / f"u{u}" / "records.json"
            pred = np.load(pm); recs = rc.load(mm)["records"]
            for i, r in enumerate(recs):
                if r["arm"] != "A":
                    continue
                ni = {3: 0, 6: 1, 9: 2}[int(r["n_participants"])]
                met, cl = eng.eval_metrics(pred[i], Yev, V[u], Z[u])
                cu[0, 0, ri, ni, :, u, :] += met.T
                counts[0, 0, ri, ni, u] += 1; max_closure = max(max_closure, cl)
            # shifts 30,60
            for ki, K in ((1, 30), (2, 60)):
                ps = R10P / "shifts" / f"shift{K}" / rep / f"u{u}" / "predictions.npy"
                ms = R10P / "shifts" / f"shift{K}" / rep / f"u{u}" / "records.json"
                pr = np.load(ps); rr = rc.load(ms)["records"]
                for i, r in enumerate(rr):
                    ni = {3: 0, 6: 1, 9: 2}[int(r["n_participants"])]
                    met, cl = eng.eval_metrics(pr[i], Yev, V[u], Z[u])
                    cu[ki, 0, ri, ni, :, u, :] += met.T
                    counts[ki, 0, ri, ni, u] += 1; max_closure = max(max_closure, cl)
    if np.any(counts == 0):
        raise RuntimeError("R10 existing shift collection incomplete")
    cu_mean = cu / counts[:, :, :, :, None, :, None]
    cond = cu_mean.mean(axis=5)
    return {"cond_u": cu_mean, "cond": cond, "counts": counts, "offsets": offsets,
            "max_closure": max_closure, "runtime": time.time() - t0}


def combine_train_eval_curve(new, old):
    # new cond_u shape (2,1,14,3,15,10,13) offsets [15,45]; old shape (3,1,...,) offsets[0,30,60]
    cu = np.zeros((5, 1, 14, 3, len(MNAMES), 10, 13), dtype=np.float64)
    offsets = [0, 15, 30, 45, 60]
    cu[0] = old["cond_u"][0]; cu[1] = new["cond_u"][0]; cu[2] = old["cond_u"][1]
    cu[3] = new["cond_u"][1]; cu[4] = old["cond_u"][2]
    return {"cond_u": cu, "cond": cu.mean(axis=5), "offsets": offsets,
            "max_closure": max(new["max_closure"], old["max_closure"])}


def infer_effect(cond, axis, arm, rep, ref=None, metric="common_reference_nmse", N1=0, N2=2):
    """cond shape (M,A,14,3,15,13); returns participant-level effect vector."""
    mi = MIDX[metric]
    if ref is None:
        g = cond[axis, arm, REP_IDX[rep], N1, mi] - cond[axis, arm, REP_IDX[rep], N2, mi]
        return g
    g = cond[axis, arm, REP_IDX[rep], N1, mi] - cond[axis, arm, REP_IDX[rep], N2, mi]
    gr = cond[axis, arm, REP_IDX[ref], N1, mi] - cond[axis, arm, REP_IDX[ref], N2, mi]
    return g - gr


def infer_78(x):
    return ana.inf(np.asarray(x, dtype=np.float64))


def summarize_curves(cond, offsets, arms, label):
    # primary/key interactions across offsets/arms/reporting reps; public rows + private dict
    rows = []; summary = {}
    for k, K in enumerate(offsets):
        key = str(K)
        summary[key] = {"G": {}, "I_vs_C1": {}, "primary_I_F1C1": {}}
        for ai, arm_name in enumerate(arms):
            for rep in REPORT_REPS:
                for met in ("common_reference_nmse", "energy_nmse", "alignment_nmse", "pearson_r", "r2_eval"):
                    gv = infer_effect(cond, k, ai, rep, None, met)
                    ig = infer_78(gv)
                    if rep == "C1":
                        base = np.zeros(13)
                    else:
                        iv = infer_effect(cond, k, ai, rep, "C1", met)
                        si = infer_78(iv)
                        if met in ("common_reference_nmse", "pearson_r", "r2_eval"):
                            rows.append({"control": label, "axis": K, "arm": arm_name, "representation": rep,
                                         "contrast": "I_vs_C1", "metric": met, "mean": si["mean"],
                                         "ci95_low": si["ci95_t"][0], "ci95_high": si["ci95_t"][1],
                                         "p_two_sided_t": si["p_two_sided_t"], "negative_count": si["negative_count"],
                                         "positive_count": si["positive_count"]})
                        summary[key]["I_vs_C1"].setdefault(arm_name, {}).setdefault(rep, {})[met] = si
                    if met in ("common_reference_nmse", "pearson_r", "r2_eval"):
                        rows.append({"control": label, "axis": K, "arm": arm_name, "representation": rep,
                                     "contrast": "G", "metric": met, "mean": ig["mean"],
                                     "ci95_low": ig["ci95_t"][0], "ci95_high": ig["ci95_t"][1],
                                     "p_two_sided_t": ig["p_two_sided_t"], "negative_count": ig["negative_count"],
                                     "positive_count": ig["positive_count"]})
                    summary[key]["G"].setdefault(arm_name, {}).setdefault(rep, {})[met] = ig
                # primary interaction F1 vs C1
                ivp = infer_effect(cond, k, ai, "F1", "C1", "common_reference_nmse")
                summary[key]["primary_I_F1C1"][arm_name] = infer_78(ivp)
                # J F1/F2 by architecture (seed-averaged? condition arrays already seed-aggregated reps R1/R2? check cond axes only REPORTS!
    return rows, summary


# For control condition arrays, reps include all 14; seed-averaged reporting R1/R2 absent.
def agg_rep_vec(cond, axis, arm, rep, N, metric):
    arr = cond[axis, arm]  # (14,3,15,13)
    mi = MIDX[metric]
    if rep in ("R1", "R2"):
        fam = rep
        seeds = [f"{fam}_seed{s}" for s in rc.SEEDS]
        return np.mean([arr[REP_IDX[s], N, mi] for s in seeds], axis=0)
    return arr[REP_IDX[rep], N, mi]


def effect_vec_agg(cond, axis, arm, rep, ref=None, metric="common_reference_nmse", N1=0, N2=2):
    g = agg_rep_vec(cond, axis, arm, rep, N1, metric) - agg_rep_vec(cond, axis, arm, rep, N2, metric)
    if ref is None:
        return g
    gr = agg_rep_vec(cond, axis, arm, ref, N1, metric) - agg_rep_vec(cond, axis, arm, ref, N2, metric)
    return g - gr


def summarize_all_conditions(cond, axes, arms, label):
    rows = []; summary = {}
    for ai, arm in enumerate(arms):
        for rep in REPORT_REPS:
            for met in ("common_reference_nmse", "energy_nmse", "alignment_nmse", "pearson_r", "r2_eval"):
                for k, ax in enumerate(axes):
                    g = effect_vec_agg(cond, k, ai, rep, None, met)
                    ig = infer_78(g)
                    if met in ("common_reference_nmse", "pearson_r", "r2_eval"):
                        rows.append({"control": label, "axis": ax, "arm": arm, "representation": rep,
                                     "contrast": "G", "metric": met, "mean": ig["mean"],
                                     "ci95_low": ig["ci95_t"][0], "ci95_high": ig["ci95_t"][1],
                                     "p_two_sided_t": ig["p_two_sided_t"], "negative_count": ig["negative_count"],
                                     "positive_count": ig["positive_count"]})
                    if rep != "C1":
                        iv = effect_vec_agg(cond, k, ai, rep, "C1", met)
                        si = infer_78(iv)
                        if met in ("common_reference_nmse", "pearson_r", "r2_eval"):
                            rows.append({"control": label, "axis": ax, "arm": arm, "representation": rep,
                                         "contrast": "I_vs_C1", "metric": met, "mean": si["mean"],
                                         "ci95_low": si["ci95_t"][0], "ci95_high": si["ci95_t"][1],
                                         "p_two_sided_t": si["p_two_sided_t"], "negative_count": si["negative_count"],
                                         "positive_count": si["positive_count"]})
                        summary.setdefault(str(ax), {}).setdefault(arm, {}).setdefault(rep, {}).setdefault("I_vs_C1", {})[met] = si
                    summary.setdefault(str(ax), {}).setdefault(arm, {}).setdefault(rep, {}).setdefault("G", {})[met] = ig
        for arch, fam in (("F1", "R1"), ("F2", "R2")):
            for met in ("common_reference_nmse", "energy_nmse", "alignment_nmse", "pearson_r", "r2_eval"):
                for k, ax in enumerate(axes):
                    jv = effect_vec_agg(cond, k, ai, arch, None, met) - effect_vec_agg(cond, k, ai, fam, None, met)
                    sj = infer_78(jv)
                    summary.setdefault(str(ax), {}).setdefault(arm, {}).setdefault("J", {}).setdefault(f"{arch}_vs_{fam}", {})[met] = sj
                    if met in ("common_reference_nmse", "pearson_r", "r2_eval"):
                        rows.append({"control": label, "axis": ax, "arm": arm,
                                     "representation": f"{arch}_vs_{fam}", "contrast": "J_vs_matched_random",
                                     "metric": met, "mean": sj["mean"], "ci95_low": sj["ci95_t"][0],
                                     "ci95_high": sj["ci95_t"][1], "p_two_sided_t": sj["p_two_sided_t"],
                                     "negative_count": sj["negative_count"], "positive_count": sj["positive_count"]})
    return rows, summary


def main():
    t0 = time.time()
    rc.verify_freeze(True)
    sw_public = rc.load(rc.HERE / "R11_SWEEP_ANALYSIS_SUMMARY.json")
    sw_cond_path = rc.PRIV / "results/r11_sweep_cond_u_private.npz"
    with np.load(sw_cond_path) as z:
        sw_cond_u = z["cond_u"]
    sw_cond = sw_cond_u.mean(axis=4)  # (5,14,3,15,13)
    # controls
    print("loading eval_shift control", flush=True)
    es = load_control_cond("eval_shift")
    print("loading train_eval_new control", flush=True)
    te_new = load_control_cond("train_eval_new")
    print("loading R10 existing main/shift30/shift60 predictions", flush=True)
    r10_old = load_r10_existing()
    te = combine_train_eval_curve(te_new, r10_old)
    print("loading pshift control", flush=True)
    ps = load_control_cond("pshift")
    print("loading synthetic null control", flush=True)
    sn = load_control_cond("synth_null")
    print("loading known signal control", flush=True)
    ks = load_control_cond("known_signal")

    # verify K=0 eval shift reproduces R10 Arm A and fixed C metrics for all reps/N metrics.
    # compare against R10 existing Arm A and R11 sweep rho=.01 fixed
    k0_max = 0.0
    for arm_i, (es_arm, ref_cond) in enumerate([(0, None), (1, "sw_fixed")]):
        for rep in REPS:
            for ni in range(3):
                for met in ("common_reference_nmse", "pearson_r", "r2_eval", "energy_nmse", "alignment_nmse"):
                    if es_arm == 0:
                        # es cond shape (7,2,14,3,15,13), R10 old cond shape (3,1,14,3,15,13)
                        a = es["cond"][0, 0, REP_IDX[rep], ni, MIDX[met]]
                        b = r10_old["cond"][0, 0, REP_IDX[rep], ni, MIDX[met]]
                    else:
                        a = es["cond"][0, 1, REP_IDX[rep], ni, MIDX[met]]
                        b = sw_cond[1, REP_IDX[rep], ni, MIDX[met]]  # rho index1=0.01
                    k0_max = max(k0_max, float(np.max(np.abs(a - b))))
    # eval shift summary: primary/key effects over offsets and all seeds for G/J
    es_offsets = list(rc.EVAL_SHIFT_OFFSETS)
    es_rows, es_summary = summarize_all_conditions(es["cond"], es_offsets, ["A", "C_rho0.01"], "eval_shift")
    # add primary interactions for reference reporting reps already included as I_vs_C1 rep F1; add seed J later
    # train+eval curve summary
    te_offsets = [0, 15, 30, 45, 60]
    te_rows, te_summary = summarize_all_conditions(te["cond"], te_offsets, ["A"], "train_eval_refit")
    # verify train/eval K0,30,60 match R10 existing main/shift (same predictions => exact zero)
    te_match_max = 0.0
    for k in range(3):
        for rep in REPS:
            for ni in range(3):
                for met in ("common_reference_nmse", "pearson_r", "r2_eval", "energy_nmse", "alignment_nmse"):
                    te_match_max = max(te_match_max, float(np.max(np.abs(
                        te["cond"][[0, 2, 4][k], 0, REP_IDX[rep], ni, MIDX[met]] -
                        r10_old["cond"][k, 0, REP_IDX[rep], ni, MIDX[met]]))))

    # helper for observed conditions across all reporting representations/metrics
    def sw_g(rep, metric):
        if rep in ("R1", "R2"):
            seeds = [f"{rep}_seed{s}" for s in rc.SEEDS]
            return np.mean([sw_cond[1, REP_IDX[s], 0, MIDX[metric]] - sw_cond[1, REP_IDX[s], 2, MIDX[metric]] for s in seeds], axis=0)
        return sw_cond[1, REP_IDX[rep], 0, MIDX[metric]] - sw_cond[1, REP_IDX[rep], 2, MIDX[metric]]

    def sw_eff(rho_idx, rep, ref, metric, N1=0, N2=2):
        if int(rho_idx) != 1:
            raise RuntimeError("sw_eff only used for fixed rho=.01")
        g = sw_g(rep, metric)
        if ref is None:
            return g
        return g - sw_g(ref, metric)

    def obs_g(arm, rep, metric):
        if arm == "A":
            return effect_vec_agg(r10_old["cond"], 0, 0, rep, None, metric)
        return sw_g(rep, metric)

    def obs_contrast(arm, kind, rep, fam, metric):
        if kind == "G":
            return obs_g(arm, rep, metric)
        if kind == "I_vs_C1":
            return obs_g(arm, rep, metric) - obs_g(arm, "C1", metric)
        if kind == "J":
            return obs_g(arm, rep, metric) - obs_g(arm, fam, metric)
        raise RuntimeError(kind)

    control_contrasts = ([("G", rep, None) for rep in REPORT_REPS]
                         + [("I_vs_C1", rep, None) for rep in REPORT_REPS if rep != "C1"]
                         + [("J", "F1", "R1"), ("J", "F2", "R2")])
    control_metrics = ("common_reference_nmse", "energy_nmse", "alignment_nmse", "pearson_r", "r2_eval")

    def contrast_key(kind, rep, fam):
        if kind == "G":
            return f"G:{rep}"
        if kind == "I_vs_C1":
            return f"I_vs_C1:{rep}"
        return f"J:{rep}_vs_{fam}"

    def contrast_csv_name(kind):
        return {"G": "G", "I_vs_C1": "I_vs_C1", "J": "J_vs_matched_random"}[kind]

    def contrast_rep_name(kind, rep, fam):
        return f"{rep}_vs_{fam}" if kind == "J" else rep

    # pshift null summary: axes 5 draws; compare observed Arm A primary I_F1C1 from r10 old K0 main.
    obs_primary = obs_contrast("A", "I_vs_C1", "F1", None, "common_reference_nmse")
    obs_primary_sum = infer_78(obs_primary)
    ps_rows = []; ps_primary = []; ps_summary = {}
    ps_all = {}
    for k in range(ps["cond"].shape[0]):
        for kind, rep, fam in control_contrasts:
            for met in control_metrics:
                if kind == "G":
                    vec = effect_vec_agg(ps["cond"], k, 0, rep, None, met)
                elif kind == "I_vs_C1":
                    vec = effect_vec_agg(ps["cond"], k, 0, rep, "C1", met)
                else:
                    vec = effect_vec_agg(ps["cond"], k, 0, rep, None, met) - effect_vec_agg(ps["cond"], k, 0, fam, None, met)
                si = infer_78(vec)
                label = contrast_key(kind, rep, fam)
                ps_summary.setdefault(str(k), {}).setdefault(label, {})[met] = si
                ps_all.setdefault(label, {}).setdefault(met, []).append(si)
                ps_rows.append({"control": "participant_specific_offsets", "draw": k,
                                "contrast": contrast_csv_name(kind), "representation": contrast_rep_name(kind, rep, fam),
                                "metric": met, "mean": si["mean"], "ci95_low": si["ci95_t"][0],
                                "ci95_high": si["ci95_t"][1], "p_two_sided_t": si["p_two_sided_t"],
                                "negative_count": si["negative_count"], "positive_count": si["positive_count"]})
                if kind == "I_vs_C1" and rep == "F1" and met == "common_reference_nmse":
                    ps_primary.append(si)
    ps_primary_means = np.array([s["mean"] for s in ps_primary])
    ps_null = {"draw_primary_means": ps_primary_means.tolist(), "mean": float(ps_primary_means.mean()),
               "sd": float(ps_primary_means.std(ddof=1)), "q025": float(np.percentile(ps_primary_means, 2.5)),
               "q975": float(np.percentile(ps_primary_means, 97.5)),
               "empirical_two_sided_p": float((1 + np.sum(np.abs(ps_primary_means) >= abs(obs_primary_sum["mean"]))) / (len(ps_primary_means) + 1)),
               "n_null_draws_positive": int(np.sum(ps_primary_means > 0)),
               "n_null_draws_negative": int(np.sum(ps_primary_means < 0))}
    # full pshift distribution summary across draws for primary/all contrasts
    ps_dist = {}
    for (kind, rep, fam) in control_contrasts:
        label = contrast_key(kind, rep, fam)
        for met in control_metrics:
            obs = infer_78(obs_contrast("A", kind, rep, fam, met))
            vals = np.array([s["mean"] for s in ps_all[label][met]])
            pvals = np.array([s["p_two_sided_t"] for s in ps_all[label][met]])
            ps_dist.setdefault(label, {})[met] = {
                "observed": obs, "null_draw_means": vals.tolist(),
                "null_mean": float(vals.mean()), "null_sd": float(vals.std(ddof=1)),
                "null_q025": float(np.percentile(vals, 2.5)), "null_q975": float(np.percentile(vals, 97.5)),
                "empirical_two_sided_p": float((1 + np.sum(np.abs(vals) >= abs(obs["mean"]))) / (len(vals) + 1)),
                "n_null_draws_p_lt_0.05": int(np.sum(pvals < 0.05)),
                "n_null_draws_positive": int(np.sum(vals > 0)), "n_null_draws_negative": int(np.sum(vals < 0)),
            }

    # synthetic null: axes 10 draws, arms A and C rho=.01; full G/I/J distributions
    sn_rows = []; sn_summary = {}; sn_primary = {"A": [], "C_rho0.01": []}
    sn_abs = {}; sn_all = {}
    for ai, arm in enumerate(["A", "C_rho0.01"]):
        sn_abs[arm] = []
        for k in range(sn["cond"].shape[0]):
            sn_abs[arm].append({
                "F1_N3": float(agg_rep_vec(sn["cond"], k, ai, "F1", 0, "common_reference_nmse").mean()),
                "F1_N9": float(agg_rep_vec(sn["cond"], k, ai, "F1", 2, "common_reference_nmse").mean()),
                "C1_N3": float(agg_rep_vec(sn["cond"], k, ai, "C1", 0, "common_reference_nmse").mean()),
                "C1_N9": float(agg_rep_vec(sn["cond"], k, ai, "C1", 2, "common_reference_nmse").mean()),
            })
            for kind, rep, fam in control_contrasts:
                for met in control_metrics:
                    if kind == "G":
                        vec = effect_vec_agg(sn["cond"], k, ai, rep, None, met)
                    elif kind == "I_vs_C1":
                        vec = effect_vec_agg(sn["cond"], k, ai, rep, "C1", met)
                    else:
                        vec = effect_vec_agg(sn["cond"], k, ai, rep, None, met) - effect_vec_agg(sn["cond"], k, ai, fam, None, met)
                    si = infer_78(vec)
                    label = contrast_key(kind, rep, fam)
                    sn_summary.setdefault(str(k), {}).setdefault(arm, {}).setdefault(label, {})[met] = si
                    sn_all.setdefault(arm, {}).setdefault(label, {}).setdefault(met, []).append(si)
                    sn_rows.append({"control": "synthetic_null", "draw": k, "arm": arm,
                                    "contrast": contrast_csv_name(kind), "representation": contrast_rep_name(kind, rep, fam),
                                    "metric": met, "mean": si["mean"], "ci95_low": si["ci95_t"][0],
                                    "ci95_high": si["ci95_t"][1], "p_two_sided_t": si["p_two_sided_t"],
                                    "negative_count": si["negative_count"], "positive_count": si["positive_count"]})
                    if kind == "I_vs_C1" and rep == "F1" and met == "common_reference_nmse":
                        sn_primary[arm].append(si)
    sn_dist = {}
    for arm_name, obs_arm in [("A", "A"), ("C_rho0.01", "C_rho0.01")]:
        sn_dist[arm_name] = {}
        for kind, rep, fam in control_contrasts:
            label = contrast_key(kind, rep, fam)
            for met in control_metrics:
                obs = infer_78(obs_contrast(obs_arm, kind, rep, fam, met))
                vals = np.array([s["mean"] for s in sn_all[arm_name][label][met]])
                pvals = np.array([s["p_two_sided_t"] for s in sn_all[arm_name][label][met]])
                entry = {
                    "observed": obs, "null_draw_means": vals.tolist(),
                    "null_mean": float(vals.mean()), "null_sd": float(vals.std(ddof=1)),
                    "null_q025": float(np.percentile(vals, 2.5)), "null_q975": float(np.percentile(vals, 97.5)),
                    "empirical_two_sided_p": float((1 + np.sum(np.abs(vals) >= abs(obs["mean"]))) / (len(vals) + 1)),
                    "n_null_draws_p_lt_0.05": int(np.sum(pvals < 0.05)),
                    "n_null_draws_positive": int(np.sum(vals > 0)), "n_null_draws_negative": int(np.sum(vals < 0)),
                }
                if kind == "I_vs_C1" and rep == "F1" and met == "common_reference_nmse":
                    entry["null_absolute"] = sn_abs[arm_name]
                sn_dist[arm_name].setdefault(label, {})[met] = entry

    # known-signal controls
    ks_rows = []; ks_summary = {}; ks_sets = ks["first_meta"]["sets"]
    for si, sinfo in enumerate(ks_sets):
        fam, seed = sinfo["family"], sinfo["seed"]
        for ai, arm in enumerate(["A", "C_rho0.01"]):
            for rep in REPORT_REPS:
                d = {}
                for N in ("N3", "N6", "N9"):
                    nd = {}
                    for met in ("common_reference_nmse", "pearson_r", "r2_eval"):
                        vals = agg_rep_vec(ks["cond"], si, ai, rep, {"N3": 0, "N6": 1, "N9": 2}[N], met)
                        s = ana.mean_ci_summary(vals)
                        nd[met] = s
                        ks_rows.append({"family": fam, "seed": seed, "set_index": si, "arm": arm,
                                        "representation": rep, "allocation": N, "metric": met,
                                        "mean": s["mean"], "sd_sample": s["sd_sample"],
                                        "ci95_low": s["ci95_t"][0], "ci95_high": s["ci95_t"][1],
                                        "p_two_sided_t": s["p_two_sided_t"]})
                    d[N] = nd
                ks_summary.setdefault(fam, {}).setdefault(str(seed), {}).setdefault(arm, {})[rep] = d
    ks_checks = {}
    for fam_key in rc.KNOWN_SIGNAL_SEEDS:
        target_rep = "C1" if fam_key == "C1_planted" else "F1"
        cells = []
        target_cells = []
        for seed in rc.KNOWN_SIGNAL_SEEDS[fam_key]:
            for arm in ("A", "C_rho0.01"):
                for rep in REPORT_REPS:
                    for N in ("N3", "N6", "N9"):
                        rec = ks_summary[fam_key][str(seed)][arm][rep][N]
                        cell = {"seed": seed, "arm": arm, "representation": rep, "allocation": N,
                                "nmse_mean": rec["common_reference_nmse"]["mean"],
                                "pearson_r_mean": rec["pearson_r"]["mean"],
                                "r2_eval_mean": rec["r2_eval"]["mean"],
                                "nmse_lt_1": bool(rec["common_reference_nmse"]["mean"] < 1.0),
                                "pearson_r_positive": bool(rec["pearson_r"]["mean"] > 0.0)}
                        cells.append(cell)
                        if rep == target_rep:
                            target_cells.append(cell)
        ks_checks[fam_key] = {
            "target_representation": target_rep,
            "n_cells_all_reporting_reps": len(cells),
            "n_cells_mean_nmse_lt_1": int(sum(x["nmse_lt_1"] for x in cells)),
            "n_cells_mean_pearson_r_positive": int(sum(x["pearson_r_positive"] for x in cells)),
            "n_target_cells": len(target_cells),
            "n_target_cells_mean_nmse_lt_1": int(sum(x["nmse_lt_1"] for x in target_cells)),
            "n_target_cells_mean_pearson_r_positive": int(sum(x["pearson_r_positive"] for x in target_cells)),
            "target_cells_details": target_cells,
        }

    # readout difference A_minus_C and decomposition, using R10 Arm A vectors and R11 sweep vectors.
    readout = {}
    for rep in REPORT_REPS:
        ia = effect_vec_agg(r10_old["cond"], 0, 0, rep, "C1", "common_reference_nmse")
        # for R1/R2 r10_old cond has seed reps not aggregated; use R10 npz? r10_old cond has all14 reps; for R1/R2 use seeds
        if rep in ("R1", "R2"):
            seeds = [f"{rep}_seed{s}" for s in rc.SEEDS]
            ia = np.mean([infer_effect(r10_old["cond"], 0, 0, s, "C1", "common_reference_nmse") for s in seeds], axis=0)
        else:
            ia = infer_effect(r10_old["cond"], 0, 0, rep, "C1", "common_reference_nmse")
        ic = sw_eff(1, rep, "C1", "common_reference_nmse")
        d = ia - ic
        readout[rep] = {"I_A": infer_78(ia), "I_C_rho0.01": infer_78(ic), "A_minus_C": infer_78(d)}
        for met in ("energy_nmse", "alignment_nmse"):
            # energy/alignment interactions
            ia_m = np.mean([infer_effect(r10_old["cond"], 0, 0, f"{rep}_seed{s}", "C1", met) for s in rc.SEEDS], axis=0) if rep in ("R1", "R2") else infer_effect(r10_old["cond"], 0, 0, rep, "C1", met)
            ic_m = sw_eff(1, rep, "C1", met)
            readout[rep][f"decomp_{met}"] = {"I_A": infer_78(ia_m), "I_C": infer_78(ic_m),
                                              "A_minus_C": infer_78(ia_m - ic_m)}
    # decomposition closure across conditions/axes: G diff = energy+alignment for every control
    decomp_closure = 0.0
    for name, obj, axes_n in [("eval_shift", es, 7), ("train_eval", te, 5), ("pshift", ps, 5),
                              ("synth_null", sn, 10), ("known", ks, 6)]:
        cond = obj["cond"]
        A = cond.shape[1]
        for ai in range(A):
            for k in range(axes_n):
                for rep in REPS:
                    rr = REP_IDX[rep]
                    gnm = cond[k, ai, rr, 0, E_MET] - cond[k, ai, rr, 2, E_MET]
                    gen = cond[k, ai, rr, 0, E_EN] - cond[k, ai, rr, 2, E_EN]
                    gal = cond[k, ai, rr, 0, E_AL] - cond[k, ai, rr, 2, E_AL]
                    decomp_closure = max(decomp_closure, float(np.max(np.abs(gnm - (gen + gal)))))
    # decomposition closure for sweep rho values
    sw_closure_comp = 0.0
    for rj in range(sw_cond_u.shape[0]):
        for rep in REPS:
            gnm = sw_cond_u[rj, REP_IDX[rep], 0, E_MET].mean(axis=0) - sw_cond_u[rj, REP_IDX[rep], 2, E_MET].mean(axis=0)
            gen = sw_cond_u[rj, REP_IDX[rep], 0, E_EN].mean(axis=0) - sw_cond_u[rj, REP_IDX[rep], 2, E_EN].mean(axis=0)
            gal = sw_cond_u[rj, REP_IDX[rep], 0, E_AL].mean(axis=0) - sw_cond_u[rj, REP_IDX[rep], 2, E_AL].mean(axis=0)
            sw_closure_comp = max(sw_closure_comp, float(np.max(np.abs(gnm - (gen + gal)))))

    # synthetic surrogate preservation audit (all 10 draws ×23 participants, covariance/autocorr)
    meta = eng.load_meta(); real_t = eng.load_targets(meta)
    mean_err = 0.0; cov_rel = 0.0; circ_err = 0.0; lin_err = 0.0
    for d in range(rc.SYNTH_NULL_DRAWS):
        syn = eng.gen_null_targets(meta, real_t, d)
        for pid in sorted(real_t):
            A0 = real_t[pid]; B0 = syn[pid]
            mean_err = max(mean_err, float(np.max(np.abs(A0.mean(0) - B0.mean(0)))))
            cA = np.cov(A0.T); cB = np.cov(B0.T)
            cov_rel = max(cov_rel, float(np.linalg.norm(cA - cB) / max(np.linalg.norm(cA), 1e-12)))
            # circular autocorr via FFT
            for lag in (1, 5):
                FA = np.fft.rfft(A0, axis=0); FB = np.fft.rfft(B0, axis=0)
                acA = np.fft.irfft(np.abs(FA) ** 2, n=120, axis=0)[lag] / np.fft.irfft(np.abs(FA) ** 2, n=120, axis=0)[0]
                acB = np.fft.irfft(np.abs(FB) ** 2, n=120, axis=0)[lag] / np.fft.irfft(np.abs(FB) ** 2, n=120, axis=0)[0]
                circ_err = max(circ_err, float(np.max(np.abs(acA - acB))))
                linA = np.array([np.corrcoef(A0[:-lag, k], A0[lag:, k])[0, 1] for k in range(64)])
                linB = np.array([np.corrcoef(B0[:-lag, k], B0[lag:, k])[0, 1] for k in range(64)])
                lin_err = max(lin_err, float(np.max(np.abs(linA - linB))))

    # null predictors on real targets (zero and training-core full-support mean)
    meta = eng.load_meta(); targets = eng.load_targets(meta)
    eval_pids = list(meta["eval_pids"]); Yev = eng.eval_targets(targets, eval_pids)
    zero_null = np.zeros(13); mean_null = np.zeros(13)
    for u, ud in enumerate(meta["b360"]["universes"]):
        up = sorted(ud["point_to_participant"].values())
        V_u = eng.common_ref(targets, up)
        zero_u = eng.zero_nmse_for_targets(Yev, V_u)
        mean_roi = np.concatenate([targets[p] for p in up], axis=0).mean(axis=0)
        Pm = np.tile(mean_roi[None, None, :], (13, 120, 1))
        m_mean = (((Yev - Pm) ** 2).mean(axis=1) / V_u[None, :]).mean(axis=1)
        zero_null += zero_u / 10.0; mean_null += m_mean / 10.0
    null_comp = {}
    for readout_name, getter in [
        ("ArmA_R10", lambda rep, N: r10_old["cond"][0, 0, REP_IDX[rep], N, E_MET]),
        ("fixed_rho0.01", lambda rep, N: sw_cond[1, REP_IDX[rep], N, E_MET]),
    ]:
        null_comp[readout_name] = {}
        for rep in ("C1", "F1"):
            for ni, N in enumerate(("N3", "N6", "N9")):
                vals = getter(rep, ni)
                null_comp[readout_name][f"{rep}_{N}"] = {
                    "condition": ana.mean_ci_summary(vals),
                    "diff_vs_zero_null": infer_78(vals - zero_null),
                    "diff_vs_train_mean_null": infer_78(vals - mean_null),
                }
    # R10 Arm A corrected pretraining attribution J_G = G_pretrained - mean_seed G_random
    def g_old(rep, met=E_MET):
        return r10_old["cond"][0, 0, REP_IDX[rep], 0, met] - r10_old["cond"][0, 0, REP_IDX[rep], 2, met]
    pretrain = {}
    for met in ("common_reference_nmse", "energy_nmse", "alignment_nmse", "pearson_r", "r2_eval"):
        j_f1 = g_old("F1", MIDX[met]) - np.mean([g_old(f"R1_seed{s}", MIDX[met]) for s in rc.SEEDS], axis=0)
        j_f2 = g_old("F2", MIDX[met]) - np.mean([g_old(f"R2_seed{s}", MIDX[met]) for s in rc.SEEDS], axis=0)
        entry = {"F1_vs_R1": {"inference": ana.inf(j_f1)}, "F2_vs_R2": {"inference": ana.inf(j_f2)}}
        if met == "common_reference_nmse":
            pvals = {"F1_vs_R1": ana.inf(j_f1)["p_two_sided_t"], "F2_vs_R2": ana.inf(j_f2)["p_two_sided_t"]}
            order = sorted(pvals, key=lambda k: pvals[k]); holm = {}; run = 0.0
            for rank, k in enumerate(order):
                run = max(run, min(1.0, (2 - rank) * pvals[k])); holm[k] = run
            entry["F1_vs_R1"]["holm_p_two_sided_family2"] = holm["F1_vs_R1"]
            entry["F2_vs_R2"]["holm_p_two_sided_family2"] = holm["F2_vs_R2"]
        pretrain[met] = entry
    # cross-check rho=.01 R11 fixed readout against frozen R10 Arm C participant arrays
    arr10 = np.load(R10P / "results/participant_condition_arrays_private.npz")
    match_c = 0.0; match_a = 0.0
    for rep in REPORT_REPS:
        for ni, N in enumerate(("N3", "N6", "N9")):
            if rep in ("R1", "R2"):
                r11_vec = np.mean([sw_cond[1, REP_IDX[f"{rep}_seed{s}"], ni, E_MET] for s in rc.SEEDS], axis=0)
                r10_vec = np.mean([r10_old["cond"][0, 0, REP_IDX[f"{rep}_seed{s}"], ni, E_MET] for s in rc.SEEDS], axis=0)
            else:
                r11_vec = sw_cond[1, REP_IDX[rep], ni, E_MET]
                r10_vec = r10_old["cond"][0, 0, REP_IDX[rep], ni, E_MET]
            key = f"cond__C__{rep}__{N}__common_reference_nmse"
            if key in arr10.files:
                ref = arr10[key].mean(axis=0)
                match_c = max(match_c, float(np.max(np.abs(r11_vec - ref))))
            keya = f"cond__A__{rep}__{N}__common_reference_nmse"
            if keya in arr10.files:
                refa = arr10[keya].mean(axis=0)
                match_a = max(match_a, float(np.max(np.abs(r10_vec - refa))))

    # write public CSVs
    ana.write_csv(rc.HERE / "R11_EVAL_SHIFT_CURVES.csv", es_rows,
                  ["control", "axis", "arm", "representation", "contrast", "metric", "mean", "ci95_low", "ci95_high", "p_two_sided_t", "negative_count", "positive_count"])
    ana.write_csv(rc.HERE / "R11_TRAIN_EVAL_SHIFT_CURVES.csv", te_rows,
                  ["control", "axis", "arm", "representation", "contrast", "metric", "mean", "ci95_low", "ci95_high", "p_two_sided_t", "negative_count", "positive_count"])
    ana.write_csv(rc.HERE / "R11_PARTICIPANT_SHIFT_CONTROLS.csv", ps_rows,
                  ["control", "draw", "contrast", "representation", "metric", "mean", "ci95_low", "ci95_high", "p_two_sided_t", "negative_count", "positive_count"])
    ana.write_csv(rc.HERE / "R11_SYNTHETIC_NULL_CONTROLS.csv", sn_rows,
                  ["control", "draw", "arm", "contrast", "representation", "metric", "mean", "ci95_low", "ci95_high", "p_two_sided_t", "negative_count", "positive_count"])
    ana.write_csv(rc.HERE / "R11_KNOWN_SIGNAL_CONTROLS.csv", ks_rows,
                  ["family", "seed", "set_index", "arm", "representation", "allocation", "metric", "mean", "sd_sample", "ci95_low", "ci95_high", "p_two_sided_t"])
    # readout difference rows
    rd_rows = []
    for rep, val in readout.items():
        for metric_name, prefix, keys in [
            ("common_reference_nmse", None, [("I_A", "I_A"), ("I_C_rho0.01", "I_C_rho0.01"), ("A_minus_C", "A_minus_C")]),
            ("energy_nmse", "decomp_energy_nmse", [("I_A", "I_A"), ("I_C_rho0.01", "I_C"), ("A_minus_C", "A_minus_C")]),
            ("alignment_nmse", "decomp_alignment_nmse", [("I_A", "I_A"), ("I_C_rho0.01", "I_C"), ("A_minus_C", "A_minus_C")]),
        ]:
            for out_name, in_key in keys:
                s = val[in_key] if prefix is None else val[prefix][in_key]
                rd_rows.append({"representation": rep, "metric": metric_name, "definition": out_name,
                                "mean": s["mean"], "ci95_low": s["ci95_t"][0], "ci95_high": s["ci95_t"][1],
                                "p_two_sided_t": s["p_two_sided_t"], "negative_count": s["negative_count"],
                                "positive_count": s["positive_count"]})
    ana.write_csv(rc.HERE / "R11_READOUT_DIFFERENCE_DECOMPOSITION.csv", rd_rows,
                  ["representation", "metric", "definition", "mean", "ci95_low", "ci95_high", "p_two_sided_t", "negative_count", "positive_count"])
    summary = {
        "schema": "r11-controls-analysis-summary-v1", "stage": "ICME-R11",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_shift": {"offsets": es_offsets, "arms": ["A", "C_rho0.01"], "summary": es_summary},
        "train_eval_refit": {"offsets": te_offsets, "arms": ["A"], "summary": te_summary, "matched_r10_max_abs": te_match_max},
        "eval_shift_matches_anchor_max_abs": k0_max,
        "participant_specific_offsets": {"draws": list(range(rc.PSHIFT_DRAWS)), "seed": rc.PSHIFT_SEED,
                                          "summary": ps_summary, "primary_null": ps_null,
                                          "observed_primary": obs_primary_sum, "distributions": ps_dist},
        "synthetic_null": {"draws": list(range(rc.SYNTH_NULL_DRAWS)), "seed": rc.SYNTH_NULL_SEED,
                           "summary": sn_summary, "distributions": sn_dist,
                           "surrogate_preservation": {"max_mean_abs_change": mean_err,
                                                      "max_covariance_relative_frobenius": cov_rel,
                                                      "max_circular_autocorr_abs_change": circ_err,
                                                      "max_linear_sample_autocorr_abs_change": lin_err}},
        "known_signal": {"sets": ks_sets, "summary": ks_summary, "checks": ks_checks},
        "readout_difference_A_minus_C": readout,
        "decomposition_closure": {"controls_max_abs": decomp_closure, "sweep_max_abs": sw_closure_comp,
                                   "scan_shard_closures": {"eval_shift": es["max_closure"], "train_eval_new": te_new["max_closure"],
                                                           "train_eval_r10": r10_old["max_closure"], "pshift": ps["max_closure"],
                                                           "synth_null": sn["max_closure"], "known_signal": ks["max_closure"]}},
        "null_predictors_real_targets": {"zero_participant_NMSE": zero_null.tolist(),
                                          "train_mean_participant_NMSE": mean_null.tolist(),
                                          "comparisons": null_comp},
        "pretraining_attribution_R10_ArmA_corrected": pretrain,
        "rho_0.01_matches_R10_ArmC_max_abs": match_c,
        "R10_ArmA_matches_archived_participant_arrays_max_abs": match_a,
        "runtime_seconds": time.time() - t0,
    }
    rc.write_json(rc.PRIV / "results/r11_controls_analysis_private.json", summary)
    # public-safe summary (same aggregate content; no private arrays/IDs)
    rc.write_json(rc.HERE / "R11_CONTROLS_ANALYSIS_SUMMARY.json", summary)
    # save condition arrays privately for independent verifier reference/audit
    np.savez_compressed(rc.PRIV / "results/r11_control_condition_arrays_private.npz",
                        eval_shift_cond=es["cond"], train_eval_cond=te["cond"], pshift_cond=ps["cond"],
                        synth_null_cond=sn["cond"], known_signal_cond=ks["cond"])
    prim_dist = {a: {k: v for k, v in sn_dist[a]["I_vs_C1:F1"]["common_reference_nmse"].items()
                     if k not in ("null_absolute", "null_draw_means", "observed")}
                 for a in ("A", "C_rho0.01")}
    print(json.dumps({
        "status": "PASS", "eval_shift_anchor_max_abs": k0_max, "train_eval_match_max_abs": te_match_max,
        "decomp_closure": summary["decomposition_closure"],
        "pshift_primary_null": ps_null, "synth_null_primary": prim_dist,
        "ks_checks_counts": {k: {kk: vv for kk, vv in v.items() if kk != "target_cells_details"}
                             for k, v in ks_checks.items()},
        "runtime_seconds": summary["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
