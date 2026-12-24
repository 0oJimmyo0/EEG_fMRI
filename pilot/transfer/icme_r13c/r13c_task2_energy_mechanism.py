#!/usr/bin/env python3
"""ICME-R13C Task 2: Exact R11 prediction-energy / alignment mechanism attribution.

Reconstructs:
  NMSE(pred) - NMSE(zero) = E[pred^2]/V - 2*E[target*pred]/V
and decomposes E[pred^2]/V = E[pred]^2/V (mean/intercept energy) + Var(pred)/V
(prediction variance), and 2*E[y*pred]/V = 2*E[y]*E[pred]/V + 2*Cov(y,pred)/V.

Propagates EVERY component through G, I (F1 vs C1), and D = I_A - I_C across
ALL original & controlled conditions for ds003768 (B270, B180) and ds002725
(B360, B180). Zero modification of frozen R13B artifacts.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
for _d in (str(WT / "pilot/transfer/icme_r13b"), str(WT / "pilot/transfer/p6/p6a1"), str(WT / "pilot/transfer/p6/p6b1"), str(WT / "pilot/transfer/icme_r13a")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import r13b_common as c  # noqa: E402

OUT_DIR = HERE / "results"
COMP_KEYS = (
    "nmse", "nmse_minus_zero",
    "total_energy", "mean_energy", "var_energy",
    "total_align", "mean_align", "cov_align",
    "bias_sq", "scale", "corr",
    "r11_closure_abs", "bsc_closure_abs",
)
CI = {k: i for i, k in enumerate(COMP_KEYS)}
ARMS = ("A", "H", "C", "R100")


def r11_components(pred: np.ndarray, y: np.ndarray, ref_var: np.ndarray) -> np.ndarray:
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(y, dtype=np.float64)
    V = np.asarray(ref_var, dtype=np.float64)
    mu_p = P.mean(axis=0)
    mu_y = Y.mean(axis=0)
    vp = P.var(axis=0, ddof=0)
    vy = Y.var(axis=0, ddof=0)
    sd_p, sd_y = np.sqrt(vp), np.sqrt(vy)
    cov = np.mean((Y - mu_y) * (P - mu_p), axis=0)
    mse = np.mean((Y - P) ** 2, axis=0)
    mse0 = np.mean(Y ** 2, axis=0)

    nmse = float(np.mean(mse / V))
    nmse_0 = float(np.mean(mse0 / V))
    nmse_mz = nmse - nmse_0
    total_energy = float(np.mean(np.mean(P ** 2, axis=0) / V))
    mean_energy = float(np.mean((mu_p ** 2) / V))
    var_energy = float(np.mean(vp / V))
    total_align = float(np.mean(2.0 * np.mean(Y * P, axis=0) / V))
    mean_align = float(np.mean(2.0 * (mu_y * mu_p) / V))
    cov_align = float(np.mean(2.0 * cov / V))
    bias_sq = float(np.mean(((mu_p - mu_y) ** 2) / V))
    scale = float(np.mean(((sd_y - sd_p) ** 2) / V))
    corr = float(np.mean(2.0 * (sd_y * sd_p - cov) / V))
    r11_cl = abs((total_energy - total_align) - nmse_mz)
    bsc_cl = float(np.max(np.abs((mu_p - mu_y) ** 2 + (sd_y - sd_p) ** 2 + 2.0 * (sd_y * sd_p - cov) - mse) / np.maximum(mse, 1e-30)))
    return np.array([
        nmse, nmse_mz, total_energy, mean_energy, var_energy,
        total_align, mean_align, cov_align, bias_sq, scale, corr,
        r11_cl, bsc_cl,
    ], dtype=np.float64)


def p_stat(vec: np.ndarray) -> dict[str, Any]:
    v = np.asarray(vec, dtype=np.float64)
    n = len(v)
    m = float(np.mean(v))
    sd = float(np.std(v, ddof=1)) if n > 1 else 0.0
    if sd <= 0.0:
        t_s, t_p, lo, hi = 0.0, 1.0, m, m
    else:
        tr = stats.ttest_1samp(v, 0.0)
        t_s, t_p = float(tr.statistic), float(tr.pvalue)
        tc = float(stats.t.ppf(0.975, df=n - 1))
        se = sd / math.sqrt(n)
        lo, hi = m - tc * se, m + tc * se
    sf_p, _, _ = c.exact_two_sided_signflip_p(v)
    return {"mean": m, "sd": sd, "ci95_low": lo, "ci95_high": hi, "t_p": t_p, "sf_p": sf_p}


_W2: dict[str, Any] = {}


def _init_w2(b: dict[str, Any]) -> None:
    global _W2
    _W2 = b


def _run_ds68_cond(task: dict[str, Any]) -> dict[str, Any]:
    w = _W2
    budget = task["budget"]
    cond = task["cond"]
    smode = task["smode"]
    sk = int(task["sk"])
    B_int = 270 if budget == "B270" else 180
    rdict = w["r68"]
    ev_pids = w["ev68"]
    targets = w["t68"][budget]
    universes = w["alloc68"][budget]["universes"]
    rv_list = w["rv68"][budget]
    mm = w["mm68"] if smode == "mismatch" else None
    grid_ext = w["grid_ext"]

    # Returns array: (2[F1/C1], 2[N3/N9], 4[A/H/C/R100], 12[eval], n_comp)
    out = np.zeros((2, 2, len(ARMS), len(ev_pids), len(COMP_KEYS)), dtype=np.float64)
    for ri, rep in enumerate(("F1", "C1")):
        feats_raw = c.load_features_for_rep("ds003768", rdict, rep, budget)
        if smode == "eval_only":
            trX = feats_raw
            evX = {p: c.cyclic_temporal_shift(feats_raw[p], sk) for p in ev_pids}
        elif smode == "full_refit":
            trX = {p: c.cyclic_temporal_shift(x, sk) for p, x in feats_raw.items()}
            evX = {p: trX[p] for p in ev_pids}
        else:
            trX = feats_raw
            evX = {p: feats_raw[p] for p in ev_pids}

        u_acc = np.zeros((2, len(ARMS), len(ev_pids), len(COMP_KEYS)), dtype=np.float64)
        for ui, univ in enumerate(universes):
            rv = rv_list[ui]
            d_acc = np.zeros((2, len(ARMS), len(ev_pids), len(COMP_KEYS)), dtype=np.float64)
            for draw in univ["draws"]:
                for ni, n_arm in enumerate(("N3", "N9")):
                    spec = draw["arms"][n_arm]
                    segs = {}
                    for sl, (pid, si) in enumerate(sorted(spec["segments"].items())):
                        off, ln = int(si["offset_in_support"]), int(si["length"])
                        segs[sl] = {"alias": rdict["alias_by_pid"][pid], "x": trX[pid][off:off+ln], "y": targets[pid][off:off+ln], "length": ln}
                    bun = c.fit_all_readout_arms(segs, spec["inner_folds"], B_int, grid_ext, rho_c=0.01, fixed_alpha=100.0)
                    for ei, pid in enumerate(ev_pids):
                        src = mm[pid] if mm is not None else pid
                        for ai, arm in enumerate(ARMS):
                            pr = c.predict_arm_or_null(bun, arm, evX[src])
                            d_acc[ni, ai, ei] += r11_components(pr, targets[pid], rv)
            u_acc += d_acc / float(len(univ["draws"]))
        out[ri] = u_acc / float(len(universes))
    return {"dataset": "ds003768", "budget": budget, "cond": cond, "arr": out}


def _run_ds25_cond(task: dict[str, Any]) -> dict[str, Any]:
    w = _W2
    budget = task["budget"]
    cond = task["cond"]
    smode = task["smode"]
    sk = int(task["sk"])
    lseg = int(task.get("lseg", -1))
    B_int = 360 if budget == "B360" else 180
    S_len = 120 if budget == "B360" else 60
    rdict = w["r25"]
    ev_pids = w["ev25"]
    targets = w["t25"][budget]
    balloc = w["alloc25"][budget]
    rv = w["rv25"][budget]
    mm = w["mm25"] if smode == "mismatch" else None
    grid_ext = w["grid_ext"]

    out = np.zeros((2, 2, len(ARMS), len(ev_pids), len(COMP_KEYS)), dtype=np.float64)
    for ri, rep in enumerate(("F1", "C1")):
        feats_raw = c.load_features_for_rep("ds002725", rdict, rep, budget)
        if smode == "eval_only":
            trX = feats_raw
            evX = {p: c.cyclic_temporal_shift(feats_raw[p], sk) for p in ev_pids}
        elif smode == "full_refit":
            trX = {p: c.cyclic_temporal_shift(x, sk) for p, x in feats_raw.items()}
            evX = {p: trX[p] for p in ev_pids}
        else:
            trX = feats_raw
            evX = {p: feats_raw[p] for p in ev_pids}
        evY = {p: targets[p] for p in ev_pids}
        if smode == "loso":
            km = np.ones(S_len, dtype=bool)
            km[lseg*30:(lseg+1)*30] = False
            evX = {p: evX[p][km] for p in ev_pids}
            evY = {p: evY[p][km] for p in ev_pids}

        # N3 (20 subsets)
        n3_acc = np.zeros((len(ARMS), len(ev_pids), len(COMP_KEYS)), dtype=np.float64)
        for draw in balloc["draws"]:
            spec = draw["n3"]
            segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": trX[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                         "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                    for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
            bun = c.fit_all_readout_arms(segs, spec["inner_folds"], B_int, grid_ext, rho_c=0.01, fixed_alpha=100.0)
            for ei, pid in enumerate(ev_pids):
                src = mm[pid] if mm is not None else pid
                for ai, arm in enumerate(ARMS):
                    n3_acc[ai, ei] += r11_components(c.predict_arm_or_null(bun, arm, evX[src]), evY[pid], rv)
        out[ri, 0] = n3_acc / 20.0

        # Canonical N6 (2 unique fits)
        n6_acc = np.zeros((len(ARMS), len(ev_pids), len(COMP_KEYS)), dtype=np.float64)
        for ck in sorted(balloc["canonical_n6_fits"].keys()):
            spec = balloc["canonical_n6_fits"][ck]
            segs = {sl: {"alias": rdict["alias_by_pid"][pid], "x": trX[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                         "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                    for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
            bun = c.fit_all_readout_arms(segs, spec["inner_folds"], B_int, grid_ext, rho_c=0.01, fixed_alpha=100.0)
            for ei, pid in enumerate(ev_pids):
                src = mm[pid] if mm is not None else pid
                for ai, arm in enumerate(ARMS):
                    n6_acc[ai, ei] += r11_components(c.predict_arm_or_null(bun, arm, evX[src]), evY[pid], rv)
        out[ri, 1] = n6_acc / 2.0
    return {"dataset": "ds002725", "budget": budget, "cond": cond, "arr": out}


def summarize_decomp(arr: np.ndarray) -> dict[str, Any]:
    """arr shape: (2[F1/C1], 2[N3/Nmax], 4[A/H/C/R100], n_eval, n_comp)."""
    a_i, c_i = 0, 2
    res: dict[str, Any] = {"max_r11_closure_abs": float(np.max(arr[..., CI["r11_closure_abs"]])),
                           "max_bsc_closure_rel": float(np.max(arr[..., CI["bsc_closure_abs"]]))}
    for ck in ("nmse_minus_zero", "total_energy", "mean_energy", "var_energy", "total_align", "mean_align", "cov_align", "bias_sq", "scale", "corr"):
        ci = CI[ck]
        g_f1_A = arr[0, 0, a_i, :, ci] - arr[0, 1, a_i, :, ci]
        g_c1_A = arr[1, 0, a_i, :, ci] - arr[1, 1, a_i, :, ci]
        g_f1_C = arr[0, 0, c_i, :, ci] - arr[0, 1, c_i, :, ci]
        g_c1_C = arr[1, 0, c_i, :, ci] - arr[1, 1, c_i, :, ci]
        I_A = g_f1_A - g_c1_A
        I_C = g_f1_C - g_c1_C
        D = I_A - I_C
        res[ck] = {"I_A": p_stat(I_A), "I_C": p_stat(I_C), "D": p_stat(D)}
    # Check cancellation between energy and -align in D
    e_m = res["total_energy"]["D"]["mean"]
    a_m = -res["total_align"]["D"]["mean"]
    d_m = res["nmse_minus_zero"]["D"]["mean"]
    res["D_energy_minus_align_check"] = {
        "energy_contrib": e_m, "neg_align_contrib": a_m,
        "sum": e_m + a_m, "D_nmse_minus_zero": d_m,
        "abs_diff": abs((e_m + a_m) - d_m),
        "cancellation_ratio": abs(e_m + a_m) / max(abs(e_m) + abs(a_m), 1e-30),
    }
    return res


def main() -> None:
    t0 = time.time()
    cfg = c.load_cfg()
    roles, alloc = c.load_roles_and_allocations()
    r68, r25 = roles["ds003768"], roles["ds002725"]
    ev68 = sorted(r68["untouched_eval_ids"])
    ev25 = sorted(r25["untouched_eval_ids"])
    tr25 = sorted(r25["train_core_ids"])

    # Load targets (read-only)
    t68_270 = c.load_targets_support("ds003768", r68, "B270", pathlib.Path(__file__).name)
    t68_180 = {}
    for p in sorted(r68["train_core_ids"] + ev68):
        pi, si = list(r68["support_indices_B270"][p]), list(r68["support_indices_B180"][p])
        t68_180[p] = t68_270[p][[pi.index(x) for x in si]].copy()
    t25_360 = c.load_targets_support("ds002725", r25, "B360", pathlib.Path(__file__).name)
    t25_180 = {}
    for p in sorted(tr25 + ev25):
        pi, si = list(r25["support_indices_B360"][p]), list(r25["support_indices_B180"][p])
        t25_180[p] = t25_360[p][[pi.index(x) for x in si]].copy()

    rv68 = {
        b: [np.concatenate([({"B270": t68_270, "B180": t68_180}[b])[p] for p in sorted(u["point_to_participant"].values())], axis=0).var(axis=0, ddof=0)
            for u in alloc["ds003768"][b]["universes"]]
        for b in ("B270", "B180")
    }
    rv25 = {
        b: np.concatenate([({"B360": t25_360, "B180": t25_180}[b])[p] for p in tr25], axis=0).var(axis=0, ddof=0)
        for b in ("B360", "B180")
    }

    w_bundle = {
        "r68": r68, "r25": r25, "ev68": ev68, "ev25": ev25,
        "t68": {"B270": t68_270, "B180": t68_180},
        "t25": {"B360": t25_360, "B180": t25_180},
        "alloc68": alloc["ds003768"], "alloc25": alloc["ds002725"],
        "rv68": rv68, "rv25": rv25,
        "mm68": c.participant_mismatch_map(ev68), "mm25": c.participant_mismatch_map(ev25),
        "grid_ext": cfg["readouts"]["alpha_grid_extended"],
    }

    tasks68 = []
    for b, ks in (("B270", [30, 45]), ("B180", [15, 30])):
        tasks68.append({"budget": b, "cond": "orig", "smode": "none", "sk": 0})
        for k in ks:
            tasks68.append({"budget": b, "cond": f"eval_shift_k{k}", "smode": "eval_only", "sk": k})
            tasks68.append({"budget": b, "cond": f"full_shift_k{k}", "smode": "full_refit", "sk": k})
        tasks68.append({"budget": b, "cond": "mismatch_derange", "smode": "mismatch", "sk": 0})

    tasks25 = []
    for b, ks, ns in (("B360", [30, 60], 4), ("B180", [15, 30], 2)):
        tasks25.append({"budget": b, "cond": "orig", "smode": "none", "sk": 0})
        for k in ks:
            tasks25.append({"budget": b, "cond": f"eval_shift_k{k}", "smode": "eval_only", "sk": k})
            tasks25.append({"budget": b, "cond": f"full_shift_k{k}", "smode": "full_refit", "sk": k})
        tasks25.append({"budget": b, "cond": "mismatch_derange", "smode": "mismatch", "sk": 0})
        for s in range(ns):
            tasks25.append({"budget": b, "cond": f"loso_seg{s}", "smode": "loso", "sk": 0, "lseg": s})

    print(f"[Task 2] Running {len(tasks68)} ds003768 + {len(tasks25)} ds002725 R11 energy-decomposition conditions (workers=8)...", flush=True)
    res68: dict[str, dict[str, np.ndarray]] = {"B270": {}, "B180": {}}
    res25: dict[str, dict[str, np.ndarray]] = {"B360": {}, "B180": {}}
    with ProcessPoolExecutor(max_workers=8, initializer=_init_w2, initargs=(w_bundle,)) as ex:
        futs = [ex.submit(_run_ds68_cond, t) for t in tasks68] + [ex.submit(_run_ds25_cond, t) for t in tasks25]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r["dataset"] == "ds003768":
                res68[r["budget"]][r["cond"]] = r["arr"]
            else:
                res25[r["budget"]][r["cond"]] = r["arr"]
            if i % 6 == 0 or i == len(futs):
                print(f"  [Task 2] {i}/{len(futs)} conditions done (last={r['dataset']}/{r['budget']}/{r['cond']})", flush=True)

    # Save private participant-level arrays for Task 3 paired diffs
    priv_out = WT.parent / "runs/icme-r13c-internal"
    priv_out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"schema": "icme-r13c-task2-energy-mechanism-v1", "created_utc": c.utc(), "wall_s": round(time.time() - t0, 2), "ds003768": {}, "ds002725": {}}
    for ds, rmap in (("ds003768", res68), ("ds002725", res25)):
        for b, cmap in rmap.items():
            summary[ds][b] = {cond: summarize_decomp(arr) for cond, arr in sorted(cmap.items())}
            np.savez_compressed(priv_out / f"{ds}_{b}_energy_arrays_private.npz", **{k: v for k, v in cmap.items()})

    # Also print paired D_orig - D_ctrl (Task 3 control-contrast summary) into a dedicated receipt
    ctrl_contrasts: dict[str, Any] = {"schema": "icme-r13c-task3-paired-control-contrasts-v1", "created_utc": c.utc(), "ds003768": {}, "ds002725": {}}
    def D_vec_from_arr(arr: np.ndarray) -> np.ndarray:
        a_i, c_i, ci = 0, 2, CI["nmse_minus_zero"]
        return ((arr[0, 0, a_i, :, ci] - arr[0, 1, a_i, :, ci]) - (arr[1, 0, a_i, :, ci] - arr[1, 1, a_i, :, ci])) - \
               ((arr[0, 0, c_i, :, ci] - arr[0, 1, c_i, :, ci]) - (arr[1, 0, c_i, :, ci] - arr[1, 1, c_i, :, ci]))

    for ds, rmap in (("ds003768", res68), ("ds002725", res25)):
        for b, cmap in rmap.items():
            d0 = D_vec_from_arr(cmap["orig"])
            items = {}
            raw_ps = {}
            for cond, arr in sorted(cmap.items()):
                if cond == "orig":
                    continue
                dc = D_vec_from_arr(arr)
                diff = d0 - dc
                st_diff = p_stat(diff)
                st_ctrl = p_stat(dc)
                items[cond] = {"D_control": st_ctrl, "D_orig_minus_control": st_diff}
                raw_ps[cond] = st_diff["t_p"]
            adj = c.holm_adjust(raw_ps)
            for cond in items:
                items[cond]["D_orig_minus_control"]["holm_p_t"] = adj[cond]
            ctrl_contrasts[ds][b] = {"D_orig": p_stat(d0), "controls": items}

    c.write_json(OUT_DIR / "r13c_task2_energy_mechanism_summary.json", summary)
    c.write_json(OUT_DIR / "r13c_task3_paired_control_contrasts.json", ctrl_contrasts)
    print(f"TASK2_AND_TASK3_CONTROLS_DONE wall_s={summary['wall_s']}", flush=True)


if __name__ == "__main__":
    main()
