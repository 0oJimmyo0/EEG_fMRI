"""A3-10B-R versioned correction: recompute all 840 runs from raw saved logits and authoritative manifests.

Fixes confirmed defects D1-D3 in a3_10b_analyze.py without modifying any historical A3-10B artifact:
  - D1: Loads authoritative block_id -> shape from comm_fixed_blocks_private_v1.json (NOT block_id prefix).
  - D2: Applies exact distinguishing-state masks (up=01/10, down=00/11; 2,736 rows each; 0.05 weight/shape).
  - D3: Separates overall (5,472), distinguishing (2,736), and complement (2,736) metrics and uses
        comparable distinguishing populations for transfer diagnostics.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import itertools
import json
import math
import os
import re
import time

import numpy as np
from scipy import stats

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_10A = os.path.join(DATA, "paper_a-a3_10a")
PRIV_10B = os.path.join(DATA, "paper_a-a3_10b")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
SUP_9D = os.path.join(PRIV_9D, "comm_supports_private")
RUN_DIR = os.path.join(PRIV_10B, "runs")

SEEDS = [42, 1027, 3407, 67, 666]
DIRECTIONS = ["up", "down"]
ASSIGNMENTS = [0, 1, 2]
KS = [1, 10, 170]
ALPHAS = [0.01, 0.10]
TARGETS = ["color_diff", "texture_diff"]
PRIMARY_EPOCHS = [1, 2, 5, 10, 20]
LN2 = math.log(2.0)
MATERIAL_REF = 0.05
CORRECTION_PROTO = os.path.join(P, "A3_10B_R_FROZEN_CORRECTION.json")


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atag(alpha: float) -> str:
    return f"{alpha:.2f}".replace(".", "p")


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [0.0] * m
    run = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        run = max(run, val)
        out[idx] = run
    return out


def contrast_stats(d: np.ndarray, alternative: str) -> dict:
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    assert n == 10
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    t = mean / se if se > 0 else float("nan")
    df = n - 1
    p = float(stats.t.sf(t, df)) if alternative == "greater" else float(2.0 * stats.t.sf(abs(t), df))
    tc = float(stats.t.ppf(0.975, df))
    ci = [mean - tc * se, mean + tc * se]
    signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
    fm = (signs @ d) / n
    psf = float(np.mean(fm >= mean - 1e-12)) if alternative == "greater" else float(np.mean(np.abs(fm) >= abs(mean) - 1e-12))
    loso = []
    for i in range(n):
        sub = np.delete(d, i)
        sm = float(sub.mean())
        ssd = float(sub.std(ddof=1))
        sse = ssd / math.sqrt(len(sub))
        st = sm / sse if sse > 0 else float("nan")
        sp = float(stats.t.sf(st, len(sub) - 1)) if alternative == "greater" else float(2.0 * stats.t.sf(abs(st), len(sub) - 1))
        loso.append({"dropped_shape": i, "mean": sm, "p_raw": sp, "reject_0p05": bool(sp < 0.05)})
    return {
        "mean": mean, "sd": sd, "se": se, "t": t, "df": df,
        "p_raw": p, "ci95": ci, "ci95_low": ci[0], "ci95_high": ci[1],
        "exact_signflip_p": psf, "alternative": alternative,
        "material_ref_0p05_gt": bool(mean > MATERIAL_REF),
        "ci_low_gt_material_ref_0p05": bool(ci[0] > MATERIAL_REF),
        "loso": loso,
        "loso_mean_min": min(x["mean"] for x in loso),
        "loso_mean_max": max(x["mean"] for x in loso),
        "loso_n_reject_0p05": sum(1 for x in loso if x["reject_0p05"]),
    }


def w_nll(s: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * (np.logaddexp(0.0, s) - y * s)) / w.sum())


def w_acc_half(s: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    c = np.where(s == 0.0, 0.5, ((s > 0.0) == (y == 1)).astype(np.float64))
    return float(np.sum(w * c) / w.sum())


def w_auc(s: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(s, kind="mergesort")
    ss, yy, ww = s[o], y[o], w[o]
    starts = np.r_[0, np.where(ss[1:] != ss[:-1])[0] + 1]
    gn = np.add.reduceat(ww * (1 - yy), starts)
    gp = np.add.reduceat(ww * yy, starts)
    before = np.r_[0.0, np.cumsum(gn)[:-1]]
    den = float((ww * yy).sum()) * float((ww * (1 - yy)).sum())
    return float(np.sum(gp * (before + 0.5 * gn)) / den) if den > 0 else float("nan")


def all_specs() -> list[dict]:
    specs = []
    for arm in ("FUSE2", "ADD2"):
        for k in KS:
            variant = "k10_sm" if k == 10 else "primary"
            for alpha in ALPHAS:
                for direction in DIRECTIONS:
                    for seed in SEEDS:
                        for assignment in ASSIGNMENTS:
                            for target in TARGETS:
                                specs.append({
                                    "variant": variant, "arm": arm, "target": target,
                                    "direction": direction, "alpha": alpha, "k": k,
                                    "seed": seed, "assignment": assignment,
                                })
    for alpha in ALPHAS:
        for direction in DIRECTIONS:
            for seed in SEEDS:
                for assignment in ASSIGNMENTS:
                    for target in TARGETS:
                        specs.append({
                            "variant": "k10_orig_rr", "arm": "FUSE2", "target": target,
                            "direction": direction, "alpha": alpha, "k": 10,
                            "seed": seed, "assignment": assignment,
                        })
    return specs


def run_dir(spec: dict) -> str:
    return os.path.join(
        RUN_DIR, spec["variant"], spec["arm"], spec["target"], spec["direction"],
        f"a{atag(spec['alpha'])}", f"k{spec['k']}", f"seed{spec['seed']}", f"assign{spec['assignment']}"
    )


def parse_optimizer_provenance() -> dict[tuple, str]:
    pat = re.compile(r"^\[done ([^/]+)/([^/]+)/([^/]+)/([^/]+)/a([^/]+)/k(\d+)/s(\d+)/a(\d+)\]")
    prov = {}
    for fn, flag in [("shard0.log", "fused_false"), ("shard1.log", "fused_false"), ("solo_fused.log", "fused_true")]:
        fp = os.path.join(PRIV_10B, fn)
        for line in open(fp):
            m = pat.match(line)
            if m:
                var, arm, tgt, direc, at, k, sd, ag = m.groups()
                alpha = float(at.replace("p", "."))
                prov[(arm, var, tgt, direc, alpha, int(k), int(sd), int(ag))] = flag
    # The 2 pre-gathered smoke runs skipped by solo_fused.log were run with fused=False
    for arm in ("FUSE2", "ADD2"):
        key = (arm, "primary", "color_diff", "up", 0.01, 1, 42, 0)
        if key not in prov:
            prov[key] = "fused_false_smoke"
    return prov


def main() -> None:
    t0 = time.time()
    c0 = time.process_time()

    # Authoritative manifests
    inv = json.load(open(os.path.join(PRIV_10A, "inventory_private_v1.json")))
    fb = json.load(open(os.path.join(PRIV_9D, "comm_fixed_blocks_private_v1.json")))
    ev_blocks = fb["roles"]["evaluation"]["blocks"]
    bmap = {b["block_id"]: int(b["shape"]) for b in ev_blocks}
    assert len(bmap) == 171 and set(bmap.values()) == set(range(10))

    all_ids = inv["all_block_ids"]
    block_index = {b: i for i, b in enumerate(all_ids)}
    all_ids_set = set(all_ids)

    rz = np.load(os.path.join(SUP_9D, "fixed_evaluation_rows.npz"))
    ev_bids = [str(x) for x in rz["block_id"].tolist()]
    assert len(ev_bids) == 5472 and set(ev_bids) == set(bmap.keys())
    true_shape = np.asarray([bmap[b] for b in ev_bids], dtype=np.int64)
    st = rz["state"].astype(str)
    w = rz["weight"].astype(np.float64)
    yC = rz["y_color_diff"].astype(np.int64)
    yT = rz["y_texture_diff"].astype(np.int64)

    # Verify exact evaluation weights & masks
    dist_masks = {"up": np.isin(st, ["01", "10"]), "down": np.isin(st, ["00", "11"])}
    comp_masks = {"up": np.isin(st, ["00", "11"]), "down": np.isin(st, ["01", "10"])}
    assert int(dist_masks["up"].sum()) == 2736 and int(dist_masks["down"].sum()) == 2736
    assert abs(float(w.sum()) - 1.0) < 1e-12
    for sh in range(10):
        sm = (true_shape == sh)
        assert abs(float(w[sm].sum()) - 0.1) < 1e-12
        assert abs(float(w[sm & dist_masks["up"]].sum()) - 0.05) < 1e-12
        assert abs(float(w[sm & dist_masks["down"]].sum()) - 0.05) < 1e-12
        assert abs(float(w[sm & comp_masks["up"]].sum()) - 0.05) < 1e-12
        assert abs(float(w[sm & comp_masks["down"]].sum()) - 0.05) < 1e-12

    shape_masks = {sh: (true_shape == sh) for sh in range(10)}
    by_block = collections.defaultdict(list)
    for idx, b in enumerate(ev_bids):
        by_block[b].append(idx)
    by_block = {b: np.asarray(v, dtype=np.int64) for b, v in by_block.items()}

    # Load q0/q1 endpoint supports for transfer diagnostics
    sup = {}
    for qname in ("q0", "q1"):
        z = np.load(os.path.join(SUP_9D, f"seed42_{qname}.npz"))
        sup[qname] = {
            "yC": z["y_color_diff"].astype(np.int64),
            "yT": z["y_texture_diff"].astype(np.int64),
            "w": z["weight_q"].astype(np.float64),
        }

    prov = parse_optimizer_provenance()
    specs = all_specs()
    assert len(specs) == 840

    shape_rows = []
    diag_rows = []
    epoch_rows = []
    A_dist = {}
    A_over = {}
    A_comp = {}
    M_run = {}
    add2_max_u_overall = -1e9
    add2_max_block_viol = 0.0
    max_id_err = 0.0

    for spec in specs:
        arm, var, target, direction = spec["arm"], spec["variant"], spec["target"], spec["direction"]
        alpha, k, seed, assignment = float(spec["alpha"]), int(spec["k"]), int(spec["seed"]), int(spec["assignment"])
        key = (arm, var, target, direction, alpha, k, seed, assignment)
        opt_flag = prov.get(key, "unknown")
        assert opt_flag != "unknown", f"Missing optimizer provenance for {key}"

        p = run_dir(spec)
        evz = np.load(os.path.join(p, "eval_logits.npz"))
        dz = np.load(os.path.join(p, "diag_epoch20_logits.npz"))
        meta = json.load(open(os.path.join(p, "meta.json")))
        assert meta["status"] == "A3_10B_RUN_COMPLETE"

        y_int = yC if target == "color_diff" else yT
        y_alt = yT if target == "color_diff" else yC
        dm = dist_masks[direction]
        cm = comp_masks[direction]

        z20 = evz["evaluation_epoch20"]
        s20 = z20[:, 1].astype(np.float64) - z20[:, 0].astype(np.float64)

        # Overall, distinguishing, complement metrics
        ov_acc = w_acc_half(s20, y_int, w)
        ov_nll = w_nll(s20, y_int, w)
        ov_u = LN2 - ov_nll
        ov_auc = w_auc(s20, y_int, w)
        ds_acc = w_acc_half(s20[dm], y_int[dm], w[dm])
        ds_nll = w_nll(s20[dm], y_int[dm], w[dm])
        ds_u = LN2 - ds_nll
        ds_auc = w_auc(s20[dm], y_int[dm], w[dm])
        cp_acc = w_acc_half(s20[cm], y_int[cm], w[cm])
        cp_nll = w_nll(s20[cm], y_int[cm], w[cm])
        cp_u = LN2 - cp_nll
        cp_auc = w_auc(s20[cm], y_int[cm], w[cm])

        # Four-state means & exact identities on overall evaluation
        mu = {c: float(np.sum(w[st == c] * s20[st == c]) / np.sum(w[st == c])) for c in ("00", "01", "10", "11")}
        DC = 0.5 * (mu["10"] + mu["11"] - mu["00"] - mu["01"])
        DT = 0.5 * (mu["01"] + mu["11"] - mu["00"] - mu["10"])
        DCT = mu["11"] - mu["10"] - mu["01"] + mu["00"]
        M_lc = float(np.sum(w * (np.logaddexp(0.5 * s20, -0.5 * s20) - LN2)) / w.sum())
        UC = LN2 - w_nll(s20, yC, w)
        UT = LN2 - w_nll(s20, yT, w)
        max_id_err = max(max_id_err, abs(UC - (DC / 4.0 - M_lc)), abs(UT - (DT / 4.0 - M_lc)), abs((UC - UT) - (DC - DT) / 4.0))

        if arm == "ADD2":
            add2_max_u_overall = max(add2_max_u_overall, ov_u)
            el = np.logaddexp(0.0, s20) - y_int * s20
            for idxs in by_block.values():
                bnll = float(np.sum(w[idxs] * el[idxs]) / w[idxs].sum())
                add2_max_block_viol = max(add2_max_block_viol, max(0.0, LN2 - bnll))

        # Per-shape distinguishing, overall, and complement accuracy across ALL 10 TRUE shapes
        dv = np.zeros(10, dtype=np.float64)
        ov = np.zeros(10, dtype=np.float64)
        cv = np.zeros(10, dtype=np.float64)
        for sh in range(10):
            sm = shape_masks[sh]
            smd = sm & dm
            smc = sm & cm
            dv[sh] = w_acc_half(s20[smd], y_int[smd], w[smd])
            ov[sh] = w_acc_half(s20[sm], y_int[sm], w[sm])
            cv[sh] = w_acc_half(s20[smc], y_int[smc], w[smc])
            shape_rows.append({
                "arm": arm, "variant": var, "target": target, "direction": direction,
                "alpha": alpha, "k": k, "seed": seed, "assignment": assignment,
                "optimizer_flag": opt_flag, "shape": sh,
                "distinguishing_accuracy": dv[sh],
                "overall_accuracy": ov[sh],
                "complement_accuracy": cv[sh],
                "distinguishing_nll": w_nll(s20[smd], y_int[smd], w[smd]),
                "overall_nll": w_nll(s20[sm], y_int[sm], w[sm]),
                "complement_nll": w_nll(s20[smc], y_int[smc], w[smc]),
            })
        A_dist[key] = dv
        A_over[key] = ov
        A_comp[key] = cv

        # Verify shape-equal weighted average of per-shape == global metric
        assert abs(float(dv.mean()) - ds_acc) <= 1e-12
        assert abs(float(ov.mean()) - ov_acc) <= 1e-12
        assert abs(float(cv.mean()) - cp_acc) <= 1e-12

        M_run[key] = {
            "overall_acc": ov_acc, "overall_nll": ov_nll, "overall_u": ov_u, "overall_auroc": ov_auc,
            "dist_acc": ds_acc, "dist_nll": ds_nll, "dist_u": ds_u, "dist_auroc": ds_auc,
            "comp_acc": cp_acc, "comp_nll": cp_nll, "comp_u": cp_u, "comp_auroc": cp_auc,
            "DC": DC, "DT": DT, "DCT": DCT,
        }

        # Epoch trajectories (separated overall/distinguishing/complement)
        hist_by_ep = {int(h["epoch"]): h for h in meta["history"]}
        for ep in PRIMARY_EPOCHS:
            zep = evz[f"evaluation_epoch{ep}"]
            sep = zep[:, 1].astype(np.float64) - zep[:, 0].astype(np.float64)
            h = hist_by_ep[ep]
            epoch_rows.append({
                "arm": arm, "variant": var, "target": target, "direction": direction,
                "alpha": alpha, "k": k, "seed": seed, "assignment": assignment,
                "epoch": ep,
                "dist_eval_acc": w_acc_half(sep[dm], y_int[dm], w[dm]),
                "dist_eval_nll": w_nll(sep[dm], y_int[dm], w[dm]),
                "comp_eval_acc": w_acc_half(sep[cm], y_int[cm], w[cm]),
                "comp_eval_nll": w_nll(sep[cm], y_int[cm], w[cm]),
                "overall_eval_acc": w_acc_half(sep, y_int, w),
                "overall_eval_nll": w_nll(sep, y_int, w),
                "train_loss": float(h["train_loss"]),
                "bg_loss": float(h["bg_loss"]),
                "dist_loss": float(h["dist_loss"]),
            })

        # Comparable transfer diagnostics (distinguishing populations ONLY)
        skey = f"{seed}|{direction}|a{assignment}"
        srec = inv["streams"][skey]
        sel_ids = srec[f"s{k}_block_ids"]
        unsel_ids = sorted(all_ids_set - set(srec["s170_block_ids"]))
        assert len(unsel_ids) == 1530

        dist_sup = sup["q1" if direction == "up" else "q0"]
        bg_sup = sup["q0" if direction == "up" else "q1"]
        yk = "yC" if target == "color_diff" else "yT"
        yd, wd = dist_sup[yk], dist_sup["w"]
        yb, wb = bg_sup[yk], bg_sup["w"]

        sd_all = dz["dist_all"][:, 1].astype(np.float64) - dz["dist_all"][:, 0].astype(np.float64)
        sb_all = dz["bg_all"][:, 1].astype(np.float64) - dz["bg_all"][:, 0].astype(np.float64)
        sel_idx = np.concatenate([np.arange(block_index[b] * 16, block_index[b] * 16 + 16, dtype=np.int64) for b in sel_ids])
        unsel_idx = np.concatenate([np.arange(block_index[b] * 16, block_index[b] * 16 + 16, dtype=np.int64) for b in unsel_ids])

        sel_acc = w_acc_half(sd_all[sel_idx], yd[sel_idx], wd[sel_idx])
        sel_nll = w_nll(sd_all[sel_idx], yd[sel_idx], wd[sel_idx])
        unsel_acc = w_acc_half(sd_all[unsel_idx], yd[unsel_idx], wd[unsel_idx])
        unsel_nll = w_nll(sd_all[unsel_idx], yd[unsel_idx], wd[unsel_idx])
        bg_acc = w_acc_half(sb_all, yb, wb)
        bg_nll = w_nll(sb_all, yb, wb)

        diag_rows.append({
            "arm": arm, "variant": var, "target": target, "direction": direction,
            "alpha": alpha, "k": k, "seed": seed, "assignment": assignment,
            "optimizer_flag": opt_flag,
            "sel_dist_acc": sel_acc, "sel_dist_nll": sel_nll,
            "unsel1530_dist_acc": unsel_acc, "unsel1530_dist_nll": unsel_nll,
            "eval_dist_acc": ds_acc, "eval_dist_nll": ds_nll,
            "gap_acc_sel_minus_unsel": sel_acc - unsel_acc,
            "gap_acc_sel_minus_eval_dist": sel_acc - ds_acc,
            "gap_acc_unsel_minus_eval_dist": unsel_acc - ds_acc,
            "gap_nll_unsel_minus_sel": unsel_nll - sel_nll,
            "gap_nll_eval_dist_minus_sel": ds_nll - sel_nll,
            "gap_nll_eval_dist_minus_unsel": ds_nll - unsel_nll,
            "eval_comp_acc": cp_acc, "eval_comp_nll": cp_nll,
            "eval_overall_acc": ov_acc, "eval_overall_nll": ov_nll,
            "bg_acc": bg_acc, "bg_nll": bg_nll,
        })

    def shape_vec(store: dict, arm: str, k: int, alpha: float, k10_var: str = "k10_sm",
                  sel_seeds=SEEDS, sel_assign=ASSIGNMENTS) -> np.ndarray:
        var = k10_var if k == 10 else "primary"
        stack = [
            store[(arm, var, t, d, alpha, k, sd, ag)]
            for t in TARGETS for d in DIRECTIONS for sd in sel_seeds for ag in sel_assign
        ]
        return np.mean(np.asarray(stack, dtype=np.float64), axis=0)

    def compute_primary_set(store: dict, k10_var: str = "k10_sm", sel_seeds=SEEDS, sel_assign=ASSIGNMENTS):
        v170_10 = shape_vec(store, "FUSE2", 170, 0.10, k10_var, sel_seeds, sel_assign)
        v170_01 = shape_vec(store, "FUSE2", 170, 0.01, k10_var, sel_seeds, sel_assign)
        v10_10 = shape_vec(store, "FUSE2", 10, 0.10, k10_var, sel_seeds, sel_assign)
        v10_01 = shape_vec(store, "FUSE2", 10, 0.01, k10_var, sel_seeds, sel_assign)
        d1 = v170_10 - v10_10
        d2 = v10_10 - v10_01
        d3 = (v170_10 - v170_01) - (v10_10 - v10_01)
        s1 = contrast_stats(d1, "greater")
        s2 = contrast_stats(d2, "greater")
        s3 = contrast_stats(d3, "two-sided")
        for s, ph in zip((s1, s2, s3), holm_adjust([s1["p_raw"], s2["p_raw"], s3["p_raw"]])):
            s["p_holm"] = ph
            s["reject_holm_0p05"] = bool(ph < 0.05)
        return {"H1": s1, "H2": s2, "H3": s3}, {"H1": d1, "H2": d2, "H3": d3}

    primary, primary_vecs = compute_primary_set(A_dist, "k10_sm")
    sens_rr, _ = compute_primary_set(A_dist, "k10_orig_rr")
    overall_ref, _ = compute_primary_set(A_over, "k10_sm")

    seed_assign_rows = []
    repro_checks = {}
    for h in ("H1", "H2", "H3"):
        s_vals = [compute_primary_set(A_dist, "k10_sm", sel_seeds=[sd])[0][h]["mean"] for sd in SEEDS]
        a_vals = [compute_primary_set(A_dist, "k10_sm", sel_assign=[ag])[0][h]["mean"] for ag in ASSIGNMENTS]
        for sd, v in zip(SEEDS, s_vals):
            seed_assign_rows.append({"contrast": h, "unit_type": "seed", "unit": str(sd), "estimate": v})
        for ag, v in zip(ASSIGNMENTS, a_vals):
            seed_assign_rows.append({"contrast": h, "unit_type": "assignment", "unit": str(ag), "estimate": v})
        pm = primary[h]["mean"]
        repro_checks[h] = {
            "seed_min": min(s_vals), "seed_max": max(s_vals),
            "mean_seed_minus_primary": float(np.mean(s_vals) - pm),
            "assign_min": min(a_vals), "assign_max": max(a_vals),
            "mean_assign_minus_primary": float(np.mean(a_vals) - pm),
            "seed_reproduces_primary": bool(abs(np.mean(s_vals) - pm) <= 1e-12),
            "assign_reproduces_primary": bool(abs(np.mean(a_vals) - pm) <= 1e-12),
        }

    # Secondary descriptive contrasts (distinguishing accuracy)
    secondary = {}
    v170_10 = shape_vec(A_dist, "FUSE2", 170, 0.10)
    v170_01 = shape_vec(A_dist, "FUSE2", 170, 0.01)
    v10_10 = shape_vec(A_dist, "FUSE2", 10, 0.10)
    v10_01 = shape_vec(A_dist, "FUSE2", 10, 0.01)
    v10rr_10 = shape_vec(A_dist, "FUSE2", 10, 0.10, "k10_orig_rr")
    v10rr_01 = shape_vec(A_dist, "FUSE2", 10, 0.01, "k10_orig_rr")
    v1_10 = shape_vec(A_dist, "FUSE2", 1, 0.10)
    v1_01 = shape_vec(A_dist, "FUSE2", 1, 0.01)
    for name, va, vb in [
        ("M(170,0.01)-M(10,0.10)", v170_01, v10_10),
        ("M(10,0.10)-M(1,0.10)", v10_10, v1_10),
        ("M(10,0.01)-M(1,0.01)", v10_01, v1_01),
        ("M(170,0.10)-M(1,0.10)", v170_10, v1_10),
        ("M(170,0.01)-M(1,0.01)", v170_01, v1_01),
        ("M(10_rr,0.10)-M(10_sm,0.10)", v10rr_10, v10_10),
        ("M(10_rr,0.01)-M(10_sm,0.01)", v10rr_01, v10_01),
    ]:
        secondary[name] = contrast_stats(va - vb, "two-sided")

    # Full factorial table separating overall, distinguishing, and complement
    factorial_rows = []
    for arm, vks in [
        ("FUSE2", [("primary", 1), ("k10_sm", 10), ("k10_orig_rr", 10), ("primary", 170)]),
        ("ADD2", [("primary", 1), ("k10_sm", 10), ("primary", 170)]),
    ]:
        for var, k in vks:
            for alpha in ALPHAS:
                ms = [M_run[(arm, var, t, d, alpha, k, sd, ag)] for t in TARGETS for d in DIRECTIONS for sd in SEEDS for ag in ASSIGNMENTS]
                ds = [r for r in diag_rows if r["arm"] == arm and r["variant"] == var and r["k"] == k and abs(r["alpha"] - alpha) < 1e-12]
                opt_counts = dict(sorted(collections.Counter(r["optimizer_flag"] for r in ds).items()))
                factorial_rows.append({
                    "arm": arm, "variant": var, "k": k, "alpha": alpha, "n_runs": len(ms),
                    "dist_acc": float(np.mean([m["dist_acc"] for m in ms])),
                    "dist_nll": float(np.mean([m["dist_nll"] for m in ms])),
                    "dist_u": float(np.mean([m["dist_u"] for m in ms])),
                    "dist_auroc": float(np.mean([m["dist_auroc"] for m in ms])),
                    "comp_acc": float(np.mean([m["comp_acc"] for m in ms])),
                    "comp_nll": float(np.mean([m["comp_nll"] for m in ms])),
                    "overall_acc": float(np.mean([m["overall_acc"] for m in ms])),
                    "overall_nll": float(np.mean([m["overall_nll"] for m in ms])),
                    "overall_u": float(np.mean([m["overall_u"] for m in ms])),
                    "overall_auroc": float(np.mean([m["overall_auroc"] for m in ms])),
                    "color_dist_acc": float(np.mean([M_run[(arm, var, "color_diff", d, alpha, k, sd, ag)]["dist_acc"] for d in DIRECTIONS for sd in SEEDS for ag in ASSIGNMENTS])),
                    "texture_dist_acc": float(np.mean([M_run[(arm, var, "texture_diff", d, alpha, k, sd, ag)]["dist_acc"] for d in DIRECTIONS for sd in SEEDS for ag in ASSIGNMENTS])),
                    "up_dist_acc": float(np.mean([M_run[(arm, var, t, "up", alpha, k, sd, ag)]["dist_acc"] for t in TARGETS for sd in SEEDS for ag in ASSIGNMENTS])),
                    "down_dist_acc": float(np.mean([M_run[(arm, var, t, "down", alpha, k, sd, ag)]["dist_acc"] for t in TARGETS for sd in SEEDS for ag in ASSIGNMENTS])),
                    "sel_dist_acc": float(np.mean([r["sel_dist_acc"] for r in ds])),
                    "sel_dist_nll": float(np.mean([r["sel_dist_nll"] for r in ds])),
                    "unsel1530_dist_acc": float(np.mean([r["unsel1530_dist_acc"] for r in ds])),
                    "unsel1530_dist_nll": float(np.mean([r["unsel1530_dist_nll"] for r in ds])),
                    "gap_acc_sel_minus_unsel": float(np.mean([r["gap_acc_sel_minus_unsel"] for r in ds])),
                    "gap_acc_sel_minus_eval_dist": float(np.mean([r["gap_acc_sel_minus_eval_dist"] for r in ds])),
                    "gap_acc_unsel_minus_eval_dist": float(np.mean([r["gap_acc_unsel_minus_eval_dist"] for r in ds])),
                    "gap_nll_unsel_minus_sel": float(np.mean([r["gap_nll_unsel_minus_sel"] for r in ds])),
                    "gap_nll_eval_dist_minus_sel": float(np.mean([r["gap_nll_eval_dist_minus_sel"] for r in ds])),
                    "gap_nll_eval_dist_minus_unsel": float(np.mean([r["gap_nll_eval_dist_minus_unsel"] for r in ds])),
                    "bg_acc": float(np.mean([r["bg_acc"] for r in ds])),
                    "bg_nll": float(np.mean([r["bg_nll"] for r in ds])),
                    "optimizer_provenance": json.dumps(opt_counts, sort_keys=True),
                })

    def write_csv(fn: str, rows: list[dict]) -> None:
        with open(os.path.join(P, fn), "w", newline="") as f:
            wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wtr.writeheader()
            wtr.writerows(rows)

    write_csv("A3_10B_R_METRICS_BY_SHAPE.csv", shape_rows)
    write_csv("A3_10B_R_FACTORIAL_TABLE.csv", factorial_rows)
    write_csv("A3_10B_R_SEED_ASSIGNMENT_CONTRASTS.csv", seed_assign_rows)
    write_csv("A3_10B_R_TRANSFER_DIAGNOSTICS.csv", diag_rows)
    write_csv("A3_10B_R_EPOCHS_TABLE.csv", epoch_rows)

    # Compare vs historical A3-10B
    old_an = json.load(open(os.path.join(R, "A3_10B_ANALYSIS_RECEIPT.json")))
    deltas_vs_old = {
        h: {
            "old_mean": old_an["primary_fuse2_k10_sm"][h]["mean"],
            "new_mean": primary[h]["mean"],
            "diff_new_minus_old": primary[h]["mean"] - old_an["primary_fuse2_k10_sm"][h]["mean"],
            "old_reject": old_an["primary_fuse2_k10_sm"][h]["reject_holm_0p05"],
            "new_reject": primary[h]["reject_holm_0p05"],
        }
        for h in ("H1", "H2", "H3")
    }

    receipt = {
        "schema_version": "paper_a_a3_10b_r_corrected_analysis_receipt_v1",
        "status": "A3_10B_R_CORRECTED_ANALYSIS_VERIFIED",
        "date": "2026-12-28",
        "correction_protocol_sha256": sha_file(CORRECTION_PROTO),
        "n_runs": len(specs),
        "authoritative_eval_check": {
            "n_blocks": 171, "n_rows": 5472, "n_shapes": 10,
            "up_dist_rows": 2736, "down_dist_rows": 2736,
            "prefix_neq_true_shape_blocks": 170, "prefix_neq_true_shape_rows": 5440,
        },
        "primary_fuse2_dist_k10_sm": primary,
        "primary_shape_vectors_dist": {k: v.tolist() for k, v in primary_vecs.items()},
        "sensitivity_fuse2_dist_k10_orig_rr": sens_rr,
        "overall_eval_reference_k10_sm": overall_ref,
        "seed_assignment_reproduction": repro_checks,
        "secondary_contrasts_dist": secondary,
        "deltas_vs_historical_a3_10b": deltas_vs_old,
        "factorial_table": factorial_rows,
        "controls": {
            "add2_max_aggregate_u_overall": float(add2_max_u_overall),
            "add2_max_block_nll_violation": float(add2_max_block_viol),
            "max_state_identity_residual": float(max_id_err),
        },
        "elapsed_s": time.time() - t0,
        "cpu_s": time.process_time() - c0,
    }
    json.dump(receipt, open(os.path.join(R, "A3_10B_R_CORRECTED_ANALYSIS_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps({
        "status": receipt["status"],
        "primary_dist": {k: {m: v[m] for m in ("mean", "ci95_low", "ci95_high", "t", "p_raw", "p_holm", "exact_signflip_p", "reject_holm_0p05", "loso_n_reject_0p05")} for k, v in primary.items()},
        "deltas_vs_old": deltas_vs_old,
        "controls": receipt["controls"],
        "elapsed_s": receipt["elapsed_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
