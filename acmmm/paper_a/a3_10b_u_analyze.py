"""A3-10B-U uniform AdamW(fused=True) analysis from raw logits and authoritative manifests.

Combines 266 hash-verified reused fused=True FUSE2 runs (paper_a-a3_10b/runs) with
214 newly trained fused=True FUSE2 runs (paper_a-a3_10b_u/runs) = 480 uniform runs.
Preserves all historical artifacts untouched. No new confirmatory hypotheses.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import itertools
import json
import math
import os
import time

import numpy as np
from scipy import stats

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_10A = os.path.join(DATA, "paper_a-a3_10a")
PRIV_10B = os.path.join(DATA, "paper_a-a3_10b")
PRIV_10BU = os.path.join(DATA, "paper_a-a3_10b_u")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
SUP_9D = os.path.join(PRIV_9D, "comm_supports_private")

SEEDS = [42, 1027, 3407, 67, 666]
DIRECTIONS = ["up", "down"]
ASSIGNMENTS = [0, 1, 2]
KS = [1, 10, 170]
ALPHAS = [0.01, 0.10]
TARGETS = ["color_diff", "texture_diff"]
PRIMARY_EPOCHS = [1, 2, 5, 10, 20]
LN2 = math.log(2.0)
MATERIAL_REF = 0.05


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
        run = max(run, min(1.0, (m - rank) * pvals[idx]))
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
    signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
    fm = (signs @ d) / n
    psf = float(np.mean(fm >= mean - 1e-12)) if alternative == "greater" else float(np.mean(np.abs(fm) >= abs(mean) - 1e-12))
    loso = []
    for i in range(n):
        sub = np.delete(d, i)
        sm = float(sub.mean())
        sse = float(sub.std(ddof=1)) / math.sqrt(len(sub))
        st = sm / sse if sse > 0 else float("nan")
        sp = float(stats.t.sf(st, len(sub) - 1)) if alternative == "greater" else float(2.0 * stats.t.sf(abs(st), len(sub) - 1))
        loso.append({"dropped_shape": i, "mean": sm, "p_raw": sp, "reject_0p05": bool(sp < 0.05)})
    return {
        "mean": mean, "sd": sd, "se": se, "t": t, "df": df,
        "p_raw": p, "ci95_low": mean - tc * se, "ci95_high": mean + tc * se,
        "exact_signflip_p": psf, "alternative": alternative,
        "material_ref_0p05_gt": bool(mean > MATERIAL_REF),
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


def rpath(root: str, sp: dict) -> str:
    return os.path.join(
        root, "runs", sp["variant"], "FUSE2", sp["target"], sp["direction"],
        f"a{atag(float(sp['alpha']))}", f"k{int(sp['k'])}",
        f"seed{int(sp['seed'])}", f"assign{int(sp['assignment'])}"
    )


def main() -> None:
    t0 = time.time()
    c0 = time.process_time()

    inv = json.load(open(os.path.join(PRIV_10A, "inventory_private_v1.json")))
    man = json.load(open(os.path.join(PRIV_10BU, "reusable_manifest_v1.json")))
    fb = json.load(open(os.path.join(PRIV_9D, "comm_fixed_blocks_private_v1.json")))
    bmap = {b["block_id"]: int(b["shape"]) for b in fb["roles"]["evaluation"]["blocks"]}
    assert len(bmap) == 171 and set(bmap.values()) == set(range(10))

    rz = np.load(os.path.join(SUP_9D, "fixed_evaluation_rows.npz"))
    ev_bids = [str(x) for x in rz["block_id"].tolist()]
    assert len(ev_bids) == 5472
    true_shape = np.asarray([bmap[b] for b in ev_bids], dtype=np.int64)
    st = rz["state"].astype(str)
    w = rz["weight"].astype(np.float64)
    yC = rz["y_color_diff"].astype(np.int64)
    yT = rz["y_texture_diff"].astype(np.int64)
    dist_masks = {"up": np.isin(st, ["01", "10"]), "down": np.isin(st, ["00", "11"])}
    comp_masks = {"up": np.isin(st, ["00", "11"]), "down": np.isin(st, ["01", "10"])}
    assert int(dist_masks["up"].sum()) == 2736 and int(dist_masks["down"].sum()) == 2736
    shape_masks = {sh: (true_shape == sh) for sh in range(10)}

    all_ids = inv["all_block_ids"]
    bi_map = {b: i for i, b in enumerate(all_ids)}
    all_ids_set = set(all_ids)
    sup = {
        qn: {k: v for k, v in np.load(os.path.join(SUP_9D, f"seed42_{qn}.npz")).items()}
        for qn in ("q0", "q1")
    }

    reusable_list = man["reusable_fused_true"]
    new_list = man["to_train_fused_true"]
    assert len(reusable_list) == 266 and len(new_list) == 214

    # Build lookup of source dir + provenance
    sources = []
    for sp in reusable_list:
        p = rpath(PRIV_10B, sp)
        assert sha_file(os.path.join(p, "eval_logits.npz")) == sp["eval_logits_sha256"]
        sources.append((sp, p, "reused_fused_true"))
    for sp in new_list:
        p = rpath(PRIV_10BU, sp)
        sources.append((sp, p, "new_fused_true"))
    assert len(sources) == 480

    A_dist_ep = {ep: {} for ep in PRIMARY_EPOCHS}
    M_run = {}
    diag_rows = []
    paired_rows = []
    total_new_cpu_s = 0.0
    total_new_wall_s = 0.0

    for sp, p, src in sources:
        var, target, direction = sp["variant"], sp["target"], sp["direction"]
        alpha, k, seed, assign = float(sp["alpha"]), int(sp["k"]), int(sp["seed"]), int(sp["assignment"])
        key = (var, target, direction, alpha, k, seed, assign)
        meta = json.load(open(os.path.join(p, "meta.json")))
        assert meta["status"] == "A3_10B_RUN_COMPLETE"
        if src == "new_fused_true":
            total_new_cpu_s += float(meta["cpu_s"])
            total_new_wall_s += float(meta["elapsed_s"])

        evz = np.load(os.path.join(p, "eval_logits.npz"))
        dz = np.load(os.path.join(p, "diag_epoch20_logits.npz"))
        y_int = yC if target == "color_diff" else yT
        dm = dist_masks[direction]
        cm = comp_masks[direction]

        # All recorded epochs (1, 2, 5, 10, 20)
        for ep in PRIMARY_EPOCHS:
            zep = evz[f"evaluation_epoch{ep}"]
            sep = zep[:, 1].astype(np.float64) - zep[:, 0].astype(np.float64)
            dv = np.array([
                w_acc_half(sep[shape_masks[sh] & dm], y_int[shape_masks[sh] & dm], w[shape_masks[sh] & dm])
                for sh in range(10)
            ], dtype=np.float64)
            A_dist_ep[ep][key] = dv

        # Epoch-20 detailed metrics
        z20 = evz["evaluation_epoch20"]
        s20 = z20[:, 1].astype(np.float64) - z20[:, 0].astype(np.float64)
        ds_acc = w_acc_half(s20[dm], y_int[dm], w[dm])
        ds_nll = w_nll(s20[dm], y_int[dm], w[dm])
        cp_acc = w_acc_half(s20[cm], y_int[cm], w[cm])
        cp_nll = w_nll(s20[cm], y_int[cm], w[cm])
        ov_acc = w_acc_half(s20, y_int, w)
        ov_nll = w_nll(s20, y_int, w)
        M_run[key] = {
            "dist_acc": ds_acc, "dist_nll": ds_nll, "dist_u": LN2 - ds_nll, "dist_auroc": w_auc(s20[dm], y_int[dm], w[dm]),
            "comp_acc": cp_acc, "comp_nll": cp_nll,
            "overall_acc": ov_acc, "overall_nll": ov_nll,
            "bg_acc": None, "bg_nll": None,
        }

        # Comparable transfer diagnostics (distinguishing populations)
        srec = inv["streams"][f"{seed}|{direction}|a{assign}"]
        sel_ids = srec[f"s{k}_block_ids"]
        unsel_ids = sorted(all_ids_set - set(srec["s170_block_ids"]))
        dsup = sup["q1" if direction == "up" else "q0"]
        bsup = sup["q0" if direction == "up" else "q1"]
        yk = "y_color_diff" if target == "color_diff" else "y_texture_diff"
        yd, wd = dsup[yk].astype(np.int64), dsup["weight_q"].astype(np.float64)
        yb, wb = bsup[yk].astype(np.int64), bsup["weight_q"].astype(np.float64)
        sd_all = dz["dist_all"][:, 1].astype(np.float64) - dz["dist_all"][:, 0].astype(np.float64)
        sb_all = dz["bg_all"][:, 1].astype(np.float64) - dz["bg_all"][:, 0].astype(np.float64)
        sel_idx = np.concatenate([np.arange(bi_map[b] * 16, bi_map[b] * 16 + 16, dtype=np.int64) for b in sel_ids])
        unsel_idx = np.concatenate([np.arange(bi_map[b] * 16, bi_map[b] * 16 + 16, dtype=np.int64) for b in unsel_ids])
        sel_acc = w_acc_half(sd_all[sel_idx], yd[sel_idx], wd[sel_idx])
        sel_nll = w_nll(sd_all[sel_idx], yd[sel_idx], wd[sel_idx])
        unsel_acc = w_acc_half(sd_all[unsel_idx], yd[unsel_idx], wd[unsel_idx])
        unsel_nll = w_nll(sd_all[unsel_idx], yd[unsel_idx], wd[unsel_idx])
        bg_acc = w_acc_half(sb_all, yb, wb)
        bg_nll = w_nll(sb_all, yb, wb)
        M_run[key]["bg_acc"] = bg_acc
        M_run[key]["bg_nll"] = bg_nll

        diag_rows.append({
            "variant": var, "target": target, "direction": direction, "alpha": alpha, "k": k,
            "seed": seed, "assignment": assign, "source": src,
            "sel_dist_acc": sel_acc, "sel_dist_nll": sel_nll,
            "unsel1530_dist_acc": unsel_acc, "unsel1530_dist_nll": unsel_nll,
            "eval_dist_acc": ds_acc, "eval_dist_nll": ds_nll,
            "gap_acc_sel_minus_unsel": sel_acc - unsel_acc,
            "gap_acc_sel_minus_eval_dist": sel_acc - ds_acc,
            "gap_acc_unsel_minus_eval_dist": unsel_acc - ds_acc,
            "eval_comp_acc": cp_acc, "eval_comp_nll": cp_nll,
            "eval_overall_acc": ov_acc, "eval_overall_nll": ov_nll,
            "bg_acc": bg_acc, "bg_nll": bg_nll,
        })

        # Paired change for all 214 newly trained runs vs historical fused=False
        if src == "new_fused_true":
            p_old = rpath(PRIV_10B, sp)
            z_old = np.load(os.path.join(p_old, "eval_logits.npz"))["evaluation_epoch20"]
            s_old = z_old[:, 1].astype(np.float64) - z_old[:, 0].astype(np.float64)
            paired_rows.append({
                "variant": var, "target": target, "direction": direction, "alpha": alpha, "k": k,
                "seed": seed, "assignment": assign,
                "max_eval_logit_diff": float(np.max(np.abs(z20 - z_old))),
                "dist_acc_fused_false": w_acc_half(s_old[dm], y_int[dm], w[dm]),
                "dist_acc_fused_true": ds_acc,
                "dist_acc_diff": ds_acc - w_acc_half(s_old[dm], y_int[dm], w[dm]),
                "dist_nll_fused_false": w_nll(s_old[dm], y_int[dm], w[dm]),
                "dist_nll_fused_true": ds_nll,
                "dist_nll_diff": ds_nll - w_nll(s_old[dm], y_int[dm], w[dm]),
                "comp_acc_diff": cp_acc - w_acc_half(s_old[cm], y_int[cm], w[cm]),
                "overall_acc_diff": ov_acc - w_acc_half(s_old, y_int, w),
            })

    assert len(paired_rows) == 214

    def svec(store: dict, k: int, alpha: float, k10_var="k10_sm", sel_seeds=SEEDS, sel_assign=ASSIGNMENTS, sel_dirs=DIRECTIONS):
        var = k10_var if k == 10 else "primary"
        arr = [store[(var, t, d, alpha, k, sd, ag)] for t in TARGETS for d in sel_dirs for sd in sel_seeds for ag in sel_assign]
        return np.mean(np.asarray(arr, dtype=np.float64), axis=0)

    def prim(store: dict, k10_var="k10_sm", sel_seeds=SEEDS, sel_assign=ASSIGNMENTS, sel_dirs=DIRECTIONS):
        v170_10 = svec(store, 170, 0.10, k10_var, sel_seeds, sel_assign, sel_dirs)
        v170_01 = svec(store, 170, 0.01, k10_var, sel_seeds, sel_assign, sel_dirs)
        v10_10 = svec(store, 10, 0.10, k10_var, sel_seeds, sel_assign, sel_dirs)
        v10_01 = svec(store, 10, 0.01, k10_var, sel_seeds, sel_assign, sel_dirs)
        s1 = contrast_stats(v170_10 - v10_10, "greater")
        s2 = contrast_stats(v10_10 - v10_01, "greater")
        s3 = contrast_stats((v170_10 - v170_01) - (v10_10 - v10_01), "two-sided")
        for s, ph in zip((s1, s2, s3), holm_adjust([s1["p_raw"], s2["p_raw"], s3["p_raw"]])):
            s["p_holm"] = ph
            s["reject_holm_0p05"] = bool(ph < 0.05)
        return {"H1": s1, "H2": s2, "H3": s3}

    primary = prim(A_dist_ep[20], "k10_sm")
    sens_rr = prim(A_dist_ep[20], "k10_orig_rr")
    by_direction = {d: prim(A_dist_ep[20], "k10_sm", sel_dirs=[d]) for d in DIRECTIONS}
    by_epoch = {str(ep): prim(A_dist_ep[ep], "k10_sm") for ep in PRIMARY_EPOCHS}

    # Seed & assignment reproduction
    repro = {}
    for h in ("H1", "H2", "H3"):
        sv = [prim(A_dist_ep[20], "k10_sm", sel_seeds=[sd])[h]["mean"] for sd in SEEDS]
        av = [prim(A_dist_ep[20], "k10_sm", sel_assign=[ag])[h]["mean"] for ag in ASSIGNMENTS]
        repro[h] = {
            "seed_min": min(sv), "seed_max": max(sv), "mean_seed_minus_primary": float(np.mean(sv) - primary[h]["mean"]),
            "assign_min": min(av), "assign_max": max(av), "mean_assign_minus_primary": float(np.mean(av) - primary[h]["mean"]),
        }

    # Secondary contrasts (descriptive)
    v170_10 = svec(A_dist_ep[20], 170, 0.10)
    v170_01 = svec(A_dist_ep[20], 170, 0.01)
    v10_10 = svec(A_dist_ep[20], 10, 0.10)
    v10_01 = svec(A_dist_ep[20], 10, 0.01)
    v1_10 = svec(A_dist_ep[20], 1, 0.10)
    v1_01 = svec(A_dist_ep[20], 1, 0.01)
    v10rr_10 = svec(A_dist_ep[20], 10, 0.10, "k10_orig_rr")
    v10rr_01 = svec(A_dist_ep[20], 10, 0.01, "k10_orig_rr")
    secondary = {
        name: contrast_stats(va - vb, "two-sided")
        for name, va, vb in [
            ("M(170,0.01)-M(10,0.10)", v170_01, v10_10),
            ("M(10,0.10)-M(1,0.10)", v10_10, v1_10),
            ("M(10,0.01)-M(1,0.01)", v10_01, v1_01),
            ("M(170,0.10)-M(1,0.10)", v170_10, v1_10),
            ("M(170,0.01)-M(1,0.01)", v170_01, v1_01),
            ("M(10_rr,0.10)-M(10_sm,0.10)", v10rr_10, v10_10),
            ("M(10_rr,0.01)-M(10_sm,0.01)", v10rr_01, v10_01),
        ]
    }

    # Factorial table
    fac = []
    for var, k in [("primary", 1), ("k10_sm", 10), ("k10_orig_rr", 10), ("primary", 170)]:
        for alpha in ALPHAS:
            ms = [M_run[(var, t, d, alpha, k, sd, ag)] for t in TARGETS for d in DIRECTIONS for sd in SEEDS for ag in ASSIGNMENTS]
            ds = [r for r in diag_rows if r["variant"] == var and r["k"] == k and abs(r["alpha"] - alpha) < 1e-12]
            fac.append({
                "variant": var, "k": k, "alpha": alpha, "n_runs": len(ms),
                "dist_acc": float(np.mean([m["dist_acc"] for m in ms])),
                "dist_nll": float(np.mean([m["dist_nll"] for m in ms])),
                "dist_auroc": float(np.mean([m["dist_auroc"] for m in ms])),
                "comp_acc": float(np.mean([m["comp_acc"] for m in ms])),
                "comp_nll": float(np.mean([m["comp_nll"] for m in ms])),
                "overall_acc": float(np.mean([m["overall_acc"] for m in ms])),
                "overall_nll": float(np.mean([m["overall_nll"] for m in ms])),
                "sel_dist_acc": float(np.mean([r["sel_dist_acc"] for r in ds])),
                "unsel1530_dist_acc": float(np.mean([r["unsel1530_dist_acc"] for r in ds])),
                "gap_acc_sel_minus_unsel": float(np.mean([r["gap_acc_sel_minus_unsel"] for r in ds])),
                "gap_acc_sel_minus_eval_dist": float(np.mean([r["gap_acc_sel_minus_eval_dist"] for r in ds])),
                "gap_acc_unsel_minus_eval_dist": float(np.mean([r["gap_acc_unsel_minus_eval_dist"] for r in ds])),
                "bg_acc": float(np.mean([r["bg_acc"] for r in ds])),
            })

    # Compare vs mixed A3-10B-R
    old_r = json.load(open(os.path.join(R, "A3_10B_R_CORRECTED_ANALYSIS_RECEIPT.json")))
    vs_mixed = {
        h: {
            "mixed_a3_10b_r": old_r["primary_fuse2_dist_k10_sm"][h]["mean"],
            "uniform_a3_10b_u": primary[h]["mean"],
            "diff_uniform_minus_mixed": primary[h]["mean"] - old_r["primary_fuse2_dist_k10_sm"][h]["mean"],
            "mixed_reject": old_r["primary_fuse2_dist_k10_sm"][h]["reject_holm_0p05"],
            "uniform_reject": primary[h]["reject_holm_0p05"],
        }
        for h in ("H1", "H2", "H3")
    }

    # Write CSVs
    def write_csv(fn, rows):
        with open(os.path.join(P, fn), "w", newline="") as f:
            wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wtr.writeheader()
            wtr.writerows(rows)

    write_csv("A3_10B_U_FACTORIAL_TABLE.csv", fac)
    write_csv("A3_10B_U_TRANSFER_DIAGNOSTICS.csv", diag_rows)
    write_csv("A3_10B_U_PAIRED_214_CHANGES.csv", paired_rows)

    paired_summary = {
        "n_pairs": len(paired_rows),
        "n_nonzero_dist_acc_diff": sum(1 for r in paired_rows if abs(r["dist_acc_diff"]) > 1e-12),
        "max_abs_logit_diff": max(r["max_eval_logit_diff"] for r in paired_rows),
        "max_abs_dist_acc_diff": max(abs(r["dist_acc_diff"]) for r in paired_rows),
        "mean_dist_acc_diff": float(np.mean([r["dist_acc_diff"] for r in paired_rows])),
        "max_abs_dist_nll_diff": max(abs(r["dist_nll_diff"]) for r in paired_rows),
        "mean_dist_nll_diff": float(np.mean([r["dist_nll_diff"] for r in paired_rows])),
    }

    receipt = {
        "schema_version": "paper_a_a3_10b_u_analysis_receipt_v1",
        "status": "A3_10B_U_ANALYSIS_VERIFIED",
        "date": "2026-12-28",
        "n_uniform_runs": 480,
        "n_reused": 266,
        "n_newly_trained": 214,
        "new_train_cpu_s": total_new_cpu_s,
        "new_train_cpu_core_hours": total_new_cpu_s / 3600.0,
        "new_train_wall_s": total_new_wall_s,
        "primary_uniform": primary,
        "sensitivity_orig_rr": sens_rr,
        "vs_mixed_a3_10b_r": vs_mixed,
        "seed_assignment_reproduction": repro,
        "secondary_contrasts": secondary,
        "by_direction_descriptive": {d: {h: {k: by_direction[d][h][k] for k in ("mean", "ci95_low", "ci95_high", "t", "p_raw")} for h in ("H1", "H2", "H3")} for d in DIRECTIONS},
        "by_epoch_descriptive": {ep: {h: {k: by_epoch[ep][h][k] for k in ("mean", "ci95_low", "ci95_high", "t", "p_raw")} for h in ("H1", "H2", "H3")} for ep in by_epoch},
        "factorial_table": fac,
        "paired_214_summary": paired_summary,
        "elapsed_s": time.time() - t0,
        "cpu_s": time.process_time() - c0,
    }
    json.dump(receipt, open(os.path.join(R, "A3_10B_U_ANALYSIS_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps({
        "status": receipt["status"],
        "primary_uniform": {h: {k: primary[h][k] for k in ("mean", "ci95_low", "ci95_high", "t", "p_holm", "exact_signflip_p", "reject_holm_0p05", "loso_n_reject_0p05")} for h in ("H1", "H2", "H3")},
        "vs_mixed": vs_mixed,
        "paired_214_summary": paired_summary,
        "new_train_cpu_core_hours": receipt["new_train_cpu_core_hours"],
    }, indent=2))


if __name__ == "__main__":
    main()
