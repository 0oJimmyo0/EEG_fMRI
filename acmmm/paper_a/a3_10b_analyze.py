"""A3-10B full analysis: primary FUSE2 contrasts (corrected A3-9F-R aggregation),
secondary comparisons, acquisition/transfer diagnostics, ADD2 bounds, state identities,
background performance, coverage, optimization histories, and runtime certificates.

CPU-only; reads cached A3-10B run outputs only; zero training.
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
SUP_9D = os.path.join(DATA, "paper_a-a3_9d", "comm_supports_private")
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
    # LOSO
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
    ss = s[o]
    yy = y[o]
    ww = w[o]
    starts = np.r_[0, np.where(ss[1:] != ss[:-1])[0] + 1]
    gn = np.add.reduceat(ww * (1 - yy), starts)
    gp = np.add.reduceat(ww * yy, starts)
    before = np.r_[0.0, np.cumsum(gn)[:-1]]
    den = float((ww * yy).sum()) * float((ww * (1 - yy)).sum())
    return float(np.sum(gp * (before + 0.5 * gn)) / den) if den > 0 else float("nan")


def eval_metrics(logits: np.ndarray, target: str, E: dict) -> dict:
    s = logits[:, 1].astype(np.float64) - logits[:, 0].astype(np.float64)
    w = E["w"]
    yC = E["yC"]
    yT = E["yT"]
    state = E["state"]
    y_int = yC if target == "color_diff" else yT
    y_alt = yT if target == "color_diff" else yC
    mu = {c: float(np.sum(w[state == c] * s[state == c]) / np.sum(w[state == c])) for c in ("00", "01", "10", "11")}
    DC = 0.5 * (mu["10"] + mu["11"] - mu["00"] - mu["01"])
    DT = 0.5 * (mu["01"] + mu["11"] - mu["00"] - mu["10"])
    DCT = mu["11"] - mu["10"] - mu["01"] + mu["00"]
    M_val = float(np.sum(w * (np.logaddexp(0.5 * s, -0.5 * s) - LN2)) / w.sum())
    nll_int = w_nll(s, y_int, w)
    nll_alt = w_nll(s, y_alt, w)
    UC = LN2 - w_nll(s, yC, w)
    UT = LN2 - w_nll(s, yT, w)
    return {
        "intended_acc": w_acc_half(s, y_int, w),
        "alternative_acc": w_acc_half(s, y_alt, w),
        "intended_nll": nll_int,
        "alternative_nll": nll_alt,
        "intended_u": LN2 - nll_int,
        "alternative_u": LN2 - nll_alt,
        "intended_auroc": w_auc(s, y_int, w),
        "alternative_auroc": w_auc(s, y_alt, w),
        "DC": DC, "DT": DT, "DCT": DCT,
        "M_logcosh": M_val,
        "id_UC_err": abs(UC - (DC / 4.0 - M_val)),
        "id_UT_err": abs(UT - (DT / 4.0 - M_val)),
        "id_diff_err": abs((UC - UT) - (DC - DT) / 4.0),
    }


def add2_block_violation(logits: np.ndarray, target: str, E: dict) -> float:
    s = logits[:, 1].astype(np.float64) - logits[:, 0].astype(np.float64)
    y_int = E["yC"] if target == "color_diff" else E["yT"]
    w = E["w"]
    el = np.logaddexp(0.0, s) - y_int * s
    max_viol = 0.0
    for bid, idxs in E["by_block"].items():
        bnll = float(np.sum(w[idxs] * el[idxs]) / w[idxs].sum())
        max_viol = max(max_viol, max(0.0, LN2 - bnll))
    return max_viol


def run_dir(spec: dict) -> str:
    return os.path.join(
        RUN_DIR,
        spec["variant"], spec["arm"], spec["target"], spec["direction"],
        f"a{atag(spec['alpha'])}", f"k{spec['k']}",
        f"seed{spec['seed']}", f"assign{spec['assignment']}",
    )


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


def main() -> None:
    t0 = time.time()
    c0 = time.process_time()

    inv = json.load(open(os.path.join(PRIV_10A, "inventory_private_v1.json")))
    all_ids = inv["all_block_ids"]
    block_index = {b: i for i, b in enumerate(all_ids)}
    all_ids_set = set(all_ids)

    # Load fixed evaluation role
    rz = np.load(os.path.join(SUP_9D, "fixed_evaluation_rows.npz"))
    ev_bids = [str(x) for x in rz["block_id"].tolist()]
    by_block = collections.defaultdict(list)
    for idx, b in enumerate(ev_bids):
        by_block[b].append(idx)
    by_block = {b: np.asarray(v, dtype=np.int64) for b, v in by_block.items()}
    E = {
        "yC": rz["y_color_diff"].astype(np.int64),
        "yT": rz["y_texture_diff"].astype(np.int64),
        "w": rz["weight"].astype(np.float64),
        "state": rz["state"].astype(str),
        "shape": np.asarray([int(b.split(":")[0]) for b in ev_bids], dtype=np.int64),
        "by_block": by_block,
    }
    shape_masks = {s: (E["shape"] == s) for s in range(10)}

    # Load q0/q1 endpoint supports for diagnostics
    sup = {}
    for qname in ("q0", "q1"):
        z = np.load(os.path.join(SUP_9D, f"seed42_{qname}.npz"))
        sup[qname] = {
            "yC": z["y_color_diff"].astype(np.int64),
            "yT": z["y_texture_diff"].astype(np.int64),
            "w": z["weight_q"].astype(np.float64),
        }

    specs = all_specs()
    assert len(specs) == 840

    # Containers
    shape_rows = []
    # key: (arm, variant, target, direction, alpha, k, seed, assignment) -> np.ndarray(10,)
    A_eval = {}
    A_metrics = {}
    diag_rows = []
    epoch_rows = []
    init_hashes_by_seed_arm = collections.defaultdict(set)
    init_enc_by_seed = collections.defaultdict(set)
    add2_max_u = -1e9
    add2_max_block_viol = 0.0
    max_id_err = 0.0
    total_train_cpu_s = 0.0
    total_train_wall_s = 0.0
    max_bg_mass_err = 0.0
    runtime_mass_checks_ok = True

    for spec in specs:
        p = run_dir(spec)
        meta = json.load(open(os.path.join(p, "meta.json")))
        assert meta["status"] == "A3_10B_RUN_COMPLETE"
        total_train_cpu_s += float(meta["cpu_s"])
        total_train_wall_s += float(meta["elapsed_s"])
        max_bg_mass_err = max(max_bg_mass_err, float(meta["bg_mass_sum_max_err"]))
        if abs(meta["realized_stream_mass_bg"] - (1.0 - spec["alpha"])) > 1e-12 or \
           abs(meta["realized_stream_mass_dist"] - spec["alpha"]) > 1e-12:
            runtime_mass_checks_ok = False
        init_hashes_by_seed_arm[(spec["seed"], spec["arm"])].add(meta["init_state_hash"])
        init_enc_by_seed[spec["seed"]].add(meta["init_encoder_hash"])

        evz = np.load(os.path.join(p, "eval_logits.npz"))
        dz = np.load(os.path.join(p, "diag_epoch20_logits.npz"))
        target = spec["target"]
        direction = spec["direction"]
        arm = spec["arm"]
        variant = spec["variant"]
        alpha = spec["alpha"]
        k = spec["k"]
        seed = spec["seed"]
        assignment = spec["assignment"]
        key = (arm, variant, target, direction, alpha, k, seed, assignment)

        # Epoch-20 primary evaluation metrics
        z20 = evz["evaluation_epoch20"]
        m20 = eval_metrics(z20, target, E)
        A_metrics[key] = m20
        max_id_err = max(max_id_err, m20["id_UC_err"], m20["id_UT_err"], m20["id_diff_err"])
        if arm == "ADD2":
            add2_max_u = max(add2_max_u, m20["intended_u"])
            add2_max_block_viol = max(add2_max_block_viol, add2_block_violation(z20, target, E))

        # Per-shape accuracy
        s20 = z20[:, 1].astype(np.float64) - z20[:, 0].astype(np.float64)
        y_int_ev = E["yC"] if target == "color_diff" else E["yT"]
        acc_vec = np.zeros(10, dtype=np.float64)
        for sh in range(10):
            mk = shape_masks[sh]
            val = w_acc_half(s20[mk], y_int_ev[mk], E["w"][mk])
            acc_vec[sh] = val
            shape_rows.append({
                "arm": arm, "variant": variant, "target": target, "direction": direction,
                "alpha": alpha, "k": k, "seed": seed, "assignment": assignment,
                "shape": sh, "distinguishing_accuracy": val,
            })
        A_eval[key] = acc_vec

        # Epoch trajectories (1, 2, 5, 10, 20)
        hist_by_ep = {int(h["epoch"]): h for h in meta["history"]}
        for ep in PRIMARY_EPOCHS:
            zep = evz[f"evaluation_epoch{ep}"]
            sep = zep[:, 1].astype(np.float64) - zep[:, 0].astype(np.float64)
            h = hist_by_ep[ep]
            epoch_rows.append({
                "arm": arm, "variant": variant, "target": target, "direction": direction,
                "alpha": alpha, "k": k, "seed": seed, "assignment": assignment,
                "epoch": ep,
                "eval_acc": w_acc_half(sep, y_int_ev, E["w"]),
                "eval_nll": w_nll(sep, y_int_ev, E["w"]),
                "eval_u": LN2 - w_nll(sep, y_int_ev, E["w"]),
                "train_loss": float(h["train_loss"]),
                "bg_loss": float(h["bg_loss"]),
                "dist_loss": float(h["dist_loss"]),
            })

        # Acquisition diagnostics (epoch 20, NO further training)
        skey = f"{seed}|{direction}|a{assignment}"
        srec = inv["streams"][skey]
        sel_ids = srec[f"s{k}_block_ids"]
        s170_set = set(srec["s170_block_ids"])
        unsel_ids = sorted(all_ids_set - s170_set)
        assert len(unsel_ids) == 1530

        dist_sup = sup["q1" if direction == "up" else "q0"]
        bg_sup = sup["q0" if direction == "up" else "q1"]
        y_key = "yC" if target == "color_diff" else "yT"
        yd = dist_sup[y_key]
        wd = dist_sup["w"]
        yb = bg_sup[y_key]
        wb = bg_sup["w"]

        sd_all = dz["dist_all"][:, 1].astype(np.float64) - dz["dist_all"][:, 0].astype(np.float64)
        sb_all = dz["bg_all"][:, 1].astype(np.float64) - dz["bg_all"][:, 0].astype(np.float64)

        sel_idx = np.concatenate([np.arange(block_index[b] * 16, block_index[b] * 16 + 16, dtype=np.int64) for b in sel_ids])
        unsel_idx = np.concatenate([np.arange(block_index[b] * 16, block_index[b] * 16 + 16, dtype=np.int64) for b in unsel_ids])

        sel_acc = w_acc_half(sd_all[sel_idx], yd[sel_idx], wd[sel_idx])
        sel_nll = w_nll(sd_all[sel_idx], yd[sel_idx], wd[sel_idx])
        unsel_acc = w_acc_half(sd_all[unsel_idx], yd[unsel_idx], wd[unsel_idx])
        unsel_nll = w_nll(sd_all[unsel_idx], yd[unsel_idx], wd[unsel_idx])
        ev_acc = m20["intended_acc"]
        ev_nll = m20["intended_nll"]
        bg_acc = w_acc_half(sb_all, yb, wb)
        bg_nll = w_nll(sb_all, yb, wb)

        diag_rows.append({
            "arm": arm, "variant": variant, "target": target, "direction": direction,
            "alpha": alpha, "k": k, "seed": seed, "assignment": assignment,
            "sel_acc": sel_acc, "sel_nll": sel_nll,
            "unsel1530_acc": unsel_acc, "unsel1530_nll": unsel_nll,
            "eval_acc": ev_acc, "eval_nll": ev_nll,
            "gap_acc_sel_minus_unsel": sel_acc - unsel_acc,
            "gap_acc_sel_minus_eval": sel_acc - ev_acc,
            "gap_acc_unsel_minus_eval": unsel_acc - ev_acc,
            "gap_nll_unsel_minus_sel": unsel_nll - sel_nll,
            "gap_nll_eval_minus_sel": ev_nll - sel_nll,
            "gap_nll_eval_minus_unsel": ev_nll - unsel_nll,
            "bg_acc": bg_acc, "bg_nll": bg_nll,
        })

    # Verify paired init hashes
    paired_init_enc_ok = all(len(v) == 1 for v in init_enc_by_seed.values())
    paired_init_state_ok = all(len(v) == 1 for v in init_hashes_by_seed_arm.values())

    # Helper: unhalved direction-averaged shape vector (corrected A3-9F-R pattern)
    def shape_vec(arm: str, k: int, alpha: float, k10_variant: str = "k10_sm",
                  sel_seeds=SEEDS, sel_assign=ASSIGNMENTS, sel_dirs=DIRECTIONS, sel_targets=TARGETS) -> np.ndarray:
        variant = k10_variant if k == 10 else "primary"
        stack = []
        for target in sel_targets:
            for direction in sel_dirs:
                for seed in sel_seeds:
                    for assignment in sel_assign:
                        stack.append(A_eval[(arm, variant, target, direction, alpha, k, seed, assignment)])
        return np.mean(np.asarray(stack, dtype=np.float64), axis=0)

    def compute_primary_set(k10_variant: str = "k10_sm", sel_seeds=SEEDS, sel_assign=ASSIGNMENTS):
        v170_10 = shape_vec("FUSE2", 170, 0.10, k10_variant, sel_seeds, sel_assign)
        v170_01 = shape_vec("FUSE2", 170, 0.01, k10_variant, sel_seeds, sel_assign)
        v10_10 = shape_vec("FUSE2", 10, 0.10, k10_variant, sel_seeds, sel_assign)
        v10_01 = shape_vec("FUSE2", 10, 0.01, k10_variant, sel_seeds, sel_assign)
        d1 = v170_10 - v10_10
        d2 = v10_10 - v10_01
        d3 = (v170_10 - v170_01) - (v10_10 - v10_01)
        s1 = contrast_stats(d1, "greater")
        s2 = contrast_stats(d2, "greater")
        s3 = contrast_stats(d3, "two-sided")
        adj = holm_adjust([s1["p_raw"], s2["p_raw"], s3["p_raw"]])
        for s, a in zip((s1, s2, s3), adj):
            s["p_holm"] = a
            s["reject_holm_0p05"] = bool(a < 0.05)
        return {"H1": s1, "H2": s2, "H3": s3}, {"H1": d1, "H2": d2, "H3": d3}

    # Primary FUSE2 (shape-matched k10)
    primary, primary_vecs = compute_primary_set("k10_sm")
    # Sensitivity FUSE2 (original round-robin k10)
    sens_rr, _ = compute_primary_set("k10_orig_rr")

    # Seed & assignment contrasts + reproduction check
    seed_assign_rows = []
    repro_checks = {}
    for hname in ("H1", "H2", "H3"):
        s_vals = []
        for sd in SEEDS:
            ps, _ = compute_primary_set("k10_sm", sel_seeds=[sd])
            val = ps[hname]["mean"]
            s_vals.append(val)
            seed_assign_rows.append({"contrast": hname, "unit_type": "seed", "unit": str(sd), "estimate": val})
        a_vals = []
        for ag in ASSIGNMENTS:
            pa, _ = compute_primary_set("k10_sm", sel_assign=[ag])
            val = pa[hname]["mean"]
            a_vals.append(val)
            seed_assign_rows.append({"contrast": hname, "unit_type": "assignment", "unit": str(ag), "estimate": val})
        p_mean = primary[hname]["mean"]
        repro_checks[hname] = {
            "seed_min": min(s_vals), "seed_max": max(s_vals),
            "mean_seed_minus_primary": float(np.mean(s_vals) - p_mean),
            "assign_min": min(a_vals), "assign_max": max(a_vals),
            "mean_assign_minus_primary": float(np.mean(a_vals) - p_mean),
            "seed_reproduces_primary": bool(abs(np.mean(s_vals) - p_mean) <= 1e-12),
            "assign_reproduces_primary": bool(abs(np.mean(a_vals) - p_mean) <= 1e-12),
        }

    # Secondary contrasts (descriptive, two-sided)
    secondary = {}
    def add_sec(name: str, v_a: np.ndarray, v_b: np.ndarray, alt: str = "two-sided"):
        secondary[name] = contrast_stats(v_a - v_b, alt)

    v170_10 = shape_vec("FUSE2", 170, 0.10)
    v170_01 = shape_vec("FUSE2", 170, 0.01)
    v10_10 = shape_vec("FUSE2", 10, 0.10)
    v10_01 = shape_vec("FUSE2", 10, 0.01)
    v10rr_10 = shape_vec("FUSE2", 10, 0.10, "k10_orig_rr")
    v10rr_01 = shape_vec("FUSE2", 10, 0.01, "k10_orig_rr")
    v1_10 = shape_vec("FUSE2", 1, 0.10)
    v1_01 = shape_vec("FUSE2", 1, 0.01)

    add_sec("M(170,0.01)-M(10,0.10)", v170_01, v10_10)
    add_sec("M(10,0.10)-M(1,0.10)", v10_10, v1_10)
    add_sec("M(10,0.01)-M(1,0.01)", v10_01, v1_01)
    add_sec("M(170,0.10)-M(1,0.10)", v170_10, v1_10)
    add_sec("M(170,0.01)-M(1,0.01)", v170_01, v1_01)
    add_sec("M(10_rr,0.10)-M(10_sm,0.10)", v10rr_10, v10_10)
    add_sec("M(10_rr,0.01)-M(10_sm,0.01)", v10rr_01, v10_01)

    # Full factorial table (arm x variant x k x alpha)
    factorial_rows = []
    for arm, variants_ks in [
        ("FUSE2", [("primary", 1), ("k10_sm", 10), ("k10_orig_rr", 10), ("primary", 170)]),
        ("ADD2", [("primary", 1), ("k10_sm", 10), ("primary", 170)]),
    ]:
        for var, k in variants_ks:
            for alpha in ALPHAS:
                ms = [
                    A_metrics[(arm, var, t, d, alpha, k, sd, ag)]
                    for t in TARGETS for d in DIRECTIONS for sd in SEEDS for ag in ASSIGNMENTS
                ]
                ds = [
                    r for r in diag_rows
                    if r["arm"] == arm and r["variant"] == var and r["k"] == k and r["alpha"] == alpha
                ]
                row = {
                    "arm": arm, "variant": var, "k": k, "alpha": alpha, "n_runs": len(ms),
                    "M_eval_acc": float(np.mean([m["intended_acc"] for m in ms])),
                    "eval_nll": float(np.mean([m["intended_nll"] for m in ms])),
                    "eval_u": float(np.mean([m["intended_u"] for m in ms])),
                    "eval_auroc": float(np.mean([m["intended_auroc"] for m in ms])),
                    "alt_acc": float(np.mean([m["alternative_acc"] for m in ms])),
                    "alt_nll": float(np.mean([m["alternative_nll"] for m in ms])),
                    "DC": float(np.mean([m["DC"] for m in ms])),
                    "DT": float(np.mean([m["DT"] for m in ms])),
                    "DCT": float(np.mean([m["DCT"] for m in ms])),
                    "color_acc": float(np.mean([A_metrics[(arm, var, "color_diff", d, alpha, k, sd, ag)]["intended_acc"] for d in DIRECTIONS for sd in SEEDS for ag in ASSIGNMENTS])),
                    "texture_acc": float(np.mean([A_metrics[(arm, var, "texture_diff", d, alpha, k, sd, ag)]["intended_acc"] for d in DIRECTIONS for sd in SEEDS for ag in ASSIGNMENTS])),
                    "up_acc": float(np.mean([A_metrics[(arm, var, t, "up", alpha, k, sd, ag)]["intended_acc"] for t in TARGETS for sd in SEEDS for ag in ASSIGNMENTS])),
                    "down_acc": float(np.mean([A_metrics[(arm, var, t, "down", alpha, k, sd, ag)]["intended_acc"] for t in TARGETS for sd in SEEDS for ag in ASSIGNMENTS])),
                    "sel_acc": float(np.mean([r["sel_acc"] for r in ds])),
                    "sel_nll": float(np.mean([r["sel_nll"] for r in ds])),
                    "unsel1530_acc": float(np.mean([r["unsel1530_acc"] for r in ds])),
                    "unsel1530_nll": float(np.mean([r["unsel1530_nll"] for r in ds])),
                    "gap_sel_minus_unsel_acc": float(np.mean([r["gap_acc_sel_minus_unsel"] for r in ds])),
                    "gap_sel_minus_eval_acc": float(np.mean([r["gap_acc_sel_minus_eval"] for r in ds])),
                    "gap_unsel_minus_eval_acc": float(np.mean([r["gap_acc_unsel_minus_eval"] for r in ds])),
                    "bg_acc": float(np.mean([r["bg_acc"] for r in ds])),
                    "bg_nll": float(np.mean([r["bg_nll"] for r in ds])),
                }
                factorial_rows.append(row)

    # Write CSVs
    def write_csv(path: str, rows: list[dict]) -> None:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(os.path.join(P, "A3_10B_ACCURACY_BY_SHAPE.csv"), shape_rows)
    write_csv(os.path.join(P, "A3_10B_FACTORIAL_TABLE.csv"), factorial_rows)
    write_csv(os.path.join(P, "A3_10B_SEED_ASSIGNMENT_CONTRASTS.csv"), seed_assign_rows)
    write_csv(os.path.join(P, "A3_10B_TRANSFER_DIAGNOSTICS.csv"), diag_rows)
    write_csv(os.path.join(P, "A3_10B_EPOCHS_TABLE.csv"), epoch_rows)

    # Summary JSON receipt
    receipt = {
        "schema_version": "paper_a_a3_10b_analysis_receipt_v1",
        "status": "A3_10B_ANALYSIS_VERIFIED",
        "date": "2026-12-28",
        "n_runs": len(specs),
        "primary_fuse2_k10_sm": primary,
        "primary_shape_vectors": {k: v.tolist() for k, v in primary_vecs.items()},
        "sensitivity_fuse2_k10_orig_rr": sens_rr,
        "seed_assignment_reproduction": repro_checks,
        "secondary_contrasts": secondary,
        "factorial_table": factorial_rows,
        "controls_and_certificates": {
            "paired_init_encoder_ok": paired_init_enc_ok,
            "paired_init_state_ok": paired_init_state_ok,
            "runtime_mass_checks_ok": runtime_mass_checks_ok,
            "max_bg_mass_sum_err": float(max_bg_mass_err),
            "add2_max_aggregate_u": float(add2_max_u),
            "add2_max_block_nll_violation": float(add2_max_block_viol),
            "max_state_identity_residual": float(max_id_err),
            "total_train_cpu_s": float(total_train_cpu_s),
            "total_train_cpu_core_hours": float(total_train_cpu_s / 3600.0),
            "total_train_wall_s": float(total_train_wall_s),
        },
        "csv_hashes": {
            fn: sha_file(os.path.join(P, fn))
            for fn in [
                "A3_10B_ACCURACY_BY_SHAPE.csv",
                "A3_10B_FACTORIAL_TABLE.csv",
                "A3_10B_SEED_ASSIGNMENT_CONTRASTS.csv",
                "A3_10B_TRANSFER_DIAGNOSTICS.csv",
                "A3_10B_EPOCHS_TABLE.csv",
            ]
        },
        "elapsed_s": time.time() - t0,
        "cpu_s": time.process_time() - c0,
    }
    out_path = os.path.join(R, "A3_10B_ANALYSIS_RECEIPT.json")
    json.dump(receipt, open(out_path, "w"), indent=2, sort_keys=True)
    print(json.dumps({
        "status": receipt["status"],
        "primary": {k: {m: v[m] for m in ("mean", "ci95_low", "ci95_high", "t", "p_raw", "p_holm", "exact_signflip_p", "reject_holm_0p05", "loso_n_reject_0p05")} for k, v in primary.items()},
        "sens_rr": {k: {m: v[m] for m in ("mean", "ci95_low", "ci95_high", "p_holm", "reject_holm_0p05")} for k, v in sens_rr.items()},
        "controls": receipt["controls_and_certificates"],
    }, indent=2))


if __name__ == "__main__":
    main()
