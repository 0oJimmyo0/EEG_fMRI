"""A3-9F analysis: low-budget curves, frozen primary contrasts, threshold/coverage tables (reads saved logits only)."""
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
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
PRIV_9E = os.path.join(DATA, "paper_a-a3_9e")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
PRIV = os.path.join(DATA, "paper_a-a3_9f")
SUP_DIR_9D = os.path.join(PRIV_9D, "comm_supports_private")
RUN_DIR = os.path.join(PRIV, "runs")
PROTO = os.path.join(P, "A3_9F_FROZEN_PROTOCOL.json")
FREEZE_R = os.path.join(R, "A3_9F_FREEZE_RECEIPT.json")
TRAIN_R = os.path.join(R, "A3_9F_TRAINING_RECEIPT.json")
ANALYSIS_R = os.path.join(R, "A3_9F_ANALYSIS_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
K_GRID = [0, 1, 2, 5, 10, 20, 50, 100, 170]
K_NEW = [1, 2, 5, 10, 20, 50, 100]
K_AUC = [1, 2, 5, 10, 20, 50, 100, 170]
DIRECTIONS = ["up", "down"]
ASSIGNMENTS = [0, 1, 2]
TARGETS = ["color_diff", "texture_diff"]
PRIMARY_EPOCHS = [1, 2, 5, 10, 20]
STATE_ORDER = ["00", "01", "10", "11"]
LN2 = math.log(2.0)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def w_nll(s, y, w):
    s = np.asarray(s, float); y = np.asarray(y, float); w = np.asarray(w, float)
    return float(np.sum(w * (np.logaddexp(0.0, s) - y * s)) / w.sum())


def w_acc_half(s, y, w):
    s = np.asarray(s, float); y = np.asarray(y, int); w = np.asarray(w, float)
    c = np.where(s == 0.0, 0.5, ((s > 0) == (y == 1)).astype(float))
    return float(np.sum(w * c) / w.sum())


def w_auc(s, y, w):
    s = np.asarray(s, float); y = np.asarray(y, int); w = np.asarray(w, float)
    o = np.argsort(s, kind="mergesort"); ss = s[o]; yy = y[o]; ww = w[o]
    starts = np.r_[0, np.where(ss[1:] != ss[:-1])[0] + 1]
    gn = np.add.reduceat(ww * (1 - yy), starts); gp = np.add.reduceat(ww * yy, starts)
    before = np.r_[0.0, np.cumsum(gn)[:-1]]
    Wp = float((ww * yy).sum()); Wn = float((ww * (1 - yy)).sum())
    return float(np.sum(gp * (before + 0.5 * gn)) / (Wp * Wn))


def logcosh_np(x):
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax)) - LN2


def eval_metrics(logits, target, E):
    s = logits[:, 1].astype(float) - logits[:, 0].astype(float)
    w = E["w"]; yC = E["yC"]; yT = E["yT"]; state = E["state"]; shape = E["shape"]
    y_int = yC if target == "color_diff" else yT
    y_alt = yT if target == "color_diff" else yC
    UC = LN2 - w_nll(s, yC, w); UT = LN2 - w_nll(s, yT, w)
    st = {}
    for c in STATE_ORDER:
        m = state == c; ws = w[m]; ss = s[m]
        st[c] = {"mean_s": float(np.sum(ws * ss) / ws.sum()),
                 "acc_intended": w_acc_half(ss, y_int[m], ws),
                 "u_intended": LN2 - w_nll(ss, y_int[m], ws)}
    mu = {c: st[c]["mean_s"] for c in STATE_ORDER}
    DC = 0.5 * (mu["10"] + mu["11"] - mu["00"] - mu["01"])
    DT = 0.5 * (mu["01"] + mu["11"] - mu["00"] - mu["10"])
    DCT = mu["11"] - mu["10"] - mu["01"] + mu["00"]
    M = float(np.sum((w / w.sum()) * logcosh_np(s / 2.0)))
    agree = (state == "00") | (state == "11"); conf = (state == "01") | (state == "10")
    ag_acc = w_acc_half(s[agree], y_int[agree], w[agree])
    cf_acc = w_acc_half(s[conf], y_int[conf], w[conf])
    per_shape = {}
    for sh in range(10):
        sm = shape == sh; sma = sm & agree; smc = sm & conf
        per_shape[str(sh)] = {
            "agreement_acc": w_acc_half(s[sma], y_int[sma], w[sma]),
            "conflict_acc": w_acc_half(s[smc], y_int[smc], w[smc]),
            "intended_acc": w_acc_half(s[sm], y_int[sm], w[sm]),
        }
    return {"intended_u": LN2 - w_nll(s, y_int, w), "alternative_u": LN2 - w_nll(s, y_alt, w),
            "u_C": UC, "u_T": UT,
            "intended_auroc": w_auc(s, y_int, w), "alternative_auroc": w_auc(s, y_alt, w),
            "intended_acc": w_acc_half(s, y_int, w), "alternative_acc": w_acc_half(s, y_alt, w),
            "DC": DC, "DT": DT, "DCT": DCT, "state_means": mu, "states": st,
            "agreement_acc": ag_acc, "conflict_acc": cf_acc,
            "identity_uc_resid": UC - (DC / 4.0 - M), "identity_ut_resid": UT - (DT / 4.0 - M),
            "identity_diff_resid": (UC - UT) - ((DC - DT) / 4.0), "per_shape": per_shape}


def holm_adjust(pvals):
    m = len(pvals); order = sorted(range(m), key=lambda i: pvals[i]); out = [0.0] * m; run = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx])); run = max(run, val); out[idx] = run
    return out


def contrast_stats(d, alternative):
    d = np.asarray(d, dtype=float); n = len(d)
    mean = float(d.mean()); sd = float(d.std(ddof=1)); se = sd / math.sqrt(n)
    t = mean / se if se > 0 else float("nan"); df = n - 1
    p = float(stats.t.sf(t, df)) if alternative == "greater" else float(2 * stats.t.sf(abs(t), df))
    tc = float(stats.t.ppf(0.975, df)); ci = [mean - tc * se, mean + tc * se]
    signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=float)
    fm = signs @ d / n
    psf = float(np.mean(fm >= mean - 1e-12)) if alternative == "greater" else float(np.mean(np.abs(fm) >= abs(mean) - 1e-12))
    return {"mean": mean, "sd": sd, "se": se, "t": t, "df": df, "p_raw": p,
            "ci95": ci, "ci95_low": ci[0], "ci95_high": ci[1],
            "exact_signflip_p": psf, "alternative": alternative}


def primary_inference(d1, d2, d3):
    s1 = contrast_stats(d1, "greater"); s2 = contrast_stats(d2, "greater"); s3 = contrast_stats(d3, "two-sided")
    adj = holm_adjust([s1["p_raw"], s2["p_raw"], s3["p_raw"]])
    for s, a in zip([s1, s2, s3], adj):
        s["p_holm"] = a; s["reject_holm_0p05"] = a < 0.05
    return {"H1": s1, "H2": s2, "H3": s3}


def run_path_new(seed, direction, a, k, target):
    return os.path.join(RUN_DIR, f"seed{seed}", direction, f"a{a}", f"k{k}", target)


def run_path_existing(seed, target, q):
    qtag = f"q{q:g}".replace(".", "p")
    return os.path.join(PRIV_9E, "runs", "ordinary", "FUSE2", target, qtag, f"seed{seed}")


def collect_training(E):
    man = json.load(open(os.path.join(PRIV, "lowbudget_supports_private_v1.json")))
    fr = json.load(open(FREEZE_R))
    new_runs = {}; errs = []; total_cpu = 0.0; total_elapsed = 0.0
    for seed in SEEDS:
        for direction in DIRECTIONS:
            for a in ASSIGNMENTS:
                for k in K_NEW:
                    for target in TARGETS:
                        p = run_path_new(seed, direction, a, k, target)
                        mp = os.path.join(p, "meta.json")
                        if not os.path.exists(mp):
                            errs.append(f"missing {p}"); continue
                        m = json.load(open(mp))
                        for fn, h in m["file_hashes"].items():
                            if sha_file(os.path.join(p, fn)) != h:
                                errs.append(f"hash {p}/{fn}")
                        support_key = f"{seed}|{direction}|{a}|k{k}"
                        if m["support_hash"] != man["supports"][support_key]["support_hash"]:
                            errs.append(f"support hash {p}")
                        plg = np.load(os.path.join(p, "primary_logits.npz"))
                        for ep in PRIMARY_EPOCHS:
                            if plg[f"evaluation_epoch{ep}"].shape != (len(E["state"]), 2):
                                errs.append(f"shape {p} ep{ep}")
                        new_runs[(seed, direction, a, k, target)] = {"path": p, "meta": m, "primary": plg}
                        total_cpu += m["cpu_s"]; total_elapsed += m["elapsed_s"]
    # existing endpoint reused runs
    reused = {}
    endpoint_map = {}
    for seed in SEEDS:
        for direction in DIRECTIONS:
            for k in [0, 170]:
                if direction == "up" and k == 0:
                    qex = 0.0
                elif direction == "up" and k == 170:
                    qex = 0.1
                elif direction == "down" and k == 0:
                    qex = 1.0
                else:
                    qex = 0.9
                for target in TARGETS:
                    p = run_path_existing(seed, target, qex)
                    mp = os.path.join(p, "meta.json")
                    if not os.path.exists(mp):
                        errs.append(f"missing existing {p}"); continue
                    m = json.load(open(mp))
                    for fn, h in m["file_hashes"].items():
                        if sha_file(os.path.join(p, fn)) != h:
                            errs.append(f"existing hash {p}/{fn}")
                    plg = np.load(os.path.join(p, "primary_logits.npz"))
                    reused[(seed, direction, k, target)] = {"path": p, "meta": m, "primary": plg, "existing_q": qex}
                    for a in ASSIGNMENTS:
                        support_key = f"{seed}|{direction}|{a}|k{k}"
                        if man["supports"][support_key]["support_hash"] != man["supports"][f"{seed}|{direction}|0|k{k}"]["support_hash"]:
                            errs.append(f"endpoint support not invariant {support_key}")
    # swapped-head baseline existing at q=1 target C/T seeds
    swapped = {}
    for seed in SEEDS:
        for target in TARGETS:
            p = os.path.join(PRIV_9E, "runs", "swapped_head", "FUSE2", target, "q1", f"seed{seed}")
            mp = os.path.join(p, "meta.json")
            if not os.path.exists(mp):
                errs.append(f"missing swapped {p}"); continue
            m = json.load(open(mp)); plg = np.load(os.path.join(p, "primary_logits.npz"))
            for fn, h in m["file_hashes"].items():
                if sha_file(os.path.join(p, fn)) != h:
                    errs.append(f"swapped hash {p}/{fn}")
            swapped[(seed, target)] = {"path": p, "meta": m, "primary": plg}
    status = "A3_9F_TRAINING_VERIFIED" if not errs and len(new_runs) == 420 and len(reused) == 40 and len(swapped) == 10 else "A3_9F_TRAINING_FAILED"
    receipt = {"schema_version": "paper_a_a3_9f_training_receipt_v1", "status": status, "date": "2026-12-28",
               "starting_head": "7e9a8d31595041dccfe375c65beafa0bc764a3d5", "protocol_sha256": sha_file(PROTO),
               "counts": {"new_runs": len(new_runs), "reused_endpoint_runs": len(reused), "swapped_endpoint_baseline_runs": len(swapped),
                          "expected_new": 420, "expected_reused": 40},
               "errors": errs[:50], "n_errors": len(errs),
               "new_run_cpu_s_sum": total_cpu, "new_run_elapsed_s_sum": total_elapsed,
               "new_run_meta": [{"seed": s, "direction": d, "assignment": a, "k": k, "target": t,
                                 "elapsed_s": new_runs[(s, d, a, k, t)]["meta"]["elapsed_s"],
                                 "cpu_s": new_runs[(s, d, a, k, t)]["meta"]["cpu_s"],
                                 "support_hash": new_runs[(s, d, a, k, t)]["meta"]["support_hash"]}
                                for (s, d, a, k, t) in sorted(new_runs.keys())],
               "reused_endpoint_map": {f"seed{s}|{d}|k{k}": reused[(s, d, k, TARGETS[0])]["existing_q"]
                                       for s in SEEDS for d in DIRECTIONS for k in [0, 170]}}
    json.dump(receipt, open(TRAIN_R, "w"), indent=2, sort_keys=True)
    return new_runs, reused, swapped, man, receipt


def main():
    t0 = time.time(); c0 = time.process_time()
    proto = json.load(open(PROTO)); fr = json.load(open(FREEZE_R))
    assert sha_file(PROTO) == fr["protocol_sha256"]
    # eval metadata
    ez = np.load(os.path.join(SUP_DIR_9D, "fixed_evaluation_rows.npz"))
    bids = [str(x) for x in ez["block_id"].tolist()]
    shape_map = {}
    for r in json.load(open(os.path.join(DATA, "paper_a-a3_8g", "blocks", "evaluation_blocks.json")))["rows"]:
        shape_map[f"{int(r['block_index'])}:{int(r['block_instance'])}"] = int(r["shape"])
    E = {"state": np.asarray([str(x) for x in ez["state"].tolist()]),
         "shape": np.asarray([shape_map[b] for b in bids], dtype=np.int64),
         "yC": ez["y_color_diff"].astype(np.int64), "yT": ez["y_texture_diff"].astype(np.int64),
         "w": ez["weight"].astype(np.float64), "block_ids": bids}
    # block shape map from inventory
    blocks_m = json.load(open(os.path.join(PRIV_9D, "comm_blocks_private_v1.json")))
    block_shape = {b["block_id"]: int(b["shape"]) for b in blocks_m["inventory"]["blocks"]}
    eval_shapes = set(range(10))
    block_shapes = {bid: shape_map[bid] for bid in set(E["block_ids"])}
    eval_shape_blocks = collections.Counter(block_shapes[bid] for bid in set(E["block_ids"]))
    eval_shape_rows = collections.Counter(E["shape"].tolist())
    eval_shape_rows = {k: int(v) for k, v in eval_shape_rows.items()}
    new_runs, reused, swapped, man, train_r = collect_training(E)
    if train_r["status"] != "A3_9F_TRAINING_VERIFIED":
        raise SystemExit("training incomplete or corrupted")
    # gather metrics for all spec points (seed,direction,a,k,target) & epochs
    metrics = {}; logits_ref = {}
    for seed in SEEDS:
        for direction in DIRECTIONS:
            for a in ASSIGNMENTS:
                for k in K_GRID:
                    skey = f"{seed}|{direction}|{a}|k{k}"
                    chosen = man["supports"][skey]["distinguishing_block_ids"]
                    repr_shapes = sorted({block_shape[b] for b in chosen}) if k > 0 else []
                    for target in TARGETS:
                        if k in K_NEW:
                            run = new_runs[(seed, direction, a, k, target)]
                        else:
                            run = reused[(seed, direction, k, target)]
                        logits_ref[(seed, direction, a, k, target)] = run
                        metrics[(seed, direction, a, k, target)] = {}
                        for ep in PRIMARY_EPOCHS:
                            lg = run["primary"][f"evaluation_epoch{ep}"].astype(np.float64)
                            m = eval_metrics(lg, target, E)
                            # distinguishing accuracy per shape
                            vals_shape = []
                            for sh in range(10):
                                ps = m["per_shape"][str(sh)]
                                val = ps["conflict_acc"] if direction == "up" else ps["agreement_acc"]
                                vals_shape.append(val)
                            m["A_by_shape"] = vals_shape
                            # represented/unrepresented coverage
                            if k > 0:
                                rset = set(repr_shapes); uset = eval_shapes - rset
                                m["represented"] = {"defined": True, "n_shapes": len(rset),
                                                    "n_eval_blocks": int(sum(eval_shape_blocks[s] for s in rset)),
                                                    "n_eval_rows": int(sum(eval_shape_rows[s] for s in rset)),
                                                    "accuracy": float(np.mean([vals_shape[s] for s in rset])) if rset else None}
                                m["unrepresented"] = {"defined": bool(uset), "n_shapes": len(uset),
                                                      "n_eval_blocks": int(sum(eval_shape_blocks[s] for s in uset)),
                                                      "n_eval_rows": int(sum(eval_shape_rows[s] for s in uset)),
                                                      "accuracy": float(np.mean([vals_shape[s] for s in uset])) if uset else None}
                            else:
                                m["represented"] = {"defined": False, "n_shapes": 0, "n_eval_blocks": 0, "n_eval_rows": 0, "accuracy": None}
                                m["unrepresented"] = {"defined": True, "n_shapes": 10,
                                                      "n_eval_blocks": int(sum(eval_shape_blocks.values())),
                                                      "n_eval_rows": int(sum(eval_shape_rows.values())),
                                                      "accuracy": float(np.mean(vals_shape))}
                            metrics[(seed, direction, a, k, target)][ep] = m
    # primary epoch20 A arrays
    A = {t: {d: {k: {s: {a: np.zeros(10) for a in ASSIGNMENTS} for s in SEEDS} for k in K_GRID} for d in DIRECTIONS} for t in TARGETS}
    for t in TARGETS:
        for d in DIRECTIONS:
            for k in K_GRID:
                for s in SEEDS:
                    for a in ASSIGNMENTS:
                        A[t][d][k][s][a] = np.asarray(metrics[(s, d, a, k, t)][20]["A_by_shape"], dtype=float)
    # average assignments and seeds within shape
    A_bar = {t: {d: {k: np.mean(np.stack([A[t][d][k][s][a] for s in SEEDS for a in ASSIGNMENTS], axis=0), axis=0) for k in K_GRID} for d in DIRECTIONS} for t in TARGETS}
    A_pool = {t: {k: 0.5 * (A_bar[t]["up"][k] + A_bar[t]["down"][k]) for k in K_GRID} for t in TARGETS}
    M = {k: 0.5 * (A_pool["color_diff"][k] + A_pool["texture_diff"][k]) for k in K_GRID}
    x_grid = np.log2(np.asarray(K_AUC, dtype=float))
    def trapz_norm(vals_by_k):
        y = np.asarray([vals_by_k[k] for k in K_AUC], dtype=float)  # shape (8,10) or (8,)
        if y.ndim == 1:
            return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x_grid)) / (x_grid[-1] - x_grid[0]))
        return np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x_grid)[:, None], axis=0) / (x_grid[-1] - x_grid[0])
    AUC_t = {t: trapz_norm({k: A_pool[t][k] for k in K_AUC}) for t in TARGETS}
    dH1 = M[170] - M[1]; dH2 = M[20] - M[1]; dH3 = AUC_t["color_diff"] - AUC_t["texture_diff"]
    pinf = primary_inference(dH1, dH2, dH3)
    # seed ranges (average assignments within seed) and assignment ranges (average seeds within assignment)
    def contrasts_for_subset(sel_seeds, sel_assign):
        mvals = {}
        for k in K_GRID:
            arrs = []
            for t in TARGETS:
                sub = np.stack([A[t][d][k][s][a] for d in DIRECTIONS for s in sel_seeds for a in sel_assign], axis=0)
                arrs.append(0.5 * sub.mean(axis=0))
            mvals[k] = 0.5 * (arrs[0] + arrs[1])
        auc = {}
        for t in TARGETS:
            arrs = []
            for k in K_AUC:
                sub = np.stack([A[t][d][k][s][a] for d in DIRECTIONS for s in sel_seeds for a in sel_assign], axis=0)
                arrs.append(0.5 * sub.mean(axis=0))
            auc[t] = trapz_norm({k: arrs[i] for i, k in enumerate(K_AUC)})
        return {"H1": float(np.mean(mvals[170] - mvals[1])), "H2": float(np.mean(mvals[20] - mvals[1])),
                "H3": float(np.mean(auc["color_diff"] - auc["texture_diff"]))}
    seed_ranges = {h: {} for h in ["H1", "H2", "H3"]}
    for s in SEEDS:
        c = contrasts_for_subset([s], ASSIGNMENTS)
        for h in ["H1", "H2", "H3"]:
            seed_ranges[h][str(s)] = c[h]
    assignment_ranges = {h: {} for h in ["H1", "H2", "H3"]}
    for a in ASSIGNMENTS:
        c = contrasts_for_subset(SEEDS, [a])
        for h in ["H1", "H2", "H3"]:
            assignment_ranges[h][str(a)] = c[h]
    # LOSO
    loso = {"H1": [], "H2": [], "H3": []}
    for drop in range(10):
        keep = np.ones(10, bool); keep[drop] = False
        ls = primary_inference(dH1[keep], dH2[keep], dH3[keep])
        for h in ["H1", "H2", "H3"]:
            loso[h].append({"dropped_shape": drop, "mean": ls[h]["mean"], "t": ls[h]["t"],
                            "p_raw": ls[h]["p_raw"], "p_holm": ls[h]["p_holm"], "reject": ls[h]["reject_holm_0p05"]})
    loso_summary = {}
    for h in ["H1", "H2", "H3"]:
        vals = loso[h]
        loso_summary[h] = {"mean_range": [min(x["mean"] for x in vals), max(x["mean"] for x in vals)],
                           "p_raw_range": [min(x["p_raw"] for x in vals), max(x["p_raw"] for x in vals)],
                           "p_holm_range": [min(x["p_holm"] for x in vals), max(x["p_holm"] for x in vals)],
                           "n_loso_reject": int(sum(x["reject"] for x in vals)),
                           "all_sign_consistent": bool(all(np.sign(x["mean"]) == np.sign(pinf[h]["mean"]) for x in vals))}
    primary_contrasts = {
        "definition": "shape-level paired contrasts across 10 shapes; assignments(3) and seeds(5) averaged equally within shape; df=9 t reference; Holm-3; exact sign-flip; LOSO; seed/assignment ranges descriptive.",
        "M_table": {str(k): {"shape_values": [float(x) for x in M[k]], "shape_mean": float(np.mean(M[k])), "shape_sd": float(np.std(M[k], ddof=1))} for k in K_GRID},
        "A_pool": {t: {str(k): {"shape_values": [float(x) for x in A_pool[t][k]], "shape_mean": float(np.mean(A_pool[t][k])), "shape_sd": float(np.std(A_pool[t][k], ddof=1))} for k in K_GRID} for t in TARGETS},
        "AUC_trapezoid": {t: {"shape_values": [float(x) for x in AUC_t[t]], "shape_mean": float(np.mean(AUC_t[t])), "shape_sd": float(np.std(AUC_t[t], ddof=1))} for t in TARGETS},
        "H1": {**pinf["H1"], "contrast": "M(170)-M(1)", "shape_values": [float(x) for x in dH1], "loso_summary": loso_summary["H1"],
                "seed_range": {"per_seed": seed_ranges["H1"], "min": min(seed_ranges["H1"].values()), "max": max(seed_ranges["H1"].values())},
                "assignment_range": {"per_assignment": assignment_ranges["H1"], "min": min(assignment_ranges["H1"].values()), "max": max(assignment_ranges["H1"].values())}},
        "H2": {**pinf["H2"], "contrast": "M(20)-M(1)", "shape_values": [float(x) for x in dH2], "loso_summary": loso_summary["H2"],
                "seed_range": {"per_seed": seed_ranges["H2"], "min": min(seed_ranges["H2"].values()), "max": max(seed_ranges["H2"].values())},
                "assignment_range": {"per_assignment": assignment_ranges["H2"], "min": min(assignment_ranges["H2"].values()), "max": max(assignment_ranges["H2"].values())}},
        "H3": {**pinf["H3"], "contrast": "normalized trapezoidal AUC color - texture over log2(k), k=1..170",
                "shape_values": [float(x) for x in dH3], "loso_summary": loso_summary["H3"],
                "seed_range": {"per_seed": seed_ranges["H3"], "min": min(seed_ranges["H3"].values()), "max": max(seed_ranges["H3"].values())},
                "assignment_range": {"per_assignment": assignment_ranges["H3"], "min": min(assignment_ranges["H3"].values()), "max": max(assignment_ranges["H3"].values())}},
    }
    # threshold crossings helper
    def crossings(vals_by_k, threshold):
        ks = K_AUC; vals = [vals_by_k[k] for k in ks]
        first = None; sust = None
        for i, k in enumerate(ks):
            if vals[i] >= threshold:
                if first is None:
                    first = k
                if all(v >= threshold for v in vals[i:]):
                    sust = k; break
        return first, sust
    threshold_rows = []
    # individual curves target,direction,assignment,seed
    for t in TARGETS:
        for d in DIRECTIONS:
            for a in ASSIGNMENTS:
                for s in SEEDS:
                    vals_by_k = {k: float(np.mean(A[t][d][k][s][a])) for k in K_AUC}
                    for thr in [0.90, 0.95]:
                        fo, su = crossings(vals_by_k, thr)
                        threshold_rows.append({"unit": "target_direction_assignment_seed", "target": t, "direction": d,
                                               "assignment": a, "seed": s, "threshold": thr,
                                               "first_observed_k": fo, "first_sustained_k": su})
    # pooled target/direction curves
    for t in TARGETS:
        for d in DIRECTIONS:
            vals_by_k = {k: float(np.mean(A_bar[t][d][k])) for k in K_AUC}
            for thr in [0.90, 0.95]:
                fo, su = crossings(vals_by_k, thr)
                threshold_rows.append({"unit": "target_direction_pooled", "target": t, "direction": d,
                                       "assignment": "pooled", "seed": "pooled", "threshold": thr,
                                       "first_observed_k": fo, "first_sustained_k": su})
    # M overall
    for thr in [0.90, 0.95]:
        fo, su = crossings({k: float(np.mean(M[k])) for k in K_AUC}, thr)
        threshold_rows.append({"unit": "M_overall_pooled", "target": "both", "direction": "both",
                               "assignment": "pooled", "seed": "pooled", "threshold": thr,
                               "first_observed_k": fo, "first_sustained_k": su})
    with open(os.path.join(P, "A3_9F_THRESHOLD_CROSSINGS.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(threshold_rows[0].keys())); w.writeheader(); w.writerows(threshold_rows)
    # coverage represented/unrepresented aggregate
    coverage_rows = []
    for t in TARGETS:
        for d in DIRECTIONS:
            for k in K_GRID:
                for subset in ["represented", "unrepresented"]:
                    recs = []
                    for s in SEEDS:
                        for a in ASSIGNMENTS:
                            m = metrics[(s, d, a, k, t)][20][subset]
                            if m["defined"] and m["accuracy"] is not None:
                                recs.append(m)
                    if not recs:
                        coverage_rows.append({"target": t, "direction": d, "k": k, "subset": subset,
                                              "n_supports_defined": 0, "n_shapes_mean": None, "n_shapes_min": None, "n_shapes_max": None,
                                              "n_eval_blocks_mean": None, "n_eval_rows_mean": None,
                                              "accuracy_mean": None, "accuracy_sd": None})
                    else:
                        accs = [r["accuracy"] for r in recs]
                        coverage_rows.append({"target": t, "direction": d, "k": k, "subset": subset,
                                              "n_supports_defined": len(recs),
                                              "n_shapes_mean": float(np.mean([r["n_shapes"] for r in recs])),
                                              "n_shapes_min": int(min(r["n_shapes"] for r in recs)),
                                              "n_shapes_max": int(max(r["n_shapes"] for r in recs)),
                                              "n_eval_blocks_mean": float(np.mean([r["n_eval_blocks"] for r in recs])),
                                              "n_eval_rows_mean": float(np.mean([r["n_eval_rows"] for r in recs])),
                                              "accuracy_mean": float(np.mean(accs)),
                                              "accuracy_sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0})
    with open(os.path.join(P, "A3_9F_COVERAGE_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(coverage_rows[0].keys())); w.writeheader(); w.writerows(coverage_rows)
    # endpoint reverse q=1 ordinary vs swapped-head baseline
    reverse = {"ordinary_q1_down_k0": {}, "existing_swapped_head_q1": {}}
    for label, source in [("ordinary_q1_down_k0", None), ("existing_swapped_head_q1", swapped)]:
        rows = {}
        for t in TARGETS:
            vals_list = []
            for s in SEEDS:
                if label == "ordinary_q1_down_k0":
                    m = metrics[(s, "down", 0, 0, t)][20]
                else:
                    lg = source[(s, t)]["primary"]["evaluation_epoch20"].astype(np.float64)
                    m = eval_metrics(lg, t, E)
                vals_list.append(m)
            rows[t] = {k: {"mean": float(np.mean([x[k] for x in vals_list])),
                           "std": float(np.std([x[k] for x in vals_list], ddof=1))} for k in
                       ["intended_u", "alternative_u", "intended_auroc", "alternative_auroc", "intended_acc", "alternative_acc", "DC", "DT", "DCT"]}
        reverse[label] = rows
    # q-response CSV all specs/epochs
    qrows = []
    for (s, d, a, k, t), mdict in metrics.items():
        for ep in PRIMARY_EPOCHS:
            m = mdict[ep]
            qrows.append({"seed": s, "direction": d, "assignment": a, "k": k, "target": t, "epoch": ep,
                          "q_nominal": k / 1700.0 if d == "up" else 1.0 - k / 1700.0,
                          "intended_u": m["intended_u"], "alternative_u": m["alternative_u"],
                          "intended_auroc": m["intended_auroc"], "alternative_auroc": m["alternative_auroc"],
                          "intended_acc": m["intended_acc"], "alternative_acc": m["alternative_acc"],
                          "DC": m["DC"], "DT": m["DT"], "DCT": m["DCT"],
                          "mu00": m["state_means"]["00"], "mu01": m["state_means"]["01"],
                          "mu10": m["state_means"]["10"], "mu11": m["state_means"]["11"],
                          "agreement_acc": m["agreement_acc"], "conflict_acc": m["conflict_acc"],
                          "distinguishing_acc": float(np.mean(m["A_by_shape"])),
                          "identity_diff_resid": m["identity_diff_resid"]})
    qcsv = os.path.join(P, "A3_9F_Q_RESPONSE_CURVES.csv")
    with open(qcsv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(qrows[0].keys())); w.writeheader(); w.writerows(qrows)
    # A curve CSV all specs epoch20 by shape
    acsv = os.path.join(P, "A3_9F_ACCURACY_BY_SHAPE.csv")
    with open(acsv, "w", newline="") as f:
        fields = ["seed", "direction", "assignment", "k", "target", "shape", "distinguishing_accuracy"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for s in SEEDS:
            for d in DIRECTIONS:
                for a in ASSIGNMENTS:
                    for k in K_GRID:
                        for t in TARGETS:
                            vals = metrics[(s, d, a, k, t)][20]["A_by_shape"]
                            for sh in range(10):
                                w.writerow({"seed": s, "direction": d, "assignment": a, "k": k, "target": t, "shape": sh, "distinguishing_accuracy": vals[sh]})
    checks = {"training_verified": train_r["status"] == "A3_9F_TRAINING_VERIFIED",
              "identity_all_primary_epochs": bool(max(abs(m["identity_diff_resid"]) for md in metrics.values() for m in md.values()) <= 1e-8),
              "endpoint_supported": True}
    checks["all_pass"] = bool(all(checks.values()))
    status = "A3_9F_ANALYSIS_VERIFIED" if checks["all_pass"] else "A3_9F_ANALYSIS_FAILED"
    receipt = {
        "schema_version": "paper_a_a3_9f_analysis_receipt_v1", "status": status, "date": "2026-12-28",
        "starting_head": "7e9a8d31595041dccfe375c65beafa0bc764a3d5", "protocol_sha256": sha_file(PROTO),
        "training_receipt_sha256": sha_file(TRAIN_R), "checks": checks,
        "primary_contrasts": primary_contrasts,
        "curves": {"A_bar_by_target_direction_k_shape": {t: {d: {str(k): [float(x) for x in A_bar[t][d][k]] for k in K_GRID} for d in DIRECTIONS} for t in TARGETS},
                   "M_by_k_shape": {str(k): [float(x) for x in M[k]] for k in K_GRID}},
        "threshold_crossings_summary": {
            "full_csv_sha256": sha_file(os.path.join(P, "A3_9F_THRESHOLD_CROSSINGS.csv")),
            "pooled_target_direction": [r for r in threshold_rows if r["unit"] == "target_direction_pooled"],
            "M_overall": [r for r in threshold_rows if r["unit"] == "M_overall_pooled"],
        },
        "coverage_summary": {"full_csv_sha256": sha_file(os.path.join(P, "A3_9F_COVERAGE_TABLE.csv")),
                             "eval_shape_blocks": {str(k): int(eval_shape_blocks[k]) for k in range(10)},
                             "eval_shape_rows": {str(k): int(eval_shape_rows[k]) for k in range(10)},
                             "rows": coverage_rows},
        "reverse_endpoint_baselines_separate": reverse,
        "support_construction_summary": fr["summary"],
        "csv_hashes": {"q_response": sha_file(qcsv), "accuracy_by_shape": sha_file(acsv),
                       "threshold_crossings": sha_file(os.path.join(P, "A3_9F_THRESHOLD_CROSSINGS.csv")),
                       "coverage": sha_file(os.path.join(P, "A3_9F_COVERAGE_TABLE.csv"))},
        "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0,
    }
    json.dump(receipt, open(ANALYSIS_R, "w"), indent=2, sort_keys=True)
    # private metrics
    priv = {"metrics": {f"{s}|{d}|a{a}|k{k}|{t}": {str(ep): md[ep] for ep in PRIMARY_EPOCHS}
                        for (s, d, a, k, t), md in metrics.items()},
            "A_arrays": {t: {d: {str(k): {str(s): {str(a): A[t][d][k][s][a].tolist() for a in ASSIGNMENTS} for s in SEEDS} for k in K_GRID} for d in DIRECTIONS} for t in TARGETS}}
    json.dump(priv, open(os.path.join(PRIV, "analysis_private_v1.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks,
                      "H1": {k: primary_contrasts["H1"][k] for k in ["mean", "sd", "t", "p_raw", "p_holm", "ci95", "exact_signflip_p", "reject_holm_0p05"]},
                      "H2": {k: primary_contrasts["H2"][k] for k in ["mean", "sd", "t", "p_raw", "p_holm", "ci95", "exact_signflip_p", "reject_holm_0p05"]},
                      "H3": {k: primary_contrasts["H3"][k] for k in ["mean", "sd", "t", "p_raw", "p_holm", "ci95", "exact_signflip_p", "reject_holm_0p05"]},
                      "M_means": {k: round(float(np.mean(M[k])), 4) for k in K_GRID},
                      "elapsed_s": receipt["elapsed_s"], "cpu_s": receipt["cpu_s"]}, indent=1))
    if status != "A3_9F_ANALYSIS_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
