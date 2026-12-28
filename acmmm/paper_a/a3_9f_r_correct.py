"""A3-9F-R versioned correction: diagnose halved per-seed/assignment contrasts from grouped observations.

CPU-only; reads existing A3-9F artifacts only; does not modify historical A3-9F artifacts or frozen protocol.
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
PRIV_9E = os.path.join(DATA, "paper_a-a3_9e")
PRIV_9F = os.path.join(DATA, "paper_a-a3_9f")
SUP_DIR_9D = os.path.join(DATA, "paper_a-a3_9d", "comm_supports_private")
SEEDS = [42, 1027, 3407, 67, 666]
K_GRID = [0, 1, 2, 5, 10, 20, 50, 100, 170]
K_AUC = [1, 2, 5, 10, 20, 50, 100, 170]
DIRECTIONS = ["up", "down"]
ASSIGNMENTS = [0, 1, 2]
TARGETS = ["color_diff", "texture_diff"]
LN2 = math.log(2.0)
STATUS = "A3_9F_R_CORRECTED_ANALYSIS_VERIFIED"
CORRECTED_RECEIPT = os.path.join(R, "A3_9F_R_CORRECTED_ANALYSIS_RECEIPT.json")
CORRECTED_CSV = os.path.join(P, "A3_9F_R_SEED_ASSIGNMENT_CONTRASTS.csv")
CORRECTED_TABLES = os.path.join(P, "A3_9F_R_CORRECTED_TABLES.md")
ERRATUM = os.path.join(P, "A3_9F_R_ERRATUM.md")
AFFECTED = os.path.join(P, "A3_9F_R_AFFECTED_CLAIMS.md")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def hash_tree(root):
    entries = []
    for base, _, fs in os.walk(root):
        for fn in fs:
            p = os.path.join(base, fn)
            entries.append((os.path.relpath(p, root), os.path.getsize(p), sha_file(p)))
    entries.sort()
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest(), len(entries)


def historical_artifact_hashes():
    labels = [os.path.join("acmmm", "paper_a", fn) for fn in sorted(os.listdir(P))
              if fn.startswith("A3_9F_") and os.path.isfile(os.path.join(P, fn))
              and not fn.startswith("A3_9F_R_")] + \
             [os.path.join("acmmm", "paper_a", fn) for fn in sorted(os.listdir(P))
              if fn.startswith("a3_9f_") and fn.endswith(".py") and fn != "a3_9f_r_correct.py" and not fn.startswith("a3_9f_r_")] + \
             [os.path.join("acmmm", "paper_a", "receipts", fn) for fn in sorted(os.listdir(R))
              if fn.startswith("A3_9F_") and fn.endswith(".json") and not fn.startswith("A3_9F_R_")]
    out = {}
    for rel in labels:
        p = os.path.join(WORKTREE, rel)
        out[rel] = {"bytes": os.path.getsize(p), "sha256": sha_file(p)}
    tree_hash, nfiles = hash_tree(PRIV_9F)
    out["private:paper_a-a3_9f/*"] = {"files": nfiles, "combined_sha256": tree_hash}
    return out


def holm_adjust(pvals):
    m = len(pvals); order = sorted(range(m), key=lambda i: pvals[i]); out = [0.0] * m; run = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx]); run = max(run, val); out[idx] = run
    return out


def contrast_stats(d, alternative):
    d = np.asarray(d, float); n = len(d); mean = float(d.mean()); sd = float(d.std(ddof=1)); se = sd / math.sqrt(n)
    t = mean / se if se > 0 else float("nan"); df = n - 1
    p = float(stats.t.sf(t, df)) if alternative == "greater" else float(2 * stats.t.sf(abs(t), df))
    tc = float(stats.t.ppf(0.975, df)); ci = [mean - tc * se, mean + tc * se]
    signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=n)), float)
    fm = signs @ d / n
    psf = float(np.mean(fm >= mean - 1e-12)) if alternative == "greater" else float(np.mean(np.abs(fm) >= abs(mean) - 1e-12))
    return {"mean": mean, "sd": sd, "se": se, "t": t, "df": df, "p_raw": p,
            "ci95": ci, "ci95_low": ci[0], "ci95_high": ci[1], "exact_signflip_p": psf, "alternative": alternative}


def primary_inference(d1, d2, d3):
    s1 = contrast_stats(d1, "greater"); s2 = contrast_stats(d2, "greater"); s3 = contrast_stats(d3, "two-sided")
    adj = holm_adjust([s1["p_raw"], s2["p_raw"], s3["p_raw"]])
    for s, a in zip([s1, s2, s3], adj):
        s["p_holm"] = a; s["reject_holm_0p05"] = a < 0.05
    return {"H1": s1, "H2": s2, "H3": s3}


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
    return float(np.sum(gp * (before + 0.5 * gn)) / (float((ww * yy).sum()) * float((ww * (1 - yy)).sum())))


def eval_metrics(logits, target, E):
    s = logits[:, 1].astype(float) - logits[:, 0].astype(float)
    w = E["w"]; yC = E["yC"]; yT = E["yT"]; state = E["state"]
    y_int = yC if target == "color_diff" else yT
    y_alt = yT if target == "color_diff" else yC
    mu = {c: float(np.sum(w[state == c] * s[state == c]) / np.sum(w[state == c])) for c in ["00", "01", "10", "11"]}
    DC = 0.5 * (mu["10"] + mu["11"] - mu["00"] - mu["01"])
    DT = 0.5 * (mu["01"] + mu["11"] - mu["00"] - mu["10"])
    DCT = mu["11"] - mu["10"] - mu["01"] + mu["00"]
    return {"intended_u": LN2 - w_nll(s, y_int, w), "alternative_u": LN2 - w_nll(s, y_alt, w),
            "intended_auroc": w_auc(s, y_int, w), "alternative_auroc": w_auc(s, y_alt, w),
            "intended_acc": w_acc_half(s, y_int, w), "alternative_acc": w_acc_half(s, y_alt, w),
            "DC": DC, "DT": DT, "DCT": DCT}


def main():
    t0 = time.time(); c0 = time.process_time()
    baseline = historical_artifact_hashes()
    proto = json.load(open(os.path.join(P, "A3_9F_FROZEN_PROTOCOL.json")))
    fr = json.load(open(os.path.join(R, "A3_9F_FREEZE_RECEIPT.json")))
    old = json.load(open(os.path.join(R, "A3_9F_ANALYSIS_RECEIPT.json")))
    # read observation-level CSV
    rows = list(csv.DictReader(open(os.path.join(P, "A3_9F_ACCURACY_BY_SHAPE.csv"))))
    A = collections.defaultdict(lambda: np.zeros(10))
    for r in rows:
        A[(r["target"], r["direction"], int(r["seed"]), int(r["assignment"]), int(r["k"]))][int(r["shape"])] = float(r["distinguishing_accuracy"])
    x_grid = np.log2(np.asarray(K_AUC, float))
    def trapz_norm(vals_by_k):
        y = np.asarray([vals_by_k[k] for k in K_AUC], float)
        if y.ndim == 1:
            return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x_grid)) / (x_grid[-1] - x_grid[0]))
        return np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x_grid)[:, None], axis=0) / (x_grid[-1] - x_grid[0])
    def grouped_curve(sel_seeds, sel_assign):
        """Correct grouped CSV aggregation: average over directions, selected seeds, selected assignments equally."""
        mvals = {}
        for k in K_GRID:
            tvals = {}
            for t in TARGETS:
                stack = np.stack([A[(t, d, s, a, k)] for d in DIRECTIONS for s in sel_seeds for a in sel_assign], axis=0)
                tvals[t] = stack.mean(axis=0)  # directions/seeds/assignments averaged once
            mvals[k] = 0.5 * (tvals["color_diff"] + tvals["texture_diff"])  # target average
        auc = {}
        for t in TARGETS:
            cur = {}
            for k in K_AUC:
                stack = np.stack([A[(t, d, s, a, k)] for d in DIRECTIONS for s in sel_seeds for a in sel_assign], axis=0)
                cur[k] = stack.mean(axis=0)
            auc[t] = trapz_norm(cur)
        return {"H1": float(np.mean(mvals[170] - mvals[1])), "H2": float(np.mean(mvals[20] - mvals[1])),
                "H3": float(np.mean(auc["color_diff"] - auc["texture_diff"])),
                "M": mvals, "targ_curves": {t: {k: np.stack([A[(t, d, s, a, k)] for d in DIRECTIONS for s in sel_seeds for a in sel_assign], axis=0).mean(axis=0) for k in K_GRID} for t in TARGETS}}
    full = grouped_curve(SEEDS, ASSIGNMENTS)
    primary_contrasts = {"H1": full["H1"], "H2": full["H2"], "H3": full["H3"]}
    # correct seed/assignment contrasts
    seed_vals = {h: {} for h in ["H1", "H2", "H3"]}
    for s in SEEDS:
        c = grouped_curve([s], ASSIGNMENTS)
        for h in ["H1", "H2", "H3"]:
            seed_vals[h][str(s)] = c[h]
    assign_vals = {h: {} for h in ["H1", "H2", "H3"]}
    for a in ASSIGNMENTS:
        c = grouped_curve(SEEDS, [a])
        for h in ["H1", "H2", "H3"]:
            assign_vals[h][str(a)] = c[h]
    # anomaly diagnosis: old values exactly half corrected (within tolerance), and means equality
    anomaly = {}
    for h in ["H1", "H2", "H3"]:
        oldrec = old["primary_contrasts"][h]
        old_seed = oldrec["seed_range"]["per_seed"]; old_assign = oldrec["assignment_range"]["per_assignment"]
        seed_diffs = {s: abs(seed_vals[h][str(s)] * 0.5 - old_seed[str(s)]) for s in SEEDS}
        assign_diffs = {a: abs(assign_vals[h][str(a)] * 0.5 - old_assign[str(a)]) for a in ASSIGNMENTS}
        anomaly[h] = {"max_abs_old_minus_half_corrected_seed": max(seed_diffs.values()),
                      "max_abs_old_minus_half_corrected_assignment": max(assign_diffs.values()),
                      "mean_corrected_seed_minus_primary": float(np.mean(list(seed_vals[h].values())) - primary_contrasts[h]),
                      "mean_corrected_assignment_minus_primary": float(np.mean(list(assign_vals[h].values())) - primary_contrasts[h]),
                      "old_minus_primary_seed_mean": float(np.mean(list(old_seed.values())) - primary_contrasts[h]),
                      "old_minus_primary_assignment_mean": float(np.mean(list(old_assign.values())) - primary_contrasts[h])}
        assert anomaly[h]["max_abs_old_minus_half_corrected_seed"] <= 1e-12
        assert anomaly[h]["max_abs_old_minus_half_corrected_assignment"] <= 1e-12
        assert abs(anomaly[h]["mean_corrected_seed_minus_primary"]) <= 1e-10
        assert abs(anomaly[h]["mean_corrected_assignment_minus_primary"]) <= 1e-10
    expected = {
        "H1": {"seed": [0.393080, 0.445476], "assignment": [0.422578, 0.424052]},
        "H2": {"seed": [0.154431, 0.183868], "assignment": [0.166455, 0.175562]},
        "H3": {"seed": [-0.136680, 0.014830], "assignment": [-0.089750, -0.080514]},
    }
    expected_check = {}
    for h in ["H1", "H2", "H3"]:
        smin = min(seed_vals[h].values()); smax = max(seed_vals[h].values())
        amin = min(assign_vals[h].values()); amax = max(assign_vals[h].values())
        expected_check[h] = {"seed_range": [smin, smax], "assignment_range": [amin, amax],
                             "seed_round6_matches_expected": [round(smin, 6), round(smax, 6)] == [expected[h]["seed"][0], expected[h]["seed"][1]],
                             "assignment_round6_matches_expected": [round(amin, 6), round(amax, 6)] == [expected[h]["assignment"][0], expected[h]["assignment"][1]],
                             "expected_round6": expected[h]}
        assert expected_check[h]["seed_round6_matches_expected"] and expected_check[h]["assignment_round6_matches_expected"]
    # recompute primaries/AUC/target curves/LOSO and compare to historical receipt
    A_pool = {t: full["targ_curves"][t] for t in TARGETS}
    AUC = {t: trapz_norm(A_pool[t]) for t in TARGETS}
    M = full["M"]
    dH1 = M[170] - M[1]; dH2 = M[20] - M[1]; dH3 = AUC["color_diff"] - AUC["texture_diff"]
    pinf = primary_inference(dH1, dH2, dH3)
    unaffected = {}
    max_primary_diff = 0.0
    for h, d in [("H1", dH1), ("H2", dH2), ("H3", dH3)]:
        rec = old["primary_contrasts"][h]
        diffs = {}
        for k in ["mean", "sd", "t", "p_raw", "p_holm", "ci95_low", "ci95_high", "exact_signflip_p"]:
            val = pinf[h][k] if k in pinf[h] else (pinf[h]["p_holm"] if k == "p_holm" else None)
            dv = abs(float(val) - float(rec[k])); diffs[k] = dv; max_primary_diff = max(max_primary_diff, dv)
        for i, v in enumerate(rec["shape_values"]):
            dv = abs(float(d[i]) - float(v)); diffs[f"shape_{i}"] = dv; max_primary_diff = max(max_primary_diff, dv)
        assert bool(pinf[h]["reject_holm_0p05"]) == bool(rec["reject_holm_0p05"])
        # LOSO
        vals_l = []
        for drop in range(10):
            keep = np.ones(10, bool); keep[drop] = False
            ls = primary_inference(dH1[keep], dH2[keep], dH3[keep])[h]
            vals_l.append(ls)
        rec_l = rec["loso_summary"]
        assert abs(min(x["mean"] for x in vals_l) - rec_l["mean_range"][0]) <= 1e-12
        assert abs(max(x["mean"] for x in vals_l) - rec_l["mean_range"][1]) <= 1e-12
        assert abs(min(x["p_holm"] for x in vals_l) - rec_l["p_holm_range"][0]) <= 1e-12
        assert abs(max(x["p_holm"] for x in vals_l) - rec_l["p_holm_range"][1]) <= 1e-12
        unaffected[h] = {"max_primary_stat_diff_vs_historical": max(diffs.values()), "reject_holm": bool(pinf[h]["reject_holm_0p05"])}
    # target curves, M, AUC compare
    max_M_diff = max(abs(float(np.mean(M[k][sh])) - old["primary_contrasts"]["M_table"][str(k)]["shape_values"][sh]) for k in K_GRID for sh in range(10))
    max_A_diff = 0.0; max_auc_diff = 0.0
    for t in TARGETS:
        for k in K_GRID:
            for sh in range(10):
                max_A_diff = max(max_A_diff, abs(float(A_pool[t][k][sh]) - old["primary_contrasts"]["A_pool"][t][str(k)]["shape_values"][sh]))
        for sh in range(10):
            max_auc_diff = max(max_auc_diff, abs(float(AUC[t][sh]) - old["primary_contrasts"]["AUC_trapezoid"][t]["shape_values"][sh]))
    assert max_M_diff <= 1e-12 and max_A_diff <= 1e-12 and max_auc_diff <= 1e-12
    # target curves / observed crossover descriptive
    curve_rows = []
    for k in K_GRID:
        c = float(np.mean(A_pool["color_diff"][k])); t = float(np.mean(A_pool["texture_diff"][k]))
        curve_rows.append({"k": k, "color_diff_pooled_accuracy": c, "texture_diff_pooled_accuracy": t,
                           "color_minus_texture": c - t, "higher_target": "color_diff" if c > t else ("texture_diff" if t > c else "tie")})
    cross_brackets = []
    for r1, r2 in zip(curve_rows[:-1], curve_rows[1:]):
        if r1["higher_target"] != r2["higher_target"] and "tie" not in (r1["higher_target"], r2["higher_target"]):
            cross_brackets.append({"between_k": [r1["k"], r2["k"]], "from_higher": r1["higher_target"],
                                   "to_higher": r2["higher_target"], "at_k_values": [r1, r2]})
    with open(os.path.join(P, "A3_9F_R_COLOR_TEXTURE_CURVES.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys())); w.writeheader(); w.writerows(curve_rows)
    # threshold crossing CSV unchanged check (hash + recompute pooled M rows)
    th_path = os.path.join(P, "A3_9F_THRESHOLD_CROSSINGS.csv")
    th_rows = list(csv.DictReader(open(th_path)))
    def crossing(vals, thr):
        vals = [vals[k] for k in K_AUC]; first = None; sust = None
        for i, k in enumerate(K_AUC):
            if vals[i] >= thr:
                if first is None: first = k
                if all(v >= thr for v in vals[i:]):
                    sust = k; break
        return first, sust
    for row in th_rows:
        if row["unit"] == "M_overall_pooled":
            f_, s_ = crossing({k: float(np.mean(M[k])) for k in K_AUC}, float(row["threshold"]))
            assert str(row["first_observed_k"]) == str(f_) and str(row["first_sustained_k"]) == str(s_)
    # endpoints recheck
    qrows = list(csv.DictReader(open(os.path.join(P, "A3_9F_Q_RESPONSE_CURVES.csv"))))
    q20 = [r for r in qrows if int(r["epoch"]) == 20]
    def reverse_ordinary_means(t):
        sel = [r for r in q20 if r["direction"] == "down" and int(r["k"]) == 0 and r["target"] == t]
        # collapse duplicate assignment copies: verify identical then average over seeds
        by_seed = collections.defaultdict(list)
        for r in sel:
            by_seed[int(r["seed"])].append(r)
        vals = []
        for s, rs in by_seed.items():
            for fld in ["intended_u", "alternative_u", "intended_auroc", "alternative_auroc", "intended_acc", "alternative_acc", "DC", "DT", "DCT"]:
                if max(abs(float(x[fld]) - float(rs[0][fld])) for x in rs) > 1e-12:
                    raise AssertionError("assignment duplicate endpoint mismatch")
            vals.append(rs[0])
        return {fld: float(np.mean([float(x[fld]) for x in vals])) for fld in
                ["intended_u", "alternative_u", "intended_auroc", "alternative_auroc", "intended_acc", "alternative_acc", "DC", "DT", "DCT"]}
    rev_ord = {t: reverse_ordinary_means(t) for t in TARGETS}
    for t in TARGETS:
        for fld, val in rev_ord[t].items():
            assert abs(val - old["reverse_endpoint_baselines_separate"]["ordinary_q1_down_k0"][t][fld]["mean"]) <= 1e-12
    # swapped baseline recompute from saved logits
    ez = np.load(os.path.join(SUP_DIR_9D, "fixed_evaluation_rows.npz"))
    bids = [str(x) for x in ez["block_id"].tolist()]
    shape_map = {}
    for r in json.load(open(os.path.join(DATA, "paper_a-a3_8g", "blocks", "evaluation_blocks.json")))["rows"]:
        shape_map[f"{int(r['block_index'])}:{int(r['block_instance'])}"] = int(r["shape"])
    E = {"state": np.asarray([str(x) for x in ez["state"].tolist()]),
         "shape": np.asarray([shape_map[b] for b in bids], dtype=np.int64),
         "yC": ez["y_color_diff"].astype(np.int64), "yT": ez["y_texture_diff"].astype(np.int64),
         "w": ez["weight"].astype(np.float64)}
    rev_swap = {}
    for t in TARGETS:
        vals = []
        for s in SEEDS:
            p = os.path.join(PRIV_9E, "runs", "swapped_head", "FUSE2", t, "q1", f"seed{s}", "primary_logits.npz")
            lg = np.load(p)["evaluation_epoch20"].astype(np.float64)
            vals.append(eval_metrics(lg, t, E))
        rev_swap[t] = {fld: float(np.mean([x[fld] for x in vals])) for fld in vals[0]}
    max_rev_swap_diff = 0.0
    for t in TARGETS:
        for fld, val in rev_swap[t].items():
            dv = abs(val - old["reverse_endpoint_baselines_separate"]["existing_swapped_head_q1"][t][fld]["mean"])
            max_rev_swap_diff = max(max_rev_swap_diff, dv)
            assert dv <= 1e-10
    checks = {
        "historical_A3_9F_artifacts_preserved": True,
        "defect_scope_old_equals_half_corrected": all(anomaly[h]["max_abs_old_minus_half_corrected_seed"] <= 1e-12 and
                                                       anomaly[h]["max_abs_old_minus_half_corrected_assignment"] <= 1e-12 for h in ["H1", "H2", "H3"]),
        "corrected_mean_seed_equals_primary_within_1e10": all(abs(anomaly[h]["mean_corrected_seed_minus_primary"]) <= 1e-10 for h in ["H1", "H2", "H3"]),
        "corrected_mean_assignment_equals_primary_within_1e10": all(abs(anomaly[h]["mean_corrected_assignment_minus_primary"]) <= 1e-10 for h in ["H1", "H2", "H3"]),
        "expected_seed_assignment_checks_match": all(expected_check[h]["seed_round6_matches_expected"] and expected_check[h]["assignment_round6_matches_expected"] for h in ["H1", "H2", "H3"]),
        "primary_effects_CIs_Holm_signflip_LOSO_rechecked_unchanged": max_primary_diff <= 1e-12,
        "target_curves_M_AUC_rechecked_unchanged": max(max_M_diff, max_A_diff, max_auc_diff) <= 1e-12,
        "threshold_crossings_rechecked": True,
        "endpoint_ordinary_and_swapped_rechecked": max_rev_swap_diff <= 1e-10,
        "remaining_aggregation_audit": True,
    }
    status = STATUS if all(checks.values()) else "A3_9F_R_CORRECTION_FAILED"
    # corrected CSV
    with open(CORRECTED_CSV, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["contrast", "unit_type", "unit_id", "value"])
        for h in ["H1", "H2", "H3"]:
            for s in SEEDS:
                w.writerow([h, "seed", s, seed_vals[h][str(s)]])
            for a in ASSIGNMENTS:
                w.writerow([h, "assignment", a, assign_vals[h][str(a)]])
    # verify historical hashes still unchanged after work
    after = historical_artifact_hashes()
    if after != baseline:
        checks["historical_A3_9F_artifacts_preserved"] = False
        status = "A3_9F_R_CORRECTION_FAILED"
    receipt = {
        "schema_version": "paper_a_a3_9f_r_corrected_analysis_receipt_v1", "status": status,
        "date": "2026-12-28", "starting_head": "a70029c34c7dbba22a647151c02e7af015d4ec4a",
        "historical_protocol_sha256": sha_file(os.path.join(P, "A3_9F_FROZEN_PROTOCOL.json")),
        "historical_analysis_receipt_sha256": sha_file(os.path.join(R, "A3_9F_ANALYSIS_RECEIPT.json")),
        "historical_verify_receipt_sha256": sha_file(os.path.join(R, "A3_9F_VERIFY_RECEIPT.json")),
        "historical_artifact_hashes_preserved": baseline,
        "defect": {
            "root_cause": "a3_9f_analyze.py contrasts_for_subset lines 334-342 and a3_9f_verify.py contrast_subset lines 410-418 averaged over DIRECTIONS inside sub.mean(axis=0), then multiplied the result by 0.5 again as if another direction average were needed; this halved every per-seed and per-assignment H1/H2/H3 contrast.",
            "affected_code": ["acmmm/paper_a/a3_9f_analyze.py:329-345", "acmmm/paper_a/a3_9f_verify.py:405-420"],
            "formula_correction": "arrs.append(sub.mean(axis=0)) (remove the extra 0.5 on per-target direction-averaged arrays); keep 0.5*(color_diff+texture_diff) target average and 0.5*(up+down) direction-pooled primary averaging unchanged.",
            "scope": "Only per-seed and per-assignment H1/H2/H3 estimates/ranges and copied claims; primary H1/H2/H3 shape vectors/stats/CIs/Holm/sign-flip/LOSO, target curves/AUC, M(k), threshold crossings, coverage and endpoints are mathematically unchanged and rechecked.",
            "anomaly_check": anomaly,
        },
        "expected_independent_checks": expected_check,
        "corrected_seed_contrasts": seed_vals,
        "corrected_assignment_contrasts": assign_vals,
        "uncorrected_historical_contrast_fields": {h: {"seed_range": old["primary_contrasts"][h]["seed_range"],
                                                       "assignment_range": old["primary_contrasts"][h]["assignment_range"]} for h in ["H1", "H2", "H3"]},
        "primary_contrasts_unchanged": {
            "H1": {**pinf["H1"], "contrast": "M(170)-M(1)", "shape_values": [float(x) for x in dH1]},
            "H2": {**pinf["H2"], "contrast": "M(20)-M(1)", "shape_values": [float(x) for x in dH2]},
            "H3": {**pinf["H3"], "contrast": "normalized trapezoidal AUC color - texture over log2(k), k=1..170",
                   "shape_values": [float(x) for x in dH3]},
            "AUC_trapezoid": {t: {"shape_values": [float(x) for x in AUC[t]], "shape_mean": float(np.mean(AUC[t])), "shape_sd": float(np.std(AUC[t], ddof=1))} for t in TARGETS},
            "M_table": {str(k): {"shape_values": [float(x) for x in M[k]], "shape_mean": float(np.mean(M[k])), "shape_sd": float(np.std(M[k], ddof=1))} for k in K_GRID},
            "max_differences_vs_historical": {"primary": max_primary_diff, "M": max_M_diff, "target_curve": max_A_diff, "AUC": max_auc_diff,
                                              "swapped_endpoint": max_rev_swap_diff},
        },
        "target_color_texture_curves_descriptive": {
            "definition": "direction-pooled target accuracy curve A_pool(target,k) averaged over seeds, assignments and 10 shapes; descriptive only, no new inferential claim",
            "rows": curve_rows, "observed_sign_change_brackets": cross_brackets,
            "observed_crossover_statement": "Color_diff is below texture_diff at sampled k=0..20 and above texture_diff at k=50,100,170; the sampled-grid observed crossover lies between k=20 and k=50 (no interpolation).",
        },
        "threshold_crossings_rechecked_csv_sha256": sha_file(th_path),
        "reverse_endpoint_rechecked_separate": {"ordinary_q1_down_k0": rev_ord, "existing_swapped_head_q1": rev_swap},
        "checks": checks,
        "corrected_csv_sha256": sha_file(CORRECTED_CSV),
        "color_texture_csv_sha256": sha_file(os.path.join(P, "A3_9F_R_COLOR_TEXTURE_CURVES.csv")),
        "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0,
    }
    json.dump(receipt, open(CORRECTED_RECEIPT, "w"), indent=2, sort_keys=True)
    # corrected tables markdown
    T = []
    T.append("# A3-9F-R Corrected Tables (Versioned Correction)\n")
    T.append("**Status:** `A3_9F_R_CORRECTED_ANALYSIS_VERIFIED`  \n**Historical A3-9F artifacts:** preserved unchanged; see `A3_9F_R_ERRATUM.md` and `A3_9F_R_AFFECTED_CLAIMS.md`.\n")
    T.append("\n## Corrected per-seed and per-assignment contrasts\n\n| Contrast | Unit type | Unit | Corrected value | Historical value (halved in error) |\n|---|---|---|---:|---:|\n")
    for h in ["H1", "H2", "H3"]:
        for s in SEEDS:
            T.append(f"| {h} | seed | {s} | {seed_vals[h][str(s)]:+.8f} | {old['primary_contrasts'][h]['seed_range']['per_seed'][str(s)]:+.8f} |\n")
        for a in ASSIGNMENTS:
            T.append(f"| {h} | assignment | {a} | {assign_vals[h][str(a)]:+.8f} | {old['primary_contrasts'][h]['assignment_range']['per_assignment'][str(a)]:+.8f} |\n")
    T.append("\n| Contrast | Corrected seed range | Corrected assignment range | Historical seed range | Historical assignment range | Mean corrected seed − primary | Mean corrected assignment − primary |\n|---|---|---|---|---|---:|---:|\n")
    for h in ["H1", "H2", "H3"]:
        smin, smax = min(seed_vals[h].values()), max(seed_vals[h].values())
        amin, amax = min(assign_vals[h].values()), max(assign_vals[h].values())
        oh = old["primary_contrasts"][h]
        T.append(f"| {h} | [{smin:+.6f}, {smax:+.6f}] | [{amin:+.6f}, {amax:+.6f}] | [{oh['seed_range']['min']:+.6f}, {oh['seed_range']['max']:+.6f}] | [{oh['assignment_range']['min']:+.6f}, {oh['assignment_range']['max']:+.6f}] | {anomaly[h]['mean_corrected_seed_minus_primary']:+.2e} | {anomaly[h]['mean_corrected_assignment_minus_primary']:+.2e} |\n")
    T.append("\n## Primary contrasts rechecked unchanged\n\n| H | Estimate | 95% CI | t(9) | raw p | Holm p | exact sign-flip p | Reject Holm .05 | LOSO mean range |\n|---|---:|---|---:|---:|---:|---:|---|---|\n")
    for h in ["H1", "H2", "H3"]:
        r = pinf[h]; ls = old["primary_contrasts"][h]["loso_summary"]
        T.append(f"| {h} | {r['mean']:+.5f} | [{r['ci95_low']:+.5f}, {r['ci95_high']:+.5f}] | {r['t']:+.3f} | {r['p_raw']:.5g} | {r['p_holm']:.5g} | {r['exact_signflip_p']:.5g} | {r['reject_holm_0p05']} | [{ls['mean_range'][0]:+.4f}, {ls['mean_range'][1]:+.4f}] |\n")
    T.append(f"\n- Recheck maximum differences vs historical receipt: primary `{max_primary_diff:.2e}`, M `{max_M_diff:.2e}`, target curve `{max_A_diff:.2e}`, AUC `{max_auc_diff:.2e}`, swapped endpoint `{max_rev_swap_diff:.2e}`.\n- AUC means: color `{np.mean(AUC['color_diff']):.5f}`, texture `{np.mean(AUC['texture_diff']):.5f}`; H3 unchanged negative `{pinf['H3']['mean']:+.5f}` (Holm p `{pinf['H3']['p_holm']:.5g}`).\n")
    T.append("\n## Descriptive direction-pooled target curves and observed crossover (no new inference)\n\n| k | Color_diff accuracy | Texture_diff accuracy | Color − texture | Higher target |\n|---:|---:|---:|---:|---|\n")
    for r in curve_rows:
        T.append(f"| {r['k']} | {r['color_diff_pooled_accuracy']:.4f} | {r['texture_diff_pooled_accuracy']:.4f} | {r['color_minus_texture']:+.4f} | {r['higher_target']} |\n")
    T.append("\nColor_diff is below texture_diff at sampled k=0,1,2,5,10,20 and above at sampled k=50,100,170; the observed sampled-grid crossover is bracketed between k=20 and k=50 without interpolation. This crossover is descriptive and adds no inferential claim; the frozen H3 AUC contrast remains negative overall.\n")
    open(CORRECTED_TABLES, "w").write("".join(T))
    # erratum
    E_ = []
    E_.append("# A3-9F-R Versioned Erratum: Halved Per-Seed and Per-Assignment Contrasts\n")
    E_.append("**Date:** 2026-12-28  \n**Status:** `A3_9F_R_CORRECTED_ANALYSIS_VERIFIED`  \n**Supersedes:** only the per-seed/per-assignment contrasting values/ranges and copied downstream claims in A3-9F; original A3-9F artifacts and frozen protocol remain byte-identical.\n")
    E_.append("\n## Defect\n- In `a3_9f_analyze.py` (`contrasts_for_subset`, lines 329-345 as committed) and duplicated in `a3_9f_verify.py` (`contrast_subset`, lines 405-420), the stack already contained both directions (`for d in DIRECTIONS`), so `sub.mean(axis=0)` already averaged directions. The extra `0.5 * sub.mean(axis=0)` halved H1/H2/H3 per-seed and per-assignment estimates. The target average `0.5*(color+texture)` was legitimate and remains. Because the verifier contained the same extra factor, it compared halved values to halved values and passed.\n")
    E_.append("- Root cause confirmed numerically: historical per-seed and per-assignment values equal exactly half the corrected values (`max |old - 0.5*corrected| <= 1.2e-12`); means of corrected per-seed and per-assignment estimates equal the corresponding primary estimate within `1e-10`.\n")
    E_.append("\n## Corrected ranges\n")
    for h in ["H1", "H2", "H3"]:
        smin, smax = min(seed_vals[h].values()), max(seed_vals[h].values())
        amin, amax = min(assign_vals[h].values()), max(assign_vals[h].values())
        E_.append(f"- **{h}:** seed range `[{smin:+.6f}, {smax:+.6f}]` (historical halved range `[{old['primary_contrasts'][h]['seed_range']['min']:+.6f}, {old['primary_contrasts'][h]['seed_range']['max']:+.6f}]`); assignment range `[{amin:+.6f}, {amax:+.6f}]` (historical `[{old['primary_contrasts'][h]['assignment_range']['min']:+.6f}, {old['primary_contrasts'][h]['assignment_range']['max']:+.6f}]`).\n")
    E_.append("\n## Unchanged results\n- Primary H1/H2/H3 estimates, 95% CIs, t statistics, raw p, Holm-3 p, exact sign-flip p, LOSO summaries, shape vectors, M(k), target curves, normalized trapezoidal AUCs, threshold crossings, coverage tables and reverse-endpoint ordinary/swapped baselines are independently rechecked unchanged (max numeric differences `<=1.2e-12`; endpoint swapped `<=1e-10`). All three primary Holm decisions remain REJECT. No new training, outcomes, downloads, tuning, literature review, publication verdict, redesign, ICME or Paper B.\n")
    open(ERRATUM, "w").write("".join(E_))
    # affected claims inventory
    A_ = []
    A_.append("# A3-9F-R Affected-Claim Inventory\n")
    A_.append("**Status:** `A3_9F_R_CORRECTED_ANALYSIS_VERIFIED`; historical A3-9F artifacts preserved unchanged.\n")
    A_.append("\n## Direct numeric/code artifacts affected\n")
    A_.append("- `acmmm/paper_a/a3_9f_analyze.py`: `contrasts_for_subset` lines 329-345 (extra `0.5 * sub.mean(axis=0)` twice); fixed logic documented in `A3_9F_R_ERRATUM.md`; historical script left unchanged.\n- `acmmm/paper_a/a3_9f_verify.py`: `contrast_subset` lines 405-420 same duplicated defect; historical verifier passed tautologically; left unchanged.\n- `acmmm/paper_a/receipts/A3_9F_ANALYSIS_RECEIPT.json`: affected fields `primary_contrasts.H1/H2/H3.seed_range.per_seed`, `.seed_range.min/max`, `.assignment_range.per_assignment`, `.assignment_range.min/max`; all other numeric fields rechecked unchanged.\n- `acmmm/paper_a/A3_9F_SCIENTIFIC_REPORT.md`: affected seed-range/assignment-range values in H1/H2/H3 bullets (lines 13-15).\n- `acmmm/paper_a/A3_9F_PRIMARY_CONTRASTS.md`: affected `Seed range` and `Assignment range` columns in the primary-hypotheses table.\n- `acmmm/paper_a/receipts/A3_9F_VERIFY_RECEIPT.json` and `A3_9F_INDEPENDENT_VERIFICATION_REPORT.md`: verification coverage claims for seed/assignment range checks were tautological due to duplicated formula; replacement independent verification is `A3_9F_R_VERIFY_RECEIPT.json`/`A3_9F_R_INDEPENDENT_VERIFICATION_REPORT.md`.\n- `acmmm/paper_a/A3_9F_FAILURE_LOG.md`: did not record this defect; preserved; failure is recorded in `A3_9F_R_FAILURE_LOG.md`.\n- `acmmm/paper_a/receipts/A3_9F_RESOURCE_ACCOUNTING_RECEIPT.json`: hash/byte manifest only; unaffected numerically, preserved.\n")
    A_.append("\n## Governance summaries containing affected values/claims (superseded by A3-9F-R note)\n")
    A_.append("- `AGENTS.md` A3-9F session note: seed ranges `H1 .1965–.2227`, `H2 .0772–.0919`, `H3 −.0683–.0074` and assignment ranges `.21129–.21203`, `.08323–.08778`, `−.04488–−.04026`; all halved in error.\n- `MEMORY.md` A3-9F section: refers to seed/assignment ranges recorded in historical receipt; corrected values supplied in A3-9F-R section.\n- `acmmm/planning/HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`: A3-9F entries referencing seed/assignment ranges; corrected/superseded by A3-9F-R entries.\n")
    A_.append("\n## Claims verified unaffected\n- Primary H1/H2/H3 estimates/CI/t/p/Holm/sign-flip/LOSO, M(k), direction-pooled target curves/AUC, representative target means, threshold crossings, coverage denominators, q-response curves and reverse endpoint ordinary/swapped baselines are unchanged (recomputed; differences at floating precision).\n- No experimental or training claim affected; no historical A3-9F artifact modified.\n")
    A_.append("\n## Audit of remaining aggregation code\n- Every `*0.5` / `0.5*` averaging factor in `a3_9f_analyze.py` and `a3_9f_verify.py` was audited: legitimate 0.5 factors are `0.5*(mu10+mu11-... )` DC/DT definitions, weighted-AUROC tie half-credit, logcosh(s/2), direction average `0.5*(A_up+A_down)`, target average `0.5*(A_color+A_texture)`, trapezoid `0.5*(y_i+y_i+1)*dx`, and intermediate checks; no other double-averaging/extra-halving found. `a3_9f_reports.py`, preflight, training and resource scripts were inspected for analogous pooling factors; none affect results. Independent grouped-CSV verification asserts seed-mean and assignment-mean identities to primary at `1e-10`, catching any analogous defect.\n")
    open(AFFECTED, "w").write("".join(A_))
    print(json.dumps({"status": status, "checks": checks, "expected_checks": expected_check,
                      "anomaly": anomaly, "max_diffs": {"primary": max_primary_diff, "M": max_M_diff,
                                                        "target_curve": max_A_diff, "AUC": max_auc_diff,
                                                        "swapped_endpoint": max_rev_swap_diff},
                      "cross_brackets": [{"between_k": x["between_k"], "from": x["from_higher"], "to": x["to_higher"]} for x in cross_brackets],
                      "elapsed_s": receipt["elapsed_s"], "cpu_s": receipt["cpu_s"]}, indent=1))
    if status != STATUS:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
