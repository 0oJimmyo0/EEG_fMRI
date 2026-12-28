"""A3-9E analysis and inference (reads frozen saved training outputs; no training)."""
from __future__ import annotations

import collections
import csv
import hashlib
import itertools
import json
import math
import os
import sys
import time

import numpy as np
from scipy import stats

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
PRIV = os.path.join(DATA, "paper_a-a3_9e")
RUN_DIR = os.path.join(PRIV, "runs")
SUP_DIR = os.path.join(PRIV_9D, "comm_supports_private")
PROTO = os.path.join(P, "A3_9E_FROZEN_PROTOCOL.json")
FREEZE_R = os.path.join(R, "A3_9E_FREEZE_RECEIPT.json")
TRAIN_R = os.path.join(R, "A3_9E_TRAINING_RECEIPT.json")
ANALYSIS_R = os.path.join(R, "A3_9E_ANALYSIS_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
Q_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
ARMS = ["ADD2", "FUSE2"]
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


def qtag(q):
    return f"q{q:g}".replace(".", "p")


def run_path(variant, arm, target, q, seed):
    return os.path.join(RUN_DIR, variant, arm, target, qtag(q), f"seed{seed}")


def weighted_nll(s, y, w):
    s = np.asarray(s, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64); sw = float(w.sum())
    return float(np.sum(w * (np.logaddexp(0.0, s) - y * s)) / sw)


def half_credit_acc(s, y, w):
    s = np.asarray(s, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    w = np.asarray(w, dtype=np.float64); sw = float(w.sum())
    contrib = np.where(s == 0.0, 0.5, ((s > 0.0).astype(np.int64) == y).astype(np.float64))
    return float(np.sum(w * contrib) / sw)


def weighted_auroc(s, y, w):
    s = np.asarray(s, dtype=np.float64); y = np.asarray(y, dtype=np.int64); w = np.asarray(w, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    ss = s[order]; yy = y[order]; ww = w[order]
    n = len(ss)
    if n == 0:
        return float("nan")
    starts = np.r_[0, np.where(ss[1:] != ss[:-1])[0] + 1]
    group_neg = np.add.reduceat(ww * (1 - yy), starts)
    group_pos = np.add.reduceat(ww * yy, starts)
    cum_neg_before = np.r_[0.0, np.cumsum(group_neg)[:-1]]
    contrib = np.sum(group_pos * (cum_neg_before + 0.5 * group_neg))
    Wp = float(np.sum(ww * yy)); Wn = float(np.sum(ww * (1 - yy)))
    if Wp <= 0 or Wn <= 0:
        return float("nan")
    return float(contrib / (Wp * Wn))


def logcosh_np(x):
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax)) - LN2


def eval_metrics(logits, target, E):
    s = (logits[:, 1].astype(np.float64) - logits[:, 0].astype(np.float64))
    w = E["weights"]; yC = E["yC"]; yT = E["yT"]; state = E["state"]; shape = E["shape"]
    y_int = yC if target == "color_diff" else yT
    y_alt = yT if target == "color_diff" else yC
    nll_int = weighted_nll(s, y_int, w); nll_alt = weighted_nll(s, y_alt, w)
    U_C = LN2 - weighted_nll(s, yC, w); U_T = LN2 - weighted_nll(s, yT, w)
    states = {}
    for st in STATE_ORDER:
        m = state == st
        ws = w[m]; ss = s[m]
        wsn = ws / ws.sum()
        states[st] = {
            "n": int(m.sum()),
            "mean_s": float(np.sum(wsn * ss)),
            "acc_intended": half_credit_acc(ss, y_int[m], ws),
            "u_intended": LN2 - weighted_nll(ss, y_int[m], ws),
            "nll_intended": weighted_nll(ss, y_int[m], ws),
        }
    mu = {st: states[st]["mean_s"] for st in STATE_ORDER}
    DC = 0.5 * (mu["10"] + mu["11"] - mu["00"] - mu["01"])
    DT = 0.5 * (mu["01"] + mu["11"] - mu["00"] - mu["10"])
    DCT = mu["11"] - mu["10"] - mu["01"] + mu["00"]
    wnorm = w / w.sum()
    mean_lc = float(np.sum(wnorm * logcosh_np(s / 2.0)))
    agree_mask = (state == "00") | (state == "11")
    conflict_mask = (state == "01") | (state == "10")
    agree_acc = half_credit_acc(s[agree_mask], y_int[agree_mask], w[agree_mask])
    conflict_acc = half_credit_acc(s[conflict_mask], y_int[conflict_mask], w[conflict_mask])
    per_shape = {}
    for sh in range(10):
        sm = shape == sh
        wsm = w[sm]; smn = sm & agree_mask; scf = sm & conflict_mask
        per_shape[str(sh)] = {
            "agreement_acc": half_credit_acc(s[smn], y_int[smn], w[smn]),
            "conflict_acc": half_credit_acc(s[scf], y_int[scf], w[scf]),
            "intended_acc": half_credit_acc(s[sm], y_int[sm], wsm),
            "n": int(sm.sum()),
        }
    return {
        "intended_u": float(LN2 - nll_int), "intended_nll": float(nll_int),
        "alternative_u": float(LN2 - nll_alt), "alternative_nll": float(nll_alt),
        "u_C": float(U_C), "u_T": float(U_T),
        "intended_auroc": weighted_auroc(s, y_int, w), "alternative_auroc": weighted_auroc(s, y_alt, w),
        "intended_acc": half_credit_acc(s, y_int, w), "alternative_acc": half_credit_acc(s, y_alt, w),
        "DC": float(DC), "DT": float(DT), "DCT": float(DCT), "mean_logcosh": mean_lc,
        "state_means": mu, "states": states,
        "agreement_acc": agree_acc, "conflict_acc": conflict_acc,
        "identity_uc_resid": float(U_C - (DC / 4.0 - mean_lc)),
        "identity_ut_resid": float(U_T - (DT / 4.0 - mean_lc)),
        "identity_diff_resid": float((U_C - U_T) - ((DC - DT) / 4.0)),
        "mean_abs_s": float(np.sum(wnorm * np.abs(s))), "rms_s": float(math.sqrt(np.sum(wnorm * s * s))),
        "per_shape": per_shape,
    }


def holm_adjust(pvals):
    m = len(pvals); order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m; running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adj[idx] = running
    return adj


def contrast_stats(d, alternative="greater"):
    d = np.asarray(d, dtype=np.float64); n = len(d)
    mean = float(np.mean(d)); sd = float(np.std(d, ddof=1)); se = sd / math.sqrt(n) if n > 1 else float("nan")
    t = mean / se if se and se > 0 else float("nan")
    df = n - 1
    if alternative == "greater":
        p = float(stats.t.sf(t, df))
    else:
        p = float(2.0 * stats.t.sf(abs(t), df))
    tcrit = float(stats.t.ppf(0.975, df))
    ci = [mean - tcrit * se, mean + tcrit * se]
    signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
    fm = signs @ d / n
    if alternative == "greater":
        p_sf = float(np.mean(fm >= mean - 1e-12))
    else:
        p_sf = float(np.mean(np.abs(fm) >= abs(mean) - 1e-12))
    return {"mean": mean, "sd": sd, "se": se, "t": t, "df": df, "p_raw": p,
            "ci95": ci, "ci95_low": ci[0], "ci95_high": ci[1],
            "exact_signflip_p": p_sf, "alternative": alternative}


def load_training():
    fr = json.load(open(FREEZE_R))
    proto = json.load(open(PROTO))
    assert sha_file(PROTO) == fr["protocol_sha256"]
    # load eval manifest
    ez = np.load(os.path.join(SUP_DIR, "fixed_evaluation_rows.npz"))
    block_ids = [str(x) for x in ez["block_id"].tolist()]
    E = {
        "state": np.asarray([str(x) for x in ez["state"].tolist()]),
        "shape": np.asarray([int(x) for x in ez["block_id"].shape[:-1]], dtype=np.int64) if False else None,
        "yC": ez["y_color_diff"].astype(np.int64), "yT": ez["y_texture_diff"].astype(np.int64),
        "weights": ez["weight"].astype(np.float64),
    }
    # shape from A3-8G evaluation manifest via block_id -> shape
    obs = json.load(open(os.path.join(DATA, "paper_a-a3_8g", "blocks", "evaluation_blocks.json")))["rows"]
    shape_map = {}
    for r in obs:
        bid = f"{int(r['block_index'])}:{int(r['block_instance'])}"
        shape_map[bid] = int(r["shape"])
    E["shape"] = np.asarray([shape_map[b] for b in block_ids], dtype=np.int64)
    return proto, fr, E


def collect_runs_and_training_receipt(E, fr):
    runs = {}; meta_list = []; all_ok = True; file_hash_errors = []
    specs = []
    for arm in ARMS:
        for target in TARGETS:
            for q in Q_GRID:
                for seed in SEEDS:
                    specs.append({"variant": "ordinary", "arm": arm, "target": target, "q": q, "seed": seed})
    for arm in ["FUSE2"]:
        for target in TARGETS:
            for seed in SEEDS:
                specs.append({"variant": "swapped_head", "arm": arm, "target": target, "q": 1.0, "seed": seed})
    for spec in specs:
        p = run_path(spec["variant"], spec["arm"], spec["target"], spec["q"], spec["seed"])
        mp = os.path.join(p, "meta.json")
        if not os.path.exists(mp):
            all_ok = False; continue
        m = json.load(open(mp))
        for fn, h in m["file_hashes"].items():
            fp = os.path.join(p, fn)
            if not os.path.exists(fp) or sha_file(fp) != h:
                file_hash_errors.append((p, fn)); all_ok = False
        if sha_file(PROTO) != m["protocol_sha256"]:
            all_ok = False
        prim = np.load(os.path.join(p, "primary_logits.npz"))
        for ep in PRIMARY_EPOCHS:
            if prim[f"evaluation_epoch{ep}"].shape != (len(E["state"]), 2):
                all_ok = False
        sec = np.load(os.path.join(p, "secondary_logits.npz"))
        if sec["evaluation"].shape != (len(E["state"]), 2):
            all_ok = False
        key = (spec["variant"], spec["arm"], spec["target"], spec["q"], spec["seed"])
        runs[key] = {"meta": m, "path": p, "primary": prim, "secondary": sec}
        meta_list.append({"variant": spec["variant"], "arm": spec["arm"], "target": spec["target"], "q": spec["q"],
                          "seed": spec["seed"], "meta": m})
    status = "A3_9E_TRAINING_VERIFIED" if (all_ok and len(runs) == 150 and len(file_hash_errors) == 0) else "A3_9E_TRAINING_FAILED"
    # init parity checks
    enc_parity = True; full_parity = True
    for seed in SEEDS:
        enc_h = set(); full_by_arm = collections.defaultdict(set)
        for arm in ARMS:
            for target in TARGETS:
                for q in Q_GRID:
                    key = ("ordinary", arm, target, q, seed)
                    if key not in runs:
                        enc_parity = False; full_parity = False; continue
                    m = runs[key]["meta"]
                    enc_h.add(m["init_encoder_hash"])
                    full_by_arm[arm].add(m["init_state_hash"])
        if len(enc_h) != 1:
            enc_parity = False
        for arm in ARMS:
            if len(full_by_arm[arm]) != 1:
                full_parity = False
    total_cpu = sum(x["meta"]["cpu_s"] for x in meta_list)
    total_wall = sum(x["meta"]["elapsed_s"] for x in meta_list)
    total_epochs = sum(x["meta"]["n_epochs_run"] for x in meta_list)
    train_r = {
        "schema_version": "paper_a_a3_9e_training_receipt_v1", "status": status, "date": "2026-12-28",
        "starting_head": "1a3b101e2de1129f599183fc428bfcd0f16200a9", "protocol_sha256": sha_file(PROTO),
        "counts": {"expected_ordinary": 140, "expected_swapped_head": 10, "found_total": len(runs),
                   "ordinary": sum(1 for k in runs if k[0] == "ordinary"),
                   "swapped_head": sum(1 for k in runs if k[0] == "swapped_head")},
        "all_run_file_hashes_verified": len(file_hash_errors) == 0,
        "encoder_init_parity_across_arms_targets_q_seeds": bool(enc_parity),
        "full_init_parity_across_targets_q_within_arm_seed": bool(full_parity),
        "measured_training_cpu_s_sum": total_cpu, "measured_training_elapsed_s_sum": total_wall,
        "measured_total_epochs_run": total_epochs,
        "selected_epoch_range": [min(x["meta"]["selected_epoch"] for x in meta_list), max(x["meta"]["selected_epoch"] for x in meta_list)],
        "n_epochs_run_range": [min(x["meta"]["n_epochs_run"] for x in meta_list), max(x["meta"]["n_epochs_run"] for x in meta_list)],
        "runs": [{"variant": x["variant"], "arm": x["arm"], "target": x["target"], "q": x["q"], "seed": x["seed"],
                  "n_epochs_run": x["meta"]["n_epochs_run"], "selected_epoch": x["meta"]["selected_epoch"],
                  "selected_val_nll": x["meta"]["selected_val_nll"], "temperature": x["meta"]["temperature"],
                  "cpu_s": x["meta"]["cpu_s"], "elapsed_s": x["meta"]["elapsed_s"],
                  "init_state_hash": x["meta"]["init_state_hash"]} for x in meta_list],
    }
    json.dump(train_r, open(TRAIN_R, "w"), indent=2, sort_keys=True)
    return runs, train_r


def additive_bounds(E, runs):
    # ensure contiguous eval block groups
    ez = np.load(os.path.join(SUP_DIR, "fixed_evaluation_rows.npz"))
    bids = [str(x) for x in ez["block_id"].tolist()]
    blocks = []; groups = []; cur = bids[0]; start = 0
    for i in range(1, len(bids)):
        if bids[i] != cur:
            groups.append(np.arange(start, i)); blocks.append(cur); cur = bids[i]; start = i
    groups.append(np.arange(start, len(bids))); blocks.append(cur)
    assert len(groups) == 171 and all(len(g) == 32 for g in groups)
    w = E["weights"]; yC = E["yC"]; yT = E["yT"]
    max_violation = 0.0; max_agg_U = -1e9; count_scores = 0
    for (variant, arm, target, q, seed), run in runs.items():
        if arm != "ADD2":
            continue
        for ep in PRIMARY_EPOCHS:
            z = run["primary"][f"evaluation_epoch{ep}"]
            s = z[:, 1].astype(np.float64) - z[:, 0].astype(np.float64)
            for y in (yC, yT):
                for idx in groups:
                    ww = w[idx] / w[idx].sum()
                    nll = float(np.sum(ww * (np.logaddexp(0.0, s[idx]) - y[idx] * s[idx])))
                    max_violation = max(max_violation, LN2 - nll)
                U = LN2 - weighted_nll(s, y, w)
                max_agg_U = max(max_agg_U, U)
                count_scores += 1
    return {"max_block_nll_violation_below_ln2": float(max_violation),
            "max_aggregate_U": float(max_agg_U), "n_arm_target_blocks_scored": count_scores,
            "tolerance": 1e-6, "pass": bool(max_violation <= 1e-6 and max_agg_U <= 1e-6)}


def main():
    t0 = time.time(); c0 = time.process_time()
    proto, fr, E = load_training()
    assert sha_file(PROTO) == fr["protocol_sha256"]
    runs, train_r = collect_runs_and_training_receipt(E, fr)
    if train_r["status"] != "A3_9E_TRAINING_VERIFIED":
        raise SystemExit("training incomplete or corrupted")
    # ---------- primary metrics all runs/epochs ----------
    metrics = {}  # key -> epoch -> metrics
    max_identity_resid = {"uc": 0.0, "ut": 0.0, "diff": 0.0}
    for key, run in runs.items():
        variant, arm, target, q, seed = key
        metrics[key] = {}
        for ep in PRIMARY_EPOCHS:
            m = eval_metrics(run["primary"][f"evaluation_epoch{ep}"], target, E)
            metrics[key][ep] = m
            max_identity_resid["uc"] = max(max_identity_resid["uc"], abs(m["identity_uc_resid"]))
            max_identity_resid["ut"] = max(max_identity_resid["ut"], abs(m["identity_ut_resid"]))
            max_identity_resid["diff"] = max(max_identity_resid["diff"], abs(m["identity_diff_resid"]))
    identities = {**max_identity_resid, "tolerance": 1e-8, "pass": bool(max(max_identity_resid.values()) <= 1e-8)}
    add_bounds = additive_bounds(E, runs)
    # ---------- secondary selected raw/calibrated metrics ----------
    secondary = {}
    for key, run in runs.items():
        variant, arm, target, q, seed = key
        logits_sel = run["secondary"]["evaluation"].astype(np.float64)
        T = float(run["meta"]["temperature"])
        raw = eval_metrics(logits_sel, target, E)
        cal = eval_metrics(logits_sel / T, target, E)
        secondary[key] = {"selected_epoch": run["meta"]["selected_epoch"], "n_epochs_run": run["meta"]["n_epochs_run"],
                          "temperature": T, "raw": raw, "calibrated": cal}
    # ---------- q=0 C/T parity ----------
    q0_parity = []
    q0_ok = True
    for arm in ARMS:
        for seed in SEEDS:
            c = runs.get(("ordinary", arm, "color_diff", 0.0, seed))
            t = runs.get(("ordinary", arm, "texture_diff", 0.0, seed))
            if c is None or t is None:
                q0_ok = False; continue
            # training labels identical at q0 support
            z = np.load(os.path.join(SUP_DIR, f"seed{seed}_q0.npz"))
            label_parity = bool(np.array_equal(z["y_color_diff"].astype(int), z["y_texture_diff"].astype(int)))
            max_state = 0.0; max_logit = 0.0; pred_equal = True
            import torch
            for ep in PRIMARY_EPOCHS:
                sdC = torch.load(os.path.join(c["path"], f"state_epoch{ep}.pt"), map_location="cpu", weights_only=False)
                sdT = torch.load(os.path.join(t["path"], f"state_epoch{ep}.pt"), map_location="cpu", weights_only=False)
                for k in sdC:
                    max_state = max(max_state, float(torch.max(torch.abs(sdC[k].float() - sdT[k].float())).item()))
                lc = c["primary"][f"evaluation_epoch{ep}"].astype(np.float64)
                lt = t["primary"][f"evaluation_epoch{ep}"].astype(np.float64)
                max_logit = max(max_logit, float(np.max(np.abs(lc - lt))))
                if not np.array_equal(np.argmax(lc, axis=1), np.argmax(lt, axis=1)):
                    pred_equal = False
            hC = c["meta"]["history"]; hT = t["meta"]["history"]
            common = min(len(hC), len(hT))
            max_loss_diff = max(abs(hC[i]["train_loss"] - hT[i]["train_loss"]) for i in range(common))
            entry = {"arm": arm, "seed": seed, "label_parity_q0_support": label_parity,
                     "max_abs_state_diff_primary_epochs": max_state,
                     "max_abs_eval_logit_diff_primary_epochs": max_logit,
                     "predictions_identical_primary_epochs": pred_equal,
                     "max_abs_train_loss_diff_common_epochs": max_loss_diff,
                     "n_epochs_C": len(hC), "n_epochs_T": len(hT),
                     "selected_epoch_C": c["meta"]["selected_epoch"], "selected_epoch_T": t["meta"]["selected_epoch"],
                     "exact_primary_parity": bool(label_parity and max_state == 0.0 and max_logit == 0.0 and pred_equal and max_loss_diff == 0.0)}
            q0_parity.append(entry)
            if not entry["exact_primary_parity"]:
                q0_ok = False
    q0_summary = {"all_exact": bool(q0_ok), "n_runs_pairs": len(q0_parity),
                  "max_state_diff": max(x["max_abs_state_diff_primary_epochs"] for x in q0_parity),
                  "max_logit_diff": max(x["max_abs_eval_logit_diff_primary_epochs"] for x in q0_parity),
                  "max_train_loss_diff": max(x["max_abs_train_loss_diff_common_epochs"] for x in q0_parity),
                  "per_pair": q0_parity}
    # ---------- q=1 swapped output-head control ----------
    swapped = []
    swap_ok = True; swap_max = {"state": 0.0, "logit": 0.0, "score_sum": 0.0, "train_loss": 0.0}
    import torch
    pair_defs = [("color_diff", "texture_diff"), ("texture_diff", "color_diff")]
    for seed in SEEDS:
        for ord_t, sw_t in pair_defs:
            o = runs.get(("ordinary", "FUSE2", ord_t, 1.0, seed))
            sw = runs.get(("swapped_head", "FUSE2", sw_t, 1.0, seed))
            if o is None or sw is None:
                swap_ok = False; continue
            max_state = 0.0; max_logit = 0.0; max_score_sum = 0.0
            pred_comp_fraction = 1.0; tie_rows = 0; per_ep = {}
            for ep in PRIMARY_EPOCHS:
                sdO = torch.load(os.path.join(o["path"], f"state_epoch{ep}.pt"), map_location="cpu", weights_only=False)
                sdS = torch.load(os.path.join(sw["path"], f"state_epoch{ep}.pt"), map_location="cpu", weights_only=False)
                for k in sdO:
                    if k == "head.weight":
                        exp = sdO[k].flip(0)
                    elif k == "head.bias":
                        exp = sdO[k].flip(0)
                    else:
                        exp = sdO[k]
                    max_state = max(max_state, float(torch.max(torch.abs(exp.float() - sdS[k].float())).item()))
                lO = o["primary"][f"evaluation_epoch{ep}"].astype(np.float64)
                lS = sw["primary"][f"evaluation_epoch{ep}"].astype(np.float64)
                dlog = float(np.max(np.abs(lS - lO[:, ::-1])))
                sO = lO[:, 1] - lO[:, 0]; sS = lS[:, 1] - lS[:, 0]
                dsum = float(np.max(np.abs(sS + sO)))
                pO = (sO > 0).astype(np.int64); pS = (sS > 0).astype(np.int64)
                ties = int(np.sum(sO == 0.0) + np.sum(sS == 0.0))
                tie_rows += ties
                comp = float(np.mean(pS == (1 - pO))) if len(pO) else 1.0
                max_logit = max(max_logit, dlog); max_score_sum = max(max_score_sum, dsum)
                pred_comp_fraction = min(pred_comp_fraction, comp)
                per_ep[str(ep)] = {"max_abs_logit_diff_vs_swapped_ordinary": dlog, "max_abs_score_sum": dsum,
                                   "tie_count": ties, "complement_prediction_fraction": comp}
            hO = o["meta"]["history"]; hS = sw["meta"]["history"]
            common = min(len(hO), len(hS))
            max_loss = max(abs(hO[i]["train_loss"] - hS[i]["train_loss"]) for i in range(common))
            entry = {"seed": seed, "ordinary_target": ord_t, "swapped_target": sw_t,
                     "max_abs_state_diff": max_state, "max_abs_logit_diff": max_logit,
                     "max_abs_score_sum": max_score_sum, "max_abs_train_loss_diff_common_epochs": max_loss,
                     "min_complement_prediction_fraction": pred_comp_fraction, "total_tie_rows_primary_epochs": tie_rows,
                     "per_epoch": per_ep,
                     "pass": bool(max_state <= 1e-5 and max_logit <= 1e-5 and max_score_sum <= 1e-5 and max_loss <= 1e-5 and pred_comp_fraction == 1.0 and tie_rows == 0)}
            swapped.append(entry)
            swap_max["state"] = max(swap_max["state"], max_state)
            swap_max["logit"] = max(swap_max["logit"], max_logit)
            swap_max["score_sum"] = max(swap_max["score_sum"], max_score_sum)
            swap_max["train_loss"] = max(swap_max["train_loss"], max_loss)
            if not entry["pass"]:
                swap_ok = False
    q1_summary = {"all_pass": bool(swap_ok), "tolerance_logit_state_score_loss": 1e-5,
                  "pairs": len(swapped), "max_state_diff": swap_max["state"],
                  "max_logit_diff": swap_max["logit"], "max_score_sum": swap_max["score_sum"],
                  "max_train_loss_diff": swap_max["train_loss"], "per_pair": swapped}
    # ---------- distinguishing accuracy / primary FUSE2 inference ----------
    A = {t: {q: {s: np.zeros(10) for s in SEEDS} for q in Q_GRID} for t in TARGETS}
    for target in TARGETS:
        for q in Q_GRID:
            for seed in SEEDS:
                key = ("ordinary", "FUSE2", target, q, seed)
                ps = metrics[key][20]["per_shape"]
                for sh in range(10):
                    ag = ps[str(sh)]["agreement_acc"]; cf = ps[str(sh)]["conflict_acc"]
                    if q < 0.5 - 1e-12:
                        val = cf
                    elif q > 0.5 + 1e-12:
                        val = ag
                    else:
                        val = 0.5 * (ag + cf)
                    A[target][q][seed][sh] = val
    A_seed_mean_arr = {t: {q: np.asarray([np.mean([A[t][q][s][sh] for s in SEEDS]) for sh in range(10)], dtype=np.float64) for q in Q_GRID} for t in TARGETS}
    A_seed_mean = {t: {q: {str(sh): float(A_seed_mean_arr[t][q][sh]) for sh in range(10)} for q in Q_GRID} for t in TARGETS}
    # direction and pooled tables
    deltas = [0.0, 0.1, 0.25, 0.5]
    pooled = {t: {} for t in TARGETS}
    direction_tables = []
    for t in TARGETS:
        for delta in deltas:
            if abs(delta - 0.5) < 1e-12:
                qs = [0.5]; low = A_seed_mean_arr[t][0.5]; high = None; pool = A_seed_mean_arr[t][0.5].copy()
            else:
                qlo = min(delta, 1.0 - delta); qhi = max(delta, 1.0 - delta)
                low = A_seed_mean_arr[t][qlo]; high = A_seed_mean_arr[t][qhi]; pool = 0.5 * (low + high)
            pooled[t][str(delta)] = pool
            direction_tables.append({"target": t, "delta": delta,
                                      "low_q": None if abs(delta - 0.5) < 1e-12 else min(delta, 1 - delta),
                                      "high_q": None if abs(delta - 0.5) < 1e-12 else max(delta, 1 - delta),
                                      "low_q_mean": float(np.mean(low)),
                                      "high_q_mean": None if high is None else float(np.mean(high)),
                                      "pooled_mean": float(np.mean(pool)),
                                      "pooled_sd": float(np.std(pool, ddof=1))})
    M = {str(delta): 0.5 * (pooled["color_diff"][str(delta)] + pooled["texture_diff"][str(delta)]) for delta in deltas}
    dH1 = M["0.1"] - M["0.0"]
    dH2 = M["0.5"] - M["0.1"]
    dH3 = pooled["color_diff"]["0.1"] - pooled["texture_diff"]["0.1"]
    # seed-specific effects
    seed_effects = {"H1": [], "H2": [], "H3": []}
    for seed in SEEDS:
        def A_s(t, q): return A[t][q][seed]
        pooled_s = {"color_diff": {}, "texture_diff": {}}
        for t in TARGETS:
            pooled_s[t]["0.0"] = 0.5 * (A_s(t, 0.0) + A_s(t, 1.0))
            pooled_s[t]["0.1"] = 0.5 * (A_s(t, 0.1) + A_s(t, 0.9))
            pooled_s[t]["0.25"] = 0.5 * (A_s(t, 0.25) + A_s(t, 0.75))
            pooled_s[t]["0.5"] = A_s(t, 0.5)
        M_s = {d: 0.5 * (pooled_s["color_diff"][d] + pooled_s["texture_diff"][d]) for d in ["0.0", "0.1", "0.5"]}
        seed_effects["H1"].append(float(np.mean(M_s["0.1"] - M_s["0.0"])))
        seed_effects["H2"].append(float(np.mean(M_s["0.5"] - M_s["0.1"])))
        seed_effects["H3"].append(float(np.mean(pooled_s["color_diff"]["0.1"] - pooled_s["texture_diff"]["0.1"])))
    def full_inference(d1, d2, d3):
        s1 = contrast_stats(d1, "greater"); s2 = contrast_stats(d2, "greater"); s3 = contrast_stats(d3, "two-sided")
        ps = [s1["p_raw"], s2["p_raw"], s3["p_raw"]]
        adj = holm_adjust(ps)
        for i, s in enumerate([s1, s2, s3]):
            s["p_holm"] = adj[i]; s["reject_holm_0p05"] = bool(adj[i] < 0.05)
        return {"H1": s1, "H2": s2, "H3": s3}
    primary_inf = full_inference(dH1, dH2, dH3)
    # LOSO
    loso = {"H1": [], "H2": [], "H3": []}
    for idx in range(10):
        keep = np.ones(10, bool); keep[idx] = False
        ls = full_inference(dH1[keep], dH2[keep], dH3[keep])
        for h in ["H1", "H2", "H3"]:
            loso[h].append({"dropped_shape": idx, "mean": ls[h]["mean"], "t": ls[h]["t"],
                            "p_raw": ls[h]["p_raw"], "p_holm": ls[h]["p_holm"], "reject_holm_0p05": ls[h]["reject_holm_0p05"]})
    loso_summary = {}
    for h in ["H1", "H2", "H3"]:
        vals = loso[h]
        loso_summary[h] = {
            "mean_range": [min(x["mean"] for x in vals), max(x["mean"] for x in vals)],
            "p_raw_range": [min(x["p_raw"] for x in vals), max(x["p_raw"] for x in vals)],
            "p_holm_range": [min(x["p_holm"] for x in vals), max(x["p_holm"] for x in vals)],
            "all_sign_consistent_with_estimate": bool(all(np.sign(x["mean"]) == np.sign(primary_inf[h]["mean"]) for x in vals)),
            "n_loso_reject_holm": int(sum(x["reject_holm_0p05"] for x in vals)),
        }
    seed_ranges = {}
    for h in ["H1", "H2", "H3"]:
        vals = seed_effects[h]
        seed_ranges[h] = {"per_seed": {str(s): vals[i] for i, s in enumerate(SEEDS)},
                          "min": min(vals), "max": max(vals)}
    primary_contrasts = {
        "definition": "shape-level paired contrasts across 10 shapes; df=9 t reference; Holm-3; exact sign-flip sensitivity; LOSO; seed-specific estimates separate from seed-averaged primary.",
        "M_table": {str(d): {"shape_values": [float(x) for x in M[str(d)]],
                              "shape_mean": float(np.mean(M[str(d)])), "shape_sd": float(np.std(M[str(d)], ddof=1))} for d in deltas},
        "H1": {**primary_inf["H1"], "contrast": "M(0.10)-M(0)", "shape_values": [float(x) for x in dH1],
                "loso_summary": loso_summary["H1"], "seed_range": seed_ranges["H1"]},
        "H2": {**primary_inf["H2"], "contrast": "M(0.50)-M(0.10)", "shape_values": [float(x) for x in dH2],
                "loso_summary": loso_summary["H2"], "seed_range": seed_ranges["H2"]},
        "H3": {**primary_inf["H3"], "contrast": "A_color(0.10 pooled)-A_texture(0.10 pooled)",
                "shape_values": [float(x) for x in dH3], "loso_summary": loso_summary["H3"], "seed_range": seed_ranges["H3"]},
    }
    # ---------- compact summaries & CSV ----------
    csv_rows = []
    for key, run in runs.items():
        variant, arm, target, q, seed = key
        for ep in PRIMARY_EPOCHS:
            m = metrics[key][ep]
            csv_rows.append({"variant": variant, "arm": arm, "target": target, "q": q, "seed": seed, "epoch": ep,
                             "intended_u": m["intended_u"], "alternative_u": m["alternative_u"],
                             "intended_auroc": m["intended_auroc"], "alternative_auroc": m["alternative_auroc"],
                             "intended_acc": m["intended_acc"], "alternative_acc": m["alternative_acc"],
                             "DC": m["DC"], "DT": m["DT"], "DCT": m["DCT"],
                             "mu00": m["state_means"]["00"], "mu01": m["state_means"]["01"],
                             "mu10": m["state_means"]["10"], "mu11": m["state_means"]["11"],
                             "agreement_acc": m["agreement_acc"], "conflict_acc": m["conflict_acc"],
                             "state_acc_00": m["states"]["00"]["acc_intended"],
                             "state_acc_01": m["states"]["01"]["acc_intended"],
                             "state_acc_10": m["states"]["10"]["acc_intended"],
                             "state_acc_11": m["states"]["11"]["acc_intended"],
                             "identity_uc_resid": m["identity_uc_resid"],
                             "identity_ut_resid": m["identity_ut_resid"],
                             "identity_diff_resid": m["identity_diff_resid"]})
    csv_path = os.path.join(P, "A3_9E_Q_RESPONSE_TABLES.csv")
    with open(csv_path, "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys())); wtr.writeheader(); wtr.writerows(csv_rows)
    # secondary CSV
    sec_rows = []
    for key, s in secondary.items():
        variant, arm, target, q, seed = key
        for phase in ["raw", "calibrated"]:
            m = s[phase]
            sec_rows.append({"variant": variant, "arm": arm, "target": target, "q": q, "seed": seed,
                             "selected_epoch": s["selected_epoch"], "n_epochs_run": s["n_epochs_run"],
                             "temperature": s["temperature"], "phase": phase,
                             "intended_u": m["intended_u"], "alternative_u": m["alternative_u"],
                             "intended_auroc": m["intended_auroc"], "alternative_auroc": m["alternative_auroc"],
                             "intended_acc": m["intended_acc"], "alternative_acc": m["alternative_acc"]})
    sec_path = os.path.join(P, "A3_9E_SECONDARY_TABLES.csv")
    with open(sec_path, "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(sec_rows[0].keys())); wtr.writeheader(); wtr.writerows(sec_rows)
    # primary aggregate descriptive summary per arm/target/q epoch20 mean over seeds ordinary
    def agg(vals):
        vals = list(vals); return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                   "min": float(np.min(vals)), "max": float(np.max(vals))}
    primary_summary = {}
    for arm in ARMS:
        for target in TARGETS:
            for q in Q_GRID:
                keys_ep = [("ordinary", arm, target, q, seed) for seed in SEEDS]
                mlist = [metrics[k][20] for k in keys_ep]
                primary_summary[f"{arm}_{target}_q{q:g}"] = {
                    "intended_u": agg(x["intended_u"] for x in mlist),
                    "alternative_u": agg(x["alternative_u"] for x in mlist),
                    "intended_auroc": agg(x["intended_auroc"] for x in mlist),
                    "alternative_auroc": agg(x["alternative_auroc"] for x in mlist),
                    "intended_acc": agg(x["intended_acc"] for x in mlist),
                    "alternative_acc": agg(x["alternative_acc"] for x in mlist),
                    "DC": agg(x["DC"] for x in mlist), "DT": agg(x["DT"] for x in mlist), "DCT": agg(x["DCT"] for x in mlist),
                    "agreement_acc": agg(x["agreement_acc"] for x in mlist),
                    "conflict_acc": agg(x["conflict_acc"] for x in mlist),
                }
    # document achieved weighted/unweighted q of exact A3-9D supports
    wq_rows = []
    for seed in SEEDS:
        for q in Q_GRID:
            z = np.load(os.path.join(SUP_DIR, f"seed{seed}_{qtag(q)}.npz"))
            yC = z["y_color_diff"].astype(np.int64); yT = z["y_texture_diff"].astype(np.int64); w = z["weight_q"].astype(np.float64)
            qunw = float(np.mean(yC != yT)); qw = float(np.sum(w * (yC != yT)) / w.sum())
            wq_rows.append({"seed": seed, "q": q, "unweighted_q": qunw, "weighted_q": qw,
                            "weighted_gap": qw - q, "weighted_conflict": bool(abs(qw - q) > 1e-12)})
    weighted_q_doc = {"rows": wq_rows,
                      "n_supports": len(wq_rows),
                      "n_weighted_conflict": int(sum(r["weighted_conflict"] for r in wq_rows)),
                      "max_abs_weighted_gap": float(max(abs(r["weighted_gap"]) for r in wq_rows)),
                      "max_abs_unweighted_gap": float(max(abs(r["unweighted_q"] - r["q"]) for r in wq_rows)),
                      "note": "A3-9D unweighted q exact; shape-equal weighting yields explicit weighted q gaps on interior supports (see A3-9D construction certificate)."}
    all_checks = {
        "training_verified": train_r["status"] == "A3_9E_TRAINING_VERIFIED",
        "q0_exact_parity": q0_summary["all_exact"],
        "q1_swapped_head_control": q1_summary["all_pass"],
        "additive_bounds": add_bounds["pass"],
        "identity_UC_UT_DC_DT": identities["pass"],
    }
    all_checks["all_pass"] = bool(all(all_checks.values()))
    status = "A3_9E_ANALYSIS_VERIFIED" if all_checks["all_pass"] else "A3_9E_ANALYSIS_FAILED"
    receipt = {
        "schema_version": "paper_a_a3_9e_analysis_receipt_v1", "status": status, "date": "2026-12-28",
        "starting_head": "1a3b101e2de1129f599183fc428bfcd0f16200a9",
        "protocol_sha256": sha_file(PROTO), "training_receipt_sha256": sha_file(TRAIN_R),
        "checks": all_checks,
        "data_weighting": weighted_q_doc,
        "primary_contrasts": primary_contrasts,
        "distinguishing_accuracy": {
            "A_seed_mean_by_target_q_shape": A_seed_mean,
            "pooled_by_target_delta": {t: {d: {"shape_values": [float(x) for x in pooled[t][d]],
                                                 "shape_mean": float(np.mean(pooled[t][d])),
                                                 "shape_sd": float(np.std(pooled[t][d], ddof=1))} for d in [str(x) for x in deltas]} for t in TARGETS},
            "direction_tables": direction_tables,
            "M_seed_effects": seed_ranges,
        },
        "primary_summary_epoch20": primary_summary,
        "controls": {"q0_ct_parity": q0_summary, "q1_swapped_head": q1_summary,
                     "additive_bounds": add_bounds, "identities": identities,
                     "init_encoder_parity": train_r["encoder_init_parity_across_arms_targets_q_seeds"],
                     "init_full_parity_within_arm_target_q": train_r["full_init_parity_across_targets_q_within_arm_seed"]},
        "secondary_summary_descriptive_separate": {
            "note": "secondary A3-8G selection/calibration max100 epochs kept separate; rows in A3_9E_SECONDARY_TABLES.csv",
            "mean_selected_epoch_all": float(np.mean([x["selected_epoch"] for x in train_r["runs"]])),
            "mean_n_epochs_run_all": float(np.mean([x["n_epochs_run"] for x in train_r["runs"]])),
            "secondary_eval_metrics_summary_ordinary_epoch_selected": {
                "raw_intended_u_mean": float(np.mean([secondary[k]["raw"]["intended_u"] for k in secondary if k[0] == "ordinary"])),
                "calibrated_intended_u_mean": float(np.mean([secondary[k]["calibrated"]["intended_u"] for k in secondary if k[0] == "ordinary"])),
            },
        },
        "csv_files": {"q_response_csv_sha256": sha_file(csv_path), "secondary_csv_sha256": sha_file(sec_path)},
        "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0,
    }
    json.dump(receipt, open(ANALYSIS_R, "w"), indent=2, sort_keys=True)
    # private detailed metrics
    priv = {"metrics_primary_all_epochs": {f"{k[0]}|{k[1]}|{k[2]}|q{k[3]:g}|seed{k[4]}": {str(ep): metrics[k][ep] for ep in PRIMARY_EPOCHS} for k in metrics},
            "secondary_metrics": {f"{k[0]}|{k[1]}|{k[2]}|q{k[3]:g}|seed{k[4]}": secondary[k] for k in secondary},
            "A_values": {t: {str(q): {str(s): A[t][q][s].tolist() for s in SEEDS} for q in Q_GRID} for t in TARGETS}}
    json.dump(priv, open(os.path.join(PRIV, "analysis_private_v1.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": all_checks,
                      "H1": {k: primary_contrasts["H1"][k] for k in ["mean", "sd", "t", "df", "p_raw", "p_holm", "ci95", "exact_signflip_p", "reject_holm_0p05"]},
                      "H2": {k: primary_contrasts["H2"][k] for k in ["mean", "sd", "t", "df", "p_raw", "p_holm", "ci95", "exact_signflip_p", "reject_holm_0p05"]},
                      "H3": {k: primary_contrasts["H3"][k] for k in ["mean", "sd", "t", "df", "p_raw", "p_holm", "ci95", "exact_signflip_p", "reject_holm_0p05"]},
                      "q0_max_state": q0_summary["max_state_diff"], "q0_max_logit": q0_summary["max_logit_diff"],
                      "q1_max_state": q1_summary["max_state_diff"], "q1_max_logit": q1_summary["max_logit_diff"],
                      "additive": add_bounds, "identities": identities,
                      "collection_cpu_s": time.process_time() - c0}, indent=1))
    if status != "A3_9E_ANALYSIS_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
